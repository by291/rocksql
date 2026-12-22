// =============================================================================
// ddl/ddl_partition_executor.cpp — Transactional Declarative Partitioning DDL
// =============================================================================
//
// Implements transactional execution for declarative partitioning DDL:
//   1. `ExecuteCreatePartitionChildInTxn`
//   2. `ExecuteAttachPartitionInTxn`
//   3. `ExecuteDetachPartitionInTxn`
//   4. `ExecuteCreateIndexOnPartitionedParentInTxn`
//   5. `ExecuteDropIndexOnPartitionedParentInTxn`
//   6. `ExecuteAlterParentRelOptionsInTxn`
//
// All column lookups between parent and attached children resolve strictly by
// column name (never assuming identical physical `col_id`s), preserving full
// compatibility with `ATTACH PARTITION` on standalone tables that previously
// ran `DROP COLUMN` + `ADD COLUMN`.
// =============================================================================

#include "ddl/ddl_partition_executor.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "catalog/index_am.hpp"
#include "catalog/partition_directory.hpp"
#include "catalog/table_row_codec.hpp"
#include "execution/operators/cagg_dirty_hook.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/base/text_utils.hpp"
#include "common/obs/logging.hpp"
#include "ddl/index_backfill.hpp"
#include "execution/expression_executor.hpp"
#include "execution/scan/columnar_scan_session.hpp"
#include "graph_index/graph_index_manager.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "parser/parser.hpp"
#include "plan/physical_expr.hpp"
#include "spatial_index/spatial_index_manager.hpp"
#include "storage/key_codec.hpp"
#include "text_index/text_index_manager.hpp"
#include "txn/change_stream.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"
#include "vector_index/vector_index_manager.hpp"

namespace rocksql::ddl {
namespace {

// Returns the number of user-visible columns (excluding trailing `_rowid`).
[[nodiscard]] uint32_t PartitionUserColCount(
    const TableCatalogEntry& tbl) noexcept {
  if (tbl.has_hidden_rowid && !tbl.columns.empty()) {
    return static_cast<uint32_t>(tbl.columns.size() - 1u);
  }
  return static_cast<uint32_t>(tbl.columns.size());
}

// Resolves `parent.partition_spec->key_col_ids` onto `target`'s 0-based column
// indices by matching column name so attached tables with shifted `col_id`s
// always encode the right key columns.
[[nodiscard]] Result<std::vector<uint32_t>> ResolvePartitionKeyIndicesByName(
    const TableCatalogEntry& parent, const TableCatalogEntry& target) {
  if (!parent.partition_spec.has_value()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "partitioned parent missing PartitionSpec");
  }

  std::vector<uint32_t> indices;
  indices.reserve(parent.partition_spec->key_col_ids.size());
  for (uint32_t key_cid : parent.partition_spec->key_col_ids) {
    const auto p_idx = parent.FindColumnIndexById(key_cid);
    if (!p_idx.has_value()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "partitioned parent missing key column id");
    }
    const std::string& col_name = parent.columns[*p_idx].name;
    const auto t_idx = target.FindColumnIndex(col_name);
    if (!t_idx.has_value()) {
      return Status::Errorf(
          SqlState::UNDEFINED_COLUMN,
          "partition child \"{}\" missing partition key column \"{}\"",
          target.table_name, col_name);
    }
    indices.push_back(*t_idx);
  }
  return indices;
}

// Encodes one row's partition key columns via `KeyCodec::EncodeValueAsc`
// (canonicalizing `-0.0` -> `+0.0`).
void EncodeRowPartitionKeys(
    std::span<const Value> row_vals,
    std::span<const uint32_t> key_col_indices,
    std::vector<std::string>* storage_buf,
    std::vector<std::optional<std::string_view>>* out_views) {
  storage_buf->clear();
  storage_buf->reserve(key_col_indices.size());
  out_views->clear();
  out_views->reserve(key_col_indices.size());

  for (uint32_t idx : key_col_indices) {
    const Value& v = row_vals[idx];
    if (v.IsNull()) {
      out_views->push_back(std::nullopt);
      continue;
    }
    Value canonical = v;
    if (canonical.Type().id == TypeId::FLOAT8 &&
        canonical.GetFloat8() == 0.0) {
      canonical = Value::MakeFloat8(0.0);
    }
    std::string enc;
    KeyCodec::EncodeValueAsc(canonical, &enc);
    storage_buf->push_back(std::move(enc));
    out_views->emplace_back(storage_buf->back());
  }
}

// Streams every live row of concrete table `tbl` visible to `txn` and invokes
// `visitor(full_row_values)`.
[[nodiscard]] Status ScanConcreteTableRows(
    const TableCatalogEntry& tbl, Transaction* txn, const ExecContext& exec_ctx,
    const std::function<Status(std::span<const Value>)>& visitor) {
  std::vector<LogicalType> full_schema;
  std::vector<uint32_t> all_cols;
  full_schema.reserve(tbl.columns.size());
  all_cols.reserve(tbl.columns.size());
  for (uint32_t i = 0; i < static_cast<uint32_t>(tbl.columns.size()); ++i) {
    full_schema.push_back(tbl.columns[i].type);
    all_cols.push_back(i);
  }

  if (tbl.IsAuthoritativePax()) {
    if (exec_ctx.services.columnar_manager == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ScanConcreteTableRows: ColumnarManager unavailable for "
          "authoritative PAX table");
    }
    TableScanRequest req;
    req.table = std::make_shared<TableCatalogEntry>(tbl);
    req.projected_col_indices = all_cols;
    req.txn = txn;
    req.memory_pool = exec_ctx.services.memory_pool;
    req.activity = exec_ctx.services.activity;

    ColumnarScanSession scan(exec_ctx.services.columnar_manager);
    if (Status st = scan.Open(req); !st.ok()) {
      return st;
    }
    if (Status st = scan.OpenWorker(0, 1); !st.ok()) {
      scan.Close();
      return st;
    }

    DataChunk chunk;
    std::vector<Value> row_vals(all_cols.size());
    uint64_t scanned = 0;
    Status final_st = Status::Ok();
    for (;;) {
      final_st = scan.NextChunk(0, &chunk);
      if (!final_st.ok() || chunk.size() == 0) {
        break;
      }
      for (size_t r = 0; r < chunk.size(); ++r) {
        if ((++scanned % kDdlCancelCheckStride) == 0) {
          final_st = exec_ctx.CheckCancelled();
          if (!final_st.ok()) {
            break;
          }
        }
        for (size_t c = 0; c < all_cols.size(); ++c) {
          row_vals[c] = chunk.data(c).GetValue(r);
        }
        final_st = visitor(row_vals);
        if (!final_st.ok()) {
          break;
        }
      }
      if (!final_st.ok()) {
        break;
      }
    }
    scan.CloseWorker(0);
    scan.Close();
    return final_st;
  }

  const uint32_t read_sid = tbl.effective_storage_id_for_read_ts(txn->read_ts());
  txn->RecordStorageTableMapping(read_sid, tbl.table_id);
  const std::string prefix = KeyCodec::EncodeTablePrefix(read_sid);

  auto iter = txn->ScanPrefix(prefix, kOlapScanReadOptions);
  if (iter == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "partition scan failed to open TxnIterator");
  }

  TxnToastResolver toast_resolver(txn, /*include_statement=*/false,
                                  kOlapScanReadOptions);
  uint64_t scanned = 0;
  for (; iter->Valid(); iter->Next()) {
    if ((++scanned % kDdlCancelCheckStride) == 0) {
      if (Status st = exec_ctx.CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    auto dec_res =
        DecodeTableRow(tbl, iter->Value(), full_schema, all_cols,
                       &toast_resolver);
    if (!dec_res.ok()) {
      return dec_res.status();
    }
    if (Status st = visitor(dec_res.value()); !st.ok()) {
      return st;
    }
  }
  return iter->status();
}

// Verifies that an existing `DEFAULT` partition contains ZERO live rows
// matching a newly created or attached non-default sibling bound `new_bound`.
[[nodiscard]] Status VerifyDefaultPartitionHasNoMatchingRows(
    const TableCatalogEntry& default_child, const TableCatalogEntry& parent,
    const PartitionBoundSpec& new_bound, const DdlContext& ctx) {
  if (new_bound.is_default || !parent.partition_spec.has_value()) {
    return Status::Ok();
  }

  auto key_indices_res = ResolvePartitionKeyIndicesByName(parent, default_child);
  if (!key_indices_res.ok()) {
    return key_indices_res.status();
  }
  const std::vector<uint32_t>& key_indices = key_indices_res.value();
  const PartitionStrategy strategy = parent.partition_spec->strategy;

  ExecContext exec_ctx =
      BuildDdlExecContext(ctx, /*allow_parallel=*/false,
                          ctx.txn->start_pg_usecs());
  exec_ctx.config.txn = ctx.txn;

  std::vector<std::string> enc_buf;
  std::vector<std::optional<std::string_view>> key_views;

  return ScanConcreteTableRows(
      default_child, ctx.txn, exec_ctx,
      [&](std::span<const Value> row) -> Status {
        EncodeRowPartitionKeys(row, key_indices, &enc_buf, &key_views);
        if (RowMatchesPartitionBound(strategy, new_bound, key_views)) {
          return Status::Errorf(
              SqlState::CHECK_VIOLATION,
              "updated partition constraint for default partition \"{}\" would "
              "be violated by some row",
              default_child.table_name);
        }
        return Status::Ok();
      });
}

// Allocates a collision-free child index name `<child_name>_<parent_idx_name>`
// (appending `_1`, `_2`, ... if already taken in `schema`).
[[nodiscard]] std::string PickUniqueChildIndexName(
    const CatalogView& cat_view, std::string_view schema,
    std::string_view child_table_name, std::string_view parent_index_name) {
  const std::string base =
      std::string(child_table_name) + "_" + std::string(parent_index_name);
  auto name_taken = [&](const std::string& cand) {
    if (cat_view.GetIndex(schema, cand).ok()) {
      return true;
    }
    auto rel = cat_view.ResolveRelation(schema, cand);
    return rel.ok() && rel.value().kind != ResolvedRelationKind::NONE;
  };

  if (!name_taken(base)) {
    return base;
  }
  for (uint32_t suffix = 1; suffix < 1000000u; ++suffix) {
    std::string cand = base + "_" + std::to_string(suffix);
    if (!name_taken(cand)) {
      return cand;
    }
  }
  return base + "_dup";
}

// Remaps any column-ID-bearing AM spec (such as `GraphIndexSpec::weight_col_id`
// / `label_col_id`) from `parent`'s column IDs to `child`'s column IDs by
// column name so attached children with shifted `col_id`s match and clone
// cleanly.
[[nodiscard]] std::shared_ptr<const IndexAmSpec> RemapIndexAmSpecForChild(
    const TableCatalogEntry& parent, const TableCatalogEntry& child,
    IndexAccessMethod am,
    const std::shared_ptr<const IndexAmSpec>& parent_spec) {
  if (am != IndexAccessMethod::GRAPH || parent_spec == nullptr) {
    return parent_spec;
  }
  const auto* gspec = static_cast<const GraphIndexSpec*>(parent_spec.get());
  GraphIndexSpec mapped = *gspec;
  if (gspec->weight_col_id.has_value()) {
    if (auto pidx = parent.FindColumnIndexById(*gspec->weight_col_id);
        pidx.has_value()) {
      if (auto cidx = child.FindColumnIndex(parent.columns[*pidx].name);
          cidx.has_value()) {
        mapped.weight_col_id = child.columns[*cidx].col_id;
      }
    }
  }
  if (gspec->label_col_id.has_value()) {
    if (auto pidx = parent.FindColumnIndexById(*gspec->label_col_id);
        pidx.has_value()) {
      if (auto cidx = child.FindColumnIndex(parent.columns[*pidx].name);
          cidx.has_value()) {
        mapped.label_col_id = child.columns[*cidx].col_id;
      }
    }
  }
  return std::make_shared<GraphIndexSpec>(std::move(mapped));
}

// Translates a parent `IndexCatalogEntry` (or `CreateIndexRequest`) onto
// concrete child `child`, resolving every plain key column and referenced
// expression/predicate `col_id` by column name so attached children with
// shifted `col_id`s work cleanly.
[[nodiscard]] Result<CreateIndexRequest> BuildChildIndexRequestFromParent(
    const TableCatalogEntry& parent, const TableCatalogEntry& child,
    const IndexCatalogEntry& parent_idx, const CatalogView& cat_view) {
  CreateIndexRequest req;
  req.schema_name = child.schema_name;
  req.table_name = child.table_name;
  req.index_name = PickUniqueChildIndexName(
      cat_view, child.schema_name, child.table_name, parent_idx.index_name);
  req.is_unique = parent_idx.is_unique;
  req.if_not_exists = false;
  req.access_method = parent_idx.access_method;
  req.am_spec = parent_idx.am_spec;
  req.parent_index_id = parent_idx.index_id;
  req.key_columns.reserve(parent_idx.key_columns.size());

  auto remap_col_ids = [&](const std::vector<uint32_t>& parent_cids)
      -> Result<std::vector<uint32_t>> {
    std::vector<uint32_t> child_cids;
    child_cids.reserve(parent_cids.size());
    for (uint32_t pcid : parent_cids) {
      auto pidx = parent.FindColumnIndexById(pcid);
      if (!pidx.has_value()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "parent index references missing column id");
      }
      const std::string& col_name = parent.columns[*pidx].name;
      auto cidx = child.FindColumnIndex(col_name);
      if (!cidx.has_value()) {
        return Status::Errorf(
            SqlState::UNDEFINED_COLUMN,
            "partition child \"{}\" missing index column \"{}\"",
            child.table_name, col_name);
      }
      child_cids.push_back(child.columns[*cidx].col_id);
    }
    return child_cids;
  };

  for (const IndexColumnDef& pkc : parent_idx.key_columns) {
    IndexColumnDef ckc = pkc;
    if (pkc.is_expression) {
      auto remapped = remap_col_ids(pkc.referenced_col_ids);
      if (!remapped.ok()) {
        return remapped.status();
      }
      ckc.referenced_col_ids = std::move(remapped).value();
    } else {
      if (pkc.col_idx >= parent.columns.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "parent index col_idx out of bounds");
      }
      const std::string& col_name = parent.columns[pkc.col_idx].name;
      auto cidx = child.FindColumnIndex(col_name);
      if (!cidx.has_value()) {
        return Status::Errorf(
            SqlState::UNDEFINED_COLUMN,
            "partition child \"{}\" missing index column \"{}\"",
            child.table_name, col_name);
      }
      ckc.col_idx = *cidx;
    }
    req.key_columns.push_back(std::move(ckc));
  }

  if (parent_idx.predicate_sql.has_value()) {
    req.predicate_sql = parent_idx.predicate_sql;
    auto remapped = remap_col_ids(parent_idx.predicate_ref_col_ids);
    if (!remapped.ok()) {
      return remapped.status();
    }
    req.predicate_ref_col_ids = std::move(remapped).value();
  }

  // Remap any `col_id`s embedded inside `GraphIndexSpec` (`weight_col_id` /
  // `label_col_id`) when cloning onto an attached child with shifted `col_id`s.
  req.am_spec = RemapIndexAmSpecForChild(parent, child, req.access_method,
                                         parent_idx.am_spec);

  return req;
}

// Creates and backfills a concrete child index (supporting plain B-Tree,
// expression/partial B-Tree, GIN, and all 4 online sidecar AMs). When
// `child_is_guaranteed_empty` is true (fresh `CREATE TABLE ... PARTITION OF`),
// sidecar AMs register directly with zero snapshot backfill (valid even inside
// explicit `BEGIN ... COMMIT` blocks!).
[[nodiscard]] Result<IndexCatalogEntry> CreateAndBackfillChildIndexInTxn(
    CreateIndexRequest req, const TableCatalogEntry& child,
    bool child_is_guaranteed_empty, bool mark_as_constraint,
    const DdlContext& ctx,
    std::vector<PrebuiltSidecarBackfill>* out_prebuilts) {
  Catalog* catalog = ctx.services.catalog;
  Transaction* txn = ctx.txn;
  const IndexAmDescriptor& am = GetIndexAmDescriptor(req.access_method);

  if (am.sidecar_kind.has_value()) {
    const SidecarKind kind = *am.sidecar_kind;
    if (!child_is_guaranteed_empty && ctx.in_explicit_txn) {
      return Status::Errorf(
          SqlState::ACTIVE_SQL_TRANSACTION,
          "creating {} index on non-empty partition \"{}\" cannot run inside "
          "a transaction block",
          am.sql_name, child.table_name);
    }

    auto aid_res = catalog->AllocateSidecarArtifactId();
    if (!aid_res.ok()) {
      return aid_res.status();
    }
    const uint64_t artifact_id = aid_res.value();
    req.sidecar_artifact_id = artifact_id;

    if (child_is_guaranteed_empty) {
      auto idx_res =
          catalog->CreateIndexInTxn(req, txn, ctx.services.activity);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      txn->ddl_journal().RecordSidecarOp(SidecarDdlOp{
          .kind = kind,
          .action = SidecarDdlAction::ACTIVATE_OR_REFRESH,
          .table_id = child.table_id,
          .index_id = idx_res.value().index_id,
          .new_artifact_id = artifact_id,
          .old_artifact_id = 0,
          .prebuilt_already_activated = false,
      });
      return idx_res.value();
    }

    // Non-empty child partition in autocommit mode: run Dekker-fenced online
    // snapshot prebuild and append to `*out_prebuilts` for post-commit
    // activation.
    const bool has_mgr =
        (kind == SidecarKind::VECTOR_INDEX &&
         ctx.services.vector_index_manager != nullptr) ||
        (kind == SidecarKind::TEXT_INDEX &&
         ctx.services.text_index_manager != nullptr) ||
        (kind == SidecarKind::GRAPH_INDEX &&
         ctx.services.graph_index_manager != nullptr) ||
        (kind == SidecarKind::SPATIAL_INDEX &&
         ctx.services.spatial_index_manager != nullptr);

    std::optional<PrebuiltSidecarBackfill> prebuilt;
    if (has_mgr && ctx.txn_mgr != nullptr) {
      ChangeStream* cs = ctx.txn_mgr->change_stream();
      ChangeStream::Subscription pre_sub =
          (cs != nullptr) ? cs->Subscribe({child.table_id})
                          : ChangeStream::Subscription{};

      auto backfill_txn = ctx.txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                                             AccessMode::READ_ONLY);
      if (backfill_txn == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "partition sidecar backfill failed to open snapshot transaction");
      }
      struct BackfillTxnGuard {
        TxnManager* mgr;
        std::unique_ptr<Transaction> t;
        ~BackfillTxnGuard() {
          if (t != nullptr && mgr != nullptr) {
            (void)mgr->Abort(t.get());
          }
        }
      } guard{ctx.txn_mgr, std::move(backfill_txn)};

      const uint64_t backfill_read_ts = guard.t->read_ts();
      IndexCatalogEntry pre_entry{
          /*index_id=*/0,    child.table_id,    child.schema_name,
          req.index_name,    req.is_unique,     req.key_columns,
          /*created_ts=*/0,  false,             req.access_method,
          artifact_id,       req.am_spec,
      };
      auto child_ptr = std::make_shared<TableCatalogEntry>(child);
      auto cancel_check = [&]() -> Status {
        return (ctx.services.activity != nullptr)
                   ? ctx.services.activity->CheckCancelled()
                   : Status::Ok();
      };

      std::string staging_dir;
      Status pre_st = Status::Ok();
      if (kind == SidecarKind::VECTOR_INDEX) {
        pre_st = ctx.services.vector_index_manager->PrebuildIndexSnapshotToDir(
            child_ptr, pre_entry, backfill_read_ts, cancel_check);
        staging_dir =
            ctx.services.vector_index_manager->ArtifactDirPath(artifact_id)
                .string();
      } else if (kind == SidecarKind::TEXT_INDEX) {
        pre_st = ctx.services.text_index_manager->PrebuildIndexSnapshotToDir(
            child_ptr, pre_entry, backfill_read_ts, cancel_check);
        staging_dir =
            ctx.services.text_index_manager->ArtifactDirPath(artifact_id)
                .string();
      } else if (kind == SidecarKind::GRAPH_INDEX) {
        pre_st = ctx.services.graph_index_manager->PrebuildIndexSnapshotToDir(
            child_ptr, pre_entry, backfill_read_ts, cancel_check);
        staging_dir =
            ctx.services.graph_index_manager->ArtifactDirPath(artifact_id)
                .string();
      } else if (kind == SidecarKind::SPATIAL_INDEX) {
        pre_st = ctx.services.spatial_index_manager->PrebuildIndexSnapshotToDir(
            child_ptr, pre_entry, backfill_read_ts, cancel_check);
        staging_dir =
            ctx.services.spatial_index_manager->ArtifactDirPath(artifact_id)
                .string();
      }

      if (!pre_st.ok()) {
        PrebuiltSidecarBackfill cleanup;
        cleanup.staging_dir = staging_dir;
        cleanup.CleanupStagingDirNow();
        return pre_st;
      }

      PrebuiltSidecarBackfill pb;
      pb.kind = kind;
      pb.table_id = child.table_id;
      pb.new_replica_id = artifact_id;
      pb.backfill_read_ts = backfill_read_ts;
      pb.staging_dir = std::move(staging_dir);
      pb.pre_backfill_sub = std::move(pre_sub);
      pb.cleanup_on_destroy = true;
      prebuilt = std::move(pb);
    }

    auto idx_res = catalog->CreateIndexInTxn(req, txn, ctx.services.activity);
    if (!idx_res.ok()) {
      return idx_res.status();
    }

    if (prebuilt.has_value()) {
      prebuilt->index_id = idx_res.value().index_id;
      txn->ddl_journal().RecordSidecarOp(SidecarDdlOp{
          .kind = kind,
          .action = SidecarDdlAction::ACTIVATE_OR_REFRESH,
          .table_id = child.table_id,
          .index_id = idx_res.value().index_id,
          .new_artifact_id = artifact_id,
          .old_artifact_id = 0,
          .prebuilt_already_activated = true,
      });
      if (out_prebuilts != nullptr) {
        out_prebuilts->push_back(std::move(*prebuilt));
      }
    } else {
      txn->ddl_journal().RecordSidecarOp(SidecarDdlOp{
          .kind = kind,
          .action = SidecarDdlAction::ACTIVATE_OR_REFRESH,
          .table_id = child.table_id,
          .index_id = idx_res.value().index_id,
          .new_artifact_id = artifact_id,
          .old_artifact_id = 0,
          .prebuilt_already_activated = false,
      });
    }
    return idx_res.value();
  }

  // Inline index (B-Tree or GIN, plain or expression/partial).
  const bool needs_inline_backfill =
      (req.access_method == IndexAccessMethod::GIN) || req.HasExpressions() ||
      req.HasPredicate();

  Result<IndexCatalogEntry> created =
      needs_inline_backfill
          ? ddl::BackfillInlineIndexInTxn(req, txn, ctx)
          : catalog->CreateIndexInTxn(req, txn, ctx.services.activity);
  if (!created.ok()) {
    return created.status();
  }

  if (mark_as_constraint) {
    auto cur_res = ctx.catalog_view().GetTableById(child.table_id);
    if (!cur_res.ok()) {
      return cur_res.status();
    }
    TableCatalogEntry updated = *cur_res.value();
    for (IndexCatalogEntry& idx : updated.indexes) {
      if (idx.index_id == created.value().index_id) {
        idx.is_constraint = true;
        break;
      }
    }
    if (Status st = catalog->StageTableMutationInTxn(
            txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
            TableOverlayMutationFlags{});
        !st.ok()) {
      return st;
    }
  }

  return created.value();
}

// Returns true iff an unlinked child index `cidx` structurally matches parent
// index `pidx` (comparing key columns by name so shifted `col_id`s match!).
[[nodiscard]] bool ChildIndexMatchesParentIndex(
    const TableCatalogEntry& parent, const TableCatalogEntry& child,
    const IndexCatalogEntry& pidx, const IndexCatalogEntry& cidx) noexcept {
  if (cidx.parent_index_id != 0) {
    return false;
  }
  if (cidx.access_method != pidx.access_method ||
      cidx.is_unique != pidx.is_unique ||
      cidx.predicate_sql != pidx.predicate_sql ||
      cidx.key_columns.size() != pidx.key_columns.size()) {
    return false;
  }

  if ((pidx.am_spec == nullptr) != (cidx.am_spec == nullptr)) {
    return false;
  }
  if (pidx.am_spec != nullptr) {
    auto mapped_spec = RemapIndexAmSpecForChild(
        parent, child, pidx.access_method, pidx.am_spec);
    if (!mapped_spec->Equals(*cidx.am_spec)) {
      return false;
    }
  }

  for (size_t i = 0; i < pidx.key_columns.size(); ++i) {
    const IndexColumnDef& pkc = pidx.key_columns[i];
    const IndexColumnDef& ckc = cidx.key_columns[i];
    if (pkc.is_expression != ckc.is_expression || pkc.is_desc != ckc.is_desc) {
      return false;
    }
    if (pkc.is_expression) {
      if (pkc.expr_sql != ckc.expr_sql) {
        return false;
      }
    } else {
      if (pkc.col_idx >= parent.columns.size() ||
          ckc.col_idx >= child.columns.size()) {
        return false;
      }
      if (parent.columns[pkc.col_idx].name != child.columns[ckc.col_idx].name) {
        return false;
      }
    }
  }
  return true;
}

// Checks whether a single child row satisfies an outgoing parent FK against
// `ref_tbl` (probing PK or covering unique index directly via `txn`).
[[nodiscard]] Status VerifyRowSatisfiesOutgoingFk(
    const TableCatalogEntry& child, const std::string& fk_name,
    std::span<const uint32_t> child_col_indices,
    const TableCatalogEntry& ref_tbl, std::span<const uint32_t> ref_col_ids,
    std::span<const Value> child_row, Transaction* txn) {
  std::vector<Value> key_vals;
  key_vals.reserve(child_col_indices.size());
  for (size_t i = 0; i < child_col_indices.size(); ++i) {
    const Value& v = child_row[child_col_indices[i]];
    // PostgreSQL MATCH SIMPLE: if any referencing column is NULL, FK passes.
    if (v.IsNull()) {
      return Status::Ok();
    }
    const auto ridx = ref_tbl.FindColumnIndexById(ref_col_ids[i]);
    if (!ridx.has_value()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "FK referenced column missing on parent");
    }
    const LogicalType& target_type = ref_tbl.columns[*ridx].type;
    if (v.Type() != target_type) {
      auto cast_res = v.CastTo(target_type);
      if (!cast_res.ok()) {
        return cast_res.status();
      }
      key_vals.push_back(std::move(cast_res).value());
    } else {
      key_vals.push_back(v);
    }
  }

  const uint32_t ref_sid = ref_tbl.effective_storage_id_for_read_ts(txn->read_ts());
  txn->RecordStorageTableMapping(ref_sid, ref_tbl.table_id);

  // Fast path 1: referenced columns match `ref_tbl`'s PRIMARY KEY (possibly
  // permuted).
  if (!ref_tbl.has_hidden_rowid &&
      ref_tbl.pk_col_indices.size() == ref_col_ids.size()) {
    std::vector<Value> pk_ordered;
    pk_ordered.reserve(ref_tbl.pk_col_indices.size());
    bool pk_match = true;
    for (uint32_t pk_idx : ref_tbl.pk_col_indices) {
      const uint32_t pk_cid = ref_tbl.columns[pk_idx].col_id;
      bool found = false;
      for (size_t i = 0; i < ref_col_ids.size(); ++i) {
        if (ref_col_ids[i] == pk_cid) {
          pk_ordered.push_back(key_vals[i]);
          found = true;
          break;
        }
      }
      if (!found) {
        pk_match = false;
        break;
      }
    }
    if (pk_match) {
      const std::string pk_key =
          KeyCodec::EncodeTableLogicalKey(ref_sid, pk_ordered);
      auto get_res = txn->Get(pk_key);
      if (!get_res.ok()) {
        return get_res.status();
      }
      if (!get_res.value().has_value()) {
        return Status::Errorf(
            SqlState::FOREIGN_KEY_VIOLATION,
            "insert or update on table \"{}\" violates foreign key constraint "
            "\"{}\"",
            child.table_name, fk_name);
      }
      return Status::Ok();
    }
  }

  // Fast path 2: covering plain UNIQUE B-Tree index on `ref_tbl`.
  for (const IndexCatalogEntry& idx : ref_tbl.indexes) {
    if (!idx.is_unique || idx.access_method != IndexAccessMethod::BTREE ||
        idx.HasExpressions() || idx.HasPredicate() ||
        idx.key_columns.size() != ref_col_ids.size()) {
      continue;
    }
    std::vector<Value> idx_ordered;
    std::vector<bool> is_desc;
    idx_ordered.reserve(idx.key_columns.size());
    is_desc.reserve(idx.key_columns.size());
    bool idx_match = true;
    for (const IndexColumnDef& kc : idx.key_columns) {
      const uint32_t k_cid = ref_tbl.columns[kc.col_idx].col_id;
      bool found = false;
      for (size_t i = 0; i < ref_col_ids.size(); ++i) {
        if (ref_col_ids[i] == k_cid) {
          idx_ordered.push_back(key_vals[i]);
          is_desc.push_back(kc.is_desc);
          found = true;
          break;
        }
      }
      if (!found) {
        idx_match = false;
        break;
      }
    }
    if (idx_match) {
      bool has_null = false;
      const std::string probe = KeyCodec::EncodeUniqueIndexKey(
          ref_sid, idx.index_id, idx_ordered, is_desc, /*pk_vals=*/{},
          &has_null);
      auto get_res = txn->Get(probe);
      if (!get_res.ok()) {
        return get_res.status();
      }
      if (!get_res.value().has_value()) {
        return Status::Errorf(
            SqlState::FOREIGN_KEY_VIOLATION,
            "insert or update on table \"{}\" violates foreign key constraint "
            "\"{}\"",
            child.table_name, fk_name);
      }
      return Status::Ok();
    }
  }

  return Status::Errorf(
      SqlState::INTERNAL_ERROR,
      "no covering unique index found on referenced table \"{}\" for FK \"{}\"",
      ref_tbl.table_name, fk_name);
}

}  // namespace

// =============================================================================
// Public Transactional Partition DDL Entry Points
// =============================================================================

Result<DdlResult> ExecuteCreatePartitionChildInTxn(
    const CreateTableRequest& req, const DdlContext& ctx) {
  Catalog* catalog = ctx.services.catalog;
  Transaction* txn = ctx.txn;
  const CatalogView cat_view = ctx.catalog_view();

  auto parent_res = cat_view.GetTableById(req.parent_table_id);
  if (!parent_res.ok()) {
    return parent_res.status();
  }
  const std::shared_ptr<const TableCatalogEntry>& parent = parent_res.value();
  if (!parent->IsPartitionedParent() || !req.partition_bound.has_value()) {
    return Status::Error(
        SqlState::WRONG_OBJECT_TYPE,
        "CREATE TABLE PARTITION OF requires a partitioned parent and bound");
  }

  // Honor `CREATE TABLE IF NOT EXISTS child PARTITION OF parent` cleanly as an
  // idempotent no-op before bound overlap checks, `DEFAULT` scans, or index
  // cloning.
  if (req.if_not_exists &&
      cat_view.GetTable(req.schema_name, req.table_name).ok()) {
    DdlResult res;
    res.command_tag = "CREATE TABLE";
    return res;
  }

  // Re-verify non-overlap and `DEFAULT` vs `partition_interval` mutual
  // exclusion against the latest RYOW `PartitionDirectory` (catches concurrent
  // or same-transaction policy changes and overlapping sibling creations).
  if (req.partition_bound->is_default && parent->partition_policy.has_value() &&
      parent->partition_policy->partition_interval.is_set) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "cannot create DEFAULT partition on table with partition_interval "
        "enabled");
  }
  uint32_t default_sibling_to_fence = 0;
  auto dir = cat_view.GetPartitionDirectory(parent->table_id);
  if (dir != nullptr) {
    if (Status st = dir->ValidateNewBound(*req.partition_bound); !st.ok()) {
      return st;
    }

    // If a `DEFAULT` partition exists and we are creating a non-default
    // sibling, verify zero rows in `DEFAULT` match the new bound (`23514`) and
    // bump `DEFAULT`'s `schema_epoch` on commit so stale-snapshot `REPEATABLE
    // READ` writers targeting `DEFAULT` cleanly abort with `40001`.
    if (!req.partition_bound->is_default && dir->default_partition_id() != 0) {
      default_sibling_to_fence = dir->default_partition_id();
      auto def_res = cat_view.GetTableById(default_sibling_to_fence);
      if (!def_res.ok()) {
        return def_res.status();
      }
      if (Status st = VerifyDefaultPartitionHasNoMatchingRows(
              *def_res.value(), *parent, *req.partition_bound, ctx);
          !st.ok()) {
        return st;
      }
    }
  }

  // Create the concrete child table (allocates child `table_id`, `storage_id`,
  // child `replica_id` if `REPLICA`, and bumps `parent.topology_epoch`).
  auto child_res = catalog->CreateTableInTxn(req, txn);
  if (!child_res.ok()) {
    return child_res.status();
  }
  std::shared_ptr<const TableCatalogEntry> child = std::move(child_res).value();

  if (default_sibling_to_fence != 0) {
    txn->ddl_journal().RecordTableEpochMutation(
        default_sibling_to_fence, /*schema_mutated=*/true,
        /*replica_mutated=*/false, /*topology_mutated=*/false,
        /*storage_gen_mutated=*/false);
  }

  // Clone every logical parent index onto the brand-new empty child partition.
  std::vector<PrebuiltSidecarBackfill> prebuilts;
  for (const IndexCatalogEntry& pidx : parent->indexes) {
    // Re-read child from RYOW catalog before each index creation.
    auto fresh_child = cat_view.GetTableById(child->table_id);
    if (!fresh_child.ok()) {
      return fresh_child.status();
    }
    auto child_idx_req = BuildChildIndexRequestFromParent(
        *parent, *fresh_child.value(), pidx, cat_view);
    if (!child_idx_req.ok()) {
      return child_idx_req.status();
    }
    auto created_idx = CreateAndBackfillChildIndexInTxn(
        std::move(child_idx_req).value(), *fresh_child.value(),
        /*child_is_guaranteed_empty=*/true, pidx.is_constraint, ctx,
        &prebuilts);
    if (!created_idx.ok()) {
      return created_idx.status();
    }
  }

  DdlResult res;
  res.command_tag = "CREATE TABLE";
  res.extra_prebuilt_sidecar_backfills = std::move(prebuilts);
  return res;
}

Status ExecuteAttachPartitionInTxn(
    const TableCatalogEntry& parent, const ast::AlterTableAction& act,
    const DdlContext& ctx, std::vector<PrebuiltSidecarBackfill>* out_prebuilts) {
  Catalog* catalog = ctx.services.catalog;
  Transaction* txn = ctx.txn;
  const CatalogView cat_view = ctx.catalog_view();

  if (!act.partition_bound.has_value()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "ATTACH PARTITION requires FOR VALUES or DEFAULT");
  }

  auto child_res = cat_view.ResolveTable(act.partition_target.schema_name,
                                         act.partition_target.table_name);
  if (!child_res.ok()) {
    return child_res.status();
  }
  const std::shared_ptr<const TableCatalogEntry>& child = child_res.value();

  if (Status st = Catalog::CheckTableSnapshotCompatible(*child, *txn);
      !st.ok()) {
    return st;
  }
  if (Status st = catalog->CheckTableWriteCompatible(child->table_id, *txn);
      !st.ok()) {
    return st;
  }

  auto bound_res = Binder::ValidateAttachPartition(
      parent, *child, *act.partition_bound, cat_view);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  const PartitionBoundSpec bound = std::move(bound_res).value();

  // If attaching into a `TIERED` parent with `columnar_hot_replica = on` and
  // the child does not yet have a `READY` replica, online hot replica backfill
  // is required and therefore cannot run inside an explicit transaction block.
  const bool parent_is_tiered =
      (parent.columnar_mode == ColumnarStorageMode::TIERED);
  const bool parent_hot_replica = parent_is_tiered &&
                                  parent.columnar_options.has_value() &&
                                  parent.columnar_options->hot_replica;
  if (parent_hot_replica && !child->HasReadyColumnarReplica() &&
      ctx.in_explicit_txn) {
    return Status::Error(
        SqlState::ACTIVE_SQL_TRANSACTION,
        "ALTER TABLE ... ATTACH PARTITION into tiered table with "
        "columnar_hot_replica = on cannot run inside a transaction block");
  }

  auto dir = cat_view.GetPartitionDirectory(parent.table_id);

  // 1. If attaching a non-default partition and a `DEFAULT` sibling already
  //    exists, verify zero rows in `DEFAULT` match `bound` (`23514`) and bump
  //    `DEFAULT`'s `schema_epoch` on commit to fence stale-snapshot `REPEATABLE
  //    READ` writers targeting `DEFAULT`.
  uint32_t default_sibling_to_fence = 0;
  if (!bound.is_default && dir != nullptr && dir->default_partition_id() != 0) {
    default_sibling_to_fence = dir->default_partition_id();
    auto def_res = cat_view.GetTableById(default_sibling_to_fence);
    if (!def_res.ok()) {
      return def_res.status();
    }
    if (Status st = VerifyDefaultPartitionHasNoMatchingRows(
            *def_res.value(), parent, bound, ctx);
        !st.ok()) {
      return st;
    }
  }

  // 2. Prepare parent `CHECK` constraints and outgoing `FOREIGN KEY`s that
  //    must be verified over existing live rows of `child` in a single scan.
  auto key_indices_res = ResolvePartitionKeyIndicesByName(parent, *child);
  if (!key_indices_res.ok()) {
    return key_indices_res.status();
  }
  const std::vector<uint32_t>& key_indices = key_indices_res.value();
  const PartitionStrategy strategy = parent.partition_spec->strategy;

  const uint32_t child_user_cols = PartitionUserColCount(*child);
  std::vector<LogicalType> user_types;
  user_types.reserve(child_user_cols);
  for (uint32_t i = 0; i < child_user_cols; ++i) {
    user_types.push_back(child->columns[i].type);
  }

  struct CompiledCheckToVerify {
    std::string name;
    std::unique_ptr<PhysicalExpr> expr;
  };
  std::vector<CompiledCheckToVerify> checks_to_verify;
  std::vector<CheckConstraintDef> missing_parent_checks;

  for (const CheckConstraintDef& pchk : parent.check_constraints) {
    bool already_on_child = false;
    for (const CheckConstraintDef& cchk : child->check_constraints) {
      if (cchk.expr_sql == pchk.expr_sql) {
        already_on_child = true;
        break;
      }
    }
    if (!already_on_child) {
      auto ast_res = Parser::ParseExpr(pchk.expr_sql);
      if (!ast_res.ok()) {
        return ast_res.status();
      }
      auto bound_chk =
          Binder::BindTableCheckExpr(*child, *ast_res.value(), cat_view);
      if (!bound_chk.ok()) {
        return bound_chk.status();
      }
      auto phys_chk = LowerSimpleBoundExprToPhysical(*bound_chk.value());
      if (!phys_chk.ok()) {
        return phys_chk.status();
      }
      checks_to_verify.push_back(
          CompiledCheckToVerify{pchk.name, std::move(phys_chk).value()});
      CheckConstraintDef inherited = pchk;
      inherited.is_inherited = true;
      missing_parent_checks.push_back(std::move(inherited));
    }
  }

  struct FkToVerify {
    ForeignKeyConstraintDef def;
    std::vector<uint32_t> child_col_indices;
    std::shared_ptr<const TableCatalogEntry> ref_tbl;
  };
  std::vector<FkToVerify> fks_to_verify;
  std::vector<ForeignKeyConstraintDef> missing_parent_fks;

  for (const ForeignKeyConstraintDef& pfk : parent.foreign_keys) {
    std::vector<uint32_t> child_col_indices;
    std::vector<uint32_t> child_col_ids;
    child_col_indices.reserve(pfk.col_ids.size());
    child_col_ids.reserve(pfk.col_ids.size());
    for (uint32_t pcid : pfk.col_ids) {
      auto pidx = parent.FindColumnIndexById(pcid);
      if (!pidx.has_value()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "parent FK references missing column id");
      }
      auto cidx = child->FindColumnIndex(parent.columns[*pidx].name);
      if (!cidx.has_value()) {
        return Status::Errorf(
            SqlState::UNDEFINED_COLUMN,
            "partition child \"{}\" missing FK column \"{}\"",
            child->table_name, parent.columns[*pidx].name);
      }
      child_col_indices.push_back(*cidx);
      child_col_ids.push_back(child->columns[*cidx].col_id);
    }

    bool already_on_child = false;
    for (const ForeignKeyConstraintDef& cfk : child->foreign_keys) {
      if (cfk.ref_table_id == pfk.ref_table_id &&
          cfk.col_ids == child_col_ids && cfk.ref_col_ids == pfk.ref_col_ids &&
          cfk.on_delete == pfk.on_delete && cfk.on_update == pfk.on_update) {
        already_on_child = true;
        break;
      }
    }
    if (!already_on_child) {
      auto ref_res = cat_view.GetTableById(pfk.ref_table_id);
      if (!ref_res.ok()) {
        return ref_res.status();
      }
      ForeignKeyConstraintDef inherited = pfk;
      inherited.col_ids = child_col_ids;
      inherited.is_inherited = true;
      fks_to_verify.push_back(
          FkToVerify{inherited, std::move(child_col_indices), ref_res.value()});
      missing_parent_fks.push_back(std::move(inherited));
    }
  }

  // 3. Single-pass validation scan over `child`'s live rows: partition bound +
  //    missing parent `CHECK` constraints + missing parent outgoing `FK`s.
  ExecContext exec_ctx =
      BuildDdlExecContext(ctx, /*allow_parallel=*/false, txn->start_pg_usecs());
  exec_ctx.config.txn = txn;

  std::vector<std::string> enc_buf;
  std::vector<std::optional<std::string_view>> key_views;
  DataChunk one_row_chunk;
  if (!checks_to_verify.empty()) {
    one_row_chunk.Initialize(user_types, /*capacity=*/1);
  }

  Status scan_st = ScanConcreteTableRows(
      *child, txn, exec_ctx, [&](std::span<const Value> row) -> Status {
        EncodeRowPartitionKeys(row, key_indices, &enc_buf, &key_views);

        bool bound_ok = false;
        if (bound.is_default) {
          // For `ATTACH ... DEFAULT`, row must NOT match any existing
          // non-default sibling partition!
          bound_ok = (dir == nullptr) || (dir->RouteRow(key_views) == 0);
        } else {
          bound_ok = RowMatchesPartitionBound(strategy, bound, key_views);
        }
        if (!bound_ok) {
          return Status::Errorf(
              SqlState::CHECK_VIOLATION,
              "partition constraint for table \"{}\" is violated by some row",
              child->table_name);
        }

        if (!checks_to_verify.empty()) {
          one_row_chunk.Reset();
          for (uint32_t c = 0; c < child_user_cols; ++c) {
            one_row_chunk.data(c).SetValue(0, row[c]);
          }
          one_row_chunk.SetCardinality(1);

          for (const CompiledCheckToVerify& chk : checks_to_verify) {
            Vector res_vec(LogicalType{TypeId::BOOLEAN}, 1);
            if (Status st = ExpressionExecutor::Evaluate(
                    *chk.expr, one_row_chunk, &res_vec, &exec_ctx);
                !st.ok()) {
              return st;
            }
            if (!res_vec.IsNull(0) && !res_vec.GetBool(0)) {
              return Status::Errorf(
                  SqlState::CHECK_VIOLATION,
                  "check constraint \"{}\" of relation \"{}\" is violated by "
                  "some row",
                  chk.name, child->table_name);
            }
          }
        }

        for (const FkToVerify& fkv : fks_to_verify) {
          if (Status st = VerifyRowSatisfiesOutgoingFk(
                  *child, fkv.def.name, fkv.child_col_indices, *fkv.ref_tbl,
                  fkv.def.ref_col_ids, row, txn);
              !st.ok()) {
            return st;
          }
        }
        return Status::Ok();
      });
  if (!scan_st.ok()) {
    return scan_st;
  }

  // 4. Match existing unlinked child indexes or create+backfill missing parent
  //    indexes onto `child`.
  struct LinkedChildIndex {
    uint32_t child_index_id = 0;
    uint32_t parent_index_id = 0;
    bool parent_is_constraint = false;
  };
  std::vector<LinkedChildIndex> linked_index_pairs;
  std::unordered_set<uint32_t> claimed_child_idx_ids;

  for (const IndexCatalogEntry& pidx : parent.indexes) {
    auto cur_child_res = cat_view.GetTableById(child->table_id);
    if (!cur_child_res.ok()) {
      return cur_child_res.status();
    }
    const TableCatalogEntry& cur_child = *cur_child_res.value();

    uint32_t matched_cidx_id = 0;
    for (const IndexCatalogEntry& cidx : cur_child.indexes) {
      if (claimed_child_idx_ids.contains(cidx.index_id)) {
        continue;
      }
      if (ChildIndexMatchesParentIndex(parent, cur_child, pidx, cidx)) {
        matched_cidx_id = cidx.index_id;
        claimed_child_idx_ids.insert(cidx.index_id);
        break;
      }
    }

    if (matched_cidx_id != 0) {
      linked_index_pairs.push_back(LinkedChildIndex{
          matched_cidx_id, pidx.index_id, pidx.is_constraint});
      continue;
    }

    auto child_idx_req =
        BuildChildIndexRequestFromParent(parent, cur_child, pidx, cat_view);
    if (!child_idx_req.ok()) {
      return child_idx_req.status();
    }
    auto created = CreateAndBackfillChildIndexInTxn(
        std::move(child_idx_req).value(), cur_child,
        /*child_is_guaranteed_empty=*/false, pidx.is_constraint, ctx,
        out_prebuilts);
    if (!created.ok()) {
      return created.status();
    }
    claimed_child_idx_ids.insert(created.value().index_id);
  }

  // 5. Stage final attached metadata on `child` and bump `parent.topology_epoch`.
  auto final_child_res = cat_view.GetTableById(child->table_id);
  if (!final_child_res.ok()) {
    return final_child_res.status();
  }
  TableCatalogEntry updated_child = *final_child_res.value();
  updated_child.parent_table_id = parent.table_id;
  updated_child.partition_bound = bound;

  for (const LinkedChildIndex& link : linked_index_pairs) {
    for (IndexCatalogEntry& cidx : updated_child.indexes) {
      if (cidx.index_id == link.child_index_id) {
        cidx.parent_index_id = link.parent_index_id;
        cidx.is_constraint = cidx.is_constraint || link.parent_is_constraint;
        break;
      }
    }
  }

  // Mark existing matching child CHECKs as inherited and append missing ones.
  for (const CheckConstraintDef& pchk : parent.check_constraints) {
    for (CheckConstraintDef& cchk : updated_child.check_constraints) {
      if (cchk.expr_sql == pchk.expr_sql) {
        cchk.is_inherited = true;
      }
    }
  }
  std::unordered_set<std::string> used_check_names;
  for (const CheckConstraintDef& cchk : updated_child.check_constraints) {
    used_check_names.insert(cchk.name);
  }
  for (CheckConstraintDef chk : missing_parent_checks) {
    if (!used_check_names.insert(chk.name).second) {
      std::string base = chk.name;
      for (uint32_t s = 1;; ++s) {
        std::string cand = base + "_" + std::to_string(s);
        if (used_check_names.insert(cand).second) {
          chk.name = std::move(cand);
          break;
        }
      }
    }
    updated_child.check_constraints.push_back(std::move(chk));
  }

  // Mark existing matching child FKs as inherited and append missing ones.
  for (const ForeignKeyConstraintDef& pfk : parent.foreign_keys) {
    std::vector<uint32_t> child_col_ids;
    for (uint32_t pcid : pfk.col_ids) {
      auto pidx = parent.FindColumnIndexById(pcid);
      if (pidx.has_value()) {
        if (auto cidx = updated_child.FindColumnIndex(parent.columns[*pidx].name);
            cidx.has_value()) {
          child_col_ids.push_back(updated_child.columns[*cidx].col_id);
        }
      }
    }
    for (ForeignKeyConstraintDef& cfk : updated_child.foreign_keys) {
      if (cfk.ref_table_id == pfk.ref_table_id &&
          cfk.col_ids == child_col_ids && cfk.ref_col_ids == pfk.ref_col_ids &&
          cfk.on_delete == pfk.on_delete && cfk.on_update == pfk.on_update) {
        cfk.is_inherited = true;
      }
    }
  }
  std::unordered_set<std::string> used_fk_names;
  for (const ForeignKeyConstraintDef& cfk : updated_child.foreign_keys) {
    used_fk_names.insert(cfk.name);
  }
  for (ForeignKeyConstraintDef fk : missing_parent_fks) {
    fk.fk_id = updated_child.next_fk_id++;
    if (!used_fk_names.insert(fk.name).second) {
      std::string base = fk.name;
      for (uint32_t s = 1;; ++s) {
        std::string cand = base + "_" + std::to_string(s);
        if (used_fk_names.insert(cand).second) {
          fk.name = std::move(cand);
          break;
        }
      }
    }
    updated_child.foreign_keys.push_back(std::move(fk));
  }

  // Zero-copy `APPEND_ONLY` attach: keep the child's existing
  // `pax_ledger_artifact_id` and explicit `columnar_options` intact; when the
  // child has no explicit `order_by_col_ids` and the parent defines
  // `columnar_order_by`, remap parent's `order_by_col_ids` by column name onto
  // `updated_child.columns` (handling shifted physical `col_id`s cleanly).
  auto remap_parent_order_by = [&](ColumnarStorageOptions* dst) {
    if (!parent.columnar_options.has_value() ||
        parent.columnar_options->order_by_col_ids.empty()) {
      return;
    }
    std::vector<uint32_t> remapped_ids;
    std::vector<bool> remapped_desc;
    remapped_ids.reserve(parent.columnar_options->order_by_col_ids.size());
    remapped_desc.reserve(parent.columnar_options->order_by_desc.size());
    for (size_t i = 0; i < parent.columnar_options->order_by_col_ids.size();
         ++i) {
      const auto pidx = parent.FindColumnIndexById(
          parent.columnar_options->order_by_col_ids[i]);
      if (!pidx.has_value()) {
        continue;
      }
      const auto cidx =
          updated_child.FindColumnIndex(parent.columns[*pidx].name);
      if (!cidx.has_value()) {
        continue;
      }
      remapped_ids.push_back(updated_child.columns[*cidx].col_id);
      remapped_desc.push_back(i < parent.columnar_options->order_by_desc.size()
                                  ? parent.columnar_options->order_by_desc[i]
                                  : false);
    }
    dst->order_by_col_ids = std::move(remapped_ids);
    dst->order_by_desc = std::move(remapped_desc);
  };

  TableOverlayMutationFlags attach_flags;
  if (parent.columnar_mode == ColumnarStorageMode::APPEND_ONLY) {
    ColumnarStorageOptions child_opts =
        updated_child.columnar_options.value_or(ColumnarStorageOptions{});
    child_opts.hot_replica = false;
    if (child_opts.order_by_col_ids.empty()) {
      remap_parent_order_by(&child_opts);
    }
    updated_child.columnar_options = std::move(child_opts);
    updated_child.columnar_replica.reset();
  } else if (parent_is_tiered) {
    auto ledger_aid_res = catalog->AllocateSidecarArtifactId();
    if (!ledger_aid_res.ok()) {
      return ledger_aid_res.status();
    }
    updated_child.columnar_mode = ColumnarStorageMode::TIERED;
    updated_child.storage_tier = PartitionStorageTier::HOT;
    updated_child.pax_ledger_artifact_id = ledger_aid_res.value();

    ColumnarStorageOptions parent_tmpl =
        parent.columnar_options.value_or(ColumnarStorageOptions{});
    remap_parent_order_by(&parent_tmpl);
    if (!parent_hot_replica) {
      if (updated_child.HasReadyColumnarReplica()) {
        attach_flags.retired_sidecars.push_back(RetiredSidecarArtifact{
            SidecarKind::COLUMNAR_REPLICA,
            updated_child.columnar_replica->replica_id});
      }
      parent_tmpl.hot_replica = false;
      updated_child.columnar_options = std::move(parent_tmpl);
      updated_child.columnar_replica.reset();
    } else if (updated_child.HasReadyColumnarReplica()) {
      if (!updated_child.columnar_options.has_value()) {
        updated_child.columnar_options = std::move(parent_tmpl);
      }
      updated_child.columnar_options->hot_replica = true;
    } else {
      auto new_rid_res = catalog->AllocateSidecarArtifactId();
      if (!new_rid_res.ok()) {
        return new_rid_res.status();
      }
      const uint64_t new_rid = new_rid_res.value();
      parent_tmpl.hot_replica = true;
      updated_child.columnar_options = std::move(parent_tmpl);
      updated_child.columnar_replica = ColumnarReplicaRuntime{
          .replica_id = new_rid,
          .state = ColumnarReplicaState::READY,
      };

      if (ctx.services.columnar_manager != nullptr && ctx.txn_mgr != nullptr &&
          out_prebuilts != nullptr && !txn->HasMetaWrites() &&
          !txn->HasCommittedDataWrites()) {
        ChangeStream::Subscription pre_backfill_sub;
        if (ChangeStream* cs = ctx.txn_mgr->change_stream(); cs != nullptr) {
          pre_backfill_sub = cs->Subscribe({updated_child.table_id});
        }
        std::unique_ptr<Transaction> backfill_txn = ctx.txn_mgr->Begin(
            IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY,
            /*deferrable=*/false, ctx.conn_id);
        if (backfill_txn == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "ATTACH PARTITION hot replica backfill failed to open snapshot");
        }
        const uint64_t backfill_read_ts = backfill_txn->read_ts();

        auto child_for_backfill =
            std::make_shared<const TableCatalogEntry>(updated_child);
        Status build_st =
            ctx.services.columnar_manager->PrebuildReplicaSnapshotToDir(
                child_for_backfill, new_rid, backfill_read_ts,
                [&exec_ctx]() { return exec_ctx.CheckCancelled(); });
        ctx.txn_mgr->Abort(backfill_txn.get());
        backfill_txn.reset();
        if (!build_st.ok()) {
          return build_st;
        }

        PrebuiltSidecarBackfill prebuilt;
        prebuilt.kind = SidecarKind::COLUMNAR_REPLICA;
        prebuilt.table_id = updated_child.table_id;
        prebuilt.new_replica_id = new_rid;
        prebuilt.old_replica_id = 0;
        prebuilt.backfill_read_ts = backfill_read_ts;
        prebuilt.staging_dir =
            ctx.services.columnar_manager->ReplicaDirPath(new_rid);
        prebuilt.pre_backfill_sub = std::move(pre_backfill_sub);
        prebuilt.cleanup_on_destroy = true;
        out_prebuilts->push_back(std::move(prebuilt));
        attach_flags.prebuilt_columnar_replica_activated = true;
      }
    }
  }

  if (Status st = catalog->StageTableMutationInTxn(
          txn,
          std::make_shared<const TableCatalogEntry>(std::move(updated_child)),
          attach_flags);
      !st.ok()) {
    return st;
  }

  txn->ddl_journal().RecordTableEpochMutation(
      parent.table_id, /*schema_mutated=*/false, /*replica_mutated=*/false,
      /*topology_mutated=*/true, /*storage_gen_mutated=*/false);
  detail::RecordCaggDirtyPartitionBound(txn, catalog, parent,
                                        bound_res.value());
  if (default_sibling_to_fence != 0) {
    txn->ddl_journal().RecordTableEpochMutation(
        default_sibling_to_fence, /*schema_mutated=*/true,
        /*replica_mutated=*/false, /*topology_mutated=*/false,
        /*storage_gen_mutated=*/false);
  }
  return Status::Ok();
}

Status ExecuteDetachPartitionInTxn(const TableCatalogEntry& parent,
                                   const ast::AlterTableAction& act,
                                   const DdlContext& ctx) {
  Catalog* catalog = ctx.services.catalog;
  Transaction* txn = ctx.txn;
  const CatalogView cat_view = ctx.catalog_view();

  auto child_res = cat_view.ResolveTable(act.partition_target.schema_name,
                                         act.partition_target.table_name);
  if (!child_res.ok()) {
    return child_res.status();
  }
  const std::shared_ptr<const TableCatalogEntry>& child = child_res.value();

  if (Status st = Binder::ValidateDetachPartition(parent, *child); !st.ok()) {
    return st;
  }
  if (Status st = catalog->CheckTableWriteCompatible(child->table_id, *txn);
      !st.ok()) {
    return st;
  }

  TableCatalogEntry detached = *child;
  detached.parent_table_id = 0;
  detached.partition_bound.reset();
  for (IndexCatalogEntry& idx : detached.indexes) {
    idx.parent_index_id = 0;
  }
  for (CheckConstraintDef& chk : detached.check_constraints) {
    chk.is_inherited = false;
  }
  for (ForeignKeyConstraintDef& fk : detached.foreign_keys) {
    fk.is_inherited = false;
  }

  // On `DETACH` of a `HOT` `TIERED` child, convert standalone mode back to
  // `REPLICA` (if it carries an active hot replica) or `NONE`, and retire the
  // unused cold ledger artifact directory.
  TableOverlayMutationFlags detach_flags;
  if (detached.columnar_mode == ColumnarStorageMode::TIERED) {
    if (detached.pax_ledger_artifact_id != 0) {
      detach_flags.retired_sidecars.push_back(RetiredSidecarArtifact{
          SidecarKind::COLUMNAR_REPLICA, detached.pax_ledger_artifact_id});
      detached.pax_ledger_artifact_id = 0;
    }
    detached.storage_tier = PartitionStorageTier::HOT;
    if (detached.HasReadyColumnarReplica()) {
      detached.columnar_mode = ColumnarStorageMode::REPLICA;
      if (!detached.columnar_options.has_value()) {
        detached.columnar_options = ColumnarStorageOptions{};
      }
      detached.columnar_options->hot_replica = false;
    } else {
      detached.columnar_mode = ColumnarStorageMode::NONE;
      detached.columnar_options.reset();
      detached.columnar_replica.reset();
    }
  }

  if (Status st = catalog->StageTableMutationInTxn(
          txn, std::make_shared<const TableCatalogEntry>(std::move(detached)),
          detach_flags);
      !st.ok()) {
    return st;
  }

  txn->ddl_journal().RecordTableEpochMutation(
      parent.table_id, /*schema_mutated=*/false, /*replica_mutated=*/false,
      /*topology_mutated=*/true, /*storage_gen_mutated=*/false);
  // Intentionally do NOT emit a CAGG dirty marker on `DETACH PARTITION`:
  // archival partition detachment preserves already-materialized rollups in
  // `pg_rocksql_internal.__cagg_<mv_id>` (operators wanting to recompute a
  // detached range can invoke `rocksql_refresh_continuous_aggregate`).
  return Status::Ok();
}

Result<DdlResult> ExecuteCreateIndexOnPartitionedParentInTxn(
    const CreateIndexRequest& req, const TableCatalogEntry& parent,
    const DdlContext& ctx) {
  Catalog* catalog = ctx.services.catalog;
  Transaction* txn = ctx.txn;
  const CatalogView cat_view = ctx.catalog_view();

  const IndexAmDescriptor& am = GetIndexAmDescriptor(req.access_method);
  if (am.sidecar_kind.has_value() && ctx.in_explicit_txn) {
    return Status::Errorf(
        SqlState::ACTIVE_SQL_TRANSACTION,
        "CREATE INDEX USING {} cannot run inside a transaction block",
        am.sql_name);
  }

  // Short-circuit `IF NOT EXISTS` before allocating parent index ID.
  if (auto existing =
          cat_view.GetIndex(req.schema_name, req.index_name);
      existing.ok()) {
    if (req.if_not_exists) {
      return DdlResult{.command_tag = "CREATE INDEX"};
    }
    return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                          "relation \"{}\" already exists", req.index_name);
  }

  // 1. Stage logical template index on `parent` (zero physical storage / zero
  //    sidecar artifact allocation on parent).
  CreateIndexRequest parent_req = req;
  parent_req.sidecar_artifact_id = 0;
  auto parent_idx_res =
      catalog->CreateIndexInTxn(parent_req, txn, ctx.services.activity);
  if (!parent_idx_res.ok()) {
    return parent_idx_res.status();
  }
  const IndexCatalogEntry parent_idx = std::move(parent_idx_res).value();

  // 2. Cascade index creation and backfill to every existing child partition.
  std::vector<PrebuiltSidecarBackfill> prebuilts;
  const std::vector<uint32_t> child_ids =
      cat_view.GetChildPartitionIds(parent.table_id);

  for (uint32_t cid : child_ids) {
    auto child_res = cat_view.GetTableById(cid);
    if (!child_res.ok()) {
      return child_res.status();
    }
    const TableCatalogEntry& child = *child_res.value();

    auto child_req_res =
        BuildChildIndexRequestFromParent(parent, child, parent_idx, cat_view);
    if (!child_req_res.ok()) {
      return child_req_res.status();
    }
    auto cidx_res = CreateAndBackfillChildIndexInTxn(
        std::move(child_req_res).value(), child,
        /*child_is_guaranteed_empty=*/false, /*mark_as_constraint=*/false, ctx,
        &prebuilts);
    if (!cidx_res.ok()) {
      return cidx_res.status();
    }
  }

  DdlResult res;
  res.command_tag = "CREATE INDEX";
  res.extra_prebuilt_sidecar_backfills = std::move(prebuilts);
  return res;
}

Status ExecuteDropIndexOnPartitionedParentInTxn(
    const IndexCatalogEntry& parent_idx, const TableCatalogEntry& parent,
    const DdlContext& ctx) {
  Catalog* catalog = ctx.services.catalog;
  Transaction* txn = ctx.txn;
  const CatalogView cat_view = ctx.catalog_view();

  if (parent_idx.is_constraint) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot drop index \"{}\" because constraint \"{}\" on table \"{}\" "
        "requires it",
        parent_idx.index_name, parent_idx.index_name, parent.table_name);
  }

  for (uint32_t cid : cat_view.GetChildPartitionIds(parent.table_id)) {
    auto child_res = cat_view.GetTableById(cid);
    if (!child_res.ok()) {
      return child_res.status();
    }
    for (const IndexCatalogEntry& cidx : child_res.value()->indexes) {
      if (cidx.parent_index_id == parent_idx.index_id) {
        if (Status st = catalog->DropIndexInTxn(
                cidx.schema_name, cidx.index_name, /*if_exists=*/false, txn);
            !st.ok()) {
          return st;
        }
      }
    }
  }

  return catalog->DropIndexInTxn(parent_idx.schema_name, parent_idx.index_name,
                                 /*if_exists=*/false, txn);
}

Status ExecuteAlterParentRelOptionsInTxn(
    const TableCatalogEntry& parent, const ast::AlterTableAction& act,
    const DdlContext& ctx, bool pure_reloptions_stmt,
    const std::function<Status(const TableCatalogEntry&,
                               const ast::AlterTableAction&)>& apply_to_child) {
  Catalog* catalog = ctx.services.catalog;
  Transaction* txn = ctx.txn;
  const CatalogView cat_view = ctx.catalog_view();

  const bool is_reset =
      (act.kind == ast::AlterTableActionKind::RESET_RELOPTIONS);
  auto opts_res =
      Binder::BindTableStorageOptions(act.storage_options, is_reset);
  if (!opts_res.ok()) {
    return opts_res.status();
  }
  const BoundTableStorageOptions& opts = opts_res.value();

  const ColumnarStorageMode current_mode = parent.columnar_mode;
  if (current_mode == ColumnarStorageMode::APPEND_ONLY &&
      opts.columnar_replica.has_value()) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "columnar_replica cannot be used on an append_only (USING pax) table");
  }

  ColumnarStorageMode target_mode = current_mode;
  if (opts.columnar_mode.has_value()) {
    target_mode = *opts.columnar_mode;
  } else if (opts.columnar_replica.has_value()) {
    if (current_mode == ColumnarStorageMode::TIERED && !is_reset) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "columnar_replica cannot be used on a columnar_mode = 'tiered' "
          "table; use columnar_hot_replica or columnar_mode instead");
    }
    target_mode = *opts.columnar_replica ? ColumnarStorageMode::REPLICA
                                         : ColumnarStorageMode::NONE;
  }

  // Reject cross-family `columnar_mode` transitions to/from `APPEND_ONLY`.
  if ((current_mode == ColumnarStorageMode::APPEND_ONLY) !=
      (target_mode == ColumnarStorageMode::APPEND_ONLY)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot convert columnar_mode to or from 'append_only' (USING pax)");
  }

  if (opts.columnar_hot_replica.has_value() &&
      target_mode != ColumnarStorageMode::TIERED && !is_reset) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "columnar_hot_replica is only valid when columnar_mode = 'tiered'");
  }

  // Enforce mode-family transition preconditions across all children before
  // staging any parent metadata.
  if (current_mode == ColumnarStorageMode::TIERED &&
      target_mode != ColumnarStorageMode::TIERED) {
    for (uint32_t cid : cat_view.GetChildPartitionIds(parent.table_id)) {
      auto child_res = cat_view.GetTableById(cid);
      if (!child_res.ok()) {
        return child_res.status();
      }
      if (child_res.value()->IsTieredCold()) {
        return Status::Errorf(
            SqlState::FEATURE_NOT_SUPPORTED,
            "cannot change columnar_mode from 'tiered' while partition \"{}\" "
            "is in 'cold' tier; thaw cold partitions to 'hot' first",
            child_res.value()->table_name);
      }
    }
  }
  if (current_mode != ColumnarStorageMode::TIERED &&
      target_mode == ColumnarStorageMode::TIERED) {
    if (!parent.indexes.empty()) {
      return Status::Errorf(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot enable columnar_mode = 'tiered' on table \"{}\" while "
          "secondary indexes or non-PRIMARY KEY UNIQUE constraints exist",
          parent.table_name);
    }
    for (uint32_t cid : cat_view.GetChildPartitionIds(parent.table_id)) {
      auto child_res = cat_view.GetTableById(cid);
      if (!child_res.ok()) {
        return child_res.status();
      }
      if (!child_res.value()->indexes.empty()) {
        return Status::Errorf(
            SqlState::FEATURE_NOT_SUPPORTED,
            "cannot enable columnar_mode = 'tiered' on table \"{}\" while "
            "partition \"{}\" has secondary indexes or non-PRIMARY KEY UNIQUE "
            "constraints",
            parent.table_name, child_res.value()->table_name);
      }
    }
  }

  const bool touches_heavy_columnar =
      opts.columnar_replica.has_value() || opts.columnar_mode.has_value() ||
      opts.columnar_compression.has_value() ||
      opts.columnar_row_group_rows.has_value() ||
      opts.columnar_hot_replica.has_value();
  const bool touches_order_by = opts.columnar_order_by.has_value();

  const bool is_append_only_metadata_only =
      (current_mode == ColumnarStorageMode::APPEND_ONLY &&
       target_mode == ColumnarStorageMode::APPEND_ONLY);
  if (touches_heavy_columnar && !is_append_only_metadata_only &&
      ctx.in_explicit_txn) {
    return Status::Error(
        SqlState::ACTIVE_SQL_TRANSACTION,
        "ALTER TABLE SET/RESET (columnar_replica ...) cannot run inside a "
        "transaction block");
  }

  // Enforce mutual exclusion between `partition_interval` and an existing
  // `DEFAULT` partition against live RYOW topology.
  if (!is_reset && opts.partition_interval.has_value()) {
    if (auto dir = cat_view.GetPartitionDirectory(parent.table_id);
        dir != nullptr && dir->default_partition_id() != 0) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "cannot enable partition_interval while table has a DEFAULT "
          "partition");
    }
  }

  // 1. Update logical parent template options ONLY (keeping `replica_id = 0`
  //    and emitting ZERO `SidecarDdlOp` for the parent!).
  TableCatalogEntry updated = parent;
  if (Status st = Binder::ApplyPartitionPolicyOptions(
          updated.is_partitioned, updated.partition_spec, updated.columns,
          target_mode, opts, is_reset, &updated.partition_policy);
      !st.ok()) {
    return st;
  }

  if (opts.toast_threshold.has_value()) {
    updated.toast_options.toast_threshold = *opts.toast_threshold;
  }
  if (opts.toast_compression.has_value()) {
    updated.toast_options.compression = *opts.toast_compression;
  }

  if (touches_heavy_columnar || touches_order_by) {
    const bool currently_has_opts = parent.columnar_options.has_value();
    const bool target_has_opts = (target_mode != ColumnarStorageMode::NONE);

    if (!is_reset && !target_has_opts &&
        (opts.columnar_compression.has_value() ||
         opts.columnar_row_group_rows.has_value() || touches_order_by)) {
      if (touches_order_by) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "columnar_order_by requires columnar_mode != 'none' (or "
            "columnar_replica = on)");
      }
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "cannot configure columnar_compression or columnar_row_group_rows "
          "when columnar_replica is disabled; specify columnar_replica = on");
    }

    updated.columnar_replica.reset();  // Parent template never hosts a replica.
    if (!target_has_opts) {
      updated.columnar_mode = ColumnarStorageMode::NONE;
      updated.columnar_options.reset();
    } else {
      updated.columnar_mode = target_mode;
      ColumnarStorageOptions col_opts =
          updated.columnar_options.value_or(ColumnarStorageOptions{});
      if (target_mode == ColumnarStorageMode::TIERED) {
        if (opts.columnar_hot_replica.has_value()) {
          col_opts.hot_replica = *opts.columnar_hot_replica;
        } else if (current_mode != ColumnarStorageMode::TIERED) {
          col_opts.hot_replica = false;
        }
      } else {
        col_opts.hot_replica = false;
      }
      if (opts.columnar_compression.has_value()) {
        col_opts.compression = *opts.columnar_compression;
      } else if (!currently_has_opts) {
        col_opts.compression = ColumnarCompression::ZSTD;
      }
      if (opts.columnar_row_group_rows.has_value()) {
        col_opts.row_group_target_rows = *opts.columnar_row_group_rows;
      } else if (!currently_has_opts) {
        col_opts.row_group_target_rows = 65536u;
      }
      if (touches_order_by) {
        if (is_reset) {
          col_opts.order_by_col_ids.clear();
          col_opts.order_by_desc.clear();
        } else {
          auto ob_res = Binder::ResolveColumnarOrderBySpec(
              *opts.columnar_order_by, parent.columns);
          if (!ob_res.ok()) {
            return ob_res.status();
          }
          col_opts.order_by_col_ids = std::move(ob_res.value().first);
          col_opts.order_by_desc = std::move(ob_res.value().second);
        }
      }
      updated.columnar_options = std::move(col_opts);
    }
  }

  TableOverlayMutationFlags flags;
  flags.replica_only = pure_reloptions_stmt;
  if (Status st = catalog->StageTableMutationInTxn(
          txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
          flags);
      !st.ok()) {
    return st;
  }

  // 2. Strip parent-only lifecycle policy options before propagating remaining
  //    options (`toast_*`, `columnar_*`) to existing child partitions so pure
  //    policy reconfigurations never touch or fail on concrete child tables.
  ast::AlterTableAction child_act;
  child_act.kind = act.kind;
  child_act.storage_options.reserve(act.storage_options.size());
  for (const ast::TableStorageOption& opt : act.storage_options) {
    std::string key;
    key.reserve(opt.key.size());
    for (char ch : opt.key) {
      key.push_back(text_utils::ToLowerAscii(ch));
    }
    if (key == "partition_interval" || key == "retention" ||
        key == "partition_precreate" || key == "columnar_tier_after") {
      continue;
    }
    child_act.storage_options.push_back(opt);
  }

  if (apply_to_child && !child_act.storage_options.empty()) {
    for (uint32_t cid : cat_view.GetChildPartitionIds(parent.table_id)) {
      auto child_res = cat_view.GetTableById(cid);
      if (!child_res.ok()) {
        return child_res.status();
      }
      const TableCatalogEntry& child = *child_res.value();

      // When propagating pure `columnar_order_by` (not enabling columnar on
      // children), skip any child whose effective columnar mode is `NONE`
      // without failing, while still propagating any sibling `toast_*` options.
      const ast::AlterTableAction* act_for_child = &child_act;
      ast::AlterTableAction filtered_child_act;
      if (!touches_heavy_columnar && touches_order_by &&
          child.columnar_mode == ColumnarStorageMode::NONE) {
        filtered_child_act.kind = child_act.kind;
        for (const ast::TableStorageOption& opt : child_act.storage_options) {
          std::string key;
          key.reserve(opt.key.size());
          for (char ch : opt.key) {
            key.push_back(text_utils::ToLowerAscii(ch));
          }
          if (key == "columnar_order_by") {
            continue;
          }
          filtered_child_act.storage_options.push_back(opt);
        }
        if (filtered_child_act.storage_options.empty()) {
          continue;
        }
        act_for_child = &filtered_child_act;
      }

      if (Status st = apply_to_child(child, *act_for_child); !st.ok()) {
        return st;
      }
    }
  }
  if (Status st = txn->CommitStatement(); !st.ok()) {
    return st;
  }

  return Status::Ok();
}

}  // namespace rocksql::ddl
