// =============================================================================
// ddl/alter_table_columns.cpp — ADD / DROP / ALTER COLUMN TYPE Handlers
// =============================================================================
//
// Implements column-evolution `ALTER TABLE` actions:
//   - `HandleAddColumn`: O(1) metadata-only fast path (`missing_default_value`
//     + `schema_history`) and streaming rewrite fallback for volatile/SERIAL/
//     IDENTITY/PK additions.
//   - `HandleDropColumn`: O(1) metadata-only fast path with index-id remapping
//     and streaming rewrite fallback for PK/constraint-referencing drops.
//   - `HandleAlterColumnType`: `USING` expression binding, implicit cast
//     coercion, streaming validation/rewrite, and dependent index rebuild.
// =============================================================================

#include "ddl/alter_table_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "catalog/index_am.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/obs/logging.hpp"
#include "ddl/ddl_context.hpp"
#include "execution/exec_context.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "plan/physical_expr.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql::ddl::alter_detail {

Status HandleAddColumn(const TableCatalogEntry& cur,
                       const ast::AlterTableAction& act, Catalog* catalog,
                       Transaction* txn, const ExecContext* exec_ctx,
                       AlterTableExecStats* stats,
                       const ChildAddColumnOverrides* child_overrides) {
  const bool is_inherited_child =
      (child_overrides != nullptr && child_overrides->is_inherited_child);
  const uint32_t inherited_identity_seq_id =
      is_inherited_child ? child_overrides->inherited_identity_seq_id : 0u;
  const bool has_inherited_serial =
      is_inherited_child &&
      !child_overrides->inherited_serial_default_sql.empty();
  const ast::ColumnSpec& spec = act.column_spec;
  if (spec.name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "column name cannot be empty");
  }
  if (spec.name == Catalog::kHiddenRowIdColumnName) {
    return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                         "column name \"_rowid\" is reserved");
  }

  if (cur.FindColumnIndex(spec.name).has_value()) {
    if (act.if_not_exists) {
      return Status::Ok();
    }
    return Status::Errorf(SqlState::DUPLICATE_COLUMN,
                          "column \"{}\" of relation \"{}\" already exists",
                          spec.name, cur.table_name);
  }

  if (spec.is_primary_key && !cur.has_hidden_rowid &&
      !cur.pk_col_indices.empty()) {
    return Status::Errorf(SqlState::INVALID_TABLE_DEFINITION,
                          "multiple primary keys for table \"{}\" are not "
                          "allowed",
                          cur.table_name);
  }

  const CatalogView cat_view = exec_ctx->CatalogView();
  auto resolved_type_res = Binder::ResolveTypeRef(spec.type_ref, cat_view);
  if (!resolved_type_res.ok()) {
    return resolved_type_res.status();
  }
  const LogicalType col_type = std::move(resolved_type_res).value();

  if ((spec.is_serial || spec.identity != IdentityKind::NONE) &&
      col_type.id != TypeId::INT4 && col_type.id != TypeId::INT8) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "identity or serial column \"{}\" must have integer or bigint type",
        spec.name);
  }

  if (Status st =
          GuardPostSnapshotWrites(*catalog, cur.table_id, *txn, "ADD COLUMN");
      !st.ok()) {
    return st;
  }

  // Guard referenced parent tables for inline `REFERENCES` under RR/SER,
  // honoring `cat_view`'s explicit `search_path` via `CatalogView::ResolveTable`.
  for (const ast::ForeignKeySpec& fk_spec : spec.foreign_keys) {
    if (fk_spec.ref_schema == "pg_catalog") {
      continue;
    }
    auto p_res = cat_view.ResolveTable(fk_spec.ref_schema, fk_spec.ref_table);
    if (p_res.ok() && p_res.value()->table_id != cur.table_id) {
      if (Status st = GuardPostSnapshotWrites(*catalog, p_res.value()->table_id,
                                              *txn, "ADD COLUMN REFERENCES");
          !st.ok()) {
        return st;
      }
    }
  }

  // Create transactional sequence first if `SERIAL` or `IDENTITY`, or bind
  // `GENERATED ALWAYS AS (...) STORED` / `DEFAULT` expression.
  std::optional<SequenceCatalogEntry> created_seq;
  std::string effective_default_sql = spec.default_expr_sql;
  std::unique_ptr<BoundExpr> bound_default;
  std::unique_ptr<BoundExpr> bound_generated;
  std::vector<uint32_t> generated_ref_col_ids;

  std::unique_ptr<ast::Expr> parsed_inherited_serial_expr;
  if (spec.generated_kind != GeneratedKind::NONE) {
    if (spec.generated_expr == nullptr) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "generated column \"" + spec.name + "\" missing expression");
    }
    auto gen_res = Binder::BindTableGeneratedExpr(
        cur, ColumnBinding::kInvalidTableIndex, col_type, *spec.generated_expr,
        cat_view, &generated_ref_col_ids);
    if (!gen_res.ok()) {
      return gen_res.status();
    }
    bound_generated = std::move(gen_res).value();
  } else if (inherited_identity_seq_id != 0) {
    // Cascaded `IDENTITY` column onto a child partition: PostgreSQL keeps
    // `IDENTITY` ownership strictly on the partitioned parent (`identity ==
    // NONE`, `identity_seq_id == 0` on children) while backfilling existing
    // child rows from the parent's newly created identity sequence.
  } else if (has_inherited_serial) {
    // Cascaded `SERIAL` column onto a child partition: share the parent's
    // newly created sequence via `DEFAULT nextval(...)` rather than allocating
    // a duplicate per-child sequence.
    effective_default_sql = child_overrides->inherited_serial_default_sql;
    auto expr_res = Parser::ParseExpr(effective_default_sql);
    if (!expr_res.ok()) {
      return expr_res.status();
    }
    parsed_inherited_serial_expr = std::move(expr_res).value();
    auto bind_res = Binder::BindColumnDefaultExpr(*parsed_inherited_serial_expr,
                                                  col_type, cat_view);
    if (!bind_res.ok()) {
      return bind_res.status();
    }
    bound_default = std::move(bind_res).value();
  } else if (spec.is_serial || spec.identity != IdentityKind::NONE) {
    CreateSequenceRequest sreq;
    sreq.schema_name = cur.schema_name;
    sreq.data_type = col_type;
    sreq.seq_name =
        PickAutoName({}, cur.table_name + "_" + spec.name + "_seq",
                     /*check_relation_ns=*/true, cat_view, cur.schema_name);

    if (spec.identity != IdentityKind::NONE &&
        spec.identity_options.has_value()) {
      const ast::SequenceOptions& opts = *spec.identity_options;
      if (opts.increment.has_value()) {
        sreq.increment = *opts.increment;
      }
      sreq.min_value = opts.min_value;
      sreq.max_value = opts.max_value;
      sreq.start_value = opts.start_value;
      if (opts.cache_size.has_value()) {
        sreq.cache_size = *opts.cache_size;
      }
      if (opts.cycle.has_value()) {
        sreq.cycle = *opts.cycle;
      }
    }

    auto seq_res = catalog->CreateSequenceInTxn(sreq, txn);
    if (!seq_res.ok()) {
      return seq_res.status();
    }
    created_seq = std::move(seq_res).value();

    if (spec.is_serial) {
      effective_default_sql =
          FormatSerialNextvalSql(cur.schema_name, created_seq->seq_name);
      auto expr_res = Parser::ParseExpr(effective_default_sql);
      if (!expr_res.ok()) {
        return expr_res.status();
      }
      auto bind_res =
          Binder::BindColumnDefaultExpr(*expr_res.value(), col_type, cat_view);
      if (!bind_res.ok()) {
        return bind_res.status();
      }
      bound_default = std::move(bind_res).value();
    }
  } else if (spec.default_expr != nullptr) {
    auto bind_res =
        Binder::BindColumnDefaultExpr(*spec.default_expr, col_type, cat_view);
    if (!bind_res.ok()) {
      return bind_res.status();
    }
    bound_default = std::move(bind_res).value();
  }

  // Construct the new `TableCatalogEntry` inserting the new column at
  // `insert_pos = UserColCount(cur)` (strictly before trailing `_rowid`).
  const size_t old_user_cnt = UserColCount(cur);
  const uint32_t insert_pos = static_cast<uint32_t>(old_user_cnt);

  TableCatalogEntry updated = cur;
  ColumnDef new_col(updated.next_col_id++, spec.name, col_type,
                    spec.nullable && !spec.is_primary_key && !spec.is_serial &&
                        spec.identity == IdentityKind::NONE &&
                        inherited_identity_seq_id == 0 &&
                        !has_inherited_serial);
  new_col.identity =
      (inherited_identity_seq_id != 0) ? IdentityKind::NONE : spec.identity;
  if (inherited_identity_seq_id == 0 && spec.identity != IdentityKind::NONE &&
      created_seq.has_value()) {
    new_col.identity_seq_id = created_seq->seq_id;
  } else if (spec.generated_kind != GeneratedKind::NONE) {
    new_col.generated_kind = spec.generated_kind;
    new_col.generated_expr_sql = spec.generated_expr_sql;
    new_col.generated_ref_col_ids = generated_ref_col_ids;
  } else if (!effective_default_sql.empty()) {
    new_col.default_expr_sql = effective_default_sql;
    if (has_inherited_serial && parsed_inherited_serial_expr != nullptr) {
      new_col.default_seq_refs = Binder::ExtractDefaultSequenceRefs(
          *parsed_inherited_serial_expr, cat_view);
    } else if (spec.is_serial && created_seq.has_value()) {
      new_col.default_seq_refs = {DefaultSequenceRef{
          created_seq->seq_id,
          created_seq->schema_name,
          created_seq->seq_name,
      }};
    } else if (spec.default_expr != nullptr) {
      new_col.default_seq_refs =
          Binder::ExtractDefaultSequenceRefs(*spec.default_expr, cat_view);
    }
  }

  if (updated.has_hidden_rowid) {
    updated.columns.insert(
        updated.columns.begin() + static_cast<std::ptrdiff_t>(insert_pos),
        std::move(new_col));
    if (spec.is_primary_key) {
      updated.columns.pop_back();
      updated.has_hidden_rowid = false;
      updated.pk_col_indices = {insert_pos};
    } else {
      updated.pk_col_indices = {
          static_cast<uint32_t>(updated.columns.size() - 1)};
    }
  } else {
    updated.columns.push_back(std::move(new_col));
  }

  // Resolve inline `PRIMARY KEY` constraint name if specified.
  auto used_names = CollectTableConstraintNames(cur);
  if (spec.is_primary_key) {
    std::string pk_name = spec.pk_constraint_name;
    if (!pk_name.empty()) {
      if (used_names.contains(pk_name)) {
        return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                              "constraint \"{}\" for relation \"{}\" already "
                              "exists",
                              pk_name, cur.table_name);
      }
      if (RelationNameExists(cat_view, cur.schema_name, pk_name)) {
        return Status::Errorf(SqlState::DUPLICATE_TABLE,
                              "relation \"{}\" already exists", pk_name);
      }
    } else {
      pk_name =
          PickAutoName(used_names, cur.table_name + "_pkey",
                       /*check_relation_ns=*/true, cat_view, cur.schema_name);
    }
    used_names.insert(pk_name);
    updated.pk_constraint_name = std::move(pk_name);
  }

  // Attach inline `UNIQUE` constraint index if requested.
  if (spec.is_unique) {
    std::string uname = spec.unique_constraint_name;
    if (!uname.empty()) {
      if (used_names.contains(uname)) {
        return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                              "constraint \"{}\" for relation \"{}\" already "
                              "exists",
                              uname, cur.table_name);
      }
      if (RelationNameExists(cat_view, cur.schema_name, uname)) {
        return Status::Errorf(SqlState::DUPLICATE_TABLE,
                              "relation \"{}\" already exists", uname);
      }
    } else {
      uname =
          PickAutoName(used_names, cur.table_name + "_" + spec.name + "_key",
                       /*check_relation_ns=*/true, cat_view, cur.schema_name);
    }
    used_names.insert(uname);
    updated.indexes.emplace_back(
        /*iid=*/0, updated.table_id, updated.schema_name, std::move(uname),
        /*unique=*/true, std::vector<IndexColumnDef>{{insert_pos, false}},
        /*created_ts=*/0, /*constraint=*/true);
  }

  // Bind and attach inline `CHECK` constraints on the new column.
  std::vector<std::unique_ptr<BoundExpr>> new_checks_bound;
  std::vector<std::string> new_check_names;
  for (size_t ci = 0; ci < spec.checks.size(); ++ci) {
    const ast::CheckConstraintSpec& chk = spec.checks[ci];
    std::string cname = chk.name;
    if (cname.empty() && is_inherited_child &&
        ci < child_overrides->inherited_check_names.size()) {
      const std::string& parent_cname =
          child_overrides->inherited_check_names[ci];
      cname =
          PickAutoName(used_names, parent_cname,
                       /*check_relation_ns=*/false, cat_view, cur.schema_name);
    } else if (!cname.empty()) {
      if (used_names.contains(cname)) {
        return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                              "constraint \"{}\" for relation \"{}\" already "
                              "exists",
                              cname, cur.table_name);
      }
    } else {
      cname =
          PickAutoName(used_names, cur.table_name + "_" + spec.name + "_check",
                       /*check_relation_ns=*/false, cat_view, cur.schema_name);
    }
    used_names.insert(cname);

    auto bound_c = Binder::BindTableCheckExpr(updated, *chk.expr, cat_view);
    if (!bound_c.ok()) {
      return bound_c.status();
    }
    new_checks_bound.push_back(std::move(bound_c).value());
    new_check_names.push_back(cname);
    CheckConstraintDef cdef{std::move(cname), chk.expr_sql};
    cdef.is_inherited = is_inherited_child;
    updated.check_constraints.push_back(std::move(cdef));
  }

  // Validate and attach inline `REFERENCES` FKs on the new column.
  std::vector<ForeignKeyConstraintDef> new_fks;
  for (size_t fi = 0; fi < spec.foreign_keys.size(); ++fi) {
    const ast::ForeignKeySpec& fk_spec = spec.foreign_keys[fi];
    auto fk_res =
        Binder::ValidateAndBuildAlterForeignKey(updated, fk_spec, cat_view);
    if (!fk_res.ok()) {
      return fk_res.status();
    }
    ForeignKeyConstraintDef fk = std::move(fk_res).value();
    if (fk_spec.name.empty() && is_inherited_child &&
        fi < child_overrides->inherited_fk_names.size() &&
        !used_names.contains(child_overrides->inherited_fk_names[fi])) {
      fk.name = child_overrides->inherited_fk_names[fi];
      used_names.insert(fk.name);
    }
    fk.fk_id = updated.next_fk_id++;
    fk.is_inherited = is_inherited_child;
    new_fks.push_back(fk);
    updated.foreign_keys.push_back(std::move(fk));
  }

  std::vector<LogicalType> upd_full_types;
  std::vector<uint32_t> upd_full_indices;
  std::vector<LogicalType> upd_user_types;
  BuildTableTypes(updated, &upd_full_types, &upd_full_indices, &upd_user_types);

  const bool col_not_null = !updated.columns[insert_pos].nullable;
  const std::string final_col_name = spec.name;

  // Pre-lower `bound_default` and `new_checks_bound` once before the metadata
  // fast path or streaming row rewrite so row loops never re-lower expressions.
  std::unique_ptr<PhysicalExpr> phys_default;
  if (bound_default != nullptr) {
    auto phys_def_res = LowerSimpleBoundExprToPhysical(*bound_default);
    if (!phys_def_res.ok()) {
      return phys_def_res.status();
    }
    phys_default = std::move(phys_def_res).value();
  }

  std::unique_ptr<PhysicalExpr> phys_generated;
  if (bound_generated != nullptr) {
    auto phys_gen_res = LowerSimpleBoundExprToPhysical(*bound_generated);
    if (!phys_gen_res.ok()) {
      return phys_gen_res.status();
    }
    phys_generated = std::move(phys_gen_res).value();
  }

  std::vector<LogicalType> cur_full_types;
  std::vector<uint32_t> cur_full_indices;
  std::vector<LogicalType> cur_user_types;
  BuildTableTypes(cur, &cur_full_types, &cur_full_indices, &cur_user_types);

  std::vector<std::unique_ptr<PhysicalExpr>> new_checks_phys;
  new_checks_phys.reserve(new_checks_bound.size());
  for (const auto& bound_chk : new_checks_bound) {
    auto phys_chk_res = LowerSimpleBoundExprToPhysical(*bound_chk);
    if (!phys_chk_res.ok()) {
      return phys_chk_res.status();
    }
    new_checks_phys.push_back(std::move(phys_chk_res).value());
  }

  // =========================================================================
  // Fast Path: O(1) Metadata-Only `ADD COLUMN` (Zero `cf_data` Row Writes)
  // =========================================================================
  const bool instant_eligible_semantics =
      !spec.is_primary_key && !spec.is_serial &&
      spec.identity == IdentityKind::NONE && inherited_identity_seq_id == 0 &&
      !has_inherited_serial && spec.generated_kind == GeneratedKind::NONE &&
      (bound_default == nullptr || !ContainsVolatileExpr(bound_default.get()));
  const bool history_within_bounds =
      cur.schema_version < RowCodec::kMaxSchemaVersion &&
      cur.schema_history.size() < kMaxSchemaHistoryVersions;
  const bool can_evolve_metadata_only =
      instant_eligible_semantics && history_within_bounds;

  if (instant_eligible_semantics && !history_within_bounds) {
    RSQL_LOG(AUDIT, WARN, "alter_table_schema_history_rewrite_fallback",
             KV("table_id", cur.table_id), KV("table", cur.table_name),
             KV("schema_version", cur.schema_version),
             KV("history_len", cur.schema_history.size()));
  }

  if (can_evolve_metadata_only) {
    // Evaluate `missing_default_value` ONCE at `ALTER TABLE` time (supports
    // NULL, immutable constants, and STABLE functions like `CURRENT_TIMESTAMP`).
    Value fill_val = Value::Null(col_type);
    if (phys_default != nullptr) {
      auto eval_res = EvalSingleRowExpr(*phys_default, {}, {}, exec_ctx);
      if (!eval_res.ok()) {
        return eval_res.status();
      }
      fill_val = std::move(eval_res).value();
    }

    updated.columns[insert_pos].missing_default_value = fill_val;
    AppendCurrentVersionToHistory(cur, &updated);

    TableOverlayMutationFlags flags;
    flags.row_layout_rewritten = true;
    flags.clear_stats = true;
    PopulateNewConstraintFlags(cur, &updated, &flags);

    // Lazily probe `HasAnyLiveRow` (O(1) seek) only when constraints need it.
    std::optional<bool> has_rows_opt;
    auto ensure_has_rows = [&]() -> Result<bool> {
      if (!has_rows_opt.has_value()) {
        auto r = HasAnyLiveRow(cur, *txn, exec_ctx);
        if (!r.ok()) {
          return r.status();
        }
        has_rows_opt = r.value();
      }
      return *has_rows_opt;
    };

    // 1. O(1) `NOT NULL` validation.
    if (col_not_null && fill_val.IsNull()) {
      auto hr = ensure_has_rows();
      if (!hr.ok()) {
        return hr.status();
      }
      if (hr.value()) {
        return Status::Errorf(
            SqlState::NOT_NULL_VIOLATION,
            "column \"{}\" of relation \"{}\" contains null values", spec.name,
            cur.table_name);
      }
    }

    // 2. Inline `CHECK` validation: O(1) single-eval for single-column checks;
    //    read-only streaming scan for multi-column checks (zero `cf_data` writes).
    if (!new_checks_bound.empty()) {
      auto hr = ensure_has_rows();
      if (!hr.ok()) {
        return hr.status();
      }
      if (hr.value()) {
        std::vector<size_t> single_col_checks;
        std::vector<size_t> multi_col_checks;
        for (size_t ci = 0; ci < new_checks_bound.size(); ++ci) {
          if (CheckExprReferencesOnlyColumn(new_checks_bound[ci].get(),
                                            insert_pos) &&
              !ContainsVolatileExpr(new_checks_bound[ci].get())) {
            single_col_checks.push_back(ci);
          } else {
            multi_col_checks.push_back(ci);
          }
        }

        if (!single_col_checks.empty()) {
          std::vector<Value> probe_row;
          probe_row.reserve(upd_user_types.size());
          for (size_t c = 0; c < upd_user_types.size(); ++c) {
            probe_row.push_back(
                (c == insert_pos) ? fill_val : Value::Null(upd_user_types[c]));
          }
          for (size_t ci : single_col_checks) {
            auto eval_res = EvalSingleRowExpr(
                *new_checks_phys[ci], upd_user_types, probe_row, exec_ctx);
            if (!eval_res.ok()) {
              return eval_res.status();
            }
            if (!eval_res.value().IsNull() && !eval_res.value().GetBool()) {
              return Status::Errorf(
                  SqlState::CHECK_VIOLATION,
                  "check constraint \"{}\" of relation \"{}\" is violated by "
                  "some row",
                  new_check_names[ci], cur.table_name);
            }
          }
        }

        if (!multi_col_checks.empty()) {
          if (Status st = StreamValidateTableRows(
                  cur, *txn, exec_ctx,
                  [&](std::span<const Value> old_row) -> Status {
                    std::vector<Value> full_user_row;
                    full_user_row.reserve(upd_user_types.size());
                    for (size_t c = 0; c < old_user_cnt; ++c) {
                      full_user_row.push_back(old_row[c]);
                    }
                    full_user_row.push_back(fill_val);
                    for (size_t ci : multi_col_checks) {
                      auto eval_res = EvalSingleRowExpr(
                          *new_checks_phys[ci], upd_user_types, full_user_row,
                          exec_ctx);
                      if (!eval_res.ok()) {
                        return eval_res.status();
                      }
                      if (!eval_res.value().IsNull() &&
                          !eval_res.value().GetBool()) {
                        return Status::Errorf(
                            SqlState::CHECK_VIOLATION,
                            "check constraint \"{}\" of relation \"{}\" is "
                            "violated by some row",
                            new_check_names[ci], cur.table_name);
                      }
                    }
                    return Status::Ok();
                  });
              !st.ok()) {
            return st;
          }
        }
      }
    }

    // 3. Inline `UNIQUE` index-only streaming backfill (zero `cf_data` writes,
    //    zero existing index rebuilds).
    if (spec.is_unique) {
      auto new_iid_res = catalog->AllocateIndexId();
      if (!new_iid_res.ok()) {
        return new_iid_res.status();
      }
      IndexCatalogEntry& new_idx = updated.indexes.back();
      new_idx.index_id = new_iid_res.value();
      new_idx.table_id = updated.table_id;
      new_idx.schema_name = updated.schema_name;
      new_idx.created_commit_ts = 0;
      flags.newly_created_index_ids.push_back(new_idx.index_id);

      std::vector<LogicalType> old_full_types;
      std::vector<uint32_t> old_full_indices;
      std::vector<LogicalType> old_user_types;
      BuildTableTypes(cur, &old_full_types, &old_full_indices, &old_user_types);

      const uint32_t read_sid =
          cur.effective_storage_id_for_read_ts(txn->read_ts());
      const uint32_t write_sid = updated.effective_storage_id();
      txn->RecordStorageTableMapping(read_sid, cur.table_id);
      txn->RecordStorageTableMapping(write_sid, updated.table_id);

      {
        auto iter = txn->ScanPrefix(KeyCodec::EncodeTablePrefix(read_sid),
                                    kOlapScanReadOptions);
        if (!iter) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "ALTER TABLE ADD COLUMN UNIQUE failed to open table scan");
        }

        std::vector<Value> pk_vals;
        std::vector<Value> synthetic_row(updated.columns.size());
        uint64_t rows_scanned = 0;
        const TxnToastResolver toast_resolver(txn, /*include_statement=*/false,
                                              kOlapScanReadOptions);

        for (; iter->Valid(); iter->Next()) {
          if (exec_ctx != nullptr &&
              (rows_scanned++ % ddl::kDdlCancelCheckStride) == 0) {
            if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
              return st;
            }
          }

          auto dec = DecodeTableRow(cur, iter->Value(), old_full_types,
                                    old_full_indices, &toast_resolver);
          if (!dec.ok()) {
            return dec.status();
          }
          const std::vector<Value>& old_row = dec.value();

          (void)detail::EncodePkFromRowValues(cur, old_row, &pk_vals);
          synthetic_row[insert_pos] = fill_val;

          detail::EncodedIndexRecord rec = detail::EncodeIndexRecordFromRow(
              write_sid, new_idx, synthetic_row, pk_vals);
          if (rec.is_unique_non_null) {
            auto dup_res = txn->HasPendingStatementWrite(rec.key);
            if (!dup_res.ok()) {
              return dup_res.status();
            }
            if (dup_res.value()) {
              return Status::Errorf(
                  SqlState::UNIQUE_VIOLATION,
                  "could not create unique index \"{}\": duplicate key value",
                  new_idx.index_name);
            }
          }
          if (Status st = txn->BufferPut(rec.key, std::move(rec.val),
                                         WriteIntent::INSERT);
              !st.ok()) {
            return st;
          }
        }

        if (!iter->status().ok()) {
          return iter->status();
        }
      }  // Destroy `TxnIterator` strictly before `CommitStatement()`.
    }

    // 4. Stage `updated` catalog entry (`0x03` meta put only when non-unique!)
    //    and promote so subsequent actions / FK checks observe the new schema.
    if (Status st = catalog->StageTableMutationInTxn(
            txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
            flags);
        !st.ok()) {
      return st;
    }
    if (Status st = txn->CommitStatement(); !st.ok()) {
      return st;
    }

    // 5. O(1) inline `REFERENCES` FK check (probe ONCE for non-NULL `fill_val`
    //    when the table has at least one live row).
    if (!new_fks.empty() && !fill_val.IsNull()) {
      auto hr = ensure_has_rows();
      if (!hr.ok()) {
        return hr.status();
      }
      if (hr.value()) {
        auto refreshed_res = cat_view.GetTableById(cur.table_id);
        if (!refreshed_res.ok()) {
          return refreshed_res.status();
        }
        const TableCatalogEntry& child_now = *refreshed_res.value();

        std::vector<Value> probe_row(child_now.columns.size());
        for (size_t c = 0; c < child_now.columns.size(); ++c) {
          probe_row[c] = (c == insert_pos)
                             ? fill_val
                             : Value::Null(child_now.columns[c].type);
        }

        for (const ForeignKeyConstraintDef& fk : new_fks) {
          const TableCatalogEntry* parent_ptr = &child_now;
          std::shared_ptr<const TableCatalogEntry> parent_holder;
          if (fk.ref_table_id != child_now.table_id) {
            auto p_res = cat_view.GetTableById(fk.ref_table_id);
            if (!p_res.ok()) {
              return p_res.status();
            }
            parent_holder = std::move(p_res).value();
            parent_ptr = parent_holder.get();
          }
          if (Status st = VerifyChildRowMatchesParentFk(
                  child_now, fk, *parent_ptr, probe_row, *txn, exec_ctx);
              !st.ok()) {
            return st;
          }
        }
      }
    }

    return Status::Ok();
  }

  // =========================================================================
  // Streaming Rewrite Fallback (`SERIAL`, `IDENTITY`, Volatile `DEFAULT`,
  // `PRIMARY KEY`, or `schema_version >= RowCodec::kMaxSchemaVersion`)
  // =========================================================================
  if (Status cold_st = CheckNoAuthoritativePaxForRowRewrite(
          cur, cat_view, "row-rewriting ADD COLUMN");
      !cold_st.ok()) {
    return cold_st;
  }

  const bool keep_hidden_rowid = updated.has_hidden_rowid;
  const size_t updated_col_cnt = updated.columns.size();

  const uint32_t backfill_identity_seq_id =
      (inherited_identity_seq_id != 0)
          ? inherited_identity_seq_id
          : ((spec.identity != IdentityKind::NONE && created_seq.has_value())
                 ? created_seq->seq_id
                 : 0u);

  auto transform =
      [&](std::span<const Value> old_row) -> Result<std::vector<Value>> {
    Value fill_val = Value::Null(col_type);
    if (backfill_identity_seq_id != 0) {
      auto nv_res = catalog->NextVal(backfill_identity_seq_id, txn);
      if (!nv_res.ok()) {
        return nv_res.status();
      }
      if (col_type.id == TypeId::INT4) {
        if (nv_res.value() < std::numeric_limits<int32_t>::min() ||
            nv_res.value() > std::numeric_limits<int32_t>::max()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        fill_val = Value::MakeInt4(static_cast<int32_t>(nv_res.value()));
      } else {
        fill_val = Value::MakeInt8(nv_res.value());
      }
    } else if (phys_generated != nullptr) {
      auto eval_res = EvalSingleRowExpr(
          *phys_generated, cur_user_types,
          std::span<const Value>(old_row.data(), old_user_cnt), exec_ctx);
      if (!eval_res.ok()) {
        return eval_res.status();
      }
      fill_val = std::move(eval_res).value();
    } else if (phys_default != nullptr) {
      auto eval_res = EvalSingleRowExpr(*phys_default, {}, {}, exec_ctx);
      if (!eval_res.ok()) {
        return eval_res.status();
      }
      fill_val = std::move(eval_res).value();
    }

    if (col_not_null && fill_val.IsNull()) {
      return Status::Errorf(
          SqlState::NOT_NULL_VIOLATION,
          "column \"{}\" of relation \"{}\" contains null values", spec.name,
          cur.table_name);
    }

    std::vector<Value> row;
    row.reserve(updated_col_cnt);
    for (size_t c = 0; c < old_user_cnt; ++c) {
      row.push_back(old_row[c]);
    }
    row.push_back(std::move(fill_val));
    if (keep_hidden_rowid) {
      row.push_back(old_row.back());
    }

    for (size_t ci = 0; ci < new_checks_phys.size(); ++ci) {
      auto eval_res = EvalSingleRowExpr(
          *new_checks_phys[ci], upd_user_types,
          std::span<const Value>(row.data(), upd_user_types.size()), exec_ctx);
      if (!eval_res.ok()) {
        return eval_res.status();
      }
      if (!eval_res.value().IsNull() && !eval_res.value().GetBool()) {
        return Status::Errorf(SqlState::CHECK_VIOLATION,
                              "check constraint \"{}\" of relation \"{}\" is "
                              "violated by some row",
                              new_check_names[ci], cur.table_name);
      }
    }

    return row;
  };

  Status rewrite_st =
      spec.is_primary_key
          ? StreamRewritePkChangingTable(cur, std::move(updated), transform,
                                         catalog, txn, exec_ctx, stats)
          : StreamRewriteNonPkTable(cur, std::move(updated), transform, catalog,
                                    txn, exec_ctx, stats);
  if (!rewrite_st.ok()) {
    return rewrite_st;
  }

  // Stream-validate inline `REFERENCES` FKs against the freshly committed
  // rows & indexes (supporting self-referencing FKs cleanly).
  if (!new_fks.empty()) {
    auto refreshed_res = cat_view.GetTableById(cur.table_id);
    if (!refreshed_res.ok()) {
      return refreshed_res.status();
    }
    const TableCatalogEntry& child_now = *refreshed_res.value();

    for (const ForeignKeyConstraintDef& fk : new_fks) {
      const TableCatalogEntry* parent_ptr = &child_now;
      std::shared_ptr<const TableCatalogEntry> parent_holder;
      if (fk.ref_table_id != child_now.table_id) {
        auto p_res = cat_view.GetTableById(fk.ref_table_id);
        if (!p_res.ok()) {
          return p_res.status();
        }
        parent_holder = std::move(p_res).value();
        parent_ptr = parent_holder.get();
      }
      if (Status st = StreamValidateTableRows(
              child_now, *txn, exec_ctx,
              [&](std::span<const Value> row) -> Status {
                return VerifyChildRowMatchesParentFk(child_now, fk, *parent_ptr,
                                                     row, *txn, exec_ctx);
              });
          !st.ok()) {
        return st;
      }
    }
  }

  // Link newly created `SERIAL` / `IDENTITY` sequence's `OWNED BY` to the now-
  // staged column so `DROP COLUMN` / `DROP TABLE` / `pg_get_serial_sequence`
  // track it seamlessly.
  if (created_seq.has_value()) {
    AlterSequenceRequest own_req;
    own_req.schema_name = cur.schema_name;
    own_req.seq_name = created_seq->seq_name;
    own_req.has_owned_by = true;
    own_req.owned_by_schema = cur.schema_name;
    own_req.owned_by_table = cur.table_name;
    own_req.owned_by_col = final_col_name;
    if (Status st = catalog->AlterSequenceInTxn(own_req, txn); !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

// 11. `ALTER TABLE t DROP COLUMN [IF EXISTS] col [RESTRICT | CASCADE]`
Status HandleDropColumn(const TableCatalogEntry& cur,
                        const ast::AlterTableAction& act, Catalog* catalog,
                        Transaction* txn, const ExecContext* exec_ctx,
                        AlterTableExecStats* stats) {
  if (act.col_name == Catalog::kHiddenRowIdColumnName) {
    return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                         "cannot drop system column \"_rowid\"");
  }

  const size_t user_cnt = UserColCount(cur);
  const auto drop_idx_opt = cur.FindColumnIndex(act.col_name);
  if (!drop_idx_opt.has_value() || *drop_idx_opt >= user_cnt) {
    if (act.if_exists) {
      return Status::Ok();
    }
    return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                          "column \"{}\" of relation \"{}\" does not exist",
                          act.col_name, cur.table_name);
  }

  if (user_cnt <= 1) {
    return Status::Errorf(
        SqlState::INVALID_TABLE_DEFINITION,
        "cannot drop the only user column \"{}\" of table \"{}\"", act.col_name,
        cur.table_name);
  }

  if (Status st =
          GuardPostSnapshotWrites(*catalog, cur.table_id, *txn, "DROP COLUMN");
      !st.ok()) {
    return st;
  }

  const uint32_t drop_idx = *drop_idx_opt;
  const uint32_t drop_col_id = cur.columns[drop_idx].col_id;

  const CatalogView cat_view = exec_ctx->CatalogView();

  // Stage 2A `columnar_order_by` dependency guard: reject dropping any column
  // referenced by `order_by_col_ids` on this table (or on any child partition
  // when dropping from a partitioned parent) with `2BP01`.
  auto check_order_by_dep = [&](const TableCatalogEntry& tbl) -> Status {
    if (!tbl.columnar_options.has_value()) {
      return Status::Ok();
    }
    const auto& ob_cols = tbl.columnar_options->order_by_col_ids;
    if (std::find(ob_cols.begin(), ob_cols.end(), drop_col_id) !=
        ob_cols.end()) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop column \"{}\" of table \"{}\" because columnar_order_by "
          "depends on it; run ALTER TABLE ... RESET (columnar_order_by) first",
          act.col_name, tbl.table_name);
    }
    return Status::Ok();
  };
  if (Status ob_st = check_order_by_dep(cur); !ob_st.ok()) {
    return ob_st;
  }
  if (cur.IsPartitionedParent()) {
    for (uint32_t child_id : cat_view.GetChildPartitionIds(cur.table_id)) {
      auto child_res = cat_view.GetTableById(child_id);
      if (!child_res.ok()) {
        return child_res.status();
      }
      if (Status ob_st = check_order_by_dep(*child_res.value()); !ob_st.ok()) {
        return ob_st;
      }
    }
  }

  const auto direct_dep_views =
      cat_view.ListDependentViewsOfTableColumn(cur.table_id, drop_col_id);
  if (!direct_dep_views.empty() && !act.cascade) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot drop column \"{}\" of table \"{}\" because view \"{}\" depends "
        "on it",
        act.col_name, cur.table_name, direct_dep_views.front()->view_name);
  }

  const auto direct_dep_mvs =
      cat_view.ListDependentMatviewsOfTableColumn(cur.table_id, drop_col_id);
  if (!direct_dep_mvs.empty()) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot drop column \"{}\" of table \"{}\" because materialized view "
        "\"{}\" depends on it",
        act.col_name, cur.table_name, direct_dep_mvs.front()->view_name);
  }

  const bool in_explicit_pk =
      !cur.has_hidden_rowid &&
      std::find(cur.pk_col_indices.begin(), cur.pk_col_indices.end(),
                drop_idx) != cur.pk_col_indices.end();

  TableCatalogEntry updated = cur;

  auto incoming_dep_pred = [&](const ForeignKeyConstraintDef& fk) {
    if (std::find(fk.ref_col_ids.begin(), fk.ref_col_ids.end(), drop_col_id) !=
        fk.ref_col_ids.end()) {
      return true;
    }
    bool still_covered = false;
    if (!in_explicit_pk && !cur.has_hidden_rowid &&
        cur.pk_col_indices.size() == fk.ref_col_ids.size()) {
      std::unordered_set<uint32_t> pk_cids;
      for (uint32_t p : cur.pk_col_indices) {
        pk_cids.insert(cur.columns[p].col_id);
      }
      still_covered =
          std::all_of(fk.ref_col_ids.begin(), fk.ref_col_ids.end(),
                      [&](uint32_t c) { return pk_cids.contains(c); });
    }
    if (!still_covered) {
      for (const IndexCatalogEntry& idx : cur.indexes) {
        if (!idx.is_unique || !idx.IsPlainBtree() ||
            idx.key_columns.size() != fk.ref_col_ids.size()) {
          continue;
        }
        bool touches_drop = false;
        std::unordered_set<uint32_t> icids;
        for (const IndexColumnDef& kc : idx.key_columns) {
          if (kc.col_idx == drop_idx) {
            touches_drop = true;
            break;
          }
          icids.insert(cur.columns[kc.col_idx].col_id);
        }
        if (!touches_drop &&
            std::all_of(fk.ref_col_ids.begin(), fk.ref_col_ids.end(),
                        [&](uint32_t c) { return icids.contains(c); })) {
          still_covered = true;
          break;
        }
      }
    }
    return !still_covered;
  };

  if (Status st = AuditOrCascadeIncomingFks(
          cur, incoming_dep_pred, act.cascade,
          "column \"" + act.col_name + "\" of table \"" + cur.table_name + "\"",
          catalog, txn, &updated);
      !st.ok()) {
    return st;
  }

  if (!act.cascade) {
    for (const ColumnDef& other_col : cur.columns) {
      if (other_col.col_id != drop_col_id && other_col.IsGenerated() &&
          std::find(other_col.generated_ref_col_ids.begin(),
                    other_col.generated_ref_col_ids.end(),
                    drop_col_id) != other_col.generated_ref_col_ids.end()) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop column \"{}\" of table \"{}\" because generated "
            "column \"{}\" depends on it",
            act.col_name, cur.table_name, other_col.name);
      }
    }
    if (in_explicit_pk) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop column \"{}\" of table \"{}\" because constraint \"{}\" "
          "depends on it",
          act.col_name, cur.table_name, cur.EffectivePkName());
    }
    for (const IndexCatalogEntry& idx : cur.indexes) {
      bool depends = (idx.am_spec != nullptr &&
                      idx.am_spec->ReferencesExtraColumnId(drop_col_id));
      if (!depends) {
        const std::vector<uint32_t> ref_cids = idx.AllReferencedColumnIds(cur);
        depends = (std::find(ref_cids.begin(), ref_cids.end(), drop_col_id) !=
                   ref_cids.end());
      }
      if (depends) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop column \"{}\" of table \"{}\" because index \"{}\" "
            "depends on it",
            act.col_name, cur.table_name, idx.index_name);
      }
    }
    for (const CheckConstraintDef& chk : cur.check_constraints) {
      auto expr_res = Parser::ParseExpr(chk.expr_sql);
      if (!expr_res.ok()) {
        return expr_res.status();
      }
      if (ExprReferencesColumn(*expr_res.value(), cur.table_name,
                               act.col_name)) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop column \"{}\" of table \"{}\" because check "
            "constraint \"{}\" depends on it",
            act.col_name, cur.table_name, chk.name);
      }
    }
    for (const ForeignKeyConstraintDef& fk : cur.foreign_keys) {
      if (std::find(fk.col_ids.begin(), fk.col_ids.end(), drop_col_id) !=
          fk.col_ids.end()) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop column \"{}\" of table \"{}\" because foreign key "
            "constraint \"{}\" depends on it",
            act.col_name, cur.table_name, fk.name);
      }
    }
  }

  // Under `CASCADE`, drop any `GENERATED STORED` columns that depend on
  // `drop_col_id` first via recursive `HandleDropColumn` (depth <= 1 since
  // generated columns cannot chain), then re-enter with the updated catalog.
  if (act.cascade) {
    std::vector<std::string> dep_gen_col_names;
    for (const ColumnDef& other_col : cur.columns) {
      if (other_col.col_id != drop_col_id && other_col.IsGenerated() &&
          std::find(other_col.generated_ref_col_ids.begin(),
                    other_col.generated_ref_col_ids.end(),
                    drop_col_id) != other_col.generated_ref_col_ids.end()) {
        dep_gen_col_names.push_back(other_col.name);
      }
    }
    if (!dep_gen_col_names.empty()) {
      for (const std::string& gen_name : dep_gen_col_names) {
        auto fresh_res = cat_view.GetTableById(cur.table_id);
        if (!fresh_res.ok()) {
          return fresh_res.status();
        }
        ast::AlterTableAction sub_drop;
        sub_drop.kind = ast::AlterTableActionKind::DROP_COLUMN;
        sub_drop.col_name = gen_name;
        sub_drop.cascade = true;
        if (Status st = HandleDropColumn(*fresh_res.value(), sub_drop, catalog,
                                         txn, exec_ctx, stats);
            !st.ok()) {
          return st;
        }
      }
      auto fresh_res = cat_view.GetTableById(cur.table_id);
      if (!fresh_res.ok()) {
        return fresh_res.status();
      }
      return HandleDropColumn(*fresh_res.value(), act, catalog, txn, exec_ctx,
                              stats);
    }
  }

  // Drop outgoing FKs on `cur` that reference `drop_col_id`.
  std::erase_if(updated.foreign_keys, [&](const ForeignKeyConstraintDef& fk) {
    return std::find(fk.col_ids.begin(), fk.col_ids.end(), drop_col_id) !=
           fk.col_ids.end();
  });

  // Drop CHECK constraints referencing `act.col_name`.
  std::vector<CheckConstraintDef> surviving_checks;
  for (const CheckConstraintDef& chk : updated.check_constraints) {
    auto expr_res = Parser::ParseExpr(chk.expr_sql);
    if (!expr_res.ok()) {
      return expr_res.status();
    }
    if (!ExprReferencesColumn(*expr_res.value(), cur.table_name,
                              act.col_name)) {
      surviving_checks.push_back(chk);
    }
  }
  updated.check_constraints = std::move(surviving_checks);

  // Partition indexes into dropped (touching `drop_idx`) vs surviving (shift
  // `kc.col_idx > drop_idx` down by 1 while keeping `index_id` intact on the
  // O(1) path!).
  std::vector<IndexCatalogEntry> surviving_indexes;
  std::vector<uint32_t> dropped_index_ids;
  std::vector<RetiredSidecarArtifact> retired_sidecars;
  for (IndexCatalogEntry idx : updated.indexes) {
    bool touches = (idx.am_spec != nullptr &&
                    idx.am_spec->ReferencesExtraColumnId(drop_col_id));
    if (!touches) {
      const std::vector<uint32_t> ref_cids = idx.AllReferencedColumnIds(cur);
      touches = (std::find(ref_cids.begin(), ref_cids.end(), drop_col_id) !=
                 ref_cids.end());
    }
    if (!touches) {
      for (IndexColumnDef& kc : idx.key_columns) {
        if (!kc.is_expression && kc.col_idx > drop_idx) {
          --kc.col_idx;
        }
      }
    }
    if (touches) {
      const std::optional<SidecarKind> kind = idx.SidecarKindOpt();
      if (kind.has_value()) {
        if (idx.sidecar_artifact_id != 0) {
          retired_sidecars.push_back(
              RetiredSidecarArtifact{*kind, idx.sidecar_artifact_id});
        }
      } else {
        dropped_index_ids.push_back(idx.index_id);
      }
    } else {
      surviving_indexes.push_back(std::move(idx));
    }
  }
  updated.indexes = std::move(surviving_indexes);

  // Auto-drop extended statistics referencing `drop_col_id`.
  std::erase_if(updated.extended_stats, [&](const ExtendedStatDef& def) {
    return std::find(def.col_ids.begin(), def.col_ids.end(), drop_col_id) !=
           def.col_ids.end();
  });

  // Remove column from `updated.columns`.
  updated.columns.erase(updated.columns.begin() +
                        static_cast<std::ptrdiff_t>(drop_idx));

  // Drop transitively dependent views under `CASCADE` in reverse topological
  // order, plus any owned sequences (`SERIAL`, `IDENTITY`, or `OWNED BY`)
  // attached to `(cur.table_id, drop_col_id)`.
  if (!direct_dep_views.empty()) {
    const auto ordered_views =
        cat_view.CollectTransitiveDependentViewsReverseTopo(direct_dep_views);
    for (const auto& v : ordered_views) {
      if (Status st = catalog->DropViewInTxn(v->schema_name, v->view_name,
                                             /*if_exists=*/false, txn);
          !st.ok()) {
        return st;
      }
    }
  }

  for (const SequenceCatalogEntry& seq :
       cat_view.ListOwnedSequences(cur.table_id)) {
    if (seq.owned_by_col_id == drop_col_id) {
      if (Status st = catalog->DropOwnedSequenceInTxn(seq.seq_id, txn);
          !st.ok()) {
        return st;
      }
    }
  }

  // =========================================================================
  // Fast Path: O(1) Metadata-Only `DROP COLUMN` (Non-PK, bounded history)
  // =========================================================================
  if (!in_explicit_pk && cur.schema_version < RowCodec::kMaxSchemaVersion &&
      cur.schema_history.size() < kMaxSchemaHistoryVersions) {
    for (uint32_t& pk_idx : updated.pk_col_indices) {
      if (pk_idx > drop_idx) {
        --pk_idx;
      }
    }

    AppendCurrentVersionToHistory(cur, &updated);

    // Enqueue ONLY dropped-column indexes (and the dropped column's `cf_blob`
    // prefix when toast-eligible) in `gc_drop`; surviving indexes keep their
    // exact `index_id`s and existing RocksDB entries with zero rebuilds!
    TableOverlayMutationFlags flags;
    flags.row_layout_rewritten = true;
    flags.clear_stats = true;
    flags.replaced_or_dropped_index_ids = std::move(dropped_index_ids);
    if (IsToastEligibleType(cur.columns[drop_idx].type.id)) {
      flags.dropped_blob_col_ids.push_back(drop_col_id);
    }
    flags.retired_sidecars = std::move(retired_sidecars);

    if (Status st = catalog->StageTableMutationInTxn(
            txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
            flags);
        !st.ok()) {
      return st;
    }

    return txn->CommitStatement();
  }

  // =========================================================================
  // Streaming Rewrite Fallbacks:
  //   - `in_explicit_pk == true`: migrates to hidden `_rowid` via 2-stage
  //     `StreamRewritePkChangingTable` (all PK & index keys change).
  //   - `!in_explicit_pk && schema_version >= RowCodec::kMaxSchemaVersion`: 1-pass
  //     `StreamRewriteNonPkTable` wrapping `schema_version` back to `1`.
  // =========================================================================
  if (in_explicit_pk) {
    AppendHiddenRowIdMetadata(&updated);
    const uint32_t tid = updated.table_id;

    auto transform =
        [&](std::span<const Value> old_row) -> Result<std::vector<Value>> {
      auto rid_res = catalog->AllocateRowId(tid, txn);
      if (!rid_res.ok()) {
        return rid_res.status();
      }
      std::vector<Value> row;
      row.reserve(old_row.size());
      for (size_t c = 0; c < old_row.size(); ++c) {
        if (c != drop_idx) {
          row.push_back(old_row[c]);
        }
      }
      row.push_back(Value::MakeInt8(rid_res.value()));
      return row;
    };

    return StreamRewritePkChangingTable(cur, std::move(updated), transform,
                                        catalog, txn, exec_ctx, stats);
  }

  RSQL_LOG(AUDIT, WARN, "alter_table_schema_history_rewrite_fallback",
           KV("table_id", cur.table_id), KV("table", cur.table_name),
           KV("schema_version", cur.schema_version),
           KV("history_len", cur.schema_history.size()));

  for (uint32_t& pk_idx : updated.pk_col_indices) {
    if (pk_idx > drop_idx) {
      --pk_idx;
    }
  }

  auto transform =
      [&](std::span<const Value> old_row) -> Result<std::vector<Value>> {
    std::vector<Value> row;
    row.reserve(old_row.size() - 1);
    for (size_t c = 0; c < old_row.size(); ++c) {
      if (c != drop_idx) {
        row.push_back(old_row[c]);
      }
    }
    return row;
  };

  return StreamRewriteNonPkTable(cur, std::move(updated), transform, catalog,
                                 txn, exec_ctx, stats);
}

// 12. `ALTER TABLE t ALTER COLUMN col [SET DATA] TYPE <new_type> [USING expr]`
Status HandleAlterColumnType(const TableCatalogEntry& cur,
                             const ast::AlterTableAction& act, Catalog* catalog,
                             Transaction* txn, const ExecContext* exec_ctx,
                             AlterTableExecStats* stats) {
  if (act.col_name == Catalog::kHiddenRowIdColumnName) {
    return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                         "cannot alter type of system column \"_rowid\"");
  }

  const size_t user_cnt = UserColCount(cur);
  const auto col_idx_opt = cur.FindColumnIndex(act.col_name);
  if (!col_idx_opt.has_value() || *col_idx_opt >= user_cnt) {
    return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                          "column \"{}\" of relation \"{}\" does not exist",
                          act.col_name, cur.table_name);
  }

  const uint32_t col_idx = *col_idx_opt;
  const ColumnDef& old_col = cur.columns[col_idx];
  const uint32_t col_id = old_col.col_id;

  if (old_col.IsGenerated()) {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot alter type of generated column \"{}\" (use DROP EXPRESSION "
        "first)",
        old_col.name);
  }
  for (const ColumnDef& other_col : cur.columns) {
    if (other_col.col_id != col_id && other_col.IsGenerated() &&
        std::find(other_col.generated_ref_col_ids.begin(),
                  other_col.generated_ref_col_ids.end(),
                  col_id) != other_col.generated_ref_col_ids.end()) {
      return Status::Errorf(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot alter type of column \"{}\" used by a generated column "
          "\"{}\"",
          old_col.name, other_col.name);
    }
  }

  const CatalogView cat_view = exec_ctx->CatalogView();
  if (auto dep_views =
          cat_view.ListDependentViewsOfTableColumn(cur.table_id, col_id);
      !dep_views.empty()) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot alter type of column \"{}\" of table \"{}\" because view "
        "\"{}\" depends on it",
        act.col_name, cur.table_name, dep_views.front()->view_name);
  }
  if (auto dep_mvs =
          cat_view.ListDependentMatviewsOfTableColumn(cur.table_id, col_id);
      !dep_mvs.empty()) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot alter type of column \"{}\" of table \"{}\" because "
        "materialized view \"{}\" depends on it",
        act.col_name, cur.table_name, dep_mvs.front()->view_name);
  }

  auto resolved_new_type_res =
      Binder::ResolveTypeRef(act.new_type_ref, cat_view);
  if (!resolved_new_type_res.ok()) {
    return resolved_new_type_res.status();
  }
  const LogicalType new_type = std::move(resolved_new_type_res).value();

  if (old_col.identity != IdentityKind::NONE && new_type.id != TypeId::INT4 &&
      new_type.id != TypeId::INT8) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "identity column \"{}\" must have integer or bigint type",
        old_col.name);
  }

  if (old_col.type == new_type && act.using_expr == nullptr) {
    return Status::Ok();
  }

  // Stage 2B tiered cold guard: row-rewriting `ALTER COLUMN TYPE` cannot run
  // directly on a `COLD` partition or a `TIERED` parent with any `COLD` child.
  if (Status cold_st = CheckNoAuthoritativePaxForRowRewrite(
          cur, cat_view, "ALTER COLUMN TYPE");
      !cold_st.ok()) {
    return cold_st;
  }

  // Stage 2A `columnar_order_by` type compatibility guard: reject altering a
  // clustering sort-key column to a non-orderable / unsupported type (e.g.
  // `JSONB`, arrays, `VECTOR`, `GEOMETRY`, `STRUCT`) so `PaxClusteringSorter`
  // and startup recovery can never fail on an invalid catalog sort key.
  if (!IsColumnarOrderByType(new_type)) {
    auto check_order_by_type_dep = [&](const TableCatalogEntry& tbl) -> Status {
      if (!tbl.columnar_options.has_value()) {
        return Status::Ok();
      }
      const auto& ob_cols = tbl.columnar_options->order_by_col_ids;
      if (std::find(ob_cols.begin(), ob_cols.end(), col_id) != ob_cols.end()) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot alter type of column \"{}\" of table \"{}\" to \"{}\" "
            "because columnar_order_by depends on it; run ALTER TABLE ... "
            "RESET (columnar_order_by) first",
            old_col.name, tbl.table_name, new_type.Name());
      }
      return Status::Ok();
    };
    if (Status ob_st = check_order_by_type_dep(cur); !ob_st.ok()) {
      return ob_st;
    }
    if (cur.IsPartitionedParent()) {
      for (uint32_t child_id : cat_view.GetChildPartitionIds(cur.table_id)) {
        auto child_res = cat_view.GetTableById(child_id);
        if (!child_res.ok()) {
          return child_res.status();
        }
        if (Status ob_st = check_order_by_type_dep(*child_res.value());
            !ob_st.ok()) {
          return ob_st;
        }
      }
    }
  }

  // Non-orderable types (`JSONPATH`, `JSONPATH[]`, or `STRUCT` containing
  // `JSONPATH`) have no B-Tree operator class and cannot back a PRIMARY KEY
  // or plain B-Tree / UNIQUE index column.
  if (!new_type.IsOrderable()) {
    for (uint32_t pk_idx : cur.pk_col_indices) {
      if (pk_idx == col_idx) {
        return Status::Errorf(
            SqlState::UNDEFINED_OBJECT,
            "data type {} has no default operator class for access method "
            "\"btree\"",
            new_type.Name());
      }
    }
    for (const IndexCatalogEntry& idx : cur.indexes) {
      if (idx.access_method != IndexAccessMethod::BTREE) {
        continue;
      }
      for (const IndexColumnDef& kc : idx.key_columns) {
        if (!kc.is_expression && kc.col_idx == col_idx) {
          return Status::Errorf(
              SqlState::UNDEFINED_OBJECT,
              "data type {} has no default operator class for access method "
              "\"btree\"",
              new_type.Name());
        }
      }
    }
  }

  // HNSW vector indexes require a fixed-dimension `VECTOR(dim)` column and
  // BM25 full-text indexes require `TEXT` / `VARCHAR` columns; reject
  // incompatible `ALTER COLUMN ... TYPE` changes so no broken zombie sidecar
  // index can be committed to the catalog.
  for (const IndexCatalogEntry& idx : cur.indexes) {
    if (idx.IsHnsw()) {
      for (const IndexColumnDef& kc : idx.key_columns) {
        if (kc.col_idx == col_idx &&
            (new_type.id != TypeId::VECTOR || new_type.vector_dim == 0)) {
          return Status::Errorf(
              SqlState::FEATURE_NOT_SUPPORTED,
              "cannot alter type of column \"{}\" to \"{}\" because HNSW index "
              "\"{}\" requires a fixed-dimension VECTOR column",
              old_col.name, new_type.Name(), idx.index_name);
        }
      }
    } else if (idx.IsTextInverted()) {
      const std::string_view kind_label =
          GetIndexAmDescriptor(idx.access_method).display_name;
      for (const IndexColumnDef& kc : idx.key_columns) {
        if (kc.col_idx == col_idx && new_type.id != TypeId::TEXT) {
          return Status::Errorf(
              SqlState::FEATURE_NOT_SUPPORTED,
              "cannot alter type of column \"{}\" to \"{}\" because {} index "
              "\"{}\" requires TEXT or VARCHAR columns",
              old_col.name, new_type.Name(), kind_label, idx.index_name);
        }
      }
    } else if (const GraphIndexSpec* gspec = idx.SpecAs<GraphIndexSpec>();
               gspec != nullptr) {
      for (const IndexColumnDef& kc : idx.key_columns) {
        if (kc.col_idx != col_idx) {
          continue;
        }
        const bool ok_key =
            (gspec->key_kind == GraphNodeKeyKind::INT64 &&
             (new_type.id == TypeId::INT4 || new_type.id == TypeId::INT8)) ||
            (gspec->key_kind == GraphNodeKeyKind::UUID &&
             new_type.id == TypeId::UUID) ||
            (gspec->key_kind == GraphNodeKeyKind::TEXT &&
             new_type.id == TypeId::TEXT);
        if (!ok_key) {
          return Status::Errorf(
              SqlState::FEATURE_NOT_SUPPORTED,
              "cannot alter type of column \"{}\" to \"{}\" because graph "
              "index \"{}\" requires endpoint key family {}",
              old_col.name, new_type.Name(), idx.index_name,
              GraphNodeKeyKindName(gspec->key_kind));
        }
      }
      if (gspec->weight_col_id.has_value() && *gspec->weight_col_id == col_id) {
        const bool ok_weight =
            (new_type.id == TypeId::INT4 || new_type.id == TypeId::INT8 ||
             new_type.id == TypeId::FLOAT8 || new_type.id == TypeId::NUMERIC);
        if (!ok_weight) {
          return Status::Errorf(
              SqlState::FEATURE_NOT_SUPPORTED,
              "cannot alter type of column \"{}\" to \"{}\" because graph "
              "index \"{}\" uses it as weight_col (requires numeric type)",
              old_col.name, new_type.Name(), idx.index_name);
        }
      }
      if (gspec->label_col_id.has_value() && *gspec->label_col_id == col_id) {
        if (new_type.id != TypeId::TEXT) {
          return Status::Errorf(
              SqlState::FEATURE_NOT_SUPPORTED,
              "cannot alter type of column \"{}\" to \"{}\" because graph "
              "index \"{}\" uses it as label_col (requires TEXT/VARCHAR)",
              old_col.name, new_type.Name(), idx.index_name);
        }
      }
    } else if (idx.IsGin()) {
      for (const IndexColumnDef& kc : idx.key_columns) {
        if (!kc.is_expression && kc.col_idx == col_idx &&
            new_type.id != TypeId::JSONB) {
          return Status::Errorf(
              SqlState::UNDEFINED_OBJECT,
              "cannot alter type of column \"{}\" to \"{}\" because GIN index "
              "\"{}\" requires JSONB",
              old_col.name, new_type.Name(), idx.index_name);
        }
      }
    } else if (idx.IsGist()) {
      for (const IndexColumnDef& kc : idx.key_columns) {
        if (!kc.is_expression && kc.col_idx == col_idx &&
            new_type.id != TypeId::GEOMETRY) {
          return Status::Errorf(
              SqlState::FEATURE_NOT_SUPPORTED,
              "cannot alter type of column \"{}\" to \"{}\" because GiST index "
              "\"{}\" requires a GEOMETRY column",
              old_col.name, new_type.Name(), idx.index_name);
        }
      }
    }
  }

  // Check FK type compatibility for both outgoing and incoming FKs touching
  // `col_id` (`CommonSuperType(child_type, parent_type) != INVALID`).
  for (const ForeignKeyConstraintDef& fk : cur.foreign_keys) {
    for (size_t i = 0; i < fk.col_ids.size(); ++i) {
      if (fk.col_ids[i] != col_id) {
        continue;
      }
      LogicalType parent_type;
      if (fk.ref_table_id == cur.table_id) {
        const auto pidx = cur.FindColumnIndexById(fk.ref_col_ids[i]);
        parent_type =
            (fk.ref_col_ids[i] == col_id) ? new_type : cur.columns[*pidx].type;
      } else {
        auto p_res = cat_view.GetTableById(fk.ref_table_id);
        if (!p_res.ok()) {
          return p_res.status();
        }
        const auto pidx = p_res.value()->FindColumnIndexById(fk.ref_col_ids[i]);
        parent_type = p_res.value()->columns[*pidx].type;
      }
      if (CommonSuperType(new_type, parent_type).id == TypeId::INVALID) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "foreign key constraint \"{}\" cannot be implemented: incompatible "
            "types {} and {}",
            fk.name, new_type.Name(), parent_type.Name());
      }
    }
  }

  std::vector<std::pair<std::shared_ptr<const TableCatalogEntry>,
                        ForeignKeyConstraintDef>>
      incoming_fks_touching_col;
  for (const auto& [child_tbl, fk] :
       cat_view.ListReferencingForeignKeys(cur.table_id)) {
    for (size_t i = 0; i < fk.ref_col_ids.size(); ++i) {
      if (fk.ref_col_ids[i] != col_id) {
        continue;
      }
      const auto cidx = child_tbl->FindColumnIndexById(fk.col_ids[i]);
      const LogicalType child_type =
          (child_tbl->table_id == cur.table_id && fk.col_ids[i] == col_id)
              ? new_type
              : child_tbl->columns[*cidx].type;
      if (CommonSuperType(child_type, new_type).id == TypeId::INVALID) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "foreign key constraint \"{}\" cannot be implemented: incompatible "
            "types {} and {}",
            fk.name, child_type.Name(), new_type.Name());
      }
      incoming_fks_touching_col.emplace_back(child_tbl, fk);
      break;
    }
  }

  auto conv_expr_res = Binder::BindAlterColumnUsingExpr(
      cur, col_idx, new_type, act.using_expr.get(), cat_view);
  if (!conv_expr_res.ok()) {
    return conv_expr_res.status();
  }

  TableCatalogEntry updated = cur;
  updated.columns[col_idx].type = new_type;

  if (updated.columns[col_idx].default_expr_sql.has_value()) {
    auto def_ast =
        Parser::ParseExpr(*updated.columns[col_idx].default_expr_sql);
    if (!def_ast.ok()) {
      return def_ast.status();
    }
    auto def_bind =
        Binder::BindColumnDefaultExpr(*def_ast.value(), new_type, cat_view);
    if (!def_bind.ok()) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "default for column \"{}\" cannot be cast automatically to type {}",
          old_col.name, new_type.Name());
    }
  }

  auto bound_checks_res = BindAllTableChecks(updated, cat_view);
  if (!bound_checks_res.ok()) {
    return bound_checks_res.status();
  }

  // Re-bind and re-validate every expression key and partial predicate on
  // `updated` that references `col_id`, updating `kc.expr_type` to match the
  // altered column type and rejecting types not orderable by B-Tree.
  for (IndexCatalogEntry& idx : updated.indexes) {
    if (!idx.IsInlineIndex() || idx.IsPlainBtree()) {
      continue;
    }
    const std::vector<uint32_t> ref_cids = idx.AllReferencedColumnIds(updated);
    if (std::find(ref_cids.begin(), ref_cids.end(), col_id) == ref_cids.end()) {
      continue;
    }
    for (IndexColumnDef& kc : idx.key_columns) {
      if (!kc.is_expression) {
        continue;
      }
      auto key_res = Binder::BindTableIndexExprSql(
          updated, ColumnBinding::kInvalidTableIndex, kc.expr_sql, cat_view,
          /*require_boolean=*/false);
      if (!key_res.ok()) {
        return key_res.status();
      }
      const LogicalType kt = key_res.value()->return_type;
      if (idx.IsGin()) {
        if (kt.id != TypeId::JSONB) {
          return Status::Errorf(
              SqlState::UNDEFINED_OBJECT,
              "expression in GIN index \"{}\" produces non-JSONB type {} after "
              "ALTER COLUMN TYPE",
              idx.index_name, kt.Name());
        }
      } else if (kt.id == TypeId::INVALID || kt.id == TypeId::SQL_NULL ||
                 kt.id == TypeId::VECTOR || !kt.IsOrderable()) {
        return Status::Errorf(
            !kt.IsOrderable() ? SqlState::UNDEFINED_OBJECT
                              : SqlState::DATATYPE_MISMATCH,
            "expression in index \"{}\" produces non-indexable type {} after "
            "ALTER COLUMN TYPE",
            idx.index_name, kt.Name());
      }
      kc.expr_type = kt;
    }
    if (idx.HasPredicate()) {
      auto pred_res = Binder::BindTableIndexExprSql(
          updated, ColumnBinding::kInvalidTableIndex, *idx.predicate_sql,
          cat_view, /*require_boolean=*/true);
      if (!pred_res.ok()) {
        return pred_res.status();
      }
    }
  }

  if (Status st = GuardPostSnapshotWrites(*catalog, cur.table_id, *txn,
                                          "ALTER COLUMN TYPE");
      !st.ok()) {
    return st;
  }
  for (const auto& [child_tbl, fk] : incoming_fks_touching_col) {
    (void)fk;
    if (child_tbl->table_id != cur.table_id) {
      if (Status st = GuardPostSnapshotWrites(*catalog, child_tbl->table_id,
                                              *txn, "ALTER COLUMN TYPE");
          !st.ok()) {
        return st;
      }
    }
  }
  for (const ForeignKeyConstraintDef& fk : cur.foreign_keys) {
    if (fk.ref_table_id == cur.table_id) {
      continue;
    }
    if (std::find(fk.col_ids.begin(), fk.col_ids.end(), col_id) !=
        fk.col_ids.end()) {
      if (Status st = GuardPostSnapshotWrites(*catalog, fk.ref_table_id, *txn,
                                              "ALTER COLUMN TYPE");
          !st.ok()) {
        return st;
      }
    }
  }

  // Sync owned identity sequence data type (`INT4 <-> INT8`) if applicable.
  if (old_col.identity != IdentityKind::NONE && old_col.identity_seq_id != 0 &&
      old_col.type != new_type) {
    auto seq_res = cat_view.GetSequenceById(old_col.identity_seq_id);
    if (!seq_res.ok()) {
      return seq_res.status();
    }
    AlterSequenceRequest sreq;
    sreq.schema_name = seq_res.value().schema_name;
    sreq.seq_name = seq_res.value().seq_name;
    sreq.data_type = new_type;
    if (Status st = catalog->AlterSequenceInTxn(sreq, txn); !st.ok()) {
      return st;
    }
  }

  std::vector<LogicalType> old_full_types;
  std::vector<uint32_t> old_full_indices;
  std::vector<LogicalType> old_user_types;
  BuildTableTypes(cur, &old_full_types, &old_full_indices, &old_user_types);

  std::vector<LogicalType> new_full_types;
  std::vector<uint32_t> new_full_indices;
  std::vector<LogicalType> new_user_types;
  BuildTableTypes(updated, &new_full_types, &new_full_indices, &new_user_types);

  const bool col_not_null = !updated.columns[col_idx].nullable;
  const bool alters_pk =
      !cur.has_hidden_rowid &&
      std::find(cur.pk_col_indices.begin(), cur.pk_col_indices.end(),
                col_idx) != cur.pk_col_indices.end();

  // Keep a copy of `updated`'s check names/metadata for row validation while
  // `updated` is moved into the streaming rewrite helper.
  const TableCatalogEntry check_meta = updated;

  auto phys_conv_res = LowerSimpleBoundExprToPhysical(*conv_expr_res.value());
  if (!phys_conv_res.ok()) {
    return phys_conv_res.status();
  }

  auto transform =
      [&](std::span<const Value> old_row) -> Result<std::vector<Value>> {
    auto new_val_res = EvalSingleRowExpr(
        *phys_conv_res.value(), old_user_types,
        std::span<const Value>(old_row.data(), old_user_types.size()),
        exec_ctx);
    if (!new_val_res.ok()) {
      return new_val_res.status();
    }

    if (col_not_null && new_val_res.value().IsNull()) {
      return Status::Errorf(
          SqlState::NOT_NULL_VIOLATION,
          "column \"{}\" of relation \"{}\" contains null values", old_col.name,
          cur.table_name);
    }

    std::vector<Value> row(old_row.begin(), old_row.end());
    row[col_idx] = std::move(new_val_res).value();

    if (Status st = ValidateRowChecks(
            check_meta, bound_checks_res.value(), new_user_types,
            std::span<const Value>(row.data(), new_user_types.size()),
            exec_ctx);
        !st.ok()) {
      return st;
    }

    return row;
  };

  Status rewrite_st =
      alters_pk
          ? StreamRewritePkChangingTable(cur, std::move(updated), transform,
                                         catalog, txn, exec_ctx, stats)
          : StreamRewriteNonPkTable(cur, std::move(updated), transform, catalog,
                                    txn, exec_ctx, stats);
  if (!rewrite_st.ok()) {
    return rewrite_st;
  }

  // Stream-revalidate outgoing FKs referencing `col_id` and incoming child FKs
  // referencing `col_id` against the freshly committed table & indexes.
  auto refreshed_res = cat_view.GetTableById(cur.table_id);
  if (!refreshed_res.ok()) {
    return refreshed_res.status();
  }
  const TableCatalogEntry& tbl_now = *refreshed_res.value();

  for (const ForeignKeyConstraintDef& fk : tbl_now.foreign_keys) {
    if (std::find(fk.col_ids.begin(), fk.col_ids.end(), col_id) ==
        fk.col_ids.end()) {
      continue;
    }
    const TableCatalogEntry* parent_ptr = &tbl_now;
    std::shared_ptr<const TableCatalogEntry> parent_holder;
    if (fk.ref_table_id != tbl_now.table_id) {
      auto p_res = cat_view.GetTableById(fk.ref_table_id);
      if (!p_res.ok()) {
        return p_res.status();
      }
      parent_holder = std::move(p_res).value();
      parent_ptr = parent_holder.get();
    }
    if (Status st = StreamValidateTableRows(
            tbl_now, *txn, exec_ctx,
            [&](std::span<const Value> row) -> Status {
              return VerifyChildRowMatchesParentFk(tbl_now, fk, *parent_ptr,
                                                   row, *txn, exec_ctx);
            });
        !st.ok()) {
      return st;
    }
  }

  for (const auto& [child_tbl_old, fk] : incoming_fks_touching_col) {
    if (child_tbl_old->table_id == tbl_now.table_id) {
      if (Status st = StreamValidateTableRows(
              tbl_now, *txn, exec_ctx,
              [&](std::span<const Value> row) -> Status {
                return VerifyChildRowMatchesParentFk(tbl_now, fk, tbl_now, row,
                                                     *txn, exec_ctx);
              });
          !st.ok()) {
        return st;
      }
      continue;
    }

    auto child_now_res = cat_view.GetTableById(child_tbl_old->table_id);
    if (!child_now_res.ok()) {
      return child_now_res.status();
    }
    const TableCatalogEntry& child_now = *child_now_res.value();
    if (Status st = StreamValidateTableRows(
            child_now, *txn, exec_ctx,
            [&](std::span<const Value> crow) -> Status {
              return VerifyChildRowMatchesParentFk(child_now, fk, tbl_now, crow,
                                                   *txn, exec_ctx);
            });
        !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

}  // namespace rocksql::ddl::alter_detail
