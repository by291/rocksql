// =============================================================================
// execution/fk_enforcer.cpp — Runtime FK Coordinator & Wave Orchestrator
// =============================================================================
//
// Coordinates immediate PostgreSQL `MATCH SIMPLE` referential integrity across
// DML sinks, delegating heavy lookup/cascade/cold-tier logic to focused TUs:
//   - `fk_enforcer.cpp` (this file): shared `fk_detail` helpers, lossless
//     cross-type conversion (`TryConvertForFkLookup`), event recording, and
//     `FinalizeAndVerify()` BFS wave + deferred `NO ACTION` + outgoing FK loop.
//   - `fk_enforcer_check.cpp`: parent/child lookups & outgoing FK checks.
//   - `fk_enforcer_cascade.cpp`: child `CHECK` validation & wave delete/update.
//   - `fk_enforcer_cold.cpp`: Stage 2B cold tiered child FK helpers.
// =============================================================================

#include "execution/fk_enforcer.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/base/status.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/fk_enforcer_internal.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "execution/tuple_utils.hpp"
#include "plan/physical_expr.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// =============================================================================
// Local Memory-Accounting & Key Comparison Helpers
// =============================================================================

uint64_t EstimateStringBytes(const std::string& s) noexcept {
  return static_cast<uint64_t>(sizeof(std::string) + s.capacity());
}

uint64_t EstimateU32VecBytes(const std::vector<uint32_t>& v) noexcept {
  return static_cast<uint64_t>(v.capacity()) * sizeof(uint32_t);
}

// Returns true iff two same-type values (possibly NULL) are distinct (used to
// decide whether a parent UPDATE actually modified a referenced key column).
bool SameTypeDistinct(const Value& a, const Value& b) {
  if (a.IsNull() && b.IsNull()) {
    return false;
  }
  if (a.IsNull() != b.IsNull()) {
    return true;
  }
  return !fk_detail::SameTypeNonNullEqual(a, b);
}

// Extracts the vector of key column values matching `col_ids`.
Result<std::vector<Value>> ExtractColsById(const TableCatalogEntry& tbl,
                                           std::span<const uint32_t> col_ids,
                                           std::span<const Value> row) {
  std::vector<Value> vals;
  vals.reserve(col_ids.size());
  for (uint32_t cid : col_ids) {
    const auto idx = tbl.FindColumnIndexById(cid);
    if (!idx.has_value() || *idx >= row.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "FkEnforcer: column ID missing in table metadata");
    }
    vals.push_back(row[*idx]);
  }
  return vals;
}

}  // namespace

// =============================================================================
// Shared Module-Private Helpers (`rocksql::fk_detail`)
// =============================================================================

namespace fk_detail {

std::string MakeRowToken(uint32_t table_id, std::string_view pk_key) {
  std::string tok;
  tok.reserve(sizeof(uint32_t) + pk_key.size());
  tok.push_back(static_cast<char>((table_id >> 24) & 0xFF));
  tok.push_back(static_cast<char>((table_id >> 16) & 0xFF));
  tok.push_back(static_cast<char>((table_id >> 8) & 0xFF));
  tok.push_back(static_cast<char>(table_id & 0xFF));
  tok.append(pk_key.data(), pk_key.size());
  return tok;
}

uint64_t EstimateValueVecBytes(const std::vector<Value>& vals) noexcept {
  uint64_t bytes = static_cast<uint64_t>(vals.capacity()) * sizeof(Value);
  for (const Value& v : vals) {
    const uint64_t vb = EstimateValueMemoryBytes(v);
    if (vb > sizeof(Value)) {
      bytes += vb - sizeof(Value);
    }
  }
  return bytes;
}

uint64_t EstimateHashTokenBytes(std::string_view tok) noexcept {
  // Accounts `std::string` heap payload + `std::unordered_set` node links.
  return static_cast<uint64_t>(sizeof(std::string) + tok.size() + 32u);
}

Result<Value> EvalOneRow(const PhysicalExpr& expr,
                         std::span<const LogicalType> schema_types,
                         std::span<const Value> row_vals,
                         const ExecContext* exec_ctx) {
  DataChunk chunk;
  chunk.Initialize(schema_types, /*capacity=*/1);
  for (size_t c = 0; c < schema_types.size(); ++c) {
    chunk.data(c).SetValue(0, row_vals[c]);
  }
  chunk.SetCardinality(1);

  Vector out(expr.return_type, /*capacity=*/1);
  if (Status st = ExpressionExecutor::Evaluate(expr, chunk, &out, exec_ctx);
      !st.ok()) {
    return st;
  }
  Value val = out.GetValue(0);
  if (val.IsNull() && val.Type().id == TypeId::SQL_NULL) {
    val = Value::Null(expr.return_type);
  }
  return val;
}

bool SameTypeNonNullEqual(const Value& a, const Value& b) {
  if (a.IsNull() || b.IsNull()) {
    return false;
  }
  std::string enc_a;
  std::string enc_b;
  KeyCodec::EncodeValueAsc(a, &enc_a);
  KeyCodec::EncodeValueAsc(b, &enc_b);
  return enc_a == enc_b;
}

bool AnyNull(std::span<const Value> vals) noexcept {
  for (const Value& v : vals) {
    if (v.IsNull()) {
      return true;
    }
  }
  return false;
}

bool ChildRowMatchesConvertedKey(const TableCatalogEntry& child_table,
                                 const ForeignKeyConstraintDef& fk,
                                 std::span<const Value> child_row,
                                 std::span<const Value> expected_child_vals) {
  for (size_t i = 0; i < fk.col_ids.size(); ++i) {
    const auto cidx = child_table.FindColumnIndexById(fk.col_ids[i]);
    if (!cidx.has_value()) {
      return false;
    }
    if (!SameTypeNonNullEqual(child_row[*cidx], expected_child_vals[i])) {
      return false;
    }
  }
  return true;
}

}  // namespace fk_detail

// =============================================================================
// FkEnforcer::TryConvertForFkLookup
// =============================================================================

Result<std::optional<Value>> FkEnforcer::TryConvertForFkLookup(
    const Value& src_val, const LogicalType& target_type,
    const ExecContext* exec_ctx) {
  if (src_val.IsNull()) {
    return std::optional<Value>(Value::Null(target_type));
  }
  if (src_val.Type() == target_type) {
    return std::optional<Value>(src_val);
  }

  const LogicalType sup = CommonSuperType(src_val.Type(), target_type);
  if (sup.id == TypeId::INVALID) {
    return std::optional<Value>(std::nullopt);
  }

  // Step 1: Cast `src_val -> target_type`. Overflow or parse failure means no
  // value of `target_type` can equal `src_val`.
  PhysicalCastExpr to_target(std::make_unique<PhysicalConstantExpr>(src_val),
                             target_type);
  auto cast_res = fk_detail::EvalOneRow(to_target, {}, {}, exec_ctx);
  if (!cast_res.ok()) {
    return std::optional<Value>(std::nullopt);
  }
  const Value converted = std::move(cast_res).value();

  // Step 2: Verify exact equality `src_val = converted` in `sup` so lossy
  // conversions (e.g. `1.5 -> 1`, `2026-11-30 12:34:56 -> 2026-11-30`) never
  // falsely match.
  std::unique_ptr<PhysicalExpr> lhs =
      std::make_unique<PhysicalConstantExpr>(src_val);
  if (src_val.Type() != sup) {
    lhs = std::make_unique<PhysicalCastExpr>(std::move(lhs), sup);
  }
  std::unique_ptr<PhysicalExpr> rhs =
      std::make_unique<PhysicalConstantExpr>(converted);
  if (converted.Type() != sup) {
    rhs = std::make_unique<PhysicalCastExpr>(std::move(rhs), sup);
  }

  PhysicalBinaryExpr eq_expr(BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
                             std::move(lhs), std::move(rhs));
  auto eq_res = fk_detail::EvalOneRow(eq_expr, {}, {}, exec_ctx);
  if (!eq_res.ok() || eq_res.value().IsNull() || !eq_res.value().GetBool()) {
    return std::optional<Value>(std::nullopt);
  }

  return std::optional<Value>(converted);
}

// =============================================================================
// Construction & Event Recording
// =============================================================================

FkEnforcer::FkEnforcer(
    Transaction* txn, Catalog* catalog, const ExecContext* exec_ctx,
    std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs)
    : txn_(txn),
      catalog_(catalog),
      exec_ctx_(exec_ctx),
      fk_cascade_exprs_(std::move(fk_cascade_exprs)),
      tracker_(MakeOperatorPool(exec_ctx, /*work_mem_bytes=*/0,
                                /*is_spillable=*/false)),
      child_checks_res_(&tracker_),
      parent_events_res_(&tracker_),
      deferred_no_action_res_(&tracker_),
      deleted_tokens_res_(&tracker_) {}

FkEnforcer::~FkEnforcer() noexcept {
  ResetTrackedState();
}

void FkEnforcer::ResetTrackedState() noexcept {
  std::vector<ChildCheckItem>().swap(child_checks_);
  std::vector<ParentEvent>().swap(parent_events_);
  std::vector<NoActionCheckItem>().swap(deferred_no_action_);
  deleted_row_tokens_.clear();
  child_checks_res_.Reset();
  parent_events_res_.Reset();
  deferred_no_action_res_.Reset();
  deleted_tokens_res_.Reset();
}

Status FkEnforcer::RecordChildRow(
    std::shared_ptr<const TableCatalogEntry> child_table,
    std::vector<Value> row_values) {
  if (child_table == nullptr || child_table->foreign_keys.empty()) {
    return Status::Ok();
  }
  std::vector<Value> pk_vals;
  std::string pk_key =
      detail::EncodePkFromRowValues(*child_table, row_values, &pk_vals);
  const uint64_t item_bytes = sizeof(ChildCheckItem) + pk_key.capacity() +
                              fk_detail::EstimateValueVecBytes(row_values);
  if (Status st = child_checks_res_.TryAdd(item_bytes); !st.ok()) {
    return st;
  }
  child_checks_.push_back(ChildCheckItem{
      std::move(child_table), std::move(pk_key), std::move(row_values)});
  return Status::Ok();
}

Status FkEnforcer::RecordParentDelete(
    std::shared_ptr<const TableCatalogEntry> parent_table,
    std::vector<Value> old_row_values) {
  if (parent_table == nullptr) {
    return Status::Ok();
  }
  std::vector<Value> pk_vals;
  const std::string pk_key =
      detail::EncodePkFromRowValues(*parent_table, old_row_values, &pk_vals);
  std::string token = fk_detail::MakeRowToken(parent_table->table_id, pk_key);
  const uint64_t tok_bytes = deleted_row_tokens_.contains(token)
                                 ? 0u
                                 : fk_detail::EstimateHashTokenBytes(token);
  const uint64_t ev_bytes =
      sizeof(ParentEvent) + fk_detail::EstimateValueVecBytes(old_row_values);
  if (tok_bytes > 0u) {
    if (Status st = deleted_tokens_res_.TryAdd(tok_bytes); !st.ok()) {
      return st;
    }
  }
  if (Status st = parent_events_res_.TryAdd(ev_bytes); !st.ok()) {
    deleted_tokens_res_.Release(tok_bytes);
    return st;
  }

  deleted_row_tokens_.insert(std::move(token));
  parent_events_.push_back(ParentEvent{/*is_delete=*/true,
                                       std::move(parent_table),
                                       std::move(old_row_values),
                                       {}});
  return Status::Ok();
}

Status FkEnforcer::RecordParentUpdate(
    std::shared_ptr<const TableCatalogEntry> parent_table,
    std::vector<Value> old_row_values, std::vector<Value> new_row_values) {
  if (parent_table == nullptr) {
    return Status::Ok();
  }
  const uint64_t ev_bytes = sizeof(ParentEvent) +
                            fk_detail::EstimateValueVecBytes(old_row_values) +
                            fk_detail::EstimateValueVecBytes(new_row_values);
  if (Status st = parent_events_res_.TryAdd(ev_bytes); !st.ok()) {
    return st;
  }
  parent_events_.push_back(
      ParentEvent{/*is_delete=*/false, std::move(parent_table),
                  std::move(old_row_values), std::move(new_row_values)});
  return Status::Ok();
}

// =============================================================================
// FkEnforcer::FinalizeAndVerify
// =============================================================================

Status FkEnforcer::FinalizeAndVerify() {
  struct ScopeCleanup {
    FkEnforcer* self = nullptr;
    ~ScopeCleanup() noexcept {
      if (self != nullptr) {
        self->ResetTrackedState();
      }
    }
  } cleanup_guard{this};

  // ---------------------------------------------------------------------------
  // Step A: BFS Parent -> Child Cascade & RESTRICT Wave Loop
  // ---------------------------------------------------------------------------
  size_t depth = 0;
  while (!parent_events_.empty()) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (depth >= kMaxFkCascadeDepth) {
      return Status::Errorf(SqlState::STATEMENT_TOO_COMPLEX,
                            "foreign key cascade depth limit ({}) exceeded",
                            kMaxFkCascadeDepth);
    }

    TrackedReservation wave_res = std::move(parent_events_res_);
    std::vector<ParentEvent> wave = std::move(parent_events_);
    parent_events_.clear();
    std::vector<ParentEvent> next_wave;
    TrackedReservation next_wave_res(&tracker_);

    // Group wave events by parent `table_id` while preserving deterministic
    // order.
    std::map<uint32_t, std::vector<const ParentEvent*>> events_by_parent;
    for (const ParentEvent& ev : wave) {
      events_by_parent[ev.parent_table->table_id].push_back(&ev);
    }

    // Precompute per-FK wave work items across all parent tables in this wave,
    // then run strictly in two passes:
    //   Pass 1: Evaluate ALL `RESTRICT` checks BEFORE any wave mutations run
    //           (so an earlier `CASCADE` in the same wave can never mask a
    //           sibling `RESTRICT` constraint).
    //   Pass 2: Execute `CASCADE` / `SET NULL` / `SET DEFAULT` mutations and
    //           enqueue deferred `NO ACTION` checks.
    struct UpdKeyPair {
      std::vector<Value> old_key;
      std::vector<Value> new_key;
    };
    struct FkWaveItem {
      std::shared_ptr<const TableCatalogEntry> parent_tbl;
      std::shared_ptr<const TableCatalogEntry> child_tbl;
      ForeignKeyConstraintDef fk;
      std::vector<std::vector<Value>> del_old_keys;
      std::vector<UpdKeyPair> upd_keys;
    };
    std::vector<FkWaveItem> wave_items;

    for (const auto& [parent_tid, evs] : events_by_parent) {
      const auto referencing = catalog_->ListReferencingForeignKeys(
          parent_tid, CatalogReadContext{txn_});

      // Inherited outgoing FKs on declarative child partitions bump the
      // referenced table's `topology_epoch` (not `schema_epoch`) so
      // `VerifyOutgoingFks` on child `INSERT` stays free of false `40001`.
      // Here, on parent `DELETE`/`UPDATE` under `REPEATABLE READ` /
      // `SERIALIZABLE`, verify no post-snapshot referencing partition appeared
      // since `txn_->read_ts()`, preventing silent orphaned FK rows.
      if (txn_ != nullptr &&
          txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
          catalog_->GetTableTopologyEpoch(parent_tid, txn_) !=
              catalog_->GetTableTopologyEpoch(parent_tid, nullptr)) {
        const auto latest_ref = catalog_->ListReferencingForeignKeys(
            parent_tid, CatalogReadContext{});
        ankerl::unordered_dense::set<uint32_t> visible_child_ids;
        visible_child_ids.reserve(referencing.size());
        for (const auto& [child_tbl, _] : referencing) {
          visible_child_ids.insert(child_tbl->table_id);
        }
        for (const auto& [lat_child, _] : latest_ref) {
          if (!visible_child_ids.contains(lat_child->table_id)) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent referencing "
                "partition change");
          }
        }
      }

      if (referencing.empty()) {
        continue;
      }

      const auto& parent_tbl = evs[0]->parent_table;
      for (const auto& [child_tbl, fk] : referencing) {
        if (Status st =
                Catalog::CheckTableSnapshotCompatible(*child_tbl, *txn_);
            !st.ok()) {
          return st;
        }
        if (Status st =
                catalog_->CheckTableWriteCompatible(child_tbl->table_id, *txn_);
            !st.ok()) {
          return st;
        }
        if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
            child_tbl->effective_storage_id_for_read_ts(txn_->read_ts()) !=
                child_tbl->effective_storage_id()) {
          return Status::Error(
              SqlState::SERIALIZATION_FAILURE,
              "could not serialize access due to concurrent update");
        }

        FkWaveItem item{parent_tbl, child_tbl, fk, {}, {}};
        for (const ParentEvent* ev : evs) {
          auto old_vals_res =
              ExtractColsById(*parent_tbl, fk.ref_col_ids, ev->old_row);
          if (!old_vals_res.ok()) {
            return old_vals_res.status();
          }
          if (fk_detail::AnyNull(old_vals_res.value())) {
            continue;
          }

          if (ev->is_delete) {
            item.del_old_keys.push_back(std::move(old_vals_res).value());
          } else {
            auto new_vals_res =
                ExtractColsById(*parent_tbl, fk.ref_col_ids, ev->new_row);
            if (!new_vals_res.ok()) {
              return new_vals_res.status();
            }
            bool key_changed = false;
            for (size_t i = 0; i < old_vals_res.value().size(); ++i) {
              if (SameTypeDistinct(old_vals_res.value()[i],
                                   new_vals_res.value()[i])) {
                key_changed = true;
                break;
              }
            }
            if (key_changed) {
              item.upd_keys.push_back(
                  UpdKeyPair{std::move(old_vals_res).value(),
                             std::move(new_vals_res).value()});
            }
          }
        }

        if (!item.del_old_keys.empty() || !item.upd_keys.empty()) {
          wave_items.push_back(std::move(item));
        }
      }
    }

    // Pass 1: Evaluate all `RESTRICT` checks on un-mutated wave state.
    uint64_t restrict_checked = 0;
    for (const FkWaveItem& item : wave_items) {
      if (!item.del_old_keys.empty() &&
          item.fk.on_delete == ForeignKeyAction::RESTRICT) {
        for (const auto& old_key : item.del_old_keys) {
          if (exec_ctx_ != nullptr && (++restrict_checked & 255u) == 0u) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              return st;
            }
          }
          TrackedReservation restrict_res(&tracker_);
          auto m_res = FindMatchingChildRows(*item.child_tbl, item.fk, old_key,
                                             &restrict_res);
          if (!m_res.ok()) {
            return m_res.status();
          }
          if (!m_res.value().empty()) {
            if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
              for (const auto& m : m_res.value()) {
                if (m.from_post_snapshot_commit) {
                  return Status::Error(
                      SqlState::SERIALIZATION_FAILURE,
                      "could not serialize access due to concurrent child "
                      "insert referencing deleted parent");
                }
              }
            }
            return Status::Errorf(
                SqlState::FOREIGN_KEY_VIOLATION,
                "update or delete on table \"{}\" violates foreign key "
                "constraint \"{}\" on table \"{}\"",
                item.parent_tbl->table_name, item.fk.name,
                item.child_tbl->table_name);
          }
        }
      }

      if (!item.upd_keys.empty() &&
          item.fk.on_update == ForeignKeyAction::RESTRICT) {
        for (const UpdKeyPair& kp : item.upd_keys) {
          if (exec_ctx_ != nullptr && (++restrict_checked & 255u) == 0u) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              return st;
            }
          }
          TrackedReservation restrict_res(&tracker_);
          auto m_res = FindMatchingChildRows(*item.child_tbl, item.fk,
                                             kp.old_key, &restrict_res);
          if (!m_res.ok()) {
            return m_res.status();
          }
          if (!m_res.value().empty()) {
            if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
              for (const auto& m : m_res.value()) {
                if (m.from_post_snapshot_commit) {
                  return Status::Error(
                      SqlState::SERIALIZATION_FAILURE,
                      "could not serialize access due to concurrent child "
                      "insert referencing updated parent");
                }
              }
            }
            return Status::Errorf(
                SqlState::FOREIGN_KEY_VIOLATION,
                "update or delete on table \"{}\" violates foreign key "
                "constraint \"{}\" on table \"{}\"",
                item.parent_tbl->table_name, item.fk.name,
                item.child_tbl->table_name);
          }
        }
      }
    }

    // Pass 2: Execute `CASCADE` / `SET NULL` / `SET DEFAULT` mutations and
    // enqueue deferred `NO ACTION` checks.
    uint64_t cascade_keys_visited = 0;
    for (FkWaveItem& item : wave_items) {
      if (!item.del_old_keys.empty() &&
          item.fk.on_delete != ForeignKeyAction::RESTRICT) {
        if (item.fk.on_delete == ForeignKeyAction::NO_ACTION) {
          for (auto& old_key : item.del_old_keys) {
            if (exec_ctx_ != nullptr && (++cascade_keys_visited & 255u) == 0u) {
              if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                return st;
              }
            }
            const uint64_t na_bytes = sizeof(NoActionCheckItem) +
                                      EstimateStringBytes(item.fk.name) +
                                      EstimateU32VecBytes(item.fk.col_ids) +
                                      EstimateU32VecBytes(item.fk.ref_col_ids) +
                                      fk_detail::EstimateValueVecBytes(old_key);
            if (Status st = deferred_no_action_res_.TryAdd(na_bytes);
                !st.ok()) {
              return st;
            }
            deferred_no_action_.push_back(NoActionCheckItem{
                item.parent_tbl, item.child_tbl, item.fk, std::move(old_key)});
          }
        } else {
          // Snapshot all matched child rows across the wave BEFORE mutating.
          TrackedReservation wave_match_res(&tracker_);
          std::unordered_set<std::string> seen_child_pks;
          std::vector<MatchedChildRow> wave_matches;
          for (const auto& old_key : item.del_old_keys) {
            if (exec_ctx_ != nullptr && (++cascade_keys_visited & 255u) == 0u) {
              if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                return st;
              }
            }
            auto m_res = FindMatchingChildRows(*item.child_tbl, item.fk,
                                               old_key, &wave_match_res);
            if (!m_res.ok()) {
              return m_res.status();
            }
            for (MatchedChildRow& m : m_res.value()) {
              if (!seen_child_pks.contains(m.pk_key)) {
                if (Status st = wave_match_res.TryAdd(
                        fk_detail::EstimateHashTokenBytes(m.pk_key));
                    !st.ok()) {
                  return st;
                }
                seen_child_pks.insert(m.pk_key);
                wave_matches.push_back(std::move(m));
              }
            }
          }

          if (item.fk.on_delete == ForeignKeyAction::CASCADE) {
            if (Status st =
                    ApplyChildWaveDelete(item.child_tbl, item.fk, wave_matches,
                                         &next_wave, &next_wave_res);
                !st.ok()) {
              return st;
            }
          } else {
            std::vector<ChildWaveUpdateSpec> specs;
            specs.reserve(wave_matches.size());
            for (MatchedChildRow& m : wave_matches) {
              specs.push_back(ChildWaveUpdateSpec{std::move(m), {}});
            }
            if (Status st = ApplyChildWaveUpdate(item.child_tbl, item.fk,
                                                 item.fk.on_delete, specs,
                                                 &next_wave, &next_wave_res);
                !st.ok()) {
              return st;
            }
          }
        }
      }

      if (!item.upd_keys.empty() &&
          item.fk.on_update != ForeignKeyAction::RESTRICT) {
        if (item.fk.on_update == ForeignKeyAction::NO_ACTION) {
          for (UpdKeyPair& kp : item.upd_keys) {
            if (exec_ctx_ != nullptr && (++cascade_keys_visited & 255u) == 0u) {
              if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                return st;
              }
            }
            const uint64_t na_bytes =
                sizeof(NoActionCheckItem) + EstimateStringBytes(item.fk.name) +
                EstimateU32VecBytes(item.fk.col_ids) +
                EstimateU32VecBytes(item.fk.ref_col_ids) +
                fk_detail::EstimateValueVecBytes(kp.old_key);
            if (Status st = deferred_no_action_res_.TryAdd(na_bytes);
                !st.ok()) {
              return st;
            }
            deferred_no_action_.push_back(
                NoActionCheckItem{item.parent_tbl, item.child_tbl, item.fk,
                                  std::move(kp.old_key)});
          }
        } else {
          // Snapshot all matched child rows for ALL parent update events in
          // this wave BEFORE applying any child mutation so multi-row PK shifts
          // (`1->2, 2->3`) shift every child row strictly ONCE.
          TrackedReservation wave_match_res(&tracker_);
          std::unordered_set<std::string> seen_child_pks;
          std::vector<ChildWaveUpdateSpec> specs;
          for (const UpdKeyPair& kp : item.upd_keys) {
            if (exec_ctx_ != nullptr && (++cascade_keys_visited & 255u) == 0u) {
              if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                return st;
              }
            }
            auto m_res = FindMatchingChildRows(*item.child_tbl, item.fk,
                                               kp.old_key, &wave_match_res);
            if (!m_res.ok()) {
              return m_res.status();
            }
            for (MatchedChildRow& m : m_res.value()) {
              if (!seen_child_pks.contains(m.pk_key)) {
                if (Status st = wave_match_res.TryAdd(
                        fk_detail::EstimateHashTokenBytes(m.pk_key) +
                        fk_detail::EstimateValueVecBytes(kp.new_key));
                    !st.ok()) {
                  return st;
                }
                seen_child_pks.insert(m.pk_key);
                specs.push_back(ChildWaveUpdateSpec{std::move(m), kp.new_key});
              }
            }
          }
          if (Status st = ApplyChildWaveUpdate(item.child_tbl, item.fk,
                                               item.fk.on_update, specs,
                                               &next_wave, &next_wave_res);
              !st.ok()) {
            return st;
          }
        }
      }
    }

    parent_events_ = std::move(next_wave);
    parent_events_res_ = std::move(next_wave_res);
    ++depth;
  }

  // ---------------------------------------------------------------------------
  // Step B: Deferred `NO ACTION` Checks (after all cascades & PK shifts)
  // ---------------------------------------------------------------------------
  uint64_t deferred_checked = 0;
  for (const NoActionCheckItem& chk : deferred_no_action_) {
    if (exec_ctx_ != nullptr && (++deferred_checked & 255u) == 0u) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    // If another parent row still holds `old_parent_key_vals` (e.g. `UPDATE
    // parent SET id = id + 1`), `NO ACTION` succeeds without error!
    auto parent_still = FindParentRowPkIncludingStatement(
        *chk.parent_table, chk.fk.ref_col_ids, chk.old_parent_key_vals);
    if (!parent_still.ok()) {
      return parent_still.status();
    }
    if (parent_still.value().has_value()) {
      continue;
    }

    TrackedReservation na_match_res(&tracker_);
    auto m_res = FindMatchingChildRows(*chk.child_table, chk.fk,
                                       chk.old_parent_key_vals, &na_match_res);
    if (!m_res.ok()) {
      return m_res.status();
    }
    if (!m_res.value().empty()) {
      if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
        for (const MatchedChildRow& m : m_res.value()) {
          if (m.from_post_snapshot_commit) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent child "
                "modification referencing parent table \"" +
                    chk.parent_table->table_name + "\"");
          }
        }
      }
      return Status::Errorf(
          SqlState::FOREIGN_KEY_VIOLATION,
          "update or delete on table \"{}\" violates foreign key constraint "
          "\"{}\" on table \"{}\"",
          chk.parent_table->table_name, chk.fk.name,
          chk.child_table->table_name);
    }
  }

  // ---------------------------------------------------------------------------
  // Step C: Child -> Parent Existence Checks & Parent `SHARE` Row Locks
  // ---------------------------------------------------------------------------
  TrackedReservation verified_res(&tracker_);
  std::unordered_set<std::string> verified_child_tokens;
  uint64_t child_checked = 0;
  for (const ChildCheckItem& item : child_checks_) {
    if (exec_ctx_ != nullptr && (++child_checked & 255u) == 0u) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    const std::string tok =
        fk_detail::MakeRowToken(item.child_table->table_id, item.child_pk_key);
    if (verified_child_tokens.contains(tok)) {
      continue;
    }
    if (Status st = verified_res.TryAdd(fk_detail::EstimateHashTokenBytes(tok));
        !st.ok()) {
      return st;
    }
    verified_child_tokens.insert(tok);
    if (Status st =
            VerifyChildRowOutgoingFks(*item.child_table, item.child_pk_key);
        !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

}  // namespace rocksql
