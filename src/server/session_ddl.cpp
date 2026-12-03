// =============================================================================
// server/session_ddl.cpp — Table-Level MDL, DDL, ANALYZE & EXPLAIN Execution
// =============================================================================
//
// Implements `Session`'s metadata locking, schema modification, optimizer
// statistics collection, and query plan inspection handlers:
//   - Table/index Metadata Lock (MDL) acquisition (`AcquireMdlTargets`,
//     `AcquireDropIndexMdl` peek-sort-lock-verify retry loop, and
//     `AcquireStatementMdl`)
//   - Standalone (`IDLE`) and transactional (`IN_TXN`) DDL (`CREATE/DROP TABLE`,
//     `CREATE/DROP INDEX`)
//   - `ANALYZE [table]` MVCC snapshot scanning & CBO stats persistence
//   - `EXPLAIN [ANALYZE]` physical plan formatting & telemetry execution
// =============================================================================

#include "server/session.hpp"
#include "server/session_internal.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "execution/pipeline.hpp"
#include "optimizer/optimizer.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "planner/physical_plan.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/stats_analyzer.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

QueryResult FormatExplainQueryResult(const std::string& plan_text) {
  QueryResult result;
  result.command_tag = "EXPLAIN";
  result.columns.push_back(
      ColumnSchema{"QUERY PLAN", LogicalType{TypeId::TEXT}});

  // Split indented multi-line physical plan text into 1-column `TEXT` rows,
  // matching PostgreSQL's `EXPLAIN` output framing.
  std::istringstream lines(plan_text);
  std::string line;
  while (std::getline(lines, line)) {
    result.rows.push_back({Value::MakeText(std::move(line))});
  }

  return result;
}

// Adds `SCHEMA(s, SHARE)` MDL targets for every non-`pg_catalog` object
// target in `*targets` so `DROP SCHEMA` / `ALTER SCHEMA RENAME` (`EXCLUSIVE`
// on `SCHEMA(s)`, strictly ahead of `TABLE < INDEX < SEQUENCE`) serializes
// cleanly against concurrent queries, DML, and object DDL.
void AppendSchemaShareMdlForObjects(std::vector<MdlLockTarget>* targets) {
  const size_t initial_size = targets->size();
  for (size_t i = 0; i < initial_size; ++i) {
    const MdlLockTarget& t = (*targets)[i];
    if (t.domain == MdlObjectDomain::SCHEMA) {
      continue;
    }
    const std::string sch =
        t.schema.empty() ? std::string(Catalog::kDefaultSchema) : t.schema;
    if (sch == Catalog::kPgCatalogSchema) {
      continue;
    }
    targets->push_back(MdlLockTarget{
        LockResourceKind::OBJECT,
        sch,
        "",
        RowLockMode::SHARE,
        MdlObjectDomain::SCHEMA,
    });
  }
}

// Expands every `TABLE` MDL target in `*targets` that currently resolves to a
// `ViewCatalogEntry` into its transitive `dep_view_ids` and `dep_table_ids`
// (`SHARE` on `TABLE` + `SHARE` on each schema) so view expansion never races
// with concurrent `DROP`/`ALTER` on underlying views or base tables.
void ExpandViewReadClosure(const Catalog& cat,
                           std::vector<MdlLockTarget>* targets) {
  std::unordered_set<uint32_t> visited_vids;
  std::vector<uint32_t> view_queue;

  for (const MdlLockTarget& t : *targets) {
    if (t.domain != MdlObjectDomain::TABLE || t.name.empty()) {
      continue;
    }
    const std::string_view sch = t.schema.empty()
                                     ? std::string_view{Catalog::kDefaultSchema}
                                     : std::string_view{t.schema};
    if (auto vres = cat.GetView(sch, t.name);
        vres.ok() && visited_vids.insert(vres.value()->view_id).second) {
      view_queue.push_back(vres.value()->view_id);
    }
  }

  for (size_t qi = 0; qi < view_queue.size(); ++qi) {
    auto vres = cat.GetViewById(view_queue[qi]);
    if (!vres.ok()) {
      continue;
    }
    const ViewCatalogEntry& v = *vres.value();

    for (uint32_t dep_tid : v.dep_table_ids) {
      if (auto tres = cat.GetTableById(dep_tid); tres.ok()) {
        targets->push_back(MdlLockTarget{
            LockResourceKind::RELATION,
            tres.value()->schema_name,
            tres.value()->table_name,
            RowLockMode::SHARE,
            MdlObjectDomain::TABLE,
        });
      }
    }

    for (uint32_t dep_vid : v.dep_view_ids) {
      if (visited_vids.insert(dep_vid).second) {
        if (auto dv_res = cat.GetViewById(dep_vid); dv_res.ok()) {
          targets->push_back(MdlLockTarget{
              LockResourceKind::RELATION,
              dv_res.value()->schema_name,
              dv_res.value()->view_name,
              RowLockMode::SHARE,
              MdlObjectDomain::TABLE,
          });
          view_queue.push_back(dep_vid);
        }
      }
    }
  }
}

// Expands transitive dependent views (via `ListDependentViewsOfTable` and
// `ListDependentViewsOfView`) for `root_tids` and `root_vids`, appending
// `TABLE` targets with `dep_mode` (`EXCLUSIVE` for `CASCADE`, `SHARE` for
// `RESTRICT`).
void ExpandDependentViewsClosure(const Catalog& cat,
                                 const std::vector<uint32_t>& root_tids,
                                 const std::vector<uint32_t>& root_vids,
                                 RowLockMode dep_mode,
                                 std::vector<MdlLockTarget>* targets) {
  std::unordered_set<uint32_t> visited_vids;
  std::vector<uint32_t> queue;

  for (uint32_t tid : root_tids) {
    for (const auto& dep_v : cat.ListDependentViewsOfTable(tid)) {
      if (dep_v != nullptr && visited_vids.insert(dep_v->view_id).second) {
        targets->push_back(MdlLockTarget{
            LockResourceKind::RELATION,
            dep_v->schema_name,
            dep_v->view_name,
            dep_mode,
            MdlObjectDomain::TABLE,
        });
        queue.push_back(dep_v->view_id);
      }
    }
  }
  for (uint32_t vid : root_vids) {
    for (const auto& dep_v : cat.ListDependentViewsOfView(vid)) {
      if (dep_v != nullptr && visited_vids.insert(dep_v->view_id).second) {
        targets->push_back(MdlLockTarget{
            LockResourceKind::RELATION,
            dep_v->schema_name,
            dep_v->view_name,
            dep_mode,
            MdlObjectDomain::TABLE,
        });
        queue.push_back(dep_v->view_id);
      }
    }
  }

  for (size_t qi = 0; qi < queue.size(); ++qi) {
    for (const auto& dep_v : cat.ListDependentViewsOfView(queue[qi])) {
      if (dep_v != nullptr && visited_vids.insert(dep_v->view_id).second) {
        targets->push_back(MdlLockTarget{
            LockResourceKind::RELATION,
            dep_v->schema_name,
            dep_v->view_name,
            dep_mode,
            MdlObjectDomain::TABLE,
        });
        queue.push_back(dep_v->view_id);
      }
    }
  }
}

}  // namespace

Status Session::AcquireMdlTargets(uint64_t owner_id,
                                  const std::vector<MdlLockTarget>& targets) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  LockManager* lock_mgr = txn_mgr->lock_manager();

  if (targets.empty()) {
    // Even statements requiring zero table/index MDL (e.g., scalar queries,
    // `pg_catalog.pg_locks`, transaction control) must still observe pending
    // cancellation, termination, or statement timeout promptly.
    if (activity_) {
      if (Status st = activity_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  if (lock_mgr == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::AcquireMdlTargets called without LockManager");
  }

  // Capture undo mark before acquiring multi-target MDL so any mid-list failure
  // (`40P01`, `55P03`, `57014`, `57P01`) atomically rolls back locks granted in
  // this call while preserving any pre-existing transaction locks.
  const size_t undo_mark = lock_mgr->CaptureUndoMark(owner_id);
  const uint32_t session_pid = activity_ ? activity_->pid() : conn_id_;

  for (const MdlLockTarget& target : targets) {
    const std::string_view schema_sv =
        target.schema.empty() ? std::string_view{Catalog::kDefaultSchema}
                              : std::string_view{target.schema};

    // Resolve `table_id` outside `LockManager::State::mu` so `pg_locks`
    // renders real `pg_class.oid` values for existing tables/indexes while
    // keeping `Catalog::cache_mu_` and `LockManager::State::mu` disjoint.
    // Sequences live in the `OBJECT` lock namespace (`mdl:seq:`) and leave
    // `table_id = 0` so `pg_locks` does not conflate sequence IDs with tables.
    uint32_t table_id = 0;
    std::string mdl_key;
    if (target.domain == MdlObjectDomain::SCHEMA) {
      mdl_key = LockManager::EncodeSchemaMdlKey(schema_sv);
    } else if (target.domain == MdlObjectDomain::TABLE) {
      if (auto tbl_res = catalog->GetTable(schema_sv, target.name);
          tbl_res.ok()) {
        table_id = tbl_res.value()->table_id;
      }
      mdl_key = LockManager::EncodeTableMdlKey(schema_sv, target.name);
    } else if (target.domain == MdlObjectDomain::INDEX) {
      if (auto idx_res = catalog->GetIndex(schema_sv, target.name);
          idx_res.ok()) {
        table_id = idx_res.value().table_id;
      }
      mdl_key = LockManager::EncodeIndexMdlKey(schema_sv, target.name);
    } else if (target.domain == MdlObjectDomain::TYPE) {
      mdl_key = LockManager::EncodeTypeMdlKey(schema_sv, target.name);
    } else {
      mdl_key = LockManager::EncodeSequenceMdlKey(schema_sv, target.name);
    }

    auto acq_res = lock_mgr->Acquire(
        owner_id, session_pid, table_id, mdl_key, target.mode,
        LockWaitPolicy::BLOCK, activity_.get(),
        gucs_.effective.lock_timeout_ms, target.kind);
    if (!acq_res.ok()) {
      lock_mgr->RollbackToUndoMark(owner_id, undo_mark);
      return acq_res.status();
    }
  }

  return Status::Ok();
}

Status Session::AcquireClosureMdl(
    uint64_t owner_id,
    const std::function<std::vector<MdlLockTarget>(const Catalog&)>&
        compute_targets,
    std::string_view op_name, std::vector<MdlLockTarget>* out_locked) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  LockManager* lock_mgr = txn_mgr->lock_manager();
  if (lock_mgr == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::AcquireClosureMdl called without LockManager");
  }

  // Generalized bounded peek-sort-lock-verify retry loop:
  //   1. Peek catalog to compute the full transitive MDL closure (FK parent /
  //      child tables, owning tables, owned sequences, schemas, views).
  //   2. Canonicalize & sort (`SCHEMA < TABLE < INDEX < SEQUENCE`,
  //      `EXCLUSIVE > SHARE`).
  //   3. Acquire all targets in one globally consistent order.
  //   4. Re-peek strictly under the granted locks; if concurrent DDL altered
  //      the closure between peek and grant, roll back only this attempt's
  //      locks and retry.
  constexpr int kMaxClosureRetries = 8;
  for (int attempt = 0; attempt <= kMaxClosureRetries; ++attempt) {
    std::vector<MdlLockTarget> targets = compute_targets(*catalog);
    CanonicalizeMdlTargets(&targets);

    const size_t undo_mark = lock_mgr->CaptureUndoMark(owner_id);
    if (Status acq_st = AcquireMdlTargets(owner_id, targets); !acq_st.ok()) {
      return acq_st;
    }

    std::vector<MdlLockTarget> verify = compute_targets(*catalog);
    CanonicalizeMdlTargets(&verify);
    if (verify == targets) {
      if (out_locked != nullptr) {
        *out_locked = std::move(targets);
      }
      return Status::Ok();
    }

    lock_mgr->RollbackToUndoMark(owner_id, undo_mark);
  }

  return Status::Errorf(
      SqlState::SERIALIZATION_FAILURE,
      "could not serialize access due to concurrent DDL during {}", op_name);
}

Status Session::AcquireDropIndexMdl(uint64_t owner_id,
                                    const ast::DropIndexStmt& stmt) {
  if (stmt.schema_name == "pg_catalog" || stmt.index_name.empty()) {
    return AcquireMdlTargets(owner_id, {});
  }

  const std::string norm_schema =
      stmt.schema_name.empty() ? std::string(Catalog::kDefaultSchema)
                               : stmt.schema_name;
  const RowLockMode child_mode =
      stmt.cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE;

  return AcquireClosureMdl(
      owner_id,
      [&](const Catalog& cat) {
        std::vector<MdlLockTarget> targets;
        std::string resolved_schema = stmt.schema_name;
        if (resolved_schema.empty()) {
          if (auto idx_r = cat.ResolveIndex("", stmt.index_name); idx_r.ok()) {
            resolved_schema = idx_r.value().schema_name;
          } else if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
            resolved_schema = cr.value();
          } else {
            resolved_schema = Catalog::kDefaultSchema;
          }
        }
        targets.push_back(MdlLockTarget{
            LockResourceKind::OBJECT,
            resolved_schema,
            stmt.index_name,
            RowLockMode::EXCLUSIVE,
            MdlObjectDomain::INDEX,
        });
        if (auto idx_res = cat.GetIndex(resolved_schema, stmt.index_name);
            idx_res.ok()) {
          if (auto tbl_res = cat.GetTableById(idx_res.value().table_id);
              tbl_res.ok()) {
            const auto& owner = *tbl_res.value();
            targets.push_back(MdlLockTarget{
                LockResourceKind::RELATION,
                owner.schema_name,
                owner.table_name,
                RowLockMode::EXCLUSIVE,
                MdlObjectDomain::TABLE,
            });
            for (const auto& [child_tbl, fk] :
                 cat.ListReferencingForeignKeys(owner.table_id)) {
              (void)fk;
              targets.push_back(MdlLockTarget{
                  LockResourceKind::RELATION,
                  child_tbl->schema_name,
                  child_tbl->table_name,
                  child_mode,
                  MdlObjectDomain::TABLE,
              });
            }
          }
        }
        AppendSchemaShareMdlForObjects(&targets);
        return targets;
      },
      "DROP INDEX");
}

Status Session::AcquireDropTableMdl(uint64_t owner_id,
                                    const ast::DropTableStmt& stmt) {
  std::vector<ast::TableRef> refs = stmt.targets;
  if (refs.empty() && !stmt.table_name.empty()) {
    refs.push_back(ast::TableRef{stmt.schema_name, stmt.table_name, {}});
  }
  if (refs.empty()) {
    return AcquireMdlTargets(owner_id, {});
  }

  const RowLockMode child_mode =
      stmt.cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE;

  return AcquireClosureMdl(
      owner_id,
      [&](const Catalog& cat) {
        std::vector<MdlLockTarget> targets;
        std::vector<uint32_t> root_tids;
        for (const ast::TableRef& ref : refs) {
          if (ref.schema_name == "pg_catalog" || ref.table_name.empty()) {
            continue;
          }
          std::string resolved_schema = ref.schema_name;
          if (resolved_schema.empty()) {
            if (auto rel_r = cat.ResolveRelation("", ref.table_name);
                rel_r.ok() && rel_r.value().kind != ResolvedRelationKind::NONE &&
                rel_r.value().schema_name != Catalog::kPgCatalogSchema) {
              resolved_schema = rel_r.value().schema_name;
            } else if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
              resolved_schema = cr.value();
            } else {
              resolved_schema = Catalog::kDefaultSchema;
            }
          }
          targets.push_back(MdlLockTarget{
              LockResourceKind::RELATION,
              resolved_schema,
              ref.table_name,
              RowLockMode::EXCLUSIVE,
              MdlObjectDomain::TABLE,
          });
          if (auto tbl_res = cat.GetTable(resolved_schema, ref.table_name);
              tbl_res.ok()) {
            const uint32_t tid = tbl_res.value()->table_id;
            root_tids.push_back(tid);
            for (const SequenceCatalogEntry& seq : cat.ListOwnedSequences(tid)) {
              targets.push_back(MdlLockTarget{
                  LockResourceKind::OBJECT,
                  seq.schema_name,
                  seq.seq_name,
                  RowLockMode::EXCLUSIVE,
                  MdlObjectDomain::SEQUENCE,
              });
            }
            for (const auto& [child_tbl, fk] :
                 cat.ListReferencingForeignKeys(tid)) {
              (void)fk;
              targets.push_back(MdlLockTarget{
                  LockResourceKind::RELATION,
                  child_tbl->schema_name,
                  child_tbl->table_name,
                  child_mode,
                  MdlObjectDomain::TABLE,
              });
            }
          }
        }
        ExpandDependentViewsClosure(cat, root_tids, {}, child_mode, &targets);
        AppendSchemaShareMdlForObjects(&targets);
        return targets;
      },
      "DROP TABLE");
}

Status Session::AcquireSequenceMdl(uint64_t owner_id,
                                   const ast::Statement& stmt) {
  TxnManager* txn_mgr = db_->txn_manager();
  LockManager* lock_mgr = txn_mgr->lock_manager();

  std::string raw_schema;
  std::string seq_name;
  std::string new_owner_schema;
  std::string new_owner_table;

  if (stmt.kind == ast::StmtKind::ALTER_SEQUENCE) {
    const auto& s = static_cast<const ast::AlterSequenceStmt&>(stmt);
    raw_schema = s.schema_name;
    seq_name = s.seq_name;
    if (s.options.has_owned_by && !s.options.owned_by_none &&
        !s.options.owned_by_table.empty()) {
      new_owner_schema = s.options.owned_by_schema.empty()
                             ? raw_schema
                             : s.options.owned_by_schema;
      new_owner_table = s.options.owned_by_table;
    }
  } else if (stmt.kind == ast::StmtKind::DROP_SEQUENCE) {
    const auto& s = static_cast<const ast::DropSequenceStmt&>(stmt);
    raw_schema = s.schema_name;
    seq_name = s.seq_name;
  } else {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::AcquireSequenceMdl called with non-sequence "
                         "statement");
  }

  if (raw_schema == "pg_catalog" || seq_name.empty()) {
    return AcquireMdlTargets(owner_id, {});
  }
  if (lock_mgr == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::AcquireSequenceMdl called without LockManager");
  }

  return AcquireClosureMdl(
      owner_id,
      [&](const Catalog& cat) {
        std::string norm_schema = raw_schema;
        if (norm_schema.empty()) {
          if (auto rel_r = cat.ResolveRelation("", seq_name);
              rel_r.ok() && rel_r.value().kind != ResolvedRelationKind::NONE &&
              rel_r.value().schema_name != Catalog::kPgCatalogSchema) {
            norm_schema = rel_r.value().schema_name;
          } else if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
            norm_schema = cr.value();
          } else {
            norm_schema = Catalog::kDefaultSchema;
          }
        }

        std::vector<MdlLockTarget> targets;
        targets.push_back(MdlLockTarget{
            LockResourceKind::OBJECT,
            norm_schema,
            seq_name,
            RowLockMode::EXCLUSIVE,
            MdlObjectDomain::SEQUENCE,
        });
        if (auto seq_res = cat.GetSequence(norm_schema, seq_name);
            seq_res.ok() && seq_res.value().owned_by_table_id != 0) {
          if (auto tbl_res = cat.GetTableById(seq_res.value().owned_by_table_id);
              tbl_res.ok()) {
            targets.push_back(MdlLockTarget{
                LockResourceKind::RELATION,
                tbl_res.value()->schema_name,
                tbl_res.value()->table_name,
                RowLockMode::SHARE,
                MdlObjectDomain::TABLE,
            });
          }
        }
        if (!new_owner_table.empty() && new_owner_schema != "pg_catalog") {
          std::string own_sch = new_owner_schema.empty() ? norm_schema
                                                         : new_owner_schema;
          targets.push_back(MdlLockTarget{
              LockResourceKind::RELATION,
              own_sch,
              new_owner_table,
              RowLockMode::SHARE,
              MdlObjectDomain::TABLE,
          });
        }
        AppendSchemaShareMdlForObjects(&targets);
        return targets;
      },
      "sequence DDL");
}

Status Session::AcquireStatementMdl(uint64_t owner_id,
                                    const ast::Statement& stmt,
                                    bool force_share,
                                    std::vector<MdlLockTarget>* out_locked) {
  // Shared transitive closure helper: given initial composite `type_id`s, adds
  // `dep_mode` MDL targets for all dependent composite types (transitively) and
  // all dependent views (transitively via `ExpandDependentViewsClosure`).
  auto expand_dependent_types_and_views =
      [&](const Catalog& cat, std::unordered_set<uint32_t> target_type_ids,
          RowLockMode dep_mode, std::vector<MdlLockTarget>* targets) {
        if (target_type_ids.empty()) {
          return;
        }
        bool grew = true;
        while (grew) {
          grew = false;
          for (const auto& ct : cat.ListCompositeTypes()) {
            if (ct == nullptr || target_type_ids.contains(ct->type_id)) {
              continue;
            }
            bool refs = false;
            std::function<void(const LogicalType&)> scan =
                [&](const LogicalType& t) {
                  if (refs) return;
                  if (t.id == TypeId::ARRAY) {
                    scan(t.ArrayElemType());
                  } else if (t.id == TypeId::STRUCT) {
                    const auto* si = t.GetStructInfo();
                    if (si != nullptr) {
                      if (si->type_oid != 0 &&
                          target_type_ids.contains(si->type_oid)) {
                        refs = true;
                        return;
                      }
                      for (const StructField& f : si->fields) {
                        scan(f.type);
                      }
                    }
                  }
                };
            for (const StructField& f : ct->fields) {
              scan(f.type);
            }
            if (refs) {
              target_type_ids.insert(ct->type_id);
              targets->push_back(MdlLockTarget{
                  LockResourceKind::OBJECT,
                  ct->schema_name,
                  ct->type_name,
                  dep_mode,
                  MdlObjectDomain::TYPE,
              });
              grew = true;
            }
          }
        }

        std::vector<uint32_t> dep_vids;
        for (const auto& v : cat.ListViews()) {
          if (v == nullptr) continue;
          bool refs = false;
          for (uint32_t tid : v->dep_type_ids) {
            if (target_type_ids.contains(tid)) {
              refs = true;
              break;
            }
          }
          if (!refs) {
            std::function<void(const LogicalType&)> scan_col =
                [&](const LogicalType& t) {
                  if (refs) return;
                  if (t.id == TypeId::ARRAY) {
                    scan_col(t.ArrayElemType());
                  } else if (t.id == TypeId::STRUCT) {
                    const auto* si = t.GetStructInfo();
                    if (si != nullptr) {
                      if (si->type_oid != 0 &&
                          target_type_ids.contains(si->type_oid)) {
                        refs = true;
                        return;
                      }
                      for (const StructField& f : si->fields) {
                        scan_col(f.type);
                      }
                    }
                  }
                };
            for (const ViewColumnDef& vc : v->columns) {
              scan_col(vc.type);
            }
          }
          if (refs) {
            targets->push_back(MdlLockTarget{
                LockResourceKind::RELATION,
                v->schema_name,
                v->view_name,
                dep_mode,
                MdlObjectDomain::TABLE,
            });
            dep_vids.push_back(v->view_id);
          }
        }
        if (!dep_vids.empty()) {
          ExpandDependentViewsClosure(cat, {}, dep_vids, dep_mode, targets);
        }
      };

  if (!force_share) {
    if (stmt.kind == ast::StmtKind::DROP_SCHEMA) {
      const auto& s = static_cast<const ast::DropSchemaStmt&>(stmt);
      const RowLockMode dep_mode =
          s.cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE;
      return AcquireClosureMdl(
          owner_id,
          [&](const Catalog& cat) {
            std::vector<MdlLockTarget> targets;
            std::vector<uint32_t> root_tids;
            std::vector<uint32_t> root_vids;
            std::unordered_set<uint32_t> root_type_ids;

            for (const std::string& sch : s.schema_names) {
              if (sch.empty() || sch == Catalog::kPgCatalogSchema) {
                continue;
              }
              targets.push_back(MdlLockTarget{
                  LockResourceKind::OBJECT,
                  sch,
                  "",
                  RowLockMode::EXCLUSIVE,
                  MdlObjectDomain::SCHEMA,
              });
              for (const auto& tbl : cat.ListTablesInSchema(sch)) {
                targets.push_back(MdlLockTarget{
                    LockResourceKind::RELATION,
                    tbl->schema_name,
                    tbl->table_name,
                    RowLockMode::EXCLUSIVE,
                    MdlObjectDomain::TABLE,
                });
                root_tids.push_back(tbl->table_id);
                for (const auto& [child_tbl, fk] :
                     cat.ListReferencingForeignKeys(tbl->table_id)) {
                  (void)fk;
                  targets.push_back(MdlLockTarget{
                      LockResourceKind::RELATION,
                      child_tbl->schema_name,
                      child_tbl->table_name,
                      dep_mode,
                      MdlObjectDomain::TABLE,
                  });
                }
              }
              for (const auto& view : cat.ListViewsInSchema(sch)) {
                targets.push_back(MdlLockTarget{
                    LockResourceKind::RELATION,
                    view->schema_name,
                    view->view_name,
                    RowLockMode::EXCLUSIVE,
                    MdlObjectDomain::TABLE,
                });
                root_vids.push_back(view->view_id);
              }
              for (const SequenceCatalogEntry& seq :
                   cat.ListSequencesInSchema(sch)) {
                targets.push_back(MdlLockTarget{
                    LockResourceKind::OBJECT,
                    seq.schema_name,
                    seq.seq_name,
                    RowLockMode::EXCLUSIVE,
                    MdlObjectDomain::SEQUENCE,
                });
              }
              for (const auto& ct : cat.ListCompositeTypesInSchema(sch)) {
                if (ct == nullptr) continue;
                targets.push_back(MdlLockTarget{
                    LockResourceKind::OBJECT,
                    ct->schema_name,
                    ct->type_name,
                    RowLockMode::EXCLUSIVE,
                    MdlObjectDomain::TYPE,
                });
                root_type_ids.insert(ct->type_id);
              }
            }

            ExpandDependentViewsClosure(cat, root_tids, root_vids, dep_mode,
                                        &targets);
            expand_dependent_types_and_views(cat, std::move(root_type_ids),
                                             dep_mode, &targets);
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "DROP SCHEMA");
    }

    if (stmt.kind == ast::StmtKind::ALTER_SCHEMA) {
      const auto& s = static_cast<const ast::AlterSchemaStmt&>(stmt);
      return AcquireClosureMdl(
          owner_id,
          [&](const Catalog& cat) {
            std::vector<MdlLockTarget> targets;
            if (!s.old_name.empty() && s.old_name != Catalog::kPgCatalogSchema) {
              targets.push_back(MdlLockTarget{
                  LockResourceKind::OBJECT,
                  s.old_name,
                  "",
                  RowLockMode::EXCLUSIVE,
                  MdlObjectDomain::SCHEMA,
              });
              std::vector<uint32_t> root_tids;
              std::vector<uint32_t> root_vids;
              std::unordered_set<uint32_t> root_type_ids;
              for (const auto& tbl : cat.ListTablesInSchema(s.old_name)) {
                targets.push_back(MdlLockTarget{
                    LockResourceKind::RELATION,
                    tbl->schema_name,
                    tbl->table_name,
                    RowLockMode::EXCLUSIVE,
                    MdlObjectDomain::TABLE,
                });
                root_tids.push_back(tbl->table_id);
              }
              for (const auto& view : cat.ListViewsInSchema(s.old_name)) {
                targets.push_back(MdlLockTarget{
                    LockResourceKind::RELATION,
                    view->schema_name,
                    view->view_name,
                    RowLockMode::EXCLUSIVE,
                    MdlObjectDomain::TABLE,
                });
                root_vids.push_back(view->view_id);
              }
              for (const SequenceCatalogEntry& seq :
                   cat.ListSequencesInSchema(s.old_name)) {
                targets.push_back(MdlLockTarget{
                    LockResourceKind::OBJECT,
                    seq.schema_name,
                    seq.seq_name,
                    RowLockMode::EXCLUSIVE,
                    MdlObjectDomain::SEQUENCE,
                });
              }
              for (const auto& ct : cat.ListCompositeTypesInSchema(s.old_name)) {
                if (ct == nullptr) continue;
                targets.push_back(MdlLockTarget{
                    LockResourceKind::OBJECT,
                    ct->schema_name,
                    ct->type_name,
                    RowLockMode::EXCLUSIVE,
                    MdlObjectDomain::TYPE,
                });
                root_type_ids.insert(ct->type_id);
              }
              ExpandDependentViewsClosure(cat, root_tids, root_vids,
                                          RowLockMode::SHARE, &targets);
              expand_dependent_types_and_views(cat, std::move(root_type_ids),
                                               RowLockMode::SHARE, &targets);
            }
            if (!s.new_name.empty() && s.new_name != Catalog::kPgCatalogSchema) {
              targets.push_back(MdlLockTarget{
                  LockResourceKind::OBJECT,
                  s.new_name,
                  "",
                  RowLockMode::EXCLUSIVE,
                  MdlObjectDomain::SCHEMA,
              });
            }
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "ALTER SCHEMA");
    }

    if (stmt.kind == ast::StmtKind::DROP_TYPE) {
      const auto& s = static_cast<const ast::DropTypeStmt&>(stmt);
      const RowLockMode dep_mode =
          s.cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE;
      return AcquireClosureMdl(
          owner_id,
          [&](const Catalog& cat) {
            std::vector<MdlLockTarget> targets;
            std::unordered_set<uint32_t> target_type_ids;
            for (const ast::TableRef& ref : s.targets) {
              if (ref.schema_name == Catalog::kPgCatalogSchema ||
                  ref.table_name.empty()) {
                continue;
              }
              std::string sch = ref.schema_name;
              if (auto ct_res = cat.ResolveCompositeType(sch, ref.table_name);
                  ct_res.ok() && ct_res.value() != nullptr) {
                sch = ct_res.value()->schema_name;
                target_type_ids.insert(ct_res.value()->type_id);
              } else if (sch.empty()) {
                auto create_res = cat.ResolveCreationSchema("");
                sch = create_res.ok() ? create_res.value()
                                      : std::string(Catalog::kDefaultSchema);
              }
              targets.push_back(MdlLockTarget{
                  LockResourceKind::OBJECT,
                  sch,
                  ref.table_name,
                  RowLockMode::EXCLUSIVE,
                  MdlObjectDomain::TYPE,
              });
            }
            expand_dependent_types_and_views(cat, std::move(target_type_ids),
                                             dep_mode, &targets);
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "DROP TYPE");
    }

    if (stmt.kind == ast::StmtKind::DROP_VIEW) {
      const auto& s = static_cast<const ast::DropViewStmt&>(stmt);
      const RowLockMode dep_mode =
          s.cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE;
      return AcquireClosureMdl(
          owner_id,
          [&](const Catalog& cat) {
            std::vector<MdlLockTarget> targets;
            std::vector<uint32_t> root_vids;
            for (const ast::TableRef& ref : s.targets) {
              if (ref.schema_name == Catalog::kPgCatalogSchema ||
                  ref.table_name.empty()) {
                continue;
              }
              std::string resolved_schema = ref.schema_name;
              if (resolved_schema.empty()) {
                if (auto rel_r = cat.ResolveRelation("", ref.table_name);
                    rel_r.ok() &&
                    rel_r.value().kind != ResolvedRelationKind::NONE &&
                    rel_r.value().schema_name != Catalog::kPgCatalogSchema) {
                  resolved_schema = rel_r.value().schema_name;
                } else if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
                  resolved_schema = cr.value();
                } else {
                  resolved_schema = Catalog::kDefaultSchema;
                }
              }
              targets.push_back(MdlLockTarget{
                  LockResourceKind::RELATION,
                  resolved_schema,
                  ref.table_name,
                  RowLockMode::EXCLUSIVE,
                  MdlObjectDomain::TABLE,
              });
              if (auto vres = cat.GetView(resolved_schema, ref.table_name);
                  vres.ok()) {
                root_vids.push_back(vres.value()->view_id);
              }
            }
            ExpandDependentViewsClosure(cat, {}, root_vids, dep_mode, &targets);
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "DROP VIEW");
    }

    if (stmt.kind == ast::StmtKind::ALTER_VIEW) {
      const auto& s = static_cast<const ast::AlterViewStmt&>(stmt);
      return AcquireClosureMdl(
          owner_id,
          [&](const Catalog& cat) {
            std::vector<MdlLockTarget> targets = ExtractMdlTargets(stmt, &cat);
            std::string resolved_schema = s.schema_name;
            if (resolved_schema.empty()) {
              if (auto rel_r = cat.ResolveRelation("", s.view_name);
                  rel_r.ok() &&
                  rel_r.value().kind == ResolvedRelationKind::VIEW) {
                resolved_schema = rel_r.value().schema_name;
              }
            }
            if (!resolved_schema.empty()) {
              if (auto vres = cat.GetView(resolved_schema, s.view_name);
                  vres.ok()) {
                ExpandDependentViewsClosure(cat, {}, {vres.value()->view_id},
                                            RowLockMode::SHARE, &targets);
              }
            }
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "ALTER VIEW");
    }

    if (stmt.kind == ast::StmtKind::DROP_INDEX) {
      return AcquireDropIndexMdl(
          owner_id, static_cast<const ast::DropIndexStmt&>(stmt));
    }
    if (stmt.kind == ast::StmtKind::DROP_TABLE) {
      return AcquireDropTableMdl(
          owner_id, static_cast<const ast::DropTableStmt&>(stmt));
    }
    if (stmt.kind == ast::StmtKind::ALTER_SEQUENCE ||
        stmt.kind == ast::StmtKind::DROP_SEQUENCE) {
      return AcquireSequenceMdl(owner_id, stmt);
    }

    if (stmt.kind == ast::StmtKind::TRUNCATE) {
      const auto& s = static_cast<const ast::TruncateStmt&>(stmt);
      return AcquireClosureMdl(
          owner_id,
          [&](const Catalog& cat) {
            std::vector<MdlLockTarget> targets;
            std::unordered_set<uint32_t> visited_tids;
            std::vector<uint32_t> queue;

            for (const ast::TableRef& ref : s.targets) {
              if (ref.schema_name == "pg_catalog" || ref.table_name.empty()) {
                continue;
              }
              std::string norm_schema = ref.schema_name;
              if (norm_schema.empty()) {
                if (auto rel_r = cat.ResolveRelation("", ref.table_name);
                    rel_r.ok() &&
                    rel_r.value().kind != ResolvedRelationKind::NONE &&
                    rel_r.value().schema_name != Catalog::kPgCatalogSchema) {
                  norm_schema = rel_r.value().schema_name;
                } else if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
                  norm_schema = cr.value();
                } else {
                  norm_schema = Catalog::kDefaultSchema;
                }
              }
              targets.push_back(MdlLockTarget{
                  LockResourceKind::RELATION, norm_schema, ref.table_name,
                  RowLockMode::EXCLUSIVE, MdlObjectDomain::TABLE});
              if (auto tbl_res = cat.GetTable(norm_schema, ref.table_name);
                  tbl_res.ok() &&
                  visited_tids.insert(tbl_res.value()->table_id).second) {
                queue.push_back(tbl_res.value()->table_id);
              }
            }

            for (size_t qi = 0; qi < queue.size(); ++qi) {
              const uint32_t tid = queue[qi];
              if (s.restart_identity) {
                for (const SequenceCatalogEntry& seq :
                     cat.ListOwnedSequences(tid)) {
                  targets.push_back(MdlLockTarget{
                      LockResourceKind::OBJECT, seq.schema_name, seq.seq_name,
                      RowLockMode::EXCLUSIVE, MdlObjectDomain::SEQUENCE});
                }
              }
              for (const auto& [child_tbl, fk] :
                   cat.ListReferencingForeignKeys(tid)) {
                (void)fk;
                targets.push_back(MdlLockTarget{
                    LockResourceKind::RELATION, child_tbl->schema_name,
                    child_tbl->table_name,
                    s.cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE,
                    MdlObjectDomain::TABLE});
                if (s.cascade &&
                    visited_tids.insert(child_tbl->table_id).second) {
                  queue.push_back(child_tbl->table_id);
                }
              }
            }
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "TRUNCATE");
    }

    if (stmt.kind == ast::StmtKind::ALTER_TABLE) {
      const auto& s = static_cast<const ast::AlterTableStmt&>(stmt);
      bool needs_child_check = false;
      bool has_cascade = false;
      bool needs_owned_seqs = false;
      bool needs_parent_check = false;
      bool needs_view_check = false;
      bool has_view_cascade = false;
      for (const ast::AlterTableAction& act : s.actions) {
        if (act.kind == ast::AlterTableActionKind::DROP_COLUMN ||
            act.kind == ast::AlterTableActionKind::DROP_CONSTRAINT ||
            act.kind == ast::AlterTableActionKind::ALTER_COLUMN_TYPE) {
          needs_child_check = true;
          if (act.cascade) {
            has_cascade = true;
          }
        }
        if (act.kind == ast::AlterTableActionKind::DROP_COLUMN ||
            act.kind == ast::AlterTableActionKind::ALTER_COLUMN_TYPE ||
            act.kind == ast::AlterTableActionKind::RENAME_TABLE ||
            act.kind == ast::AlterTableActionKind::RENAME_COLUMN) {
          needs_view_check = true;
          if (act.kind == ast::AlterTableActionKind::DROP_COLUMN &&
              act.cascade) {
            has_view_cascade = true;
          }
        }
        if (act.kind == ast::AlterTableActionKind::DROP_COLUMN ||
            act.kind == ast::AlterTableActionKind::ALTER_COLUMN_TYPE) {
          needs_owned_seqs = true;
        }
        if (act.kind == ast::AlterTableActionKind::ALTER_COLUMN_TYPE) {
          needs_parent_check = true;
        }
      }

      // Always route `ALTER TABLE` through `AcquireClosureMdl` so search_path
      // resolution, parent/child FKs, owned sequences, dependent views, and
      // schema `SHARE` locks remain atomic against concurrent `DROP/ALTER SCHEMA`.
      return AcquireClosureMdl(
          owner_id,
          [&](const Catalog& cat) {
            std::vector<MdlLockTarget> targets = ExtractMdlTargets(stmt, &cat);
            std::string norm_schema = s.schema_name;
            if (norm_schema.empty()) {
              if (auto rel_r = cat.ResolveRelation("", s.table_name);
                  rel_r.ok() &&
                  rel_r.value().kind != ResolvedRelationKind::NONE &&
                  rel_r.value().schema_name != Catalog::kPgCatalogSchema) {
                norm_schema = rel_r.value().schema_name;
              } else if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
                norm_schema = cr.value();
              } else {
                norm_schema = Catalog::kDefaultSchema;
              }
            }
            if (auto tbl_res = cat.GetTable(norm_schema, s.table_name);
                tbl_res.ok()) {
              const auto& tbl = *tbl_res.value();
              if (needs_child_check) {
                const RowLockMode cmode =
                    has_cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE;
                for (const auto& [child_tbl, fk] :
                     cat.ListReferencingForeignKeys(tbl.table_id)) {
                  (void)fk;
                  targets.push_back(MdlLockTarget{
                      LockResourceKind::RELATION, child_tbl->schema_name,
                      child_tbl->table_name, cmode, MdlObjectDomain::TABLE});
                }
              }
              if (needs_view_check) {
                ExpandDependentViewsClosure(
                    cat, {tbl.table_id}, {},
                    has_view_cascade ? RowLockMode::EXCLUSIVE
                                     : RowLockMode::SHARE,
                    &targets);
              }
              if (needs_parent_check) {
                for (const ForeignKeyConstraintDef& fk : tbl.foreign_keys) {
                  if (auto p_res = cat.GetTableById(fk.ref_table_id);
                      p_res.ok()) {
                    targets.push_back(MdlLockTarget{
                        LockResourceKind::RELATION, p_res.value()->schema_name,
                        p_res.value()->table_name, RowLockMode::SHARE,
                        MdlObjectDomain::TABLE});
                  }
                }
              }
              if (needs_owned_seqs) {
                for (const SequenceCatalogEntry& seq :
                     cat.ListOwnedSequences(tbl.table_id)) {
                  targets.push_back(MdlLockTarget{
                      LockResourceKind::OBJECT, seq.schema_name, seq.seq_name,
                      RowLockMode::EXCLUSIVE, MdlObjectDomain::SEQUENCE});
                }
              }
            }
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "ALTER TABLE", out_locked);
    }

    // DML (`INSERT`, `UPDATE`, `DELETE`) acquires `SHARE` MDL on the transitive
    // FK parent/child closure AND any views referenced in subqueries/CTEs/FROM
    // via `AcquireClosureMdl`.
    if (stmt.kind == ast::StmtKind::INSERT ||
        stmt.kind == ast::StmtKind::UPDATE ||
        stmt.kind == ast::StmtKind::DELETE) {
      std::string target_schema;
      std::string target_table;
      if (stmt.kind == ast::StmtKind::INSERT) {
        const auto& s = static_cast<const ast::InsertStmt&>(stmt);
        target_schema = s.schema_name;
        target_table = s.table_name;
      } else if (stmt.kind == ast::StmtKind::UPDATE) {
        const auto& s = static_cast<const ast::UpdateStmt&>(stmt);
        target_schema = s.target.schema_name;
        target_table = s.target.table_name;
      } else {
        const auto& s = static_cast<const ast::DeleteStmt&>(stmt);
        target_schema = s.target.schema_name;
        target_table = s.target.table_name;
      }

      if (!target_table.empty() && target_schema != "pg_catalog") {
        return AcquireClosureMdl(
            owner_id,
            [&](const Catalog& cat) {
              std::vector<MdlLockTarget> targets = ExtractMdlTargets(stmt, &cat);
              ExpandViewReadClosure(cat, &targets);

              std::string norm_schema = target_schema;
              if (norm_schema.empty()) {
                if (auto rel_r = cat.ResolveRelation("", target_table);
                    rel_r.ok() &&
                    rel_r.value().kind == ResolvedRelationKind::TABLE) {
                  norm_schema = rel_r.value().schema_name;
                } else {
                  norm_schema = Catalog::kDefaultSchema;
                }
              }
              auto root_res = cat.GetTable(norm_schema, target_table);
              if (!root_res.ok()) {
                AppendSchemaShareMdlForObjects(&targets);
                return targets;
              }

              std::unordered_set<uint32_t> visited;
              std::vector<uint32_t> queue;
              visited.insert(root_res.value()->table_id);
              queue.push_back(root_res.value()->table_id);

              for (size_t qi = 0; qi < queue.size(); ++qi) {
                auto tbl_res = cat.GetTableById(queue[qi]);
                if (!tbl_res.ok()) {
                  continue;
                }
                const auto& tbl = *tbl_res.value();

                // Outgoing parents (needed for child checks and `SET DEFAULT`).
                for (const ForeignKeyConstraintDef& fk : tbl.foreign_keys) {
                  if (visited.insert(fk.ref_table_id).second) {
                    if (auto p_res = cat.GetTableById(fk.ref_table_id);
                        p_res.ok()) {
                      targets.push_back(MdlLockTarget{
                          LockResourceKind::RELATION,
                          p_res.value()->schema_name,
                          p_res.value()->table_name, RowLockMode::SHARE,
                          MdlObjectDomain::TABLE});
                      queue.push_back(fk.ref_table_id);
                    }
                  }
                }

                // Incoming children (needed for `DELETE`, `UPDATE`, and
                // `INSERT ... ON CONFLICT DO UPDATE`).
                for (const auto& [child_tbl, fk] :
                     cat.ListReferencingForeignKeys(tbl.table_id)) {
                  (void)fk;
                  if (visited.insert(child_tbl->table_id).second) {
                    targets.push_back(MdlLockTarget{
                        LockResourceKind::RELATION, child_tbl->schema_name,
                        child_tbl->table_name, RowLockMode::SHARE,
                        MdlObjectDomain::TABLE});
                    queue.push_back(child_tbl->table_id);
                  }
                }
              }
              AppendSchemaShareMdlForObjects(&targets);
              return targets;
            },
            "DML");
      }
    }

    // `SELECT`, `EXPLAIN`, `CREATE TABLE AS`, `CREATE VIEW`, `CREATE TABLE`,
    // `CREATE INDEX`, `CREATE SEQUENCE`, and `ANALYZE` resolve unqualified
    // names via `ScopedSearchPath` (and queries/views may also expand nested
    // views); route all of them through `AcquireClosureMdl` so concurrent
    // `DROP/ALTER SCHEMA` or `DROP/ALTER VIEW` cannot shift target resolution
    // between peek and lock grant.
    if (stmt.kind == ast::StmtKind::SELECT ||
        stmt.kind == ast::StmtKind::EXPLAIN ||
        stmt.kind == ast::StmtKind::CREATE_TABLE_AS ||
        stmt.kind == ast::StmtKind::CREATE_VIEW ||
        stmt.kind == ast::StmtKind::CREATE_TABLE ||
        stmt.kind == ast::StmtKind::CREATE_INDEX ||
        stmt.kind == ast::StmtKind::CREATE_SEQUENCE ||
        stmt.kind == ast::StmtKind::CREATE_TYPE ||
        stmt.kind == ast::StmtKind::ANALYZE) {
      return AcquireClosureMdl(
          owner_id,
          [&](const Catalog& cat) {
            std::vector<MdlLockTarget> targets = ExtractMdlTargets(stmt, &cat);
            ExpandViewReadClosure(cat, &targets);
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "query/ddl", out_locked);
    }
  }

  std::vector<MdlLockTarget> targets = ExtractMdlTargets(stmt, db_->catalog());
  ExpandViewReadClosure(*db_->catalog(), &targets);
  AppendSchemaShareMdlForObjects(&targets);
  CanonicalizeMdlTargets(&targets);
  if (force_share) {
    // Extended Query `Parse` downgrades every extracted MDL target to `SHARE`
    // so prepare-time validation never acquires `EXCLUSIVE` DDL locks early.
    for (MdlLockTarget& target : targets) {
      target.mode = RowLockMode::SHARE;
    }
  }
  if (Status acq_st = AcquireMdlTargets(owner_id, targets); !acq_st.ok()) {
    return acq_st;
  }
  if (out_locked != nullptr) {
    *out_locked = std::move(targets);
  }
  return Status::Ok();
}

Status Session::AcquirePostBindDmlSequenceMdl(
    uint64_t owner_id, const BoundStatement& bound,
    std::vector<MdlLockTarget>* out_seq_targets) {
  const TableCatalogEntry* target_table = nullptr;
  bool is_delete = false;
  bool is_update_like = false;
  if (bound.kind == BoundStmtKind::INSERT) {
    const auto& ins = static_cast<const BoundInsert&>(bound);
    target_table = ins.table.get();
    is_update_like = ins.on_conflict.has_value() &&
                     ins.on_conflict->action == ast::OnConflictAction::DO_UPDATE;
  } else if (bound.kind == BoundStmtKind::UPDATE) {
    target_table = static_cast<const BoundUpdate&>(bound).table.get();
    is_update_like = true;
  } else if (bound.kind == BoundStmtKind::DELETE) {
    target_table = static_cast<const BoundDelete&>(bound).table.get();
    is_delete = true;
  }
  if (target_table == nullptr || db_ == nullptr || db_->catalog() == nullptr) {
    return Status::Ok();
  }

  Catalog* catalog = db_->catalog();
  std::vector<MdlLockTarget> seq_targets;

  auto collect_col_sequences = [&](const ColumnDef& col) {
    if (col.identity != IdentityKind::NONE && col.identity_seq_id != 0) {
      if (auto seq_res = catalog->GetSequenceById(col.identity_seq_id);
          seq_res.ok()) {
        seq_targets.push_back(MdlLockTarget{
            LockResourceKind::OBJECT,
            seq_res.value().schema_name,
            seq_res.value().seq_name,
            RowLockMode::SHARE,
            MdlObjectDomain::SEQUENCE,
        });
      }
    } else if (col.default_expr_sql.has_value()) {
      auto parsed = Parser::Parse("SELECT " + *col.default_expr_sql);
      if (parsed.ok() && !parsed.value().empty() &&
          parsed.value()[0] != nullptr) {
        for (MdlLockTarget& t :
             ExtractMdlTargets(*parsed.value()[0], catalog)) {
          if (t.domain == MdlObjectDomain::SEQUENCE) {
            t.mode = RowLockMode::SHARE;
            seq_targets.push_back(std::move(t));
          }
        }
      }
    }
  };

  // 1. Inspect the direct target table's `IDENTITY` columns and `DEFAULT`
  //    expressions (`INSERT` / `UPDATE ... SET col = DEFAULT`).
  if (!is_delete) {
    for (const ColumnDef& col : target_table->columns) {
      collect_col_sequences(col);
    }
  }

  // 2. Walk transitive incoming FK child tables reachable by `DELETE` or
  //    `UPDATE` / `ON CONFLICT DO UPDATE` cascades so any `SET DEFAULT` child
  //    column referencing an `IDENTITY` or `nextval(...)` sequence holds
  //    `SHARE` sequence MDL strictly AFTER table MDL (`TABLE < SEQUENCE`).
  if (is_delete || is_update_like) {
    // Queue stores `(table_id, triggered_by_delete)` pairs.
    std::vector<std::pair<uint32_t, bool>> queue;
    std::unordered_set<uint64_t> visited;
    auto push_state = [&](uint32_t tid, bool by_del) {
      const uint64_t key = (static_cast<uint64_t>(tid) << 1) | (by_del ? 1u : 0u);
      if (visited.insert(key).second) {
        queue.emplace_back(tid, by_del);
      }
    };
    push_state(target_table->table_id, is_delete);

    for (size_t qi = 0; qi < queue.size(); ++qi) {
      const auto [parent_tid, by_del] = queue[qi];
      for (const auto& [child_tbl, fk] :
           catalog->ListReferencingForeignKeys(parent_tid)) {
        const ForeignKeyAction act = by_del ? fk.on_delete : fk.on_update;
        if (act == ForeignKeyAction::SET_DEFAULT) {
          for (uint32_t cid : fk.col_ids) {
            if (const auto cidx = child_tbl->FindColumnIndexById(cid);
                cidx.has_value()) {
              collect_col_sequences(child_tbl->columns[*cidx]);
            }
          }
          // Updating child columns may trigger downstream `ON UPDATE` cascades.
          push_state(child_tbl->table_id, /*by_del=*/false);
        } else if (act == ForeignKeyAction::CASCADE) {
          push_state(child_tbl->table_id, by_del);
        } else if (act == ForeignKeyAction::SET_NULL) {
          push_state(child_tbl->table_id, /*by_del=*/false);
        }
      }
    }
  }

  if (seq_targets.empty()) {
    if (out_seq_targets != nullptr) {
      out_seq_targets->clear();
    }
    return Status::Ok();
  }

  CanonicalizeMdlTargets(&seq_targets);
  if (Status acq_st = AcquireMdlTargets(owner_id, seq_targets); !acq_st.ok()) {
    return acq_st;
  }

  if (out_seq_targets != nullptr) {
    *out_seq_targets = std::move(seq_targets);
  }
  return Status::Ok();
}

namespace session_detail {

std::vector<std::shared_ptr<const ViewCatalogEntry>>
CollectTransitiveDependentViewsReverseTopo(
    const Catalog& catalog,
    std::span<const std::shared_ptr<const ViewCatalogEntry>> seed_views) {
  std::vector<std::shared_ptr<const ViewCatalogEntry>> ordered;
  std::unordered_set<uint32_t> visited;

  auto dfs = [&](auto&& self,
                 const std::shared_ptr<const ViewCatalogEntry>& view) -> void {
    if (view == nullptr || !visited.insert(view->view_id).second) {
      return;
    }
    for (const auto& dep_view :
         catalog.ListDependentViewsOfView(view->view_id)) {
      self(self, dep_view);
    }
    ordered.push_back(view);
  };

  for (const auto& seed : seed_views) {
    dfs(dfs, seed);
  }
  return ordered;
}

}  // namespace session_detail

namespace {

bool UsesUnifiedTransactionalDdl(ast::StmtKind kind) noexcept {
  return kind == ast::StmtKind::CREATE_SCHEMA ||
         kind == ast::StmtKind::DROP_SCHEMA ||
         kind == ast::StmtKind::ALTER_SCHEMA ||
         kind == ast::StmtKind::CREATE_TYPE ||
         kind == ast::StmtKind::DROP_TYPE ||
         kind == ast::StmtKind::CREATE_VIEW ||
         kind == ast::StmtKind::DROP_VIEW ||
         kind == ast::StmtKind::ALTER_VIEW ||
         kind == ast::StmtKind::DROP_TABLE ||
         kind == ast::StmtKind::DROP_INDEX ||
         kind == ast::StmtKind::TRUNCATE ||
         kind == ast::StmtKind::CREATE_TABLE_AS ||
         kind == ast::StmtKind::ALTER_TABLE;
}

}  // namespace

Result<QueryResult> Session::ExecuteUnifiedDdlBody(
    const ast::Statement& stmt, Transaction* txn, const ExecContext* exec_ctx) {
  Catalog* catalog = db_->catalog();
  const uint64_t txn_id = txn->txn_id();
  const size_t sp_depth = txn->savepoint_depth();

  // ---------------------------------------------------------------------------
  // `CREATE SCHEMA [IF NOT EXISTS] schema_name`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_SCHEMA) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& create = static_cast<const BoundCreateSchema&>(*bound_res.value());
    auto sch_res = catalog->CreateSchemaInTxn(
        create.schema_name, create.if_not_exists, txn_id, sp_depth);
    if (!sch_res.ok()) {
      return sch_res.status();
    }
    return QueryResult{.command_tag = "CREATE SCHEMA"};
  }

  // ---------------------------------------------------------------------------
  // `DROP SCHEMA [IF EXISTS] s1 [, s2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_SCHEMA) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop = static_cast<const BoundDropSchema&>(*bound_res.value());

    std::vector<std::string> schemas_to_drop;
    std::unordered_set<std::string> drop_schema_set;
    for (const std::string& sch : drop.schema_names) {
      if (!catalog->GetSchema(sch).ok()) {
        if (drop.if_exists) {
          continue;
        }
        return Status::Errorf(SqlState::INVALID_SCHEMA_NAME,
                              "schema \"{}\" does not exist", sch);
      }
      if (drop_schema_set.insert(sch).second) {
        schemas_to_drop.push_back(sch);
      }
    }

    if (schemas_to_drop.empty()) {
      return QueryResult{.command_tag = "DROP SCHEMA"};
    }

    std::vector<std::shared_ptr<const TableCatalogEntry>> in_tables;
    std::unordered_set<uint32_t> in_tids;
    std::vector<std::shared_ptr<const ViewCatalogEntry>> seed_views;
    std::vector<SequenceCatalogEntry> in_seqs;
    std::vector<std::shared_ptr<const CompositeTypeEntry>> in_types;

    for (const std::string& sch : schemas_to_drop) {
      for (const auto& tbl : catalog->ListTablesInSchema(sch)) {
        if (in_tids.insert(tbl->table_id).second) {
          in_tables.push_back(tbl);
        }
      }
      for (const auto& view : catalog->ListViewsInSchema(sch)) {
        seed_views.push_back(view);
      }
      for (const SequenceCatalogEntry& seq :
           catalog->ListSequencesInSchema(sch)) {
        in_seqs.push_back(seq);
      }
      for (const auto& ct : catalog->ListCompositeTypesInSchema(sch)) {
        if (ct != nullptr) {
          in_types.push_back(ct);
        }
      }
    }

    if (!drop.cascade) {
      if (!in_tables.empty() || !seed_views.empty() || !in_seqs.empty() ||
          !in_types.empty()) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop schema \"{}\" because other objects depend on it",
            schemas_to_drop.front());
      }
      for (const std::string& sch : schemas_to_drop) {
        if (Status st = catalog->DropSchemaInTxn(sch, /*if_exists=*/false,
                                                 txn_id, sp_depth);
            !st.ok()) {
          return st;
        }
      }
      return QueryResult{.command_tag = "DROP SCHEMA"};
    }

    // `DROP SCHEMA ... CASCADE` teardown order:
    //   1. Drop all internal views plus all external views transitively
    //      depending on any dropped table or view (reverse topological order).
    //   2. Strip referencing FKs on surviving external child tables and
    //      cross-table FKs between co-dropped tables.
    //   3. Drop all tables in the dropped schemas (also drops owned sequences).
    //   4. Drop all remaining standalone sequences in the dropped schemas.
    //   5. Drop the schemas themselves.
    for (const auto& tbl : in_tables) {
      for (const auto& dep_view :
           catalog->ListDependentViewsOfTable(tbl->table_id)) {
        seed_views.push_back(dep_view);
      }
    }
    const auto views_to_drop =
        session_detail::CollectTransitiveDependentViewsReverseTopo(*catalog,
                                                                   seed_views);
    for (const auto& v : views_to_drop) {
      if (Status st = catalog->DropViewInTxn(v->schema_name, v->view_name,
                                             /*if_exists=*/false, txn_id,
                                             sp_depth);
          !st.ok()) {
        return st;
      }
    }

    std::unordered_set<uint32_t> external_children_to_strip;
    for (const auto& tbl : in_tables) {
      for (const auto& [child_tbl, fk] :
           catalog->ListReferencingForeignKeys(tbl->table_id)) {
        (void)fk;
        if (!in_tids.contains(child_tbl->table_id)) {
          external_children_to_strip.insert(child_tbl->table_id);
        }
      }
    }

    for (uint32_t child_tid : external_children_to_strip) {
      auto c_res = catalog->GetTableById(child_tid);
      if (!c_res.ok()) {
        continue;
      }
      TableCatalogEntry updated = *c_res.value();
      std::erase_if(updated.foreign_keys, [&](const ForeignKeyConstraintDef& f) {
        return in_tids.contains(f.ref_table_id);
      });
      if (Status st = catalog->StageTableMutationInTxn(
              txn_id, sp_depth,
              std::make_shared<const TableCatalogEntry>(std::move(updated)), {});
          !st.ok()) {
        return st;
      }
    }

    if (in_tables.size() > 1) {
      for (const auto& tbl : in_tables) {
        bool has_cross_drop_fk = false;
        for (const ForeignKeyConstraintDef& fk : tbl->foreign_keys) {
          if (fk.ref_table_id != tbl->table_id &&
              in_tids.contains(fk.ref_table_id)) {
            has_cross_drop_fk = true;
            break;
          }
        }
        if (has_cross_drop_fk) {
          TableCatalogEntry updated = *tbl;
          std::erase_if(updated.foreign_keys,
                        [&](const ForeignKeyConstraintDef& f) {
                          return in_tids.contains(f.ref_table_id);
                        });
          if (Status st = catalog->StageTableMutationInTxn(
                  txn_id, sp_depth,
                  std::make_shared<const TableCatalogEntry>(std::move(updated)),
                  {});
              !st.ok()) {
            return st;
          }
        }
      }
    }

    for (const auto& tbl : in_tables) {
      if (Status st = catalog->DropTableInTxn(tbl->schema_name, tbl->table_name,
                                              /*if_exists=*/false, txn_id,
                                              sp_depth);
          !st.ok()) {
        return st;
      }
    }

    for (const std::string& sch : schemas_to_drop) {
      for (const SequenceCatalogEntry& seq :
           catalog->ListSequencesInSchema(sch)) {
        if (Status st = catalog->DropSequenceInTxn(
                seq.schema_name, seq.seq_name, /*if_exists=*/false, txn_id,
                sp_depth);
            !st.ok()) {
          return st;
        }
      }
    }

    for (const std::string& sch : schemas_to_drop) {
      for (const auto& ct : catalog->ListCompositeTypesInSchema(sch)) {
        if (ct == nullptr) continue;
        if (Status st = catalog->DropCompositeTypeInTxn(
                ct->schema_name, ct->type_name, /*if_exists=*/true,
                /*cascade=*/true, txn_id, sp_depth);
            !st.ok()) {
          return st;
        }
      }
    }

    for (const std::string& sch : schemas_to_drop) {
      if (Status st = catalog->DropSchemaInTxn(sch, /*if_exists=*/false, txn_id,
                                               sp_depth);
          !st.ok()) {
        return st;
      }
    }

    return QueryResult{.command_tag = "DROP SCHEMA"};
  }

  // ---------------------------------------------------------------------------
  // `CREATE TYPE [schema.]name AS (f1 T1, ...)`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_TYPE) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& create = static_cast<const BoundCreateType&>(*bound_res.value());
    auto res = catalog->CreateCompositeTypeInTxn(create.request, txn_id,
                                                 sp_depth);
    if (!res.ok()) {
      return res.status();
    }
    return QueryResult{.command_tag = "CREATE TYPE"};
  }

  // ---------------------------------------------------------------------------
  // `DROP TYPE [IF EXISTS] [schema.]t1 [, t2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_TYPE) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop = static_cast<const BoundDropType&>(*bound_res.value());
    for (const auto& t : drop.targets) {
      if (Status st = catalog->DropCompositeTypeInTxn(
              t.schema_name, t.type_name, drop.if_exists, drop.cascade, txn_id,
              sp_depth);
          !st.ok()) {
        return st;
      }
    }
    return QueryResult{.command_tag = "DROP TYPE"};
  }

  // ---------------------------------------------------------------------------
  // `ALTER SCHEMA old_name RENAME TO new_name`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::ALTER_SCHEMA) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& alt = static_cast<const BoundAlterSchema&>(*bound_res.value());
    if (Status st = catalog->RenameSchemaInTxn(alt.old_name, alt.new_name,
                                               txn_id, sp_depth);
        !st.ok()) {
      return st;
    }
    return QueryResult{.command_tag = "ALTER SCHEMA"};
  }

  // ---------------------------------------------------------------------------
  // `CREATE [OR REPLACE] VIEW [schema.]view_name [(cols...)] AS <SelectStmt>`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_VIEW) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& create = static_cast<const BoundCreateView&>(*bound_res.value());
    auto view_res =
        catalog->CreateViewInTxn(create.request, txn_id, sp_depth);
    if (!view_res.ok()) {
      return view_res.status();
    }
    return QueryResult{.command_tag = "CREATE VIEW"};
  }

  // ---------------------------------------------------------------------------
  // `DROP VIEW [IF EXISTS] v1 [, v2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_VIEW) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop = static_cast<const BoundDropView&>(*bound_res.value());

    std::vector<std::shared_ptr<const ViewCatalogEntry>> drop_views;
    std::unordered_set<uint32_t> drop_vids;
    for (const auto& [sch, vname] : drop.targets) {
      auto v_res = catalog->GetView(sch, vname);
      if (!v_res.ok()) {
        if (drop.if_exists &&
            v_res.status().sql_state() == SqlState::UNDEFINED_TABLE) {
          continue;
        }
        return v_res.status();
      }
      if (drop_vids.insert(v_res.value()->view_id).second) {
        drop_views.push_back(v_res.value());
      }
    }

    if (drop_views.empty()) {
      return QueryResult{.command_tag = "DROP VIEW"};
    }

    // Under `RESTRICT`, reject if any surviving view outside `drop_vids`
    // depends on any target view.
    if (!drop.cascade) {
      for (const auto& v : drop_views) {
        for (const auto& dep : catalog->ListDependentViewsOfView(v->view_id)) {
          if (!drop_vids.contains(dep->view_id)) {
            return Status::Errorf(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot drop view \"{}\" because view \"{}\" depends on it",
                v->view_name, dep->view_name);
          }
        }
      }
    }

    // Post-order DFS handles both `CASCADE` (including external transitive
    // dependents) and multi-view `DROP VIEW v1, v2` regardless of listed order.
    const auto ordered_drops =
        session_detail::CollectTransitiveDependentViewsReverseTopo(*catalog,
                                                                   drop_views);
    for (const auto& v : ordered_drops) {
      if (!drop.cascade && !drop_vids.contains(v->view_id)) {
        continue;
      }
      if (Status st = catalog->DropViewInTxn(v->schema_name, v->view_name,
                                             /*if_exists=*/false, txn_id,
                                             sp_depth);
          !st.ok()) {
        return st;
      }
    }

    return QueryResult{.command_tag = "DROP VIEW"};
  }

  // ---------------------------------------------------------------------------
  // `ALTER VIEW [IF EXISTS] [schema.]view_name RENAME TO new_name`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::ALTER_VIEW) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& alt = static_cast<const BoundAlterView&>(*bound_res.value());
    if (alt.if_exists &&
        !catalog->GetView(alt.schema_name, alt.view_name).ok()) {
      return QueryResult{.command_tag = "ALTER VIEW"};
    }
    if (Status st = catalog->RenameViewInTxn(alt.schema_name, alt.view_name,
                                             alt.new_name, txn_id, sp_depth);
        !st.ok()) {
      return st;
    }
    return QueryResult{.command_tag = "ALTER VIEW"};
  }

  // ---------------------------------------------------------------------------
  // `ALTER TABLE` (delegated to `session_alter_table.cpp` in Task 4)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::ALTER_TABLE) {
    return ExecuteAlterTableTxn(static_cast<const ast::AlterTableStmt&>(stmt),
                                txn, exec_ctx);
  }

  // ---------------------------------------------------------------------------
  // `CREATE TABLE [IF NOT EXISTS] t [(cols)] AS <query> [WITH [NO] DATA]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_TABLE_AS) {
    const auto& ctas = static_cast<const ast::CreateTableAsStmt&>(stmt);
    if (ctas.table_name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
    }
    if (ctas.schema_name == "pg_catalog") {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot create table in system catalog schema \"pg_catalog\"");
    }

    auto schema_res = catalog->ResolveCreationSchema(ctas.schema_name);
    if (!schema_res.ok()) {
      return schema_res.status();
    }
    const std::string schema = std::move(schema_res).value();

    // PostgreSQL semantics: `CREATE TABLE IF NOT EXISTS` skips BOTH table
    // creation AND query execution when the relation already exists.
    if (catalog->RelationNameExists(schema, ctas.table_name)) {
      if (ctas.if_not_exists) {
        return QueryResult{.command_tag = "SELECT 0"};
      }
      return Status::Error(SqlState::DUPLICATE_TABLE,
                           "relation \"" + ctas.table_name + "\" already exists");
    }

    if (ctas.query == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "CREATE TABLE AS missing query");
    }
    auto bound_query_res = Binder::Bind(*ctas.query, *catalog);
    if (!bound_query_res.ok()) {
      return bound_query_res.status();
    }
    std::unique_ptr<BoundSelect> bound_sel(
        static_cast<BoundSelect*>(bound_query_res.value().release()));

    if (bound_sel->select_list.empty()) {
      return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                           "CREATE TABLE AS query returned zero columns");
    }
    if (ctas.col_names.size() > bound_sel->select_list.size()) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "CREATE TABLE specifies more column names than columns");
    }

    CreateTableRequest create_req;
    create_req.schema_name = schema;
    create_req.table_name = ctas.table_name;
    create_req.if_not_exists = ctas.if_not_exists;
    create_req.columns.reserve(bound_sel->select_list.size());

    std::unordered_set<std::string> seen_cols;
    for (size_t i = 0; i < bound_sel->select_list.size(); ++i) {
      std::string col_name = (i < ctas.col_names.size())
                                 ? ctas.col_names[i]
                                 : bound_sel->select_list[i].name;
      if (col_name.empty()) {
        col_name = "?column?";
      }
      if (!seen_cols.insert(col_name).second) {
        return Status::Error(SqlState::DUPLICATE_COLUMN,
                             "column \"" + col_name +
                                 "\" specified more than once");
      }

      LogicalType col_type = bound_sel->select_list[i].expr->return_type;
      if (col_type.id == TypeId::SQL_NULL || col_type.id == TypeId::INVALID) {
        // PostgreSQL resolves untyped `NULL` columns in CTAS to `TEXT`.
        col_type = LogicalType{TypeId::TEXT};
      }
      create_req.columns.push_back(ColumnDef{static_cast<uint32_t>(i),
                                             std::move(col_name), col_type,
                                             /*nullable=*/true});
    }

    auto new_tbl_res =
        catalog->CreateTableInTxn(create_req, txn_id, txn->savepoint_depth());
    if (!new_tbl_res.ok()) {
      return new_tbl_res.status();
    }

    if (ctas.skip_data) {
      return QueryResult{.command_tag = "SELECT 0"};
    }

    // Pipe the bound `SELECT` directly through `Planner -> Optimizer ->
    // PhysicalInsert` into the newly staged table.
    BoundInsert ins;
    ins.table = new_tbl_res.value();
    ins.column_indices.reserve(bound_sel->select_list.size());
    for (size_t i = 0; i < bound_sel->select_list.size(); ++i) {
      ins.column_indices.push_back(static_cast<uint32_t>(i));
    }
    ins.source_query = std::move(bound_sel);

    auto physical_res =
        session_detail::BuildPhysicalPlan(ins, catalog, txn->read_ts());
    if (!physical_res.ok()) {
      return physical_res.status();
    }
    ExecContext effective_ctx = session_detail::BuildEffectiveExecContext(
        exec_ctx, activity_.get(),
        (db_ != nullptr) ? db_->session_registry() : nullptr,
        gucs_.effective.lock_timeout_ms, &seq_state_,
        (db_ != nullptr) ? db_->memory_manager() : nullptr,
        gucs_.effective.work_mem_bytes,
        (db_ != nullptr) ? std::string_view(db_->spill_dir())
                         : std::string_view{},
        (db_ != nullptr) ? db_->parallel_executor() : nullptr,
        gucs_.effective.max_parallel_workers_per_gather,
        gucs_.effective.enable_runtime_filter);

    auto exec_res = session_detail::ExecutePhysicalPlanInTxn(
        *physical_res.value(), txn, catalog, /*collect_telemetry=*/false,
        &effective_ctx, nullptr);
    if (!exec_res.ok()) {
      return exec_res.status();
    }

    const uint64_t rows = exec_res.value()->rows_affected();
    QueryResult res;
    res.command_tag = fmt::format("SELECT {}", rows);
    res.rows_affected = rows;
    return res;
  }

  // ---------------------------------------------------------------------------
  // `DROP TABLE [IF EXISTS] t1 [, t2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_TABLE) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop = static_cast<const BoundDropTable&>(*bound_res.value());

    std::vector<std::shared_ptr<const TableCatalogEntry>> drop_tables;
    std::unordered_set<uint32_t> drop_tids;
    for (const auto& [sch, tbl_name] : drop.targets) {
      auto t_res = catalog->GetTable(sch, tbl_name);
      if (!t_res.ok()) {
        if (drop.if_exists &&
            t_res.status().sql_state() == SqlState::UNDEFINED_TABLE) {
          continue;
        }
        return t_res.status();
      }
      if (drop_tids.insert(t_res.value()->table_id).second) {
        drop_tables.push_back(t_res.value());
      }
    }

    // Audit dependent views across all target tables (`RESTRICT` rejects
    // `2BP01`; `CASCADE` collects direct seeds for reverse-topological drop).
    std::vector<std::shared_ptr<const ViewCatalogEntry>> direct_dep_views;
    for (const auto& tbl : drop_tables) {
      for (const auto& dep_view :
           catalog->ListDependentViewsOfTable(tbl->table_id)) {
        if (!drop.cascade) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop table \"{}\" because view \"{}\" depends on it",
              tbl->table_name, dep_view->view_name);
        }
        direct_dep_views.push_back(dep_view);
      }
    }

    // Collect referencing FKs from tables outside `drop_tids` (and strip FKs
    // between tables inside `drop_tids` so multi-table `DROP TABLE p, c` works
    // in any order).
    std::unordered_set<uint32_t> surviving_children_to_strip;
    for (const auto& tbl : drop_tables) {
      for (const auto& [child_tbl, fk] :
           catalog->ListReferencingForeignKeys(tbl->table_id)) {
        if (drop_tids.contains(child_tbl->table_id)) {
          continue;
        }
        if (!drop.cascade) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop table \"{}\" because constraint \"{}\" on table "
              "\"{}\" depends on it",
              tbl->table_name, fk.name, child_tbl->table_name);
        }
        surviving_children_to_strip.insert(child_tbl->table_id);
      }
    }

    // Under `CASCADE`, drop all transitively dependent views in reverse
    // topological order before stripping FKs and dropping base tables.
    if (!direct_dep_views.empty()) {
      const auto ordered_views =
          session_detail::CollectTransitiveDependentViewsReverseTopo(
              *catalog, direct_dep_views);
      for (const auto& v : ordered_views) {
        if (Status st = catalog->DropViewInTxn(v->schema_name, v->view_name,
                                               /*if_exists=*/false, txn_id,
                                               sp_depth);
            !st.ok()) {
          return st;
        }
      }
    }

    // Under `CASCADE`, remove referencing FKs from surviving child tables first
    // (PostgreSQL drops the FK constraint on child, NOT the child table itself).
    for (uint32_t child_tid : surviving_children_to_strip) {
      auto c_res = catalog->GetTableById(child_tid);
      if (!c_res.ok()) {
        continue;
      }
      TableCatalogEntry updated = *c_res.value();
      std::erase_if(updated.foreign_keys, [&](const ForeignKeyConstraintDef& f) {
        return drop_tids.contains(f.ref_table_id);
      });
      if (Status st = catalog->StageTableMutationInTxn(
              txn_id, txn->savepoint_depth(),
              std::make_shared<const TableCatalogEntry>(std::move(updated)), {});
          !st.ok()) {
        return st;
      }
    }

    // Strip internal FKs between co-dropped tables before calling `DropTableInTxn`
    // so `DROP TABLE parent, child` succeeds regardless of listed order.
    if (drop_tables.size() > 1) {
      for (const auto& tbl : drop_tables) {
        bool has_cross_drop_fk = false;
        for (const ForeignKeyConstraintDef& fk : tbl->foreign_keys) {
          if (fk.ref_table_id != tbl->table_id &&
              drop_tids.contains(fk.ref_table_id)) {
            has_cross_drop_fk = true;
            break;
          }
        }
        if (has_cross_drop_fk) {
          TableCatalogEntry updated = *tbl;
          std::erase_if(updated.foreign_keys,
                        [&](const ForeignKeyConstraintDef& f) {
                          return drop_tids.contains(f.ref_table_id);
                        });
          if (Status st = catalog->StageTableMutationInTxn(
                  txn_id, txn->savepoint_depth(),
                  std::make_shared<const TableCatalogEntry>(std::move(updated)),
                  {});
              !st.ok()) {
            return st;
          }
        }
      }
    }

    for (const auto& tbl : drop_tables) {
      if (Status st = catalog->DropTableInTxn(tbl->schema_name, tbl->table_name,
                                              /*if_exists=*/false, txn_id,
                                              txn->savepoint_depth());
          !st.ok()) {
        return st;
      }
    }

    return QueryResult{.command_tag = "DROP TABLE"};
  }

  // ---------------------------------------------------------------------------
  // `DROP INDEX [IF EXISTS] idx [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_INDEX) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop_idx =
        static_cast<const BoundDropIndex&>(*bound_res.value());

    if (drop_idx.cascade) {
      if (auto idx_res =
              catalog->GetIndex(drop_idx.schema_name, drop_idx.index_name);
          idx_res.ok() && !idx_res.value().is_constraint &&
          idx_res.value().is_unique) {
        const IndexCatalogEntry& idx = idx_res.value();
        auto owner_res = catalog->GetTableById(idx.table_id);
        if (owner_res.ok()) {
          const TableCatalogEntry& owner = *owner_res.value();
          std::unordered_map<uint32_t, std::unordered_set<uint32_t>>
              fks_to_drop_by_child;
          for (const auto& [child_tbl, fk] :
               catalog->ListReferencingForeignKeys(owner.table_id)) {
            if (!Catalog::HasCoveringUniqueKey(owner, fk.ref_col_ids,
                                               /*excluded_index_id=*/idx.index_id)) {
              fks_to_drop_by_child[child_tbl->table_id].insert(fk.fk_id);
            }
          }
          for (const auto& [child_tid, fk_ids] : fks_to_drop_by_child) {
            auto c_res = catalog->GetTableById(child_tid);
            if (!c_res.ok()) continue;
            TableCatalogEntry updated = *c_res.value();
            std::erase_if(updated.foreign_keys,
                          [&](const ForeignKeyConstraintDef& f) {
                            return fk_ids.contains(f.fk_id);
                          });
            if (Status st = catalog->StageTableMutationInTxn(
                    txn_id, txn->savepoint_depth(),
                    std::make_shared<const TableCatalogEntry>(
                        std::move(updated)),
                    {});
                !st.ok()) {
              return st;
            }
          }
        }
      }
    }

    if (Status st = catalog->DropIndexInTxn(
            drop_idx.schema_name, drop_idx.index_name, drop_idx.if_exists,
            txn_id, txn->savepoint_depth());
        !st.ok()) {
      return st;
    }
    return QueryResult{.command_tag = "DROP INDEX"};
  }

  // ---------------------------------------------------------------------------
  // `TRUNCATE [TABLE] t1 [, t2 ...] [RESTART|CONTINUE IDENTITY] [RESTRICT|CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::TRUNCATE) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& trunc = static_cast<const BoundTruncate&>(*bound_res.value());

    std::vector<uint32_t> target_order;
    std::unordered_set<uint32_t> target_set;
    for (const auto& [sch, tbl_name] : trunc.targets) {
      auto t_res = catalog->GetTable(sch, tbl_name);
      if (!t_res.ok()) {
        return t_res.status();
      }
      if (target_set.insert(t_res.value()->table_id).second) {
        target_order.push_back(t_res.value()->table_id);
      }
    }

    // Enforce FK `RESTRICT` or BFS-expand transitive children under `CASCADE`.
    for (size_t qi = 0; qi < target_order.size(); ++qi) {
      const uint32_t parent_tid = target_order[qi];
      for (const auto& [child_tbl, fk] :
           catalog->ListReferencingForeignKeys(parent_tid)) {
        (void)fk;
        if (target_set.contains(child_tbl->table_id)) {
          continue;
        }
        if (!trunc.cascade) {
          auto p_res = catalog->GetTableById(parent_tid);
          const std::string pname =
              p_res.ok() ? p_res.value()->table_name : std::string{};
          return Status::Errorf(
              SqlState::FEATURE_NOT_SUPPORTED,
              "cannot truncate a table referenced in a foreign key constraint "
              "(table \"{}\" references \"{}\")",
              child_tbl->table_name, pname);
        }
        target_set.insert(child_tbl->table_id);
        target_order.push_back(child_tbl->table_id);
      }
    }

    // Under `REPEATABLE READ` / `SERIALIZABLE`, reject if any target table has
    // committed writes newer than `txn->read_ts()` (`40001`).
    for (uint32_t tid : target_order) {
      auto post_res = catalog->HasPostSnapshotCommittedWrites(tid, *txn);
      if (!post_res.ok()) {
        return post_res.status();
      }
      if (post_res.value()) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent update on table "
            "during TRUNCATE");
      }
    }

    // Buffer MVCC tombstones for all live rows and secondary/unique index keys,
    // invalidate optimizer stats, and transactionally restart owned sequences.
    for (uint32_t tid : target_order) {
      auto tbl_res = catalog->GetTableById(tid);
      if (!tbl_res.ok()) {
        return tbl_res.status();
      }
      const TableCatalogEntry& tbl = *tbl_res.value();

      // Snapshot compatibility guard (row-rewritten table check).
      if (Status st = Catalog::CheckTableSnapshotCompatible(tbl, *txn);
          !st.ok()) {
        return st;
      }

      const std::string tbl_prefix = KeyCodec::EncodeTablePrefix(tid);
      auto iter = txn->ScanPrefix(tbl_prefix);
      if (!iter) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "TRUNCATE failed to open table scan iterator");
      }
      for (; iter->Valid(); iter->Next()) {
        if (Status st = txn->BufferDelete(std::string(iter->LogicalKey()));
            !st.ok()) {
          return st;
        }
      }
      if (!iter->status().ok()) {
        return iter->status();
      }

      for (const IndexCatalogEntry& idx : tbl.indexes) {
        const std::string idx_prefix =
            KeyCodec::EncodeIndexPrefix(tid, idx.index_id);
        auto idx_iter = txn->ScanPrefix(idx_prefix);
        if (!idx_iter) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "TRUNCATE failed to open index scan iterator");
        }
        for (; idx_iter->Valid(); idx_iter->Next()) {
          if (Status st =
                  txn->BufferDelete(std::string(idx_iter->LogicalKey()));
              !st.ok()) {
            return st;
          }
        }
        if (!idx_iter->status().ok()) {
          return idx_iter->status();
        }
      }

      if (Status st =
              catalog->ClearTableStatsInTxn(tid, txn_id, txn->savepoint_depth());
          !st.ok()) {
        return st;
      }

      if (trunc.restart_identity) {
        for (const SequenceCatalogEntry& seq : catalog->ListOwnedSequences(tid)) {
          AlterSequenceRequest sreq;
          sreq.schema_name = seq.schema_name;
          sreq.seq_name = seq.seq_name;
          sreq.has_restart = true;
          if (Status st = catalog->AlterSequenceInTxn(
                  sreq, txn_id, txn->savepoint_depth());
              !st.ok()) {
            return st;
          }
        }
      }
    }

    return QueryResult{.command_tag = "TRUNCATE TABLE"};
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Session::ExecuteUnifiedDdlBody unexpected statement");
}

Result<QueryResult> Session::ExecuteDdl(const ast::Statement& stmt,
                                        const ExecContext* exec_ctx) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  const auto t0 = std::chrono::steady_clock::now();

  auto elapsed_ms = [&t0]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };

  // Acquire `AccessExclusiveLock` MDL strictly on the target table/index-name
  // resources under a temporary `owner_id` so DDL on disjoint tables executes
  // concurrently while same-table DML/SELECT/DDL serializes cleanly. Lock
  // order: `LockManager::State::mu` -> `Catalog::cache_mu_` -> `Active Leader`.
  const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
  ScopedLockOwnerGuard owner_guard(txn_mgr->lock_manager(), owner_id);
  if (Status mdl_st = AcquireStatementMdl(owner_id, stmt); !mdl_st.ok()) {
    return mdl_st;
  }

  // Unified transactional DDL path: `DROP TABLE` (multi-table + CASCADE),
  // `DROP INDEX` (CASCADE), `TRUNCATE`, `CREATE TABLE AS`, and `ALTER TABLE`
  // wrap themselves in one implicit `Transaction` adopting `owner_id` so
  // standalone and explicit-transaction execution share identical atomic logic.
  if (UsesUnifiedTransactionalDdl(stmt.kind)) {
    std::unique_ptr<Transaction> txn = txn_mgr->Begin(
        IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE,
        /*deferrable=*/false, conn_id_, owner_id);
    if (!txn) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session::ExecuteDdl failed to begin implicit txn");
    }
    owner_guard.Disarm();
    last_txn_id_ = txn->txn_id();

    Result<QueryResult> body_res = Status::Error(SqlState::INTERNAL_ERROR, "");
    {
      ScopedCatalogTxnView view(txn->txn_id());
      body_res = ExecuteUnifiedDdlBody(stmt, txn.get(), exec_ctx);
    }
    if (!body_res.ok()) {
      catalog->AbortTxnOverlay(txn->txn_id());
      txn_mgr->Abort(txn.get());
      return body_res.status();
    }

    if (Status stmt_st = txn->CommitStatement(); !stmt_st.ok()) {
      catalog->AbortTxnOverlay(txn->txn_id());
      txn_mgr->Abort(txn.get());
      return stmt_st;
    }
    if (Status commit_st = txn_mgr->Commit(txn.get(), catalog);
        !commit_st.ok()) {
      catalog->AbortTxnOverlay(txn->txn_id());
      txn_mgr->Abort(txn.get());
      return commit_st;
    }

    return body_res;
  }

  auto bound_res = Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    return bound_res.status();
  }

  const BoundStatement& bound = *bound_res.value();
  switch (bound.kind) {
    case BoundStmtKind::CREATE_TABLE: {
      const auto& create = static_cast<const BoundCreateTable&>(bound);
      auto tbl_res = catalog->CreateTable(create.request);
      if (!tbl_res.ok()) {
        return tbl_res.status();
      }
      spdlog::info(
          "ddl_create_table conn_id={} schema={} table={} cols={} "
          "elapsed_ms={:.2f}",
          conn_id_, create.request.schema_name, create.request.table_name,
          create.request.columns.size(), elapsed_ms());
      return QueryResult{.command_tag = "CREATE TABLE"};
    }

    case BoundStmtKind::DROP_TABLE: {
      const auto& drop = static_cast<const BoundDropTable&>(bound);
      if (Status st = catalog->DropTable(drop.schema_name, drop.table_name,
                                         drop.if_exists, txn_mgr);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_table conn_id={} schema={} table={} if_exists={} "
          "elapsed_ms={:.2f}",
          conn_id_, drop.schema_name, drop.table_name, drop.if_exists,
          elapsed_ms());
      return QueryResult{.command_tag = "DROP TABLE"};
    }

    case BoundStmtKind::CREATE_INDEX: {
      const auto& create_idx = static_cast<const BoundCreateIndex&>(bound);
      auto idx_res = catalog->CreateIndex(create_idx.request, txn_mgr);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      spdlog::info(
          "ddl_create_index conn_id={} schema={} index={} table={} unique={} "
          "elapsed_ms={:.2f}",
          conn_id_, create_idx.request.schema_name,
          create_idx.request.index_name, create_idx.request.table_name,
          create_idx.request.is_unique, elapsed_ms());
      return QueryResult{.command_tag = "CREATE INDEX"};
    }

    case BoundStmtKind::DROP_INDEX: {
      const auto& drop_idx = static_cast<const BoundDropIndex&>(bound);
      if (Status st = catalog->DropIndex(drop_idx.schema_name,
                                         drop_idx.index_name,
                                         drop_idx.if_exists, txn_mgr);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_index conn_id={} schema={} index={} if_exists={} "
          "elapsed_ms={:.2f}",
          conn_id_, drop_idx.schema_name, drop_idx.index_name,
          drop_idx.if_exists, elapsed_ms());
      return QueryResult{.command_tag = "DROP INDEX"};
    }

    case BoundStmtKind::CREATE_SEQUENCE: {
      const auto& create_seq = static_cast<const BoundCreateSequence&>(bound);
      auto seq_res = catalog->CreateSequence(create_seq.request);
      if (!seq_res.ok()) {
        return seq_res.status();
      }
      spdlog::info(
          "ddl_create_sequence conn_id={} schema={} seq={} elapsed_ms={:.2f}",
          conn_id_, create_seq.request.schema_name, create_seq.request.seq_name,
          elapsed_ms());
      return QueryResult{.command_tag = "CREATE SEQUENCE"};
    }

    case BoundStmtKind::ALTER_SEQUENCE: {
      const auto& alter_seq = static_cast<const BoundAlterSequence&>(bound);
      if (Status st = catalog->AlterSequence(alter_seq.request); !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_alter_sequence conn_id={} schema={} seq={} elapsed_ms={:.2f}",
          conn_id_, alter_seq.request.schema_name, alter_seq.request.seq_name,
          elapsed_ms());
      return QueryResult{.command_tag = "ALTER SEQUENCE"};
    }

    case BoundStmtKind::DROP_SEQUENCE: {
      const auto& drop_seq = static_cast<const BoundDropSequence&>(bound);
      if (Status st = catalog->DropSequence(drop_seq.schema_name,
                                            drop_seq.seq_name,
                                            drop_seq.if_exists);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_sequence conn_id={} schema={} seq={} if_exists={} "
          "elapsed_ms={:.2f}",
          conn_id_, drop_seq.schema_name, drop_seq.seq_name, drop_seq.if_exists,
          elapsed_ms());
      return QueryResult{.command_tag = "DROP SEQUENCE"};
    }

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session::ExecuteDdl encountered non-DDL statement");
  }
}

Result<QueryResult> Session::ExecuteDdlInTxn(const ast::Statement& stmt,
                                             const ExecContext* exec_ctx) {
  if (db_ == nullptr || db_->catalog() == nullptr || !active_txn_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::ExecuteDdlInTxn called without active transaction");
  }

  Catalog* catalog = db_->catalog();
  const uint64_t txn_id = active_txn_->txn_id();
  const size_t sp_depth = active_txn_->savepoint_depth();
  const auto t0 = std::chrono::steady_clock::now();

  auto elapsed_ms = [&t0]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };

  if (UsesUnifiedTransactionalDdl(stmt.kind)) {
    // Capture an internal statement savepoint so any mid-statement failure
    // (e.g., CTAS `1/0` after `CreateTableInTxn`, or multi-action `ALTER TABLE`
    // failing on action 2) rolls back BOTH `TxnCatalogOverlay` and
    // `TxnWriteBuffer` to the exact pre-statement state while keeping user
    // savepoints intact.
    constexpr std::string_view kInternalSp = "__rocksql_internal_ddl_stmt";
    const size_t internal_sp_idx = active_txn_->savepoint_depth();
    active_txn_->Savepoint(std::string(kInternalSp));
    catalog->OnTxnSavepoint(txn_id);

    auto body_res = ExecuteUnifiedDdlBody(stmt, active_txn_.get(), exec_ctx);
    if (!body_res.ok()) {
      active_txn_->RollbackStatement();
      (void)active_txn_->RollbackToSavepoint(kInternalSp);
      catalog->OnTxnRollbackToSavepoint(txn_id, internal_sp_idx);
      (void)active_txn_->ReleaseSavepoint(kInternalSp);
      catalog->OnTxnReleaseSavepoint(txn_id, internal_sp_idx);
      return body_res.status();
    }

    if (Status stmt_st = active_txn_->CommitStatement(); !stmt_st.ok()) {
      active_txn_->RollbackStatement();
      (void)active_txn_->RollbackToSavepoint(kInternalSp);
      catalog->OnTxnRollbackToSavepoint(txn_id, internal_sp_idx);
      (void)active_txn_->ReleaseSavepoint(kInternalSp);
      catalog->OnTxnReleaseSavepoint(txn_id, internal_sp_idx);
      return stmt_st;
    }

    (void)active_txn_->ReleaseSavepoint(kInternalSp);
    catalog->OnTxnReleaseSavepoint(txn_id, internal_sp_idx);
    return body_res;
  }

  // Per-object `AccessExclusiveLock` MDL is already held under `txn_id`, and
  // `Binder::Bind` observes `Catalog`'s per-transaction `txn_overlays_[txn_id]`
  // transparently via `ScopedCatalogTxnView`.
  auto bound_res = Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    return bound_res.status();
  }

  const BoundStatement& bound = *bound_res.value();
  switch (bound.kind) {
    case BoundStmtKind::CREATE_TABLE: {
      const auto& create = static_cast<const BoundCreateTable&>(bound);
      auto tbl_res =
          catalog->CreateTableInTxn(create.request, txn_id, sp_depth);
      if (!tbl_res.ok()) {
        return tbl_res.status();
      }
      spdlog::info(
          "ddl_create_table conn_id={} txn_id={} in_txn=true schema={} "
          "table={} cols={} elapsed_ms={:.2f}",
          conn_id_, txn_id, create.request.schema_name,
          create.request.table_name, create.request.columns.size(),
          elapsed_ms());
      return QueryResult{.command_tag = "CREATE TABLE"};
    }

    case BoundStmtKind::DROP_TABLE: {
      const auto& drop = static_cast<const BoundDropTable&>(bound);
      if (Status st = catalog->DropTableInTxn(
              drop.schema_name, drop.table_name, drop.if_exists, txn_id,
              sp_depth);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_table conn_id={} txn_id={} in_txn=true schema={} "
          "table={} if_exists={} elapsed_ms={:.2f}",
          conn_id_, txn_id, drop.schema_name, drop.table_name, drop.if_exists,
          elapsed_ms());
      return QueryResult{.command_tag = "DROP TABLE"};
    }

    case BoundStmtKind::CREATE_INDEX: {
      const auto& create_idx = static_cast<const BoundCreateIndex&>(bound);
      auto idx_res = catalog->CreateIndexInTxn(
          create_idx.request, active_txn_.get(), sp_depth);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      spdlog::info(
          "ddl_create_index conn_id={} txn_id={} in_txn=true schema={} "
          "index={} table={} unique={} elapsed_ms={:.2f}",
          conn_id_, txn_id, create_idx.request.schema_name,
          create_idx.request.index_name, create_idx.request.table_name,
          create_idx.request.is_unique, elapsed_ms());
      return QueryResult{.command_tag = "CREATE INDEX"};
    }

    case BoundStmtKind::DROP_INDEX: {
      const auto& drop_idx = static_cast<const BoundDropIndex&>(bound);
      if (Status st = catalog->DropIndexInTxn(
              drop_idx.schema_name, drop_idx.index_name, drop_idx.if_exists,
              txn_id, sp_depth);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_index conn_id={} txn_id={} in_txn=true schema={} "
          "index={} if_exists={} elapsed_ms={:.2f}",
          conn_id_, txn_id, drop_idx.schema_name, drop_idx.index_name,
          drop_idx.if_exists, elapsed_ms());
      return QueryResult{.command_tag = "DROP INDEX"};
    }

    case BoundStmtKind::CREATE_SEQUENCE: {
      const auto& create_seq = static_cast<const BoundCreateSequence&>(bound);
      auto seq_res =
          catalog->CreateSequenceInTxn(create_seq.request, txn_id, sp_depth);
      if (!seq_res.ok()) {
        return seq_res.status();
      }
      spdlog::info(
          "ddl_create_sequence conn_id={} txn_id={} in_txn=true schema={} "
          "seq={} elapsed_ms={:.2f}",
          conn_id_, txn_id, create_seq.request.schema_name,
          create_seq.request.seq_name, elapsed_ms());
      return QueryResult{.command_tag = "CREATE SEQUENCE"};
    }

    case BoundStmtKind::ALTER_SEQUENCE: {
      const auto& alter_seq = static_cast<const BoundAlterSequence&>(bound);
      if (Status st =
              catalog->AlterSequenceInTxn(alter_seq.request, txn_id, sp_depth);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_alter_sequence conn_id={} txn_id={} in_txn=true schema={} "
          "seq={} elapsed_ms={:.2f}",
          conn_id_, txn_id, alter_seq.request.schema_name,
          alter_seq.request.seq_name, elapsed_ms());
      return QueryResult{.command_tag = "ALTER SEQUENCE"};
    }

    case BoundStmtKind::DROP_SEQUENCE: {
      const auto& drop_seq = static_cast<const BoundDropSequence&>(bound);
      if (Status st = catalog->DropSequenceInTxn(drop_seq.schema_name,
                                                 drop_seq.seq_name,
                                                 drop_seq.if_exists, txn_id,
                                                 sp_depth);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_sequence conn_id={} txn_id={} in_txn=true schema={} "
          "seq={} if_exists={} elapsed_ms={:.2f}",
          conn_id_, txn_id, drop_seq.schema_name, drop_seq.seq_name,
          drop_seq.if_exists, elapsed_ms());
      return QueryResult{.command_tag = "DROP SEQUENCE"};
    }

    default:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::ExecuteDdlInTxn encountered non-DDL statement");
  }
}

Result<QueryResult> Session::ExecuteAnalyze(
    const ast::Statement& stmt,
    const std::vector<MdlLockTarget>* locked_targets) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  const auto t0 = std::chrono::steady_clock::now();

  auto bound_res = Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  if (bound_res.value()->kind != BoundStmtKind::ANALYZE) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteAnalyze expected BoundAnalyze");
  }

  const auto& bound = static_cast<const BoundAnalyze&>(*bound_res.value());
  std::vector<std::shared_ptr<const TableCatalogEntry>> targets;
  if (bound.table.has_value()) {
    targets.push_back(*bound.table);
  } else {
    targets = catalog->ListTables();
    if (locked_targets != nullptr) {
      // Bare `ANALYZE;` only inspects tables whose `SHARE` MDL was acquired
      // before execution so concurrently created tables without MDL are skipped
      // safely rather than racing with concurrent `DROP TABLE`.
      std::erase_if(targets, [&](const std::shared_ptr<const TableCatalogEntry>&
                                     tbl) {
        if (!tbl) {
          return true;
        }
        return std::none_of(
            locked_targets->begin(), locked_targets->end(),
            [&](const MdlLockTarget& mdl) {
              return mdl.kind == LockResourceKind::RELATION &&
                     mdl.schema == tbl->schema_name &&
                     mdl.name == tbl->table_name;
            });
      });
    }
  }

  // Snapshot committed mutation counts for every target table STRICTLY BEFORE
  // `txn_mgr->Begin()` so concurrent DML commits that land after our snapshot
  // `read_ts` are never masked out when `UpdateTableStats` advances the
  // baseline counter.
  std::vector<uint64_t> observed_mods_per_target;
  observed_mods_per_target.reserve(targets.size());
  for (const auto& table : targets) {
    observed_mods_per_target.push_back(
        table ? catalog->SnapshotTableModificationCount(table->table_id) : 0u);
  }

  // Pin a read-only REPEATABLE_READ snapshot in `TxnManager::ActiveTxnRegistry`
  // so `OldestActiveReadTs()` stays `<= txn->read_ts()` throughout the scan
  // across one or all tables, preventing concurrent `MvccGc` / `VACUUM` from
  // reclaiming versions visible to `ANALYZE`. Read-only `Commit()` fast-paths
  // without entering the commit pipeline or touching WAL.
  std::unique_ptr<Transaction> txn =
      txn_mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY,
                     /*deferrable=*/false, conn_id_);
  if (!txn) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteAnalyze failed to begin transaction");
  }
  last_txn_id_ = txn->txn_id();

  uint64_t total_rows = 0;
  size_t analyzed_tables = 0;
  const ExecContext analyze_ctx = session_detail::BuildEffectiveExecContext(
      /*exec_ctx=*/nullptr, activity_.get(),
      (db_ != nullptr) ? db_->session_registry() : nullptr,
      gucs_.effective.lock_timeout_ms, &seq_state_,
      (db_ != nullptr) ? db_->memory_manager() : nullptr,
      gucs_.effective.work_mem_bytes,
      (db_ != nullptr) ? std::string_view(db_->spill_dir())
                       : std::string_view{});

  for (size_t i = 0; i < targets.size(); ++i) {
    const auto& table = targets[i];
    if (!table) {
      continue;
    }

    const uint64_t observed_mods = observed_mods_per_target[i];

    auto stats_res = AnalyzeSingleTable(*txn, *table, &analyze_ctx);
    if (!stats_res.ok()) {
      txn_mgr->Abort(txn.get());
      return stats_res.status();
    }

    total_rows += stats_res.value().row_count;
    ++analyzed_tables;

    if (Status st =
            catalog->UpdateTableStats(stats_res.value(), observed_mods);
        !st.ok()) {
      txn_mgr->Abort(txn.get());
      return st;
    }
  }

  if (Status commit_st = txn_mgr->Commit(txn.get()); !commit_st.ok()) {
    txn_mgr->Abort(txn.get());
    return commit_st;
  }

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0)
          .count();
  spdlog::info(
      "analyze_complete conn_id={} tables={} total_rows={} elapsed_ms={:.2f}",
      conn_id_, analyzed_tables, total_rows, elapsed_ms);

  return QueryResult{.command_tag = "ANALYZE"};
}

Result<QueryResult> Session::ExecuteExplain(
    const ast::Statement& stmt, Transaction* active_txn,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();

  const auto* explain_ast =
      (stmt.kind == ast::StmtKind::EXPLAIN)
          ? &static_cast<const ast::ExplainStmt&>(stmt)
          : nullptr;
  const bool ast_analyze = (explain_ast != nullptr && explain_ast->analyze);
  const bool inner_lock_free_admin =
      (explain_ast != nullptr && explain_ast->inner != nullptr &&
       IsLockFreeAdminSelect(*explain_ast->inner));

  // For `IDLE` `EXPLAIN [ANALYZE]`, pre-allocate `owner_id` so MDL locks and
  // any `EXPLAIN ANALYZE` transaction share the exact `LockManager` owner ID
  // (released automatically on scope exit unless adopted by `Begin`).
  ScopedLockOwnerGuard idle_owner_guard(
      txn_mgr->lock_manager(),
      (active_txn == nullptr) ? txn_mgr->AllocateLockOwnerId() : 0);
  std::unique_ptr<Transaction> owned_txn;
  Transaction* run_txn = active_txn;

  // If plain `EXPLAIN` (without `ANALYZE`) runs inside an unstarted
  // `DEFERRABLE` transaction (`NeedsSafeSnapshot(active_txn) == true`), release
  // its transient `SHARE` MDL immediately on return so a subsequent
  // snapshot-consuming `SELECT` never enters `EnsureSafeSnapshot()` holding MDL.
  std::optional<size_t> transient_explain_undo_mark;
  auto rollback_transient_explain_mdl = [&]() {
    if (transient_explain_undo_mark.has_value() && active_txn != nullptr &&
        txn_mgr->lock_manager() != nullptr) {
      txn_mgr->lock_manager()->RollbackToUndoMark(
          active_txn->txn_id(), *transient_explain_undo_mark);
      transient_explain_undo_mark.reset();
    }
  };

  if (active_txn == nullptr) {
    // IDLE `EXPLAIN [ANALYZE]`:
    // When `EXPLAIN ANALYZE` runs on a non-lock-free query under
    // `SERIALIZABLE READ ONLY DEFERRABLE`, start `Transaction` and acquire the
    // safe snapshot BEFORE acquiring MDL so sleeping on `SsiManager::State::cv`
    // holds zero MDL locks and cannot deadlock against concurrent DDL.
    const bool defer_mdl =
        ast_analyze && !inner_lock_free_admin &&
        session_default_txn_chars_.isolation_level ==
            IsolationLevel::SERIALIZABLE &&
        session_default_txn_chars_.access_mode == AccessMode::READ_ONLY &&
        session_default_txn_chars_.deferrable;

    if (defer_mdl) {
      if (activity_) {
        if (Status st = activity_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      owned_txn = txn_mgr->Begin(session_default_txn_chars_.isolation_level,
                                 session_default_txn_chars_.access_mode,
                                 session_default_txn_chars_.deferrable,
                                 conn_id_, idle_owner_guard.owner_id());
      if (!owned_txn) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Session::ExecuteExplain failed to begin transaction");
      }
      idle_owner_guard.Disarm();
      last_txn_id_ = owned_txn->txn_id();
      run_txn = owned_txn.get();

      if (Status safe_st = EnsureSafeSnapshot(run_txn); !safe_st.ok()) {
        txn_mgr->Abort(owned_txn.get());
        return safe_st;
      }

      if (Status mdl_st = AcquireStatementMdl(run_txn->txn_id(), stmt);
          !mdl_st.ok()) {
        txn_mgr->Abort(owned_txn.get());
        return mdl_st;
      }
    } else {
      if (Status mdl_st = AcquireStatementMdl(idle_owner_guard.owner_id(), stmt);
          !mdl_st.ok()) {
        return mdl_st;
      }

      if (ast_analyze) {
        owned_txn = txn_mgr->Begin(session_default_txn_chars_.isolation_level,
                                   session_default_txn_chars_.access_mode,
                                   session_default_txn_chars_.deferrable,
                                   conn_id_, idle_owner_guard.owner_id());
        if (!owned_txn) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Session::ExecuteExplain failed to begin transaction");
        }
        idle_owner_guard.Disarm();
        last_txn_id_ = owned_txn->txn_id();
        run_txn = owned_txn.get();
      }
    }
  } else if (ast_analyze) {
    // `IN_TXN` `EXPLAIN ANALYZE`: acquire safe snapshot BEFORE acquiring MDL
    // for this statement so `DEFERRABLE` waits hold zero MDL locks, then bind
    // and optimize under the newly acquired `SHARE` MDL.
    if (Status safe_st = EnsureSafeSnapshot(active_txn); !safe_st.ok()) {
      return safe_st;
    }

    if (Status mdl_st = AcquireStatementMdl(active_txn->txn_id(), stmt);
        !mdl_st.ok()) {
      return mdl_st;
    }
  } else {
    if (NeedsSafeSnapshot(active_txn) && txn_mgr->lock_manager() != nullptr) {
      transient_explain_undo_mark =
          txn_mgr->lock_manager()->CaptureUndoMark(active_txn->txn_id());
    }
    if (Status mdl_st = AcquireStatementMdl(active_txn->txn_id(), stmt);
        !mdl_st.ok()) {
      return mdl_st;
    }
  }

  // Finalize snapshot consumption and `READ_COMMITTED` statement `read_ts_`
  // strictly BEFORE `BuildPhysicalPlan` so `IndexSelection` enforces
  // `created_commit_ts <= snapshot_read_ts` using the exact execution snapshot.
  uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max();
  if (ast_analyze) {
    run_txn->MarkQueryExecuted();
    if (active_txn != nullptr) {
      txn_mgr->BeginStatement(run_txn);
    }
    snapshot_read_ts = run_txn->read_ts();
  } else if (active_txn == nullptr) {
    snapshot_read_ts = txn_mgr->CurrentTimestamp();
  } else {
    snapshot_read_ts =
        (active_txn->isolation_level() == IsolationLevel::READ_COMMITTED)
            ? txn_mgr->CurrentTimestamp()
            : active_txn->read_ts();
  }

  auto bound_res =
      (param_type_hints != nullptr)
          ? Binder::BindWithParams(stmt, *catalog, *param_type_hints, nullptr)
          : Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    rollback_transient_explain_mdl();
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return bound_res.status();
  }
  if (bound_res.value()->kind != BoundStmtKind::EXPLAIN) {
    rollback_transient_explain_mdl();
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteExplain expected BoundExplain");
  }

  auto& explain = static_cast<BoundExplain&>(*bound_res.value());
  if (explain.inner == nullptr) {
    rollback_transient_explain_mdl();
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteExplain missing inner statement");
  }

  // In `force_custom_plan` mode over Extended Query with bound parameters,
  // substitute concrete parameter values before optimization so `EXPLAIN`
  // displays the exact Custom Plan (e.g., prefix `LIKE $1` -> `IndexScan`).
  // In `auto` and `force_generic_plan`, preserve `$n` placeholders for
  // backward compatibility with generic `EXPLAIN` inspection.
  if (gucs_.effective.plan_cache_mode == PlanCacheMode::FORCE_CUSTOM_PLAN &&
      exec_ctx != nullptr && exec_ctx->params != nullptr &&
      !exec_ctx->params->empty()) {
    if (Status sub_st = SubstituteParamsInBoundStatement(explain.inner.get(),
                                                         *exec_ctx->params);
        !sub_st.ok()) {
      rollback_transient_explain_mdl();
      if (owned_txn) {
        txn_mgr->Abort(owned_txn.get());
      }
      return sub_st;
    }
  }

  auto physical_res = session_detail::BuildPhysicalPlan(
      *explain.inner, catalog, snapshot_read_ts);
  if (!physical_res.ok()) {
    rollback_transient_explain_mdl();
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return physical_res.status();
  }
  const PhysicalPlanNode& physical_plan = *physical_res.value();

  if (!explain.analyze) {
    if (active_txn != nullptr) {
      if (transient_explain_undo_mark.has_value()) {
        rollback_transient_explain_mdl();
      } else {
        if (Status commit_stmt_st = active_txn->CommitStatement();
            !commit_stmt_st.ok()) {
          active_txn->RollbackStatement();
          return commit_stmt_st;
        }
      }
    }
    return FormatExplainQueryResult(Planner::FormatExplain(physical_plan));
  }

  // `EXPLAIN ANALYZE`: execute the inner plan with per-operator telemetry inside
  // the active explicit transaction (leaving it open for subsequent COMMIT or
  // ROLLBACK) or inside the dedicated auto-commit transaction (committing DML
  // changes and releasing MDL/row locks upon completion).
  if (Status seq_mdl_st =
          AcquirePostBindDmlSequenceMdl(run_txn->txn_id(), *explain.inner);
      !seq_mdl_st.ok()) {
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return seq_mdl_st;
  }

  ExecContext effective_ctx = session_detail::BuildEffectiveExecContext(
      exec_ctx, activity_.get(),
      (db_ != nullptr) ? db_->session_registry() : nullptr,
      gucs_.effective.lock_timeout_ms, &seq_state_,
      (db_ != nullptr) ? db_->memory_manager() : nullptr,
      gucs_.effective.work_mem_bytes,
      (db_ != nullptr) ? std::string_view(db_->spill_dir())
                       : std::string_view{},
      (db_ != nullptr) ? db_->parallel_executor() : nullptr,
      gucs_.effective.max_parallel_workers_per_gather,
      gucs_.effective.enable_runtime_filter);

  double elapsed_ms = 0.0;
  auto exec_res = session_detail::ExecutePhysicalPlanInTxn(
      physical_plan, run_txn, catalog, /*collect_telemetry=*/true,
      &effective_ctx, &elapsed_ms);
  if (!exec_res.ok()) {
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return exec_res.status();
  }

  if (owned_txn) {
    if (Status commit_st = txn_mgr->Commit(owned_txn.get()); !commit_st.ok()) {
      txn_mgr->Abort(owned_txn.get());
      return commit_st;
    }
  }

  const std::string plan_text = Planner::FormatExplain(
      physical_plan, &exec_res.value()->telemetry(), elapsed_ms);
  return FormatExplainQueryResult(plan_text);
}

}  // namespace rocksql
