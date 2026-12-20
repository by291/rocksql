// =============================================================================
// server/copy/copy_executor.cpp — Transactional COPY IN / COPY OUT Orchestrator
// =============================================================================
//
// Strictly the ONLY translation unit in `src/server/copy/` that includes
// `server/session_internal.hpp` and `txn/txn.hpp`, keeping `txn/lock_manager.hpp`
// header fan-in comfortably below the 20% compile-firewall ceiling.
// =============================================================================

#include "server/copy/copy_executor.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/partition_directory.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operators/dml_operators.hpp"
#include "execution/operators/partition_dml.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "plan/physical_expr.hpp"
#include "server/copy/copy_jsonl.hpp"
#include "server/copy/copy_options.hpp"
#include "server/copy/copy_text_csv.hpp"
#include "server/copy/copy_xlsx.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/session_internal.hpp"
#include "server/txn_statement_scope.hpp"
#include "txn/txn.hpp"

namespace rocksql::copy {
namespace {

namespace fs = std::filesystem;

constexpr size_t kCopyInsertBatchRows = 1024;
constexpr size_t kCopyIoChunkBytes = 64u * 1024u;
std::atomic<uint64_t> g_copy_temp_seq{0};

fs::path MakeCopyTempPath(const Database* db, uint32_t conn_id,
                          std::string_view prefix, std::string_view suffix) {
  fs::path base_dir;
  if (db != nullptr && !db->spill_dir().empty()) {
    base_dir = fs::path(db->spill_dir());
  } else {
    base_dir = fs::temp_directory_path();
  }
  std::error_code ec;
  fs::create_directories(base_dir, ec);
  const uint64_t seq = g_copy_temp_seq.fetch_add(1, std::memory_order_relaxed);
  return base_dir / fmt::format("{}_{}_{}{}", prefix, conn_id, seq, suffix);
}

// Synthesizes a clean `SELECT <cols> FROM [schema.]table` AST for
// `COPY [schema.]table [(cols)] TO ...` so table exports reuse 100% of
// `Session::OpenStreamingQuery` (MVCC, `search_path`, PAX columnar scans,
// `PointPlan`, and `ResultBatchSink`).
std::unique_ptr<ast::SelectStmt> BuildSelectForTableCopy(
    const ast::CopyStmt& stmt) {
  auto sel = std::make_unique<ast::SelectStmt>();
  ast::TableRef tbl_ref;
  tbl_ref.schema_name = stmt.table_schema;
  tbl_ref.table_name = stmt.table_name;
  sel->from_table = tbl_ref;
  sel->from_expr = std::make_unique<ast::TableRefExpr>(std::move(tbl_ref));

  if (stmt.column_names.empty()) {
    ast::TargetEntry star;
    star.expr = std::make_unique<ast::StarExpr>();
    sel->targets.push_back(std::move(star));
  } else {
    sel->targets.reserve(stmt.column_names.size());
    for (const std::string& col : stmt.column_names) {
      ast::TargetEntry item;
      item.expr = std::make_unique<ast::ColumnRefExpr>(col);
      sel->targets.push_back(std::move(item));
    }
  }
  return sel;
}

// Evaluates a zero-column `DEFAULT`/`IDENTITY` physical expression for one row.
Result<Value> EvalDefaultExpr(const PhysicalExpr& expr,
                              const ExecContext& exec_ctx,
                              const LogicalType& target_type) {
  DataChunk dummy;
  dummy.Initialize({}, /*capacity=*/1);
  dummy.SetCardinality(1);
  Vector out(expr.return_type, /*capacity=*/1);
  if (Status st = ExpressionExecutor::Evaluate(expr, dummy, &out, &exec_ctx);
      !st.ok()) {
    return st;
  }
  Value v = out.GetValue(0);
  if (v.IsNull()) {
    return Value::Null(target_type);
  }
  if (v.Type() != target_type) {
    return v.CastTo(target_type, exec_ctx.config.timezone.get());
  }
  return v;
}

// Validates that every column listed in `FORCE_QUOTE` / `FORCE_NOT_NULL` /
// `FORCE_NULL` exists in the active `COPY` column list (PostgreSQL `42703`).
Status ValidateCsvOptionColumnRefs(const CopyOptions& opts,
                                   std::span<const CopyColumnSpec> columns) {
  auto check_list = [&](const std::vector<std::string>& names,
                        std::string_view opt_name) -> Status {
    for (const std::string& name : names) {
      bool found = false;
      for (const CopyColumnSpec& col : columns) {
        if (AsciiEqualsIgnoreCase(col.name, name)) {
          found = true;
          break;
        }
      }
      if (!found) {
        return Status::Errorf(
            SqlState::UNDEFINED_COLUMN,
            "COPY {} column '{}' not found in COPY column list", opt_name,
            name);
      }
    }
    return Status::Ok();
  };

  if (Status st = check_list(opts.force_quote_cols, "FORCE_QUOTE"); !st.ok()) {
    return st;
  }
  if (Status st = check_list(opts.force_not_null_cols, "FORCE_NOT_NULL");
      !st.ok()) {
    return st;
  }
  if (Status st = check_list(opts.force_null_cols, "FORCE_NULL"); !st.ok()) {
    return st;
  }
  return Status::Ok();
}

}  // namespace

// =============================================================================
// CopyInSession::Impl
// =============================================================================

struct CopyInSession::Impl {
  // Strict Member Declaration Order (Reverse-Order Destruction Safety):
  //   `txn_scope` MUST outlive `insert_sink` and `batch_chunk` so any
  //   `TxnIterator` / `FkEnforcer` inside `PhysicalInsert` destructs strictly
  //   before `txn_scope` commits or aborts the owning `Transaction`.
  Session* session = nullptr;
  Database* db = nullptr;
  TxnStatementScope txn_scope;
  ExecContext exec_ctx;

  CopyOptions options;
  std::optional<fs::path> source_file_path;
  std::shared_ptr<const TableCatalogEntry> table;
  uint32_t user_col_count = 0;

  // Mapping from input column index `i` -> physical table user column slot.
  std::vector<uint32_t> input_to_table_slot;
  std::vector<bool> table_slot_is_input;
  std::vector<CopyColumnSpec> input_columns;

  // Compiled per-table-column `DEFAULT`/`IDENTITY` physical expressions
  // (indexed by table slot `0..user_col_count-1`).
  std::vector<std::unique_ptr<PhysicalExpr>> default_exprs;
  // Compiled `GENERATED ALWAYS AS (...) STORED` column evaluators (evaluated
  // strictly before `COPY ... WHERE` and `PhysicalInsert`).
  std::vector<CompiledGeneratedCol> generated_cols;
  // Compiled `COPY ... WHERE` filter expression (optional).
  std::unique_ptr<PhysicalExpr> where_expr;

  std::unique_ptr<PhysicalSink> insert_sink;
  std::unique_ptr<CopyRowReader> reader;

  DataChunk batch_chunk;
  DataChunk where_row_chunk;
  std::vector<LogicalType> user_col_types;

  uint64_t bytes_in = 0;
  std::chrono::steady_clock::time_point started_at;
  bool active_counted = false;
  bool finished_or_aborted = false;

  ~Impl() noexcept { Abort(/*fail_in_txn=*/false, "destructor"); }

  void ReleaseActiveCounter() noexcept {
    if (active_counted && db != nullptr && db->copy_stats() != nullptr) {
      db->copy_stats()->active_copy_sessions.fetch_sub(
          1, std::memory_order_relaxed);
      active_counted = false;
    }
  }

  Status FlushBatchChunk() {
    if (batch_chunk.size() == 0) {
      return Status::Ok();
    }
    auto res = insert_sink->Consume(batch_chunk);
    batch_chunk.Reset();
    if (!res.ok()) {
      return res.status();
    }
    return Status::Ok();
  }

  Status HandleParsedRow(ParsedCopyRow&& parsed) {
    if (session->activity() != nullptr) {
      if (Status st = session->activity()->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    // Assemble a full user-width row: copy parsed input values into their
    // target table slots, and evaluate compiled `DEFAULT`/`IDENTITY` for any
    // omitted table columns (or omitted JSONL keys).
    std::vector<Value> full_row(user_col_count);
    std::vector<bool> populated(user_col_count, false);

    for (size_t i = 0; i < input_to_table_slot.size(); ++i) {
      const uint32_t slot = input_to_table_slot[i];
      if (!parsed.use_default[i]) {
        full_row[slot] = std::move(parsed.values[i]);
        populated[slot] = true;
      }
    }

    for (uint32_t slot = 0; slot < user_col_count; ++slot) {
      if (populated[slot]) {
        continue;
      }
      if (default_exprs[slot] != nullptr) {
        auto def_res = EvalDefaultExpr(*default_exprs[slot], exec_ctx,
                                       table->columns[slot].type);
        if (!def_res.ok()) {
          return def_res.status();
        }
        full_row[slot] = std::move(def_res).value();
      } else {
        full_row[slot] = Value::Null(table->columns[slot].type);
      }
    }

    // Evaluate `GENERATED ALWAYS AS (...) STORED` columns strictly AFTER
    // applying parsed inputs/defaults and strictly BEFORE `COPY ... WHERE` and
    // `PhysicalInsert::Consume()`.
    if (!generated_cols.empty()) {
      if (Status gen_st = detail::EvaluateGeneratedColumns(
              *table, generated_cols, user_col_types, &full_row, &exec_ctx);
          !gen_st.ok()) {
        return gen_st;
      }
    }

    // Evaluate optional `COPY ... WHERE <expr>` filter strictly AFTER applying
    // defaults and strictly BEFORE `PhysicalInsert::Consume()`.
    if (where_expr != nullptr) {
      where_row_chunk.Reset();
      for (uint32_t slot = 0; slot < user_col_count; ++slot) {
        where_row_chunk.data(slot).SetValue(0, full_row[slot]);
      }
      where_row_chunk.SetCardinality(1);
      Vector pred_out(LogicalType{TypeId::BOOLEAN}, /*capacity=*/1);
      if (Status st = ExpressionExecutor::Evaluate(*where_expr, where_row_chunk,
                                                   &pred_out, &exec_ctx);
          !st.ok()) {
        return st;
      }
      const Value pv = pred_out.GetValue(0);
      if (pv.IsNull() || !pv.GetBool()) {
        return Status::Ok();
      }
    }

    const size_t row_idx = batch_chunk.size();
    for (uint32_t slot = 0; slot < user_col_count; ++slot) {
      batch_chunk.data(slot).SetValue(row_idx, full_row[slot]);
    }
    batch_chunk.SetCardinality(row_idx + 1u);

    if (batch_chunk.size() >= kCopyInsertBatchRows) {
      return FlushBatchChunk();
    }
    return Status::Ok();
  }

  Status FeedChunk(std::string_view bytes) {
    if (finished_or_aborted) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "COPY IN session already closed");
    }
    bytes_in += bytes.size();
    const CopyRowCallback cb = [this](ParsedCopyRow&& row) {
      return HandleParsedRow(std::move(row));
    };
    return reader->Feed(bytes, cb);
  }

  Result<QueryResult> Finish() {
    if (finished_or_aborted) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "COPY IN session already closed");
    }

    const CopyRowCallback cb = [this](ParsedCopyRow&& row) {
      return HandleParsedRow(std::move(row));
    };
    if (Status st = reader->Finish(cb); !st.ok()) {
      Abort(/*fail_in_txn=*/!txn_scope.is_idle_autocommit(), "parse_error");
      return st;
    }

    if (Status st = FlushBatchChunk(); !st.ok()) {
      Abort(/*fail_in_txn=*/!txn_scope.is_idle_autocommit(), "insert_error");
      return st;
    }

    if (Status st = insert_sink->Finalize(); !st.ok()) {
      Abort(/*fail_in_txn=*/!txn_scope.is_idle_autocommit(), "finalize_error");
      return st;
    }

    const uint64_t rows_inserted = insert_sink->RowsAffected();
    const uint64_t rows_skipped = reader->rows_skipped();

    // Release `insert_sink` and `reader` before committing `txn_scope`.
    insert_sink.reset();
    reader.reset();

    if (Status st = txn_scope.Commit(); !st.ok()) {
      finished_or_aborted = true;
      ReleaseActiveCounter();
      return st;
    }

    finished_or_aborted = true;
    ReleaseActiveCounter();

    if (db != nullptr && db->copy_stats() != nullptr) {
      auto* cs = db->copy_stats();
      cs->total_copy_in.fetch_add(1, std::memory_order_relaxed);
      cs->total_rows_imported.fetch_add(rows_inserted,
                                        std::memory_order_relaxed);
      cs->total_rows_skipped.fetch_add(rows_skipped, std::memory_order_relaxed);
      cs->total_bytes_in.fetch_add(bytes_in, std::memory_order_relaxed);
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - started_at)
                                  .count();
    RSQL_LOG(AUDIT, INFO, "copy_complete", KV("direction", "in"),
             KV("format", CopyFormatName(options.format)),
             KV("table", table->table_name), KV("rows", rows_inserted),
             KV("skipped", rows_skipped), KV("bytes", bytes_in),
             KV("elapsed_ms", LogFixed2{elapsed_ms}));

    return QueryResult{
        .command_tag = fmt::format("COPY {}", rows_inserted),
        .rows_affected = rows_inserted,
    };
  }

  void Abort(bool fail_in_txn, std::string_view /*reason*/) noexcept {
    if (finished_or_aborted) {
      return;
    }
    finished_or_aborted = true;
    insert_sink.reset();
    reader.reset();
    txn_scope.Abort(fail_in_txn);
    ReleaseActiveCounter();
  }
};

CopyInSession::CopyInSession(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

CopyInSession::~CopyInSession() noexcept = default;

CopyStartInfo CopyInSession::StartInfo() const noexcept {
  return CopyStartInfo{
      .mode = CopyProtocolMode::COPY_IN,
      .wire_format =
          impl_->options.IsBinaryWireFormat() ? uint8_t{1} : uint8_t{0},
      .num_columns = static_cast<uint16_t>(impl_->input_columns.size()),
  };
}

Result<std::unique_ptr<CopyInSession>> CopyInSession::Open(
    Session* session, const ast::CopyStmt& stmt, bool allow_wire_stdin) {
  if (session == nullptr || session->db_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "COPY FROM requires a live Session");
  }
  if (!stmt.is_from) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CopyInSession::Open called for COPY TO");
  }
  if (session->txn_state() == Session::TxnState::FAILED_TXN) {
    return Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
  }
  if (!stmt.filename.has_value() && !allow_wire_stdin) {
    session->txn_ctrl_.MarkFailedIfActive();
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "COPY ... FROM STDIN requires the PostgreSQL wire protocol");
  }

  auto opts_res = ParseCopyOptions(stmt);
  if (!opts_res.ok()) {
    session->txn_ctrl_.MarkFailedIfActive();
    return opts_res.status();
  }

  std::optional<fs::path> resolved_file;
  if (stmt.filename.has_value()) {
    auto path_res = ResolveAndValidateCopyPath(
        session->db_->config().copy_allowed_dir, *stmt.filename,
        /*is_from=*/true);
    if (!path_res.ok()) {
      session->txn_ctrl_.MarkFailedIfActive();
      return path_res.status();
    }
    resolved_file = std::move(path_res).value();
  }

  auto impl = std::make_unique<Impl>();
  impl->session = session;
  impl->db = session->db_;
  impl->options = std::move(opts_res).value();
  impl->source_file_path = std::move(resolved_file);
  impl->started_at = std::chrono::steady_clock::now();

  // Materialize any suspended streaming portals before acquiring MDL and
  // starting the `COPY FROM` statement transaction scope.
  if (session->txn_state() == Session::TxnState::IDLE) {
    if (Status mat_st = session->MaterializeSuspendedIdlePortals();
        !mat_st.ok()) {
      return mat_st;
    }
  } else if (session->txn_state() == Session::TxnState::IN_TXN) {
    if (Status mat_st = session->MaterializeSuspendedInTxnPortals();
        !mat_st.ok()) {
      return mat_st;
    }
  }

  // Acquire MDL (`ROW_EXCLUSIVE` + FK closure) and start statement/txn scope.
  auto scope_res =
      TxnStatementScope::BeginForStatement(session, stmt,
                                           TxnScopeOptions{
                                               .is_ddl = false,
                                               .allow_lock_free_admin = false,
                                               .check_read_only = true,
                                           });
  if (!scope_res.ok()) {
    return scope_res.status();
  }
  impl->txn_scope = std::move(scope_res).value();

  auto fail_open = [&](Status st) -> Status {
    impl->Abort(/*fail_in_txn=*/!impl->txn_scope.is_idle_autocommit(),
                "open_error");
    return st;
  };

  const CatalogView cat_view = session->MakeCatalogView(impl->txn_scope.txn());

  // Resolve target relation (rejecting views, sequences, virtual catalogs, or
  // missing relations).
  auto rel_res = cat_view.ResolveRelation(stmt.table_schema, stmt.table_name);
  if (!rel_res.ok()) {
    return fail_open(rel_res.status());
  }
  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::NONE) {
    return fail_open(Status::Errorf(
        SqlState::UNDEFINED_TABLE, "relation \"{}\" does not exist",
        stmt.table_schema.empty()
            ? stmt.table_name
            : fmt::format("{}.{}", stmt.table_schema, stmt.table_name)));
  }
  if (rel.kind != ResolvedRelationKind::TABLE || rel.table == nullptr) {
    return fail_open(Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                                    "cannot copy to non-table relation \"{}\"",
                                    stmt.table_name));
  }
  impl->table = rel.table;

  // Acquire post-bind `SHARE` MDL on any `DEFAULT`/`IDENTITY` sequences.
  const MdlExecContext mdl_ctx{
      .activity = session->activity_.get(),
      .session_pid = session->conn_id_,
      .lock_timeout_ms = session->config_.effective().lock_timeout_ms,
      .catalog_view = cat_view,
  };
  if (Status seq_mdl =
          session->txn_ctrl_.mdl_planner().AcquirePostBindTableSequenceMdl(
              impl->txn_scope.txn()->txn_id(), *impl->table, mdl_ctx);
      !seq_mdl.ok()) {
    return fail_open(std::move(seq_mdl));
  }

  const uint32_t user_cols =
      (impl->table->has_hidden_rowid && !impl->table->columns.empty())
          ? static_cast<uint32_t>(impl->table->columns.size() - 1)
          : static_cast<uint32_t>(impl->table->columns.size());
  impl->user_col_count = user_cols;
  impl->table_slot_is_input.assign(user_cols, false);
  impl->user_col_types.reserve(user_cols);
  for (uint32_t c = 0; c < user_cols; ++c) {
    impl->user_col_types.push_back(impl->table->columns[c].type);
  }

  // Resolve input column list (all non-generated user columns if omitted,
  // matching PostgreSQL `COPY FROM` semantics).
  if (stmt.column_names.empty()) {
    impl->input_to_table_slot.reserve(user_cols);
    impl->input_columns.reserve(user_cols);
    for (uint32_t c = 0; c < user_cols; ++c) {
      const ColumnDef& col = impl->table->columns[c];
      if (col.IsGenerated()) {
        continue;
      }
      impl->input_to_table_slot.push_back(c);
      impl->table_slot_is_input[c] = true;
      impl->input_columns.push_back(CopyColumnSpec{
          .name = col.name,
          .type = col.type,
          .has_default = col.default_expr_sql.has_value() ||
                         col.identity != IdentityKind::NONE,
      });
    }
  } else {
    std::unordered_set<uint32_t> seen_slots;
    impl->input_to_table_slot.reserve(stmt.column_names.size());
    impl->input_columns.reserve(stmt.column_names.size());
    for (const std::string& cname : stmt.column_names) {
      std::optional<uint32_t> found_slot;
      for (uint32_t c = 0; c < user_cols; ++c) {
        if (impl->table->columns[c].name == cname) {
          found_slot = c;
          break;
        }
      }
      if (!found_slot.has_value()) {
        return fail_open(
            Status::Errorf(SqlState::UNDEFINED_COLUMN,
                           "column '{}' of relation '{}' does not exist", cname,
                           impl->table->table_name));
      }
      if (impl->table->columns[*found_slot].IsGenerated()) {
        return fail_open(Status::Errorf(
            SqlState::GENERATED_ALWAYS,
            "column \"{}\" is a generated column and cannot be copied into",
            cname));
      }
      if (!seen_slots.insert(*found_slot).second) {
        return fail_open(Status::Errorf(SqlState::DUPLICATE_COLUMN,
                                        "column '{}' specified more than once "
                                        "in COPY column list",
                                        cname));
      }
      const ColumnDef& col = impl->table->columns[*found_slot];
      impl->input_to_table_slot.push_back(*found_slot);
      impl->table_slot_is_input[*found_slot] = true;
      impl->input_columns.push_back(CopyColumnSpec{
          .name = col.name,
          .type = col.type,
          .has_default = col.default_expr_sql.has_value() ||
                         col.identity != IdentityKind::NONE,
      });
    }
  }

  if (Status opt_cols_st =
          ValidateCsvOptionColumnRefs(impl->options, impl->input_columns);
      !opt_cols_st.ok()) {
    return fail_open(std::move(opt_cols_st));
  }

  // Compile per-column `DEFAULT` / `IDENTITY` physical expressions.
  impl->default_exprs.resize(user_cols);
  for (uint32_t c = 0; c < user_cols; ++c) {
    const ColumnDef& col = impl->table->columns[c];
    if (!col.default_expr_sql.has_value() &&
        col.identity == IdentityKind::NONE) {
      continue;
    }
    auto bound_def = Binder::BindTableColumnDefault(col, cat_view);
    if (!bound_def.ok()) {
      return fail_open(bound_def.status());
    }
    auto phys_def = LowerSimpleBoundExprToPhysical(*bound_def.value());
    if (!phys_def.ok()) {
      return fail_open(phys_def.status());
    }
    impl->default_exprs[c] = std::move(phys_def).value();
  }

  // Compile table `GENERATED ALWAYS AS (...) STORED` column evaluators.
  {
    auto bound_gen_res = Binder::BindTableGeneratedCols(
        *impl->table, ColumnBinding::kInvalidTableIndex, cat_view);
    if (!bound_gen_res.ok()) {
      return fail_open(bound_gen_res.status());
    }
    impl->generated_cols.reserve(bound_gen_res.value().size());
    for (const BoundGeneratedCol& bgc : bound_gen_res.value()) {
      auto phys_gen = LowerSimpleBoundExprToPhysical(*bgc.expr);
      if (!phys_gen.ok()) {
        return fail_open(phys_gen.status());
      }
      CompiledGeneratedCol cgc;
      cgc.col_idx = bgc.col_idx;
      cgc.col_id = bgc.col_id;
      cgc.referenced_col_indices = bgc.referenced_col_indices;
      cgc.expr = std::move(phys_gen).value();
      impl->generated_cols.push_back(std::move(cgc));
    }
  }

  // Compile synchronous inline indexes (plain, expression, and partial) for
  // `PhysicalInsert`.
  std::vector<CompiledInlineIndex> inline_indexes;
  {
    auto bound_idx_res = Binder::BindTableInlineIndexes(
        *impl->table, ColumnBinding::kInvalidTableIndex, cat_view);
    if (!bound_idx_res.ok()) {
      return fail_open(bound_idx_res.status());
    }
    auto phys_idx_res = LowerSimpleInlineIndexes(bound_idx_res.value());
    if (!phys_idx_res.ok()) {
      return fail_open(phys_idx_res.status());
    }
    inline_indexes = std::move(phys_idx_res).value();
  }

  // Compile table `CHECK` constraints for `PhysicalInsert` (including
  // child-local `!is_inherited` CHECK constraints for partitioned parents).
  std::vector<PhysicalCheckConstraint> check_constraints;
  auto append_table_checks = [&](const TableCatalogEntry& rel,
                                 bool only_non_inherited,
                                 uint32_t target_tid) -> Status {
    for (const CheckConstraintDef& chk : rel.check_constraints) {
      if (only_non_inherited && chk.is_inherited) {
        continue;
      }
      auto ast_res = Parser::ParseExpr(chk.expr_sql);
      if (!ast_res.ok()) {
        return ast_res.status();
      }
      auto bound_chk =
          Binder::BindTableCheckExpr(rel, *ast_res.value(), cat_view);
      if (!bound_chk.ok()) {
        return bound_chk.status();
      }
      auto phys_chk = LowerSimpleBoundExprToPhysical(*bound_chk.value());
      if (!phys_chk.ok()) {
        return phys_chk.status();
      }
      check_constraints.push_back(PhysicalCheckConstraint{
          .name = chk.name,
          .expr = std::move(phys_chk).value(),
          .target_table_id = target_tid,
      });
    }
    return Status::Ok();
  };

  if (Status chk_st = append_table_checks(*impl->table,
                                          /*only_non_inherited=*/false,
                                          /*target_tid=*/0u);
      !chk_st.ok()) {
    return fail_open(chk_st);
  }
  if (impl->table->IsPartitionedParent()) {
    if (auto dir = cat_view.GetPartitionDirectory(impl->table->table_id);
        dir != nullptr) {
      for (uint32_t child_tid : dir->all_child_ids()) {
        auto child_res = cat_view.GetTableById(child_tid);
        if (!child_res.ok() || child_res.value() == nullptr) {
          continue;
        }
        if (Status chk_st = append_table_checks(
                *child_res.value(), /*only_non_inherited=*/true, child_tid);
            !chk_st.ok()) {
          return fail_open(chk_st);
        }
      }
    }
  }

  // Compile optional `COPY ... WHERE <expr>` predicate.
  if (stmt.where_clause != nullptr) {
    auto bound_where =
        Binder::BindCopyWhereExpr(*impl->table, *stmt.where_clause, cat_view);
    if (!bound_where.ok()) {
      return fail_open(bound_where.status());
    }
    auto phys_where = LowerSimpleBoundExprToPhysical(*bound_where.value());
    if (!phys_where.ok()) {
      return fail_open(phys_where.status());
    }
    impl->where_expr = std::move(phys_where).value();
  }

  impl->exec_ctx = session->BuildExecContext(/*base_ctx=*/nullptr,
                                             /*allow_parallel=*/false);
  impl->exec_ctx.config.txn = impl->txn_scope.txn();
  const int64_t now_usecs = datetime_utils::CurrentUtcPgUsecs();
  impl->exec_ctx.config.txn_start_pg_usecs =
      (impl->txn_scope.txn() != nullptr)
          ? impl->txn_scope.txn()->start_pg_usecs()
          : now_usecs;
  impl->exec_ctx.config.stmt_start_pg_usecs = now_usecs;

  if (impl->table->IsPartitionedParent()) {
    impl->insert_sink = std::make_unique<PhysicalPartitionInsert>(
        impl->table, impl->txn_scope.txn(), impl->db->catalog(),
        /*returning_state=*/nullptr, /*on_conflict=*/std::nullopt,
        &impl->exec_ctx, std::move(check_constraints),
        /*fk_cascade_exprs=*/nullptr, /*generated_cols=*/
        std::vector<CompiledGeneratedCol>{}, std::move(inline_indexes));
  } else {
    impl->insert_sink = std::make_unique<PhysicalInsert>(
        impl->table, impl->txn_scope.txn(), impl->db->catalog(),
        /*returning_state=*/nullptr, /*on_conflict=*/std::nullopt,
        &impl->exec_ctx, std::move(check_constraints),
        /*fk_cascade_exprs=*/nullptr, /*generated_cols=*/
        std::vector<CompiledGeneratedCol>{}, std::move(inline_indexes));
  }

  impl->batch_chunk.Initialize(impl->user_col_types, kCopyInsertBatchRows);
  if (impl->where_expr != nullptr) {
    impl->where_row_chunk.Initialize(impl->user_col_types, /*capacity=*/1);
  }

  const TimeZoneSpec* tz = impl->exec_ctx.config.timezone.get();
  switch (impl->options.format) {
    case CopyFormat::TEXT:
    case CopyFormat::CSV:
      impl->reader =
          CreateTextOrCsvReader(impl->input_columns, impl->options, tz);
      break;
    case CopyFormat::JSONL:
      impl->reader = CreateJsonlReader(impl->input_columns, impl->options, tz);
      break;
    case CopyFormat::XLSX: {
      const uint64_t max_xlsx = impl->db->config().copy_max_xlsx_bytes;
      if (impl->source_file_path.has_value()) {
        impl->reader = CreateXlsxReaderFromFile(*impl->source_file_path,
                                                impl->input_columns,
                                                impl->options, tz, max_xlsx);
      } else {
        fs::path stage_path = MakeCopyTempPath(impl->db, session->conn_id_,
                                               "copy_in_xlsx", ".xlsx");
        impl->reader = CreateXlsxReaderForStream(std::move(stage_path),
                                                 impl->input_columns,
                                                 impl->options, tz, max_xlsx);
      }
      break;
    }
  }

  if (impl->db->copy_stats() != nullptr) {
    impl->db->copy_stats()->active_copy_sessions.fetch_add(
        1, std::memory_order_relaxed);
    impl->active_counted = true;
  }

  return std::unique_ptr<CopyInSession>(new CopyInSession(std::move(impl)));
}

Result<QueryResult> CopyInSession::ExecuteFromFile() {
  if (!impl_->source_file_path.has_value()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CopyInSession::ExecuteFromFile missing source path");
  }

  if (impl_->options.format == CopyFormat::XLSX) {
    std::error_code ec;
    const uint64_t fsz = fs::file_size(*impl_->source_file_path, ec);
    if (!ec) {
      impl_->bytes_in = fsz;
    }
    return impl_->Finish();
  }

  std::ifstream ifs(*impl_->source_file_path, std::ios::binary);
  if (!ifs.is_open()) {
    impl_->Abort(/*fail_in_txn=*/!impl_->txn_scope.is_idle_autocommit(),
                 "io_error");
    return Status::Errorf(SqlState::IO_ERROR,
                          "could not open COPY file '{}' for reading",
                          impl_->source_file_path->string());
  }

  std::array<char, kCopyIoChunkBytes> buf{};
  while (ifs) {
    ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::streamsize n = ifs.gcount();
    if (n > 0) {
      if (Status st = impl_->FeedChunk(
              std::string_view(buf.data(), static_cast<size_t>(n)));
          !st.ok()) {
        impl_->Abort(/*fail_in_txn=*/!impl_->txn_scope.is_idle_autocommit(),
                     "feed_error");
        return st;
      }
    }
  }

  if (ifs.bad()) {
    impl_->Abort(/*fail_in_txn=*/!impl_->txn_scope.is_idle_autocommit(),
                 "io_error");
    return Status::Errorf(SqlState::IO_ERROR,
                          "I/O error while reading COPY file '{}'",
                          impl_->source_file_path->string());
  }

  return impl_->Finish();
}

Status CopyInSession::FeedChunk(std::string_view bytes) {
  return impl_->FeedChunk(bytes);
}

Result<QueryResult> CopyInSession::Finish() {
  return impl_->Finish();
}

void CopyInSession::Abort(bool fail_in_txn, std::string_view reason) noexcept {
  if (impl_ != nullptr) {
    impl_->Abort(fail_in_txn, reason);
  }
}

// =============================================================================
// CopyOutSession::Impl
// =============================================================================

namespace {

// `ResultBatchSink` forwarding streamed `DataChunk` rows directly into a
// `CopyRowWriter` while respecting bounded `64 KiB` yield thresholds.
class CopyOutBatchSink final : public ResultBatchSink {
 public:
  CopyOutBatchSink(CopyRowWriter* writer, std::string* out_buf,
                   uint64_t* total_rows, Status* error_out) noexcept
      : writer_(writer),
        out_buf_(out_buf),
        total_rows_(total_rows),
        error_out_(error_out) {}

  void ConsumeChunkSlice(const DataChunk& chunk, size_t start_row,
                         size_t row_count,
                         const TimeZoneSpec* /*tz*/) override {
    if (!error_out_->ok()) {
      return;
    }
    const size_t ncols = chunk.column_count();
    std::vector<Value> row(ncols);
    for (size_t r = start_row; r < start_row + row_count; ++r) {
      for (size_t c = 0; c < ncols; ++c) {
        row[c] = chunk.data(c).GetValue(r);
      }
      if (Status st = writer_->WriteRow(row, out_buf_); !st.ok()) {
        *error_out_ = std::move(st);
        return;
      }
      ++(*total_rows_);
    }
  }

  void ConsumeSingleRow(std::span<const Value> row,
                        const TimeZoneSpec* /*tz*/) override {
    if (!error_out_->ok()) {
      return;
    }
    if (Status st = writer_->WriteRow(row, out_buf_); !st.ok()) {
      *error_out_ = std::move(st);
      return;
    }
    ++(*total_rows_);
  }

  [[nodiscard]] bool ShouldYieldBatch() const noexcept override {
    return !error_out_->ok() || out_buf_->size() >= kCopyIoChunkBytes;
  }

  // Bound per-slice row count so wide rows (e.g. multi-KiB TEXT/JSONB) check
  // `ShouldYieldBatch()` frequently instead of buffering an entire 1,024-row
  // `DataChunk` before yielding.
  [[nodiscard]] size_t MaxRowsRemaining() const noexcept override {
    if (!error_out_->ok() || out_buf_->size() >= kCopyIoChunkBytes) {
      return 0;
    }
    return (out_buf_->size() >= kCopyIoChunkBytes / 2u) ? 1u : 16u;
  }

 private:
  CopyRowWriter* writer_ = nullptr;
  std::string* out_buf_ = nullptr;
  uint64_t* total_rows_ = nullptr;
  Status* error_out_ = nullptr;
};

}  // namespace

struct CopyOutSession::Impl {
  Session* session = nullptr;
  Database* db = nullptr;
  CopyOptions options;
  std::optional<fs::path> target_file_path;
  fs::path temp_file_path;
  fs::path xlsx_sheet_temp_path;

  std::unique_ptr<ast::Statement> synthesized_query;
  std::unique_ptr<Session::StreamingQueryState> stream_state;
  std::vector<CopyColumnSpec> columns;
  std::unique_ptr<CopyRowWriter> writer;

  std::string pending_out;
  std::ifstream xlsx_read_stream;
  bool xlsx_sealed_for_stdout = false;
  bool point_emitted = false;
  bool query_finished = false;
  bool was_in_explicit_txn = false;
  uint64_t rows_exported = 0;
  uint64_t bytes_out = 0;
  std::chrono::steady_clock::time_point started_at;
  bool active_counted = false;
  bool finished_or_aborted = false;

  ~Impl() noexcept { Abort(/*fail_in_txn=*/false); }

  void ReleaseActiveCounter() noexcept {
    if (active_counted && db != nullptr && db->copy_stats() != nullptr) {
      db->copy_stats()->active_copy_sessions.fetch_sub(
          1, std::memory_order_relaxed);
      active_counted = false;
    }
  }

  void CleanupTempFiles() noexcept {
    if (xlsx_read_stream.is_open()) {
      xlsx_read_stream.close();
    }
    std::error_code ec;
    if (!temp_file_path.empty()) {
      fs::remove(temp_file_path, ec);
      temp_file_path.clear();
    }
    if (!xlsx_sheet_temp_path.empty()) {
      fs::remove(xlsx_sheet_temp_path, ec);
      xlsx_sheet_temp_path.clear();
    }
  }

  void RecordStatsAndLog() const {
    if (db != nullptr && db->copy_stats() != nullptr) {
      auto* cs = db->copy_stats();
      cs->total_copy_out.fetch_add(1, std::memory_order_relaxed);
      cs->total_rows_exported.fetch_add(rows_exported,
                                        std::memory_order_relaxed);
      cs->total_bytes_out.fetch_add(bytes_out, std::memory_order_relaxed);
    }
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - started_at)
                                  .count();
    RSQL_LOG(AUDIT, INFO, "copy_complete", KV("direction", "out"),
             KV("format", CopyFormatName(options.format)),
             KV("rows", rows_exported), KV("bytes", bytes_out),
             KV("elapsed_ms", LogFixed2{elapsed_ms}));
  }

  // Commits the underlying streaming query transaction scope strictly AFTER
  // output encoding/flushing/file-rename succeeds so `COPY (DML ... RETURNING)
  // TO` never commits prematurely on export I/O errors.
  Status CommitStreamIfNeeded() {
    if (stream_state == nullptr) {
      return Status::Ok();
    }
    std::unique_ptr<Session::StreamingQueryState> owned =
        std::move(stream_state);
    auto fin_res = session->FinishStreamingState(owned.get());
    owned.reset();
    if (!fin_res.ok()) {
      return fin_res.status();
    }
    return Status::Ok();
  }

  // Pulls one streaming step into `out_buf`; sets `*out_done = true` when all
  // query rows are drained (closing the executor iterator while keeping the
  // transaction scope open for atomic commit after export finalization).
  Status PullRowsIntoBuffer(std::string* out_buf, bool* out_done) {
    *out_done = false;
    if (query_finished) {
      *out_done = true;
      return Status::Ok();
    }

    Status sink_err = Status::Ok();
    CopyOutBatchSink sink(writer.get(), out_buf, &rows_exported, &sink_err);

    if (stream_state->is_point_result) {
      if (!point_emitted) {
        point_emitted = true;
        if (stream_state->point_row.has_value()) {
          sink.ConsumeSingleRow(*stream_state->point_row,
                                session->effective_timezone().get());
          if (!sink_err.ok()) {
            return sink_err;
          }
        }
      }
      stream_state.reset();
      query_finished = true;
      *out_done = true;
      return Status::Ok();
    }

    uint64_t batch_rows = 0;
    auto pull_res = session->stream_runner_.PullStreamingBatch(
        stream_state.get(), /*max_rows=*/0, /*is_portal=*/false, &batch_rows,
        sink);
    if (!sink_err.ok()) {
      return sink_err;
    }
    if (!pull_res.ok()) {
      return pull_res.status();
    }
    if (pull_res.value() == Session::StreamPullOutcome::YIELD_BATCH) {
      return Status::Ok();
    }

    // Close the executor iterator immediately while deferring transaction
    // commit until `CommitStreamIfNeeded()`.
    if (stream_state->executor != nullptr) {
      stream_state->executor->CloseStream();
      stream_state->executor.reset();
    }
    stream_state->current_chunk.Clear();
    stream_state->chunk_cursor = 0;
    stream_state->stream_exhausted = true;
    query_finished = true;
    *out_done = true;
    return Status::Ok();
  }

  Result<bool> PullNextChunk(std::string* out_bytes,
                             std::string* out_command_tag) {
    out_bytes->clear();
    if (finished_or_aborted) {
      return true;
    }

    // For `XLSX` `TO STDOUT`: stream all query rows into the temp worksheet
    // XML in O(1) RAM, seal the temp `.xlsx` archive, then stream raw ZIP bytes
    // back in 64 KiB chunks.
    if (options.format == CopyFormat::XLSX) {
      if (!xlsx_sealed_for_stdout) {
        std::string unused;
        bool done = false;
        while (!done) {
          if (Status st = PullRowsIntoBuffer(&unused, &done); !st.ok()) {
            const bool in_explicit = (stream_state != nullptr &&
                                      !stream_state->is_idle_autocommit());
            Abort(in_explicit);
            return st;
          }
        }
        if (Status st = writer->Finish(&unused); !st.ok()) {
          Abort(was_in_explicit_txn);
          return st;
        }
        writer.reset();
        xlsx_read_stream.open(temp_file_path, std::ios::binary);
        if (!xlsx_read_stream.is_open()) {
          Abort(was_in_explicit_txn);
          return Status::Error(SqlState::IO_ERROR,
                               "failed opening sealed temporary XLSX stream");
        }
        xlsx_sealed_for_stdout = true;
      }

      if (session->activity() != nullptr) {
        if (Status cancel_st = session->activity()->CheckCancelled();
            !cancel_st.ok()) {
          Abort(was_in_explicit_txn);
          return cancel_st;
        }
      }

      out_bytes->resize(kCopyIoChunkBytes);
      xlsx_read_stream.read(out_bytes->data(),
                            static_cast<std::streamsize>(kCopyIoChunkBytes));
      if (xlsx_read_stream.bad()) {
        Abort(was_in_explicit_txn);
        return Status::Error(SqlState::IO_ERROR,
                             "I/O error reading sealed temporary XLSX stream");
      }
      const std::streamsize n = xlsx_read_stream.gcount();
      out_bytes->resize(static_cast<size_t>(n));
      bytes_out += static_cast<uint64_t>(n);

      if (n > 0) {
        return false;
      }

      if (Status commit_st = CommitStreamIfNeeded(); !commit_st.ok()) {
        Abort(was_in_explicit_txn);
        return commit_st;
      }

      finished_or_aborted = true;
      CleanupTempFiles();
      ReleaseActiveCounter();
      RecordStatsAndLog();
      if (out_command_tag != nullptr) {
        *out_command_tag = fmt::format("COPY {}", rows_exported);
      }
      return true;
    }

    // Streaming `TEXT` / `CSV` / `JSONL` `TO STDOUT`:
    if (!pending_out.empty()) {
      *out_bytes = std::move(pending_out);
      pending_out.clear();
    }

    bool done = false;
    if (out_bytes->size() < kCopyIoChunkBytes) {
      if (Status st = PullRowsIntoBuffer(out_bytes, &done); !st.ok()) {
        const bool in_explicit =
            (stream_state != nullptr && !stream_state->is_idle_autocommit());
        Abort(in_explicit);
        return st;
      }
    }

    if (done) {
      if (Status st = writer->Finish(out_bytes); !st.ok()) {
        Abort(was_in_explicit_txn);
        return st;
      }
      if (Status commit_st = CommitStreamIfNeeded(); !commit_st.ok()) {
        Abort(was_in_explicit_txn);
        return commit_st;
      }
      bytes_out += out_bytes->size();
      writer.reset();
      finished_or_aborted = true;
      ReleaseActiveCounter();
      RecordStatsAndLog();
      if (out_command_tag != nullptr) {
        *out_command_tag = fmt::format("COPY {}", rows_exported);
      }
      return true;
    }

    bytes_out += out_bytes->size();
    return false;
  }

  Result<QueryResult> ExecuteToFile() {
    if (!target_file_path.has_value()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "CopyOutSession::ExecuteToFile missing target path");
    }

    if (options.format == CopyFormat::XLSX) {
      std::string unused;
      bool done = false;
      while (!done) {
        if (Status st = PullRowsIntoBuffer(&unused, &done); !st.ok()) {
          const bool in_explicit =
              (stream_state != nullptr && !stream_state->is_idle_autocommit());
          Abort(in_explicit);
          return st;
        }
      }
      if (Status st = writer->Finish(&unused); !st.ok()) {
        Abort(was_in_explicit_txn);
        return st;
      }
      writer.reset();

      std::error_code ec;
      const uint64_t fsz = fs::file_size(temp_file_path, ec);
      if (!ec) {
        bytes_out = fsz;
      }
      fs::rename(temp_file_path, *target_file_path, ec);
      if (ec) {
        Abort(was_in_explicit_txn);
        return Status::Errorf(SqlState::IO_ERROR,
                              "failed moving exported XLSX file to '{}': {}",
                              target_file_path->string(), ec.message());
      }
      temp_file_path.clear();

      if (Status commit_st = CommitStreamIfNeeded(); !commit_st.ok()) {
        std::error_code rm_ec;
        fs::remove(*target_file_path, rm_ec);
        Abort(was_in_explicit_txn);
        return commit_st;
      }

      finished_or_aborted = true;
      CleanupTempFiles();
      ReleaseActiveCounter();
      RecordStatsAndLog();
      return QueryResult{
          .command_tag = fmt::format("COPY {}", rows_exported),
          .rows_affected = rows_exported,
      };
    }

    // `TEXT` / `CSV` / `JSONL` atomic file export (write sibling temp + rename).
    std::ofstream ofs(temp_file_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
      Abort(/*fail_in_txn=*/stream_state != nullptr &&
            !stream_state->is_idle_autocommit());
      return Status::Errorf(SqlState::IO_ERROR,
                            "could not open COPY output file '{}' for writing",
                            target_file_path->string());
    }

    if (!pending_out.empty()) {
      ofs.write(pending_out.data(),
                static_cast<std::streamsize>(pending_out.size()));
      bytes_out += pending_out.size();
      pending_out.clear();
    }

    std::string chunk;
    bool done = false;
    while (!done) {
      chunk.clear();
      if (Status st = PullRowsIntoBuffer(&chunk, &done); !st.ok()) {
        ofs.close();
        const bool in_explicit =
            (stream_state != nullptr && !stream_state->is_idle_autocommit());
        Abort(in_explicit);
        return st;
      }
      if (!chunk.empty()) {
        ofs.write(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        if (!ofs) {
          ofs.close();
          Abort(was_in_explicit_txn);
          return Status::Errorf(SqlState::IO_ERROR,
                                "I/O error writing COPY output file '{}'",
                                target_file_path->string());
        }
        bytes_out += chunk.size();
      }
    }

    chunk.clear();
    if (Status st = writer->Finish(&chunk); !st.ok()) {
      ofs.close();
      Abort(was_in_explicit_txn);
      return st;
    }
    if (!chunk.empty()) {
      ofs.write(chunk.data(), static_cast<std::streamsize>(chunk.size()));
      bytes_out += chunk.size();
    }
    ofs.flush();
    if (!ofs) {
      ofs.close();
      Abort(was_in_explicit_txn);
      return Status::Errorf(SqlState::IO_ERROR,
                            "I/O error flushing COPY output file '{}'",
                            target_file_path->string());
    }
    ofs.close();
    writer.reset();

    std::error_code ec;
    fs::rename(temp_file_path, *target_file_path, ec);
    if (ec) {
      Abort(was_in_explicit_txn);
      return Status::Errorf(SqlState::IO_ERROR,
                            "failed finalizing COPY output file '{}': {}",
                            target_file_path->string(), ec.message());
    }
    temp_file_path.clear();

    if (Status commit_st = CommitStreamIfNeeded(); !commit_st.ok()) {
      std::error_code rm_ec;
      fs::remove(*target_file_path, rm_ec);
      Abort(was_in_explicit_txn);
      return commit_st;
    }

    finished_or_aborted = true;
    ReleaseActiveCounter();
    RecordStatsAndLog();
    return QueryResult{
        .command_tag = fmt::format("COPY {}", rows_exported),
        .rows_affected = rows_exported,
    };
  }

  void Abort(bool fail_in_txn) noexcept {
    if (finished_or_aborted) {
      return;
    }
    finished_or_aborted = true;
    writer.reset();
    if (stream_state != nullptr && session != nullptr) {
      session->AbortStreamingState(stream_state.get(), fail_in_txn);
      stream_state.reset();
    } else if (fail_in_txn && session != nullptr) {
      session->txn_ctrl_.MarkFailedIfActive();
    }
    CleanupTempFiles();
    ReleaseActiveCounter();
  }
};

CopyOutSession::CopyOutSession(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

CopyOutSession::~CopyOutSession() noexcept = default;

CopyStartInfo CopyOutSession::StartInfo() const noexcept {
  return CopyStartInfo{
      .mode = CopyProtocolMode::COPY_OUT,
      .wire_format =
          impl_->options.IsBinaryWireFormat() ? uint8_t{1} : uint8_t{0},
      .num_columns = static_cast<uint16_t>(impl_->columns.size()),
  };
}

Result<std::unique_ptr<CopyOutSession>> CopyOutSession::Open(
    Session* session, const ast::CopyStmt& stmt, bool allow_wire_stdout) {
  if (session == nullptr || session->db_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "COPY TO requires a live Session");
  }
  if (stmt.is_from) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CopyOutSession::Open called for COPY FROM");
  }
  if (session->txn_state() == Session::TxnState::FAILED_TXN) {
    return Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
  }
  if (!stmt.filename.has_value() && !allow_wire_stdout) {
    session->txn_ctrl_.MarkFailedIfActive();
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "COPY ... TO STDOUT requires the PostgreSQL wire protocol");
  }

  auto fail_early = [&](Status st) -> Status {
    session->txn_ctrl_.MarkFailedIfActive();
    return st;
  };

  auto opts_res = ParseCopyOptions(stmt);
  if (!opts_res.ok()) {
    return fail_early(opts_res.status());
  }

  std::optional<fs::path> resolved_file;
  if (stmt.filename.has_value()) {
    auto path_res = ResolveAndValidateCopyPath(
        session->db_->config().copy_allowed_dir, *stmt.filename,
        /*is_from=*/false);
    if (!path_res.ok()) {
      return fail_early(path_res.status());
    }
    resolved_file = std::move(path_res).value();
  }

  // Validate query or table source upfront BEFORE executing any mutation.
  const ast::Statement* query_ptr = nullptr;
  std::unique_ptr<ast::Statement> synthesized;
  if (stmt.query != nullptr) {
    const ast::Statement& q = *stmt.query;
    bool valid_q = (q.kind == ast::StmtKind::SELECT);
    if (q.kind == ast::StmtKind::INSERT) {
      valid_q = !static_cast<const ast::InsertStmt&>(q).returning.empty();
    } else if (q.kind == ast::StmtKind::UPDATE) {
      valid_q = !static_cast<const ast::UpdateStmt&>(q).returning.empty();
    } else if (q.kind == ast::StmtKind::DELETE) {
      valid_q = !static_cast<const ast::DeleteStmt&>(q).returning.empty();
    }
    if (!valid_q) {
      return fail_early(Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "COPY (query) TO requires a SELECT or DML ... RETURNING query"));
    }
    query_ptr = stmt.query.get();
  } else {
    // Reject `COPY view_name TO` per PostgreSQL (`use COPY (SELECT ...) TO`).
    const CatalogView pre_cat = session->MakeCatalogView(session->active_txn());
    if (auto rel = pre_cat.ResolveRelation(stmt.table_schema, stmt.table_name);
        rel.ok()) {
      if (rel.value().kind == ResolvedRelationKind::VIEW) {
        return fail_early(Status::Errorf(
            SqlState::FEATURE_NOT_SUPPORTED,
            "cannot copy from view \"{}\"; use COPY (SELECT * FROM {}) TO ...",
            stmt.table_name, stmt.table_name));
      }
      if (rel.value().kind == ResolvedRelationKind::SEQUENCE) {
        return fail_early(Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                                         "cannot copy from sequence \"{}\"",
                                         stmt.table_name));
      }
    }
    synthesized = BuildSelectForTableCopy(stmt);
    query_ptr = synthesized.get();
  }

  auto impl = std::make_unique<Impl>();
  impl->session = session;
  impl->db = session->db_;
  impl->options = std::move(opts_res).value();
  impl->target_file_path = std::move(resolved_file);
  impl->synthesized_query = std::move(synthesized);
  impl->was_in_explicit_txn =
      (session->txn_state() == Session::TxnState::IN_TXN);
  impl->started_at = std::chrono::steady_clock::now();

  bool streamable = false;
  QueryResult non_streaming;
  auto open_res = session->OpenStreamingQuery(
      *query_ptr, /*sql=*/"COPY TO", /*param_type_hints=*/nullptr,
      /*bound_params=*/nullptr, /*plan_cache=*/nullptr, &streamable,
      &non_streaming, /*point_direct=*/nullptr);
  if (!open_res.ok()) {
    return open_res.status();
  }
  if (!streamable || open_res.value() == nullptr) {
    return fail_early(
        Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                      "COPY TO source query did not produce a row stream"));
  }
  impl->stream_state = std::move(open_res).value();

  impl->columns.reserve(impl->stream_state->columns.size());
  for (const ColumnSchema& col : impl->stream_state->columns) {
    impl->columns.push_back(CopyColumnSpec{
        .name = col.name,
        .type = col.type,
        .has_default = false,
    });
  }

  if (Status opt_cols_st =
          ValidateCsvOptionColumnRefs(impl->options, impl->columns);
      !opt_cols_st.ok()) {
    const bool in_explicit = !impl->stream_state->is_idle_autocommit();
    impl->Abort(in_explicit);
    return opt_cols_st;
  }

  // Allocate temporary paths for atomic file exports and `.xlsx` assembly.
  const uint64_t seq = g_copy_temp_seq.fetch_add(1, std::memory_order_relaxed);
  if (impl->target_file_path.has_value()) {
    impl->temp_file_path =
        impl->target_file_path->parent_path() /
        fmt::format(".{}.rocksql_copy_tmp.{}_{}",
                    impl->target_file_path->filename().string(),
                    session->conn_id_, seq);
  } else if (impl->options.format == CopyFormat::XLSX) {
    impl->temp_file_path =
        MakeCopyTempPath(impl->db, session->conn_id_, "copy_out_xlsx", ".xlsx");
  }

  const TimeZoneSpec* tz = session->effective_timezone().get();
  switch (impl->options.format) {
    case CopyFormat::TEXT:
    case CopyFormat::CSV:
      impl->writer = CreateTextOrCsvWriter(impl->columns, impl->options, tz);
      break;
    case CopyFormat::JSONL:
      impl->writer = CreateJsonlWriter(impl->columns, impl->options, tz);
      break;
    case CopyFormat::XLSX:
      impl->xlsx_sheet_temp_path = MakeCopyTempPath(impl->db, session->conn_id_,
                                                    "copy_out_sheet", ".xml");
      impl->writer =
          CreateXlsxWriter(impl->temp_file_path, impl->xlsx_sheet_temp_path,
                           impl->columns, impl->options, tz);
      break;
  }

  if (Status hdr_st = impl->writer->WriteHeader(&impl->pending_out);
      !hdr_st.ok()) {
    const bool in_explicit = !impl->stream_state->is_idle_autocommit();
    impl->Abort(in_explicit);
    return hdr_st;
  }

  if (impl->db->copy_stats() != nullptr) {
    impl->db->copy_stats()->active_copy_sessions.fetch_add(
        1, std::memory_order_relaxed);
    impl->active_counted = true;
  }

  return std::unique_ptr<CopyOutSession>(new CopyOutSession(std::move(impl)));
}

Result<QueryResult> CopyOutSession::ExecuteToFile() {
  return impl_->ExecuteToFile();
}

Result<bool> CopyOutSession::PullNextChunk(std::string* out_bytes,
                                           std::string* out_command_tag) {
  return impl_->PullNextChunk(out_bytes, out_command_tag);
}

void CopyOutSession::Abort(bool fail_in_txn) noexcept {
  if (impl_ != nullptr) {
    impl_->Abort(fail_in_txn);
  }
}

}  // namespace rocksql::copy
