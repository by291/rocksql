// =============================================================================
// tests/unit/sidecar_scan_helper_test.cpp — SidecarScanHelper Unit Tests
// =============================================================================
//
// Directly exercises the shared `rocksql::sidecar_scan` primitives against a
// real `RocksEngine` + `TxnManager`:
//   1. `VerifyAndFetchBaseRows`: MVCC tombstone filtering, vectorized residual
//      filter evaluation, projected-only decoding, and zero-column `COUNT(*)`
//      existence-only fast path (`BuildSidecarScanSchema`, `EvalScalarOnce`,
//      and `PrepareSidecarScanPrefix` historical `TRUNCATE` mapping).
//   2. `ScanUncommittedTableRows`: O(1) clean-table short-circuit plus RYOW
//      INSERT/UPDATE/DELETE overlay ensuring deleted PKs are recorded in
//      `superseded_pks` and never resurrect.
//   3. `RunFullTableFallbackScan`, `EmitSidecarResultBatch`, and
//      `FinalizeTopKResults`: unfiltered corpus-stats batch mode
//      (`filter_inside_helper = false`), vectorized filtered mode, cooperative
//      cancellation (`SqlState::QUERY_CANCELED`), zero-column `COUNT(*)` chunk
//      cardinality emission, and Top-K offset/limit overflow safety.
// =============================================================================

#include "execution/operators/sidecar_scan_helper.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "plan/physical_expr.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

class SidecarScanHelperTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    dir_ = std::filesystem::temp_directory_path() /
           ("rocksql_sidecar_scan_helper_" + std::string(info->name()));
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);

    auto eng_res = RocksEngine::Open(dir_.string());
    ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
    engine_ = std::move(eng_res).value();
    txn_mgr_ = std::make_unique<TxnManager>(engine_.get());

    table_.table_id = 42;
    table_.storage_id = 42;
    table_.table_name = "docs";
    table_.schema_version = 1;

    ColumnDef c0;
    c0.name = "id";
    c0.type = LogicalType{TypeId::INT4};
    c0.nullable = false;
    table_.columns.push_back(c0);

    ColumnDef c1;
    c1.name = "label";
    c1.type = LogicalType{TypeId::TEXT};
    c1.nullable = true;
    table_.columns.push_back(c1);

    table_.pk_col_indices = {0};
  }

  void TearDown() override {
    txn_mgr_.reset();
    engine_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  // Encodes the logical PK suffix (table prefix stripped) for `id`.
  [[nodiscard]] std::string EncodePkSuffix(int32_t id) const {
    const std::vector<Value> pk_vals{Value::MakeInt4(id)};
    const std::string full_key =
        KeyCodec::EncodeTableLogicalKey(table_.effective_storage_id(), pk_vals);
    const std::string prefix =
        KeyCodec::EncodeTablePrefix(table_.effective_storage_id());
    return full_key.substr(prefix.size());
  }

  // Encodes the full logical key `tbl_prefix || pk` for `id`.
  [[nodiscard]] std::string EncodeFullKey(int32_t id) const {
    const std::vector<Value> pk_vals{Value::MakeInt4(id)};
    return KeyCodec::EncodeTableLogicalKey(table_.effective_storage_id(),
                                           pk_vals);
  }

  // Encodes a live row `{id, label}` at `table_.schema_version`.
  [[nodiscard]] std::string EncodeDocRow(int32_t id,
                                         std::string_view label) const {
    const std::vector<Value> vals{Value::MakeInt4(id),
                                  Value::MakeText(std::string(label))};
    return RowCodec::EncodeLiveRow(table_.schema_version, vals);
  }

  // Builds a residual filter expression `id >= min_id`.
  [[nodiscard]] std::unique_ptr<PhysicalExpr> MakeIdGeFilter(
      int32_t min_id) const {
    return std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::GTE, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4},
                                                "id"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(min_id)));
  }

  std::filesystem::path dir_;
  std::unique_ptr<RocksEngine> engine_;
  std::unique_ptr<TxnManager> txn_mgr_;
  TableCatalogEntry table_;
};

TEST_F(SidecarScanHelperTest,
       VerifyAndFetchBaseRowsMvccFilterAndZeroColFastPath) {
  // Commit 4 rows (id = 1..4), then delete id = 4 in a newer transaction so
  // candidate 4 becomes MVCC-invisible to subsequent snapshots.
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    for (int32_t id = 1; id <= 4; ++id) {
      ASSERT_TRUE(txn->BufferPut(EncodeFullKey(id),
                                 EncodeDocRow(id, "row_" + std::to_string(id)),
                                 WriteIntent::INSERT)
                      .ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(txn.get()).ok());
  }
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    ASSERT_TRUE(txn->BufferDelete(EncodeFullKey(4)).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(txn.get()).ok());
  }

  // Verify `BuildSidecarScanSchema` and `EvalScalarOnce`.
  const std::vector<uint32_t> proj_label{1u};
  const sidecar_scan::SidecarScanSchema schema =
      sidecar_scan::BuildSidecarScanSchema(&table_, proj_label,
                                           /*emit_metric_col=*/true);
  ASSERT_EQ(schema.full_schema_types.size(), 2u);
  ASSERT_EQ(schema.all_col_indices.size(), 2u);
  ASSERT_EQ(schema.output_types.size(), 2u);
  EXPECT_EQ(schema.output_types[0].id, TypeId::TEXT);
  EXPECT_EQ(schema.output_types[1].id, TypeId::FLOAT8);

  PhysicalConstantExpr scalar_expr(Value::MakeText("hello"));
  auto eval_res = sidecar_scan::EvalScalarOnce(scalar_expr, nullptr);
  ASSERT_TRUE(eval_res.ok()) << eval_res.status().message();
  EXPECT_EQ(eval_res.value().GetText(), "hello");

  // Prepare prefix under SERIALIZABLE and verify candidate batch modes.
  auto read_txn = txn_mgr_->Begin(IsolationLevel::SERIALIZABLE);
  auto prefix_res = sidecar_scan::PrepareSidecarScanPrefix(
      *read_txn, table_, /*record_ssi_if_serializable=*/true);
  ASSERT_TRUE(prefix_res.ok()) << prefix_res.status().message();
  const auto& pfx = prefix_res.value();
  EXPECT_EQ(pfx.eff_storage_id, 42u);
  EXPECT_FALSE(pfx.is_historical_generation);

  const std::vector<std::string> pk_storage = {
      EncodePkSuffix(1), EncodePkSuffix(2), EncodePkSuffix(3),
      EncodePkSuffix(4)};
  const std::vector<std::string_view> pk_views(pk_storage.begin(),
                                               pk_storage.end());

  // (a) Full-row + residual filter `id >= 2`: id=4 MVCC-filtered, id=1
  //     filter-rejected, ids 2 & 3 survive with full-schema rows.
  auto filter_expr = MakeIdGeFilter(2);
  ExpressionExecutor filter_exec(*filter_expr, nullptr);
  uint64_t mvcc_filtered = 0;
  uint64_t filter_rejected = 0;
  sidecar_scan::VerifiedBaseRowBatch full_batch;
  ASSERT_TRUE(sidecar_scan::VerifyAndFetchBaseRows(
                  *read_txn, table_, pfx.tbl_prefix, pk_views,
                  schema.full_schema_types, schema.all_col_indices, proj_label,
                  &filter_exec, /*require_full_row=*/true,
                  /*allow_zero_col_fast_path=*/false, &mvcc_filtered,
                  &filter_rejected, &full_batch)
                  .ok());
  EXPECT_EQ(mvcc_filtered, 1u);
  EXPECT_EQ(filter_rejected, 1u);
  EXPECT_TRUE(full_batch.rows_are_full_schema);
  EXPECT_FALSE(full_batch.zero_col_only);
  ASSERT_EQ(full_batch.candidate_indices, (std::vector<size_t>{1u, 2u}));
  ASSERT_EQ(full_batch.rows.size(), 2u);
  EXPECT_EQ(full_batch.rows[0][0].GetInt4(), 2);
  EXPECT_EQ(full_batch.rows[1][1].GetText(), "row_3");

  // (b) Projected-only decode without filter: decodes strictly `label`.
  mvcc_filtered = 0;
  filter_rejected = 0;
  sidecar_scan::VerifiedBaseRowBatch proj_batch;
  ASSERT_TRUE(sidecar_scan::VerifyAndFetchBaseRows(
                  *read_txn, table_, pfx.tbl_prefix, pk_views,
                  schema.full_schema_types, schema.all_col_indices, proj_label,
                  /*filter_exec=*/nullptr, /*require_full_row=*/false,
                  /*allow_zero_col_fast_path=*/true, &mvcc_filtered,
                  &filter_rejected, &proj_batch)
                  .ok());
  EXPECT_EQ(mvcc_filtered, 1u);
  EXPECT_EQ(filter_rejected, 0u);
  EXPECT_FALSE(proj_batch.rows_are_full_schema);
  EXPECT_FALSE(proj_batch.zero_col_only);
  ASSERT_EQ(proj_batch.candidate_indices, (std::vector<size_t>{0u, 1u, 2u}));
  ASSERT_EQ(proj_batch.rows.size(), 3u);
  EXPECT_EQ(proj_batch.rows[0].size(), 1u);
  EXPECT_EQ(proj_batch.rows[0][0].GetText(), "row_1");

  // (c) Zero-column `COUNT(*)` fast path: skips `DecodeTableRow` completely.
  mvcc_filtered = 0;
  sidecar_scan::VerifiedBaseRowBatch zero_col_batch;
  ASSERT_TRUE(sidecar_scan::VerifyAndFetchBaseRows(
                  *read_txn, table_, pfx.tbl_prefix, pk_views,
                  schema.full_schema_types, schema.all_col_indices,
                  /*projected_col_indices=*/{}, /*filter_exec=*/nullptr,
                  /*require_full_row=*/false, /*allow_zero_col_fast_path=*/true,
                  &mvcc_filtered, nullptr, &zero_col_batch)
                  .ok());
  EXPECT_EQ(mvcc_filtered, 1u);
  EXPECT_TRUE(zero_col_batch.zero_col_only);
  EXPECT_TRUE(zero_col_batch.rows.empty());
  EXPECT_EQ(zero_col_batch.candidate_indices,
            (std::vector<size_t>{0u, 1u, 2u}));

  // Verify 2nd-generation historical `TRUNCATE` detection + mapping
  // registration (`is_historical_generation == true` AND
  // `eff_storage_id != table_id`), plus `40001` snapshot-incompatibility check.
  table_.storage_id = 99;
  table_.storage_history.push_back(StorageGenerationEntry{
      .storage_id = 77, .replaced_commit_ts = read_txn->read_ts() + 100});
  auto hist_res = sidecar_scan::PrepareSidecarScanPrefix(
      *read_txn, table_, /*record_ssi_if_serializable=*/false);
  ASSERT_TRUE(hist_res.ok());
  EXPECT_EQ(hist_res.value().eff_storage_id, 77u);
  EXPECT_TRUE(hist_res.value().is_historical_generation);
  EXPECT_EQ(read_txn->ResolveLogicalTableId(77u), 42u);

  table_.storage_history.clear();
  table_.min_compatible_read_ts = read_txn->read_ts() + 1;
  auto incompat_res = sidecar_scan::PrepareSidecarScanPrefix(
      *read_txn, table_, /*record_ssi_if_serializable=*/false);
  EXPECT_FALSE(incompat_res.ok());
  EXPECT_EQ(incompat_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  table_.min_compatible_read_ts = 0;
}

TEST_F(SidecarScanHelperTest,
       ScanUncommittedTableRowsRyowInsertUpdateDeleteOverlay) {
  // Seed 2 committed rows (id = 1, 2).
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    ASSERT_TRUE(txn->BufferPut(EncodeFullKey(1), EncodeDocRow(1, "old_1"),
                               WriteIntent::INSERT)
                    .ok());
    ASSERT_TRUE(txn->BufferPut(EncodeFullKey(2), EncodeDocRow(2, "old_2"),
                               WriteIntent::INSERT)
                    .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(txn.get()).ok());
  }

  const sidecar_scan::SidecarScanSchema schema =
      sidecar_scan::BuildSidecarScanSchema(&table_, {}, false);
  const std::vector<uint32_t> label_only{1u};

  // (a) Clean read-only transaction hits the O(1) short-circuit immediately.
  {
    auto ro_txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    auto pfx_res =
        sidecar_scan::PrepareSidecarScanPrefix(*ro_txn, table_, false);
    ASSERT_TRUE(pfx_res.ok());
    std::unordered_set<std::string> superseded;
    size_t live_calls = 0;
    ASSERT_TRUE(sidecar_scan::ScanUncommittedTableRows(
                    *ro_txn, table_, pfx_res.value().tbl_prefix,
                    pfx_res.value().tbl_upper, schema.full_schema_types,
                    label_only, &superseded,
                    [&](std::string&&, std::vector<Value>&&) -> Status {
                      ++live_calls;
                      return Status::Ok();
                    })
                    .ok());
    EXPECT_TRUE(superseded.empty());
    EXPECT_EQ(live_calls, 0u);
  }

  // (b) READ_WRITE transaction stages DELETE(1), UPDATE(2), INSERT(5).
  auto rw_txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
  ASSERT_TRUE(rw_txn->BufferDelete(EncodeFullKey(1)).ok());
  ASSERT_TRUE(rw_txn
                  ->BufferPut(EncodeFullKey(2), EncodeDocRow(2, "updated_2"),
                              WriteIntent::UPDATE_OR_DELETE)
                  .ok());
  ASSERT_TRUE(rw_txn
                  ->BufferPut(EncodeFullKey(5), EncodeDocRow(5, "inserted_5"),
                              WriteIntent::INSERT)
                  .ok());
  ASSERT_TRUE(rw_txn->CommitStatement().ok());

  auto pfx_res = sidecar_scan::PrepareSidecarScanPrefix(*rw_txn, table_, false);
  ASSERT_TRUE(pfx_res.ok());

  std::unordered_set<std::string> superseded;
  std::vector<std::pair<std::string, std::string>> live_rows;
  ASSERT_TRUE(sidecar_scan::ScanUncommittedTableRows(
                  *rw_txn, table_, pfx_res.value().tbl_prefix,
                  pfx_res.value().tbl_upper, schema.full_schema_types,
                  label_only, &superseded,
                  [&](std::string&& pk, std::vector<Value>&& vals) -> Status {
                    EXPECT_EQ(vals.size(), 1u);
                    live_rows.emplace_back(std::move(pk),
                                           std::string(vals[0].GetText()));
                    return Status::Ok();
                  })
                  .ok());

  // All 3 PKs (including deleted id=1) MUST be superseded so committed sidecar
  // hits for id=1 cannot resurrect.
  EXPECT_EQ(superseded.size(), 3u);
  EXPECT_TRUE(superseded.contains(EncodePkSuffix(1)));
  EXPECT_TRUE(superseded.contains(EncodePkSuffix(2)));
  EXPECT_TRUE(superseded.contains(EncodePkSuffix(5)));

  // Only the 2 live mutations (UPDATE id=2 and INSERT id=5) are yielded.
  ASSERT_EQ(live_rows.size(), 2u);
  EXPECT_EQ(live_rows[0].first, EncodePkSuffix(2));
  EXPECT_EQ(live_rows[0].second, "updated_2");
  EXPECT_EQ(live_rows[1].first, EncodePkSuffix(5));
  EXPECT_EQ(live_rows[1].second, "inserted_5");
}

TEST_F(SidecarScanHelperTest,
       FallbackScanCancellationUnfilteredModeEmitAndTopK) {
  // Commit 300 rows so the 256-row cooperative cancellation check interval fires.
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    for (int32_t id = 1; id <= 300; ++id) {
      ASSERT_TRUE(txn->BufferPut(EncodeFullKey(id),
                                 EncodeDocRow(id, "doc_" + std::to_string(id)),
                                 WriteIntent::INSERT)
                      .ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(txn.get()).ok());
  }

  const std::vector<uint32_t> proj_id{0u};
  const sidecar_scan::SidecarScanSchema schema =
      sidecar_scan::BuildSidecarScanSchema(&table_, proj_id, true);
  auto filter_expr = MakeIdGeFilter(201);
  ExpressionExecutor filter_exec(*filter_expr, nullptr);

  auto read_txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);

  // (a) `filter_inside_helper = false` delivers ALL 300 rows to the callback
  //     even when `filter_exec != nullptr` (BM25 corpus-IDF invariance).
  size_t unfiltered_seen = 0;
  uint64_t rejected = 0;
  ASSERT_TRUE(sidecar_scan::RunFullTableFallbackScan(
                  *read_txn, table_, /*exec_ctx=*/nullptr,
                  schema.full_schema_types, schema.all_col_indices,
                  &filter_exec, /*filter_inside_helper=*/false, &rejected,
                  [&](const std::vector<std::string>& pks,
                      const std::vector<std::vector<Value>>& rows,
                      const std::vector<uint32_t>& passing_pos) -> Status {
                    EXPECT_EQ(pks.size(), rows.size());
                    EXPECT_EQ(passing_pos.size(), rows.size());
                    unfiltered_seen += passing_pos.size();
                    return Status::Ok();
                  })
                  .ok());
  EXPECT_EQ(unfiltered_seen, 300u);
  EXPECT_EQ(rejected, 0u);

  // (b) `filter_inside_helper = true` applies `id >= 201` vectorized.
  size_t filtered_seen = 0;
  rejected = 0;
  ASSERT_TRUE(sidecar_scan::RunFullTableFallbackScan(
                  *read_txn, table_, /*exec_ctx=*/nullptr,
                  schema.full_schema_types, schema.all_col_indices,
                  &filter_exec, /*filter_inside_helper=*/true, &rejected,
                  [&](const std::vector<std::string>&,
                      const std::vector<std::vector<Value>>& rows,
                      const std::vector<uint32_t>& passing_pos) -> Status {
                    for (uint32_t pos : passing_pos) {
                      EXPECT_GE(rows[pos][0].GetInt4(), 201);
                    }
                    filtered_seen += passing_pos.size();
                    return Status::Ok();
                  })
                  .ok());
  EXPECT_EQ(filtered_seen, 100u);
  EXPECT_EQ(rejected, 200u);

  // (c) Cooperative cancellation triggers `SqlState::QUERY_CANCELED` on row 0
  //     (before any batch callback runs), and incompatible table rewrites
  //     surface `40001 SERIALIZATION_FAILURE`.
  SessionActivity activity(/*pid=*/1);
  activity.BeginStatementExecution(/*statement_timeout_ms=*/0);
  activity.RequestCancel();
  ExecContext cancel_ctx;
  cancel_ctx.services.activity = &activity;
  size_t cancel_callbacks = 0;
  Status cancel_st = sidecar_scan::RunFullTableFallbackScan(
      *read_txn, table_, &cancel_ctx, schema.full_schema_types,
      schema.all_col_indices, /*filter_exec=*/nullptr,
      /*filter_inside_helper=*/true, nullptr,
      [&](const std::vector<std::string>&,
          const std::vector<std::vector<Value>>&,
          const std::vector<uint32_t>&) -> Status {
        ++cancel_callbacks;
        return Status::Ok();
      });
  EXPECT_FALSE(cancel_st.ok());
  EXPECT_EQ(cancel_st.sql_state(), SqlState::QUERY_CANCELED);
  EXPECT_EQ(cancel_callbacks, 0u);

  table_.min_compatible_read_ts = read_txn->read_ts() + 1;
  Status incompat_st = sidecar_scan::RunFullTableFallbackScan(
      *read_txn, table_, /*exec_ctx=*/nullptr, schema.full_schema_types,
      schema.all_col_indices, /*filter_exec=*/nullptr,
      /*filter_inside_helper=*/true, nullptr,
      [](const std::vector<std::string>&,
         const std::vector<std::vector<Value>>&,
         const std::vector<uint32_t>&) -> Status { return Status::Ok(); });
  EXPECT_FALSE(incompat_st.ok());
  EXPECT_EQ(incompat_st.sql_state(), SqlState::SERIALIZATION_FAILURE);
  table_.min_compatible_read_ts = 0;

  // (d) `FinalizeTopKResults` handles ordering, offset, limit, `limit == 0`,
  //     `offset >= size`, and `UINT64_MAX` overflow safely.
  EXPECT_EQ(sidecar_scan::SaturatingAddU64(
                std::numeric_limits<uint64_t>::max() - 5u, 100u),
            std::numeric_limits<uint64_t>::max());

  auto desc_nulls_last = [](const sidecar_scan::SidecarResultRow& a,
                            const sidecar_scan::SidecarResultRow& b) {
    if (a.metric_is_null != b.metric_is_null) {
      return !a.metric_is_null;
    }
    return a.metric > b.metric;
  };
  {
    std::vector<sidecar_scan::SidecarResultRow> lim0(2);
    sidecar_scan::FinalizeTopKResults(&lim0, /*limit=*/0u, /*offset=*/1u,
                                      desc_nulls_last);
    EXPECT_TRUE(lim0.empty());

    std::vector<sidecar_scan::SidecarResultRow> off_oob(2);
    sidecar_scan::FinalizeTopKResults(&off_oob, /*limit=*/5u, /*offset=*/10u,
                                      desc_nulls_last);
    EXPECT_TRUE(off_oob.empty());
  }

  std::vector<sidecar_scan::SidecarResultRow> rows;
  for (int32_t id = 1; id <= 5; ++id) {
    sidecar_scan::SidecarResultRow r;
    r.projected_vals = {Value::MakeInt4(id)};
    r.metric_is_null = (id == 5);
    r.metric = static_cast<double>(id) * 1.5;
    r.logical_pk = "pk_" + std::to_string(id);
    rows.push_back(std::move(r));
  }
  sidecar_scan::FinalizeTopKResults(&rows, /*limit=*/2u, /*offset=*/1u,
                                    desc_nulls_last);
  ASSERT_EQ(rows.size(), 2u);
  EXPECT_EQ(rows[0].projected_vals[0].GetInt4(), 3);
  EXPECT_EQ(rows[1].projected_vals[0].GetInt4(), 2);

  // Append a NULL-metric row to test both non-NULL and NULL metric emission.
  sidecar_scan::SidecarResultRow null_row;
  null_row.projected_vals = {Value::MakeInt4(99)};
  null_row.metric_is_null = true;
  rows.push_back(std::move(null_row));

  // (e) `EmitSidecarResultBatch` with projected + metric columns.
  size_t emit_pos = 0;
  DataChunk chunk;
  EXPECT_EQ(
      sidecar_scan::EmitSidecarResultBatch<sidecar_scan::SidecarResultRow>(
          rows, schema.output_types, proj_id, /*emit_metric_col=*/true,
          &emit_pos, &chunk),
      SourceResult::HAVE_MORE_OUTPUT);
  ASSERT_EQ(chunk.size(), 3u);
  ASSERT_EQ(chunk.column_count(), 2u);
  EXPECT_EQ(chunk.data(0).GetValue(0).GetInt4(), 3);
  EXPECT_DOUBLE_EQ(chunk.data(1).GetValue(0).GetFloat8(), 4.5);
  EXPECT_EQ(chunk.data(0).GetValue(2).GetInt4(), 99);
  EXPECT_TRUE(chunk.data(1).GetValue(2).IsNull());
  EXPECT_EQ(
      sidecar_scan::EmitSidecarResultBatch<sidecar_scan::SidecarResultRow>(
          rows, schema.output_types, proj_id, /*emit_metric_col=*/true,
          &emit_pos, &chunk),
      SourceResult::FINISHED);

  // (f) `EmitSidecarResultBatch` with empty `output_types` (`COUNT(*)`).
  size_t zero_pos = 0;
  DataChunk count_chunk;
  EXPECT_EQ(
      sidecar_scan::EmitSidecarResultBatch<sidecar_scan::SidecarResultRow>(
          rows, /*output_types=*/{}, /*projected_col_indices=*/{},
          /*emit_metric_col=*/false, &zero_pos, &count_chunk),
      SourceResult::HAVE_MORE_OUTPUT);
  EXPECT_EQ(count_chunk.column_count(), 0u);
  EXPECT_EQ(count_chunk.size(), 3u);
  EXPECT_EQ(
      sidecar_scan::EmitSidecarResultBatch<sidecar_scan::SidecarResultRow>(
          rows, /*output_types=*/{}, /*projected_col_indices=*/{},
          /*emit_metric_col=*/false, &zero_pos, &count_chunk),
      SourceResult::FINISHED);
}

}  // namespace
}  // namespace rocksql
