// =============================================================================
// Unit tests for RockSQL
//   Equi-Depth Histograms, MCV Codec Round-Trip, and Unified CBO CostModel
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_types.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/logical_plan.hpp"
#include "plan/explain.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"

namespace rocksql {
namespace {

std::filesystem::path FreshUnitDir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  return dir;
}

// Helper creating a `BoundColumnRefExpr` at a given slot index and type.
std::unique_ptr<BoundExpr> MakeColRef(uint32_t col_idx, LogicalType type,
                                      std::string name,
                                      uint64_t table_index = 1) {
  auto ref =
      std::make_unique<BoundColumnRefExpr>(col_idx, type, std::move(name));
  ref->binding = ColumnBinding{table_index, col_idx};
  return ref;
}

// Helper creating `col <op> constant`.
std::unique_ptr<BoundExpr> MakeColConstCmp(uint32_t col_idx, LogicalType type,
                                           BinaryOp op, const Value& val,
                                           std::string name = "c") {
  return std::make_unique<BoundBinaryExpr>(
      op, LogicalType{TypeId::BOOLEAN},
      MakeColRef(col_idx, type, std::move(name)),
      std::make_unique<BoundConstantExpr>(val));
}

// =============================================================================
// 1. Catalog ColumnStats MCV & Histogram JSON Codec Round-Trip & Validation
// =============================================================================

TEST(StatsCostUnitTest,
     ColumnStatsCodecRoundTripAllTypesBinaryTextExtendedDateAndLegacy) {
  const auto dir = FreshUnitDir("rocksql_p3_2a_stats_codec_unit");

  // Prepare an all-types table spanning RockSQL's 13 ordered scalar types.
  std::vector<ColumnDef> cols = {
      ColumnDef{0, "c_bool", LogicalType{TypeId::BOOLEAN}, false},
      ColumnDef{1, "c_i4", LogicalType{TypeId::INT4}, false},
      ColumnDef{2, "c_i8", LogicalType{TypeId::INT8}, false},
      ColumnDef{3, "c_f8", LogicalType{TypeId::FLOAT8}, false},
      ColumnDef{4, "c_num", LogicalType::Numeric(10, 2), false},
      ColumnDef{5, "c_txt", LogicalType{TypeId::TEXT}, false},
      ColumnDef{6, "c_bin", LogicalType{TypeId::BYTEA}, false},
      ColumnDef{7, "c_date", LogicalType{TypeId::DATE}, false},
      ColumnDef{8, "c_ts", LogicalType{TypeId::TIMESTAMP}, false},
      ColumnDef{9, "c_tstz", LogicalType{TypeId::TIMESTAMPTZ}, false},
      ColumnDef{10, "c_iv", LogicalType{TypeId::INTERVAL}, false},
      ColumnDef{11, "c_uuid", LogicalType{TypeId::UUID}, false},
      ColumnDef{12, "c_jsonb", LogicalType{TypeId::JSONB}, false},
  };

  const PgUuid u1{{0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99,
                   0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0x01}};
  const PgUuid u2{{0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99,
                   0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0x05}};
  const PgUuid u3{{0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99,
                   0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0x09}};

  // Non-UTF-8 and embedded-NUL TEXT values test the `{"hex": "..."}` fallback
  // encoder inside `catalog_codec.cpp`.
  const std::string raw_bad_utf8 = std::string("a\x00\xff\xfe", 4);
  const std::string raw_bad_utf8_hi = std::string("z\x80\x00\x01", 4);

  // Extended DATE and TIMESTAMP/TIMESTAMPTZ values outside `0001..9999` test
  // the `{"days": int32}` and `{"usecs": int64}` fallback encoders so
  // `Catalog::Load` always round-trips them losslessly regardless of timezone.
  const Value ext_date_lo = Value::MakeDate(-800000);
  const Value ext_date_mid = Value::MakeDate(100);
  const Value ext_date_hi = Value::MakeDate(3500000);
  constexpr int64_t kUsecsPerDay = 86400LL * 1000000LL;
  const Value ext_ts_lo = Value::MakeTimestamp(-800000LL * kUsecsPerDay);
  const Value ext_ts_hi = Value::MakeTimestamp(3500000LL * kUsecsPerDay);
  const Value ext_tstz_hi = Value::MakeTimestampTz(2921939LL * kUsecsPerDay +
                                                   22LL * 3600LL * 1000000LL);

  uint32_t tid = 0;
  TableStats expected;

  {
    auto engine = RocksEngine::Open(dir.string()).value();
    auto catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();

    CreateTableRequest req("public", "all_types_stats", cols, {"c_i4"});
    auto tbl =
        test_helpers::TestCreateTable(catalog.get(), engine.get(), req).value();
    tid = tbl->table_id;

    expected.table_id = tid;
    expected.row_count = 1000;
    expected.column_stats = {
        ColumnStats{.col_id = 0,
                    .null_frac = 0.0,
                    .ndv = 2,
                    .min_val = Value::MakeBool(false),
                    .max_val = Value::MakeBool(true),
                    .mcv = {{Value::MakeBool(true), 0.7},
                            {Value::MakeBool(false), 0.3}},
                    .histogram_bounds = {}},
        ColumnStats{
            .col_id = 1,
            .null_frac = 0.0,
            .ndv = 1000,
            .min_val = Value::MakeInt4(1),
            .max_val = Value::MakeInt4(1000),
            .mcv = {{Value::MakeInt4(42), 0.2}},
            .histogram_bounds = {Value::MakeInt4(1), Value::MakeInt4(500),
                                 Value::MakeInt4(1000)}},
        ColumnStats{.col_id = 2,
                    .null_frac = 0.05,
                    .ndv = 500,
                    .min_val = Value::MakeInt8(-10000000000LL),
                    .max_val = Value::MakeInt8(10000000000LL),
                    .mcv = {{Value::MakeInt8(0), 0.15}},
                    .histogram_bounds = {Value::MakeInt8(-10000000000LL),
                                         Value::MakeInt8(100),
                                         Value::MakeInt8(10000000000LL)}},
        ColumnStats{.col_id = 3,
                    .null_frac = 0.0,
                    .ndv = 200,
                    .min_val = Value::MakeFloat8(-12.5),
                    .max_val = Value::MakeFloat8(99.25),
                    .mcv = {{Value::MakeFloat8(1.5), 0.25}},
                    .histogram_bounds = {Value::MakeFloat8(-12.5),
                                         Value::MakeFloat8(10.0),
                                         Value::MakeFloat8(99.25)}},
        ColumnStats{.col_id = 4,
                    .null_frac = 0.0,
                    .ndv = 300,
                    .min_val = Value::MakeNumeric(-12345, 10, 2),
                    .max_val = Value::MakeNumeric(99999, 10, 2),
                    .mcv = {{Value::MakeNumeric(5000, 10, 2), 0.1}},
                    .histogram_bounds = {Value::MakeNumeric(-12345, 10, 2),
                                         Value::MakeNumeric(25000, 10, 2),
                                         Value::MakeNumeric(99999, 10, 2)}},
        ColumnStats{.col_id = 5,
                    .null_frac = 0.0,
                    .ndv = 150,
                    .min_val = Value::MakeText(raw_bad_utf8),
                    .max_val = Value::MakeText(raw_bad_utf8_hi),
                    .mcv = {{Value::MakeText(raw_bad_utf8), 0.4}},
                    .histogram_bounds = {Value::MakeText(raw_bad_utf8),
                                         Value::MakeText("middle"),
                                         Value::MakeText(raw_bad_utf8_hi)}},
        ColumnStats{
            .col_id = 6,
            .null_frac = 0.0,
            .ndv = 100,
            .min_val = Value::MakeBytea(std::string("\x00\x01", 2)),
            .max_val = Value::MakeBytea(std::string("\xfe\xff", 2)),
            .mcv = {{Value::MakeBytea(std::string("\x01\x02", 2)), 0.3}},
            .histogram_bounds = {Value::MakeBytea(std::string("\x00\x01", 2)),
                                 Value::MakeBytea(std::string("\x80", 1)),
                                 Value::MakeBytea(std::string("\xfe\xff", 2))}},
        ColumnStats{
            .col_id = 7,
            .null_frac = 0.0,
            .ndv = 300,
            .min_val = ext_date_lo,
            .max_val = ext_date_hi,
            .mcv = {{ext_date_lo, 0.2}},
            .histogram_bounds = {ext_date_lo, ext_date_mid, ext_date_hi}},
        ColumnStats{
            .col_id = 8,
            .null_frac = 0.0,
            .ndv = 400,
            .min_val = ext_ts_lo,
            .max_val = ext_ts_hi,
            .mcv = {{Value::MakeTimestamp(0), 0.1}},
            .histogram_bounds = {ext_ts_lo, Value::MakeTimestamp(4000000),
                                 ext_ts_hi}},
        ColumnStats{
            .col_id = 9,
            .null_frac = 0.0,
            .ndv = 400,
            .min_val = Value::MakeTimestampTz(-2000000),
            .max_val = ext_tstz_hi,
            .mcv = {{ext_tstz_hi, 0.1}},
            .histogram_bounds = {Value::MakeTimestampTz(-2000000),
                                 Value::MakeTimestampTz(3000000), ext_tstz_hi}},
        ColumnStats{
            .col_id = 10,
            .null_frac = 0.0,
            .ndv = 50,
            .min_val = Value::MakeInterval(PgInterval{0, 1, 0}),
            .max_val = Value::MakeInterval(PgInterval{1, 0, 0}),
            .mcv = {{Value::MakeInterval(PgInterval{0, 2, 0}), 0.2}},
            .histogram_bounds = {Value::MakeInterval(PgInterval{0, 1, 0}),
                                 Value::MakeInterval(PgInterval{0, 10, 0}),
                                 Value::MakeInterval(PgInterval{1, 0, 0})}},
        ColumnStats{
            .col_id = 11,
            .null_frac = 0.0,
            .ndv = 500,
            .min_val = Value::MakeUuid(u1),
            .max_val = Value::MakeUuid(u3),
            .mcv = {{Value::MakeUuid(u2), 0.1}},
            .histogram_bounds = {Value::MakeUuid(u1), Value::MakeUuid(u2),
                                 Value::MakeUuid(u3)}},
        ColumnStats{
            .col_id = 12,
            .null_frac = 0.0,
            .ndv = 20,
            .min_val =
                Value::ParseFromText(TypeId::JSONB, "{\"a\": 1}").value(),
            .max_val =
                Value::ParseFromText(TypeId::JSONB, "{\"z\": 9}").value(),
            .mcv = {{Value::ParseFromText(TypeId::JSONB, "{\"a\": 1}").value(),
                     0.5}},
            .histogram_bounds =
                {Value::ParseFromText(TypeId::JSONB, "{\"a\": 1}").value(),
                 Value::ParseFromText(TypeId::JSONB, "{\"m\": 5}").value(),
                 Value::ParseFromText(TypeId::JSONB, "{\"z\": 9}").value()}},
    };

    ASSERT_TRUE(catalog->UpdateTableStats(expected).ok());
  }

  // Reopen catalog from disk and verify exact round-trip across all 13 types.
  {
    auto engine = RocksEngine::Open(dir.string()).value();
    auto catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();
    auto reloaded = catalog->GetTableStats(tid);
    ASSERT_NE(reloaded, nullptr);
    EXPECT_EQ(reloaded->table_id, expected.table_id);
    EXPECT_EQ(reloaded->row_count, expected.row_count);
    ASSERT_EQ(reloaded->column_stats.size(), expected.column_stats.size());
    for (size_t i = 0; i < expected.column_stats.size(); ++i) {
      EXPECT_EQ(reloaded->column_stats[i], expected.column_stats[i])
          << "Mismatch at column index " << i;
    }
  }

  // Verify Protobuf loading with empty `mcv` / `histogram_bounds`, AND strict
  // warn-and-skip handling of corrupted MCV/histogram arrays on `Catalog::Load`.
  {
    auto engine = RocksEngine::Open(dir.string()).value();
    const std::string key = "stats:" + std::to_string(tid);

    auto put_meta = [&](const std::string& val) {
      StorageWriteBatch wb = engine->NewWriteBatch();
      wb.PutSys(key, val);
      ASSERT_TRUE(engine->WriteBatch(&wb, /*sync_wal=*/false).ok());
    };

    // Minimal Protobuf stats payload (only col_id, null_frac, ndv, min, max).
    TableStats minimal_stats;
    minimal_stats.table_id = tid;
    minimal_stats.row_count = 50;
    minimal_stats.column_stats = {ColumnStats{.col_id = 1,
                                              .null_frac = 0.0,
                                              .ndv = 50,
                                              .min_val = Value::MakeInt4(1),
                                              .max_val = Value::MakeInt4(50)}};
    put_meta(catalog_detail::SerializeTableStatsProto(minimal_stats).value());

    auto catalog = Catalog::Load(engine.get(), /*sync_wal=*/false);
    ASSERT_TRUE(catalog.ok()) << catalog.status().message();
    auto loaded_min = catalog.value()->GetTableStats(tid);
    ASSERT_NE(loaded_min, nullptr);
    ASSERT_EQ(loaded_min->column_stats.size(), 1u);
    EXPECT_TRUE(loaded_min->column_stats[0].mcv.empty());
    EXPECT_TRUE(loaded_min->column_stats[0].histogram_bounds.empty());

    // Malformed histogram (1 boundary) and duplicate MCV MUST NOT brick
    // `Catalog::Load` (warn-and-skip), while `UpdateTableStats` strictly
    // rejects malformed payloads and normalizes descending MCV order.
    TableStats bad_hist;
    bad_hist.table_id = tid;
    bad_hist.row_count = 50;
    bad_hist.column_stats = {
        ColumnStats{.col_id = 1,
                    .null_frac = 0.0,
                    .ndv = 50,
                    .min_val = std::nullopt,
                    .max_val = std::nullopt,
                    .mcv = {},
                    .histogram_bounds = {Value::MakeInt4(10)}}};
    put_meta(catalog_detail::SerializeTableStatsProto(bad_hist).value());
    auto skipped_hist = Catalog::Load(engine.get(), /*sync_wal=*/false);
    ASSERT_TRUE(skipped_hist.ok()) << skipped_hist.status().message();
    EXPECT_EQ(skipped_hist.value()->GetTableStats(tid), nullptr);

    TableStats bad_mcv;
    bad_mcv.table_id = tid;
    bad_mcv.row_count = 50;
    bad_mcv.column_stats = {ColumnStats{
        .col_id = 1,
        .null_frac = 0.0,
        .ndv = 50,
        .min_val = std::nullopt,
        .max_val = std::nullopt,
        .mcv = {{Value::MakeInt4(5), 0.4}, {Value::MakeInt4(5), 0.2}},
        .histogram_bounds = {}}};
    put_meta(catalog_detail::SerializeTableStatsProto(bad_mcv).value());
    auto skipped_mcv = Catalog::Load(engine.get(), /*sync_wal=*/false);
    ASSERT_TRUE(skipped_mcv.ok()) << skipped_mcv.status().message();
    EXPECT_EQ(skipped_mcv.value()->GetTableStats(tid), nullptr);

    // Direct `UpdateTableStats` rejects 1-bound histogram, duplicate MCVs, and
    // non-empty MCV when `null_frac == 1.0`, and enforces descending MCV sort.
    TableStats bad_all_null;
    bad_all_null.table_id = tid;
    bad_all_null.row_count = 10;
    bad_all_null.column_stats = {
        ColumnStats{.col_id = 1,
                    .null_frac = 1.0,
                    .ndv = 0,
                    .min_val = std::nullopt,
                    .max_val = std::nullopt,
                    .mcv = {{Value::MakeInt4(5), 1e-7}},
                    .histogram_bounds = {}}};
    EXPECT_FALSE(skipped_mcv.value()->UpdateTableStats(bad_all_null).ok());

    TableStats unsorted_mcv;
    unsorted_mcv.table_id = tid;
    unsorted_mcv.row_count = 100;
    unsorted_mcv.column_stats = {ColumnStats{
        .col_id = 1,
        .null_frac = 0.0,
        .ndv = 10,
        .min_val = Value::MakeInt4(1),
        .max_val = Value::MakeInt4(10),
        .mcv = {{Value::MakeInt4(1), 0.1}, {Value::MakeInt4(2), 0.5}},
        .histogram_bounds = {}}};
    ASSERT_TRUE(skipped_mcv.value()->UpdateTableStats(unsorted_mcv).ok());
    auto sorted = skipped_mcv.value()->GetTableStats(tid);
    ASSERT_NE(sorted, nullptr);
    ASSERT_EQ(sorted->column_stats[0].mcv.size(), 2u);
    EXPECT_EQ(sorted->column_stats[0].mcv[0].value, Value::MakeInt4(2));
    EXPECT_DOUBLE_EQ(sorted->column_stats[0].mcv[0].freq, 0.5);
  }

  std::filesystem::remove_all(dir);
}

// =============================================================================
// 2. CostModel MCV Equality, Cross-Type Coercion, Monotonic HistCdf & eqjoinsel
// =============================================================================

TEST(StatsCostUnitTest,
     CostModelMcvCoercionMonotonicHistogramEqJoinSelAndLimitStartup) {
  // Build synthetic TableStats for a 1000-row table with skewed INT4 and TEXT.
  TableStats ts;
  ts.table_id = 1;
  ts.row_count = 1000;

  ColumnStats int_cs;
  int_cs.col_id = 0;
  int_cs.null_frac = 0.0;
  int_cs.ndv = 102;
  int_cs.min_val = Value::MakeInt4(1);
  int_cs.max_val = Value::MakeInt4(1000);
  // 80% of rows have value 1, 10% have value 2; remaining 10% span 100 values
  // with duplicate plateau bounds `[10, 20, 20, 30]`.
  int_cs.mcv = {{Value::MakeInt4(1), 0.80}, {Value::MakeInt4(2), 0.10}};
  int_cs.histogram_bounds = {Value::MakeInt4(10), Value::MakeInt4(20),
                             Value::MakeInt4(20), Value::MakeInt4(30)};

  ColumnStats txt_cs;
  txt_cs.col_id = 1;
  txt_cs.null_frac = 0.0;
  txt_cs.ndv = 100;
  txt_cs.min_val = Value::MakeText("pfx-1000");
  txt_cs.max_val = Value::MakeText("pfx-1999");
  txt_cs.histogram_bounds = {Value::MakeText("pfx-1000"),
                             Value::MakeText("pfx-1500"),
                             Value::MakeText("pfx-1999")};

  ColumnStats flt_cs;
  flt_cs.col_id = 2;
  flt_cs.null_frac = 0.0;
  flt_cs.ndv = 100;
  flt_cs.min_val = Value::MakeFloat8(-std::numeric_limits<double>::infinity());
  flt_cs.max_val = Value::MakeFloat8(std::numeric_limits<double>::infinity());
  flt_cs.histogram_bounds = {
      Value::MakeFloat8(-std::numeric_limits<double>::infinity()),
      Value::MakeFloat8(0.0),
      Value::MakeFloat8(std::numeric_limits<double>::infinity())};

  ts.column_stats = {int_cs, txt_cs, flt_cs};
  ts.BuildEncodedCaches();
  auto ts_ptr = std::make_shared<const TableStats>(ts);

  std::vector<ColumnStatSource> srcs(3);
  srcs[0] = ColumnStatSource{
      LogicalType{TypeId::INT4}, ts_ptr,
      std::shared_ptr<const ColumnStats>(ts_ptr, &ts_ptr->column_stats[0]),
      std::nullopt};
  srcs[1] = ColumnStatSource{
      LogicalType{TypeId::TEXT}, ts_ptr,
      std::shared_ptr<const ColumnStats>(ts_ptr, &ts_ptr->column_stats[1]),
      std::nullopt};
  srcs[2] = ColumnStatSource{
      LogicalType{TypeId::FLOAT8}, ts_ptr,
      std::shared_ptr<const ColumnStats>(ts_ptr, &ts_ptr->column_stats[2]),
      std::nullopt};

  // --- (a) MCV equality & non-MCV residual / out-of-domain floor ---
  auto eq_hot = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::EQ,
                                Value::MakeInt4(1));
  auto eq_cold = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::EQ,
                                 Value::MakeInt4(25));
  auto eq_oob = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::EQ,
                                Value::MakeInt4(9999));

  EXPECT_NEAR(CostModel::EstimateSelectivity(eq_hot.get(), srcs), 0.80, 1e-9);
  EXPECT_NEAR(CostModel::EstimateSelectivity(eq_cold.get(), srcs), 0.001, 1e-9);
  EXPECT_LE(CostModel::EstimateSelectivity(eq_oob.get(), srcs), 0.0005 + 1e-9);

  // --- (b) Cross-type coercion (`INT4` compared against `INT8` & `FLOAT8`) ---
  auto i4_eq_big_i8 =
      MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::EQ,
                      Value::MakeInt8(5000000000LL));
  EXPECT_DOUBLE_EQ(CostModel::EstimateSelectivity(i4_eq_big_i8.get(), srcs),
                   0.0);

  auto i4_eq_frac = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::EQ,
                                    Value::MakeFloat8(3.5));
  EXPECT_DOUBLE_EQ(CostModel::EstimateSelectivity(i4_eq_frac.get(), srcs), 0.0);

  // `c_i4 < 3.5` coerces losslessly to `c_i4 <= 3`, which captures both MCVs
  // `1` (0.80) and `2` (0.10) = 0.90!
  auto i4_lt_frac = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::LT,
                                    Value::MakeFloat8(3.5));
  EXPECT_NEAR(CostModel::EstimateSelectivity(i4_lt_frac.get(), srcs), 0.90,
              1e-9);

  // Exact 128-bit `INT8` vs `NUMERIC(20,0)` coercion MUST NOT round `INT64_MAX`
  // through 53-bit `double`, and `NUMERIC(5,2)` overflow/fractional inequalities
  // MUST coerce cleanly rather than falling back to 0.30.
  {
    ColumnStats i8_cs;
    i8_cs.col_id = 0;
    i8_cs.ndv = 10;
    i8_cs.min_val = Value::MakeInt8(0);
    i8_cs.max_val = Value::MakeInt8(std::numeric_limits<int64_t>::max());
    i8_cs.mcv = {{Value::MakeInt8(std::numeric_limits<int64_t>::max()), 0.40}};
    std::vector<ColumnStatSource> i8_srcs = {ColumnStatSource{
        LogicalType{TypeId::INT8}, ts_ptr,
        std::make_shared<const ColumnStats>(i8_cs), std::nullopt}};
    auto i8_eq_max_num = MakeColConstCmp(
        0, LogicalType{TypeId::INT8}, BinaryOp::EQ,
        Value::MakeNumeric(
            static_cast<Int128>(std::numeric_limits<int64_t>::max()), 20, 0));
    EXPECT_NEAR(CostModel::EstimateSelectivity(i8_eq_max_num.get(), i8_srcs),
                0.40, 1e-9);

    ColumnStats num_cs;
    num_cs.col_id = 0;
    num_cs.ndv = 100;
    num_cs.min_val = Value::MakeNumeric(0, 5, 2);
    num_cs.max_val = Value::MakeNumeric(10000, 5, 2);  // 100.00
    num_cs.histogram_bounds = {Value::MakeNumeric(0, 5, 2),
                               Value::MakeNumeric(5000, 5, 2),
                               Value::MakeNumeric(10000, 5, 2)};
    std::vector<ColumnStatSource> num_srcs = {ColumnStatSource{
        LogicalType::Numeric(5, 2), ts_ptr,
        std::make_shared<const ColumnStats>(num_cs), std::nullopt}};
    auto num_lt_huge = MakeColConstCmp(
        0, LogicalType::Numeric(5, 2), BinaryOp::LT,
        Value::MakeNumeric(100000000LL, 12, 2));  // 1000000.00 > NUMERIC(5,2)
    EXPECT_DOUBLE_EQ(
        CostModel::EstimateSelectivity(num_lt_huge.get(), num_srcs), 1.0);
    auto num_lt_frac = MakeColConstCmp(
        0, LogicalType::Numeric(5, 2), BinaryOp::LT,
        Value::MakeNumeric(50005, 10, 3));  // 50.005 -> <= 50.00 -> ~0.50
    EXPECT_NEAR(CostModel::EstimateSelectivity(num_lt_frac.get(), num_srcs),
                0.50, 0.02);
  }

  // --- (c) Strictly monotonic HistCdf over plateau `[10, 20, 20, 30]` ---
  // Sweep `c_i4 <= v` and `c_i4 < v` across the plateau and confirm monotonic
  // non-decreasing selectivity with no NaN/Inf and non-zero endpoint floor.
  double prev_sel = 0.0;
  for (int v : {9, 10, 15, 20, 25, 30, 31}) {
    auto lt_expr = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::LT,
                                   Value::MakeInt4(v));
    auto lte_expr = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::LTE,
                                    Value::MakeInt4(v));
    const double sel_lt = CostModel::EstimateSelectivity(lt_expr.get(), srcs);
    const double sel_lte = CostModel::EstimateSelectivity(lte_expr.get(), srcs);
    EXPECT_TRUE(std::isfinite(sel_lt));
    EXPECT_TRUE(std::isfinite(sel_lte));
    EXPECT_GE(sel_lt + 1e-12, prev_sel) << "v=" << v;
    EXPECT_GE(sel_lte + 1e-12, sel_lt) << "v=" << v;
    prev_sel = sel_lte;
  }

  // Closed-endpoint floor: `c_i4 >= 30` (touches `histogram_bounds.back()`)
  // MUST remain strictly positive rather than degenerating to 0.0.
  auto gte_max_bound = MakeColConstCmp(0, LogicalType{TypeId::INT4},
                                       BinaryOp::GTE, Value::MakeInt4(30));
  EXPECT_GT(CostModel::EstimateSelectivity(gte_max_bound.get(), srcs), 0.0);

  // TEXT common-prefix 8-byte interpolation: `pfx-1000..pfx-1250` should be
  // roughly half of `pfx-1000..pfx-1500` (~0.25 vs ~0.50).
  auto txt_lo = MakeColConstCmp(1, LogicalType{TypeId::TEXT}, BinaryOp::GTE,
                                Value::MakeText("pfx-1000"));
  auto txt_hi_q = MakeColConstCmp(1, LogicalType{TypeId::TEXT}, BinaryOp::LT,
                                  Value::MakeText("pfx-1250"));
  auto txt_hi_h = MakeColConstCmp(1, LogicalType{TypeId::TEXT}, BinaryOp::LT,
                                  Value::MakeText("pfx-1500"));
  const double sel_q = CostModel::EstimateAndConjunctsSelectivity(
      {txt_lo.get(), txt_hi_q.get()}, srcs);
  const double sel_h = CostModel::EstimateAndConjunctsSelectivity(
      {txt_lo.get(), txt_hi_h.get()}, srcs);
  EXPECT_GT(sel_q, 0.15);
  EXPECT_LT(sel_q, 0.35);
  EXPECT_GT(sel_h, sel_q);

  // FLOAT8 `Inf` / `NaN` buckets MUST stay finite and bounded in `[0, 1]`.
  auto flt_lt = MakeColConstCmp(2, LogicalType{TypeId::FLOAT8}, BinaryOp::LT,
                                Value::MakeFloat8(10.0));
  const double flt_sel = CostModel::EstimateSelectivity(flt_lt.get(), srcs);
  EXPECT_TRUE(std::isfinite(flt_sel));
  EXPECT_GE(flt_sel, 0.0);
  EXPECT_LE(flt_sel, 1.0);

  // --- (d) PG `eqjoinsel` & `pinned_constant` short-circuit ---
  std::vector<ColumnStatSource> join_srcs(2);
  join_srcs[0] = srcs[0];
  join_srcs[1] = srcs[0];
  auto eq_join = std::make_unique<BoundBinaryExpr>(
      BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
      MakeColRef(0, LogicalType{TypeId::INT4}, "a", 1),
      MakeColRef(1, LogicalType{TypeId::INT4}, "b", 2));

  // Two tables both skewed 80% on value 1 -> `eqjoinsel` >= 0.80 * 0.80 = 0.64
  // (far above naive `1 / ndv = 0.0098`).
  const CostEstimate skewed_join = CostModel::EstimateJoinStep(
      JoinType::INNER, CostEstimate{1000.0, 1000.0, 0.0},
      CostEstimate{1000.0, 1000.0, 0.0}, eq_join.get(), join_srcs,
      /*is_hash_join=*/true);
  EXPECT_GT(skewed_join.rows, 640000.0);

  // When both sides are pinned to the same constant `42`, join selectivity is
  // `1.0` (no selectivity double-squaring!).
  join_srcs[0].pinned_constant = Value::MakeInt4(42);
  join_srcs[1].pinned_constant = Value::MakeInt4(42);
  const CostEstimate pinned_match = CostModel::EstimateJoinStep(
      JoinType::INNER, CostEstimate{5.0, 10.0, 0.0},
      CostEstimate{4.0, 10.0, 0.0}, eq_join.get(), join_srcs,
      /*is_hash_join=*/true);
  EXPECT_NEAR(pinned_match.rows, 20.0, 1e-6);

  // When pinned to distinct constants `42` vs `99`, join output rows == 0.
  join_srcs[1].pinned_constant = Value::MakeInt4(99);
  const CostEstimate pinned_mismatch = CostModel::EstimateJoinStep(
      JoinType::INNER, CostEstimate{5.0, 10.0, 0.0},
      CostEstimate{4.0, 10.0, 0.0}, eq_join.get(), join_srcs,
      /*is_hash_join=*/true);
  EXPECT_DOUBLE_EQ(pinned_mismatch.rows, 0.0);

  // --- (e) `startup_cost` + `Limit` early-stop discounting ---
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 1;
  tbl->schema_name = "public";
  tbl->table_name = "t";
  tbl->columns = {ColumnDef{0, "id", LogicalType{TypeId::INT4}, false}};
  tbl->pk_col_indices = {0};

  auto seq_get = std::make_unique<LogicalGet>(
      tbl, std::vector<uint32_t>{0},
      std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}}}, 1);
  auto lim_over_seq = std::make_unique<LogicalLimit>(
      std::make_unique<BoundConstantExpr>(Value::MakeInt8(10)), nullptr,
      std::move(seq_get));
  const CostEstimate lim_seq_est =
      CostModel::EstimateLogicalPlan(*lim_over_seq, CatalogView{});
  // Default 1000-row streaming `SeqScan` with `LIMIT 10` pays only ~1% of scan.
  EXPECT_NEAR(lim_seq_est.rows, 10.0, 1e-6);
  EXPECT_LT(lim_seq_est.cost, 50.0);

  // Blocking `Sort` beneath `LIMIT 10` is priced as a bounded `TopN` heap
  // (parity with `PhysicalTopNNode`): it retains 100% blocking startup cost
  // (`startup_cost == cost`), stays cheaper than a full `Sort`, and remains
  // far more expensive than streaming `LIMIT 10` over `SeqScan`.
  auto seq_get2 = std::make_unique<LogicalGet>(
      tbl, std::vector<uint32_t>{0},
      std::vector<ColumnSchema>{{"id", LogicalType{TypeId::INT4}}}, 1);
  std::vector<BoundOrderByItem> keys;
  keys.push_back(BoundOrderByItem{
      MakeColRef(0, LogicalType{TypeId::INT4}, "id", 1), true, false});
  auto sort_node =
      std::make_unique<LogicalSort>(std::move(keys), std::move(seq_get2));
  const CostEstimate sort_est =
      CostModel::EstimateLogicalPlan(*sort_node, CatalogView{});
  auto lim_over_sort = std::make_unique<LogicalLimit>(
      std::make_unique<BoundConstantExpr>(Value::MakeInt8(10)), nullptr,
      std::move(sort_node));
  const CostEstimate lim_sort_est =
      CostModel::EstimateLogicalPlan(*lim_over_sort, CatalogView{});
  EXPECT_NEAR(lim_sort_est.startup_cost, lim_sort_est.cost, 1e-6);
  EXPECT_LT(lim_sort_est.cost, sort_est.cost);
  EXPECT_GT(lim_sort_est.cost, lim_seq_est.cost * 10.0);
}

TEST(StatsCostUnitTest, MinMaxOnlyRangeSelectivityUnifiedAcrossTypes) {
  auto range_sel = [&](const ColumnStats& cs, LogicalType type,
                       const std::optional<Value>& low, bool low_inc,
                       const std::optional<Value>& high, bool high_inc) {
    ColumnStatSource src;
    src.col_type = type;
    auto ts = std::make_shared<TableStats>();
    ts->row_count = 1000;
    src.table_stats = ts;
    src.col_stats = std::make_shared<const ColumnStats>(cs);
    std::vector<ColumnStatSource> srcs{src};

    std::vector<std::unique_ptr<BoundExpr>> conjs;
    if (low.has_value()) {
      conjs.push_back(std::make_unique<BoundBinaryExpr>(
          low_inc ? BinaryOp::GTE : BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
          MakeColRef(0, type, "c", 1),
          std::make_unique<BoundConstantExpr>(*low)));
    }
    if (high.has_value()) {
      conjs.push_back(std::make_unique<BoundBinaryExpr>(
          high_inc ? BinaryOp::LTE : BinaryOp::LT, LogicalType{TypeId::BOOLEAN},
          MakeColRef(0, type, "c", 1),
          std::make_unique<BoundConstantExpr>(*high)));
    }
    auto pred = (conjs.size() == 1) ? std::move(conjs[0])
                                    : std::make_unique<BoundBoolExpr>(
                                          BoolOp::AND, std::move(conjs));
    return CostModel::EstimateSelectivity(pred.get(), srcs);
  };

  // 1. TEXT min/max-only stats (empty histogram): previously fell back to flat
  //    0.3; unified 2-bound HistCdf interpolates smoothly across `[aaa, zzz]`.
  {
    ColumnStats cs;
    cs.col_id = 0;
    cs.null_frac = 0.0;
    cs.ndv = 100;
    cs.min_val = Value::MakeText("aaa");
    cs.max_val = Value::MakeText("zzz");

    const double sel_low =
        range_sel(cs, LogicalType{TypeId::TEXT}, std::nullopt, false,
                  Value::MakeText("ccc"), true);
    const double sel_mid =
        range_sel(cs, LogicalType{TypeId::TEXT}, std::nullopt, false,
                  Value::MakeText("nnn"), true);
    const double sel_out =
        range_sel(cs, LogicalType{TypeId::TEXT}, Value::MakeText("zzzz"), true,
                  std::nullopt, false);
    EXPECT_GT(sel_low, 0.0);
    EXPECT_LT(sel_low, sel_mid);
    EXPECT_LT(sel_mid, 1.0);
    // Unchanged table (`live_row_delta <= 0`) preserves a tiny non-zero floor
    // for strictly out-of-bounds ranges rather than collapsing to 0.0.
    EXPECT_GT(sel_out, 0.0);
    EXPECT_LE(sel_out, 0.001 + 1e-12);
  }

  // 2. BYTEA, UUID, JSONB, INT8, DATE min/max-only stats all interpolate cleanly.
  {
    ColumnStats b_cs;
    b_cs.ndv = 50;
    b_cs.min_val = Value::MakeBytea(std::string("\x01\x00", 2));
    b_cs.max_val = Value::MakeBytea(std::string("\x05\x00", 2));
    const double b_sel =
        range_sel(b_cs, LogicalType{TypeId::BYTEA},
                  Value::MakeBytea(std::string("\x02\x00", 2)), true,
                  Value::MakeBytea(std::string("\x04\x00", 2)), true);
    EXPECT_NEAR(b_sel, 0.5, 0.05);

    PgUuid u_lo{}, u_mid{}, u_hi{};
    u_lo.bytes[0] = 0x10;
    u_mid.bytes[0] = 0x50;
    u_hi.bytes[0] = 0x90;
    ColumnStats u_cs;
    u_cs.ndv = 100;
    u_cs.min_val = Value::MakeUuid(u_lo);
    u_cs.max_val = Value::MakeUuid(u_hi);
    const double u_sel =
        range_sel(u_cs, LogicalType{TypeId::UUID}, std::nullopt, false,
                  Value::MakeUuid(u_mid), true);
    EXPECT_NEAR(u_sel, 0.5, 0.05);

    ColumnStats j_cs;
    j_cs.ndv = 20;
    j_cs.min_val = Value::ParseFromText(TypeId::JSONB, "{\"a\": 1}").value();
    j_cs.max_val = Value::ParseFromText(TypeId::JSONB, "{\"z\": 9}").value();
    const double j_out =
        range_sel(j_cs, LogicalType{TypeId::JSONB},
                  Value::ParseFromText(TypeId::JSONB, "{\"zz\": 99}").value(),
                  true, std::nullopt, false);
    EXPECT_GT(j_out, 0.0);
    EXPECT_LE(j_out, 0.001 + 1e-12);

    ColumnStats i8_cs;
    i8_cs.ndv = 1000;
    i8_cs.min_val = Value::MakeInt8(0);
    i8_cs.max_val = Value::MakeInt8(1000);
    EXPECT_NEAR(
        range_sel(i8_cs, LogicalType{TypeId::INT8}, Value::MakeInt8(250), true,
                  Value::MakeInt8(750), true),
        0.5, 0.02);

    ColumnStats d_cs;
    d_cs.ndv = 100;
    d_cs.min_val = Value::MakeDate(100);
    d_cs.max_val = Value::MakeDate(200);
    EXPECT_NEAR(range_sel(d_cs, LogicalType{TypeId::DATE}, Value::MakeDate(100),
                          true, Value::MakeDate(125), true),
                0.25, 0.02);
  }

  // 3. Degenerate `min == max`, inverted `min > max`, and missing `min`/`max`.
  {
    ColumnStats single_cs;
    single_cs.ndv = 1;
    single_cs.null_frac = 0.2;
    single_cs.min_val = Value::MakeInt4(42);
    single_cs.max_val = Value::MakeInt4(42);
    EXPECT_NEAR(range_sel(single_cs, LogicalType{TypeId::INT4},
                          Value::MakeInt4(42), true, std::nullopt, false),
                0.8, 1e-6);
    const double single_oob =
        range_sel(single_cs, LogicalType{TypeId::INT4}, Value::MakeInt4(42),
                  false, std::nullopt, false);
    EXPECT_GT(single_oob, 0.0);
    EXPECT_LE(single_oob, 0.001 + 1e-12);

    // Inverted manual stats (`min > max`) fall back cleanly without crashing.
    ColumnStats inv_cs;
    inv_cs.ndv = 10;
    inv_cs.min_val = Value::MakeInt4(100);
    inv_cs.max_val = Value::MakeInt4(10);
    EXPECT_NEAR(range_sel(inv_cs, LogicalType{TypeId::INT4},
                          Value::MakeInt4(20), true, Value::MakeInt4(50), true),
                0.09, 1e-6);

    // Missing `min_val`/`max_val` keeps 0.3 (one-sided) / 0.09 (two-sided).
    ColumnStats empty_cs;
    empty_cs.ndv = 10;
    EXPECT_NEAR(range_sel(empty_cs, LogicalType{TypeId::INT4},
                          Value::MakeInt4(20), true, std::nullopt, false),
                0.3, 1e-6);
    EXPECT_NEAR(range_sel(empty_cs, LogicalType{TypeId::INT4},
                          Value::MakeInt4(20), true, Value::MakeInt4(50), true),
                0.09, 1e-6);
  }
}

TEST(StatsCostUnitTest, StorageAccessPathParityColumnarScalingAndExplain) {
  const CostParameters params = kDefaultCostParameters;

  // 1. Verify bit-identical `EstimateAccessPathCost` parity with legacy
  //    `EstimateSeqScanCost` and `EstimateIndexScanCost` for all `ROW_ROCKSDB`
  //    access kinds across sequential and parallel worker counts.
  for (uint32_t workers : {1u, 4u}) {
    const double rows = 50000.0;
    const double tbl_w = 200.0;
    const double idx_w = 40.0;

    StorageAccessPath seq_path;
    seq_path.format = StorageFormat::ROW_ROCKSDB;
    seq_path.kind = AccessPathKind::ROW_SEQ_SCAN;
    seq_path.estimated_scan_rows = rows;
    seq_path.table_row_width_bytes = tbl_w;
    seq_path.access_width_bytes = tbl_w;
    EXPECT_DOUBLE_EQ(
        CostModel::EstimateAccessPathCost(seq_path, params, workers).cost,
        CostModel::EstimateSeqScanCost(rows, params, tbl_w, workers));

    StorageAccessPath pk_pt;
    pk_pt.kind = AccessPathKind::PK_POINT_GET;
    pk_pt.estimated_scan_rows = 3.0;
    pk_pt.range_count = 3;
    pk_pt.table_row_width_bytes = tbl_w;
    pk_pt.access_width_bytes = tbl_w;
    EXPECT_DOUBLE_EQ(
        CostModel::EstimateAccessPathCost(pk_pt, params, workers).cost,
        CostModel::EstimateIndexScanCost(3.0, true, 3, params,
                                         /*is_pk_point_get=*/true, tbl_w, idx_w,
                                         /*is_pk_range=*/false, workers));

    StorageAccessPath pk_rng;
    pk_rng.kind = AccessPathKind::PK_RANGE_SCAN;
    pk_rng.estimated_scan_rows = rows;
    pk_rng.range_count = 2;
    pk_rng.table_row_width_bytes = tbl_w;
    pk_rng.access_width_bytes = tbl_w;
    EXPECT_DOUBLE_EQ(
        CostModel::EstimateAccessPathCost(pk_rng, params, workers).cost,
        CostModel::EstimateIndexScanCost(rows, true, 2, params,
                                         /*is_pk_point_get=*/false, tbl_w,
                                         idx_w, /*is_pk_range=*/true, workers));

    StorageAccessPath sec_cov;
    sec_cov.kind = AccessPathKind::SECONDARY_INDEX_COVERING;
    sec_cov.estimated_scan_rows = rows;
    sec_cov.range_count = 2;
    sec_cov.table_row_width_bytes = tbl_w;
    sec_cov.access_width_bytes = idx_w;
    EXPECT_DOUBLE_EQ(
        CostModel::EstimateAccessPathCost(sec_cov, params, workers).cost,
        CostModel::EstimateIndexScanCost(rows, true, 2, params,
                                         /*is_pk_point_get=*/false, tbl_w,
                                         idx_w, /*is_pk_range=*/false,
                                         workers));

    StorageAccessPath sec_lkp;
    sec_lkp.kind = AccessPathKind::SECONDARY_INDEX_LOOKUP;
    sec_lkp.estimated_scan_rows = rows;
    sec_lkp.range_count = 2;
    sec_lkp.table_row_width_bytes = tbl_w;
    sec_lkp.access_width_bytes = idx_w;
    EXPECT_DOUBLE_EQ(
        CostModel::EstimateAccessPathCost(sec_lkp, params, workers).cost,
        CostModel::EstimateIndexScanCost(rows, false, 2, params,
                                         /*is_pk_point_get=*/false, tbl_w,
                                         idx_w, /*is_pk_range=*/false,
                                         workers));
  }

  // 2. Verify `COLUMNAR_PAX` projected-column linear width scaling (including
  //    narrow `< 64B` tables with zero `WidthFactor` cliff), `zone_map_skip_ratio`,
  //    and row-store comparison.
  auto make_ten_col_table = [](bool with_ready_replica) {
    auto tbl = std::make_shared<TableCatalogEntry>();
    tbl->table_id = 77;
    tbl->schema_name = "public";
    tbl->table_name = "fact";
    tbl->schema_version = 1;
    if (with_ready_replica) {
      tbl->columnar_mode = ColumnarStorageMode::REPLICA;
      tbl->columnar_options = ColumnarStorageOptions{};
      tbl->columnar_replica = ColumnarReplicaRuntime{
          .replica_id = 1,
          .state = ColumnarReplicaState::READY,
      };
    }
    for (uint32_t i = 0; i < 10; ++i) {
      tbl->columns.push_back(ColumnDef{i, "c" + std::to_string(i),
                                       LogicalType{TypeId::INT4}, false});
    }
    tbl->pk_col_indices = {0};
    return tbl;
  };

  auto row_tbl = make_ten_col_table(/*with_ready_replica=*/false);
  auto col_tbl = make_ten_col_table(/*with_ready_replica=*/true);

  // Empty projection floors at 4.0B; 1 INT4 col = 4.0B; 10 INT4 cols = 40.0B.
  EXPECT_DOUBLE_EQ(EstimateProjectedColumnsWidthBytes(*col_tbl, {}, nullptr),
                   4.0);
  EXPECT_DOUBLE_EQ(EstimateProjectedColumnsWidthBytes(*col_tbl, {0}, nullptr),
                   4.0);
  const std::vector<uint32_t> all_cols = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  EXPECT_DOUBLE_EQ(
      EstimateProjectedColumnsWidthBytes(*col_tbl, all_cols, nullptr), 40.0);

  const StorageAccessPath row_1col = CostModel::BuildSeqScanAccessPath(
      *row_tbl, {0}, 100000.0, nullptr, /*supports_parallel=*/true,
      /*zone_map_skip_ratio=*/0.0, StorageFormat::ROW_ROCKSDB);
  const StorageAccessPath col_1col = CostModel::BuildSeqScanAccessPath(
      *col_tbl, {0}, 100000.0, nullptr, /*supports_parallel=*/true,
      /*zone_map_skip_ratio=*/0.0, StorageFormat::COLUMNAR_PAX);
  const StorageAccessPath col_10col = CostModel::BuildSeqScanAccessPath(
      *col_tbl, all_cols, 100000.0, nullptr, /*supports_parallel=*/true,
      /*zone_map_skip_ratio=*/0.0, StorageFormat::COLUMNAR_PAX);
  const StorageAccessPath col_1col_zmap = CostModel::BuildSeqScanAccessPath(
      *col_tbl, {0}, 100000.0, nullptr, /*supports_parallel=*/true,
      /*zone_map_skip_ratio=*/0.75, StorageFormat::COLUMNAR_PAX);

  const double c_row = CostModel::EstimateAccessPathCost(row_1col, params).cost;
  const double c_col1 =
      CostModel::EstimateAccessPathCost(col_1col, params).cost;
  const double c_col10 =
      CostModel::EstimateAccessPathCost(col_10col, params).cost;
  const double c_col1_zmap =
      CostModel::EstimateAccessPathCost(col_1col_zmap, params).cost;

  EXPECT_LT(c_col1, c_col10);
  EXPECT_LT(c_col10, c_row);
  EXPECT_LT(c_col1_zmap, c_col1);

  // 3. Verify `EXPLAIN` renders `ColumnarScan on <table> [columnar_replica]`
  //    strictly when `scan_format == StorageFormat::COLUMNAR_PAX` (with and
  //    without `rf_probes`), leaving `ROW_ROCKSDB` `SeqScan` EXPLAIN 100%
  //    unchanged even when the table has a ready columnar replica.
  std::vector<ColumnSchema> scan_schema = {{"c0", LogicalType{TypeId::INT4}}};
  PhysicalSeqScanNode row_scan(row_tbl, {0}, scan_schema,
                               StorageFormat::ROW_ROCKSDB);
  PhysicalSeqScanNode col_row_scan(col_tbl, {0}, scan_schema,
                                   StorageFormat::ROW_ROCKSDB);
  PhysicalSeqScanNode col_scan(col_tbl, {0}, scan_schema,
                               StorageFormat::COLUMNAR_PAX);

  const std::string row_explain = FormatExplainTree(row_scan);
  const std::string col_row_explain = FormatExplainTree(col_row_scan);
  const std::string col_explain = FormatExplainTree(col_scan);
  EXPECT_EQ(row_explain.find("[columnar_replica]"), std::string::npos);
  EXPECT_EQ(col_row_explain.find("[columnar_replica]"), std::string::npos);
  EXPECT_NE(col_row_explain.find("SeqScan on fact (cols=[c0])"),
            std::string::npos)
      << col_row_explain;
  EXPECT_NE(
      col_explain.find("ColumnarScan on fact [columnar_replica] (cols=[c0])"),
      std::string::npos)
      << col_explain;

  RuntimeFilterProbeSpec rf;
  rf.filter_id = 1;
  rf.probe_col_idx = 0;
  rf.table_col_idx = 0;
  row_scan.rf_probes.push_back(rf);
  col_scan.rf_probes.push_back(rf);

  const std::string row_rf_explain = FormatExplainTree(row_scan);
  const std::string col_rf_explain = FormatExplainTree(col_scan);
  EXPECT_EQ(row_rf_explain.find("[columnar_replica]"), std::string::npos);
  EXPECT_NE(
      col_rf_explain.find("ColumnarScan on fact [columnar_replica] (cols=[c0], "
                          "rf=[rf#1(c0)])"),
      std::string::npos)
      << col_rf_explain;
}

TEST(StatsCostUnitTest, PreEncodedCachesParityAndOutOfBoundsLiveSelectivity) {
  // 1. Verify pre-encoded summary caches (`BuildEncodedCaches()`) produce
  //    bit-identical selectivity to uncached `ColumnStats` while keeping
  //    `operator==` independent of derived caches and accelerating
  //    `TableStats::FindColumnStats()`.
  TableStats raw_ts;
  raw_ts.table_id = 10;
  raw_ts.row_count = 1000;

  ColumnStats cs;
  cs.col_id = 7;
  cs.null_frac = 0.0;
  cs.ndv = 1000;
  cs.min_val = Value::MakeInt4(1);
  cs.max_val = Value::MakeInt4(1000);
  cs.histogram_bounds = {Value::MakeInt4(1), Value::MakeInt4(250),
                         Value::MakeInt4(500), Value::MakeInt4(750),
                         Value::MakeInt4(1000)};
  raw_ts.column_stats = {cs};

  TableStats cached_ts = raw_ts;
  cached_ts.BuildEncodedCaches();

  EXPECT_EQ(raw_ts, cached_ts);
  ASSERT_NE(cached_ts.FindColumnStats(7), nullptr);
  EXPECT_EQ(cached_ts.FindColumnStats(999), nullptr);
  ASSERT_EQ(cached_ts.column_stats[0].encoded_histogram_bounds.size(), 5u);
  ASSERT_TRUE(cached_ts.column_stats[0].encoded_min_key.has_value());
  ASSERT_TRUE(cached_ts.column_stats[0].encoded_max_key.has_value());

  auto cached_ptr = std::make_shared<const TableStats>(cached_ts);
  auto raw_ptr = std::make_shared<const TableStats>(raw_ts);

  auto eval_pred = [&](const ColumnStatSource& src, const BoundExpr* pred) {
    return CostModel::EstimateSelectivity(pred,
                                          std::vector<ColumnStatSource>{src});
  };

  ColumnStatSource raw_src;
  raw_src.col_type = LogicalType{TypeId::INT4};
  raw_src.table_stats = raw_ptr;
  raw_src.col_stats =
      std::shared_ptr<const ColumnStats>(raw_ptr, &raw_ptr->column_stats[0]);

  ColumnStatSource cached_src;
  cached_src.col_type = LogicalType{TypeId::INT4};
  cached_src.table_stats = cached_ptr;
  cached_src.col_stats = std::shared_ptr<const ColumnStats>(
      cached_ptr, &cached_ptr->column_stats[0]);

  auto in_bounds = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::LTE,
                                   Value::MakeInt4(375));
  EXPECT_DOUBLE_EQ(eval_pred(raw_src, in_bounds.get()),
                   eval_pred(cached_src, in_bounds.get()));

  // 2. Contradiction pruning (`x < 5 AND x > 10`) MUST still return exact 0.0
  //    regardless of live_row_delta or live PK watermarks.
  std::string enc_2000;
  KeyCodec::EncodeValueAsc(Value::MakeInt4(2000), &enc_2000);
  std::string enc_neg500;
  KeyCodec::EncodeValueAsc(Value::MakeInt4(-500), &enc_neg500);

  ColumnStatSource live_pk_src = cached_src;
  live_pk_src.live_row_delta = 1000;  // base=1000, eff=2000, delta_frac=0.5
  live_pk_src.live_max_pk_key = enc_2000;

  auto lt5 = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::LT,
                             Value::MakeInt4(5));
  auto gt10 = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::GT,
                              Value::MakeInt4(10));
  EXPECT_DOUBLE_EQ(
      CostModel::EstimateAndConjunctsSelectivity(
          {lt5.get(), gt10.get()}, std::vector<ColumnStatSource>{live_pk_src}),
      0.0);

  // 3. Leading-PK live upper bound interpolation: base `[1..1000]` + 1000 new
  //    rows up to `2000` (`delta_frac = 0.5`).
  auto gt1000 = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::GT,
                                Value::MakeInt4(1000));
  auto gt1500 = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::GT,
                                Value::MakeInt4(1500));
  auto gte1200 = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::GTE,
                                 Value::MakeInt4(1200));
  auto lte1600 = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::LTE,
                                 Value::MakeInt4(1600));
  auto gt800 = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::GT,
                               Value::MakeInt4(800));

  EXPECT_NEAR(eval_pred(live_pk_src, gt1000.get()), 0.50, 0.02);
  EXPECT_NEAR(eval_pred(live_pk_src, gt1500.get()), 0.25, 0.02);
  EXPECT_NEAR(CostModel::EstimateAndConjunctsSelectivity(
                  {gte1200.get(), lte1600.get()},
                  std::vector<ColumnStatSource>{live_pk_src}),
              0.20, 0.02);
  EXPECT_NEAR(eval_pred(live_pk_src, gt800.get()), 0.60, 0.02);

  // Symmetrical lower-bound live PK interpolation below `bounds.front()`.
  ColumnStatSource live_lo_pk_src = cached_src;
  live_lo_pk_src.live_row_delta = 1000;
  live_lo_pk_src.live_min_pk_key = enc_neg500;
  auto lt_neg250 = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::LT,
                                   Value::MakeInt4(-250));
  EXPECT_NEAR(eval_pred(live_lo_pk_src, lt_neg250.get()), 0.25, 0.03);

  // 4. Non-PK column with `live_row_delta > 0` (no live PK bound): open-ended
  //    `col > 1000` allocates ~`delta_frac * 0.5` = 0.25; bounded `[1200, 1600]`
  //    allocates ~`delta_frac * 0.25` = 0.125 (never collapsing to 0.0).
  ColumnStatSource live_nonpk_src = cached_src;
  live_nonpk_src.live_row_delta = 1000;
  EXPECT_NEAR(eval_pred(live_nonpk_src, gt1000.get()), 0.25, 0.02);
  EXPECT_NEAR(CostModel::EstimateAndConjunctsSelectivity(
                  {gte1200.get(), lte1600.get()},
                  std::vector<ColumnStatSource>{live_nonpk_src}),
              0.125, 0.02);

  // 5. Unchanged table (`live_row_delta <= 0`): strictly out-of-bounds range
  //    keeps tiny positive floor `min(0.001, 1 / max(100, base_rows))`.
  const double static_oob = eval_pred(cached_src, gt1000.get());
  EXPECT_GT(static_oob, 0.0);
  EXPECT_LE(static_oob, 0.001 + 1e-12);

  // 6. MCV-saturated column (`rem_mass == 0`) with post-`ANALYZE`
  //    `live_row_delta > 0`: querying strictly beyond MCV max allocates
  //    out-of-bounds tail selectivity rather than collapsing to 0.0.
  {
    auto mcv_ts = std::make_shared<TableStats>();
    mcv_ts->table_id = 11;
    mcv_ts->row_count = 100;
    ColumnStats mcv_cs;
    mcv_cs.col_id = 1;
    mcv_cs.null_frac = 0.0;
    mcv_cs.ndv = 3;
    mcv_cs.min_val = Value::MakeInt4(1);
    mcv_cs.max_val = Value::MakeInt4(3);
    mcv_cs.mcv = {{Value::MakeInt4(1), 0.4},
                  {Value::MakeInt4(2), 0.3},
                  {Value::MakeInt4(3), 0.3}};
    mcv_ts->column_stats = {mcv_cs};
    mcv_ts->BuildEncodedCaches();

    ColumnStatSource mcv_src;
    mcv_src.col_type = LogicalType{TypeId::INT4};
    mcv_src.table_stats = mcv_ts;
    mcv_src.col_stats =
        std::shared_ptr<const ColumnStats>(mcv_ts, &mcv_ts->column_stats[0]);
    mcv_src.live_row_delta = 100;  // base=100, eff=200, delta_frac=0.5

    auto gt3 = MakeColConstCmp(0, LogicalType{TypeId::INT4}, BinaryOp::GT,
                               Value::MakeInt4(3));
    EXPECT_NEAR(eval_pred(mcv_src, gt3.get()), 0.25, 0.02);
  }
}

TEST(StatsCostUnitTest,
     DualPathLogicalPhysicalCostingAndColumnarExplainTelemetry) {
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 42;
  tbl->table_name = "metrics";
  tbl->columnar_mode = ColumnarStorageMode::REPLICA;
  tbl->columnar_options = ColumnarStorageOptions{};
  tbl->columnar_replica = ColumnarReplicaRuntime{
      .replica_id = 7,
      .state = ColumnarReplicaState::READY,
  };
  for (uint32_t i = 0; i < 12; ++i) {
    tbl->columns.push_back(ColumnDef{
        i, "c" + std::to_string(i),
        (i < 2) ? LogicalType{TypeId::INT4} : LogicalType{TypeId::TEXT},
        false});
  }
  tbl->pk_col_indices = {0};

  // 1. `EstimateLogicalPlan(GET)` prices `min(ROW_ROCKSDB, COLUMNAR_PAX)` when
  //    `enable_columnar_scan == true`, and reverts to `ROW_ROCKSDB` when `off`.
  std::vector<uint32_t> proj = {0u};
  std::vector<ColumnSchema> sch = {{"c0", LogicalType{TypeId::INT4}}};
  LogicalGet get(tbl, proj, sch, /*table_index=*/1);

  OptimizerContext col_on_ctx;
  col_on_ctx.config.toggles.enable_columnar_scan = true;
  OptimizerContext col_off_ctx;
  col_off_ctx.config.toggles.enable_columnar_scan = false;

  const CostEstimate est_on = CostModel::EstimateLogicalPlan(get, col_on_ctx);
  const CostEstimate est_off = CostModel::EstimateLogicalPlan(get, col_off_ctx);
  EXPECT_LT(est_on.cost, est_off.cost);

  // 2. `EstimatePhysicalNode(SEQ_SCAN)` honors explicit `scan_format` and
  //    `estimated_zonemap_skip_ratio`.
  PhysicalSeqScanNode row_node(tbl, proj, sch, StorageFormat::ROW_ROCKSDB);
  PhysicalSeqScanNode col_node(tbl, proj, sch, StorageFormat::COLUMNAR_PAX);
  PhysicalSeqScanNode col_zm_node(tbl, proj, sch, StorageFormat::COLUMNAR_PAX);
  col_zm_node.estimated_zonemap_skip_ratio = 0.75;

  const double c_row =
      CostModel::EstimatePhysicalNode(row_node, col_on_ctx).cost;
  const double c_col =
      CostModel::EstimatePhysicalNode(col_node, col_on_ctx).cost;
  const double c_col_zm =
      CostModel::EstimatePhysicalNode(col_zm_node, col_on_ctx).cost;
  EXPECT_LT(c_col, c_row);
  EXPECT_LT(c_col_zm, c_col);

  // 3. `EXPLAIN (ANALYZE, BUFFERS)` columnar telemetry formatting (both normal
  //    PAX scan and transparent RowStore fallback).
  OperatorTelemetry tel;
  tel.plan_node = &col_node;
  tel.actual_rows = 250;
  tel.elapsed_ms = 1.25;
  tel.loops = 1;
  tel.row_groups_total = 4;
  tel.row_groups_pruned_zonemap = 2;
  tel.row_groups_pruned_rf = 1;
  tel.mini_blocks_skipped_late_mat = 5;
  tel.delta_rows_merged = 12;
  tel.pax_bytes_read = 8192;
  tel.fell_back_to_row_store = false;

  std::vector<OperatorTelemetry> stats = {tel};
  const std::string ex_col =
      FormatExplainTree(col_node, &stats, /*total_elapsed_ms=*/1.5,
                        /*show_buffers=*/true);
  EXPECT_NE(ex_col.find("ColumnarScan on metrics [columnar_replica]"),
            std::string::npos)
      << ex_col;
  EXPECT_NE(ex_col.find("row_groups=4/2/1"), std::string::npos) << ex_col;
  EXPECT_NE(ex_col.find("mini_blocks_skipped=5"), std::string::npos) << ex_col;
  EXPECT_NE(ex_col.find("pax_bytes=8192"), std::string::npos) << ex_col;
  EXPECT_NE(ex_col.find("delta_rows=12"), std::string::npos) << ex_col;
  EXPECT_EQ(ex_col.find("fallback=row_store"), std::string::npos) << ex_col;

  stats[0].fell_back_to_row_store = true;
  const std::string ex_fb =
      FormatExplainTree(col_node, &stats, /*total_elapsed_ms=*/1.5,
                        /*show_buffers=*/true);
  EXPECT_NE(ex_fb.find("fallback=row_store"), std::string::npos) << ex_fb;
}

}  // namespace
}  // namespace rocksql
