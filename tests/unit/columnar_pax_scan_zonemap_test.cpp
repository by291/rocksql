// =============================================================================
// tests/unit/columnar_pax_scan_zonemap_test.cpp — PAX ZoneMap Pruning, Late
//                                                 Materialization & Spatial ZM
// =============================================================================
//
// Verifies exact ZoneMap pruning across all 10 `ScanPredOp`s and runtime
// filters, mini-block late materialization, `EvalPushedPredicateOnVector`,
// two-level spatial ZoneMaps, and protobuf footer validation.
//
// Sibling suites: `columnar_pax_test.cpp` and
// `columnar_pax_codec_integrity_test.cpp`.
// =============================================================================

#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "columnar/pax_codec.hpp"
#include "columnar/pax_format.hpp"
#include "columnar/pax_segment_reader.hpp"
#include "columnar/pax_segment_writer.hpp"
#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/key_codec.hpp"
#include "storage/scan_predicate.hpp"
#include "tests/unit/columnar_pax_test_helpers.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

using test_helpers::MakeJsonbValue;
using test_helpers::MakePred;
using test_helpers::TempDirGuard;

// =============================================================================
// 3. Exact ZoneMap Pruning Across All 10 ScanPredOps, RuntimeFilters & Edge Cases
// =============================================================================

TEST(ColumnarPaxTest, ZoneMapPruningAllOpsNullsWideValuesAndRuntimeFilters) {
  TempDirGuard tmp("pax_zonemap");
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 20;
  tbl->storage_id = 20;
  tbl->schema_name = "public";
  tbl->table_name = "zm_tbl";
  tbl->columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "val", LogicalType{TypeId::INT4}, true},
      ColumnDef{2, "const_col", LogicalType{TypeId::INT4}, true},
      ColumnDef{3, "all_null", LogicalType{TypeId::INT4}, true},
      ColumnDef{4, "wide_text", LogicalType{TypeId::TEXT}, true},
  };
  tbl->pk_col_indices = {0};

  // RowGroup 0: id in [10, 19], val in [100, 109] (with 1 NULL at row 0),
  //             const_col == 77 (all non-NULL), all_null == NULL,
  //             wide_text has a 200-byte string (> 128B cap -> has_zone_map=false).
  // RowGroup 1: id in [20, 29], val in [200, 209] (0 NULLs),
  //             const_col == 88 (with NULLs), all_null == NULL,
  //             wide_text has short strings (<= 128B -> has_zone_map=true).
  const std::string path = tmp.File("zm.pax");
  PaxWriterOptions opts;
  opts.row_group_target_rows = 10;
  opts.mini_block_rows = 10;

  {
    PaxSegmentWriter writer(tbl, 1, path, opts);
    ASSERT_TRUE(writer.Open().ok());

    for (int32_t i = 0; i < 10; ++i) {
      std::string pk;
      KeyCodec::EncodeValueAsc(Value::MakeInt4(10 + i), &pk);
      std::vector<Value> row = {
          Value::MakeInt4(10 + i),
          (i == 0) ? Value::Null(TypeId::INT4) : Value::MakeInt4(100 + i),
          Value::MakeInt4(77),
          Value::Null(TypeId::INT4),
          Value::MakeText(i == 5 ? std::string(200, 'x') : "short"),
      };
      ASSERT_TRUE(writer.AppendRow(pk, 1, row).ok());
    }

    for (int32_t i = 0; i < 10; ++i) {
      std::string pk;
      KeyCodec::EncodeValueAsc(Value::MakeInt4(20 + i), &pk);
      std::vector<Value> row = {
          Value::MakeInt4(20 + i),
          Value::MakeInt4(200 + i),
          (i % 2 == 0) ? Value::Null(TypeId::INT4) : Value::MakeInt4(88),
          Value::Null(TypeId::INT4),
          Value::MakeText("short_" + std::to_string(i)),
      };
      ASSERT_TRUE(writer.AppendRow(pk, 2, row).ok());
    }

    ASSERT_TRUE(writer.Finish().ok());
  }

  auto reader = PaxSegmentReader::Open(path).value();
  ASSERT_EQ(reader->RowGroupCount(), 2u);

  const LogicalType i4{TypeId::INT4};
  const LogicalType txt{TypeId::TEXT};

  // Verify metadata invariants for all-NULL and >128B wide column.
  const ColumnZoneMap& rg0_all_null = reader->FindColumn(0, 3)->zone_map;
  EXPECT_FALSE(rg0_all_null.has_zone_map);
  EXPECT_FALSE(rg0_all_null.has_non_null);
  EXPECT_EQ(rg0_all_null.null_count, 10u);
  EXPECT_EQ(reader->FindColumn(0, 3)->mini_blocks[0].compressed_size, 0u);

  const ColumnZoneMap& rg0_wide = reader->FindColumn(0, 4)->zone_map;
  EXPECT_FALSE(rg0_wide.has_zone_map);
  EXPECT_TRUE(rg0_wide.has_non_null);
  EXPECT_TRUE(rg0_wide.min_encoded_key.empty());

  const ColumnZoneMap& rg1_wide = reader->FindColumn(1, 4)->zone_map;
  EXPECT_TRUE(rg1_wide.has_zone_map);
  EXPECT_TRUE(rg1_wide.has_non_null);

  // EQ
  {
    auto p = MakePred(1, 1, i4, ScanPredOp::EQ, Value::MakeInt4(105));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p, 1}), ZoneMapPruneResult::KEEP);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
  }

  // NE: prunes ONLY when min == max == lo (even if nulls exist, since NULL != x
  // is falsy), and MUST NOT prune when min != max!
  {
    auto p77 = MakePred(2, 2, i4, ScanPredOp::NE, Value::MakeInt4(77));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p77, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p77, 1}), ZoneMapPruneResult::KEEP);

    auto p88 = MakePred(2, 2, i4, ScanPredOp::NE, Value::MakeInt4(88));
    // RG1 has NULLs and 88s; every row fails `const_col != 88` -> prunes!
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p88, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);

    auto p_range = MakePred(0, 0, i4, ScanPredOp::NE, Value::MakeInt4(10));
    // RG0 has id in [10, 19]: min == 10 != max == 19 -> MUST NOT prune!
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_range, 1}),
              ZoneMapPruneResult::KEEP);
  }

  // LT / LE / GT / GE
  {
    auto p_lt = MakePred(0, 0, i4, ScanPredOp::LT, Value::MakeInt4(20));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_lt, 1}),
              ZoneMapPruneResult::KEEP);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_lt, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);

    auto p_le = MakePred(0, 0, i4, ScanPredOp::LE, Value::MakeInt4(19));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_le, 1}),
              ZoneMapPruneResult::KEEP);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_le, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);

    auto p_gt = MakePred(0, 0, i4, ScanPredOp::GT, Value::MakeInt4(19));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_gt, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_gt, 1}),
              ZoneMapPruneResult::KEEP);

    auto p_ge = MakePred(0, 0, i4, ScanPredOp::GE, Value::MakeInt4(20));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_ge, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_ge, 1}),
              ZoneMapPruneResult::KEEP);
  }

  // BETWEEN (normal & inverted)
  {
    auto p_btw = MakePred(1, 1, i4, ScanPredOp::BETWEEN, Value::MakeInt4(150),
                          Value::MakeInt4(199));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_btw, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_btw, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);

    auto p_hit = MakePred(1, 1, i4, ScanPredOp::BETWEEN, Value::MakeInt4(109),
                          Value::MakeInt4(150));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_hit, 1}),
              ZoneMapPruneResult::KEEP);

    auto p_inv = MakePred(1, 1, i4, ScanPredOp::BETWEEN, Value::MakeInt4(205),
                          Value::MakeInt4(201));
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_inv, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
  }

  // IN_LIST
  {
    auto p_in = MakePred(
        0, 0, i4, ScanPredOp::IN_LIST, Value::Null(), Value::Null(),
        {Value::MakeInt4(5), Value::Null(TypeId::INT4), Value::MakeInt4(25)});
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_in, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_in, 1}),
              ZoneMapPruneResult::KEEP);
  }

  // IS_NULL & IS_NOT_NULL
  {
    // `val`: RG0 has 1 NULL, RG1 has 0 NULLs.
    auto p_is_null = MakePred(1, 1, i4, ScanPredOp::IS_NULL);
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_is_null, 1}),
              ZoneMapPruneResult::KEEP);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_is_null, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);

    // `all_null`: IS_NULL MUST NEVER prune an all-NULL RowGroup!
    auto p_all_null_is_null = MakePred(3, 3, i4, ScanPredOp::IS_NULL);
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_all_null_is_null, 1}),
              ZoneMapPruneResult::KEEP);

    // `all_null`: IS_NOT_NULL and EQ MUST prune an all-NULL RowGroup!
    auto p_all_null_not_null = MakePred(3, 3, i4, ScanPredOp::IS_NOT_NULL);
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_all_null_not_null, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);

    auto p_all_null_eq = MakePred(3, 3, i4, ScanPredOp::EQ, Value::MakeInt4(1));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_all_null_eq, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
  }

  // Wide column (`> 128 B` -> `has_zone_map == false`): NEVER falsely prunes!
  {
    auto p_wide =
        MakePred(4, 4, txt, ScanPredOp::EQ, Value::MakeText("zzzz_not_there"));
    EXPECT_EQ(reader->CanPruneRowGroup(0, {&p_wide, 1}),
              ZoneMapPruneResult::KEEP);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {&p_wide, 1}),
              ZoneMapPruneResult::PRUNED_BY_PREDICATE);
  }

  // PushedRuntimeFilter pruning (`always_false`, min/max bounds, all-NULL).
  {
    PushedRuntimeFilter rf_false;
    rf_false.always_false = true;
    EXPECT_EQ(reader->CanPruneRowGroup(0, {}, {&rf_false, 1}),
              ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER);

    PushedRuntimeFilter rf_range;
    rf_range.col_idx = 0;
    rf_range.col_id = 0;
    std::string min_k;
    std::string max_k;
    KeyCodec::EncodeValueAsc(Value::MakeInt4(21), &min_k);
    KeyCodec::EncodeValueAsc(Value::MakeInt4(25), &max_k);
    rf_range.encoded_min_key = min_k;
    rf_range.encoded_max_key = max_k;

    EXPECT_EQ(reader->CanPruneRowGroup(0, {}, {&rf_range, 1}),
              ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER);
    EXPECT_EQ(reader->CanPruneRowGroup(1, {}, {&rf_range, 1}),
              ZoneMapPruneResult::KEEP);
  }

  // Strict NUMERIC scale mismatch check & NULL non-encoding guard.
  {
    PushedColumnPredicate bad;
    bad.col_idx = 0;
    bad.col_id = 0;
    bad.op = ScanPredOp::EQ;
    bad.literal = Value::MakeNumeric(1234, 10, 3);
    const Status st =
        PopulatePushedPredicateEncodings(LogicalType::Numeric(10, 2), &bad);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::DATATYPE_MISMATCH);

    PushedColumnPredicate null_pred;
    null_pred.col_idx = 0;
    null_pred.col_id = 0;
    null_pred.op = ScanPredOp::EQ;
    null_pred.literal = Value::Null(TypeId::INT4);
    ASSERT_TRUE(
        PopulatePushedPredicateEncodings(LogicalType{TypeId::INT4}, &null_pred)
            .ok());
    EXPECT_TRUE(null_pred.encoded_lo.empty());
  }
}

// =============================================================================
// 4. Mini-Block Late Materialization & `EvalPushedPredicateOnVector`
// =============================================================================

TEST(ColumnarPaxTest, MiniBlockLateMaterializationSkipsWidePayloadBytes) {
  TempDirGuard tmp("pax_late_mat");
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 30;
  tbl->storage_id = 30;
  tbl->schema_name = "public";
  tbl->table_name = "wide_tbl";
  tbl->columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "filter_col", LogicalType{TypeId::INT4}, true},
      ColumnDef{2, "wide_payload", LogicalType{TypeId::TEXT}, true},
  };
  tbl->pk_col_indices = {0};

  // 1 RowGroup of 192 rows split into 3 Mini-Blocks of 64 rows:
  //   MB 0 (rows   0..63): filter_col in [0, 63]
  //   MB 1 (rows  64..127): filter_col == 999 only at rows 70 and 120!
  //   MB 2 (rows 128..191): filter_col in [0, 63]
  const std::string path = tmp.File("late_mat.pax");
  PaxWriterOptions opts;
  opts.row_group_target_rows = 192;
  opts.mini_block_rows = 64;
  opts.compression = ColumnarCompression::LZ4;

  {
    PaxSegmentWriter writer(tbl, 1, path, opts);
    ASSERT_TRUE(writer.Open().ok());
    for (int32_t i = 0; i < 192; ++i) {
      std::string pk;
      KeyCodec::EncodeValueAsc(Value::MakeInt4(i), &pk);
      const int32_t fval = (i == 70 || i == 120) ? 999 : (i % 64);
      std::string wide(2048, static_cast<char>('A' + (i % 26)));
      wide += "_row_" + std::to_string(i);
      std::vector<Value> row = {Value::MakeInt4(i), Value::MakeInt4(fval),
                                Value::MakeText(std::move(wide))};
      ASSERT_TRUE(writer.AppendRow(pk, 1, row).ok());
    }
    ASSERT_TRUE(writer.Finish().ok());
  }

  auto reader = PaxSegmentReader::Open(path).value();
  ASSERT_EQ(reader->RowGroupCount(), 1u);
  ASSERT_EQ(reader->RowGroup(0).MiniBlockCount(), 3u);

  const PushedColumnPredicate pred = MakePred(
      1, 1, LogicalType{TypeId::INT4}, ScanPredOp::EQ, Value::MakeInt4(999));

  uint64_t payload_bytes_read_mb0 = 0;
  uint64_t payload_bytes_read_mb1 = 0;
  uint64_t payload_bytes_read_mb2 = 0;
  std::vector<std::string> surviving_payloads;

  for (uint32_t mb = 0; mb < 3; ++mb) {
    Vector filter_vec(LogicalType{TypeId::INT4}, 64);
    ASSERT_TRUE(reader
                    ->DecodeMiniBlockColumn(0, mb, 1, LogicalType{TypeId::INT4},
                                            &filter_vec)
                    .ok());

    SelectionVector sel;
    uint32_t sel_count = 64;
    EvalPushedPredicateOnVector(pred, filter_vec, 64, &sel, &sel_count);

    Vector payload_vec(LogicalType{TypeId::TEXT}, sel_count);
    uint64_t* counter = (mb == 0) ? &payload_bytes_read_mb0
                                  : ((mb == 1) ? &payload_bytes_read_mb1
                                               : &payload_bytes_read_mb2);

    ASSERT_TRUE(reader
                    ->DecodeMiniBlockColumn(0, mb, 2, LogicalType{TypeId::TEXT},
                                            &payload_vec, &sel, sel_count,
                                            std::nullopt, counter)
                    .ok());

    for (uint32_t k = 0; k < sel_count; ++k) {
      surviving_payloads.emplace_back(payload_vec.GetText(k));
    }
  }

  // MB 0 and MB 2 had zero matching rows -> ZERO bytes read from `wide_payload`!
  EXPECT_EQ(payload_bytes_read_mb0, 0u);
  EXPECT_GT(payload_bytes_read_mb1, 0u);
  EXPECT_EQ(payload_bytes_read_mb2, 0u);

  ASSERT_EQ(surviving_payloads.size(), 2u);
  EXPECT_TRUE(surviving_payloads[0].ends_with("_row_70"));
  EXPECT_TRUE(surviving_payloads[1].ends_with("_row_120"));
}

// =============================================================================
// 7. `EvalPushedPredicateOnVector` Across All Ops, FLOAT8 NaN/-0.0, JSONB &
//    Chained Selection Narrowing
// =============================================================================

TEST(ColumnarPaxTest, EvalPushedPredicateOnVectorAllOpsAndSpecialTypes) {
  // 7a. INT4 with NULLs across EQ, NE, LT, LE, GT, GE, IS_NULL, IS_NOT_NULL,
  //     BETWEEN, IN_LIST, and chained selections.
  const LogicalType i4{TypeId::INT4};
  Vector v_int(i4, 6);
  v_int.SetInt4(0, 10);
  v_int.SetNull(1);
  v_int.SetInt4(2, 20);
  v_int.SetInt4(3, 30);
  v_int.SetNull(4);
  v_int.SetInt4(5, 40);

  auto run_eval = [&](const Vector& vec, uint32_t n,
                      const PushedColumnPredicate& pred) {
    SelectionVector sel;
    uint32_t cnt = n;
    EvalPushedPredicateOnVector(pred, vec, n, &sel, &cnt);
    std::vector<uint32_t> out;
    out.reserve(cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
      out.push_back(sel.get_index(i));
    }
    return out;
  };

  EXPECT_EQ(run_eval(v_int, 6, MakePred(0, 0, i4, ScanPredOp::IS_NULL)),
            (std::vector<uint32_t>{1, 4}));
  EXPECT_EQ(run_eval(v_int, 6, MakePred(0, 0, i4, ScanPredOp::IS_NOT_NULL)),
            (std::vector<uint32_t>{0, 2, 3, 5}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::EQ, Value::MakeInt4(20))),
            (std::vector<uint32_t>{2}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::NE, Value::MakeInt4(20))),
            (std::vector<uint32_t>{0, 3, 5}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::LT, Value::MakeInt4(30))),
            (std::vector<uint32_t>{0, 2}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::LE, Value::MakeInt4(30))),
            (std::vector<uint32_t>{0, 2, 3}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::GT, Value::MakeInt4(20))),
            (std::vector<uint32_t>{3, 5}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::GE, Value::MakeInt4(20))),
            (std::vector<uint32_t>{2, 3, 5}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::BETWEEN,
                              Value::MakeInt4(15), Value::MakeInt4(35))),
            (std::vector<uint32_t>{2, 3}));
  EXPECT_EQ(run_eval(v_int, 6,
                     MakePred(0, 0, i4, ScanPredOp::IN_LIST, Value::Null(),
                              Value::Null(),
                              {Value::MakeInt4(10), Value::Null(TypeId::INT4),
                               Value::MakeInt4(40)})),
            (std::vector<uint32_t>{0, 5}));

  // Chained selection narrowing: GE 20 -> {2, 3, 5}, then LE 30 -> {2, 3}.
  {
    SelectionVector sel;
    uint32_t cnt = 6;
    EvalPushedPredicateOnVector(
        MakePred(0, 0, i4, ScanPredOp::GE, Value::MakeInt4(20)), v_int, 6, &sel,
        &cnt);
    ASSERT_EQ(cnt, 3u);
    EvalPushedPredicateOnVector(
        MakePred(0, 0, i4, ScanPredOp::LE, Value::MakeInt4(30)), v_int, 6, &sel,
        &cnt);
    ASSERT_EQ(cnt, 2u);
    EXPECT_EQ(sel.get_index(0), 2u);
    EXPECT_EQ(sel.get_index(1), 3u);
  }

  // 7b. FLOAT8 PostgreSQL total order: `-0.0 == +0.0`, `NaN == NaN`,
  //     `NaN > +Inf`.
  const LogicalType f8{TypeId::FLOAT8};
  Vector v_f8(f8, 4);
  v_f8.SetFloat8(0, -0.0);
  v_f8.SetFloat8(1, +0.0);
  v_f8.SetFloat8(2, +std::numeric_limits<double>::infinity());
  v_f8.SetFloat8(3, std::numeric_limits<double>::quiet_NaN());

  EXPECT_EQ(
      run_eval(v_f8, 4,
               MakePred(0, 0, f8, ScanPredOp::EQ, Value::MakeFloat8(+0.0))),
      (std::vector<uint32_t>{0, 1}));
  EXPECT_EQ(
      run_eval(
          v_f8, 4,
          MakePred(0, 0, f8, ScanPredOp::GT,
                   Value::MakeFloat8(std::numeric_limits<double>::infinity()))),
      (std::vector<uint32_t>{3}));
  EXPECT_EQ(run_eval(v_f8, 4,
                     MakePred(0, 0, f8, ScanPredOp::EQ,
                              Value::MakeFloat8(
                                  std::numeric_limits<double>::quiet_NaN()))),
            (std::vector<uint32_t>{3}));

  // 7c. JSONB canonical comparison (`1 == 1.0`, numeric ordering).
  const LogicalType jb{TypeId::JSONB};
  Vector v_jb(jb, 3);
  v_jb.SetValue(0, MakeJsonbValue("1"));
  v_jb.SetValue(1, MakeJsonbValue("1.0"));
  v_jb.SetValue(2, MakeJsonbValue("2"));
  EXPECT_EQ(
      run_eval(v_jb, 3,
               MakePred(0, 0, jb, ScanPredOp::EQ, MakeJsonbValue("1.00"))),
      (std::vector<uint32_t>{0, 1}));

  // 7d. CONSTANT and DICTIONARY Vector layouts in `EvalPushedPredicateOnVector`.
  {
    Vector v_const(Value::MakeInt4(77));
    EXPECT_EQ(run_eval(v_const, 5,
                       MakePred(0, 0, i4, ScanPredOp::EQ, Value::MakeInt4(77))),
              (std::vector<uint32_t>{0, 1, 2, 3, 4}));
    EXPECT_EQ(run_eval(v_const, 5,
                       MakePred(0, 0, i4, ScanPredOp::EQ, Value::MakeInt4(99))),
              (std::vector<uint32_t>{}));

    Vector v_dict(i4, 6);
    v_dict.ReferenceAndSlice(v_int, SelectionVector{{5, 1, 2, 0}}, 4);
    ASSERT_EQ(v_dict.vector_type(), VectorType::DICTIONARY);
    // Logical rows of `v_dict`: [40, NULL, 20, 10].
    EXPECT_EQ(run_eval(v_dict, 4,
                       MakePred(0, 0, i4, ScanPredOp::GE, Value::MakeInt4(20))),
              (std::vector<uint32_t>{0, 2}));
    EXPECT_EQ(run_eval(v_dict, 4, MakePred(0, 0, i4, ScanPredOp::IS_NULL)),
              (std::vector<uint32_t>{1}));
  }
}

// =============================================================================
// Spatial ZoneMap Parity, Two-Level Round-Trip & Protobuf Footer Validation
// =============================================================================

TEST(ColumnarPaxTest, SpatialZoneMapParityGatesAndPruning) {
  const SpatialZoneMap base_zm{
      .bbox = BBox2D{0.0, 0.0, 10.0, 10.0},
      .uniform_srid = 4326,
      .has_bbox = true,
      .has_empty = false,
  };

  PushedSpatialPredicate disjoint_sp{};
  disjoint_sp.query_boxes[0] = BBox2D{20.0, 20.0, 30.0, 30.0};
  disjoint_sp.box_count = 1;
  disjoint_sp.query_srid = 4326;

  // Legacy block without spatial ZoneMap metadata never passes or prunes.
  EXPECT_FALSE(SpatialZoneMapPassesParityGates(base_zm, /*has_zm=*/false, 0,
                                               disjoint_sp));
  EXPECT_FALSE(
      SpatialZoneMapCanPrune(base_zm, /*has_zm=*/false, 0, disjoint_sp));

  // Trailing fault guard (`require_no_nulls`): blocks with NULLs never prune.
  PushedSpatialPredicate no_null_sp = disjoint_sp;
  no_null_sp.require_no_nulls = true;
  EXPECT_FALSE(SpatialZoneMapPassesParityGates(base_zm, true, 1, no_null_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(base_zm, true, 1, no_null_sp));
  EXPECT_TRUE(SpatialZoneMapPassesParityGates(base_zm, true, 0, no_null_sp));
  EXPECT_TRUE(SpatialZoneMapCanPrune(base_zm, true, 0, no_null_sp));

  // SRID mismatch and mixed SRID (-1) never pass parity gates or prune.
  SpatialZoneMap srid_3857_zm = base_zm;
  srid_3857_zm.uniform_srid = 3857;
  EXPECT_FALSE(
      SpatialZoneMapPassesParityGates(srid_3857_zm, true, 0, disjoint_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(srid_3857_zm, true, 0, disjoint_sp));

  SpatialZoneMap mixed_zm = base_zm;
  mixed_zm.uniform_srid = -1;
  EXPECT_FALSE(SpatialZoneMapPassesParityGates(mixed_zm, true, 0, disjoint_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(mixed_zm, true, 0, disjoint_sp));

  // Unspecified SRID (0) in block or query passes parity gates.
  SpatialZoneMap srid_0_zm = base_zm;
  srid_0_zm.uniform_srid = 0;
  EXPECT_TRUE(SpatialZoneMapCanPrune(srid_0_zm, true, 0, disjoint_sp));

  PushedSpatialPredicate query_srid_0_sp = disjoint_sp;
  query_srid_0_sp.query_srid = 0;
  EXPECT_TRUE(SpatialZoneMapCanPrune(mixed_zm, true, 0, query_srid_0_sp));

  // Geographic bounds parity (`ST_DWithinSphere`).
  PushedSpatialPredicate geo_sp = disjoint_sp;
  geo_sp.require_geographic_bounds = true;
  geo_sp.query_srid = 0;
  EXPECT_TRUE(SpatialZoneMapCanPrune(base_zm, true, 0, geo_sp));
  EXPECT_TRUE(SpatialZoneMapCanPrune(srid_0_zm, true, 0, geo_sp));
  EXPECT_FALSE(SpatialZoneMapPassesParityGates(srid_3857_zm, true, 0, geo_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(srid_3857_zm, true, 0, geo_sp));
  EXPECT_FALSE(SpatialZoneMapPassesParityGates(mixed_zm, true, 0, geo_sp));

  SpatialZoneMap bad_lon_zm = base_zm;
  bad_lon_zm.bbox = BBox2D{185.0, 0.0, 200.0, 10.0};
  EXPECT_FALSE(SpatialZoneMapPassesParityGates(bad_lon_zm, true, 0, geo_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(bad_lon_zm, true, 0, geo_sp));

  // Geographic bounds parity with NaN coordinate never passes.
  SpatialZoneMap nan_lon_zm = base_zm;
  nan_lon_zm.bbox =
      BBox2D{std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0, 1.0};
  EXPECT_FALSE(SpatialZoneMapPassesParityGates(nan_lon_zm, true, 0, geo_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(nan_lon_zm, true, 0, geo_sp));

  // `ST_Equals(EMPTY)` guard: passes fault-parity gates (so another disjoint
  // conjunct in the same AND can still prune), yet is NOT itself disjoint when
  // `zm.has_empty == true`.
  PushedSpatialPredicate eq_empty_sp{};
  eq_empty_sp.box_count = 0;
  eq_empty_sp.allow_empty_match = true;
  SpatialZoneMap with_empty_zm = base_zm;
  with_empty_zm.has_empty = true;
  EXPECT_TRUE(
      SpatialZoneMapPassesParityGates(with_empty_zm, true, 0, eq_empty_sp));
  EXPECT_FALSE(SpatialZoneMapIsDisjoint(with_empty_zm, eq_empty_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(with_empty_zm, true, 0, eq_empty_sp));
  EXPECT_TRUE(SpatialZoneMapIsDisjoint(base_zm, eq_empty_sp));
  EXPECT_TRUE(SpatialZoneMapCanPrune(base_zm, true, 0, eq_empty_sp));

  // Multi-predicate AND: `ST_Equals(g1, EMPTY)` passes parity gates even when
  // `zm1.has_empty == true`, so a second disjoint conjunct can still prune.
  const bool multi_and_parity =
      SpatialZoneMapPassesParityGates(with_empty_zm, true, 0, eq_empty_sp) &&
      SpatialZoneMapPassesParityGates(base_zm, true, 0, disjoint_sp);
  const bool multi_and_disjoint =
      SpatialZoneMapIsDisjoint(with_empty_zm, eq_empty_sp) ||
      SpatialZoneMapIsDisjoint(base_zm, disjoint_sp);
  EXPECT_TRUE(multi_and_parity && multi_and_disjoint);

  // All-NULL block (`has_zm && !has_bbox && !has_empty`) prunes cleanly.
  const SpatialZoneMap all_null_zm{};
  EXPECT_TRUE(SpatialZoneMapCanPrune(all_null_zm, true, 128, disjoint_sp));
  EXPECT_TRUE(SpatialZoneMapCanPrune(all_null_zm, true, 128, eq_empty_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(all_null_zm, true, 128, no_null_sp));

  // Unsatisfiable predicate (`box_count == 0`, `!allow_empty_match`) prunes.
  PushedSpatialPredicate unsat_sp{};
  unsat_sp.box_count = 0;
  unsat_sp.query_srid = 4326;
  EXPECT_TRUE(SpatialZoneMapCanPrune(base_zm, true, 0, unsat_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(mixed_zm, true, 0, unsat_sp));

  // Antimeridian 2-box split pruning.
  PushedSpatialPredicate split_sp{};
  split_sp.query_boxes[0] = BBox2D{179.0, -1.0, 180.0, 1.0};
  split_sp.query_boxes[1] = BBox2D{-180.0, -1.0, -179.0, 1.0};
  split_sp.box_count = 2;
  EXPECT_TRUE(SpatialZoneMapCanPrune(base_zm, true, 0, split_sp));

  SpatialZoneMap east_zm = base_zm;
  east_zm.bbox = BBox2D{179.5, -0.5, 179.8, 0.5};
  EXPECT_FALSE(SpatialZoneMapCanPrune(east_zm, true, 0, split_sp));

  SpatialZoneMap west_zm = base_zm;
  west_zm.bbox = BBox2D{-179.8, -0.5, -179.5, 0.5};
  EXPECT_FALSE(SpatialZoneMapCanPrune(west_zm, true, 0, split_sp));

  // Containment check (`require_block_contains_query`) for CONTAINS/COVERS.
  PushedSpatialPredicate contains_sp{};
  contains_sp.query_boxes[0] = BBox2D{5.0, 5.0, 12.0, 12.0};
  contains_sp.box_count = 1;
  contains_sp.require_block_contains_query = true;
  EXPECT_TRUE(SpatialZoneMapCanPrune(base_zm, true, 0, contains_sp));

  contains_sp.query_boxes[0] = BBox2D{0.0, 0.0, 10.0, 10.0};
  EXPECT_FALSE(SpatialZoneMapCanPrune(base_zm, true, 0, contains_sp));

  contains_sp.query_boxes[0] = BBox2D{2.0, 2.0, 8.0, 8.0};
  EXPECT_FALSE(SpatialZoneMapCanPrune(base_zm, true, 0, contains_sp));

  // Defensive: malformed box_count > 2 refuses to prune.
  PushedSpatialPredicate bad_count_sp = disjoint_sp;
  bad_count_sp.box_count = 3;
  EXPECT_FALSE(SpatialZoneMapIsDisjoint(base_zm, bad_count_sp));
  EXPECT_FALSE(SpatialZoneMapCanPrune(base_zm, true, 0, bad_count_sp));
}

TEST(ColumnarPaxTest, TwoLevelSpatialZoneMapRoundTripAndPruning) {
  TempDirGuard tmp("pax_spatial_zm");
  RootMemoryPool pool;

  auto table = std::make_shared<TableCatalogEntry>();
  table->table_id = 77;
  table->storage_id = 77;
  table->schema_name = "public";
  table->table_name = "spatial_pax";
  table->schema_version = 1;
  table->columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{1, "g1", LogicalType{TypeId::GEOMETRY}, true},
      ColumnDef{2, "g2", LogicalType{TypeId::GEOMETRY}, true},
  };
  table->next_col_id = 3;
  table->pk_col_indices = {0};

  auto make_geom = [](std::string_view ewkt) -> Value {
    auto res = geometry_codec::ParseText(ewkt);
    EXPECT_TRUE(res.ok()) << ewkt << ": " << res.status().message();
    return Value::MakeGeometry(std::move(res).value());
  };

  constexpr uint32_t kRgRows = 1024;
  constexpr uint32_t kMbRows = 128;
  PaxWriterOptions opts;
  opts.row_group_target_rows = kRgRows;
  opts.mini_block_rows = kMbRows;
  opts.fsync_on_finish = false;

  const std::string pax_path = tmp.File("spatial.pax");
  PaxSegmentWriter writer(table, /*segment_id=*/1, pax_path, opts, &pool);
  ASSERT_TRUE(writer.Open().ok());

  for (uint32_t i = 0; i < kRgRows * 2u; ++i) {
    const uint32_t rg = i / kRgRows;
    const uint32_t mb = (i % kRgRows) / kMbRows;
    const uint32_t local = i % kMbRows;
    const double frac =
        static_cast<double>(local) / static_cast<double>(kMbRows - 1u);

    Value g1 = Value::Null(TypeId::GEOMETRY);
    Value g2 = make_geom("SRID=4326;POINT(0 0)");

    if (rg == 0) {
      if (mb == 0) {
        // Cluster A: Points in [0, 10] x [0, 10], SRID=4326.
        const double x = frac * 10.0;
        g1 = make_geom("SRID=4326;POINT(" + std::to_string(x) + " " +
                       std::to_string(x) + ")");
      } else if (mb == 1) {
        // Cluster B: Polygons spanning [20, 30] x [20, 30], SRID=4326.
        const double x0 = 20.0 + frac * 8.0;
        const double x1 = x0 + 2.0;
        g1 = make_geom("SRID=4326;POLYGON((" + std::to_string(x0) + " " +
                       std::to_string(x0) + "," + std::to_string(x1) + " " +
                       std::to_string(x0) + "," + std::to_string(x1) + " " +
                       std::to_string(x1) + "," + std::to_string(x0) + " " +
                       std::to_string(x1) + "," + std::to_string(x0) + " " +
                       std::to_string(x0) + "))");
      } else if (mb == 2) {
        // All-NULL Mini-Block on `g1`.
        g1 = Value::Null(TypeId::GEOMETRY);
      } else if (mb == 3) {
        // Contains `EMPTY` rows + Points in [40, 50] x [40, 50], SRID=4326.
        if (local == 0) {
          g1 = make_geom("SRID=4326;POINT EMPTY");
        } else {
          const double x = 40.0 + frac * 10.0;
          g1 = make_geom("SRID=4326;POINT(" + std::to_string(x) + " " +
                         std::to_string(x) + ")");
        }
        g2 = make_geom("SRID=4326;POINT(500 500)");
      } else if (mb == 4) {
        // Mixed SRID block via `SRID=3857 POINT EMPTY`.
        if (local == 0) {
          g1 = make_geom("SRID=3857;POINT EMPTY");
        } else {
          g1 = make_geom("SRID=4326;POINT(15 15)");
        }
      } else if (mb == 5) {
        // Out-of-range geographic coordinate (`lon = 200`, SRID=4326).
        g1 = (local == 0) ? make_geom("SRID=4326;POINT(200 10)")
                          : make_geom("SRID=4326;POINT(55 55)");
      } else if (mb == 6) {
        // Cluster D in [60, 70] x [60, 70] with 1 NULL row.
        if (local != 0) {
          const double x = 60.0 + frac * 10.0;
          g1 = make_geom("SRID=4326;POINT(" + std::to_string(x) + " " +
                         std::to_string(x) + ")");
        }
      } else {
        // Cluster E in [80, 90] x [80, 90], zero NULLs.
        const double x = 80.0 + frac * 10.0;
        g1 = make_geom("SRID=4326;POINT(" + std::to_string(x) + " " +
                       std::to_string(x) + ")");
      }
    } else {
      // RowGroup 1: Clean SRID=4326 Points inside [100, 110] x [100, 110].
      const double x =
          (mb == 0) ? (100.0 + frac * 2.0)
                    : (mb == 1 ? (105.0 + frac * 2.0) : (108.0 + frac * 2.0));
      g1 = make_geom("SRID=4326;POINT(" + std::to_string(x) + " " +
                     std::to_string(x) + ")");
      g2 = make_geom("SRID=4326;POINT(10 10)");
    }

    std::string pk;
    KeyCodec::EncodeValueAsc(Value::MakeInt4(static_cast<int32_t>(i)), &pk);
    const Value row[3] = {Value::MakeInt4(static_cast<int32_t>(i)), g1, g2};
    ASSERT_TRUE(writer.AppendRow(pk, 100ULL + i, row).ok());
  }

  auto meta_res = writer.Finish();
  ASSERT_TRUE(meta_res.ok()) << meta_res.status().message();
  ASSERT_EQ(meta_res.value().row_group_count, 2u);

  auto reader_res = PaxSegmentReader::Open(pax_path, &pool);
  ASSERT_TRUE(reader_res.ok()) << reader_res.status().message();
  auto reader = std::move(reader_res).value();

  // Verify RowGroup-level SpatialZoneMaps loaded accurately.
  const ColumnChunkMeta* rg0_g1 = reader->FindColumn(0, 1);
  ASSERT_NE(rg0_g1, nullptr);
  EXPECT_TRUE(rg0_g1->zone_map.has_spatial_zone_map);
  EXPECT_TRUE(rg0_g1->zone_map.spatial_zone_map.has_bbox);
  EXPECT_TRUE(rg0_g1->zone_map.spatial_zone_map.has_empty);
  EXPECT_EQ(rg0_g1->zone_map.spatial_zone_map.uniform_srid, -1);
  EXPECT_DOUBLE_EQ(rg0_g1->zone_map.spatial_zone_map.bbox.min_x, 0.0);
  EXPECT_DOUBLE_EQ(rg0_g1->zone_map.spatial_zone_map.bbox.max_x, 200.0);
  EXPECT_DOUBLE_EQ(rg0_g1->zone_map.spatial_zone_map.bbox.min_y, 0.0);
  EXPECT_DOUBLE_EQ(rg0_g1->zone_map.spatial_zone_map.bbox.max_y, 90.0);

  const ColumnChunkMeta* rg1_g1 = reader->FindColumn(1, 1);
  ASSERT_NE(rg1_g1, nullptr);
  EXPECT_TRUE(rg1_g1->zone_map.has_spatial_zone_map);
  EXPECT_TRUE(rg1_g1->zone_map.spatial_zone_map.has_bbox);
  EXPECT_FALSE(rg1_g1->zone_map.spatial_zone_map.has_empty);
  EXPECT_EQ(rg1_g1->zone_map.spatial_zone_map.uniform_srid, 4326);
  EXPECT_DOUBLE_EQ(rg1_g1->zone_map.spatial_zone_map.bbox.min_x, 100.0);
  EXPECT_DOUBLE_EQ(rg1_g1->zone_map.spatial_zone_map.bbox.max_x, 110.0);

  // Verify Mini-Block SpatialZoneMaps across all clusters.
  ASSERT_EQ(rg0_g1->mini_blocks.size(), 8u);
  EXPECT_TRUE(rg0_g1->mini_blocks[0].has_spatial_zone_map);
  EXPECT_TRUE(rg0_g1->mini_blocks[0].spatial_zone_map.has_bbox);
  EXPECT_FALSE(rg0_g1->mini_blocks[0].spatial_zone_map.has_empty);
  EXPECT_EQ(rg0_g1->mini_blocks[0].spatial_zone_map.uniform_srid, 4326);
  EXPECT_DOUBLE_EQ(rg0_g1->mini_blocks[0].spatial_zone_map.bbox.max_x, 10.0);

  EXPECT_DOUBLE_EQ(rg0_g1->mini_blocks[1].spatial_zone_map.bbox.min_x, 20.0);
  EXPECT_DOUBLE_EQ(rg0_g1->mini_blocks[1].spatial_zone_map.bbox.max_x, 30.0);

  EXPECT_TRUE(rg0_g1->mini_blocks[2].has_spatial_zone_map);
  EXPECT_FALSE(rg0_g1->mini_blocks[2].spatial_zone_map.has_bbox);
  EXPECT_FALSE(rg0_g1->mini_blocks[2].spatial_zone_map.has_empty);
  EXPECT_EQ(rg0_g1->mini_blocks[2].spatial_zone_map.uniform_srid, 0);
  EXPECT_EQ(rg0_g1->mini_blocks[2].null_count, kMbRows);

  EXPECT_TRUE(rg0_g1->mini_blocks[3].has_spatial_zone_map);
  EXPECT_TRUE(rg0_g1->mini_blocks[3].spatial_zone_map.has_empty);
  EXPECT_TRUE(rg0_g1->mini_blocks[3].spatial_zone_map.has_bbox);
  EXPECT_EQ(rg0_g1->mini_blocks[3].spatial_zone_map.uniform_srid, 4326);

  EXPECT_TRUE(rg0_g1->mini_blocks[4].has_spatial_zone_map);
  EXPECT_TRUE(rg0_g1->mini_blocks[4].spatial_zone_map.has_empty);
  EXPECT_EQ(rg0_g1->mini_blocks[4].spatial_zone_map.uniform_srid, -1);

  EXPECT_TRUE(rg0_g1->mini_blocks[5].has_spatial_zone_map);
  EXPECT_DOUBLE_EQ(rg0_g1->mini_blocks[5].spatial_zone_map.bbox.max_x, 200.0);

  EXPECT_EQ(rg0_g1->mini_blocks[6].null_count, 1u);
  EXPECT_EQ(rg0_g1->mini_blocks[7].null_count, 0u);

  // Disjoint SRID=4326 query targeting [21, 22] x [21, 22] (hits only RG 0 MB 1).
  PushedSpatialPredicate q_mb1{};
  q_mb1.col_idx = 1;
  q_mb1.col_id = 1;
  q_mb1.query_boxes[0] = BBox2D{21.0, 21.0, 22.0, 22.0};
  q_mb1.box_count = 1;
  q_mb1.query_srid = 4326;

  // RG 0 kept (mixed SRID -1 blocks RowGroup prune); RG 1 pruned.
  EXPECT_EQ(reader->CanPruneRowGroup(0, {}, {}, table.get(), {&q_mb1, 1}),
            ZoneMapPruneResult::KEEP);
  EXPECT_EQ(reader->CanPruneRowGroup(1, {}, {}, table.get(), {&q_mb1, 1}),
            ZoneMapPruneResult::PRUNED_BY_PREDICATE);

  // Intra-RG 0 Mini-Block pruning:
  //   MB 0 disjoint -> pruned; MB 1 overlaps -> kept; MB 2 all-NULL -> pruned;
  //   MB 3 disjoint -> pruned; MB 4 mixed SRID (-1) -> kept;
  //   MB 5 disjoint SRID=4326 (non-geographic) -> pruned;
  //   MB 6 disjoint -> pruned; MB 7 disjoint -> pruned.
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 0, {&q_mb1, 1}, table.get()));
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 1, {&q_mb1, 1}, table.get()));
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 2, {&q_mb1, 1}, table.get()));
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 3, {&q_mb1, 1}, table.get()));
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 4, {&q_mb1, 1}, table.get()));
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 5, {&q_mb1, 1}, table.get()));
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 6, {&q_mb1, 1}, table.get()));
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 7, {&q_mb1, 1}, table.get()));

  // Intra-RG 1 Mini-Block pruning for [105.5, 106.5].
  PushedSpatialPredicate q_rg1_mb1 = q_mb1;
  q_rg1_mb1.query_boxes[0] = BBox2D{105.5, 105.5, 106.5, 106.5};
  EXPECT_TRUE(
      reader->CanPruneMiniBlockSpatial(1, 0, {&q_rg1_mb1, 1}, table.get()));
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(1, 1, {&q_rg1_mb1, 1}, table.get()));
  EXPECT_TRUE(
      reader->CanPruneMiniBlockSpatial(1, 2, {&q_rg1_mb1, 1}, table.get()));

  // Geographic bounds gate: MB 5 (lon=200) must NOT prune.
  PushedSpatialPredicate q_geo = q_mb1;
  q_geo.query_srid = 0;
  q_geo.require_geographic_bounds = true;
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 5, {&q_geo, 1}, table.get()));
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 0, {&q_geo, 1}, table.get()));

  // Trailing fault guard (`require_no_nulls`): MB 2 (all NULL) and MB 6 (1 NULL)
  // must NOT prune, while MB 7 (0 NULLs) prunes cleanly.
  PushedSpatialPredicate q_no_null = q_mb1;
  q_no_null.require_no_nulls = true;
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 2, {&q_no_null, 1}, table.get()));
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 6, {&q_no_null, 1}, table.get()));
  EXPECT_TRUE(
      reader->CanPruneMiniBlockSpatial(0, 7, {&q_no_null, 1}, table.get()));

  // `ST_Equals(EMPTY)` must NOT prune MB 3 (`has_empty == true`), while pruning
  // MB 0 and RG 1.
  PushedSpatialPredicate q_eq_empty{};
  q_eq_empty.col_idx = 1;
  q_eq_empty.col_id = 1;
  q_eq_empty.box_count = 0;
  q_eq_empty.query_srid = 4326;
  q_eq_empty.allow_empty_match = true;
  EXPECT_TRUE(
      reader->CanPruneMiniBlockSpatial(0, 0, {&q_eq_empty, 1}, table.get()));
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 3, {&q_eq_empty, 1}, table.get()));
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 4, {&q_eq_empty, 1}, table.get()));
  EXPECT_EQ(reader->CanPruneRowGroup(1, {}, {}, table.get(), {&q_eq_empty, 1}),
            ZoneMapPruneResult::PRUNED_BY_PREDICATE);

  // Two-phase multi-predicate AND:
  //   1. `g2` disjoint + `g1` fails SRID parity on RG 0 / MB 4 -> MUST KEEP.
  PushedSpatialPredicate q_g2_disjoint{};
  q_g2_disjoint.col_idx = 2;
  q_g2_disjoint.col_id = 2;
  q_g2_disjoint.query_boxes[0] = BBox2D{490.0, 490.0, 510.0, 510.0};
  q_g2_disjoint.box_count = 1;
  q_g2_disjoint.query_srid = 4326;
  const PushedSpatialPredicate and_srid_fail[2] = {q_g2_disjoint, q_mb1};
  EXPECT_EQ(reader->CanPruneRowGroup(0, {}, {}, table.get(), and_srid_fail),
            ZoneMapPruneResult::KEEP);
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 4, and_srid_fail, table.get()));
  EXPECT_TRUE(
      reader->CanPruneMiniBlockSpatial(0, 0, and_srid_fail, table.get()));
  EXPECT_EQ(reader->CanPruneRowGroup(1, {}, {}, table.get(), and_srid_fail),
            ZoneMapPruneResult::PRUNED_BY_PREDICATE);

  //   2. `g2` disjoint + `g1` fails geographic bounds on MB 5 -> MUST KEEP.
  const PushedSpatialPredicate and_geo_fail[2] = {q_g2_disjoint, q_geo};
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(0, 5, and_geo_fail, table.get()));
  EXPECT_EQ(reader->CanPruneRowGroup(0, {}, {}, table.get(), and_geo_fail),
            ZoneMapPruneResult::KEEP);

  //   3. `g1 ST_Equals(EMPTY)` (passes parity gates, has_empty=true) AND
  //      `g2` disjoint (targets [0, 0], disjoint from MB 3's [500, 500]) ->
  //      `g1` passes parity, `g2` is disjoint -> PRUNED!
  PushedSpatialPredicate q_g2_zero = q_g2_disjoint;
  q_g2_zero.query_boxes[0] = BBox2D{-1.0, -1.0, 1.0, 1.0};
  const PushedSpatialPredicate and_empty_plus_disjoint[2] = {q_eq_empty,
                                                             q_g2_zero};
  EXPECT_TRUE(reader->CanPruneMiniBlockSpatial(0, 3, and_empty_plus_disjoint,
                                               table.get()));

  // Historical `ADD COLUMN` missing geometry column: NULL default prunes iff
  // `table != nullptr`, never when `table == nullptr`.
  auto evolved = std::make_shared<TableCatalogEntry>(*table);
  evolved->columns.push_back(
      ColumnDef{3, "g_added", LogicalType{TypeId::GEOMETRY}, true});
  PushedSpatialPredicate q_missing = q_mb1;
  q_missing.col_idx = 3;
  q_missing.col_id = 3;
  EXPECT_FALSE(
      reader->CanPruneMiniBlockSpatial(1, 0, {&q_missing, 1}, nullptr));
  EXPECT_TRUE(
      reader->CanPruneMiniBlockSpatial(1, 0, {&q_missing, 1}, evolved.get()));

  reader->Close();
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);
}

TEST(ColumnarPaxTest, MissingAndCorruptSpatialZoneMapPbFooterValidation) {
  // Verify the v2 PAX format bump rejects legacy v1 footers.
  EXPECT_EQ(kPaxFormatVersion, 2u);
  PaxSegmentFooter v1_footer;
  v1_footer.format_version = 1;
  auto v1_bytes = EncodePaxFooter(v1_footer);
  ASSERT_TRUE(v1_bytes.ok()) << v1_bytes.status().message();
  auto v1_decoded = DecodePaxFooter(v1_bytes.value());
  EXPECT_FALSE(v1_decoded.ok());
  EXPECT_EQ(v1_decoded.status().sql_state(), SqlState::INTERNAL_ERROR);

  // Absent nested `SpatialZoneMapPb` (`has_spatial_zone_map == false`) omits
  // the submessage on the wire, resets coordinates on decode, and never prunes.
  PaxSegmentFooter absent_footer;
  absent_footer.format_version = kPaxFormatVersion;
  RowGroupMeta rg;
  rg.row_group_id = 0;
  rg.row_count = 128;
  rg.mini_block_rows = 128;
  ColumnChunkMeta col;
  col.col_id = 1;
  col.type_id = TypeId::GEOMETRY;
  col.zone_map.has_spatial_zone_map = false;
  col.zone_map.spatial_zone_map = SpatialZoneMap{
      .bbox = BBox2D{0.0, 0.0, 1.0, 1.0},
      .uniform_srid = 4326,
      .has_bbox = true,
      .has_empty = false,
  };
  MiniBlockMeta mb;
  mb.row_count = 128;
  mb.has_spatial_zone_map = false;
  mb.spatial_zone_map = col.zone_map.spatial_zone_map;
  col.mini_blocks.push_back(mb);
  rg.columns.push_back(col);
  absent_footer.row_groups.push_back(rg);

  auto absent_bytes = EncodePaxFooter(absent_footer);
  ASSERT_TRUE(absent_bytes.ok()) << absent_bytes.status().message();
  auto absent_decoded = DecodePaxFooter(absent_bytes.value());
  ASSERT_TRUE(absent_decoded.ok()) << absent_decoded.status().message();
  EXPECT_FALSE(absent_decoded.value()
                   .row_groups[0]
                   .columns[0]
                   .zone_map.has_spatial_zone_map);
  EXPECT_FALSE(absent_decoded.value()
                   .row_groups[0]
                   .columns[0]
                   .mini_blocks[0]
                   .has_spatial_zone_map);

  PushedSpatialPredicate sp{};
  sp.col_idx = 1;
  sp.col_id = 1;
  sp.query_boxes[0] = BBox2D{50.0, 50.0, 60.0, 60.0};
  sp.box_count = 1;
  EXPECT_EQ(EvaluateZoneMapPruning(absent_decoded.value().row_groups[0], {}, {},
                                   nullptr, {&sp, 1}),
            ZoneMapPruneResult::KEEP);

  // Corrupt RowGroup and Mini-Block `SpatialZoneMapPb` bboxes (`NaN`, `+Inf`,
  // inverted X/Y) must be rejected with `SqlState::INTERNAL_ERROR`.
  const std::array<BBox2D, 4> bad_boxes = {{
      BBox2D{std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0, 1.0},
      BBox2D{0.0, 0.0, std::numeric_limits<double>::infinity(), 1.0},
      BBox2D{10.0, 0.0, 5.0, 1.0},
      BBox2D{0.0, 10.0, 1.0, 5.0},
  }};
  for (const BBox2D& bad : bad_boxes) {
    PaxSegmentFooter bad_rg = absent_footer;
    bad_rg.row_groups[0].columns[0].zone_map.has_spatial_zone_map = true;
    bad_rg.row_groups[0].columns[0].zone_map.spatial_zone_map.has_bbox = true;
    bad_rg.row_groups[0].columns[0].zone_map.spatial_zone_map.bbox = bad;
    auto enc_rg = EncodePaxFooter(bad_rg);
    ASSERT_TRUE(enc_rg.ok());
    auto dec_rg = DecodePaxFooter(enc_rg.value());
    EXPECT_FALSE(dec_rg.ok());
    EXPECT_EQ(dec_rg.status().sql_state(), SqlState::INTERNAL_ERROR);

    PaxSegmentFooter bad_mb = absent_footer;
    bad_mb.row_groups[0].columns[0].mini_blocks[0].has_spatial_zone_map = true;
    bad_mb.row_groups[0].columns[0].mini_blocks[0].spatial_zone_map.has_bbox =
        true;
    bad_mb.row_groups[0].columns[0].mini_blocks[0].spatial_zone_map.bbox = bad;
    auto enc_mb = EncodePaxFooter(bad_mb);
    ASSERT_TRUE(enc_mb.ok());
    auto dec_mb = DecodePaxFooter(enc_mb.value());
    EXPECT_FALSE(dec_mb.ok());
    EXPECT_EQ(dec_mb.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // Corrupt `SpatialZoneMapPb.uniform_srid` values (`-2`, `kMaxGeometrySrid + 1`)
  // must be rejected on both RowGroup and Mini-Block footers.
  const std::array<int32_t, 2> bad_srids = {{-2, kMaxGeometrySrid + 1}};
  for (int32_t bad_srid : bad_srids) {
    PaxSegmentFooter bad_rg = absent_footer;
    bad_rg.row_groups[0].columns[0].zone_map.has_spatial_zone_map = true;
    bad_rg.row_groups[0].columns[0].zone_map.spatial_zone_map.has_bbox = false;
    bad_rg.row_groups[0].columns[0].zone_map.spatial_zone_map.uniform_srid =
        bad_srid;
    auto enc_rg = EncodePaxFooter(bad_rg);
    ASSERT_TRUE(enc_rg.ok());
    auto dec_rg = DecodePaxFooter(enc_rg.value());
    EXPECT_FALSE(dec_rg.ok());
    EXPECT_EQ(dec_rg.status().sql_state(), SqlState::INTERNAL_ERROR);

    PaxSegmentFooter bad_mb = absent_footer;
    bad_mb.row_groups[0].columns[0].mini_blocks[0].has_spatial_zone_map = true;
    bad_mb.row_groups[0].columns[0].mini_blocks[0].spatial_zone_map.has_bbox =
        false;
    bad_mb.row_groups[0]
        .columns[0]
        .mini_blocks[0]
        .spatial_zone_map.uniform_srid = bad_srid;
    auto enc_mb = EncodePaxFooter(bad_mb);
    ASSERT_TRUE(enc_mb.ok());
    auto dec_mb = DecodePaxFooter(enc_mb.value());
    EXPECT_FALSE(dec_mb.ok());
    EXPECT_EQ(dec_mb.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // Raw protobuf v2 wire-layout checks:
  //   - `ColumnZoneMapPb.spatial_zone_map` is field 6 (length-delimited).
  //   - `MiniBlockMetaPb.spatial_zone_map` is field 9 (length-delimited).
  //   - `SpatialZoneMapPb.uniform_srid` is field 6 (varint, two's-complement
  //     10-byte int32 for negative values).
  auto append_varint = [](std::string* dst, uint64_t v) {
    while (v >= 0x80u) {
      dst->push_back(static_cast<char>((v & 0x7Fu) | 0x80u));
      v >>= 7u;
    }
    dst->push_back(static_cast<char>(v));
  };
  auto append_len_field = [&](std::string* dst, uint32_t field_num,
                              std::string_view payload) {
    append_varint(dst, (static_cast<uint64_t>(field_num) << 3u) | 2u);
    append_varint(dst, payload.size());
    dst->append(payload.data(), payload.size());
  };
  auto build_raw_footer = [&](std::string_view zm_bytes,
                              std::string_view mb_bytes) {
    std::string col_bytes;
    append_varint(&col_bytes, (1u << 3u) | 0u);
    append_varint(&col_bytes, 1u);
    append_varint(&col_bytes, (2u << 3u) | 0u);
    append_varint(&col_bytes, static_cast<uint64_t>(TypeId::GEOMETRY));
    append_len_field(&col_bytes, 3u, zm_bytes);
    append_len_field(&col_bytes, 4u, mb_bytes);

    std::string rg_bytes;
    append_varint(&rg_bytes, (2u << 3u) | 0u);
    append_varint(&rg_bytes, 128u);
    append_varint(&rg_bytes, (4u << 3u) | 0u);
    append_varint(&rg_bytes, 128u);
    append_len_field(&rg_bytes, 5u, col_bytes);

    std::string footer_bytes;
    append_varint(&footer_bytes, (1u << 3u) | 0u);
    append_varint(&footer_bytes, kPaxFormatVersion);
    append_len_field(&footer_bytes, 9u, rg_bytes);
    return footer_bytes;
  };

  std::string mb_clean;
  append_varint(&mb_clean, (4u << 3u) | 0u);
  append_varint(&mb_clean, 128u);

  // Missing `spatial_zone_map` submessages decode cleanly as absent.
  auto dec_raw_missing = DecodePaxFooter(build_raw_footer("", mb_clean));
  ASSERT_TRUE(dec_raw_missing.ok()) << dec_raw_missing.status().message();
  EXPECT_FALSE(dec_raw_missing.value()
                   .row_groups[0]
                   .columns[0]
                   .zone_map.has_spatial_zone_map);
  EXPECT_FALSE(dec_raw_missing.value()
                   .row_groups[0]
                   .columns[0]
                   .mini_blocks[0]
                   .has_spatial_zone_map);

  // Nested `SpatialZoneMapPb` with corrupt `uniform_srid = -2` fails on both
  // RowGroup (field 6) and Mini-Block (field 9).
  std::string bad_spatial_pb;
  append_varint(&bad_spatial_pb, (6u << 3u) | 0u);
  append_varint(&bad_spatial_pb, static_cast<uint64_t>(int64_t{-2}));

  std::string zm_corrupt_submsg;
  append_len_field(&zm_corrupt_submsg, 6u, bad_spatial_pb);

  std::string mb_corrupt_submsg = mb_clean;
  append_len_field(&mb_corrupt_submsg, 9u, bad_spatial_pb);

  auto dec_raw_rg =
      DecodePaxFooter(build_raw_footer(zm_corrupt_submsg, mb_clean));
  EXPECT_FALSE(dec_raw_rg.ok());
  EXPECT_EQ(dec_raw_rg.status().sql_state(), SqlState::INTERNAL_ERROR);

  auto dec_raw_mb = DecodePaxFooter(build_raw_footer("", mb_corrupt_submsg));
  EXPECT_FALSE(dec_raw_mb.ok());
  EXPECT_EQ(dec_raw_mb.status().sql_state(), SqlState::INTERNAL_ERROR);

  // Valid nested `SpatialZoneMapPb` (empty geometry, SRID 4326) sets presence.
  std::string valid_spatial_pb;
  append_varint(&valid_spatial_pb, (6u << 3u) | 0u);
  append_varint(&valid_spatial_pb, 4326u);
  append_varint(&valid_spatial_pb, (7u << 3u) | 0u);
  append_varint(&valid_spatial_pb, 1u);

  std::string zm_valid_submsg;
  append_len_field(&zm_valid_submsg, 6u, valid_spatial_pb);
  std::string mb_valid_submsg = mb_clean;
  append_len_field(&mb_valid_submsg, 9u, valid_spatial_pb);

  auto dec_raw_valid =
      DecodePaxFooter(build_raw_footer(zm_valid_submsg, mb_valid_submsg));
  ASSERT_TRUE(dec_raw_valid.ok()) << dec_raw_valid.status().message();
  const auto& dec_rg_zm =
      dec_raw_valid.value().row_groups[0].columns[0].zone_map;
  EXPECT_TRUE(dec_rg_zm.has_spatial_zone_map);
  EXPECT_FALSE(dec_rg_zm.spatial_zone_map.has_bbox);
  EXPECT_EQ(dec_rg_zm.spatial_zone_map.uniform_srid, 4326);
  EXPECT_TRUE(dec_rg_zm.spatial_zone_map.has_empty);
  const auto& dec_mb_zm =
      dec_raw_valid.value().row_groups[0].columns[0].mini_blocks[0];
  EXPECT_TRUE(dec_mb_zm.has_spatial_zone_map);
  EXPECT_FALSE(dec_mb_zm.spatial_zone_map.has_bbox);
  EXPECT_EQ(dec_mb_zm.spatial_zone_map.uniform_srid, 4326);
  EXPECT_TRUE(dec_mb_zm.spatial_zone_map.has_empty);
}

}  // namespace
}  // namespace rocksql
