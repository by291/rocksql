// =============================================================================
// tests/unit/pax_clustering_sorter_test.cpp — Stage 2A PAX Footer Extensions,
//                                             uses_ledger_commit_ts, Segment
//                                             Pruning & Spillable Clustering
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "columnar/pax_clustering_sorter.hpp"
#include "columnar/pax_format.hpp"
#include "columnar/pax_segment_reader.hpp"
#include "columnar/pax_segment_writer.hpp"
#include "common/base/binary_codec.hpp"
#include "common/vector/data_chunk.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "storage/key_codec.hpp"
#include "storage/scan_predicate.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

class PaxClusteringSorterTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static std::atomic<uint64_t> seq{0};
    temp_dir_ = fs::temp_directory_path() /
                ("rocksql_pax_sorter_test_" + std::to_string(::getpid()) + "_" +
                 std::to_string(seq.fetch_add(1)));
    fs::create_directories(temp_dir_);
  }

  void TearDown() override {
    std::error_code ec;
    fs::remove_all(temp_dir_, ec);
  }

  std::shared_ptr<TableCatalogEntry> MakeMetricsTable() {
    auto tbl = std::make_shared<TableCatalogEntry>();
    tbl->table_id = 42;
    tbl->storage_id = 42;
    tbl->table_name = "metrics";
    tbl->schema_version = 1;
    tbl->columns = {
        ColumnDef(101, "id", LogicalType{TypeId::INT8}, false),
        ColumnDef(102, "device", LogicalType{TypeId::TEXT}, true),
        ColumnDef(103, "ts", LogicalType{TypeId::INT8}, true),
        ColumnDef(104, "val", LogicalType{TypeId::FLOAT8}, true),
    };
    tbl->pk_col_indices = {0};
    return tbl;
  }

  static std::string EncodePk(uint32_t table_id, int64_t id) {
    const std::vector<Value> pk_vals = {Value::MakeInt8(id)};
    return KeyCodec::EncodeTableLogicalKey(table_id, pk_vals);
  }

  static PushedColumnPredicate MakePred(uint32_t col_id, ScanPredOp op,
                                        const Value& lo,
                                        const Value& hi = Value::Null()) {
    PushedColumnPredicate pred;
    pred.col_id = col_id;
    pred.op = op;
    pred.literal = lo;
    pred.literal_hi = hi;
    if (!lo.IsNull()) {
      KeyCodec::EncodeValueAsc(lo, &pred.encoded_lo);
    }
    if (!hi.IsNull()) {
      KeyCodec::EncodeValueAsc(hi, &pred.encoded_hi);
    }
    return pred;
  }

  fs::path temp_dir_;
};

TEST_F(PaxClusteringSorterTest, MultiColumnAscDescAndNullOrdering) {
  auto tbl = MakeMetricsTable();
  RootMemoryPool pool;

  // Sort by `(device ASC, ts DESC)`:
  //   - `device ASC` -> `"a" < "b" < NULL` (PostgreSQL `ASC NULLS LAST`)
  //   - `ts DESC`    -> `NULL < 300 < 200 < 100` (PostgreSQL `DESC NULLS FIRST`)
  PaxClusteringSortOptions sort_opts;
  sort_opts.order_by_col_ids = {102, 103};
  sort_opts.order_by_desc = {false, true};
  sort_opts.memory_pool = &pool;

  PaxClusteringSorter sorter(tbl, sort_opts);
  ASSERT_TRUE(sorter.Init().ok());

  struct InputRow {
    int64_t id;
    std::optional<std::string> device;
    std::optional<int64_t> ts;
    double val;
  };
  const std::vector<InputRow> rows = {
      {1, std::nullopt, 50, 1.0}, {2, "b", 100, 2.0},
      {3, "a", 100, 3.0},         {4, "a", std::nullopt, 4.0},
      {5, "a", 300, 5.0},         {6, "b", 200, 6.0},
      {7, "a", 200, 7.0},         {8, std::nullopt, std::nullopt, 8.0},
  };

  for (const InputRow& r : rows) {
    const std::string pk = EncodePk(tbl->table_id, r.id);
    const std::vector<Value> vals = {
        Value::MakeInt8(r.id),
        r.device.has_value() ? Value::MakeText(*r.device)
                             : Value::Null(LogicalType{TypeId::TEXT}),
        r.ts.has_value() ? Value::MakeInt8(*r.ts)
                         : Value::Null(LogicalType{TypeId::INT8}),
        Value::MakeFloat8(r.val),
    };
    ASSERT_TRUE(sorter.AppendRow(pk, /*commit_ts=*/10, vals).ok());
  }

  PaxWriterOptions writer_opts;
  writer_opts.row_group_target_rows = 3;  // Force multiple RowGroups (3+3+2).
  writer_opts.mini_block_rows = 2;
  writer_opts.order_by_col_ids = sort_opts.order_by_col_ids;
  writer_opts.order_by_desc = sort_opts.order_by_desc;
  writer_opts.is_sorted = true;

  const std::string seg_path = (temp_dir_ / "sorted_multi.pax").string();
  PaxSegmentWriter writer(tbl, /*segment_id=*/7, seg_path, writer_opts, &pool);
  ASSERT_TRUE(writer.Open().ok());
  ASSERT_TRUE(sorter.DrainTo(&writer).ok());
  EXPECT_FALSE(sorter.did_spill());
  EXPECT_EQ(sorter.total_rows(), rows.size());

  auto meta_res = writer.Finish();
  ASSERT_TRUE(meta_res.ok()) << meta_res.status().message();
  const PaxSegmentMeta& meta = meta_res.value();

  EXPECT_TRUE(meta.is_sorted);
  EXPECT_EQ(meta.order_by_col_id, 102u);
  EXPECT_EQ(meta.row_group_count, 3u);

  // Ascending bounds on `device` should be `["a", "b"]` (ignoring NULLs).
  std::string enc_a;
  std::string enc_b;
  KeyCodec::EncodeValueAsc(Value::MakeText("a"), &enc_a);
  KeyCodec::EncodeValueAsc(Value::MakeText("b"), &enc_b);
  EXPECT_EQ(meta.min_order_key, enc_a);
  EXPECT_EQ(meta.max_order_key, enc_b);

  auto reader_res = PaxSegmentReader::Open(seg_path, &pool);
  ASSERT_TRUE(reader_res.ok()) << reader_res.status().message();
  auto reader = std::move(reader_res).value();

  EXPECT_TRUE(reader->Footer().is_sorted);
  EXPECT_FALSE(reader->Footer().uses_ledger_commit_ts);
  EXPECT_EQ(reader->Footer().order_by_col_ids,
            (std::vector<uint32_t>{102, 103}));
  EXPECT_EQ(reader->Footer().order_by_desc, (std::vector<bool>{false, true}));

  // Decode all `id` values in physical segment order across RowGroups.
  std::vector<int64_t> emitted_ids;
  for (uint32_t rg = 0; rg < reader->RowGroupCount(); ++rg) {
    const RowGroupMeta& rg_meta = reader->RowGroup(rg);
    const uint32_t mb_count = rg_meta.MiniBlockCount();
    for (uint32_t mb = 0; mb < mb_count; ++mb) {
      const uint64_t mb_start =
          static_cast<uint64_t>(mb) * rg_meta.mini_block_rows;
      const uint32_t mb_rows = static_cast<uint32_t>(std::min<uint64_t>(
          rg_meta.mini_block_rows, rg_meta.row_count - mb_start));
      Vector id_vec(LogicalType{TypeId::INT8}, mb_rows);
      ASSERT_TRUE(reader
                      ->DecodeMiniBlockColumn(
                          rg, mb, 101, LogicalType{TypeId::INT8}, &id_vec)
                      .ok());
      for (uint32_t i = 0; i < mb_rows; ++i) {
        emitted_ids.push_back(id_vec.GetValue(i).GetInt8());
      }
    }
  }

  // Expected global order:
  //   ("a", NULL) -> id=4
  //   ("a", 300)  -> id=5
  //   ("a", 200)  -> id=7
  //   ("a", 100)  -> id=3
  //   ("b", 200)  -> id=6
  //   ("b", 100)  -> id=2
  //   (NULL, NULL)-> id=8
  //   (NULL, 50)  -> id=1
  const std::vector<int64_t> expected_ids = {4, 5, 7, 3, 6, 2, 8, 1};
  EXPECT_EQ(emitted_ids, expected_ids);

  reader->Close();
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);
}

TEST_F(PaxClusteringSorterTest,
       ForcedSpill4KiBParityOriginRemappingAndMemoryCleanup) {
  auto tbl = MakeMetricsTable();
  RootMemoryPool pool;
  SpillEngine spill_engine(temp_dir_.string());

  constexpr size_t kRowCount = 600;
  std::vector<uint32_t> order_cols = {103, 102};
  std::vector<bool> order_desc = {true, false};  // ts DESC, device ASC

  auto run_sort = [&](uint64_t budget_bytes, const std::string& spill_dir,
                      const std::string& out_name, bool use_batch,
                      std::vector<int64_t>* out_ids,
                      std::unordered_map<uint64_t, uint64_t>* out_origin_map,
                      bool* out_did_spill) {
    PaxClusteringSortOptions opts;
    opts.order_by_col_ids = order_cols;
    opts.order_by_desc = order_desc;
    opts.memory_budget_bytes = budget_bytes;
    opts.spill_dir = spill_dir;
    opts.spill_engine = spill_dir.empty() ? nullptr : &spill_engine;
    opts.memory_pool = &pool;

    PaxClusteringSorter sorter(tbl, opts);
    ASSERT_TRUE(sorter.Init().ok());

    if (!use_batch) {
      for (size_t i = 0; i < kRowCount; ++i) {
        const int64_t id = static_cast<int64_t>(i);
        const int64_t ts = static_cast<int64_t>((i * 73u + 17u) % 97u);
        const std::string dev = "dev_" + std::to_string(i % 13u);
        const std::string pk = EncodePk(tbl->table_id, id);
        const std::vector<Value> vals = {
            Value::MakeInt8(id),
            (i % 19u == 0) ? Value::Null(LogicalType{TypeId::TEXT})
                           : Value::MakeText(dev),
            (i % 29u == 0) ? Value::Null(LogicalType{TypeId::INT8})
                           : Value::MakeInt8(ts),
            Value::MakeFloat8(static_cast<double>(i) * 0.5),
        };
        const PaxSortRowOrigin origin{static_cast<uint32_t>(i % 3u),
                                      static_cast<uint64_t>(1000u + i)};
        ASSERT_TRUE(
            sorter.AppendRow(pk, /*commit_ts=*/50 + i, vals, origin).ok());
      }
    } else {
      constexpr size_t kBatchSize = 64;
      for (size_t base = 0; base < kRowCount; base += kBatchSize) {
        const size_t n = std::min(kBatchSize, kRowCount - base);
        const std::vector<LogicalType> chunk_types = {
            LogicalType{TypeId::INT8}, LogicalType{TypeId::TEXT},
            LogicalType{TypeId::INT8}, LogicalType{TypeId::FLOAT8}};
        DataChunk chunk;
        chunk.Initialize(chunk_types, n);
        std::vector<std::string> pk_storage;
        std::vector<std::string_view> pk_views;
        std::vector<uint64_t> ts_vec;
        std::vector<PaxSortRowOrigin> origins;
        pk_storage.reserve(n);
        pk_views.reserve(n);
        ts_vec.reserve(n);
        origins.reserve(n);

        for (size_t j = 0; j < n; ++j) {
          const size_t i = base + j;
          const int64_t id = static_cast<int64_t>(i);
          const int64_t ts = static_cast<int64_t>((i * 73u + 17u) % 97u);
          const std::string dev = "dev_" + std::to_string(i % 13u);

          chunk.data(0).SetValue(j, Value::MakeInt8(id));
          if (i % 19u == 0) {
            chunk.data(1).SetNull(j);
          } else {
            chunk.data(1).SetValue(j, Value::MakeText(dev));
          }
          if (i % 29u == 0) {
            chunk.data(2).SetNull(j);
          } else {
            chunk.data(2).SetValue(j, Value::MakeInt8(ts));
          }
          chunk.data(3).SetValue(
              j, Value::MakeFloat8(static_cast<double>(i) * 0.5));

          pk_storage.push_back(EncodePk(tbl->table_id, id));
          pk_views.push_back(pk_storage.back());
          ts_vec.push_back(50u + i);
          origins.push_back(PaxSortRowOrigin{static_cast<uint32_t>(i % 3u),
                                             static_cast<uint64_t>(1000u + i)});
        }
        chunk.SetCardinality(n);
        ASSERT_TRUE(sorter.AppendBatch(chunk, pk_views, ts_vec, origins).ok());
      }
    }

    PaxWriterOptions wopts;
    wopts.row_group_target_rows = 128;
    wopts.mini_block_rows = 64;
    wopts.order_by_col_ids = order_cols;
    wopts.order_by_desc = order_desc;
    wopts.is_sorted = true;

    const std::string path = (temp_dir_ / out_name).string();
    PaxSegmentWriter writer(tbl, /*segment_id=*/99, path, wopts, &pool);
    ASSERT_TRUE(writer.Open().ok());

    ASSERT_TRUE(sorter
                    .DrainTo(&writer,
                             [&](PaxSortRowOrigin origin, uint64_t new_gid) {
                               const uint64_t packed =
                                   (static_cast<uint64_t>(origin.src_seg_idx)
                                    << 32) |
                                   origin.src_gid;
                               (*out_origin_map)[packed] = new_gid;
                             })
                    .ok());
    *out_did_spill = sorter.did_spill();
    EXPECT_EQ(sorter.total_rows(), kRowCount);

    auto meta_res = writer.Finish();
    ASSERT_TRUE(meta_res.ok());
    // Even though `ts` is sorted DESC, `min_order_key <= max_order_key` must
    // always be MemComparable ASCENDING bounds (`0` .. `96`).
    std::string enc_min;
    std::string enc_max;
    KeyCodec::EncodeValueAsc(Value::MakeInt8(0), &enc_min);
    KeyCodec::EncodeValueAsc(Value::MakeInt8(96), &enc_max);
    EXPECT_EQ(meta_res.value().order_by_col_id, 103u);
    EXPECT_EQ(meta_res.value().min_order_key, enc_min);
    EXPECT_EQ(meta_res.value().max_order_key, enc_max);

    auto reader_res = PaxSegmentReader::Open(path, &pool);
    ASSERT_TRUE(reader_res.ok());
    auto reader = std::move(reader_res).value();
    for (uint32_t rg = 0; rg < reader->RowGroupCount(); ++rg) {
      const RowGroupMeta& rg_meta = reader->RowGroup(rg);
      for (uint32_t mb = 0; mb < rg_meta.MiniBlockCount(); ++mb) {
        const uint64_t mb_start =
            static_cast<uint64_t>(mb) * rg_meta.mini_block_rows;
        const uint32_t mb_rows = static_cast<uint32_t>(std::min<uint64_t>(
            rg_meta.mini_block_rows, rg_meta.row_count - mb_start));
        Vector id_vec(LogicalType{TypeId::INT8}, mb_rows);
        ASSERT_TRUE(reader
                        ->DecodeMiniBlockColumn(
                            rg, mb, 101, LogicalType{TypeId::INT8}, &id_vec)
                        .ok());
        for (uint32_t r = 0; r < mb_rows; ++r) {
          out_ids->push_back(id_vec.GetValue(r).GetInt8());
        }
      }
    }
    reader->Close();
  };

  std::vector<int64_t> mem_ids;
  std::unordered_map<uint64_t, uint64_t> mem_origins;
  bool mem_spilled = false;
  run_sort(/*budget_bytes=*/64ULL * 1024ULL * 1024ULL, /*spill_dir=*/"",
           "mem.pax", /*use_batch=*/false, &mem_ids, &mem_origins,
           &mem_spilled);
  EXPECT_FALSE(mem_spilled);
  EXPECT_EQ(mem_ids.size(), kRowCount);
  EXPECT_EQ(mem_origins.size(), kRowCount);
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);

  // Forced 4 KiB budget triggers multiple external spill runs via `AppendBatch`.
  std::vector<int64_t> spill_ids;
  std::unordered_map<uint64_t, uint64_t> spill_origins;
  bool did_spill = false;
  run_sort(/*budget_bytes=*/4096ULL, (temp_dir_ / "spill").string(),
           "spill.pax", /*use_batch=*/true, &spill_ids, &spill_origins,
           &did_spill);
  EXPECT_TRUE(did_spill);
  EXPECT_EQ(spill_ids, mem_ids);
  EXPECT_EQ(spill_origins, mem_origins);

  // Verify every origin maps to the exact emitted position of its `id`.
  for (size_t pos = 0; pos < spill_ids.size(); ++pos) {
    const uint64_t i = static_cast<uint64_t>(spill_ids[pos]);
    const uint64_t packed = ((i % 3u) << 32) | (1000u + i);
    ASSERT_TRUE(spill_origins.contains(packed));
    EXPECT_EQ(spill_origins.at(packed), pos);
  }

  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);
}

TEST_F(PaxClusteringSorterTest, UsesLedgerCommitTsZeroDiskOverheadAndZeroIo) {
  auto tbl = MakeMetricsTable();
  RootMemoryPool pool;

  PaxWriterOptions wopts;
  wopts.row_group_target_rows = 32;
  wopts.mini_block_rows = 16;
  wopts.uses_ledger_commit_ts = true;

  const std::string path = (temp_dir_ / "ledger_seg.pax").string();
  PaxSegmentWriter writer(tbl, /*segment_id=*/55, path, wopts, &pool);
  ASSERT_TRUE(writer.Open().ok());

  for (int64_t i = 0; i < 40; ++i) {
    const std::string pk = EncodePk(tbl->table_id, i);
    const std::vector<Value> vals = {Value::MakeInt8(i), Value::MakeText("d1"),
                                     Value::MakeInt8(i * 10),
                                     Value::MakeFloat8(1.25)};
    // Arbitrary per-row commit_ts must be ignored when `uses_ledger_commit_ts`.
    ASSERT_TRUE(writer.AppendRow(pk, /*commit_ts=*/999999, vals).ok());
  }

  auto meta_res = writer.Finish();
  ASSERT_TRUE(meta_res.ok());
  EXPECT_EQ(meta_res.value().min_commit_ts, 0u);
  EXPECT_EQ(meta_res.value().max_commit_ts, 0u);
  EXPECT_TRUE(meta_res.value().footer.uses_ledger_commit_ts);

  auto reader_res = PaxSegmentReader::Open(path, &pool);
  ASSERT_TRUE(reader_res.ok());
  auto reader = std::move(reader_res).value();
  EXPECT_TRUE(reader->Footer().uses_ledger_commit_ts);

  // Confirm `kSystemCommitTsColId` is completely absent on disk in every RG.
  for (uint32_t rg = 0; rg < reader->RowGroupCount(); ++rg) {
    EXPECT_EQ(reader->FindColumn(rg, kSystemCommitTsColId), nullptr);
    EXPECT_NE(reader->FindColumn(rg, kSystemPkColId), nullptr);

    for (uint32_t mb = 0; mb < reader->RowGroup(rg).MiniBlockCount(); ++mb) {
      std::vector<uint64_t> ts_out;
      uint64_t bytes_read = 0;
      ASSERT_TRUE(reader
                      ->DecodeMiniBlockCommitTs(rg, mb, &ts_out, &bytes_read,
                                                nullptr,
                                                /*ledger_commit_ts=*/777)
                      .ok());
      EXPECT_EQ(bytes_read, 0u);
      ASSERT_FALSE(ts_out.empty());
      for (uint64_t ts : ts_out) {
        EXPECT_EQ(ts, 777u);
      }
    }
  }

  reader->Close();
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);
}

TEST_F(PaxClusteringSorterTest, SegmentAndPreOpenLedgerPruningWithNullSafety) {
  auto tbl = MakeMetricsTable();
  RootMemoryPool pool;

  // Write a sorted segment on `ts DESC` with values `{10, 20, 30}` plus NULLs.
  PaxClusteringSortOptions sort_opts;
  sort_opts.order_by_col_ids = {103};
  sort_opts.order_by_desc = {true};
  PaxClusteringSorter sorter(tbl, sort_opts);
  ASSERT_TRUE(sorter.Init().ok());

  const std::vector<std::optional<int64_t>> ts_vals = {std::nullopt, 10, 20,
                                                       30};
  for (size_t i = 0; i < ts_vals.size(); ++i) {
    const int64_t id = static_cast<int64_t>(i + 1);
    const std::string pk = EncodePk(tbl->table_id, id);
    const std::vector<Value> row = {
        Value::MakeInt8(id),
        Value::MakeText("d"),
        ts_vals[i].has_value() ? Value::MakeInt8(*ts_vals[i])
                               : Value::Null(LogicalType{TypeId::INT8}),
        Value::MakeFloat8(0.0),
    };
    ASSERT_TRUE(sorter.AppendRow(pk, 1, row).ok());
  }

  PaxWriterOptions wopts;
  wopts.row_group_target_rows = 2;  // 2 RowGroups: [NULL, 30] and [20, 10]
  wopts.order_by_col_ids = {103};
  wopts.order_by_desc = {true};
  wopts.is_sorted = true;

  const std::string path = (temp_dir_ / "prune_seg.pax").string();
  PaxSegmentWriter writer(tbl, /*segment_id=*/11, path, wopts, &pool);
  ASSERT_TRUE(writer.Open().ok());
  ASSERT_TRUE(sorter.DrainTo(&writer).ok());
  auto meta_res = writer.Finish();
  ASSERT_TRUE(meta_res.ok());
  const PaxSegmentMeta& meta = meta_res.value();

  auto reader_res = PaxSegmentReader::Open(path, &pool);
  ASSERT_TRUE(reader_res.ok());
  auto reader = std::move(reader_res).value();

  // 1. Opened segment pruning (`CanPruneSegment`):
  //    Range `[10, 30]` + 1 NULL row.
  const auto pred_gt_30 = MakePred(103, ScanPredOp::GT, Value::MakeInt8(30));
  const auto pred_eq_20 = MakePred(103, ScanPredOp::EQ, Value::MakeInt8(20));
  const auto pred_lt_10 = MakePred(103, ScanPredOp::LT, Value::MakeInt8(10));
  const auto pred_is_null = MakePred(103, ScanPredOp::IS_NULL, Value::Null());
  const auto pred_other_col =
      MakePred(101, ScanPredOp::GT, Value::MakeInt8(999));

  EXPECT_EQ(reader->CanPruneSegment({&pred_gt_30, 1}, {}, tbl.get()),
            ZoneMapPruneResult::PRUNED_BY_PREDICATE);
  EXPECT_EQ(reader->CanPruneSegment({&pred_lt_10, 1}, {}, tbl.get()),
            ZoneMapPruneResult::PRUNED_BY_PREDICATE);
  EXPECT_EQ(reader->CanPruneSegment({&pred_eq_20, 1}, {}, tbl.get()),
            ZoneMapPruneResult::KEEP);
  // NULL exists in RG 0 -> MUST NOT prune `IS NULL`.
  EXPECT_EQ(reader->CanPruneSegment({&pred_is_null, 1}, {}, tbl.get()),
            ZoneMapPruneResult::KEEP);
  // Predicate on non-leading column `id` (101) is not pruned at segment level.
  EXPECT_EQ(reader->CanPruneSegment({&pred_other_col, 1}, {}, tbl.get()),
            ZoneMapPruneResult::KEEP);

  // 2. Pre-open ledger pruning (`CanPruneSortedSegmentByLedgerBounds`):
  PaxLedgerEntry ledger_entry;
  ledger_entry.is_sorted = meta.is_sorted;
  ledger_entry.order_by_col_id = meta.order_by_col_id;  // 103 (`ts`)
  ledger_entry.min_order_key = meta.min_order_key;
  ledger_entry.max_order_key = meta.max_order_key;

  EXPECT_EQ(PaxSegmentReader::CanPruneSortedSegmentByLedgerBounds(
                ledger_entry, {&pred_gt_30, 1}),
            ZoneMapPruneResult::PRUNED_BY_PREDICATE);
  EXPECT_EQ(PaxSegmentReader::CanPruneSortedSegmentByLedgerBounds(
                ledger_entry, {&pred_lt_10, 1}),
            ZoneMapPruneResult::PRUNED_BY_PREDICATE);
  EXPECT_EQ(PaxSegmentReader::CanPruneSortedSegmentByLedgerBounds(
                ledger_entry, {&pred_eq_20, 1}),
            ZoneMapPruneResult::KEEP);
  // Pre-open ledger pruning NEVER prunes `IS NULL` (NULL-safety invariant).
  EXPECT_EQ(PaxSegmentReader::CanPruneSortedSegmentByLedgerBounds(
                ledger_entry, {&pred_is_null, 1}),
            ZoneMapPruneResult::KEEP);
  // Predicate targeting another column (`id = 101`, e.g. after online
  // `ALTER TABLE SET (columnar_order_by = 'id')`) MUST NOT prune against
  // `ts` (`103`) bounds!
  EXPECT_EQ(PaxSegmentReader::CanPruneSortedSegmentByLedgerBounds(
                ledger_entry, {&pred_other_col, 1}),
            ZoneMapPruneResult::KEEP);

  // Runtime Filter on `ts` (`103`) outside `[10, 30]` prunes pre-open!
  PushedRuntimeFilter rf;
  rf.col_id = 103;
  std::string rf_min;
  std::string rf_max;
  KeyCodec::EncodeValueAsc(Value::MakeInt8(100), &rf_min);
  KeyCodec::EncodeValueAsc(Value::MakeInt8(200), &rf_max);
  rf.encoded_min_key = rf_min;
  rf.encoded_max_key = rf_max;
  EXPECT_EQ(PaxSegmentReader::CanPruneSortedSegmentByLedgerBounds(ledger_entry,
                                                                  {}, {&rf, 1}),
            ZoneMapPruneResult::PRUNED_BY_RUNTIME_FILTER);

  reader->Close();
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
