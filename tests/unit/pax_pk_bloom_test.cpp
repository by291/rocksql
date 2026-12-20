// =============================================================================
// tests/unit/pax_pk_bloom_test.cpp — Blocked PK Bloom, Reader Lookup & Cold
//                                    Segment Builder Unit Tests
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/pax_segment_ledger.hpp"
#include "columnar/columnar_manager.hpp"
#include "columnar/pax_pk_bloom.hpp"
#include "columnar/pax_segment_reader.hpp"
#include "columnar/pax_segment_writer.hpp"
#include "common/base/config.hpp"
#include "common/types/value.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

std::string MakeTempDir(std::string_view tag) {
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  fs::path p = fs::temp_directory_path() /
               ("rocksql_pax_pk_bloom_" + std::string(tag) + "_" +
                std::to_string(now));
  fs::create_directories(p);
  return p.string();
}

std::string EncodeIntPk(int64_t id) {
  std::string pk;
  KeyCodec::EncodeValueAsc(Value::MakeInt8(id), &pk);
  return pk;
}

std::shared_ptr<TableCatalogEntry> MakeTestTable(uint32_t table_id,
                                                 uint32_t storage_id,
                                                 uint64_t artifact_id) {
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = table_id;
  tbl->storage_id = storage_id;
  tbl->schema_name = "public";
  tbl->table_name = "tiered_child";
  tbl->schema_version = 1;
  tbl->columnar_mode = ColumnarStorageMode::TIERED;
  tbl->storage_tier = PartitionStorageTier::COLD;
  tbl->pax_ledger_artifact_id = artifact_id;
  tbl->columns = {
      ColumnDef(1, "id", LogicalType{TypeId::INT8}, /*nullable=*/false),
      ColumnDef(2, "val", LogicalType{TypeId::TEXT}, /*nullable=*/true),
      ColumnDef(3, "score", LogicalType{TypeId::INT4}, /*nullable=*/true),
  };
  tbl->pk_col_indices = {0};
  return tbl;
}

TEST(PaxPkBloomTest, ZeroFalseNegativesAndLowFalsePositiveRateOn100KKeys) {
  constexpr size_t kNumKeys = 100'000;
  std::vector<std::string> present_keys;
  present_keys.reserve(kNumKeys);
  for (size_t i = 0; i < kNumKeys; ++i) {
    present_keys.push_back(EncodeIntPk(static_cast<int64_t>(i * 2)));
  }

  std::vector<std::string_view> views;
  views.reserve(kNumKeys);
  for (const std::string& k : present_keys) {
    views.push_back(k);
  }

  PaxPkBloomFilter bloom = PaxPkBloomFilter::Build(views);
  EXPECT_FALSE(bloom.Empty());
  EXPECT_EQ(bloom.MemoryBytes(),
            PaxPkBloomFilter::ComputeRequiredBytes(kNumKeys));
  EXPECT_EQ(bloom.MemoryBytes() % PaxPkBloomFilter::kBlockBytes, 0u);

  // 1. Strict 0% false negatives across all 100,000 inserted keys.
  for (const std::string& k : present_keys) {
    ASSERT_TRUE(bloom.MayContain(k));
  }

  // 2. False positive rate strictly < 2% across 100,000 disjoint absent keys.
  size_t false_positives = 0;
  for (size_t i = 0; i < kNumKeys; ++i) {
    const std::string absent = EncodeIntPk(static_cast<int64_t>(i * 2 + 1));
    if (bloom.MayContain(absent)) {
      ++false_positives;
    }
  }
  const double fp_rate =
      static_cast<double>(false_positives) / static_cast<double>(kNumKeys);
  EXPECT_LT(fp_rate, 0.02) << "false_positives=" << false_positives;

  // 3. Empty filter edge case.
  PaxPkBloomFilter empty;
  EXPECT_TRUE(empty.Empty());
  EXPECT_EQ(empty.MemoryBytes(), 0u);
  EXPECT_FALSE(empty.MayContain(present_keys[0]));
}

TEST(PaxPkBloomTest, LazyBuildMemoryAccountingBudgetDenialAndSchemaEvolution) {
  const std::string dir = MakeTempDir("reader_lookup");
  const std::string pax_path = (fs::path(dir) / "seg_1.pax").string();

  auto tbl = MakeTestTable(/*table_id=*/10, /*storage_id=*/10,
                           /*artifact_id=*/100);

  PaxWriterOptions wopts;
  wopts.row_group_target_rows = 256;
  wopts.mini_block_rows = 64;
  wopts.uses_ledger_commit_ts = true;
  PaxSegmentWriter writer(tbl, /*segment_id=*/1, pax_path, wopts);
  ASSERT_TRUE(writer.Open().ok());

  for (int64_t i = 100; i < 600; ++i) {
    const std::vector<Value> row = {
        Value::MakeInt8(i),
        Value::MakeText("row_" + std::to_string(i)),
        Value::MakeInt4(static_cast<int32_t>(i * 10)),
    };
    ASSERT_TRUE(writer.AppendRow(EncodeIntPk(i), /*commit_ts=*/0, row).ok());
  }
  auto meta_res = writer.Finish();
  ASSERT_TRUE(meta_res.ok());

  // Evolve schema with an O(1) added column (`col_id = 4`, default `"added"`).
  auto evolved_tbl = std::make_shared<TableCatalogEntry>(*tbl);
  evolved_tbl->schema_version = 2;
  ColumnDef tag_col(4, "tag", LogicalType{TypeId::TEXT}, /*nullable=*/false);
  tag_col.missing_default_value = Value::MakeText("added");
  evolved_tbl->columns.push_back(std::move(tag_col));

  // 1. Normal pool: out-of-range lookup skips Bloom build; in-range builds it.
  RootMemoryPool pool;
  {
    auto reader_res = PaxSegmentReader::Open(pax_path, &pool);
    ASSERT_TRUE(reader_res.ok());
    auto reader = std::move(reader_res).value();

    ASSERT_TRUE(reader->PkRange().has_value());
    EXPECT_EQ(reader->PkRange()->min_pk, EncodeIntPk(100));
    EXPECT_EQ(reader->PkRange()->max_pk, EncodeIntPk(599));
    EXPECT_FALSE(reader->HasPkBloom());

    // Out-of-range key is rejected by segment PK ZoneMap without building Bloom.
    auto oor = reader->LookupRowByPk(*evolved_tbl, EncodeIntPk(50),
                                     /*read_ts=*/10, /*ledger_commit_ts=*/5);
    ASSERT_TRUE(oor.ok());
    EXPECT_FALSE(oor.value().found);
    EXPECT_FALSE(reader->HasPkBloom());

    // In-range hit lazily builds Bloom, reserves under COLUMNAR_CACHE, and
    // decodes selectively including the evolved column's missing default.
    const std::vector<uint32_t> needed = {1, 3};
    auto hit = reader->LookupRowByPk(*evolved_tbl, EncodeIntPk(345),
                                     /*read_ts=*/10, /*ledger_commit_ts=*/5,
                                     needed);
    ASSERT_TRUE(hit.ok());
    ASSERT_TRUE(hit.value().found);
    EXPECT_TRUE(reader->HasPkBloom());
    EXPECT_FALSE(reader->PkBloomBudgetDenied());
    EXPECT_GT(reader->PkBloomMemoryBytes(), 0u);
    EXPECT_GE(pool.ColumnarCacheBytes(), reader->PkBloomMemoryBytes());
    ASSERT_EQ(hit.value().values.size(), 2u);
    EXPECT_EQ(hit.value().values[0].GetText(), "row_345");
    EXPECT_EQ(hit.value().values[1].GetText(), "added");
    EXPECT_EQ(hit.value().commit_ts, 5u);

    // Pre-commit snapshot (`read_ts < ledger_commit_ts`) sees nothing.
    auto pre = reader->LookupRowByPk(*evolved_tbl, EncodeIntPk(345),
                                     /*read_ts=*/4, /*ledger_commit_ts=*/5);
    ASSERT_TRUE(pre.ok());
    EXPECT_FALSE(pre.value().found);
  }
  EXPECT_EQ(pool.ColumnarCacheBytes(), 0u);

  // 2. Tight memory pool rejecting Bloom reservation degrades cleanly.
  RootMemoryPool tight_pool(/*max_query_memory_bytes=*/64,
                            /*oltp_shield_bytes=*/0);
  {
    auto reader_res = PaxSegmentReader::Open(pax_path, &tight_pool);
    ASSERT_TRUE(reader_res.ok());
    auto reader = std::move(reader_res).value();

    const std::vector<uint32_t> needed = {0, 1};
    auto hit = reader->LookupRowByPk(*evolved_tbl, EncodeIntPk(250),
                                     /*read_ts=*/10, /*ledger_commit_ts=*/5,
                                     needed);
    ASSERT_TRUE(hit.ok());
    ASSERT_TRUE(hit.value().found);
    EXPECT_FALSE(reader->HasPkBloom());
    EXPECT_TRUE(reader->PkBloomBudgetDenied());
    EXPECT_EQ(hit.value().values[0].GetInt8(), 250);
    EXPECT_EQ(hit.value().values[1].GetText(), "row_250");
  }
  EXPECT_EQ(tight_pool.ColumnarCacheBytes(), 0u);

  std::error_code ec;
  fs::remove_all(dir, ec);
}

TEST(PaxPkBloomTest,
     LookupColdRowByPkAndColdSegmentBuildersParityWithPatchAndFallback) {
  const std::string dir = MakeTempDir("manager_lookup");
  auto engine_res = RocksEngine::Open(dir);
  ASSERT_TRUE(engine_res.ok());
  auto engine = std::move(engine_res).value();

  auto txn_mgr = std::make_unique<TxnManager>(engine.get(), /*sync_wal=*/false);
  ASSERT_TRUE(txn_mgr->init_status().ok());

  auto catalog_res = Catalog::Load(engine.get(), /*sync_wal=*/false);
  ASSERT_TRUE(catalog_res.ok());
  auto catalog = std::move(catalog_res).value();

  PaxSegmentLedger* ledger = catalog->pax_segment_ledger();
  txn_mgr->SetPaxLedgerCallbacks(
      [ledger](std::span<const StagedPaxSegmentOp> ops, uint64_t commit_ts,
               StorageWriteBatch* batch) -> Status {
        return ledger->StageOpsIntoBatch(ops, commit_ts, batch);
      },
      [ledger](std::span<const StagedPaxSegmentOp> ops, uint64_t commit_ts) {
        ledger->PublishCommittedOps(ops, commit_ts);
      });
  RootMemoryPool pool;
  ColumnarManager mgr(engine.get(), txn_mgr.get(), catalog.get(), &pool,
                      /*scheduler=*/nullptr);

  const uint32_t hot_sid = 500;
  const uint32_t patch_sid = 501;
  const uint64_t artifact_id = 77;
  auto tbl = MakeTestTable(/*table_id=*/42, /*storage_id=*/patch_sid,
                           artifact_id);

  // 1. Populate initial hot rows into `0x01[hot_sid]` at commit_ts = 5.
  {
    StorageWriteBatch batch = engine->NewWriteBatch();
    for (int64_t i = 1; i <= 40; ++i) {
      std::string key = KeyCodec::EncodeTablePrefix(hot_sid);
      key.append(EncodeIntPk(i));
      const std::vector<Value> row = {
          Value::MakeInt8(i),
          Value::MakeText("v1_" + std::to_string(i)),
          Value::MakeInt4(static_cast<int32_t>(i)),
      };
      batch.PutUdt(key, /*ts=*/5, RowCodec::EncodeLiveRow(1, row));
    }
    ASSERT_TRUE(engine->WriteBatch(&batch, /*sync_wal=*/true).ok());
  }

  // 2. Build multi-segment cold `.pax` files (`target_segment_rows = 15` -> 3
  //    segments) via `BuildColdSegmentsFromRowStore()` and register them.
  uint64_t next_seg_id = 1;
  ColdSegmentBuildOptions build_opts;
  build_opts.target_segment_rows = 15;
  auto built_res = mgr.BuildColdSegmentsFromRowStore(
      tbl, hot_sid, artifact_id, /*snapshot_ts=*/5, &next_seg_id, build_opts);
  ASSERT_TRUE(built_res.ok()) << built_res.status().message();
  ASSERT_EQ(built_res.value().size(), 3u);

  {
    auto reg_txn = txn_mgr->Begin();
    for (const BuiltColdSegment& seg : built_res.value()) {
      StagedPaxSegmentOp op;
      op.op = PaxLedgerOpKind::REGISTER_SEGMENT;
      op.artifact_id = artifact_id;
      op.segment_id = seg.segment_id;
      op.table_id = tbl->table_id;
      op.storage_id = patch_sid;
      op.pax_filename = seg.pax_filename;
      op.row_count = seg.meta.total_rows;
      op.file_size_bytes = seg.meta.file_size_bytes;
      op.uses_ledger_commit_ts = true;
      op.schema_version = tbl->schema_version;
      reg_txn->ddl_journal().RecordPaxSegmentOp(std::move(op));
    }
    ASSERT_TRUE(reg_txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr->Commit(reg_txn.get(), catalog.get()).ok());
  }

  // 3. Apply `S_patch` mutations: update id=10, cold-tombstone id=20, insert
  //    new id=100.
  {
    auto dml_txn = txn_mgr->Begin();
    auto put_patch = [&](int64_t id, std::string payload, WriteIntent intent) {
      std::string key = KeyCodec::EncodeTablePrefix(patch_sid);
      key.append(EncodeIntPk(id));
      ASSERT_TRUE(dml_txn->BufferPut(std::move(key), std::move(payload), intent)
                      .ok());
    };

    const std::vector<Value> row10 = {Value::MakeInt8(10),
                                      Value::MakeText("patched_10"),
                                      Value::MakeInt4(999)};
    put_patch(10, RowCodec::EncodeLiveRow(1, row10),
              WriteIntent::UPDATE_OR_DELETE);
    put_patch(20, std::string(RowCodec::ColdPatchTombstoneView()),
              WriteIntent::COLD_DELETE);
    const std::vector<Value> row100 = {Value::MakeInt8(100),
                                       Value::MakeText("new_100"),
                                       Value::MakeInt4(1000)};
    put_patch(100, RowCodec::EncodeLiveRow(1, row100), WriteIntent::INSERT);
    ASSERT_TRUE(dml_txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr->Commit(dml_txn.get(), catalog.get()).ok());
  }

  // 4. Probe `LookupColdRowByPk()` across cold `.pax`, `S_patch`, tombstone,
  //    absent key, and in-flight RYOW statement writes.
  {
    auto rtxn = txn_mgr->Begin();
    const uint64_t rts = rtxn->read_ts();
    const std::vector<uint32_t> needed = {1, 2};

    auto r_cold =
        mgr.LookupColdRowByPk(*tbl, rtxn.get(), rts, EncodeIntPk(35), needed);
    ASSERT_TRUE(r_cold.ok());
    EXPECT_EQ(r_cold.value().status, ColdPkLookupStatus::FOUND_IN_COLD_PAX);
    EXPECT_EQ(r_cold.value().decoded_needed[0].GetText(), "v1_35");
    EXPECT_EQ(r_cold.value().decoded_needed[1].GetInt4(), 35);

    auto r_patch =
        mgr.LookupColdRowByPk(*tbl, rtxn.get(), rts, EncodeIntPk(10), needed);
    ASSERT_TRUE(r_patch.ok());
    EXPECT_EQ(r_patch.value().status, ColdPkLookupStatus::FOUND_IN_PATCH);
    EXPECT_EQ(r_patch.value().decoded_needed[0].GetText(), "patched_10");
    EXPECT_EQ(r_patch.value().decoded_needed[1].GetInt4(), 999);

    auto r_tomb =
        mgr.LookupColdRowByPk(*tbl, rtxn.get(), rts, EncodeIntPk(20), needed);
    ASSERT_TRUE(r_tomb.ok());
    EXPECT_EQ(r_tomb.value().status, ColdPkLookupStatus::TOMBSTONED_IN_PATCH);

    auto r_new =
        mgr.LookupColdRowByPk(*tbl, rtxn.get(), rts, EncodeIntPk(100), needed);
    ASSERT_TRUE(r_new.ok());
    EXPECT_EQ(r_new.value().status, ColdPkLookupStatus::FOUND_IN_PATCH);
    EXPECT_EQ(r_new.value().decoded_needed[0].GetText(), "new_100");

    auto r_miss =
        mgr.LookupColdRowByPk(*tbl, rtxn.get(), rts, EncodeIntPk(999), needed);
    ASSERT_TRUE(r_miss.ok());
    EXPECT_EQ(r_miss.value().status, ColdPkLookupStatus::NOT_FOUND);

    // Same-statement RYOW tombstone masks cold row id=35 when
    // `include_statement == true`, but stays hidden when `false`.
    std::string k35 = KeyCodec::EncodeTablePrefix(patch_sid);
    k35.append(EncodeIntPk(35));
    ASSERT_TRUE(
        rtxn->BufferPut(k35, std::string(RowCodec::ColdPatchTombstoneView()),
                        WriteIntent::COLD_DELETE)
            .ok());

    auto r_no_stmt = mgr.LookupColdRowByPk(*tbl, rtxn.get(), rts,
                                           EncodeIntPk(35), needed,
                                           /*include_statement=*/false);
    ASSERT_TRUE(r_no_stmt.ok());
    EXPECT_EQ(r_no_stmt.value().status, ColdPkLookupStatus::FOUND_IN_COLD_PAX);

    auto r_with_stmt = mgr.LookupColdRowByPk(*tbl, rtxn.get(), rts,
                                             EncodeIntPk(35), needed,
                                             /*include_statement=*/true);
    ASSERT_TRUE(r_with_stmt.ok());
    EXPECT_EQ(r_with_stmt.value().status,
              ColdPkLookupStatus::TOMBSTONED_IN_PATCH);
  }

  // 5. Re-compact via `BuildColdSegmentsFromColdMerged()` with forced streaming
  //    fallback (`max_in_memory_patch_bytes = 1`) and verify merged row set
  //    (40 initial - 1 deleted + 1 inserted = 40 rows, with id=10 updated).
  const uint64_t snap_ts = txn_mgr->CurrentTimestamp();
  ColdSegmentBuildOptions merge_opts;
  merge_opts.target_segment_rows = 1000;
  merge_opts.max_in_memory_patch_bytes = 1;  // Force O(1)-RAM probe path.
  auto merged_res = mgr.BuildColdSegmentsFromColdMerged(
      tbl, patch_sid, artifact_id, snap_ts, &next_seg_id, merge_opts);
  ASSERT_TRUE(merged_res.ok()) << merged_res.status().message();
  ASSERT_EQ(merged_res.value().size(), 1u);
  EXPECT_EQ(merged_res.value()[0].meta.total_rows, 40u);

  auto merged_reader_res =
      PaxSegmentReader::Open(merged_res.value()[0].full_path, &pool);
  ASSERT_TRUE(merged_reader_res.ok());
  auto merged_reader = std::move(merged_reader_res).value();

  const std::vector<uint32_t> needed = {1};
  auto m10 = merged_reader->LookupRowByPk(*tbl, EncodeIntPk(10), snap_ts,
                                          snap_ts, needed);
  ASSERT_TRUE(m10.ok());
  ASSERT_TRUE(m10.value().found);
  EXPECT_EQ(m10.value().values[0].GetText(), "patched_10");

  auto m20 = merged_reader->LookupRowByPk(*tbl, EncodeIntPk(20), snap_ts,
                                          snap_ts, needed);
  ASSERT_TRUE(m20.ok());
  EXPECT_FALSE(m20.value().found);

  auto m100 = merged_reader->LookupRowByPk(*tbl, EncodeIntPk(100), snap_ts,
                                           snap_ts, needed);
  ASSERT_TRUE(m100.ok());
  ASSERT_TRUE(m100.value().found);
  EXPECT_EQ(m100.value().values[0].GetText(), "new_100");

  merged_reader.reset();
  mgr.Stop();
  txn_mgr.reset();
  catalog.reset();
  engine.reset();

  std::error_code ec;
  fs::remove_all(dir, ec);
}

}  // namespace
}  // namespace rocksql
