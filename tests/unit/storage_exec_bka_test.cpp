// =============================================================================
// tests/unit/storage_exec_bka_test.cpp — Storage & Exec Tests
// =============================================================================
//
// Verifies storage-execution synergy deliverables in isolation:
//   - Task 1: `cf_data` MVCC prefix Bloom filter (`MvccLogicalKeyPrefixTransform`),
//     `NewDataIterator` (`total_order_seek = true`) vs `NewPointDataIterator`,
//     and MVCC/RYOW/SSI-safe `Transaction::MultiGet()`.
//   - Task 2: Batched `PhysicalIndexScan` & `PhysicalMultiIndexScan` lookups
//     and chunk-level `BKA-INLJ` (`IndexNestedLoopProbeOp`).
//   - Task 3: `DecodeLiveRowColumnsToChunk`, PK-prefix Min/Max RF range
//     narrowing, and two-stage late materialization (`RF` + fused pure
//     `PhysicalFilter`) in `PhysicalSeqScan`.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <rocksdb/options.h>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/operators/join_operators.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/pipeline.hpp"
#include "execution/runtime_filter.hpp"
#include "execution/tuple_utils.hpp"
#include "plan/physical_plan.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"
#include "storage/row_codec.hpp"
#include "tests/common/test_temp_dir.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

std::string MakeLiveRow(int32_t id, const std::string& payload) {
  std::vector<Value> row{Value::MakeInt4(id), Value::MakeText(payload)};
  return RowCodec::EncodeLiveRow(/*schema_version=*/1, row);
}

// =============================================================================
// Task 1: `cf_data` MVCC Prefix Bloom Filter & `Transaction::MultiGet`
// =============================================================================

TEST(StorageExecBkaTest, PrefixBloomPointAndRangeIteratorsAcrossFlushedSsts) {
  test::ScopedTempDir tmp("rocksql_storage_bka_prefix_bloom_ssts");
  ASSERT_TRUE(tmp.CreateDir());
  constexpr uint32_t kTableId = 42;

  // Populate two flushed SST batches so `cf_data` exercises prefix Bloom
  // filters across multiple physical SSTs and across a full DB reopen.
  {
    auto eng_res = RocksEngine::Open(tmp.string());
    ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
    auto engine = std::move(eng_res).value();
    TxnManager txn_mgr(engine.get());

    for (int batch = 0; batch < 2; ++batch) {
      auto txn = txn_mgr.Begin();
      ASSERT_NE(txn, nullptr);

      for (int32_t i = 0; i < 40; ++i) {
        const int32_t id = batch * 40 + i;
        const std::string lk = KeyCodec::EncodeTableLogicalKey(
            kTableId, std::vector<Value>{Value::MakeInt4(id)});
        ASSERT_TRUE(txn->BufferPut(lk,
                                   MakeLiveRow(id, "v_" + std::to_string(id)),
                                   WriteIntent::INSERT)
                        .ok());
      }
      ASSERT_TRUE(txn->CommitStatement().ok());
      ASSERT_TRUE(txn_mgr.Commit(txn.get()).ok());

      // Flush memtable to SST after each batch to produce multiple SST files.
      ASSERT_TRUE(RocksEngineTestAccess::Db(engine.get())
                      ->Flush(rocksdb::FlushOptions(),
                              RocksEngineTestAccess::CfData(engine.get()))
                      .ok());
    }
  }

  // Reopen the DB from disk and verify BOTH `NewPointDataIterator()` (prefix
  // Bloom fast path) and `NewDataIterator()` (`total_order_seek = true`,
  // forward & backward `SeekToLast()` range scans).
  auto eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto engine = std::move(eng_res).value();
  TxnManager txn_mgr(engine.get());

  auto rtxn = txn_mgr.Begin();
  ASSERT_NE(rtxn, nullptr);

  // 1. Direct `GetAtTimestamp()` (Whole-Key Full Bloom Filter) finds present
  //    keys and misses absent keys.
  {
    const std::string hit_lk = KeyCodec::EncodeTableLogicalKey(
        kTableId, std::vector<Value>{Value::MakeInt4(55)});
    std::string hit_val;
    uint64_t ts = 0;
    auto hit_res =
        engine->GetAtTimestamp(hit_lk, rtxn->read_ts(), &hit_val, &ts);
    ASSERT_TRUE(hit_res.ok()) << hit_res.status().message();
    ASSERT_TRUE(hit_res.value());
    EXPECT_LE(ts, rtxn->read_ts());

    const std::string miss_lk = KeyCodec::EncodeTableLogicalKey(
        kTableId, std::vector<Value>{Value::MakeInt4(9999)});
    auto miss_res = engine->GetAtTimestamp(miss_lk, rtxn->read_ts(), nullptr);
    ASSERT_TRUE(miss_res.ok());
    EXPECT_FALSE(miss_res.value());
  }

  // 2. Forward and backward `TxnIterator` scans (backed by `StorageIterator`)
  //    traverse all 80 keys across both SSTs.
  const std::string prefix = KeyCodec::EncodeTablePrefix(kTableId);
  const std::string upper = KeyCodec::PrefixUpperBound(prefix);

  std::vector<std::string> fwd_keys;
  {
    auto iter = rtxn->ScanRange(prefix, upper, ScanDirection::FORWARD);
    ASSERT_NE(iter, nullptr);
    while (iter->Valid()) {
      fwd_keys.emplace_back(iter->LogicalKey());
      iter->Next();
    }
    ASSERT_TRUE(iter->status().ok());
  }
  ASSERT_EQ(fwd_keys.size(), 80u);

  std::vector<std::string> bwd_keys;
  {
    auto iter = rtxn->ScanRange(prefix, upper, ScanDirection::BACKWARD);
    ASSERT_NE(iter, nullptr);
    while (iter->Valid()) {
      bwd_keys.emplace_back(iter->LogicalKey());
      iter->Next();
    }
    ASSERT_TRUE(iter->status().ok());
  }
  ASSERT_EQ(bwd_keys.size(), 80u);
  std::reverse(bwd_keys.begin(), bwd_keys.end());
  EXPECT_EQ(bwd_keys, fwd_keys);

  ASSERT_TRUE(txn_mgr.Commit(rtxn.get()).ok());
}

TEST(StorageExecBkaTest, TransactionMultiGetMvccRyowTombstoneDuplicateAndSsi) {
  test::ScopedTempDir tmp("rocksql_storage_bka_multiget_mvcc_ryow_ssi");
  ASSERT_TRUE(tmp.CreateDir());
  auto eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto engine = std::move(eng_res).value();

  // Configure a tiny `spill_bytes` threshold so we also verify RYOW shadowing
  // when `TxnWriteBuffer` has spilled local writes to `SortedSpillFile`.
  TxnBufferConfig spill_cfg;
  spill_cfg.spill_dir = tmp.string() + "/tmp";
  spill_cfg.spill_bytes = 256;
  TxnManager txn_mgr(engine.get(), /*sync_wal=*/false, GroupCommitConfig{},
                     spill_cfg);

  constexpr uint32_t kTableId = 7;
  auto make_key = [](int32_t id) {
    return KeyCodec::EncodeTableLogicalKey(
        kTableId, std::vector<Value>{Value::MakeInt4(id)});
  };

  // Seed keys 1..10 at ts1, then delete key 3 and overwrite key 2 at ts2.
  {
    auto t1 = txn_mgr.Begin();
    for (int32_t i = 1; i <= 10; ++i) {
      ASSERT_TRUE(t1->BufferPut(make_key(i),
                                MakeLiveRow(i, "ts1_" + std::to_string(i)),
                                WriteIntent::INSERT)
                      .ok());
    }
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(t1.get()).ok());
  }

  // Open an older snapshot reader BEFORE ts2 commits.
  auto snap_old = txn_mgr.Begin();
  ASSERT_NE(snap_old, nullptr);

  {
    auto t2 = txn_mgr.Begin();
    ASSERT_TRUE(t2->BufferPut(make_key(2), MakeLiveRow(2, "ts2_updated"),
                              WriteIntent::UPDATE_OR_DELETE)
                    .ok());
    ASSERT_TRUE(t2->BufferDelete(make_key(3)).ok());
    ASSERT_TRUE(t2->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(t2.get()).ok());
  }

  // 1. Empty batch returns empty vector cleanly.
  {
    auto empty_res = snap_old->MultiGet({});
    ASSERT_TRUE(empty_res.ok()) << empty_res.status().message();
    EXPECT_TRUE(empty_res.value().empty());
  }

  // 2. Older snapshot sees ts1 versions of keys 2 and 3 (NOT ts2 updates/deletes),
  //    and handles duplicates + missing keys in exact caller order.
  const std::string k1 = make_key(1);
  const std::string k2 = make_key(2);
  const std::string k3 = make_key(3);
  const std::string k99 = make_key(99);
  {
    const std::vector<std::string_view> batch{k3, k99, k2, k3, k1};
    auto res = snap_old->MultiGet(batch);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 5u);
    ASSERT_TRUE(res.value()[0].has_value());
    EXPECT_EQ(*res.value()[0], MakeLiveRow(3, "ts1_3"));
    EXPECT_FALSE(res.value()[1].has_value());
    ASSERT_TRUE(res.value()[2].has_value());
    EXPECT_EQ(*res.value()[2], MakeLiveRow(2, "ts1_2"));
    ASSERT_TRUE(res.value()[3].has_value());
    EXPECT_EQ(*res.value()[3], MakeLiveRow(3, "ts1_3"));
    ASSERT_TRUE(res.value()[4].has_value());
    EXPECT_EQ(*res.value()[4], MakeLiveRow(1, "ts1_1"));
  }
  ASSERT_TRUE(txn_mgr.Commit(snap_old.get()).ok());

  // 3. Newer transaction with RYOW Put + Delete + Savepoint rollback (spilling
  //    `write_buffer_` past 256 bytes) matches `Get()` bit-for-bit.
  {
    auto t3 = txn_mgr.Begin();
    ASSERT_TRUE(t3->BufferPut(make_key(4),
                              MakeLiveRow(4, "ryow_overwritten_" +
                                                 std::string(300, 'x')),
                              WriteIntent::UPDATE_OR_DELETE)
                    .ok());
    ASSERT_TRUE(t3->BufferDelete(make_key(5)).ok());
    ASSERT_TRUE(t3->CommitStatement().ok());

    t3->Savepoint("sp1");
    ASSERT_TRUE(t3->BufferPut(make_key(6), MakeLiveRow(6, "sp_rolled_back"),
                              WriteIntent::UPDATE_OR_DELETE)
                    .ok());
    ASSERT_TRUE(t3->CommitStatement().ok());
    ASSERT_TRUE(t3->RollbackToSavepoint("sp1").ok());

    // Uncommitted statement write on key 7 MUST remain invisible to MultiGet.
    ASSERT_TRUE(t3->BufferPut(make_key(7), MakeLiveRow(7, "uncommitted_stmt"),
                              WriteIntent::UPDATE_OR_DELETE)
                    .ok());

    const std::string k4 = make_key(4);
    const std::string k5 = make_key(5);
    const std::string k6 = make_key(6);
    const std::string k7 = make_key(7);
    const std::vector<std::string_view> batch{k2, k3, k4, k5, k6, k7, k4};

    auto mg_res = t3->MultiGet(batch);
    ASSERT_TRUE(mg_res.ok()) << mg_res.status().message();
    ASSERT_EQ(mg_res.value().size(), batch.size());

    for (size_t i = 0; i < batch.size(); ++i) {
      auto single_res = t3->Get(batch[i]);
      ASSERT_TRUE(single_res.ok()) << single_res.status().message();
      EXPECT_EQ(mg_res.value()[i], single_res.value()) << "mismatch at i=" << i;
    }

    EXPECT_EQ(*mg_res.value()[0], MakeLiveRow(2, "ts2_updated"));
    EXPECT_FALSE(mg_res.value()[1].has_value());  // committed tombstone at ts2
    EXPECT_EQ(*mg_res.value()[2],
              MakeLiveRow(4, "ryow_overwritten_" + std::string(300, 'x')));
    EXPECT_FALSE(mg_res.value()[3].has_value());  // RYOW delete tombstone
    EXPECT_EQ(*mg_res.value()[4], MakeLiveRow(6, "ts1_6"));  // savepoint undone
    EXPECT_EQ(*mg_res.value()[5], MakeLiveRow(7, "ts1_7"));  // stmt hidden
    EXPECT_EQ(*mg_res.value()[6], *mg_res.value()[2]);

    t3->RollbackStatement();
    txn_mgr.Abort(t3.get());
  }

  // 4. `SERIALIZABLE` SSI write-skew detection: T_a reads k1 via `MultiGet`
  //    and writes k2; T_b reads k2 via `MultiGet` and writes k1 -> second
  //    committer MUST fail with SQLSTATE `40001` (SERIALIZATION_FAILURE).
  {
    auto ta = txn_mgr.Begin(IsolationLevel::SERIALIZABLE);
    auto tb = txn_mgr.Begin(IsolationLevel::SERIALIZABLE);

    const std::vector<std::string_view> read_a{k1};
    const std::vector<std::string_view> read_b{k2};
    ASSERT_TRUE(ta->MultiGet(read_a).ok());
    ASSERT_TRUE(tb->MultiGet(read_b).ok());

    ASSERT_TRUE(ta->BufferPut(k2, MakeLiveRow(2, "skew_a"),
                              WriteIntent::UPDATE_OR_DELETE)
                    .ok());
    ASSERT_TRUE(ta->CommitStatement().ok());

    ASSERT_TRUE(tb->BufferPut(k1, MakeLiveRow(1, "skew_b"),
                              WriteIntent::UPDATE_OR_DELETE)
                    .ok());
    ASSERT_TRUE(tb->CommitStatement().ok());

    ASSERT_TRUE(txn_mgr.Commit(ta.get()).ok());
    Status tb_st = txn_mgr.Commit(tb.get());
    EXPECT_FALSE(tb_st.ok());
    EXPECT_EQ(tb_st.sql_state(), SqlState::SERIALIZATION_FAILURE);
  }
}

// =============================================================================
// Task 2: Batched `PhysicalIndexScan` / `PhysicalMultiIndexScan` & `BKA-INLJ`
// =============================================================================

namespace {

std::shared_ptr<TableCatalogEntry> MakeIndexedTestTable(uint32_t table_id) {
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = table_id;
  tbl->storage_id = table_id;
  tbl->schema_name = "public";
  tbl->table_name = "items";
  tbl->pk_constraint_name = "items_pkey";
  tbl->columns = {
      ColumnDef(0, "id", LogicalType{TypeId::INT4}, /*nullable=*/false),
      ColumnDef(1, "code", LogicalType{TypeId::INT4}, /*nullable=*/true),
      ColumnDef(2, "grp", LogicalType{TypeId::INT4}, /*nullable=*/true),
      ColumnDef(3, "payload", LogicalType{TypeId::TEXT}, /*nullable=*/true),
  };
  tbl->pk_col_indices = {0};
  tbl->has_hidden_rowid = false;

  IndexCatalogEntry unique_code_idx(
      /*iid=*/101, table_id, "public", "idx_items_code_uniq",
      /*unique=*/true, {IndexColumnDef{1, /*is_desc=*/false}});
  IndexCatalogEntry grp_idx(
      /*iid=*/102, table_id, "public", "idx_items_grp",
      /*unique=*/false, {IndexColumnDef{2, /*is_desc=*/false}});
  tbl->indexes = {unique_code_idx, grp_idx};
  return tbl;
}

Status PutIndexedRow(Transaction* txn, const TableCatalogEntry& tbl, int32_t id,
                     int32_t code, int32_t grp, const std::string& payload,
                     WriteIntent intent = WriteIntent::INSERT) {
  const std::vector<Value> pk_vals{Value::MakeInt4(id)};
  const std::vector<Value> row_vals{Value::MakeInt4(id), Value::MakeInt4(code),
                                    Value::MakeInt4(grp),
                                    Value::MakeText(payload)};
  const std::string pk_key =
      KeyCodec::EncodeTableLogicalKey(tbl.table_id, pk_vals);
  const std::string row_val = RowCodec::EncodeLiveRow(1, row_vals);
  if (Status st = txn->BufferPut(pk_key, row_val, intent); !st.ok()) {
    return st;
  }

  // Unique secondary index on `code`.
  bool has_null = false;
  const std::vector<Value> code_vals{Value::MakeInt4(code)};
  const std::vector<bool> asc{false};
  const std::string code_key =
      KeyCodec::EncodeUniqueIndexKey(tbl.table_id, tbl.indexes[0].index_id,
                                     code_vals, asc, pk_vals, &has_null);
  const std::string code_val =
      KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/!has_null, pk_vals);
  if (Status st = txn->BufferPut(code_key, code_val, intent); !st.ok()) {
    return st;
  }

  // Non-unique secondary index on `grp`.
  const std::vector<Value> grp_vals{Value::MakeInt4(grp)};
  const std::string grp_key = KeyCodec::EncodeNonUniqueIndexKey(
      tbl.table_id, tbl.indexes[1].index_id, grp_vals, asc, pk_vals);
  const std::string grp_val =
      KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/false, pk_vals);
  return txn->BufferPut(grp_key, grp_val, intent);
}

std::vector<std::vector<Value>> DrainSource(PhysicalSource* src) {
  std::vector<std::vector<Value>> rows;
  DataChunk chunk;
  chunk.Initialize(src->OutputTypes(), kStandardVectorSize);
  while (true) {
    chunk.Reset();
    auto res = src->GetData(&chunk);
    EXPECT_TRUE(res.ok()) << res.status().message();
    if (!res.ok()) {
      break;
    }
    if (res.value() == SourceResult::FINISHED) {
      break;
    }
    for (size_t r = 0; r < chunk.size(); ++r) {
      std::vector<Value> row;
      row.reserve(chunk.column_count());
      for (size_t c = 0; c < chunk.column_count(); ++c) {
        row.push_back(chunk.data(c).GetValue(r));
      }
      rows.push_back(std::move(row));
    }
  }
  src->Close();
  return rows;
}

}  // namespace

TEST(StorageExecBkaTest,
     BatchedIndexScanAndMultiIndexScanPreserveOrderAndErrors) {
  test::ScopedTempDir tmp("rocksql_storage_bka_batched_index_multi_index");
  ASSERT_TRUE(tmp.CreateDir());
  auto eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto engine = std::move(eng_res).value();
  TxnManager txn_mgr(engine.get());

  auto tbl = MakeIndexedTestTable(/*table_id=*/50);

  // Seed 10 rows: id = 1..10, code = id * 10, grp = id % 3.
  {
    auto wtxn = txn_mgr.Begin();
    for (int32_t id = 1; id <= 10; ++id) {
      ASSERT_TRUE(PutIndexedRow(wtxn.get(), *tbl, id, id * 10, id % 3,
                                "p_" + std::to_string(id))
                      .ok());
    }
    ASSERT_TRUE(wtxn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(wtxn.get()).ok());
  }

  // Open a read-write txn with an RYOW update on id=4 so all batched scans
  // verify RYOW visibility alongside committed SST/memtable state.
  auto txn = txn_mgr.Begin();
  ASSERT_TRUE(PutIndexedRow(txn.get(), *tbl, 4, 40, 1, "ryow_4",
                            WriteIntent::UPDATE_OR_DELETE)
                  .ok());
  ASSERT_TRUE(txn->CommitStatement().ok());

  // 1. PK `IN (7, 2, 7, 99, 4)` multi-point lookup in ASC and DESC order.
  auto make_pk_in_spec = [&](ScanDirection dir) {
    PhysicalIndexScanSpec spec;
    spec.scan_direction = dir;
    for (int32_t k : {7, 2, 7, 99, 4}) {
      PhysicalIndexScanRange r;
      r.is_point_lookup = true;
      r.eq_prefix_exprs.push_back(
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(k)));
      spec.ranges.push_back(std::move(r));
    }
    return spec;
  };

  {
    PhysicalIndexScan asc_scan(tbl, make_pk_in_spec(ScanDirection::FORWARD),
                               {0, 3}, txn.get());
    auto rows = DrainSource(&asc_scan);
    ASSERT_EQ(rows.size(), 3u);
    EXPECT_EQ(rows[0][0].GetInt4(), 2);
    EXPECT_EQ(rows[1][0].GetInt4(), 4);
    EXPECT_EQ(rows[1][1].GetText(), "ryow_4");
    EXPECT_EQ(rows[2][0].GetInt4(), 7);
  }

  {
    PhysicalIndexScan desc_scan(tbl, make_pk_in_spec(ScanDirection::BACKWARD),
                                {0, 3}, txn.get());
    auto rows = DrainSource(&desc_scan);
    ASSERT_EQ(rows.size(), 3u);
    EXPECT_EQ(rows[0][0].GetInt4(), 7);
    EXPECT_EQ(rows[1][0].GetInt4(), 4);
    EXPECT_EQ(rows[1][1].GetText(), "ryow_4");
    EXPECT_EQ(rows[2][0].GetInt4(), 2);
  }

  // 2. Non-covering secondary index range scan on `grp = 1` in ASC & DESC order
  //    (matching ids: 1, 4, 7, 10).
  auto make_grp_range_spec = [&](ScanDirection dir) {
    PhysicalIndexScanSpec spec;
    spec.index = tbl->indexes[1];
    spec.is_covering = false;
    spec.scan_direction = dir;
    PhysicalIndexScanRange r;
    r.is_point_lookup = false;
    r.eq_prefix_exprs.push_back(
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)));
    spec.ranges.push_back(std::move(r));
    return spec;
  };

  {
    PhysicalIndexScan asc_sec(tbl, make_grp_range_spec(ScanDirection::FORWARD),
                              {0, 3}, txn.get());
    auto rows = DrainSource(&asc_sec);
    ASSERT_EQ(rows.size(), 4u);
    EXPECT_EQ(rows[0][0].GetInt4(), 1);
    EXPECT_EQ(rows[1][0].GetInt4(), 4);
    EXPECT_EQ(rows[1][1].GetText(), "ryow_4");
    EXPECT_EQ(rows[2][0].GetInt4(), 7);
    EXPECT_EQ(rows[3][0].GetInt4(), 10);
  }

  {
    PhysicalIndexScan desc_sec(
        tbl, make_grp_range_spec(ScanDirection::BACKWARD), {0, 3}, txn.get());
    auto rows = DrainSource(&desc_sec);
    ASSERT_EQ(rows.size(), 4u);
    EXPECT_EQ(rows[0][0].GetInt4(), 10);
    EXPECT_EQ(rows[1][0].GetInt4(), 7);
    EXPECT_EQ(rows[2][0].GetInt4(), 4);
    EXPECT_EQ(rows[2][1].GetText(), "ryow_4");
    EXPECT_EQ(rows[3][0].GetInt4(), 1);
  }

  // 3. `PhysicalMultiIndexScan` (`BITMAP_OR` and `BITMAP_AND`) fetching base
  //    rows in a single `MultiGet` batch in monotonic ascending PK order.
  {
    std::vector<PhysicalIndexScanSpec> branches;
    branches.push_back(make_grp_range_spec(ScanDirection::FORWARD));

    PhysicalIndexScanSpec code_branch;
    code_branch.index = tbl->indexes[0];
    code_branch.is_covering = false;
    PhysicalIndexScanRange r;
    r.is_point_lookup = true;
    r.eq_prefix_exprs.push_back(
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(20)));
    code_branch.ranges.push_back(std::move(r));
    branches.push_back(std::move(code_branch));

    PhysicalMultiIndexScan multi_or(tbl, MultiIndexCombineOp::BITMAP_OR,
                                    std::move(branches), {0, 3}, nullptr,
                                    txn.get());
    auto rows = DrainSource(&multi_or);
    ASSERT_EQ(rows.size(), 5u);
    EXPECT_EQ(rows[0][0].GetInt4(), 1);
    EXPECT_EQ(rows[1][0].GetInt4(), 2);
    EXPECT_EQ(rows[2][0].GetInt4(), 4);
    EXPECT_EQ(rows[2][1].GetText(), "ryow_4");
    EXPECT_EQ(rows[3][0].GetInt4(), 7);
    EXPECT_EQ(rows[4][0].GetInt4(), 10);
  }

  // 4. Orphan secondary index entry (base table row deleted without removing
  //    index entry) MUST surface `SqlState::INTERNAL_ERROR` on batched lookup.
  {
    const std::string orphan_pk = KeyCodec::EncodeTableLogicalKey(
        tbl->table_id, std::vector<Value>{Value::MakeInt4(7)});
    ASSERT_TRUE(txn->BufferDelete(orphan_pk).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    // Non-covering secondary range scan hits missing PK=7.
    PhysicalIndexScan bad_range(
        tbl, make_grp_range_spec(ScanDirection::FORWARD), {0, 3}, txn.get());
    DataChunk chunk;
    chunk.Initialize(bad_range.OutputTypes(), kStandardVectorSize);
    auto res = bad_range.GetData(&chunk);
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INTERNAL_ERROR);

    // Non-covering unique secondary point lookup hits missing PK=7.
    PhysicalIndexScanSpec bad_uniq_spec;
    bad_uniq_spec.index = tbl->indexes[0];
    bad_uniq_spec.is_covering = false;
    PhysicalIndexScanRange r;
    r.is_point_lookup = true;
    r.eq_prefix_exprs.push_back(
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(70)));
    bad_uniq_spec.ranges.push_back(std::move(r));
    PhysicalIndexScan bad_point(tbl, std::move(bad_uniq_spec), {0, 3},
                                txn.get());
    chunk.Reset();
    auto pt_res = bad_point.GetData(&chunk);
    EXPECT_FALSE(pt_res.ok());
    EXPECT_EQ(pt_res.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  txn_mgr.Abort(txn.get());
}

TEST(StorageExecBkaTest,
     BkaInljAllJoinTypesDuplicatesNullsResidualsAndSmallOutputCap) {
  test::ScopedTempDir tmp("rocksql_storage_bka_bka_inlj_unit");
  ASSERT_TRUE(tmp.CreateDir());
  auto eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto engine = std::move(eng_res).value();
  TxnManager txn_mgr(engine.get());

  auto tbl = MakeIndexedTestTable(/*table_id=*/51);
  {
    auto wtxn = txn_mgr.Begin();
    for (int32_t id = 1; id <= 6; ++id) {
      ASSERT_TRUE(PutIndexedRow(wtxn.get(), *tbl, id, id * 10, id % 2,
                                "v_" + std::to_string(id))
                      .ok());
    }
    ASSERT_TRUE(wtxn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(wtxn.get()).ok());
  }

  auto txn = txn_mgr.Begin();

  // 1. Verify `IsSinglePointLookupSpec()` eligibility guards.
  {
    PhysicalIndexScanSpec pk_pt;
    PhysicalIndexScanRange r;
    r.is_point_lookup = true;
    r.eq_prefix_exprs.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));
    pk_pt.ranges.push_back(std::move(r));

    PhysicalIndexScan eligible_pk(tbl, pk_pt.Clone(), {0, 3}, txn.get());
    EXPECT_TRUE(eligible_pk.IsSinglePointLookupSpec());

    // Runtime filter probe preserves BKA eligibility (evaluated via
    // non-slicing mask remapping inside `BatchPointLookup()`).
    std::vector<RuntimeFilterProbeSpec> rf{RuntimeFilterProbeSpec{1, 0, 0}};
    PhysicalIndexScan rf_scan(tbl, pk_pt.Clone(), {0, 3}, txn.get(), nullptr,
                              rf);
    EXPECT_TRUE(rf_scan.IsSinglePointLookupSpec());

    // Non-unique secondary index is NOT eligible for single-point BKA.
    PhysicalIndexScanSpec non_uniq = pk_pt.Clone();
    non_uniq.index = tbl->indexes[1];
    PhysicalIndexScan non_uniq_scan(tbl, std::move(non_uniq), {0, 3},
                                    txn.get());
    EXPECT_FALSE(non_uniq_scan.IsSinglePointLookupSpec());

    // Unique secondary index IS eligible.
    PhysicalIndexScanSpec uniq_spec = pk_pt.Clone();
    uniq_spec.index = tbl->indexes[0];
    PhysicalIndexScan uniq_scan(tbl, std::move(uniq_spec), {0, 3}, txn.get());
    EXPECT_TRUE(uniq_scan.IsSinglePointLookupSpec());
  }

  // 2. Direct `BatchPointLookup()` verification with duplicate keys & NULLs.
  {
    PhysicalIndexScanSpec pk_pt;
    PhysicalIndexScanRange r;
    r.is_point_lookup = true;
    r.eq_prefix_exprs.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));
    pk_pt.ranges.push_back(std::move(r));
    PhysicalIndexScan pk_scan(tbl, std::move(pk_pt), {0, 3}, txn.get());

    // Outer keys: [2, NULL, 2, 99, 5] -> 3 hits (rows 0, 2, 4), 2 unique rows.
    Vector key_vec(LogicalType{TypeId::INT4}, 5);
    key_vec.SetValue(0, Value::MakeInt4(2));
    key_vec.SetNull(1);
    key_vec.SetValue(2, Value::MakeInt4(2));
    key_vec.SetValue(3, Value::MakeInt4(99));
    key_vec.SetValue(4, Value::MakeInt4(5));

    DataChunk inner_chunk;
    inner_chunk.Initialize(pk_scan.OutputTypes(), kStandardVectorSize);
    std::vector<uint32_t> mapping;
    uint64_t total_hits = 0;

    std::vector<Vector> key_vecs;
    key_vecs.push_back(std::move(key_vec));
    ASSERT_TRUE(
        pk_scan
            .BatchPointLookup(key_vecs, 5, &inner_chunk, &mapping, &total_hits)
            .ok());

    EXPECT_EQ(total_hits, 3u);
    EXPECT_EQ(inner_chunk.size(), 2u);
    ASSERT_EQ(mapping.size(), 5u);
    EXPECT_NE(mapping[0], PhysicalIndexScan::kNoMatch);
    EXPECT_EQ(mapping[1], PhysicalIndexScan::kNoMatch);
    EXPECT_EQ(mapping[2], mapping[0]);
    EXPECT_EQ(mapping[3], PhysicalIndexScan::kNoMatch);
    EXPECT_NE(mapping[4], PhysicalIndexScan::kNoMatch);
    EXPECT_NE(mapping[4], mapping[0]);
  }

  // Build reusable outer chunk: (outer_id INT4, join_key INT4, min_grp INT4)
  // Rows: (1, 20, 0), (2, NULL, 0), (3, 20, 1), (4, 990, 0), (5, 30, 0),
  //       (6, 40, 0), (7, 50, 0)
  // Joining on unique secondary index `code = join_key`:
  //   code 20 -> id=2 (grp=0), code 30 -> id=3 (grp=1), code 40 -> id=4 (grp=0),
  //   code 50 -> id=5 (grp=1).
  const std::vector<LogicalType> outer_types{
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::INT4},
  };
  DataChunk outer_chunk;
  outer_chunk.Initialize(outer_types, 7);
  const std::vector<std::tuple<int32_t, std::optional<int32_t>, int32_t>>
      outer_rows = {
          {1, 20, 0}, {2, std::nullopt, 0}, {3, 20, 1}, {4, 990, 0},
          {5, 30, 0}, {6, 40, 0},           {7, 50, 0},
  };
  for (size_t i = 0; i < outer_rows.size(); ++i) {
    outer_chunk.data(0).SetValue(i,
                                 Value::MakeInt4(std::get<0>(outer_rows[i])));
    if (std::get<1>(outer_rows[i]).has_value()) {
      outer_chunk.data(1).SetValue(
          i, Value::MakeInt4(*std::get<1>(outer_rows[i])));
    } else {
      outer_chunk.data(1).SetNull(i);
    }
    outer_chunk.data(2).SetValue(i,
                                 Value::MakeInt4(std::get<2>(outer_rows[i])));
  }
  outer_chunk.SetCardinality(outer_rows.size());

  auto make_unique_code_spec = [&](bool covering) {
    PhysicalIndexScanSpec spec;
    spec.index = tbl->indexes[0];
    spec.is_covering = covering;
    PhysicalIndexScanRange r;
    r.is_point_lookup = true;
    r.eq_prefix_exprs.push_back(
        std::make_unique<PhysicalColumnRefExpr>(1u, LogicalType{TypeId::INT4}));
    spec.ranges.push_back(std::move(r));
    return spec;
  };

  auto run_bka = [&](JoinType jtype, bool outer_first, bool covering,
                     std::vector<uint32_t> inner_proj,
                     std::unique_ptr<PhysicalExpr> inner_filter,
                     std::unique_ptr<PhysicalExpr> residual, size_t out_cap,
                     detail::PipelineTelemetryTable* tel,
                     const PhysicalPlanNode* inner_node) {
    std::vector<LogicalType> inner_types;
    for (uint32_t c : inner_proj) {
      inner_types.push_back(tbl->columns[c].type);
    }
    std::vector<LogicalType> out_types;
    if (jtype == JoinType::SEMI || jtype == JoinType::ANTI) {
      out_types = outer_types;
    } else if (outer_first) {
      out_types = outer_types;
      out_types.insert(out_types.end(), inner_types.begin(), inner_types.end());
    } else {
      out_types = inner_types;
      out_types.insert(out_types.end(), outer_types.begin(), outer_types.end());
    }

    IndexNestedLoopProbeOp op(jtype, outer_first, outer_types, inner_types,
                              out_types, tbl, make_unique_code_spec(covering),
                              std::move(inner_proj), std::move(inner_filter),
                              std::move(residual), txn.get(), nullptr, tel,
                              inner_node);

    std::vector<std::vector<Value>> results;
    DataChunk out;
    out.Initialize(out_types, out_cap);
    int guard = 0;
    while (true) {
      EXPECT_LT(++guard, 20);
      if (guard >= 20) {
        break;
      }
      out.Reset();
      auto res = op.Execute(outer_chunk, &out);
      EXPECT_TRUE(res.ok()) << res.status().message();
      for (size_t r = 0; r < out.size(); ++r) {
        std::vector<Value> row;
        for (size_t c = 0; c < out.column_count(); ++c) {
          row.push_back(out.data(c).GetValue(r));
        }
        results.push_back(std::move(row));
      }
      if (res.value() == OperatorResult::NEED_MORE_INPUT) {
        break;
      }
      EXPECT_EQ(res.value(), OperatorResult::HAVE_MORE_OUTPUT);
    }
    op.Close();
    return results;
  };

  // 3. INNER join on non-covering unique secondary index with:
  //    - small output capacity (`3` < `7`) forcing `HAVE_MORE_OUTPUT` re-entry
  //    - `output_outer_first = false`
  //    - `inner_residual_filter`: `inner.id <= 4` (drops code=50 -> id=5)
  //    - `residual_condition`: `outer.min_grp <= inner.grp` (drops outer_id=3
  //      where min_grp=1 > grp=0, while keeping outer_id=1 where 0 <= 0)
  //    - Telemetry check: `loops == 7`, `actual_rows == 5` (outer rows 1,3,5,6,7
  //      all hit the unique index before filters & dedup!).
  {
    detail::PipelineTelemetryTable tel;
    PhysicalIndexScanNode dummy_inner(tbl, make_unique_code_spec(false),
                                      {0, 2, 3}, {});
    tel.Register(&dummy_inner);

    // inner_proj = {0 (id), 2 (grp), 3 (payload)} -> inner col 0=id, col 1=grp
    auto inner_filter = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::LTE, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(4)));

    // combined = outer(0,1,2) || inner(3=id, 4=grp, 5=payload)
    auto residual = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::LTE, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(2u, LogicalType{TypeId::INT4}),
        std::make_unique<PhysicalColumnRefExpr>(4u, LogicalType{TypeId::INT4}));

    auto rows = run_bka(JoinType::INNER, /*outer_first=*/false,
                        /*covering=*/false, {0, 2, 3}, std::move(inner_filter),
                        std::move(residual), /*out_cap=*/2, &tel, &dummy_inner);

    // Expected matches: (outer_id=1, id=2), (outer_id=5, id=3), (outer_id=6, id=4)
    ASSERT_EQ(rows.size(), 3u);
    // output_outer_first = false -> [inner.id, inner.grp, inner.payload, outer_id, ...]
    EXPECT_EQ(rows[0][0].GetInt4(), 2);
    EXPECT_EQ(rows[0][3].GetInt4(), 1);
    EXPECT_EQ(rows[1][0].GetInt4(), 3);
    EXPECT_EQ(rows[1][3].GetInt4(), 5);
    EXPECT_EQ(rows[2][0].GetInt4(), 4);
    EXPECT_EQ(rows[2][3].GetInt4(), 6);

    ASSERT_EQ(tel.records.size(), 1u);
    EXPECT_EQ(tel.records[0].loops, 7u);
    EXPECT_EQ(tel.records[0].actual_rows, 5u);
  }

  // 4. LEFT, SEMI, ANTI joins on covering unique secondary index with small cap.
  {
    auto left_rows = run_bka(JoinType::LEFT, /*outer_first=*/true,
                             /*covering=*/true, {0, 1}, nullptr, nullptr,
                             /*out_cap=*/3, nullptr, nullptr);
    ASSERT_EQ(left_rows.size(), 7u);
    EXPECT_EQ(left_rows[0][3].GetInt4(), 2);
    EXPECT_TRUE(left_rows[1][3].IsNull());    // outer NULL key
    EXPECT_EQ(left_rows[2][3].GetInt4(), 2);  // duplicate outer key
    EXPECT_TRUE(left_rows[3][3].IsNull());    // outer miss key 990
    EXPECT_EQ(left_rows[4][3].GetInt4(), 3);
    EXPECT_EQ(left_rows[5][3].GetInt4(), 4);
    EXPECT_EQ(left_rows[6][3].GetInt4(), 5);

    auto semi_rows = run_bka(JoinType::SEMI, /*outer_first=*/true,
                             /*covering=*/true, {}, nullptr, nullptr,
                             /*out_cap=*/2, nullptr, nullptr);
    ASSERT_EQ(semi_rows.size(), 5u);
    EXPECT_EQ(semi_rows[0][0].GetInt4(), 1);
    EXPECT_EQ(semi_rows[1][0].GetInt4(), 3);
    EXPECT_EQ(semi_rows[2][0].GetInt4(), 5);
    EXPECT_EQ(semi_rows[3][0].GetInt4(), 6);
    EXPECT_EQ(semi_rows[4][0].GetInt4(), 7);

    auto anti_rows = run_bka(JoinType::ANTI, /*outer_first=*/true,
                             /*covering=*/true, {}, nullptr, nullptr,
                             /*out_cap=*/1, nullptr, nullptr);
    ASSERT_EQ(anti_rows.size(), 2u);
    EXPECT_EQ(anti_rows[0][0].GetInt4(), 2);
    EXPECT_EQ(anti_rows[1][0].GetInt4(), 4);
  }

  // 5. Verify `IncrementLoops(node, delta)` telemetry helper directly.
  {
    detail::PipelineTelemetryTable tel;
    PhysicalIndexScanNode dummy_inner(tbl, make_unique_code_spec(true), {0},
                                      {});
    tel.IncrementLoops(&dummy_inner, 11);
    ASSERT_EQ(tel.records.size(), 1u);
    EXPECT_EQ(tel.records[0].loops, 11u);
  }

  txn_mgr.Abort(txn.get());
}

// =============================================================================
// Task 3: `DecodeLiveRowColumnsToChunk`, PK-Prefix RF Narrowing & Late Mat
// =============================================================================

TEST(StorageExecBkaTest,
     DecodeLiveRowColumnsToChunkAllThirteenTypesAndEmptyTargets) {
  const LogicalType int4_arr_type =
      LogicalType::Array(LogicalType{TypeId::INT4});
  const LogicalType struct_type = LogicalType::Struct(
      {{"a", LogicalType{TypeId::INT4}}, {"b", LogicalType{TypeId::TEXT}}});

  const std::vector<LogicalType> full_schema = {
      LogicalType{TypeId::BOOLEAN},
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::INT8},
      LogicalType{TypeId::FLOAT8},
      LogicalType{TypeId::TEXT},
      LogicalType::Numeric(10, 2),
      LogicalType{TypeId::DATE},
      LogicalType{TypeId::TIMESTAMP},
      LogicalType{TypeId::TIMESTAMPTZ},
      LogicalType{TypeId::INTERVAL},
      LogicalType{TypeId::UUID},
      LogicalType{TypeId::BYTEA},
      LogicalType{TypeId::JSONB},
      int4_arr_type,
      struct_type,
  };

  PgUuid sample_uuid;
  for (size_t i = 0; i < 16; ++i) {
    sample_uuid.bytes[i] = static_cast<uint8_t>(i + 1);
  }

  const std::vector<Value> row0 = {
      Value::MakeBool(true),
      Value::MakeInt4(-42),
      Value::MakeInt8(9876543210LL),
      Value::MakeFloat8(3.1415926),
      Value::MakeText("wide_text_payload_alpha"),
      Value::MakeNumeric(123456, 10, 2),
      Value::MakeDate(19000),
      Value::MakeTimestamp(1700000000123456LL),
      Value::MakeTimestampTz(1700000000654321LL),
      Value::MakeInterval(PgInterval{2, 5, 1234567}),
      Value::MakeUuid(sample_uuid),
      Value::MakeBytea(std::string("\x00\x01\xFE\xFF", 4)),
      Value::ParseFromText(TypeId::JSONB, R"({"k":"v","n":7})").value(),
      Value::MakeArray(int4_arr_type,
                       {Value::MakeInt4(10), Value::Null(TypeId::INT4),
                        Value::MakeInt4(30)}),
      Value::MakeStruct(struct_type,
                        {Value::MakeInt4(99), Value::MakeText("nested")}),
  };

  std::vector<Value> row1;
  row1.reserve(full_schema.size());
  for (size_t i = 0; i < full_schema.size(); ++i) {
    row1.push_back((i % 2 == 0) ? Value::Null(full_schema[i]) : row0[i]);
  }

  const std::string raw0 = RowCodec::EncodeLiveRow(1, row0);
  const std::string raw1 = RowCodec::EncodeLiveRow(1, row1);

  std::vector<uint32_t> all_cols(full_schema.size());
  for (uint32_t i = 0; i < full_schema.size(); ++i) {
    all_cols[i] = i;
  }

  TableCatalogEntry tbl;
  tbl.schema_version = 1;
  for (uint32_t i = 0; i < full_schema.size(); ++i) {
    tbl.columns.emplace_back(i, "c" + std::to_string(i), full_schema[i], true);
  }

  // Reference single-stage decode.
  DataChunk full_chunk;
  full_chunk.Initialize(full_schema, 2);
  ASSERT_TRUE(
      DecodeLiveRowToChunk(raw0, tbl, full_schema, all_cols, &full_chunk, 0)
          .ok());
  ASSERT_TRUE(
      DecodeLiveRowToChunk(raw1, tbl, full_schema, all_cols, &full_chunk, 1)
          .ok());
  full_chunk.SetCardinality(2);

  // Two-stage subset decode splitting early vs late targets arbitrarily.
  const std::vector<ProjectedColumnTarget> early_targets = {
      {0, 0}, {1, 1}, {4, 4}, {9, 9}, {13, 13},
  };
  const std::vector<ProjectedColumnTarget> late_targets = {
      {2, 2}, {3, 3},   {5, 5},   {6, 6},   {7, 7},
      {8, 8}, {10, 10}, {11, 11}, {12, 12}, {14, 14},
  };

  DataChunk split_chunk;
  split_chunk.Initialize(full_schema, 2);
  ASSERT_TRUE(DecodeLiveRowColumnsToChunk(raw0, tbl, full_schema, early_targets,
                                          &split_chunk, 0)
                  .ok());
  ASSERT_TRUE(DecodeLiveRowColumnsToChunk(raw1, tbl, full_schema, early_targets,
                                          &split_chunk, 1)
                  .ok());
  ASSERT_TRUE(DecodeLiveRowColumnsToChunk(raw0, tbl, full_schema, late_targets,
                                          &split_chunk, 0)
                  .ok());
  ASSERT_TRUE(DecodeLiveRowColumnsToChunk(raw1, tbl, full_schema, late_targets,
                                          &split_chunk, 1)
                  .ok());
  split_chunk.SetCardinality(2);

  for (size_t r = 0; r < 2; ++r) {
    for (size_t c = 0; c < full_schema.size(); ++c) {
      EXPECT_EQ(split_chunk.data(c).GetValue(r), full_chunk.data(c).GetValue(r))
          << "mismatch at row=" << r << ", col=" << c;
    }
  }

  // Empty targets still validates row header & rejects empty/truncated payloads.
  const std::vector<ProjectedColumnTarget> empty_targets;
  EXPECT_TRUE(DecodeLiveRowColumnsToChunk(raw0, tbl, full_schema, empty_targets,
                                          &split_chunk, 0)
                  .ok());
  Status empty_st = DecodeLiveRowColumnsToChunk("", tbl, full_schema,
                                                empty_targets, &split_chunk, 0);
  EXPECT_FALSE(empty_st.ok());
  EXPECT_EQ(empty_st.sql_state(), SqlState::INTERNAL_ERROR);

  Status trunc_st = DecodeLiveRowColumnsToChunk("ab", tbl, full_schema,
                                                empty_targets, &split_chunk, 0);
  EXPECT_FALSE(trunc_st.ok());
  EXPECT_EQ(trunc_st.sql_state(), SqlState::INTERNAL_ERROR);
}

TEST(StorageExecBkaTest,
     SeqScanPkPrefixRangeNarrowingAndDisjointEmptyShortCircuit) {
  test::ScopedTempDir tmp("rocksql_storage_bka_seq_scan_pk_rf_narrowing");
  ASSERT_TRUE(tmp.CreateDir());
  auto eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto engine = std::move(eng_res).value();
  TxnManager txn_mgr(engine.get());

  // Table with composite PK `(pk0 INT4, pk1 INT4)` + payload.
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 60;
  tbl->storage_id = 60;
  tbl->schema_name = "public";
  tbl->table_name = "comp_pk";
  tbl->pk_constraint_name = "comp_pk_pkey";
  tbl->columns = {
      ColumnDef(0, "pk0", LogicalType{TypeId::INT4}, false),
      ColumnDef(1, "pk1", LogicalType{TypeId::INT4}, false),
      ColumnDef(2, "payload", LogicalType{TypeId::TEXT}, true),
  };
  tbl->pk_col_indices = {0, 1};
  tbl->has_hidden_rowid = false;

  // Insert 20 * 3 = 60 rows across 4 flushed SSTs so `CollectTableSplitKeys`
  // has multiple SST boundaries for parallel Mode A clipping verification.
  for (int batch = 0; batch < 4; ++batch) {
    auto wtxn = txn_mgr.Begin();
    for (int32_t pk0 = batch * 5 + 1; pk0 <= (batch + 1) * 5; ++pk0) {
      for (int32_t pk1 = 0; pk1 < 3; ++pk1) {
        const std::vector<Value> pk{Value::MakeInt4(pk0), Value::MakeInt4(pk1)};
        const std::vector<Value> row{
            Value::MakeInt4(pk0), Value::MakeInt4(pk1),
            Value::MakeText("row_" + std::to_string(pk0) + "_" +
                            std::to_string(pk1))};
        ASSERT_TRUE(
            wtxn->BufferPut(KeyCodec::EncodeTableLogicalKey(tbl->table_id, pk),
                            RowCodec::EncodeLiveRow(1, row),
                            WriteIntent::INSERT)
                .ok());
      }
    }
    ASSERT_TRUE(wtxn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(wtxn.get()).ok());
    ASSERT_TRUE(RocksEngineTestAccess::Db(engine.get())
                    ->Flush(rocksdb::FlushOptions(),
                            RocksEngineTestAccess::CfData(engine.get()))
                    .ok());
  }

  auto make_int4_rf = [](uint32_t id, int32_t lo, int32_t hi) {
    auto st =
        std::make_shared<RuntimeFilterState>(id, LogicalType{TypeId::INT4});
    st->total_build_rows = static_cast<uint64_t>(hi - lo + 1);
    for (int32_t v = lo; v <= hi; ++v) {
      st->RecordNonNullValue(Value::MakeInt4(v));
    }
    st->published = true;
    return st;
  };

  auto rtxn = txn_mgr.Begin();

  // 1. Single RF on leading PK column `pk0 in [6, 10]`:
  //    MUST preserve all 3 composite `pk1` suffixes for `pk0 == 10` (15 rows).
  {
    auto reg = std::make_shared<RuntimeFilterRegistry>();
    reg->Publish(1, make_int4_rf(1, 6, 10));
    ExecContext ctx;
    ctx.config.enable_runtime_filter = true;
    ctx.state.runtime_filters = reg;

    const std::vector<RuntimeFilterProbeSpec> probes{
        RuntimeFilterProbeSpec{/*filter_id=*/1, /*probe_col_idx=*/0,
                               /*table_col_idx=*/0},
    };
    PhysicalSeqScan scan(tbl, {0, 1, 2}, rtxn.get(), probes, &ctx);

    auto seq_rows = DrainSource(&scan);
    ASSERT_EQ(seq_rows.size(), 15u);
    EXPECT_EQ(seq_rows.front()[0].GetInt4(), 6);
    EXPECT_EQ(seq_rows.front()[1].GetInt4(), 0);
    EXPECT_EQ(seq_rows.back()[0].GetInt4(), 10);
    EXPECT_EQ(seq_rows.back()[1].GetInt4(), 2);

    // Parallel `CreateGlobalState` + workers produce the exact same 15 rows.
    auto gs_res = scan.CreateGlobalState(4);
    ASSERT_TRUE(gs_res.ok()) << gs_res.status().message();
    auto gs = std::move(gs_res.value());
    EXPECT_FALSE(gs->short_circuited);

    std::vector<std::pair<int32_t, int32_t>> par_keys;
    for (uint32_t w = 0; w < 4; ++w) {
      auto worker = scan.CreateWorkerSource(gs);
      auto wrows = DrainSource(worker.get());
      for (const auto& r : wrows) {
        par_keys.emplace_back(r[0].GetInt4(), r[1].GetInt4());
      }
    }
    gs->Close();
    std::sort(par_keys.begin(), par_keys.end());
    ASSERT_EQ(par_keys.size(), 15u);
    EXPECT_EQ(par_keys.front(), std::make_pair(6, 0));
    EXPECT_EQ(par_keys.back(), std::make_pair(10, 2));
  }

  // 2. Disjoint multi-RF bounds (`[1, 5]` AND `[12, 18]`):
  //    MUST short-circuit cleanly with 0 rows in BOTH sequential `GetData()`
  //    AND parallel `CreateGlobalState()` (`short_circuited == true`).
  {
    auto reg = std::make_shared<RuntimeFilterRegistry>();
    reg->Publish(1, make_int4_rf(1, 1, 5));
    reg->Publish(2, make_int4_rf(2, 12, 18));
    ExecContext ctx;
    ctx.config.enable_runtime_filter = true;
    ctx.state.runtime_filters = reg;

    const std::vector<RuntimeFilterProbeSpec> probes{
        RuntimeFilterProbeSpec{1, 0, 0},
        RuntimeFilterProbeSpec{2, 0, 0},
    };
    PhysicalSeqScan scan(tbl, {0, 1, 2}, rtxn.get(), probes, &ctx);

    auto seq_rows = DrainSource(&scan);
    EXPECT_TRUE(seq_rows.empty());

    auto gs_res = scan.CreateGlobalState(4);
    ASSERT_TRUE(gs_res.ok()) << gs_res.status().message();
    EXPECT_TRUE(gs_res.value()->short_circuited);
    gs_res.value()->Close();
  }

  ASSERT_TRUE(txn_mgr.Commit(rtxn.get()).ok());
}

TEST(StorageExecBkaTest,
     SeqScanTwoStageLateMaterializationRfFilterAndFallback) {
  test::ScopedTempDir tmp("rocksql_storage_bka_seq_scan_two_stage_late_mat");
  ASSERT_TRUE(tmp.CreateDir());
  auto eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto engine = std::move(eng_res).value();
  TxnManager txn_mgr(engine.get());

  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 61;
  tbl->storage_id = 61;
  tbl->schema_name = "public";
  tbl->table_name = "wide_tbl";
  tbl->pk_constraint_name = "wide_tbl_pkey";
  tbl->columns = {
      ColumnDef(0, "id", LogicalType{TypeId::INT4}, false),
      ColumnDef(1, "grp", LogicalType{TypeId::INT4}, true),
      ColumnDef(2, "big_text", LogicalType{TypeId::TEXT}, true),
      ColumnDef(3, "big_bytea", LogicalType{TypeId::BYTEA}, true),
  };
  tbl->pk_col_indices = {0};
  tbl->has_hidden_rowid = false;

  {
    auto wtxn = txn_mgr.Begin();
    for (int32_t id = 1; id <= 20; ++id) {
      const std::vector<Value> pk{Value::MakeInt4(id)};
      const std::vector<Value> row{
          Value::MakeInt4(id),
          Value::MakeInt4(id % 4),
          Value::MakeText("wide_" + std::to_string(id) + "_" +
                          std::string(64, 'a')),
          Value::MakeBytea("bin_" + std::to_string(id)),
      };
      ASSERT_TRUE(
          wtxn->BufferPut(KeyCodec::EncodeTableLogicalKey(tbl->table_id, pk),
                          RowCodec::EncodeLiveRow(1, row), WriteIntent::INSERT)
              .ok());
    }
    ASSERT_TRUE(wtxn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(wtxn.get()).ok());
  }

  auto rtxn = txn_mgr.Begin();

  // Subtest A: RF-only two-stage late materialization (`pushed_filter == null`,
  // `active_rfs` on `grp == 2`). Verifies early column compaction stays
  // aligned with Stage-2 late columns (`id`, `big_text`, `big_bytea`).
  {
    auto reg = std::make_shared<RuntimeFilterRegistry>();
    auto rf =
        std::make_shared<RuntimeFilterState>(1, LogicalType{TypeId::INT4});
    rf->total_build_rows = 1;
    rf->RecordNonNullValue(Value::MakeInt4(2));
    rf->published = true;
    reg->Publish(1, rf);

    ExecContext ctx;
    ctx.config.enable_runtime_filter = true;
    ctx.state.runtime_filters = reg;

    detail::PipelineTelemetryTable tel;
    PhysicalSeqScanNode scan_node(tbl, {0, 1, 2, 3}, {});
    tel.Register(&scan_node);

    PhysicalSeqScan scan(tbl, {0, 1, 2, 3}, rtxn.get(),
                         {RuntimeFilterProbeSpec{1, 1, 1}}, &ctx, &tel,
                         &scan_node);
    auto rows = DrainSource(&scan);
    ASSERT_EQ(rows.size(), 5u);
    for (size_t i = 0; i < rows.size(); ++i) {
      const int32_t expected_id = static_cast<int32_t>(i * 4 + 2);
      EXPECT_EQ(rows[i][0].GetInt4(), expected_id);
      EXPECT_EQ(rows[i][1].GetInt4(), 2);
      EXPECT_EQ(rows[i][2].GetText(), "wide_" + std::to_string(expected_id) +
                                          "_" + std::string(64, 'a'));
      EXPECT_EQ(rows[i][3].GetBytea(), "bin_" + std::to_string(expected_id));
    }
    EXPECT_EQ(tel.records[0].rf_filtered_rows, 15u);
  }

  // Subtest B: Fused pure `PhysicalFilter` (`grp = 1`) late materialization
  // verifying disjoint `scan_node` (`20` rows) vs `filter_node` (`5` rows)
  // telemetry in both sequential and parallel worker execution.
  {
    detail::PipelineTelemetryTable tel;
    PhysicalSeqScanNode scan_node(tbl, {0, 1, 2, 3}, {});
    auto pred = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(1u, LogicalType{TypeId::INT4}),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)));
    PhysicalFilterNode filter_node(pred->Clone(), {}, nullptr);
    tel.Register(&scan_node);
    tel.Register(&filter_node);

    PhysicalSeqScan scan(tbl, {0, 1, 2, 3}, rtxn.get(), {}, nullptr, &tel,
                         &scan_node, pred->Clone(), &filter_node,
                         /*preserve_order=*/false);
    auto rows = DrainSource(&scan);
    ASSERT_EQ(rows.size(), 5u);
    EXPECT_EQ(rows[0][0].GetInt4(), 1);
    EXPECT_EQ(rows[4][0].GetInt4(), 17);
    EXPECT_EQ(rows[4][2].GetText(), "wide_17_" + std::string(64, 'a'));

    ASSERT_EQ(tel.records.size(), 2u);
    EXPECT_EQ(tel.records[0].actual_rows, 20u);  // scan_node (pre-filter)
    EXPECT_EQ(tel.records[1].actual_rows, 5u);   // filter_node (post-filter)
  }

  // Subtest C: Zero-column pure filter (`1 = 0`, `early_targets.empty()`).
  {
    detail::PipelineTelemetryTable tel;
    PhysicalSeqScanNode scan_node(tbl, {0, 1, 2, 3}, {});
    auto false_pred = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0)));
    PhysicalFilterNode filter_node(false_pred->Clone(), {}, nullptr);
    tel.Register(&scan_node);
    tel.Register(&filter_node);

    PhysicalSeqScan scan(tbl, {0, 1, 2, 3}, rtxn.get(), {}, nullptr, &tel,
                         &scan_node, false_pred->Clone(), &filter_node, false);
    auto rows = DrainSource(&scan);
    EXPECT_TRUE(rows.empty());
    EXPECT_EQ(tel.records[0].actual_rows, 20u);
    EXPECT_EQ(tel.records[1].actual_rows, 0u);
  }

  // Subtest D: Runtime fallback (`use_two_stage == false`) when `active_rfs`
  // (col 0) + `pushed_filter` (col 1) together cover 100% of projected columns
  // `{0, 1}`. `pushed_filter` MUST STILL be evaluated!
  {
    auto reg = std::make_shared<RuntimeFilterRegistry>();
    auto rf =
        std::make_shared<RuntimeFilterState>(7, LogicalType{TypeId::INT4});
    rf->total_build_rows = 10;
    for (int32_t id = 1; id <= 10; ++id) {
      rf->RecordNonNullValue(Value::MakeInt4(id));
    }
    rf->published = true;
    reg->Publish(7, rf);

    ExecContext ctx;
    ctx.config.enable_runtime_filter = true;
    ctx.state.runtime_filters = reg;

    auto grp_eq_3 = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(1u, LogicalType{TypeId::INT4}),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(3)));

    PhysicalSeqScan scan(tbl, {0, 1}, rtxn.get(),
                         {RuntimeFilterProbeSpec{7, 0, 0}}, &ctx, nullptr,
                         nullptr, std::move(grp_eq_3), nullptr, false);
    auto rows = DrainSource(&scan);
    // In id in [1..10], id % 4 == 3 matches only id = 3 and id = 7!
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(rows[0][0].GetInt4(), 3);
    EXPECT_EQ(rows[1][0].GetInt4(), 7);
  }

  ASSERT_TRUE(txn_mgr.Commit(rtxn.get()).ok());
}

TEST(StorageExecBkaTest, IndexScanRangeScanCancellationCleansUpIterator) {
  test::ScopedTempDir tmp("rocksql_storage_bka_index_scan_range_cancel");
  ASSERT_TRUE(tmp.CreateDir());
  auto eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto engine = std::move(eng_res).value();
  TxnManager txn_mgr(engine.get());

  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 62;
  tbl->storage_id = 62;
  tbl->schema_name = "public";
  tbl->table_name = "cancel_idx_tbl";
  tbl->pk_constraint_name = "cancel_idx_tbl_pkey";
  tbl->columns = {
      ColumnDef(0, "id", LogicalType{TypeId::INT4}, false),
      ColumnDef(1, "val", LogicalType{TypeId::INT4}, true),
  };
  tbl->pk_col_indices = {0};
  tbl->has_hidden_rowid = false;

  {
    auto wtxn = txn_mgr.Begin();
    for (int32_t id = 1; id <= 64; ++id) {
      const std::vector<Value> pk{Value::MakeInt4(id)};
      const std::vector<Value> row{Value::MakeInt4(id),
                                   Value::MakeInt4(id * 2)};
      ASSERT_TRUE(
          wtxn->BufferPut(KeyCodec::EncodeTableLogicalKey(tbl->table_id, pk),
                          RowCodec::EncodeLiveRow(1, row), WriteIntent::INSERT)
              .ok());
    }
    ASSERT_TRUE(wtxn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(wtxn.get()).ok());
  }

  auto rtxn = txn_mgr.Begin();
  SessionActivity activity(/*pid=*/1);
  activity.BeginStatementExecution(/*statement_timeout_ms=*/0);
  ExecContext ctx;
  ctx.services.activity = &activity;

  // PK range scan `id >= 1 AND id <= 64` with `max_batch_rows = 8`:
  // First batch succeeds (8 rows); after requesting cancel, the next
  // `GetData()` MUST return `QUERY_CANCELED` and release its iterator cleanly
  // so `Close()` / transaction teardown succeed without hanging.
  PhysicalIndexScanSpec spec;
  spec.is_covering = false;
  spec.scan_direction = ScanDirection::FORWARD;
  PhysicalIndexScanRange rng;
  rng.is_point_lookup = false;
  rng.range_low = PhysicalIndexKeyBound{
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)), true};
  rng.range_high = PhysicalIndexKeyBound{
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(64)), true};
  spec.ranges.push_back(std::move(rng));

  PhysicalIndexScan scan(tbl, std::move(spec), {0, 1}, rtxn.get(), &ctx, {},
                         nullptr, nullptr, /*max_batch_rows=*/8);
  DataChunk chunk;
  chunk.Initialize(scan.OutputTypes(), 8);

  auto first = scan.GetData(&chunk);
  ASSERT_TRUE(first.ok()) << first.status().message();
  EXPECT_EQ(first.value(), SourceResult::HAVE_MORE_OUTPUT);
  EXPECT_EQ(chunk.size(), 8u);

  activity.RequestCancel();
  auto cancelled = scan.GetData(&chunk);
  ASSERT_FALSE(cancelled.ok());
  EXPECT_EQ(cancelled.status().sql_state(), SqlState::QUERY_CANCELED);

  scan.Close();
  activity.EndStatementExecution();
  ASSERT_TRUE(txn_mgr.Commit(rtxn.get()).ok());
}

TEST(StorageExecBkaTest,
     BatchPointLookupAndAdaptiveInljRuntimeFilterPropagation) {
  test::ScopedTempDir tmp("rocksql_storage_bka_bka_inlj_rf_prop");
  ASSERT_TRUE(tmp.CreateDir());
  auto eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto engine = std::move(eng_res).value();
  TxnManager txn_mgr(engine.get());

  // Inner table: (id INT PRIMARY KEY, grp INT, tag INT)
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 63;
  tbl->storage_id = 63;
  tbl->schema_name = "public";
  tbl->table_name = "bka_rf_inner";
  tbl->pk_constraint_name = "bka_rf_inner_pkey";
  tbl->columns = {
      ColumnDef(0, "id", LogicalType{TypeId::INT4}, false),
      ColumnDef(1, "grp", LogicalType{TypeId::INT4}, false),
      ColumnDef(2, "tag", LogicalType{TypeId::INT4}, false),
  };
  tbl->pk_col_indices = {0};
  tbl->has_hidden_rowid = false;

  {
    auto wtxn = txn_mgr.Begin();
    for (int32_t id = 1; id <= 20; ++id) {
      const std::vector<Value> pk{Value::MakeInt4(id)};
      const std::vector<Value> row{
          Value::MakeInt4(id),
          Value::MakeInt4(id % 4),   // grp in {0, 1, 2, 3}
          Value::MakeInt4(id * 10),  // tag
      };
      ASSERT_TRUE(
          wtxn->BufferPut(KeyCodec::EncodeTableLogicalKey(tbl->table_id, pk),
                          RowCodec::EncodeLiveRow(1, row), WriteIntent::INSERT)
              .ok());
    }
    ASSERT_TRUE(wtxn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(wtxn.get()).ok());
  }

  auto rtxn = txn_mgr.Begin();

  auto make_pk_spec = []() {
    PhysicalIndexScanSpec spec;
    PhysicalIndexScanRange rng;
    rng.is_point_lookup = true;
    rng.eq_prefix_exprs.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));
    spec.ranges.push_back(std::move(rng));
    return spec;
  };

  // Build RF #10: single-column filter allowing `grp == 1` (slot 1, table col 1).
  // Build RF #11: composite filter allowing `(grp, tag) == (1, 50)` or `(1, 90)`.
  // Build RF #12: AlwaysFalse (empty build).
  auto registry = std::make_shared<RuntimeFilterRegistry>();
  {
    auto rf_single =
        std::make_shared<RuntimeFilterState>(10, LogicalType{TypeId::INT4});
    rf_single->BeginIncrementalSpilled(kDefaultWorkMemBytes);
    const std::vector<LogicalType> single_type{LogicalType{TypeId::INT4}};
    RowLayout single_lay(single_type);
    DataChunk one_row;
    one_row.Initialize(single_type, 1);
    one_row.data(0).SetInt4(0, 1);
    one_row.SetCardinality(1);
    rf_single->AddIncrementalKey(Value::MakeInt4(1),
                                 single_lay.HashChunkRow(one_row, 0, 0));
    rf_single->total_build_rows = 1;
    rf_single->FinalizeExactOrBitset();
    rf_single->published = true;
    registry->Publish(10, rf_single);

    const std::vector<LogicalType> c_types{LogicalType{TypeId::INT4},
                                           LogicalType{TypeId::INT4}};
    auto rf_comp = std::make_shared<RuntimeFilterState>(11, c_types);
    RowLayout comp_lay(c_types);
    TupleDataCollection comp_tc(comp_lay);
    DataChunk comp_chunk;
    comp_chunk.Initialize(c_types, 2);
    comp_chunk.data(0).SetInt4(0, 1);
    comp_chunk.data(1).SetInt4(0, 50);
    comp_chunk.data(0).SetInt4(1, 1);
    comp_chunk.data(1).SetInt4(1, 90);
    comp_chunk.SetCardinality(2);
    comp_tc.AppendChunk(comp_chunk);
    const std::vector<size_t> bcols{0u, 1u};
    rf_comp->BuildCompositeFromInMemoryBuild(comp_lay, comp_tc, bcols, 2, 2,
                                             {false, false}, 2,
                                             kDefaultWorkMemBytes);
    registry->Publish(11, rf_comp);

    auto rf_empty =
        std::make_shared<RuntimeFilterState>(12, LogicalType{TypeId::INT4});
    rf_empty->total_build_rows = 0;
    rf_empty->has_non_null_key = false;
    rf_empty->published = true;
    registry->Publish(12, rf_empty);
  }

  ExecContext ctx;
  ctx.state.runtime_filters = registry;

  // 1. Direct `BatchPointLookup()` with composite RF and duplicate/NULL keys:
  //    outer keys = [1, 5, NULL, 5, 9, 13]
  //    - id=1  (grp=1, tag=10)  -> rejected by composite RF
  //    - id=5  (grp=1, tag=50)  -> passes (rows 1 and 3 share the same slot!)
  //    - NULL                   -> kNoMatch
  //    - id=9  (grp=1, tag=90)  -> passes
  //    - id=13 (grp=1, tag=130) -> rejected by composite RF
  {
    std::vector<RuntimeFilterProbeSpec> probes{
        RuntimeFilterProbeSpec{10, 1, 1},
        RuntimeFilterProbeSpec{11, 1, 1, {1u, 2u}, {1u, 2u}},
    };
    PhysicalIndexScan bka_scan(tbl, make_pk_spec(), {0, 1, 2}, rtxn.get(), &ctx,
                               std::move(probes));
    EXPECT_TRUE(bka_scan.IsSinglePointLookupSpec());

    Vector key_vec(LogicalType{TypeId::INT4}, 6);
    key_vec.SetValue(0, Value::MakeInt4(1));
    key_vec.SetValue(1, Value::MakeInt4(5));
    key_vec.SetNull(2);
    key_vec.SetValue(3, Value::MakeInt4(5));
    key_vec.SetValue(4, Value::MakeInt4(9));
    key_vec.SetValue(5, Value::MakeInt4(13));
    std::vector<Vector> key_vecs;
    key_vecs.push_back(std::move(key_vec));

    DataChunk inner_chunk;
    inner_chunk.Initialize(bka_scan.OutputTypes(), kStandardVectorSize);
    std::vector<uint32_t> mapping;
    uint64_t total_hits = 0;
    ASSERT_TRUE(
        bka_scan
            .BatchPointLookup(key_vecs, 6, &inner_chunk, &mapping, &total_hits)
            .ok());

    // `inner_chunk` is NOT sliced in place so all unique indices remain valid.
    EXPECT_EQ(inner_chunk.size(), 4u);
    EXPECT_EQ(total_hits, 3u);
    ASSERT_EQ(mapping.size(), 6u);
    EXPECT_EQ(mapping[0], PhysicalIndexScan::kNoMatch);
    ASSERT_NE(mapping[1], PhysicalIndexScan::kNoMatch);
    EXPECT_EQ(mapping[2], PhysicalIndexScan::kNoMatch);
    EXPECT_EQ(mapping[3], mapping[1]);
    ASSERT_NE(mapping[4], PhysicalIndexScan::kNoMatch);
    EXPECT_EQ(mapping[5], PhysicalIndexScan::kNoMatch);
    EXPECT_EQ(inner_chunk.data(0).GetInt4(mapping[1]), 5);
    EXPECT_EQ(inner_chunk.data(0).GetInt4(mapping[4]), 9);
  }

  // 2. Direct `BatchPointLookup()` with AlwaysFalse RF short-circuits cleanly.
  {
    std::vector<RuntimeFilterProbeSpec> probes{
        RuntimeFilterProbeSpec{12, 1, 1}};
    PhysicalIndexScan bka_scan(tbl, make_pk_spec(), {0, 1, 2}, rtxn.get(), &ctx,
                               std::move(probes));
    Vector key_vec(LogicalType{TypeId::INT4}, 2);
    key_vec.SetValue(0, Value::MakeInt4(1));
    key_vec.SetValue(1, Value::MakeInt4(5));
    std::vector<Vector> key_vecs;
    key_vecs.push_back(std::move(key_vec));

    DataChunk inner_chunk;
    inner_chunk.Initialize(bka_scan.OutputTypes(), kStandardVectorSize);
    std::vector<uint32_t> mapping;
    uint64_t total_hits = 99;
    ASSERT_TRUE(
        bka_scan
            .BatchPointLookup(key_vecs, 2, &inner_chunk, &mapping, &total_hits)
            .ok());
    EXPECT_EQ(total_hits, 0u);
    EXPECT_EQ(inner_chunk.size(), 0u);
    ASSERT_EQ(mapping.size(), 2u);
    EXPECT_EQ(mapping[0], PhysicalIndexScan::kNoMatch);
    EXPECT_EQ(mapping[1], PhysicalIndexScan::kNoMatch);
  }

  // 3. `IndexNestedLoopProbeOp` and BOTH branches of `AdaptiveInljProbeOp`
  //    (staying on BKA-INLJ vs switching to HashJoin SeqScan) propagate
  //    `inner_rf_probes` identically across INNER, LEFT, SEMI, and ANTI!
  const std::vector<LogicalType> outer_types{LogicalType{TypeId::INT4}};
  const std::vector<LogicalType> inner_types{LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::INT4}};
  const std::vector<RuntimeFilterProbeSpec> single_rf{
      RuntimeFilterProbeSpec{10, 1, 1}};  // grp == 1 -> ids {1, 5, 9, 13, 17}

  DataChunk outer_chunk;
  outer_chunk.Initialize(outer_types, 6);
  const std::vector<int32_t> outer_ids{1, 2, 5, 6, 9, 99};
  for (size_t i = 0; i < outer_ids.size(); ++i) {
    outer_chunk.data(0).SetInt4(i, outer_ids[i]);
  }
  outer_chunk.SetCardinality(outer_ids.size());

  auto run_op = [&](PhysicalOperator* op) {
    std::vector<std::vector<Value>> rows;
    DataChunk out;
    out.Initialize(op->OutputTypes(), kStandardVectorSize);
    while (true) {
      auto res = op->Execute(outer_chunk, &out);
      EXPECT_TRUE(res.ok()) << res.status().message();
      for (size_t r = 0; r < out.size(); ++r) {
        std::vector<Value> row;
        for (size_t c = 0; c < out.column_count(); ++c) {
          row.push_back(out.data(c).GetValue(r));
        }
        rows.push_back(std::move(row));
      }
      if (!res.ok() || res.value() != OperatorResult::HAVE_MORE_OUTPUT) {
        break;
      }
    }
    while (true) {
      out.Reset();
      auto res = op->Drain(&out);
      EXPECT_TRUE(res.ok()) << res.status().message();
      for (size_t r = 0; r < out.size(); ++r) {
        std::vector<Value> row;
        for (size_t c = 0; c < out.column_count(); ++c) {
          row.push_back(out.data(c).GetValue(r));
        }
        rows.push_back(std::move(row));
      }
      if (!res.ok() || res.value() == OperatorResult::FINISHED) {
        break;
      }
    }
    op->Close();
    return rows;
  };

  for (JoinType jt :
       {JoinType::INNER, JoinType::LEFT, JoinType::SEMI, JoinType::ANTI}) {
    const std::vector<LogicalType> out_types =
        (jt == JoinType::SEMI || jt == JoinType::ANTI)
            ? outer_types
            : std::vector<LogicalType>{
                  LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
                  LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4}};

    // (a) Direct `IndexNestedLoopProbeOp` (BKA-INLJ with RF).
    IndexNestedLoopProbeOp direct_inlj(
        jt, /*output_outer_first=*/true, outer_types, inner_types, out_types,
        tbl, make_pk_spec(), {0, 1, 2}, nullptr, nullptr, rtxn.get(), &ctx,
        nullptr, nullptr, std::nullopt, single_rf);
    auto direct_rows = run_op(&direct_inlj);

    // (b) `AdaptiveInljProbeOp` staying on INLJ branch (`actual_outer == 6`).
    AdaptiveInljProbeOp adaptive_stay(
        jt, /*output_outer_first=*/true, outer_types, inner_types, out_types,
        tbl, make_pk_spec(), {0, 1, 2}, nullptr, nullptr,
        /*estimated_outer_rows=*/6.0,
        []() -> std::optional<uint64_t> { return 6u; }, rtxn.get(), &ctx,
        nullptr, nullptr, nullptr, AdaptiveJoinCostSpec{}, single_rf);
    auto stay_rows = run_op(&adaptive_stay);

    // (c) `AdaptiveInljProbeOp` switching to HashJoin fallback (`actual_outer =
    //     10000` vs `estimated = 1.0`, forcing SeqScan build with `single_rf`).
    AdaptiveInljProbeOp adaptive_hj(
        jt, /*output_outer_first=*/true, outer_types, inner_types, out_types,
        tbl, make_pk_spec(), {0, 1, 2}, nullptr, nullptr,
        /*estimated_outer_rows=*/1.0,
        []() -> std::optional<uint64_t> { return 10000u; }, rtxn.get(), &ctx,
        nullptr, nullptr, nullptr, AdaptiveJoinCostSpec{}, single_rf);
    auto hj_rows = run_op(&adaptive_hj);

    auto sort_by_outer_id = [](std::vector<std::vector<Value>>* rows) {
      std::sort(rows->begin(), rows->end(),
                [](const std::vector<Value>& a, const std::vector<Value>& b) {
                  return a[0].GetInt4() < b[0].GetInt4();
                });
    };
    sort_by_outer_id(&direct_rows);
    sort_by_outer_id(&stay_rows);
    sort_by_outer_id(&hj_rows);

    EXPECT_EQ(direct_rows, stay_rows);
    EXPECT_EQ(direct_rows, hj_rows);

    if (jt == JoinType::INNER || jt == JoinType::SEMI) {
      // Only ids {1, 5, 9} have grp == 1 and survive the RF!
      ASSERT_EQ(direct_rows.size(), 3u);
      EXPECT_EQ(direct_rows[0][0].GetInt4(), 1);
      EXPECT_EQ(direct_rows[1][0].GetInt4(), 5);
      EXPECT_EQ(direct_rows[2][0].GetInt4(), 9);
    } else if (jt == JoinType::LEFT) {
      // All 6 outer rows emitted; ids {2, 6, 99} have NULL inner columns.
      ASSERT_EQ(direct_rows.size(), 6u);
      EXPECT_FALSE(direct_rows[0][1].IsNull());
      EXPECT_TRUE(direct_rows[1][1].IsNull());
      EXPECT_FALSE(direct_rows[2][1].IsNull());
      EXPECT_TRUE(direct_rows[3][1].IsNull());
      EXPECT_FALSE(direct_rows[4][1].IsNull());
      EXPECT_TRUE(direct_rows[5][1].IsNull());
    } else if (jt == JoinType::ANTI) {
      // Outer rows {2, 6, 99} have no surviving match.
      ASSERT_EQ(direct_rows.size(), 3u);
      EXPECT_EQ(direct_rows[0][0].GetInt4(), 2);
      EXPECT_EQ(direct_rows[1][0].GetInt4(), 6);
      EXPECT_EQ(direct_rows[2][0].GetInt4(), 99);
    }
  }

  ASSERT_TRUE(txn_mgr.Commit(rtxn.get()).ok());
}

TEST(StorageExecBkaTest,
     NonBkaInljResetForResolvedRangesAppliesRuntimeFilters) {
  test::ScopedTempDir tmp("rocksql_storage_bka_non_bka_inlj_rf");
  ASSERT_TRUE(tmp.CreateDir());
  auto eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto engine = std::move(eng_res).value();
  TxnManager txn_mgr(engine.get());

  // Inner table: (id INT PRIMARY KEY, grp INT, tag INT) with NON-UNIQUE
  // secondary index on `grp` so `IsSinglePointLookupSpec()` is FALSE and
  // `IndexNestedLoopProbeOp` uses the non-BKA `ResetForResolvedRanges() ->
  // GetData()` path!
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 64;
  tbl->storage_id = 64;
  tbl->schema_name = "public";
  tbl->table_name = "non_bka_rf_inner";
  tbl->pk_constraint_name = "non_bka_rf_inner_pkey";
  tbl->columns = {
      ColumnDef(0, "id", LogicalType{TypeId::INT4}, false),
      ColumnDef(1, "grp", LogicalType{TypeId::INT4}, false),
      ColumnDef(2, "tag", LogicalType{TypeId::INT4}, false),
  };
  tbl->pk_col_indices = {0};
  tbl->has_hidden_rowid = false;

  IndexCatalogEntry grp_idx;
  grp_idx.index_id = 1;
  grp_idx.index_name = "idx_non_bka_grp";
  grp_idx.is_unique = false;
  grp_idx.key_columns = {IndexColumnDef{1u, false}};
  tbl->indexes.push_back(grp_idx);

  // Insert 12 rows: grp in {1, 2, 3}, 4 rows per grp with tag in {0, 1, 2, 3}.
  {
    auto wtxn = txn_mgr.Begin();
    for (int32_t id = 1; id <= 12; ++id) {
      const int32_t grp = ((id - 1) / 4) + 1;
      const int32_t tag = (id - 1) % 4;
      const std::vector<Value> pk{Value::MakeInt4(id)};
      const std::vector<Value> row{Value::MakeInt4(id), Value::MakeInt4(grp),
                                   Value::MakeInt4(tag)};
      ASSERT_TRUE(
          wtxn->BufferPut(KeyCodec::EncodeTableLogicalKey(tbl->table_id, pk),
                          RowCodec::EncodeLiveRow(1, row), WriteIntent::INSERT)
              .ok());
      const std::vector<Value> idx_vals{Value::MakeInt4(grp)};
      const std::vector<bool> idx_desc{false};
      ASSERT_TRUE(wtxn->BufferPut(KeyCodec::EncodeNonUniqueIndexKey(
                                      tbl->table_id, grp_idx.index_id, idx_vals,
                                      idx_desc, pk),
                                  std::string{}, WriteIntent::INSERT)
                      .ok());
    }
    ASSERT_TRUE(wtxn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(wtxn.get()).ok());
  }

  auto rtxn = txn_mgr.Begin();

  // RF #20: `tag == 2` (slot 2, table col 2) -> keeps 1 of 4 rows per grp.
  // RF #21: AlwaysFalse (empty build) -> short-circuits with 0 rows.
  auto registry = std::make_shared<RuntimeFilterRegistry>();
  {
    auto rf_tag2 =
        std::make_shared<RuntimeFilterState>(20, LogicalType{TypeId::INT4});
    rf_tag2->BeginIncrementalSpilled(kDefaultWorkMemBytes);
    const std::vector<LogicalType> single_type{LogicalType{TypeId::INT4}};
    RowLayout single_lay(single_type);
    DataChunk one_row;
    one_row.Initialize(single_type, 1);
    one_row.data(0).SetInt4(0, 2);
    one_row.SetCardinality(1);
    rf_tag2->AddIncrementalKey(Value::MakeInt4(2),
                               single_lay.HashChunkRow(one_row, 0, 0));
    rf_tag2->total_build_rows = 1;
    rf_tag2->FinalizeExactOrBitset();
    rf_tag2->published = true;
    registry->Publish(20, rf_tag2);

    auto rf_empty =
        std::make_shared<RuntimeFilterState>(21, LogicalType{TypeId::INT4});
    rf_empty->total_build_rows = 0;
    rf_empty->has_non_null_key = false;
    rf_empty->published = true;
    registry->Publish(21, rf_empty);
  }

  ExecContext ctx;
  ctx.state.runtime_filters = registry;

  auto make_non_unique_spec = [&]() {
    PhysicalIndexScanSpec spec;
    spec.index = grp_idx;
    spec.is_covering = false;
    PhysicalIndexScanRange rng;
    rng.is_point_lookup = false;
    rng.eq_prefix_exprs.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));
    spec.ranges.push_back(std::move(rng));
    return spec;
  };

  // Confirm `IsSinglePointLookupSpec()` is false (non-BKA path).
  {
    PhysicalIndexScan check_scan(tbl, make_non_unique_spec(), {0, 1, 2},
                                 rtxn.get(), &ctx,
                                 {RuntimeFilterProbeSpec{20, 2, 2}});
    EXPECT_FALSE(check_scan.IsSinglePointLookupSpec());
  }

  const std::vector<LogicalType> outer_types{LogicalType{TypeId::INT4}};
  const std::vector<LogicalType> inner_types{LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::INT4}};
  const std::vector<LogicalType> out_types{
      LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
      LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4}};

  // Outer probes grp = 1 and grp = 3 (4 inner rows each = 8 total before RF;
  // only 2 rows have tag == 2, so 6 rows MUST be filtered by `active_rfs_`!).
  DataChunk outer_chunk;
  outer_chunk.Initialize(outer_types, 2);
  outer_chunk.data(0).SetInt4(0, 1);
  outer_chunk.data(0).SetInt4(1, 3);
  outer_chunk.SetCardinality(2);

  // 1. Selective RF (`tag == 2`): verifies row filtering AND `rf_filtered_rows`
  //    telemetry increment across multiple `ResetForResolvedRanges()` cycles.
  {
    PhysicalIndexScanNode dummy_inner_plan(
        tbl, make_non_unique_spec(), {0u, 1u, 2u},
        {ColumnSchema{"id", LogicalType{TypeId::INT4}},
         ColumnSchema{"grp", LogicalType{TypeId::INT4}},
         ColumnSchema{"tag", LogicalType{TypeId::INT4}}});
    detail::PipelineTelemetryTable telemetry;

    IndexNestedLoopProbeOp op(
        JoinType::INNER, /*output_outer_first=*/true, outer_types, inner_types,
        out_types, tbl, make_non_unique_spec(), {0, 1, 2}, nullptr, nullptr,
        rtxn.get(), &ctx, &telemetry, &dummy_inner_plan, std::nullopt,
        {RuntimeFilterProbeSpec{20, 2, 2}});

    DataChunk out;
    out.Initialize(out_types, kStandardVectorSize);
    std::vector<int32_t> matched_ids;
    while (true) {
      auto res = op.Execute(outer_chunk, &out);
      ASSERT_TRUE(res.ok()) << res.status().message();
      for (size_t r = 0; r < out.size(); ++r) {
        EXPECT_EQ(out.data(3).GetInt4(r), 2);
        matched_ids.push_back(out.data(1).GetInt4(r));
      }
      if (res.value() != OperatorResult::HAVE_MORE_OUTPUT) {
        break;
      }
    }
    op.Close();

    // grp=1 -> id=3 (tag=2), grp=3 -> id=11 (tag=2); 6 non-matching rows filtered!
    ASSERT_EQ(matched_ids, (std::vector<int32_t>{3, 11}));
    ASSERT_EQ(telemetry.records.size(), 1u);
    EXPECT_EQ(telemetry.records[0].rf_filtered_rows, 6u);
  }

  // 2. AlwaysFalse RF: short-circuits non-BKA `ResetForResolvedRanges()` ->
  //    `GetData()` with 0 matched rows.
  {
    IndexNestedLoopProbeOp op(JoinType::INNER, /*output_outer_first=*/true,
                              outer_types, inner_types, out_types, tbl,
                              make_non_unique_spec(), {0, 1, 2}, nullptr,
                              nullptr, rtxn.get(), &ctx, nullptr, nullptr,
                              std::nullopt, {RuntimeFilterProbeSpec{21, 2, 2}});

    DataChunk out;
    out.Initialize(out_types, kStandardVectorSize);
    auto res = op.Execute(outer_chunk, &out);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(out.size(), 0u);
    op.Close();
  }

  ASSERT_TRUE(txn_mgr.Commit(rtxn.get()).ok());
}

}  // namespace
}  // namespace rocksql
