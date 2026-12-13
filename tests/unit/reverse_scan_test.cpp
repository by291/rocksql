// =============================================================================
// Unit tests for RockSQL
//   MVCC Reverse Iteration (SortedSpillFile, SpillMergeCursor,
//   TxnWriteBuffer::Iterator, TxnIterator, SSI SIRead) & Backward Index Scan
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "runtime/vector/data_chunk.hpp"
#include "execution/operators/scan_operators.hpp"
#include "optimizer/cost_model.hpp"
#include "planner/logical_plan.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "runtime/resource/sorted_spill_file.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql {
namespace {

std::filesystem::path FreshReverseDir(const std::string& suffix) {
  auto dir = std::filesystem::temp_directory_path() /
             ("rocksql_p3_2b_rev_" + suffix);
  std::filesystem::remove_all(dir);
  return dir;
}

using KvList = std::vector<std::pair<std::string, std::string>>;

KvList DrainTxnIter(TxnIterator* it) {
  KvList out;
  while (it->Valid()) {
    out.emplace_back(std::string(it->LogicalKey()), std::string(it->Value()));
    it->Next();
  }
  EXPECT_TRUE(it->status().ok()) << it->status().message();
  return out;
}

KvList Reversed(KvList list) {
  std::reverse(list.begin(), list.end());
  return list;
}

// =============================================================================
// 1. SortedSpillFile & SpillMergeCursor Backward Exact Mirror Equivalence
// =============================================================================

TEST(ReverseScanUnitTest,
     SortedSpillFileAndMergeCursorBackwardExactMirrorIncludingOversizedBlock) {
  const auto dir = FreshReverseDir("spill_store");
  std::filesystem::create_directories(dir);

  SortedSpillFile store(dir.string(), "rev_test");

  // Run 0: 400 keys spanning > 2 sparse 64 KiB blocks, plus an oversized 80 KiB
  // record in the middle to stress multi-block & >64 KiB backward block loads.
  {
    std::vector<std::pair<std::string, std::string>> run0;
    for (int i = 0; i < 400; ++i) {
      char kbuf[32];
      std::snprintf(kbuf, sizeof(kbuf), "k_%04d", i);
      std::string val = (i == 200)
                            ? std::string(80 * 1024, 'X')
                            : ("r0_val_" + std::string(350, 'a') +
                               std::to_string(i));
      run0.emplace_back(kbuf, std::move(val));
    }
    size_t idx = 0;
    ASSERT_TRUE(store
                    .AppendSortedRun([&](std::string_view* k,
                                         std::string_view* v) -> bool {
                      if (idx >= run0.size()) {
                        return false;
                      }
                      *k = run0[idx].first;
                      *v = run0[idx].second;
                      ++idx;
                      return true;
                    })
                    .ok());
  }

  // Run 1: overwrites every 5th key and adds interleaved keys.
  {
    std::vector<std::pair<std::string, std::string>> run1;
    for (int i = 0; i < 400; i += 5) {
      char kbuf[32];
      std::snprintf(kbuf, sizeof(kbuf), "k_%04d", i);
      run1.emplace_back(kbuf, "r1_override_" + std::to_string(i));
    }
    run1.emplace_back("k_0150_extra", "r1_extra");
    std::sort(run1.begin(), run1.end());
    size_t idx = 0;
    ASSERT_TRUE(store
                    .AppendSortedRun([&](std::string_view* k,
                                         std::string_view* v) -> bool {
                      if (idx >= run1.size()) {
                        return false;
                      }
                      *k = run1[idx].first;
                      *v = run1[idx].second;
                      ++idx;
                      return true;
                    })
                    .ok());
  }

  // In-memory sorted map overriding a subset of keys and adding new endpoints.
  std::map<std::string, std::string> mem_map = {
      {"k_0000", "mem_first"},
      {"k_0199", "mem_199"},
      {"k_0200", "mem_200_override"},
      {"k_0399", "mem_last"},
      {"k_0450", "mem_tail"},
  };

  struct MapSource final : SpillMergeCursor::MemorySource {
    ScanDirection dir = ScanDirection::FORWARD;
    std::map<std::string, std::string>::const_iterator cur;
    std::map<std::string, std::string>::const_iterator end;
    std::map<std::string, std::string>::const_reverse_iterator rcur;
    std::map<std::string, std::string>::const_reverse_iterator rend;

    [[nodiscard]] bool Valid() const noexcept override {
      return (dir == ScanDirection::FORWARD) ? (cur != end) : (rcur != rend);
    }
    [[nodiscard]] std::string_view Key() const noexcept override {
      return (dir == ScanDirection::FORWARD) ? std::string_view(cur->first)
                                             : std::string_view(rcur->first);
    }
    [[nodiscard]] std::string_view Value() const noexcept override {
      return (dir == ScanDirection::FORWARD) ? std::string_view(cur->second)
                                             : std::string_view(rcur->second);
    }
    void Next() override {
      if (dir == ScanDirection::FORWARD) {
        ++cur;
      } else {
        ++rcur;
      }
    }
  };

  auto run_merge = [&](std::string_view lo, std::string_view hi,
                       ScanDirection dir) -> KvList {
    MapSource src;
    src.dir = dir;
    src.cur = mem_map.begin();
    src.end = mem_map.end();
    src.rcur = mem_map.rbegin();
    src.rend = mem_map.rend();

    SpillMergeCursor cursor(store, MergeOrder::NEWEST_FIRST, lo, hi, &src, dir);
    KvList out;
    std::string prev_key;
    bool has_prev = false;
    while (cursor.Valid()) {
      const std::string key(cursor.Key());
      const std::string val(cursor.Value());
      // Deduplicate keeping newest generation (identical to TxnWriteBuffer).
      if (!has_prev || key != prev_key) {
        out.emplace_back(key, val);
        prev_key = key;
        has_prev = true;
      }
      cursor.Next();
    }
    EXPECT_TRUE(cursor.status().ok()) << cursor.status().message();
    return out;
  };

  // Test full scan, mid-block sub-ranges, oversized record boundary, single
  // key, out-of-range, and inverted intervals.
  const std::vector<std::pair<std::string, std::string>> ranges = {
      {"", ""},
      {"k_0000", "k_0001"},
      {"k_0050", "k_0310"},
      {"k_0195", "k_0205"},
      {"k_0200", "k_0201"},
      {"k_0390", ""},
      {"", "k_0010"},
      {"k_0500", "k_0600"},
      {"k_0200", "k_0100"},
  };

  for (const auto& [lo, hi] : ranges) {
    const KvList fwd = run_merge(lo, hi, ScanDirection::FORWARD);
    const KvList bwd = run_merge(lo, hi, ScanDirection::BACKWARD);
    EXPECT_EQ(bwd, Reversed(fwd)) << "Range mismatch for [" << lo << ", " << hi
                                  << ")";
  }

  store.Reset();
  std::filesystem::remove_all(dir);
}

// =============================================================================
// 2. TxnIterator Backward MVCC Versions, Tombstones, RYOW Spill & SSI 40001
// =============================================================================

TEST(ReverseScanUnitTest,
     TxnIteratorBackwardMvccVersionsTombstonesSpilledRyowAndSsiConflict) {
  const auto dir = FreshReverseDir("txn_iter_mvcc");
  std::filesystem::create_directories(dir / "tmp");

  auto engine = RocksEngine::Open(dir.string()).value();
  TxnBufferConfig spill_cfg;
  spill_cfg.spill_bytes = 2048;
  spill_cfg.spill_dir = (dir / "tmp").string();
  TxnManager txn_mgr(engine.get(), /*sync_wal=*/false, GroupCommitConfig{},
                     spill_cfg);

  // Commit v1 rows (`k00`..`k19`) at ts1.
  {
    auto t1 = txn_mgr.Begin(IsolationLevel::REPEATABLE_READ);
    for (int i = 0; i < 20; ++i) {
      char kb[16];
      std::snprintf(kb, sizeof(kb), "row_%02d", i);
      ASSERT_TRUE(
          t1->BufferPut(kb, "v1_" + std::to_string(i), WriteIntent::INSERT)
              .ok());
    }
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(t1.get()).ok());
  }

  // Commit v2 updates on even rows and tombstones on multiples of 3 at ts2.
  {
    auto t2 = txn_mgr.Begin(IsolationLevel::REPEATABLE_READ);
    for (int i = 0; i < 20; ++i) {
      char kb[16];
      std::snprintf(kb, sizeof(kb), "row_%02d", i);
      if (i % 3 == 0) {
        ASSERT_TRUE(t2->BufferDelete(kb).ok());
      } else if (i % 2 == 0) {
        ASSERT_TRUE(t2->BufferPut(kb, "v2_" + std::to_string(i),
                                  WriteIntent::UPDATE_OR_DELETE)
                        .ok());
      }
    }
    ASSERT_TRUE(t2->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(t2.get()).ok());
  }

  // Open a pinned snapshot txn (inherits tiny 2 KiB spill threshold so its RYOW
  // write buffer spills across multiple runs!).
  auto reader_txn = txn_mgr.Begin(IsolationLevel::REPEATABLE_READ);

  // Commit v3 AFTER `reader_txn` started (must stay invisible to `reader_txn`).
  {
    auto t3 = txn_mgr.Begin(IsolationLevel::REPEATABLE_READ);
    ASSERT_TRUE(t3->BufferPut("row_05", "v3_future_invisible",
                              WriteIntent::UPDATE_OR_DELETE)
                    .ok());
    ASSERT_TRUE(t3->BufferPut("row_99", "v3_new_invisible", WriteIntent::INSERT)
                    .ok());
    ASSERT_TRUE(t3->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(t3.get()).ok());
  }

  // Stage RYOW updates, deletes, new inserts, and a rolled-back savepoint
  // (`ERASED` markers) inside `reader_txn`, forcing spill to disk.
  for (int i = 0; i < 15; ++i) {
    char kb[16];
    std::snprintf(kb, sizeof(kb), "row_%02d", i);
    if (i == 1 || i == 7) {
      ASSERT_TRUE(reader_txn->BufferDelete(kb).ok());
    } else if (i == 3) {
      // Resurrect tombstone `row_03` via RYOW!
      ASSERT_TRUE(
          reader_txn->BufferPut(kb, "ryow_resurrected_03", WriteIntent::INSERT)
              .ok());
    } else if (i % 4 == 0) {
      ASSERT_TRUE(reader_txn
                      ->BufferPut(kb, "ryow_pad_" + std::string(300, 'z'),
                                  WriteIntent::UPDATE_OR_DELETE)
                      .ok());
    }
    ASSERT_TRUE(reader_txn->CommitStatement().ok());
  }

  reader_txn->Savepoint("sp1");
  ASSERT_TRUE(
      reader_txn->BufferPut("row_11", "rolled_back_11", WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(reader_txn->CommitStatement().ok());
  ASSERT_TRUE(reader_txn->RollbackToSavepoint("sp1").ok());

  // Verify exact forward vs backward mirror across full & sliced ranges.
  const std::vector<std::pair<std::string, std::string>> scan_ranges = {
      {"row_00", "row_99"},
      {"row_03", "row_15"},
      {"row_00", "row_04"},
      {"row_10", ""},
      {"", "row_06"},
  };
  for (const auto& [lo, hi] : scan_ranges) {
    auto fwd_it = reader_txn->ScanRange(lo, hi, ScanDirection::FORWARD);
    auto bwd_it = reader_txn->ScanRange(lo, hi, ScanDirection::BACKWARD);
    const KvList fwd = DrainTxnIter(fwd_it.get());
    const KvList bwd = DrainTxnIter(bwd_it.get());
    EXPECT_EQ(bwd, Reversed(fwd)) << "TxnIterator mismatch on [" << lo << ", "
                                  << hi << ")";
  }
  txn_mgr.Abort(reader_txn.get());

  // Verify SERIALIZABLE SSI write skew is caught identically under BACKWARD
  // `ScanRange`!
  auto s1 = txn_mgr.Begin(IsolationLevel::SERIALIZABLE);
  auto s2 = txn_mgr.Begin(IsolationLevel::SERIALIZABLE);

  {
    auto it1 = s1->ScanRange("row_00", "row_20", ScanDirection::BACKWARD);
    (void)DrainTxnIter(it1.get());
  }
  {
    auto it2 = s2->ScanRange("row_00", "row_20", ScanDirection::BACKWARD);
    (void)DrainTxnIter(it2.get());
  }

  ASSERT_TRUE(s1->BufferPut("row_02", "s1_write", WriteIntent::UPDATE_OR_DELETE)
                  .ok());
  ASSERT_TRUE(s1->CommitStatement().ok());
  ASSERT_TRUE(s2->BufferPut("row_04", "s2_write", WriteIntent::UPDATE_OR_DELETE)
                  .ok());
  ASSERT_TRUE(s2->CommitStatement().ok());

  ASSERT_TRUE(txn_mgr.Commit(s1.get()).ok());
  const Status s2_commit = txn_mgr.Commit(s2.get());
  EXPECT_FALSE(s2_commit.ok());
  EXPECT_EQ(s2_commit.sql_state(), SqlState::SERIALIZATION_FAILURE);

  engine.reset();
  std::filesystem::remove_all(dir);
}

// =============================================================================
// 3. PhysicalIndexScan Backward Full Scan, Unique 0x00/0x01 Partition Alignment
//    & Full-Index Selectivity == 1.0 Without Stats
// =============================================================================

TEST(ReverseScanUnitTest,
     PhysicalIndexScanBackwardFullUniqueNullPartitionsAndFullSelectivity) {
  const auto dir = FreshReverseDir("index_scan_bwd");

  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE t ("
                            "  id INT PRIMARY KEY,"
                            "  u_asc INT UNIQUE,"
                            "  u_desc INT,"
                            "  v INT"
                            ")")
                  .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE UNIQUE INDEX idx_u_desc ON t (u_desc DESC)").ok());
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_v ON t (v)").ok());

  // Insert mix of non-NULL and NULL values into both unique and non-unique
  // indexes (WITHOUT running ANALYZE so full-index selectivity without stats is
  // also verified!).
  ASSERT_TRUE(sess->Execute("INSERT INTO t VALUES "
                            "(1, 20, 20, 100), "
                            "(2, NULL, NULL, 200), "
                            "(3, 10, 10, NULL), "
                            "(4, 30, 30, 100), "
                            "(5, NULL, NULL, 300)")
                  .ok());

  auto tbl = db->catalog()->GetTable("public", "t").value();
  ASSERT_NE(tbl, nullptr);

  auto find_idx = [&](const std::string& name) -> IndexCatalogEntry {
    for (const auto& idx : tbl->indexes) {
      if (idx.index_name == name) {
        return idx;
      }
    }
    ADD_FAILURE() << "Missing index " << name;
    return IndexCatalogEntry{};
  };

  const IndexCatalogEntry idx_u_asc = find_idx("t_u_asc_key");
  const IndexCatalogEntry idx_u_desc = find_idx("idx_u_desc");
  const IndexCatalogEntry idx_v = find_idx("idx_v");

  // Without TableStats, an unbounded full-index scan MUST report selectivity
  // == 1.0 (NOT kDefaultRangeSelectivity == 0.3!).
  {
    IndexScanSpec full_spec;
    full_spec.index = idx_v;
    full_spec.ranges.push_back(IndexScanRange{});
    EXPECT_TRUE(full_spec.IsFullIndexScan());
    EXPECT_DOUBLE_EQ(
        CostModel::EstimateIndexSpecSelectivity(*tbl, full_spec, db->catalog()->View()),
        1.0);
  }

  // Helper running `PhysicalIndexScan` directly against a read-only snapshot.
  auto scan_col_values =
      [&](std::optional<IndexCatalogEntry> idx, uint32_t col_idx,
          ScanDirection dir,
          std::optional<bool> unique_nulls_first = std::nullopt)
      -> std::vector<std::optional<int32_t>> {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    PhysicalIndexScanSpec spec;
    spec.index = std::move(idx);
    spec.ranges.push_back(PhysicalIndexScanRange{});
    spec.scan_direction = dir;
    spec.unique_nulls_first = unique_nulls_first;

    PhysicalIndexScan op(tbl, std::move(spec), {col_idx}, txn.get());
    DataChunk chunk;
    const std::vector<LogicalType> out_types = {LogicalType{TypeId::INT4}};
    chunk.Initialize(out_types);

    std::vector<std::optional<int32_t>> vals;
    while (true) {
      auto res = op.GetData(&chunk);
      EXPECT_TRUE(res.ok()) << res.status().message();
      for (size_t r = 0; r < chunk.size(); ++r) {
        if (chunk.data(0).IsNull(r)) {
          vals.push_back(std::nullopt);
        } else {
          vals.push_back(chunk.data(0).GetValue(r).GetInt4());
        }
      }
      if (!res.ok() || res.value() == SourceResult::FINISHED) {
        break;
      }
    }
    op.Close();
    (void)db->txn_manager()->Commit(txn.get());
    return vals;
  };

  using OptI = std::optional<int32_t>;

  // 1. PK full scan: FORWARD -> [1,2,3,4,5], BACKWARD -> [5,4,3,2,1].
  EXPECT_EQ(scan_col_values(std::nullopt, 0, ScanDirection::FORWARD),
            (std::vector<OptI>{1, 2, 3, 4, 5}));
  EXPECT_EQ(scan_col_values(std::nullopt, 0, ScanDirection::BACKWARD),
            (std::vector<OptI>{5, 4, 3, 2, 1}));

  // 2. Non-unique ASC index `idx_v`: FORWARD = ASC NULLS LAST, BACKWARD = DESC
  //    NULLS FIRST!
  EXPECT_EQ(scan_col_values(idx_v, 3, ScanDirection::FORWARD),
            (std::vector<OptI>{100, 100, 200, 300, std::nullopt}));
  EXPECT_EQ(scan_col_values(idx_v, 3, ScanDirection::BACKWARD),
            (std::vector<OptI>{std::nullopt, 300, 200, 100, 100}));

  // 3. Single-column nullable UNIQUE ASC index `u_asc`:
  //    - Default FORWARD  -> ASC NULLS LAST  ([10, 20, 30, NULL, NULL])
  //    - Default BACKWARD -> DESC NULLS FIRST ([NULL, NULL, 30, 20, 10])
  //    - Explicit `unique_nulls_first = true`  FORWARD  -> ASC NULLS FIRST
  //    - Explicit `unique_nulls_first = false` BACKWARD -> DESC NULLS LAST
  EXPECT_EQ(scan_col_values(idx_u_asc, 1, ScanDirection::FORWARD),
            (std::vector<OptI>{10, 20, 30, std::nullopt, std::nullopt}));
  EXPECT_EQ(scan_col_values(idx_u_asc, 1, ScanDirection::BACKWARD),
            (std::vector<OptI>{std::nullopt, std::nullopt, 30, 20, 10}));
  EXPECT_EQ(scan_col_values(idx_u_asc, 1, ScanDirection::FORWARD, true),
            (std::vector<OptI>{std::nullopt, std::nullopt, 10, 20, 30}));
  EXPECT_EQ(scan_col_values(idx_u_asc, 1, ScanDirection::BACKWARD, false),
            (std::vector<OptI>{30, 20, 10, std::nullopt, std::nullopt}));

  // 4. Single-column nullable UNIQUE DESC index `u_desc`:
  //    - Default FORWARD  -> DESC NULLS FIRST ([NULL, NULL, 30, 20, 10])
  //    - Default BACKWARD -> ASC NULLS LAST   ([10, 20, 30, NULL, NULL])
  EXPECT_EQ(scan_col_values(idx_u_desc, 2, ScanDirection::FORWARD),
            (std::vector<OptI>{std::nullopt, std::nullopt, 30, 20, 10}));
  EXPECT_EQ(scan_col_values(idx_u_desc, 2, ScanDirection::BACKWARD),
            (std::vector<OptI>{10, 20, 30, std::nullopt, std::nullopt}));

  sess.reset();
  db.reset();
  std::filesystem::remove_all(dir);
}

}  // namespace
}  // namespace rocksql
