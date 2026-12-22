// =============================================================================
// tests/unit/spill_store_test.cpp — Unit Tests for SortedSpillFile Primitives
// =============================================================================

#include "runtime/sorted_spill_file.hpp"
#include "runtime/spill_engine.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "storage/rocks_engine.hpp"
#include "tests/common/test_temp_dir.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

using test::ScopedTempDir;

Status AppendMapRun(SortedSpillFile* store,
                    const std::map<std::string, std::string>& entries) {
  auto it = entries.begin();
  return store->AppendSortedRun(
      [&](std::string_view* key, std::string_view* val) -> bool {
        if (it == entries.end()) {
          return false;
        }
        *key = it->first;
        *val = it->second;
        ++it;
        return true;
      });
}

std::string MakeKey(int idx) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "key_%06d", idx);
  return std::string(buf);
}

TEST(SpillStoreTest, SortedStoreMultiRunLookupRangeAndFencePruning) {
  ScopedTempDir tmp("rocksql_spill_test_multi_run");
  ASSERT_TRUE(tmp.CreateDir());
  SortedSpillFile store(tmp.path().string(), "txn_1_committed");

  // Run 0 (oldest): keys k10..k30
  ASSERT_TRUE(AppendMapRun(&store,
                           {
                               {"k10", "r0_10"},
                               {"k20", "r0_20"},
                               {"k30", "r0_30"},
                           })
                  .ok());

  // Run 1 (middle): overlapping k20, new k40
  ASSERT_TRUE(AppendMapRun(&store,
                           {
                               {"k20", "r1_20"},
                               {"k40", "r1_40"},
                           })
                  .ok());

  // Run 2 (newest): keys k25..k50, overriding k40
  ASSERT_TRUE(AppendMapRun(&store,
                           {
                               {"k25", "r2_25"},
                               {"k40", "r2_40"},
                               {"k50", "r2_50"},
                           })
                  .ok());

  ASSERT_TRUE(store.HasRuns());
  EXPECT_EQ(store.RunCount(), 3u);
  EXPECT_GT(store.TotalDiskBytes(), 0u);
  EXPECT_TRUE(fs::exists(store.file_path()));

  // Point lookups must return the newest generation across runs.
  auto v10 = store.FindNewest("k10");
  ASSERT_TRUE(v10.ok()) << v10.status().message();
  EXPECT_EQ(v10.value(), std::optional<std::string>("r0_10"));

  auto v20 = store.FindNewest("k20");
  ASSERT_TRUE(v20.ok());
  EXPECT_EQ(v20.value(), std::optional<std::string>("r1_20"));

  auto v25 = store.FindNewest("k25");
  ASSERT_TRUE(v25.ok());
  EXPECT_EQ(v25.value(), std::optional<std::string>("r2_25"));

  auto v40 = store.FindNewest("k40");
  ASSERT_TRUE(v40.ok());
  EXPECT_EQ(v40.value(), std::optional<std::string>("r2_40"));

  // Missing keys before min, between gaps, and after max return nullopt.
  for (const std::string_view missing : {"k00", "k15", "k35", "k99"}) {
    auto res = store.FindNewest(missing);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_FALSE(res.value().has_value()) << "unexpected hit for " << missing;

    auto contains = store.Contains(missing);
    ASSERT_TRUE(contains.ok());
    EXPECT_FALSE(contains.value());
  }

  for (const std::string_view present :
       {"k10", "k20", "k25", "k30", "k40", "k50"}) {
    auto contains = store.Contains(present);
    ASSERT_TRUE(contains.ok());
    EXPECT_TRUE(contains.value()) << "missing " << present;
  }

  // RunCursor must respect [start_key, end_key) half-open bounds.
  {
    auto cur = store.NewRunCursor(0, "k15", "k30");
    ASSERT_TRUE(cur.status().ok()) << cur.status().message();
    ASSERT_TRUE(cur.Valid());
    EXPECT_EQ(cur.Key(), "k20");
    EXPECT_EQ(cur.Value(), "r0_20");
    cur.Next();
    EXPECT_FALSE(cur.Valid());
    EXPECT_TRUE(cur.status().ok());
  }

  // Empty end_key denotes unbounded upper limit.
  {
    auto cur = store.NewRunCursor(2, "k30", "");
    ASSERT_TRUE(cur.status().ok());
    std::vector<std::pair<std::string, std::string>> seen;
    while (cur.Valid()) {
      seen.emplace_back(std::string(cur.Key()), std::string(cur.Value()));
      cur.Next();
    }
    ASSERT_TRUE(cur.status().ok());
    ASSERT_EQ(seen.size(), 2u);
    EXPECT_EQ(seen[0], (std::pair<std::string, std::string>{"k40", "r2_40"}));
    EXPECT_EQ(seen[1], (std::pair<std::string, std::string>{"k50", "r2_50"}));
  }

  // Fence-pruned cursor out of range yields immediately invalid cursor.
  {
    auto cur = store.NewRunCursor(0, "k40", "k50");
    EXPECT_FALSE(cur.Valid());
    EXPECT_TRUE(cur.status().ok());
  }

  const std::string path = store.file_path();
  store.Reset();
  EXPECT_FALSE(store.HasRuns());
  EXPECT_EQ(store.RunCount(), 0u);
  EXPECT_EQ(store.TotalDiskBytes(), 0u);
  EXPECT_FALSE(fs::exists(path));
}

TEST(SpillStoreTest, OversizedRecordExceedingIoBufferAndSparseStride) {
  ScopedTempDir tmp("rocksql_spill_test_oversized");
  ASSERT_TRUE(tmp.CreateDir());
  SortedSpillFile store(tmp.path().string(), "txn_2_stmt");

  const std::string big_val(160 * 1024, 'X');
  ASSERT_GT(big_val.size(), SortedSpillFile::kIoBufferBytes);
  ASSERT_GT(big_val.size(), SortedSpillFile::kSparseIndexStrideBytes);

  std::string big_val_distinct = big_val;
  big_val_distinct[0] = 'A';
  big_val_distinct[big_val_distinct.size() / 2] = 'M';
  big_val_distinct.back() = 'Z';

  ASSERT_TRUE(AppendMapRun(&store,
                           {
                               {"a_tiny", "small_head"},
                               {"b_huge", big_val_distinct},
                               {"c_tiny", "small_tail"},
                           })
                  .ok());

  auto head = store.FindNewest("a_tiny");
  ASSERT_TRUE(head.ok());
  EXPECT_EQ(head.value(), std::optional<std::string>("small_head"));

  auto huge = store.FindNewest("b_huge");
  ASSERT_TRUE(huge.ok()) << huge.status().message();
  ASSERT_TRUE(huge.value().has_value());
  EXPECT_EQ(huge.value()->size(), big_val_distinct.size());
  EXPECT_EQ(*huge.value(), big_val_distinct);

  auto tail = store.FindNewest("c_tiny");
  ASSERT_TRUE(tail.ok());
  EXPECT_EQ(tail.value(), std::optional<std::string>("small_tail"));

  // Also test a run where an oversized key + oversized value is the sole record.
  const std::string big_key(80 * 1024, 'K');
  ASSERT_TRUE(AppendMapRun(&store, {{big_key, big_val_distinct}}).ok());

  auto big_key_res = store.FindNewest(big_key);
  ASSERT_TRUE(big_key_res.ok());
  ASSERT_TRUE(big_key_res.value().has_value());
  EXPECT_EQ(*big_key_res.value(), big_val_distinct);

  // Verify RunCursor returns exact oversized bytes across blocks.
  auto cur = store.NewRunCursor(0, "", "");
  ASSERT_TRUE(cur.status().ok());
  ASSERT_TRUE(cur.Valid());
  EXPECT_EQ(cur.Key(), "a_tiny");
  EXPECT_EQ(cur.Value(), "small_head");
  cur.Next();
  ASSERT_TRUE(cur.Valid());
  EXPECT_EQ(cur.Key(), "b_huge");
  EXPECT_EQ(cur.Value(), big_val_distinct);
  cur.Next();
  ASSERT_TRUE(cur.Valid());
  EXPECT_EQ(cur.Key(), "c_tiny");
  EXPECT_EQ(cur.Value(), "small_tail");
  cur.Next();
  EXPECT_FALSE(cur.Valid());
  EXPECT_TRUE(cur.status().ok());
}

TEST(SpillStoreTest, ConcurrentRunCursorsUseIndependentPreadOffsets) {
  ScopedTempDir tmp("rocksql_spill_test_concurrent_cursors");
  ASSERT_TRUE(tmp.CreateDir());
  SortedSpillFile store(tmp.path().string(), "txn_3_committed");

  // Populate enough records (~256 KiB) to span multiple 64 KiB sparse blocks
  // and 64 KiB read-ahead refills.
  std::map<std::string, std::string> run_data;
  for (int i = 0; i < 600; ++i) {
    run_data.emplace(MakeKey(i),
                     std::string(400, static_cast<char>('a' + (i % 26))));
  }
  ASSERT_TRUE(AppendMapRun(&store, run_data).ok());

  auto c1 = store.NewRunCursor(0, "", "");
  auto c2 = store.NewRunCursor(0, MakeKey(250), MakeKey(500));
  ASSERT_TRUE(c1.status().ok());
  ASSERT_TRUE(c2.status().ok());

  std::vector<std::pair<std::string, std::string>> seq1;
  std::vector<std::pair<std::string, std::string>> seq2;

  // Interleave reads from both cursors on the same fd_.
  while (c1.Valid() || c2.Valid()) {
    if (c1.Valid()) {
      seq1.emplace_back(std::string(c1.Key()), std::string(c1.Value()));
      c1.Next();
    }
    if (c2.Valid()) {
      seq2.emplace_back(std::string(c2.Key()), std::string(c2.Value()));
      c2.Next();
    }
    if (c1.Valid()) {
      seq1.emplace_back(std::string(c1.Key()), std::string(c1.Value()));
      c1.Next();
    }
  }

  ASSERT_TRUE(c1.status().ok());
  ASSERT_TRUE(c2.status().ok());

  ASSERT_EQ(seq1.size(), 600u);
  for (int i = 0; i < 600; ++i) {
    EXPECT_EQ(seq1[i].first, MakeKey(i));
    EXPECT_EQ(seq1[i].second, run_data.at(MakeKey(i)));
  }

  ASSERT_EQ(seq2.size(), 250u);
  for (int i = 0; i < 250; ++i) {
    EXPECT_EQ(seq2[i].first, MakeKey(250 + i));
    EXPECT_EQ(seq2[i].second, run_data.at(MakeKey(250 + i)));
  }
}

TEST(SpillStoreTest, AutoCompactionBoundsRunCountAndDropsMatchingEntries) {
  ScopedTempDir tmp("rocksql_spill_test_compact");
  ASSERT_TRUE(tmp.CreateDir());
  SortedSpillFile store(tmp.path().string(), "txn_4_committed");

  constexpr int kRunCount = 20;
  ASSERT_GE(static_cast<size_t>(kRunCount),
            SortedSpillFile::kMaxRunsBeforeCompaction);

  for (int r = 0; r < kRunCount; ++r) {
    std::map<std::string, std::string> entries;
    // Key "shared" is updated across every run; newest r == 19 must win.
    entries.emplace("shared", "v_" + std::to_string(r));
    // Key "erased_later" starts live in run 0..9, then becomes ERASED in 10..19.
    entries.emplace("erased_later",
                    r < 10 ? ("live_" + std::to_string(r)) : "ERASED");
    // Key "resurrected" is ERASED in run 0..9, then live in 10..19.
    entries.emplace("resurrected",
                    r < 10 ? "ERASED" : ("alive_" + std::to_string(r)));
    // Per-run unique key.
    entries.emplace("uniq_" + MakeKey(r), "u_" + std::to_string(r));

    ASSERT_TRUE(AppendMapRun(&store, entries).ok());
  }

  ASSERT_EQ(store.RunCount(), static_cast<size_t>(kRunCount));
  const std::string old_path = store.file_path();
  ASSERT_TRUE(fs::exists(old_path));

  const Status compact_st = store.CompactRuns(
      [](std::string_view existing_val, std::string_view newer_val) {
        // Verify oldest-to-newest order by concatenating history for "shared"
        // or returning newer_val for ERASED/resurrected tests.
        if (existing_val.starts_with("v_") && newer_val.starts_with("v_")) {
          return std::string(existing_val) + "->" + std::string(newer_val);
        }
        return std::string(newer_val);
      },
      [](std::string_view val) { return val == "ERASED"; });

  ASSERT_TRUE(compact_st.ok()) << compact_st.message();
  EXPECT_EQ(store.RunCount(), 1u);
  EXPECT_FALSE(fs::exists(old_path));
  EXPECT_TRUE(fs::exists(store.file_path()));
  EXPECT_NE(store.file_path(), old_path);

  // "erased_later" must be completely dropped.
  auto erased = store.FindNewest("erased_later");
  ASSERT_TRUE(erased.ok());
  EXPECT_FALSE(erased.value().has_value());
  EXPECT_FALSE(store.Contains("erased_later").value());

  // "resurrected" must survive with newest value.
  auto res = store.FindNewest("resurrected");
  ASSERT_TRUE(res.ok());
  EXPECT_EQ(res.value(), std::optional<std::string>("alive_19"));

  // "shared" proves oldest-to-newest merge order across all 20 runs.
  auto shared = store.FindNewest("shared");
  ASSERT_TRUE(shared.ok());
  ASSERT_TRUE(shared.value().has_value());
  EXPECT_TRUE(shared.value()->starts_with("v_0->v_1->"));
  EXPECT_TRUE(shared.value()->ends_with("->v_18->v_19"));

  for (int r = 0; r < kRunCount; ++r) {
    auto u = store.FindNewest("uniq_" + MakeKey(r));
    ASSERT_TRUE(u.ok());
    EXPECT_EQ(u.value(), std::optional<std::string>("u_" + std::to_string(r)));
  }

  // If ALL entries match drop_fn, compaction leaves 0 runs and unlinks file.
  const std::string mid_path = store.file_path();
  ASSERT_TRUE(store
                  .CompactRuns(
                      [](std::string_view, std::string_view newer) {
                        return std::string(newer);
                      },
                      [](std::string_view) { return true; })
                  .ok());
  EXPECT_FALSE(store.HasRuns());
  EXPECT_EQ(store.RunCount(), 0u);
  EXPECT_EQ(store.TotalDiskBytes(), 0u);
  EXPECT_FALSE(fs::exists(mid_path));
}

TEST(SpillStoreTest, UndoSpillLogChunkLifoAndFtruncate) {
  ScopedTempDir tmp("rocksql_spill_test_undo_log");
  ASSERT_TRUE(tmp.CreateDir());
  UndoSpillLog log(tmp.path().string(), "txn_5_undo");

  EXPECT_TRUE(log.Empty());
  EXPECT_EQ(log.ChunkCount(), 0u);
  EXPECT_EQ(log.TotalRecordCount(), 0u);
  EXPECT_EQ(log.TotalDiskBytes(), 0u);
  EXPECT_TRUE(log.file_path().empty());

  const std::string chunk1 = std::string(4096, '1');
  const std::string chunk2 = std::string(8192, '2');
  const std::string chunk3 = std::string(12000, '3');

  ASSERT_TRUE(log.PushChunk(chunk1, 10).ok());
  ASSERT_TRUE(log.PushChunk(chunk2, 25).ok());
  ASSERT_TRUE(log.PushChunk(chunk3, 40).ok());

  EXPECT_FALSE(log.Empty());
  EXPECT_EQ(log.ChunkCount(), 3u);
  EXPECT_EQ(log.TotalRecordCount(), 75u);
  EXPECT_EQ(log.TotalDiskBytes(),
            chunk1.size() + chunk2.size() + chunk3.size());
  const std::string path = log.file_path();
  ASSERT_TRUE(fs::exists(path));
  EXPECT_EQ(fs::file_size(path), log.TotalDiskBytes());

  std::string out;
  size_t count = 0;

  ASSERT_TRUE(log.PopChunk(&out, &count).ok());
  EXPECT_EQ(out, chunk3);
  EXPECT_EQ(count, 40u);
  EXPECT_EQ(log.ChunkCount(), 2u);
  EXPECT_EQ(log.TotalRecordCount(), 35u);
  EXPECT_EQ(log.TotalDiskBytes(), chunk1.size() + chunk2.size());
  EXPECT_EQ(fs::file_size(path), log.TotalDiskBytes());

  // Push another chunk after partial ftruncate to verify positional pwrite
  // writes seamlessly at the truncated tail without sparse holes.
  const std::string chunk4 = std::string(3000, '4');
  ASSERT_TRUE(log.PushChunk(chunk4, 7).ok());
  EXPECT_EQ(log.TotalDiskBytes(),
            chunk1.size() + chunk2.size() + chunk4.size());
  EXPECT_EQ(fs::file_size(path), log.TotalDiskBytes());

  ASSERT_TRUE(log.PopChunk(&out, &count).ok());
  EXPECT_EQ(out, chunk4);
  EXPECT_EQ(count, 7u);

  ASSERT_TRUE(log.PopChunk(&out, &count).ok());
  EXPECT_EQ(out, chunk2);
  EXPECT_EQ(count, 25u);

  ASSERT_TRUE(log.PopChunk(&out, &count).ok());
  EXPECT_EQ(out, chunk1);
  EXPECT_EQ(count, 10u);

  EXPECT_TRUE(log.Empty());
  EXPECT_EQ(log.TotalRecordCount(), 0u);
  EXPECT_EQ(log.TotalDiskBytes(), 0u);
  EXPECT_EQ(fs::file_size(path), 0u);

  log.Reset();
  EXPECT_FALSE(fs::exists(path));
}

TEST(SpillStoreTest, SpillStreamAppendAndMultiPassRead) {
  ScopedTempDir tmp("rocksql_spill_test_seq_file");
  ASSERT_TRUE(tmp.CreateDir());
  std::string saved_path;

  {
    SpillStream seq(tmp.path().string(), "upd_7_plans");
    EXPECT_EQ(seq.RecordCount(), 0u);
    EXPECT_EQ(seq.TotalDiskBytes(), 0u);

    std::vector<std::string> expected;
    expected.push_back("");
    expected.push_back("short_record");
    expected.push_back(std::string(5000, 'a'));
    expected.push_back(std::string(150 * 1024, 'b'));  // > 64 KiB IO buffer
    expected.push_back("trailing_tiny");
    for (int i = 0; i < 40; ++i) {
      expected.push_back("batch_" + std::to_string(i) + "_" +
                         std::string(2048, static_cast<char>('A' + (i % 26))));
    }

    for (const std::string& rec : expected) {
      ASSERT_TRUE(seq.AppendRecord(rec).ok());
    }
    ASSERT_TRUE(seq.Flush().ok());

    EXPECT_EQ(seq.RecordCount(), expected.size());
    EXPECT_GT(seq.TotalDiskBytes(), 0u);
    saved_path = seq.file_path();
    ASSERT_TRUE(fs::exists(saved_path));

    // Read sequentially twice via NewReader() (plus overlapping concurrent pass).
    for (int pass = 0; pass < 2; ++pass) {
      auto reader = seq.NewReader();
      ASSERT_TRUE(reader.status().ok()) << reader.status().message();
      size_t idx = 0;
      while (reader.Valid()) {
        ASSERT_LT(idx, expected.size());
        EXPECT_EQ(reader.Payload(), expected[idx]);
        ++idx;
        reader.Next();
      }
      ASSERT_TRUE(reader.status().ok());
      EXPECT_EQ(idx, expected.size());
    }
  }

  // Destructor must immediately unlink the backing spill file.
  EXPECT_FALSE(fs::exists(saved_path));
}

TEST(SpillStoreTest, CleanupStaleSpillFilesRemovesOnlySpillSuffix) {
  ScopedTempDir tmp("rocksql_spill_test_cleanup");
  ASSERT_TRUE(tmp.CreateDir());
  const fs::path missing_dir = tmp.path() / "does_not_exist";
  auto missing_res = CleanupStaleSpillFiles(missing_dir.string());
  ASSERT_TRUE(missing_res.ok()) << missing_res.status().message();
  EXPECT_EQ(missing_res.value(), 0u);

  const fs::path spill_a = tmp.path() / "txn_1_committed_1.spill";
  const fs::path spill_b = tmp.path() / "upd_2_plans_3.spill";
  const fs::path keep_file = tmp.path() / "preserve.keep";
  const fs::path nested_dir = tmp.path() / "subdir.spill";
  fs::create_directories(nested_dir);

  {
    std::ofstream(spill_a) << "stale1";
    std::ofstream(spill_b) << "stale2";
    std::ofstream(keep_file) << "keep";
  }

  auto res = CleanupStaleSpillFiles(tmp.path().string());
  ASSERT_TRUE(res.ok()) << res.status().message();
  EXPECT_EQ(res.value(), 2u);

  EXPECT_FALSE(fs::exists(spill_a));
  EXPECT_FALSE(fs::exists(spill_b));
  EXPECT_TRUE(fs::exists(keep_file));
  EXPECT_TRUE(fs::exists(nested_dir));
}

TEST(SpillStoreTest, MoveOwnershipAndRocksEngineDataDir) {
  ScopedTempDir tmp("rocksql_spill_test_move_and_engine");
  ASSERT_TRUE(tmp.CreateDir());

  // 1. Move construction and move assignment must transfer fd & path ownership
  //    without premature unlink or double-close.
  std::string sorted_path;
  {
    SortedSpillFile src(tmp.path().string(), "move_sorted");
    ASSERT_TRUE(AppendMapRun(&src, {{"k1", "v1"}, {"k2", "v2"}}).ok());
    sorted_path = src.file_path();
    ASSERT_TRUE(fs::exists(sorted_path));

    SortedSpillFile moved_ctor(std::move(src));
    EXPECT_TRUE(src.file_path().empty());
    EXPECT_FALSE(src.HasRuns());
    EXPECT_TRUE(fs::exists(sorted_path));

    SortedSpillFile moved_assign(tmp.path().string(), "dummy");
    ASSERT_TRUE(AppendMapRun(&moved_assign, {{"old", "drop"}}).ok());
    const std::string replaced_path = moved_assign.file_path();
    ASSERT_TRUE(fs::exists(replaced_path));

    moved_assign = std::move(moved_ctor);
    EXPECT_FALSE(fs::exists(replaced_path));
    EXPECT_TRUE(moved_ctor.file_path().empty());
    EXPECT_TRUE(fs::exists(sorted_path));
    EXPECT_EQ(moved_assign.FindNewest("k2").value(),
              std::optional<std::string>("v2"));
  }
  EXPECT_FALSE(fs::exists(sorted_path));

  // 2. UndoSpillLog and SpillStream move construction/assignment also
  //    transfer fd & path ownership cleanly without premature unlink.
  std::string undo_path;
  {
    UndoSpillLog u1(tmp.path().string(), "move_undo");
    ASSERT_TRUE(u1.PushChunk("chunk_a", 2).ok());
    undo_path = u1.file_path();
    ASSERT_TRUE(fs::exists(undo_path));

    UndoSpillLog u2(std::move(u1));
    EXPECT_TRUE(u1.file_path().empty());
    EXPECT_TRUE(fs::exists(undo_path));

    UndoSpillLog u3;
    u3 = std::move(u2);
    EXPECT_TRUE(u2.file_path().empty());
    std::string popped;
    size_t popped_count = 0;
    ASSERT_TRUE(u3.PopChunk(&popped, &popped_count).ok());
    EXPECT_EQ(popped, "chunk_a");
    EXPECT_EQ(popped_count, 2u);
  }
  EXPECT_FALSE(fs::exists(undo_path));

  std::string seq_path;
  {
    SpillStream s1(tmp.path().string(), "move_seq");
    ASSERT_TRUE(s1.AppendRecord("rec_1").ok());
    seq_path = s1.file_path();
    ASSERT_TRUE(fs::exists(seq_path));

    SpillStream s2(std::move(s1));
    EXPECT_TRUE(s1.file_path().empty());
    SpillStream s3;
    s3 = std::move(s2);
    EXPECT_TRUE(s2.file_path().empty());
    auto reader = s3.NewReader();
    ASSERT_TRUE(reader.Valid());
    EXPECT_EQ(reader.Payload(), "rec_1");
    reader.Next();
    EXPECT_FALSE(reader.Valid());
    EXPECT_TRUE(reader.status().ok());
  }
  EXPECT_FALSE(fs::exists(seq_path));

  // 3. Empty sorted run must not open any file on disk; invalid spill_dir
  //    must return INTERNAL_ERROR cleanly.
  {
    SortedSpillFile empty_store(tmp.path().string(), "lazy_empty");
    ASSERT_TRUE(empty_store
                    .AppendSortedRun([](std::string_view*, std::string_view*) {
                      return false;
                    })
                    .ok());
    EXPECT_FALSE(empty_store.HasRuns());
    EXPECT_TRUE(empty_store.file_path().empty());

    const fs::path blocker = tmp.path() / "not_a_dir";
    { std::ofstream(blocker) << "block"; }
    SortedSpillFile bad_store(blocker.string(), "blocked");
    const Status bad_st = AppendMapRun(&bad_store, {{"k", "v"}});
    EXPECT_FALSE(bad_st.ok());
    EXPECT_EQ(bad_st.sql_state(), SqlState::INTERNAL_ERROR);
    EXPECT_FALSE(bad_store.HasRuns());
  }

  // 4. RocksEngine::Open exposes exact data_dir().
  const fs::path db_dir = tmp.path() / "rocks_db";
  auto engine_res = RocksEngine::Open(db_dir.string());
  ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
  EXPECT_EQ(engine_res.value()->data_dir(), db_dir.string());
}

TEST(SpillStoreTest, SpillMergeCursorOldestAndNewestWithBoundsAndMemSource) {
  ScopedTempDir tmp("rocksql_spill_test_merge_cursor");
  ASSERT_TRUE(tmp.CreateDir());
  SortedSpillFile store(tmp.path().string(), "merge_runs");

  ASSERT_TRUE(AppendMapRun(&store,
                           {
                               {"k10", "r0_10"},
                               {"k20", "r0_20"},
                               {"k30", "r0_30"},
                               {"k50", "r0_50"},
                           })
                  .ok());
  ASSERT_TRUE(AppendMapRun(&store,
                           {
                               {"k20", "r1_20"},
                               {"k35", "r1_35"},
                               {"k40", "r1_40"},
                           })
                  .ok());
  ASSERT_TRUE(AppendMapRun(&store,
                           {
                               {"k15", "r2_15"},
                               {"k20", "r2_20"},
                               {"k40", "r2_40"},
                           })
                  .ok());

  class MapMemorySource final : public SpillMergeCursor::MemorySource {
   public:
    explicit MapMemorySource(const std::map<std::string, std::string>& m)
        : it_(m.begin()), end_(m.end()) {}

    [[nodiscard]] bool Valid() const noexcept override { return it_ != end_; }
    [[nodiscard]] std::string_view Key() const noexcept override {
      return it_->first;
    }
    [[nodiscard]] std::string_view Value() const noexcept override {
      return it_->second;
    }
    void Next() override { ++it_; }

   private:
    std::map<std::string, std::string>::const_iterator it_;
    std::map<std::string, std::string>::const_iterator end_;
  };

  const std::map<std::string, std::string> mem_entries{
      {"k05", "mem_05"}, {"k20", "mem_20"}, {"k35", "mem_35"},
      {"k45", "mem_45"}, {"k60", "mem_60"},
  };

  struct SeenEntry {
    std::string key;
    std::string val;
    size_t gen;
    bool is_mem;

    bool operator==(const SeenEntry& rhs) const = default;
  };

  auto collect = [](SpillMergeCursor* cursor) {
    std::vector<SeenEntry> out;
    while (cursor->Valid()) {
      out.push_back(SeenEntry{
          std::string(cursor->Key()),
          std::string(cursor->Value()),
          cursor->Generation(),
          cursor->IsMemory(),
      });
      cursor->Next();
    }
    return out;
  };

  // 1. OLDEST_FIRST full scan across all 3 runs + memory source.
  {
    MapMemorySource mem_src(mem_entries);
    SpillMergeCursor cursor(store, MergeOrder::OLDEST_FIRST, "", "", &mem_src);
    ASSERT_TRUE(cursor.status().ok()) << cursor.status().message();
    const std::vector<SeenEntry> got = collect(&cursor);
    ASSERT_TRUE(cursor.status().ok());

    const std::vector<SeenEntry> expected{
        {"k05", "mem_05", 3, true}, {"k10", "r0_10", 0, false},
        {"k15", "r2_15", 2, false}, {"k20", "r0_20", 0, false},
        {"k20", "r1_20", 1, false}, {"k20", "r2_20", 2, false},
        {"k20", "mem_20", 3, true}, {"k30", "r0_30", 0, false},
        {"k35", "r1_35", 1, false}, {"k35", "mem_35", 3, true},
        {"k40", "r1_40", 1, false}, {"k40", "r2_40", 2, false},
        {"k45", "mem_45", 3, true}, {"k50", "r0_50", 0, false},
        {"k60", "mem_60", 3, true},
    };
    EXPECT_EQ(got, expected);
  }

  // 2. NEWEST_FIRST bounded scan [k20, k45) (inclusive start, exclusive end).
  {
    MapMemorySource mem_src(mem_entries);
    SpillMergeCursor cursor(store, MergeOrder::NEWEST_FIRST, "k20", "k45",
                            &mem_src);
    ASSERT_TRUE(cursor.status().ok()) << cursor.status().message();
    const std::vector<SeenEntry> got = collect(&cursor);
    ASSERT_TRUE(cursor.status().ok());

    const std::vector<SeenEntry> expected{
        {"k20", "mem_20", 3, true}, {"k20", "r2_20", 2, false},
        {"k20", "r1_20", 1, false}, {"k20", "r0_20", 0, false},
        {"k30", "r0_30", 0, false}, {"k35", "mem_35", 3, true},
        {"k35", "r1_35", 1, false}, {"k40", "r2_40", 2, false},
        {"k40", "r1_40", 1, false},
    };
    EXPECT_EQ(got, expected);
  }

  // 3. Move construction & move assignment mid-scan preserve SSO keys & state.
  {
    MapMemorySource mem_src(mem_entries);
    SpillMergeCursor cursor(store, MergeOrder::NEWEST_FIRST, "k35", "",
                            &mem_src);
    ASSERT_TRUE(cursor.Valid());
    EXPECT_EQ(cursor.Key(), "k35");
    EXPECT_EQ(cursor.Value(), "mem_35");
    EXPECT_TRUE(cursor.IsMemory());

    SpillMergeCursor moved_ctor(std::move(cursor));
    EXPECT_FALSE(cursor.Valid());
    ASSERT_TRUE(moved_ctor.Valid());
    EXPECT_EQ(moved_ctor.Key(), "k35");
    moved_ctor.Next();

    SpillMergeCursor moved_assign;
    moved_assign = std::move(moved_ctor);
    EXPECT_FALSE(moved_ctor.Valid());
    const std::vector<SeenEntry> tail = collect(&moved_assign);
    ASSERT_TRUE(moved_assign.status().ok());

    const std::vector<SeenEntry> expected_tail{
        {"k35", "r1_35", 1, false}, {"k40", "r2_40", 2, false},
        {"k40", "r1_40", 1, false}, {"k45", "mem_45", 3, true},
        {"k50", "r0_50", 0, false}, {"k60", "mem_60", 3, true},
    };
    EXPECT_EQ(tail, expected_tail);
  }

  // 4. Empty half-open range [k30, k30) and [k40, k20) yield invalid with Ok.
  {
    MapMemorySource mem_src(mem_entries);
    SpillMergeCursor eq_bounds(store, MergeOrder::OLDEST_FIRST, "k30", "k30",
                               &mem_src);
    EXPECT_FALSE(eq_bounds.Valid());
    EXPECT_TRUE(eq_bounds.status().ok());

    SpillMergeCursor rev_bounds(store, MergeOrder::NEWEST_FIRST, "k40", "k20",
                                &mem_src);
    EXPECT_FALSE(rev_bounds.Valid());
    EXPECT_TRUE(rev_bounds.status().ok());
  }

  // 5. 0-run store + memory source yields bounded memory entries cleanly.
  {
    SortedSpillFile empty_store(tmp.path().string(), "empty_runs");
    MapMemorySource mem_src(mem_entries);
    SpillMergeCursor mem_only(empty_store, MergeOrder::NEWEST_FIRST, "k10",
                              "k50", &mem_src);
    ASSERT_TRUE(mem_only.status().ok());
    const std::vector<SeenEntry> got = collect(&mem_only);
    EXPECT_EQ(got, (std::vector<SeenEntry>{
                       {"k20", "mem_20", 0, true},
                       {"k35", "mem_35", 0, true},
                       {"k45", "mem_45", 0, true},
                   }));
  }
}

TEST(SpillStoreTest, SpillMergeCursorLatchesRunCursorErrors) {
  ScopedTempDir tmp("rocksql_spill_test_merge_cursor_err");
  ASSERT_TRUE(tmp.CreateDir());
  SortedSpillFile store(tmp.path().string(), "corrupt_runs");

  // Write a multi-block run (> 64 KiB) so initial construction succeeds on the
  // first read-ahead buffer and subsequent `Next()` triggers an EOF refill error
  // after file truncation.
  std::map<std::string, std::string> big_run;
  for (int i = 0; i < 300; ++i) {
    big_run.emplace(MakeKey(i), std::string(400, 'z'));
  }
  ASSERT_TRUE(AppendMapRun(&store, big_run).ok());
  const uint64_t orig_size = fs::file_size(store.file_path());
  ASSERT_GT(orig_size, SortedSpillFile::kIoBufferBytes);

  // Truncate inside the second 64 KiB block: cursor starts valid, then latches
  // error and stops yielding on `Next()`.
  fs::resize_file(store.file_path(), orig_size - 64);
  {
    SpillMergeCursor cursor(store, MergeOrder::OLDEST_FIRST);
    ASSERT_TRUE(cursor.status().ok());
    ASSERT_TRUE(cursor.Valid());
    while (cursor.Valid()) {
      cursor.Next();
    }
    EXPECT_FALSE(cursor.Valid());
    EXPECT_FALSE(cursor.status().ok());
    EXPECT_EQ(cursor.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // Truncate within the very first block: cursor latches error at construction.
  fs::resize_file(store.file_path(), 4);
  {
    SpillMergeCursor cursor(store, MergeOrder::NEWEST_FIRST);
    EXPECT_FALSE(cursor.Valid());
    EXPECT_FALSE(cursor.status().ok());
    EXPECT_EQ(cursor.status().sql_state(), SqlState::INTERNAL_ERROR);
  }
}

// =============================================================================
// Framed LZ4 Block Compression in SpillStream
// =============================================================================

namespace {

// Deterministic pseudo-random payload generator producing high-entropy bytes
// that LZ4 cannot compress smaller than their raw length.
std::string MakeIncompressiblePayload(size_t len, uint32_t seed) {
  std::mt19937 rng(seed);
  std::string out(len, '\0');
  for (size_t i = 0; i < len; ++i) {
    out[i] = static_cast<char>(rng() & 0xFFu);
  }
  return out;
}

}  // namespace

TEST(SpillStoreTest, SpillStreamLz4CompressionSavesDiskBytes) {
  ScopedTempDir tmp("rocksql_spill_test_seq_lz4_compress");
  ASSERT_TRUE(tmp.CreateDir());
  SpillStream seq(tmp.path().string(), "lz4_rep",
                  /*enable_compression=*/true);
  EXPECT_TRUE(seq.compression_enabled());

  std::vector<std::string> expected;
  expected.reserve(2000);
  for (int i = 0; i < 2000; ++i) {
    expected.push_back("row_" + std::to_string(i) + "_" +
                       std::string(120, static_cast<char>('a' + (i % 4))));
    ASSERT_TRUE(seq.AppendRecord(expected.back()).ok());
  }
  ASSERT_TRUE(seq.Flush().ok());

  // Highly repetitive payloads must compress to well under half their logical
  // pre-compression byte size.
  EXPECT_EQ(seq.RecordCount(), expected.size());
  EXPECT_GT(seq.TotalUncompressedBytes(), 0u);
  EXPECT_LT(seq.TotalDiskBytes(), seq.TotalUncompressedBytes() / 2);

  auto reader = seq.NewReader();
  ASSERT_TRUE(reader.status().ok()) << reader.status().message();
  size_t idx = 0;
  while (reader.Valid()) {
    ASSERT_LT(idx, expected.size());
    EXPECT_EQ(reader.Payload(), expected[idx]);
    ++idx;
    reader.Next();
  }
  ASSERT_TRUE(reader.status().ok()) << reader.status().message();
  EXPECT_EQ(idx, expected.size());
}

TEST(SpillStoreTest, SpillStreamIncompressibleFallbackToRaw) {
  ScopedTempDir tmp("rocksql_spill_test_seq_lz4_incomp");
  ASSERT_TRUE(tmp.CreateDir());
  SpillStream seq(tmp.path().string(), "lz4_rand",
                  /*enable_compression=*/true);

  // Fill slightly more than two 64 KiB frames with high-entropy bytes so every
  // flushed frame falls back to `kFrameFlagRaw` rather than bloating.
  std::vector<std::string> expected;
  for (uint32_t i = 0; i < 40; ++i) {
    expected.push_back(MakeIncompressiblePayload(4000, 1000u + i));
    ASSERT_TRUE(seq.AppendRecord(expected.back()).ok());
  }
  ASSERT_TRUE(seq.Flush().ok());

  // Worst-case overhead is strictly 9 bytes per flushed frame (<= 4 frames).
  EXPECT_GT(seq.TotalUncompressedBytes(), 0u);
  EXPECT_LE(seq.TotalDiskBytes(), seq.TotalUncompressedBytes() + 64u);

  auto reader = seq.NewReader();
  ASSERT_TRUE(reader.status().ok()) << reader.status().message();
  size_t idx = 0;
  while (reader.Valid()) {
    ASSERT_LT(idx, expected.size());
    EXPECT_EQ(reader.Payload(), expected[idx]);
    ++idx;
    reader.Next();
  }
  ASSERT_TRUE(reader.status().ok()) << reader.status().message();
  EXPECT_EQ(idx, expected.size());
}

TEST(SpillStoreTest, SpillStreamCompressionDisabledMode) {
  ScopedTempDir tmp("rocksql_spill_test_seq_lz4_disabled");
  ASSERT_TRUE(tmp.CreateDir());
  SpillStream seq;
  seq.Configure(tmp.path().string(), "lz4_off", /*enable_compression=*/false);
  EXPECT_FALSE(seq.compression_enabled());

  std::vector<std::string> expected;
  for (int i = 0; i < 500; ++i) {
    expected.push_back(std::string(200, 'X'));
    ASSERT_TRUE(seq.AppendRecord(expected.back()).ok());
  }
  ASSERT_TRUE(seq.Flush().ok());

  // With compression disabled, every frame is raw (`stored_len == raw_len`),
  // so disk bytes strictly equal uncompressed bytes plus 9B frame headers.
  EXPECT_GE(seq.TotalDiskBytes(), seq.TotalUncompressedBytes());
  EXPECT_LE(seq.TotalDiskBytes(), seq.TotalUncompressedBytes() + 64u);

  auto reader = seq.NewReader();
  ASSERT_TRUE(reader.status().ok()) << reader.status().message();
  size_t idx = 0;
  while (reader.Valid()) {
    ASSERT_LT(idx, expected.size());
    EXPECT_EQ(reader.Payload(), expected[idx]);
    ++idx;
    reader.Next();
  }
  ASSERT_TRUE(reader.status().ok()) << reader.status().message();
  EXPECT_EQ(idx, expected.size());
}

TEST(SpillStoreTest, SpillStreamOversizedCompressedAndIncompressibleRecords) {
  ScopedTempDir tmp("rocksql_spill_test_seq_lz4_oversized");
  ASSERT_TRUE(tmp.CreateDir());
  SpillStream seq(tmp.path().string(), "lz4_big",
                  /*enable_compression=*/true);

  std::vector<std::string> expected;
  expected.push_back("head_small");
  expected.push_back(std::string(200 * 1024, 'R'));  // > 64 KiB compressible
  expected.push_back("middle_small");
  expected.push_back(MakeIncompressiblePayload(100 * 1024, 42u));  // > 64 KiB
  expected.push_back("tail_small");

  for (const std::string& rec : expected) {
    ASSERT_TRUE(seq.AppendRecord(rec).ok());
  }
  ASSERT_TRUE(seq.Flush().ok());

  // The 200 KiB repetitive record compresses down to ~1 KiB, so overall file
  // size stays well below 150 KiB despite > 300 KiB logical payload.
  EXPECT_GT(seq.TotalUncompressedBytes(), 300u * 1024u);
  EXPECT_LT(seq.TotalDiskBytes(), 150u * 1024u);

  auto reader = seq.NewReader();
  ASSERT_TRUE(reader.status().ok()) << reader.status().message();
  size_t idx = 0;
  while (reader.Valid()) {
    ASSERT_LT(idx, expected.size());
    EXPECT_EQ(reader.Payload(), expected[idx]);
    ++idx;
    reader.Next();
  }
  ASSERT_TRUE(reader.status().ok()) << reader.status().message();
  EXPECT_EQ(idx, expected.size());
}

TEST(SpillStoreTest, SpillStreamCompressedMultiRunRangeReader) {
  ScopedTempDir tmp("rocksql_spill_test_seq_lz4_multirun");
  ASSERT_TRUE(tmp.CreateDir());
  SpillStream seq(tmp.path().string(), "sort_runs",
                  /*enable_compression=*/true);

  struct RunRange {
    uint64_t start = 0;
    uint64_t end = 0;
    std::vector<std::string> records;
  };

  // Mirror external `Sort`: append 3 distinct runs separated by `Flush()`,
  // capturing frame-aligned `[start_offset, end_offset)` bounds via
  // `CurrentWriteOffset()`.
  std::vector<RunRange> runs(3);
  for (size_t r = 0; r < runs.size(); ++r) {
    runs[r].start = seq.CurrentWriteOffset();
    for (int i = 0; i < 400; ++i) {
      std::string payload = "run_" + std::to_string(r) + "_row_" +
                            std::to_string(i) + "_" +
                            std::string(200, static_cast<char>('a' + r));
      runs[r].records.push_back(payload);
      ASSERT_TRUE(seq.AppendRecord(payload).ok());
    }
    ASSERT_TRUE(seq.Flush().ok());
    runs[r].end = seq.CurrentWriteOffset();
    EXPECT_GT(runs[r].end, runs[r].start);
  }

  EXPECT_LT(seq.TotalDiskBytes(), seq.TotalUncompressedBytes() / 2);

  // Open all 3 range readers concurrently (interleaving `Next()` calls just
  // like K-way merge sort) and verify exact isolation per run.
  std::vector<SpillStream::Reader> readers;
  std::vector<size_t> cursors(runs.size(), 0);
  for (const RunRange& run : runs) {
    readers.push_back(seq.NewRangeReader(run.start, run.end));
    ASSERT_TRUE(readers.back().status().ok())
        << readers.back().status().message();
  }

  bool any_valid = true;
  while (any_valid) {
    any_valid = false;
    for (size_t r = 0; r < runs.size(); ++r) {
      if (!readers[r].Valid()) {
        continue;
      }
      any_valid = true;
      ASSERT_LT(cursors[r], runs[r].records.size());
      EXPECT_EQ(readers[r].Payload(), runs[r].records[cursors[r]]);
      ++cursors[r];
      readers[r].Next();
    }
  }

  for (size_t r = 0; r < runs.size(); ++r) {
    EXPECT_TRUE(readers[r].status().ok()) << readers[r].status().message();
    EXPECT_EQ(cursors[r], runs[r].records.size());
  }
}

TEST(SpillStoreTest, SpillStreamCorruptFrameRejectedBeforeAllocation) {
  ScopedTempDir tmp("rocksql_spill_test_seq_lz4_corrupt");
  ASSERT_TRUE(tmp.CreateDir());

  // Helper that writes a valid compressed file, patches bytes at `offset`,
  // and verifies `NewReader()` cleanly latches `INTERNAL_ERROR`.
  auto expect_corrupt_error =
      [&](const std::function<void(std::string*)>& mut) {
        SpillStream seq(tmp.path().string(), "corrupt",
                        /*enable_compression=*/true);
        for (int i = 0; i < 200; ++i) {
          ASSERT_TRUE(seq.AppendRecord(std::string(128, 'A')).ok());
        }
        ASSERT_TRUE(seq.Flush().ok());

        const std::string path = seq.file_path();
        std::string raw_file;
        {
          std::ifstream in(path, std::ios::binary);
          raw_file.assign(std::istreambuf_iterator<char>(in),
                          std::istreambuf_iterator<char>());
        }
        ASSERT_GT(raw_file.size(), SpillStream::kFrameHeaderBytes + 4u);

        mut(&raw_file);
        {
          std::ofstream out(path, std::ios::binary | std::ios::trunc);
          out.write(raw_file.data(),
                    static_cast<std::streamsize>(raw_file.size()));
        }

        auto reader = seq.NewReader();
        while (reader.Valid()) {
          reader.Next();
        }
        EXPECT_FALSE(reader.Valid());
        EXPECT_FALSE(reader.status().ok());
        EXPECT_EQ(reader.status().sql_state(), SqlState::INTERNAL_ERROR);
      };

  // (a) Invalid frame flag byte (`0x7F`).
  expect_corrupt_error([](std::string* bytes) { (*bytes)[0] = 0x7F; });

  // (b) Maliciously huge `raw_len = 0xFFFFFFFF` and `stored_len = 0x7FFFFFFF`:
  //     must fail validation BEFORE any multi-GiB `vector::resize()`.
  expect_corrupt_error([](std::string* bytes) {
    (*bytes)[1] = '\xFF';
    (*bytes)[2] = '\xFF';
    (*bytes)[3] = '\xFF';
    (*bytes)[4] = '\xFF';
    (*bytes)[5] = '\xFF';
    (*bytes)[6] = '\xFF';
    (*bytes)[7] = '\xFF';
    (*bytes)[8] = '\x7F';
  });

  // (c) Valid header + corrupted LZ4 compressed payload bytes.
  expect_corrupt_error([](std::string* bytes) {
    for (size_t i = SpillStream::kFrameHeaderBytes; i < bytes->size(); ++i) {
      (*bytes)[i] = static_cast<char>(~static_cast<uint8_t>((*bytes)[i]));
    }
  });
}

TEST(SpillStoreTest, SpillStreamRejectsPayloadAboveMaxFrameMinus4) {
  ScopedTempDir tmp("rocksql_spill_test_seq_lz4_limit");
  ASSERT_TRUE(tmp.CreateDir());
  SpillStream seq(tmp.path().string(), "limit",
                  /*enable_compression=*/true);

  // Verify the frame raw-byte cap and construct a non-owning `string_view`
  // whose length exceeds `kMaxFrameRawBytes - 4` without allocating 256 MiB
  // (`AppendRecord` must reject on length before dereferencing data).
  static_assert(SpillStream::kMaxFrameRawBytes == 256ULL * 1024ULL * 1024ULL);
  const char dummy = 'x';
  const std::string_view oversized_view(&dummy,
                                        SpillStream::kMaxFrameRawBytes - 3u);

  const Status st = seq.AppendRecord(oversized_view);
  EXPECT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_EQ(seq.RecordCount(), 0u);
  EXPECT_TRUE(seq.file_path().empty());
}

TEST(SpillStoreTest, OpenUniqueSpillFileAutoCreatesDirAndNormalizesSlashes) {
  ScopedTempDir tmp("rocksql_spill_test_open_unique_fastpath");
  ASSERT_TRUE(tmp.CreateDir());

  // 1. Nested non-existent directory triggers ENOENT fallback creation once.
  const fs::path nested_dir = tmp.path() / "nested" / "sub" / "spill_dir";
  ASSERT_FALSE(fs::exists(nested_dir));

  int fd1 = -1;
  std::string path1;
  ASSERT_TRUE(
      io_detail::OpenUniqueSpillFile(nested_dir.string(), "nest", &fd1, &path1)
          .ok());
  ASSERT_GE(fd1, 0);
  EXPECT_TRUE(fs::is_directory(nested_dir));
  EXPECT_TRUE(fs::exists(path1));
  EXPECT_EQ(path1.find("//"), std::string::npos);
  io_detail::CloseAndUnlink(&fd1, &path1);

  // 2. Trailing slashes on an existing directory normalize cleanly without `//`.
  int fd2 = -1;
  std::string path2;
  ASSERT_TRUE(io_detail::OpenUniqueSpillFile(nested_dir.string() + "///",
                                             "slash", &fd2, &path2)
                  .ok());
  ASSERT_GE(fd2, 0);
  EXPECT_TRUE(fs::exists(path2));
  EXPECT_EQ(path2.find("//"), std::string::npos);
  io_detail::CloseAndUnlink(&fd2, &path2);
}

TEST(SpillStoreTest, SpillStreamOversizedCompBufShrinksAndReleasesCleanly) {
  ScopedTempDir tmp("rocksql_spill_test_seq_comp_shrink");
  ASSERT_TRUE(tmp.CreateDir());
  SpillEngine engine(tmp.path().string());
  RootMemoryPool root(0, 0);
  OperatorMemoryPool pool(&root, 0, /*is_spillable=*/false,
                          MemoryClass::STANDARD);

  SpillStream seq(tmp.path().string(), "shrink_test",
                  SpillCompressionCodec::LZ4, &engine, &pool);

  // Flush a small normal record first to establish steady-state write_buf +
  // comp_buf capacity (~2 * 64 KiB).
  ASSERT_TRUE(seq.AppendRecord(std::string(4096, 'A')).ok());
  ASSERT_TRUE(seq.Flush().ok());
  const uint64_t steady_bytes = pool.UsedBytes();
  const uint64_t max_normal_scratch =
      2u * (SpillStream::kFrameHeaderBytes + SpillStream::kIoBufferBytes);
  EXPECT_GT(steady_bytes, 0u);
  EXPECT_LE(steady_bytes, max_normal_scratch);

  // Append a 512 KiB oversized record (both compressible and incompressible).
  // During compression `comp_buf_` expands temporarily, then ShrinkToFit trims
  // it right back to `kFrameHeaderBytes + kIoBufferBytes` after the pwrite.
  const std::string big_comp(512 * 1024, 'R');
  const std::string big_rand = MakeIncompressiblePayload(512 * 1024, 999u);
  ASSERT_TRUE(seq.AppendRecord(big_comp).ok());
  EXPECT_LE(pool.UsedBytes(), max_normal_scratch);

  ASSERT_TRUE(seq.AppendRecord(big_rand).ok());
  EXPECT_LE(pool.UsedBytes(), max_normal_scratch);

  // Verify peak captured the transient oversized buffers while live usage
  // immediately dropped back to steady-state bounds.
  EXPECT_GT(pool.PeakBytes(), 512u * 1024u);

  // Verify ReleaseWriteBuffer() drops BOTH write_buf_ and comp_buf_ to 0 when
  // no unflushed bytes remain.
  ASSERT_TRUE(seq.Flush().ok());
  seq.ReleaseWriteBuffer();
  EXPECT_EQ(pool.UsedBytes(), 0u);

  // Read back all 3 records cleanly (single-pwrite preframed layout parity).
  {
    auto reader = seq.NewReader();
    ASSERT_TRUE(reader.status().ok()) << reader.status().message();
    ASSERT_TRUE(reader.Valid());
    EXPECT_EQ(reader.Payload(), std::string(4096, 'A'));
    reader.Next();
    ASSERT_TRUE(reader.Valid());
    EXPECT_EQ(reader.Payload(), big_comp);
    reader.Next();
    ASSERT_TRUE(reader.Valid());
    EXPECT_EQ(reader.Payload(), big_rand);
    reader.Next();
    EXPECT_FALSE(reader.Valid());
    EXPECT_TRUE(reader.status().ok());
  }

  // Verify RebindMemPool transfers live scratch capacity without leak.
  ASSERT_TRUE(seq.AppendRecord("after_rebind_src").ok());
  ASSERT_TRUE(seq.Flush().ok());
  EXPECT_GT(pool.UsedBytes(), 0u);
  const uint64_t before_rebind = pool.UsedBytes();
  OperatorMemoryPool dst_pool(&root, 0, /*is_spillable=*/false,
                              MemoryClass::STANDARD);
  seq.RebindMemPool(&dst_pool);
  EXPECT_EQ(pool.UsedBytes(), 0u);
  EXPECT_EQ(dst_pool.UsedBytes(), before_rebind);

  seq.Reset();
  EXPECT_EQ(dst_pool.UsedBytes(), 0u);
  EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
  EXPECT_EQ(engine.GetStats().live_disk_bytes, 0u);
}

TEST(SpillStoreTest, SpillStreamFailedFlushPreservesBufferedPayload) {
  ScopedTempDir tmp("rocksql_spill_test_seq_flush_preserve");
  ASSERT_TRUE(tmp.CreateDir());
  SpillEngine engine(SpillEngineConfig{
      .spill_dir = tmp.path().string(),
      .max_disk_bytes = 512,
      .max_write_bytes_per_sec = 0,
  });

  SpillStream seq(tmp.path().string(), "preserve", SpillCompressionCodec::NONE,
                  &engine, nullptr);
  ASSERT_TRUE(seq.AppendRecord(std::string(1024, 'P')).ok());

  const Status st = seq.Flush();
  ASSERT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::DISK_FULL);

  // ReleaseWriteBuffer must NOT discard unflushed bytes after failed Flush.
  seq.ReleaseWriteBuffer();
  EXPECT_EQ(seq.TotalDiskBytes(), 0u);

  seq.Reset();
  EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
  EXPECT_EQ(engine.GetStats().live_disk_bytes, 0u);
}

}  // namespace
}  // namespace rocksql
