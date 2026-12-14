// =============================================================================
// tests/unit/spill_engine_test.cpp — Unified SpillEngine & SortedSpillFile Tests
// =============================================================================
//
// Exercises `SpillEngine`, `SpillStream`, `SortedSpillFile`, `SpillMergeCursor`,
// and `UndoSpillLog`:
//   - Per-pool O(1) intrusive LRU eviction ordering and live disk accounting
//   - Concurrent `PinBlock` vs zero-copy `EvictBlock` and `53100` disk-full
//     rollback preserving resident payload
//   - Unified `max_disk_bytes` (`53100 DISK_FULL`) across blocks, streams,
//     sorted spill files, and undo spill logs
//   - `SpillStream` 64 KiB scratch buffers using `ForceReserve` under exact
//     `olap_cap` exhaustion and releasing cleanly on `Reset()`
//   - Token-bucket write rate limiter pacing and cancellation slicing
//   - `SortedSpillFile` 64 KiB sparse index, K-way `SpillMergeCursor`
//     (`FORWARD`/`BACKWARD`), `CompactRuns`, and `UndoSpillLog::PopChunk`
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/sorted_spill_file.hpp"
#include "runtime/spill_engine.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr uint64_t kKiB = 1024ULL;

class TempDirGuard {
 public:
  explicit TempDirGuard(std::string prefix) {
    static std::atomic<uint64_t> seq{1};
    path_ = fs::temp_directory_path() /
            (prefix + "_" + std::to_string(seq.fetch_add(1)));
    std::error_code ec;
    fs::remove_all(path_, ec);
    fs::create_directories(path_, ec);
  }

  ~TempDirGuard() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }

  [[nodiscard]] const fs::path& path() const noexcept { return path_; }
  [[nodiscard]] std::string string() const { return path_.string(); }

 private:
  fs::path path_;
};

size_t CountSpillFiles(const fs::path& dir) {
  size_t count = 0;
  std::error_code ec;
  if (!fs::exists(dir, ec)) {
    return 0;
  }
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (entry.is_regular_file() &&
        entry.path().filename().string().ends_with(".spill")) {
      ++count;
    }
  }
  return count;
}

std::vector<uint8_t> MakeCompressiblePayload(size_t len, uint8_t tag) {
  std::vector<uint8_t> data(len);
  for (size_t i = 0; i < len; ++i) {
    data[i] = static_cast<uint8_t>(((i % 64) == 0) ? tag : (i % 16));
  }
  return data;
}

std::vector<uint8_t> MakeRandomPayload(size_t len, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> data(len);
  for (size_t i = 0; i < len; ++i) {
    data[i] = static_cast<uint8_t>(rng() & 0xFFu);
  }
  return data;
}

Status AppendMapRun(SortedSpillFile* file,
                    const std::map<std::string, std::string>& entries) {
  auto it = entries.begin();
  return file->AppendSortedRun(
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

class MapMemorySource : public SpillMergeCursor::MemorySource {
 public:
  MapMemorySource(std::map<std::string, std::string> data, ScanDirection dir)
      : data_(std::move(data)), dir_(dir) {
    if (dir_ == ScanDirection::FORWARD) {
      it_ = data_.begin();
    } else {
      rit_ = data_.rbegin();
    }
  }

  [[nodiscard]] bool Valid() const noexcept override {
    return (dir_ == ScanDirection::FORWARD) ? (it_ != data_.end())
                                            : (rit_ != data_.rend());
  }

  [[nodiscard]] std::string_view Key() const noexcept override {
    return (dir_ == ScanDirection::FORWARD) ? std::string_view(it_->first)
                                            : std::string_view(rit_->first);
  }

  [[nodiscard]] std::string_view Value() const noexcept override {
    return (dir_ == ScanDirection::FORWARD) ? std::string_view(it_->second)
                                            : std::string_view(rit_->second);
  }

  void Next() override {
    if (!Valid()) {
      return;
    }
    if (dir_ == ScanDirection::FORWARD) {
      ++it_;
    } else {
      ++rit_;
    }
  }

 private:
  std::map<std::string, std::string> data_;
  ScanDirection dir_ = ScanDirection::FORWARD;
  std::map<std::string, std::string>::const_iterator it_;
  std::map<std::string, std::string>::const_reverse_iterator rit_;
};

TEST(SpillEngineTest, PerPoolO1LruEvictsOldestUnpinnedAndTracksLiveDisk) {
  TempDirGuard dir("se_lru");
  SpillEngine engine(SpillEngineConfig{
      .spill_dir = dir.string(),
      .max_disk_bytes = 0,
      .max_write_bytes_per_sec = 0,
  });

  RootMemoryPool root(0, 0);
  // 10 KiB work_mem holds at most two 4 KiB resident blocks cleanly.
  OperatorMemoryPool pool_a(&root, 10 * kKiB, /*is_spillable=*/true,
                            MemoryClass::STANDARD);
  OperatorMemoryPool pool_b(&root, 32 * kKiB, /*is_spillable=*/true,
                            MemoryClass::STANDARD);

  const std::vector<uint8_t> b_payload = MakeCompressiblePayload(4 * kKiB, 99);
  auto b_res =
      engine.CreateBlock(b_payload, &pool_b, SpillCompressionCodec::LZ4);
  ASSERT_TRUE(b_res.ok()) << b_res.status().message();
  SpillBlockHandle b_handle(&engine, b_res.value());
  EXPECT_EQ(pool_b.UsedBytes(), 4 * kKiB);

  const std::vector<uint8_t> a1 = MakeCompressiblePayload(4 * kKiB, 1);
  const std::vector<uint8_t> a2 = MakeCompressiblePayload(4 * kKiB, 2);
  const std::vector<uint8_t> a3 = MakeCompressiblePayload(4 * kKiB, 3);
  const std::vector<uint8_t> a4 = MakeCompressiblePayload(4 * kKiB, 4);
  const std::vector<uint8_t> a5 = MakeCompressiblePayload(4 * kKiB, 5);

  auto id1 = engine.CreateBlock(a1, &pool_a, SpillCompressionCodec::LZ4);
  ASSERT_TRUE(id1.ok()) << id1.status().message();
  SpillBlockHandle h1(&engine, id1.value());

  auto id2 = engine.CreateBlock(a2, &pool_a, SpillCompressionCodec::LZ4);
  ASSERT_TRUE(id2.ok()) << id2.status().message();
  SpillBlockHandle h2(&engine, id2.value());

  // Touch `id1` via Pin + Unpin so `id2` becomes the oldest unpinned block in
  // `pool_a`'s intrusive LRU list (`[id2, id1]`).
  {
    auto p1 = engine.PinBlock(h1.id());
    ASSERT_TRUE(p1.ok()) << p1.status().message();
  }

  // Creating block 3 exceeds `pool_a`'s 10 KiB budget and must evict the
  // oldest unpinned block (`id2`), leaving `id1` resident while `pool_b` is
  // completely untouched.
  auto id3 = engine.CreateBlock(a3, &pool_a, SpillCompressionCodec::LZ4);
  ASSERT_TRUE(id3.ok()) << id3.status().message();
  SpillBlockHandle h3(&engine, id3.value());

  EXPECT_EQ(pool_b.UsedBytes(), 4 * kKiB);
  const SpillEngineStats after_evict = engine.GetStats();
  EXPECT_EQ(after_evict.eviction_count, 1u);
  EXPECT_GT(after_evict.live_disk_bytes, 0u);
  EXPECT_EQ(after_evict.reload_count, 0u);

  // Pinning `id1` must hit RAM with zero reload, proving `id2` was evicted
  // first.
  {
    auto p1 = engine.PinBlock(h1.id());
    ASSERT_TRUE(p1.ok()) << p1.status().message();
    EXPECT_EQ(engine.GetStats().reload_count, 0u);
    EXPECT_EQ(std::vector<uint8_t>(p1.value().data().begin(),
                                   p1.value().data().end()),
              a1);
  }

  // Pinning `id2` must reload from disk (`reload_count` increments).
  {
    auto p2 = engine.PinBlock(h2.id());
    ASSERT_TRUE(p2.ok()) << p2.status().message();
    EXPECT_EQ(engine.GetStats().reload_count, 1u);
    EXPECT_EQ(std::vector<uint8_t>(p2.value().data().begin(),
                                   p2.value().data().end()),
              a2);
  }

  auto id4 = engine.CreateBlock(a4, &pool_a, SpillCompressionCodec::LZ4);
  ASSERT_TRUE(id4.ok()) << id4.status().message();
  SpillBlockHandle h4(&engine, id4.value());

  auto id5 = engine.CreateBlock(a5, &pool_a, SpillCompressionCodec::LZ4);
  ASSERT_TRUE(id5.ok()) << id5.status().message();
  SpillBlockHandle h5(&engine, id5.value());

  EXPECT_GT(engine.GetStats().live_disk_bytes, 0u);
  EXPECT_EQ(engine.GetStats().active_blocks, 6u);

  h5.Reset();
  h4.Reset();
  h3.Reset();
  h2.Reset();
  h1.Reset();
  b_handle.Reset();

  const SpillEngineStats final_stats = engine.GetStats();
  EXPECT_EQ(final_stats.active_blocks, 0u);
  EXPECT_EQ(final_stats.resident_blocks, 0u);
  EXPECT_EQ(final_stats.pinned_blocks, 0u);
  EXPECT_EQ(final_stats.resident_bytes, 0u);
  EXPECT_EQ(final_stats.live_disk_bytes, 0u);
  EXPECT_EQ(pool_a.UsedBytes(), 0u);
  EXPECT_EQ(pool_b.UsedBytes(), 0u);
  EXPECT_EQ(CountSpillFiles(dir.path()), 0u);
}

TEST(SpillEngineTest, ConcurrentPinVsZeroCopyEvictAndDiskFullRollback) {
  // Subtest A: Concurrent Thread 1 EvictBlock vs Thread 2 PinBlock under TSan.
  {
    TempDirGuard dir("se_conc_evict_pin");
    SpillEngine engine(dir.string());

    constexpr size_t kPayloadBytes = 64 * kKiB;
    const std::vector<uint8_t> payload =
        MakeCompressiblePayload(kPayloadBytes, 0x5A);

    constexpr int kIterations = 40;
    std::vector<SpillBlockId> ids;
    ids.reserve(kIterations);
    for (int i = 0; i < kIterations; ++i) {
      auto id_res =
          engine.CreateBlock(payload, nullptr, SpillCompressionCodec::ZSTD);
      ASSERT_TRUE(id_res.ok()) << id_res.status().message();
      ids.push_back(id_res.value());
    }

    std::atomic<bool> mismatch{false};
    std::barrier sync_point(2);

    std::thread evictor([&]() {
      for (int i = 0; i < kIterations; ++i) {
        sync_point.arrive_and_wait();
        const SpillBlockId id = ids[static_cast<size_t>(i)];
        (void)engine.EvictBlock(id);
      }
      // Also race EvictBlock vs PinBlock repeatedly on block 0.
      for (int r = 0; r < 60; ++r) {
        sync_point.arrive_and_wait();
        (void)engine.EvictBlock(ids[0]);
      }
    });

    std::thread pinner([&]() {
      for (int i = 0; i < kIterations; ++i) {
        sync_point.arrive_and_wait();
        auto pin_res = engine.PinBlock(ids[static_cast<size_t>(i)]);
        if (!pin_res.ok() || pin_res.value().data().size() != payload.size() ||
            std::memcmp(pin_res.value().data().data(), payload.data(),
                        payload.size()) != 0) {
          mismatch.store(true, std::memory_order_relaxed);
        }
      }
      for (int r = 0; r < 60; ++r) {
        sync_point.arrive_and_wait();
        auto pin_res = engine.PinBlock(ids[0]);
        if (!pin_res.ok() || pin_res.value().data().size() != payload.size() ||
            std::memcmp(pin_res.value().data().data(), payload.data(),
                        payload.size()) != 0) {
          mismatch.store(true, std::memory_order_relaxed);
        }
      }
    });

    evictor.join();
    pinner.join();
    EXPECT_FALSE(mismatch.load());

    for (SpillBlockId id : ids) {
      engine.DestroyBlock(id);
    }
    EXPECT_EQ(engine.GetStats().live_disk_bytes, 0u);
    EXPECT_EQ(engine.GetStats().active_blocks, 0u);
    EXPECT_EQ(CountSpillFiles(dir.path()), 0u);
  }

  // Subtest B: Disk-full rollback restores moved-out payload cleanly.
  {
    TempDirGuard dir("se_disk_full_rollback");
    SpillEngine engine(SpillEngineConfig{
        .spill_dir = dir.string(),
        .max_disk_bytes = 128,
        .max_write_bytes_per_sec = 0,
    });

    const std::vector<uint8_t> payload = MakeRandomPayload(4 * kKiB, 1337);
    auto id_res =
        engine.CreateBlock(payload, nullptr, SpillCompressionCodec::LZ4);
    ASSERT_TRUE(id_res.ok()) << id_res.status().message();
    SpillBlockHandle handle(&engine, id_res.value());

    const Status evict_st = engine.EvictBlock(handle.id());
    ASSERT_FALSE(evict_st.ok());
    EXPECT_EQ(evict_st.sql_state(), SqlState::DISK_FULL);
    EXPECT_EQ(SqlStateCode(evict_st.sql_state()), "53100");
    EXPECT_EQ(engine.GetStats().live_disk_bytes, 0u);
    EXPECT_EQ(engine.GetStats().resident_blocks, 1u);
    EXPECT_EQ(engine.GetStats().eviction_count, 0u);

    auto pin_res = engine.PinBlock(handle.id());
    ASSERT_TRUE(pin_res.ok()) << pin_res.status().message();
    EXPECT_EQ(engine.GetStats().reload_count, 0u);
    ASSERT_EQ(pin_res.value().data().size(), payload.size());
    EXPECT_EQ(std::vector<uint8_t>(pin_res.value().data().begin(),
                                   pin_res.value().data().end()),
              payload);
  }
}

TEST(SpillEngineTest, ConcurrentEvictVsDestroyAndPoolTeardown) {
  TempDirGuard dir("se_evict_destroy_pool");
  SpillEngine engine(dir.string());
  RootMemoryPool root(0, 0);

  const std::vector<uint8_t> payload = MakeCompressiblePayload(64 * kKiB, 0x3C);

  constexpr int kRounds = 40;
  for (int r = 0; r < kRounds; ++r) {
    // 1. Cold eviction (`RESIDENT -> EVICTING -> EVICTED`) vs `DestroyBlock`
    //    followed immediately by `OperatorMemoryPool` destruction.
    {
      auto pool = std::make_unique<OperatorMemoryPool>(
          &root, 128 * kKiB, /*is_spillable=*/true, MemoryClass::STANDARD);
      auto id_res =
          engine.CreateBlock(payload, pool.get(), SpillCompressionCodec::ZSTD);
      ASSERT_TRUE(id_res.ok()) << id_res.status().message();
      const SpillBlockId id = id_res.value();

      std::barrier sync_point(2);
      std::thread evictor([&]() {
        sync_point.arrive_and_wait();
        (void)engine.EvictBlock(id);
      });
      std::thread destroyer([&]() {
        sync_point.arrive_and_wait();
        engine.DestroyBlock(id);
        pool.reset();
      });
      evictor.join();
      destroyer.join();
    }

    // 2. Fast-path re-eviction (reloaded block already has `.spill` file)
    //    vs `DestroyBlock` + immediate `OperatorMemoryPool` teardown.
    {
      auto pool = std::make_unique<OperatorMemoryPool>(
          &root, 128 * kKiB, /*is_spillable=*/true, MemoryClass::STANDARD);
      auto id_res =
          engine.CreateBlock(payload, pool.get(), SpillCompressionCodec::LZ4);
      ASSERT_TRUE(id_res.ok()) << id_res.status().message();
      const SpillBlockId id = id_res.value();
      ASSERT_TRUE(engine.EvictBlock(id).ok());
      {
        auto guard_res = engine.PinBlock(id);
        ASSERT_TRUE(guard_res.ok()) << guard_res.status().message();
      }

      std::barrier sync_point(2);
      std::thread evictor([&]() {
        sync_point.arrive_and_wait();
        (void)engine.EvictBlock(id);
      });
      std::thread destroyer([&]() {
        sync_point.arrive_and_wait();
        engine.DestroyBlock(id);
        pool.reset();
      });
      evictor.join();
      destroyer.join();
    }

    // 3. Failing reload (`EVICTED -> LOADING -> abort_loading`) vs
    //    `DestroyBlock` + immediate `OperatorMemoryPool` teardown.
    {
      auto pool = std::make_unique<OperatorMemoryPool>(
          &root, 128 * kKiB, /*is_spillable=*/true, MemoryClass::STANDARD);
      auto id_res =
          engine.CreateBlock(payload, pool.get(), SpillCompressionCodec::LZ4);
      ASSERT_TRUE(id_res.ok()) << id_res.status().message();
      const SpillBlockId id = id_res.value();
      ASSERT_TRUE(engine.EvictBlock(id).ok());
      ASSERT_TRUE(CleanupStaleSpillFiles(dir.string()).ok());

      std::barrier sync_point(2);
      std::atomic<bool> pin_ok{false};
      std::thread pinner([&]() {
        sync_point.arrive_and_wait();
        auto res = engine.PinBlock(id);
        pin_ok.store(res.ok(), std::memory_order_relaxed);
      });
      std::thread destroyer([&]() {
        sync_point.arrive_and_wait();
        engine.DestroyBlock(id);
        pool.reset();
      });
      pinner.join();
      destroyer.join();
      EXPECT_FALSE(pin_ok.load());
    }
  }

  EXPECT_EQ(root.TotalTrackedBytes(), 0u);
  EXPECT_EQ(engine.GetStats().active_blocks, 0u);
  EXPECT_EQ(engine.GetStats().live_disk_bytes, 0u);
  EXPECT_EQ(CountSpillFiles(dir.path()), 0u);
}

TEST(SpillEngineTest, UnifiedDiskQuotaAcrossBlocksStreamsAndSortedFiles) {
  TempDirGuard dir("se_unified_quota");
  SpillEngine engine(SpillEngineConfig{
      .spill_dir = dir.string(),
      .max_disk_bytes = 64 * kKiB,
      .max_write_bytes_per_sec = 0,
  });

  // 1. Evict a 16 KiB uncompressed block (~16 KiB + 9 B on disk).
  const std::vector<uint8_t> blk_data = MakeRandomPayload(16 * kKiB, 77);
  auto bid_res =
      engine.CreateBlock(blk_data, nullptr, SpillCompressionCodec::NONE);
  ASSERT_TRUE(bid_res.ok()) << bid_res.status().message();
  SpillBlockHandle blk_handle(&engine, bid_res.value());
  ASSERT_TRUE(engine.EvictBlock(blk_handle.id()).ok());

  // 2. Write ~16 KiB via SpillStream (uncompressed framing).
  SpillStream stream(dir.string(), "quota_stream", SpillCompressionCodec::NONE,
                     &engine, nullptr);
  ASSERT_TRUE(stream.AppendRecord(std::string(16 * kKiB, 'S')).ok());
  ASSERT_TRUE(stream.Flush().ok());

  // 3. Write ~16 KiB via SortedSpillFile.
  SortedSpillFile sorted(dir.string(), "quota_sorted", &engine);
  {
    std::map<std::string, std::string> entries;
    for (int i = 0; i < 16; ++i) {
      entries.emplace(MakeKey(i), std::string(1000, 'K'));
    }
    ASSERT_TRUE(AppendMapRun(&sorted, entries).ok());
  }

  // 4. Write ~8 KiB via UndoSpillLog.
  UndoSpillLog undo(dir.string(), "quota_undo", &engine);
  ASSERT_TRUE(undo.PushChunk(std::string(8 * kKiB, 'U'), 10).ok());

  const SpillEngineStats mid = engine.GetStats();
  EXPECT_GT(mid.live_disk_bytes, 48 * kKiB);
  EXPECT_LE(mid.live_disk_bytes, 64 * kKiB);
  EXPECT_EQ(mid.active_stream_files, 1u);
  EXPECT_EQ(mid.active_sorted_files, 1u);

  // Pushing another 16 KiB chunk via UndoSpillLog / SortedSpillFile /
  // SpillStream must hit `53100 DISK_FULL` cleanly.
  const Status undo_full = undo.PushChunk(std::string(16 * kKiB, 'X'), 1);
  ASSERT_FALSE(undo_full.ok());
  EXPECT_EQ(undo_full.sql_state(), SqlState::DISK_FULL);

  const Status sorted_full =
      AppendMapRun(&sorted, {{"overflow_key", std::string(16 * kKiB, 'Y')}});
  ASSERT_FALSE(sorted_full.ok());
  EXPECT_EQ(sorted_full.sql_state(), SqlState::DISK_FULL);

  ASSERT_TRUE(stream.AppendRecord(std::string(16 * kKiB, 'Z')).ok());
  const Status stream_full = stream.Flush();
  ASSERT_FALSE(stream_full.ok());
  EXPECT_EQ(stream_full.sql_state(), SqlState::DISK_FULL);

  // Resetting all spill consumers reclaims 100% of quota and active file counts.
  stream.Reset();
  sorted.Reset();
  undo.Reset();
  blk_handle.Reset();

  const SpillEngineStats end = engine.GetStats();
  EXPECT_EQ(end.live_disk_bytes, 0u);
  EXPECT_EQ(end.active_stream_files, 0u);
  EXPECT_EQ(end.active_sorted_files, 0u);
  EXPECT_EQ(CountSpillFiles(dir.path()), 0u);
}

TEST(SpillEngineTest, SpillStreamScratchUsesForceReserveAndReleasesOnReset) {
  TempDirGuard dir("se_force_scratch");
  SpillEngine engine(dir.string());

  RootMemoryPool root(/*max_query_memory_bytes=*/512 * kKiB,
                      /*oltp_shield_bytes=*/0);
  OperatorMemoryPool filler(&root, 0, /*is_spillable=*/false,
                            MemoryClass::STANDARD);
  ASSERT_TRUE(filler.TryReserveNonSpillable(512 * kKiB));
  EXPECT_EQ(root.TotalTrackedBytes(), 512 * kKiB);

  OperatorMemoryPool stream_pool(&root, 256 * kKiB, /*is_spillable=*/true,
                                 MemoryClass::STANDARD);
  EXPECT_FALSE(stream_pool.TryReserve(64 * kKiB));

  SpillStream stream(dir.string(), "scratch_force", SpillCompressionCodec::LZ4,
                     &engine, &stream_pool);

  std::vector<std::string> expected;
  size_t total_payload = 0;
  for (int i = 0; i < 64; ++i) {
    std::string rec = "rec_" + std::to_string(i) + "_" +
                      std::string(4096, static_cast<char>('A' + (i % 26)));
    total_payload += rec.size();
    expected.push_back(std::move(rec));
    ASSERT_TRUE(stream.AppendRecord(expected.back()).ok());
  }
  ASSERT_GE(total_payload, 256 * kKiB);
  ASSERT_TRUE(stream.Flush().ok());

  EXPECT_GT(stream_pool.UsedBytes(), 0u);

  {
    auto reader = stream.NewReader();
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

  stream.Reset();
  EXPECT_EQ(stream_pool.UsedBytes(), 0u);
  EXPECT_EQ(engine.GetStats().live_disk_bytes, 0u);
  EXPECT_EQ(engine.GetStats().active_stream_files, 0u);

  filler.Release(512 * kKiB);
  EXPECT_EQ(root.TotalTrackedBytes(), 0u);
}

TEST(SpillEngineTest, WriteRateLimiterPacesBurst) {
  TempDirGuard dir("se_rate_limit");
  SpillEngine engine(SpillEngineConfig{
      .spill_dir = dir.string(),
      .max_disk_bytes = 0,
      .max_write_bytes_per_sec = 512 * kKiB,
  });
  EXPECT_EQ(engine.GetStats().write_rate_limit_bps, 512 * kKiB);

  SpillStream stream(dir.string(), "paced_stream", SpillCompressionCodec::NONE,
                     &engine, nullptr);

  const auto start = std::chrono::steady_clock::now();
  const std::string chunk(16 * kKiB, 'P');
  for (int i = 0; i < 16; ++i) {
    ASSERT_TRUE(stream.AppendRecord(chunk).ok());
  }
  ASSERT_TRUE(stream.Flush().ok());
  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - start)
                              .count();

  EXPECT_GE(elapsed_ms, 100);
  EXPECT_LT(elapsed_ms, 10000);

  // Cancellation flag wakes ThrottleWrite within a few 10ms slices.
  SpillEngine slow_engine(SpillEngineConfig{
      .spill_dir = dir.string(),
      .max_disk_bytes = 0,
      .max_write_bytes_per_sec = 1024,
  });
  std::atomic<bool> cancel{false};
  std::thread canceller([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    cancel.store(true, std::memory_order_relaxed);
  });
  const auto cancel_start = std::chrono::steady_clock::now();
  slow_engine.ThrottleWrite(1024 * kKiB, &cancel);
  const auto cancel_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - cancel_start)
                             .count();
  canceller.join();
  EXPECT_LT(cancel_ms, 500);
}

TEST(SpillEngineTest, SortedSpillFileAndUndoLogRoundTrip) {
  TempDirGuard dir("se_sorted_undo");
  SpillEngine engine(dir.string());

  SortedSpillFile file(dir.string(), "sorted_rt", &engine);

  // Run 0: 250 entries (~100 KiB > 64 KiB sparse index stride).
  std::map<std::string, std::string> run0;
  for (int i = 0; i < 250; ++i) {
    run0.emplace(MakeKey(i * 2),
                 "r0_" + std::string(380, static_cast<char>('a' + (i % 26))));
  }
  ASSERT_TRUE(AppendMapRun(&file, run0).ok());

  // Run 1: updates even keys divisible by 4 and adds odd keys.
  std::map<std::string, std::string> run1;
  for (int i = 0; i < 125; ++i) {
    run1.emplace(MakeKey(i * 4), "r1_upd_" + std::to_string(i));
  }
  for (int i = 0; i < 50; ++i) {
    run1.emplace(MakeKey(i * 2 + 1), "r1_odd_" + std::to_string(i));
  }
  ASSERT_TRUE(AppendMapRun(&file, run1).ok());
  EXPECT_EQ(engine.GetStats().active_sorted_files, 1u);
  EXPECT_EQ(engine.GetStats().live_disk_bytes, file.TotalDiskBytes());

  // Point lookups (`FindNewest` and `Contains`).
  auto hit_upd = file.FindNewest(MakeKey(8));
  ASSERT_TRUE(hit_upd.ok());
  EXPECT_EQ(hit_upd.value(), std::optional<std::string>("r1_upd_2"));
  auto hit_r0 = file.FindNewest(MakeKey(2));
  ASSERT_TRUE(hit_r0.ok());
  ASSERT_TRUE(hit_r0.value().has_value());
  EXPECT_TRUE(hit_r0.value()->starts_with("r0_"));
  EXPECT_FALSE(file.Contains(MakeKey(999999)).value());

  // Forward and backward K-way SpillMergeCursor with MemorySource.
  {
    std::map<std::string, std::string> mem_entries{
        {MakeKey(2), "mem_2"},
        {MakeKey(5), "mem_5"},
    };
    MapMemorySource mem_fwd(mem_entries, ScanDirection::FORWARD);
    SpillMergeCursor cur(file, MergeOrder::NEWEST_FIRST, MakeKey(2),
                         MakeKey(10), &mem_fwd, ScanDirection::FORWARD);
    ASSERT_TRUE(cur.status().ok()) << cur.status().message();
    std::vector<std::pair<std::string, std::string>> seen;
    while (cur.Valid()) {
      seen.emplace_back(std::string(cur.Key()), std::string(cur.Value()));
      cur.Next();
    }
    ASSERT_TRUE(cur.status().ok());
    ASSERT_FALSE(seen.empty());
    EXPECT_EQ(seen[0].first, MakeKey(2));
    EXPECT_EQ(seen[0].second, "mem_2");
    for (size_t i = 1; i < seen.size(); ++i) {
      EXPECT_LE(seen[i - 1].first, seen[i].first);
    }

    MapMemorySource mem_bwd(mem_entries, ScanDirection::BACKWARD);
    SpillMergeCursor cur_bwd(file, MergeOrder::NEWEST_FIRST, MakeKey(2),
                             MakeKey(10), &mem_bwd, ScanDirection::BACKWARD);
    ASSERT_TRUE(cur_bwd.status().ok());
    std::vector<std::pair<std::string, std::string>> seen_bwd;
    while (cur_bwd.Valid()) {
      seen_bwd.emplace_back(std::string(cur_bwd.Key()),
                            std::string(cur_bwd.Value()));
      cur_bwd.Next();
    }
    ASSERT_TRUE(cur_bwd.status().ok());
    EXPECT_EQ(seen_bwd.size(), seen.size());
    for (size_t i = 1; i < seen_bwd.size(); ++i) {
      EXPECT_GE(seen_bwd[i - 1].first, seen_bwd[i].first);
    }

    // With `NEWEST_FIRST`, the first occurrence of each distinct key is the
    // newest value in both `FORWARD` and `BACKWARD` order.
    auto dedup_newest =
        [](const std::vector<std::pair<std::string, std::string>>& rows) {
          std::vector<std::pair<std::string, std::string>> out;
          for (const auto& kv : rows) {
            if (out.empty() || out.back().first != kv.first) {
              out.push_back(kv);
            }
          }
          return out;
        };
    const auto fwd_newest = dedup_newest(seen);
    const auto bwd_newest = dedup_newest(seen_bwd);
    ASSERT_EQ(bwd_newest.size(), fwd_newest.size());
    for (size_t i = 0; i < fwd_newest.size(); ++i) {
      EXPECT_EQ(bwd_newest[i], fwd_newest[fwd_newest.size() - 1 - i]);
    }
  }

  // `CompactRuns` drops old entries and releases old file `live_disk_bytes`.
  const uint64_t disk_before_compact = engine.GetStats().live_disk_bytes;
  ASSERT_TRUE(
      file.CompactRuns(
              [](std::string_view, std::string_view newer) {
                return std::string(newer);
              },
              [](std::string_view val) { return val.starts_with("r0_"); })
          .ok());
  EXPECT_EQ(file.RunCount(), 1u);
  EXPECT_LT(engine.GetStats().live_disk_bytes, disk_before_compact);
  EXPECT_EQ(engine.GetStats().live_disk_bytes, file.TotalDiskBytes());
  EXPECT_EQ(engine.GetStats().active_sorted_files, 1u);
  EXPECT_FALSE(file.Contains(MakeKey(2)).value());
  EXPECT_EQ(file.FindNewest(MakeKey(8)).value(),
            std::optional<std::string>("r1_upd_2"));

  // `UndoSpillLog::PopChunk` truncates file and decrements `live_disk_bytes`.
  UndoSpillLog undo(dir.string(), "undo_rt", &engine);
  const uint64_t base_disk = engine.GetStats().live_disk_bytes;
  ASSERT_TRUE(undo.PushChunk(std::string(4 * kKiB, '1'), 4).ok());
  ASSERT_TRUE(undo.PushChunk(std::string(8 * kKiB, '2'), 8).ok());
  EXPECT_EQ(engine.GetStats().live_disk_bytes, base_disk + 12 * kKiB);

  std::string popped;
  size_t popped_cnt = 0;
  ASSERT_TRUE(undo.PopChunk(&popped, &popped_cnt).ok());
  EXPECT_EQ(popped, std::string(8 * kKiB, '2'));
  EXPECT_EQ(popped_cnt, 8u);
  EXPECT_EQ(engine.GetStats().live_disk_bytes, base_disk + 4 * kKiB);

  undo.Reset();
  EXPECT_EQ(engine.GetStats().live_disk_bytes, file.TotalDiskBytes());
  file.Reset();
  EXPECT_EQ(engine.GetStats().live_disk_bytes, 0u);
  EXPECT_EQ(engine.GetStats().active_sorted_files, 0u);
}

// =============================================================================
// Single-FD SpillBackingFile, SpillPartitionHandle, & PartitionedSpillWriter
// =============================================================================

TEST(SpillEngineTest, SpillBackingFileLazyOpenSharedWritersAndQuotaRollback) {
  TempDirGuard dir("se_backing_lazy_quota");

  // 1. Lazy open: empty writers sharing a backing file open 0 OS files.
  {
    SpillEngine engine(dir.string());
    auto shared_file = std::make_shared<SpillBackingFile>(
        dir.string(), "shared_empty", &engine);
    PartitionedSpillWriter w1;
    PartitionedSpillWriter w2;
    w1.Init(16, dir.string(), "unused1", SpillCompressionCodec::LZ4, &engine,
            nullptr, shared_file);
    w2.Init(16, dir.string(), "unused2", SpillCompressionCodec::LZ4, &engine,
            nullptr, shared_file);
    ASSERT_TRUE(w1.FlushAll().ok());
    ASSERT_TRUE(w2.FlushAll().ok());

    EXPECT_FALSE(shared_file->is_open());
    EXPECT_TRUE(shared_file->file_path().empty());
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(engine.GetStats().live_disk_bytes, 0u);
    EXPECT_EQ(CountSpillFiles(dir.path()), 0u);
  }

  // 2. Two 16-partition writers sharing ONE SpillBackingFile open strictly 1 OS
  //    file, and readers keep the backing file alive after writers & handles
  //    drop.
  {
    SpillEngine engine(dir.string());
    std::string backing_path;
    SpillPartitionHandle::Reader live_reader;

    {
      auto shared_file = std::make_shared<SpillBackingFile>(
          dir.string(), "shared_two", &engine);
      PartitionedSpillWriter raw_writer;
      PartitionedSpillWriter partial_writer;
      raw_writer.Init(16, dir.string(), "raw", SpillCompressionCodec::LZ4,
                      &engine, nullptr, shared_file);
      partial_writer.Init(16, dir.string(), "partial",
                          SpillCompressionCodec::LZ4, &engine, nullptr,
                          shared_file);

      for (size_t p = 0; p < 16; ++p) {
        ASSERT_TRUE(
            raw_writer.AppendRecord(p, "raw_p" + std::to_string(p)).ok());
        ASSERT_TRUE(
            partial_writer.AppendRecord(p, "part_p" + std::to_string(p)).ok());
      }
      ASSERT_TRUE(raw_writer.FlushAll().ok());
      ASSERT_TRUE(partial_writer.FlushAll().ok());

      EXPECT_TRUE(shared_file->is_open());
      backing_path = shared_file->file_path();
      EXPECT_EQ(CountSpillFiles(dir.path()), 1u);
      EXPECT_EQ(engine.GetStats().active_stream_files, 1u);
      EXPECT_EQ(engine.GetStats().live_disk_bytes,
                shared_file->total_disk_bytes());
      EXPECT_EQ(shared_file->total_disk_bytes(),
                raw_writer.TotalDiskBytes() + partial_writer.TotalDiskBytes());

      SpillPartitionHandle h = raw_writer.TakePartition(5);
      live_reader = h.NewReader();
      ASSERT_TRUE(live_reader.Valid());
      EXPECT_EQ(live_reader.Payload(), "raw_p5");

      // Drop writers, shared_file, and handle while `live_reader` still holds
      // its segment refcount.
      raw_writer.Reset();
      partial_writer.Reset();
      h.Reset();
      shared_file.reset();
    }

    // Backing file must remain open and readable until `live_reader` drops.
    EXPECT_TRUE(fs::exists(backing_path));
    EXPECT_EQ(engine.GetStats().active_stream_files, 1u);
    live_reader.Next();
    EXPECT_FALSE(live_reader.Valid());
    EXPECT_TRUE(live_reader.status().ok());

    live_reader.Reset();
    EXPECT_FALSE(fs::exists(backing_path));
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(engine.GetStats().live_disk_bytes, 0u);
    EXPECT_EQ(CountSpillFiles(dir.path()), 0u);
  }

  // 3. Disk quota `53100 DISK_FULL` before first open AND after partial writes
  //    leaves `active_stream_files == 0` and `live_disk_bytes == 0` on drop.
  {
    SpillEngine tiny_engine(SpillEngineConfig{
        .spill_dir = dir.string(),
        .max_disk_bytes = 256,
        .max_write_bytes_per_sec = 0,
    });

    // Reject before first open -> 0 files opened, `opened_` stays false.
    {
      PartitionedSpillWriter writer;
      writer.Init(4, dir.string(), "quota_never_open",
                  SpillCompressionCodec::NONE, &tiny_engine, nullptr);
      ASSERT_TRUE(writer.AppendRecord(0, std::string(512, 'Q')).ok());
      const Status st = writer.FlushPartition(0);
      ASSERT_FALSE(st.ok());
      EXPECT_EQ(st.sql_state(), SqlState::DISK_FULL);
      EXPECT_FALSE(writer.BackingFile()->is_open());
      EXPECT_EQ(tiny_engine.GetStats().active_stream_files, 0u);
      EXPECT_EQ(tiny_engine.GetStats().live_disk_bytes, 0u);
    }
    EXPECT_EQ(tiny_engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(tiny_engine.GetStats().live_disk_bytes, 0u);

    // Reject after a successful first flush -> file opened once, rolled back
    // cleanly on second flush, then closed symmetrically on writer reset.
    {
      PartitionedSpillWriter writer;
      writer.Init(4, dir.string(), "quota_partial", SpillCompressionCodec::NONE,
                  &tiny_engine, nullptr);
      ASSERT_TRUE(writer.AppendRecord(0, std::string(100, 'A')).ok());
      ASSERT_TRUE(writer.FlushPartition(0).ok());
      const uint64_t live_after_first = tiny_engine.GetStats().live_disk_bytes;
      EXPECT_GT(live_after_first, 100u);
      EXPECT_EQ(tiny_engine.GetStats().active_stream_files, 1u);

      ASSERT_TRUE(writer.AppendRecord(1, std::string(512, 'B')).ok());
      const Status st = writer.FlushPartition(1);
      ASSERT_FALSE(st.ok());
      EXPECT_EQ(st.sql_state(), SqlState::DISK_FULL);
      EXPECT_EQ(tiny_engine.GetStats().live_disk_bytes, live_after_first);
      EXPECT_EQ(writer.TotalDiskBytes(1), 0u);
    }
    EXPECT_EQ(tiny_engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(tiny_engine.GetStats().live_disk_bytes, 0u);
    EXPECT_EQ(CountSpillFiles(dir.path()), 0u);
  }
}

TEST(SpillEngineTest,
     PartitionedSpillWriterCodecsOversizedEmptyRecordsAndRelease) {
  TempDirGuard dir("se_part_codecs");
  SpillEngine engine(dir.string());
  RootMemoryPool root(0, 0);

  for (SpillCompressionCodec codec :
       {SpillCompressionCodec::NONE, SpillCompressionCodec::LZ4,
        SpillCompressionCodec::ZSTD}) {
    OperatorMemoryPool pool(&root, 0, /*is_spillable=*/false,
                            MemoryClass::STANDARD);
    PartitionedSpillWriter writer;
    constexpr size_t kParts = 8;
    writer.Init(kParts, dir.string(),
                "codec_" + std::string(SpillCompressionCodecName(codec)), codec,
                &engine, &pool);

    std::vector<std::vector<std::string>> expected(kParts);
    for (size_t p = 0; p < kParts; ++p) {
      // Leave partition 3 completely empty to verify 0-extent handling.
      if (p == 3) {
        continue;
      }

      // 0-byte payload, small records, repetitive compressible records,
      // incompressible random bytes, and an oversized record (> 16 KiB).
      expected[p].push_back("");
      expected[p].push_back("small_" + std::to_string(p));
      for (int i = 0; i < 60; ++i) {
        expected[p].push_back(
            "rep_p" + std::to_string(p) + "_" + std::to_string(i) + "_" +
            std::string(400, static_cast<char>('a' + ((p + i) % 8))));
      }
      const std::vector<uint8_t> rand_bytes =
          MakeRandomPayload(4096, static_cast<uint32_t>(100 + p));
      expected[p].emplace_back(reinterpret_cast<const char*>(rand_bytes.data()),
                               rand_bytes.size());
      expected[p].push_back(std::string(48 * kKiB, static_cast<char>('A' + p)));
      expected[p].push_back("");

      for (const std::string& rec : expected[p]) {
        ASSERT_TRUE(writer.AppendRecord(p, rec).ok());
      }
    }

    EXPECT_TRUE(writer.HasAnyRecords());
    ASSERT_TRUE(writer.FlushAll().ok());

    // After flushing oversized records, `comp_buf` must be trimmed back to
    // `<= kFrameHeaderBytes + part_buf_bytes` per active slot.
    const uint64_t max_per_slot =
        2u * (SpillStream::kFrameHeaderBytes +
              PartitionedSpillWriter::kDefaultPartitionBufferBytes);
    EXPECT_LE(pool.UsedBytes(), kParts * max_per_slot);

    // Strictly 1 OS file opened across all 8 partitions.
    EXPECT_EQ(CountSpillFiles(dir.path()), 1u);
    EXPECT_EQ(engine.GetStats().active_stream_files, 1u);

    // ReleaseWriteBuffers drains all tracked write & compression scratch to 0.
    writer.ReleaseWriteBuffers();
    EXPECT_EQ(pool.UsedBytes(), 0u);

    for (size_t p = 0; p < kParts; ++p) {
      EXPECT_EQ(writer.RecordCount(p), expected[p].size());
      SpillPartitionHandle handle = writer.TakePartition(p);
      EXPECT_EQ(handle.RecordCount(), expected[p].size());
      EXPECT_EQ(handle.Empty(), expected[p].empty());

      auto reader = handle.NewReader(&pool);
      ASSERT_TRUE(reader.status().ok()) << reader.status().message();
      size_t idx = 0;
      while (reader.Valid()) {
        ASSERT_LT(idx, expected[p].size());
        EXPECT_EQ(reader.Payload(), expected[p][idx]);
        ++idx;
        reader.Next();
      }
      ASSERT_TRUE(reader.status().ok()) << reader.status().message();
      EXPECT_EQ(idx, expected[p].size());
      reader.Reset();
      EXPECT_EQ(pool.UsedBytes(), 0u);
    }

    writer.Reset();
    EXPECT_EQ(pool.UsedBytes(), 0u);
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(engine.GetStats().live_disk_bytes, 0u);
    EXPECT_EQ(CountSpillFiles(dir.path()), 0u);
  }
}

TEST(SpillEngineTest,
     SpillPartitionHandleAppendCoalesceMoveReaderAndCorruptValidation) {
  TempDirGuard dir("se_handle_ops");
  SpillEngine engine(dir.string());
  RootMemoryPool root(0, 0);
  OperatorMemoryPool pool(&root, 0, /*is_spillable=*/false,
                          MemoryClass::STANDARD);

  // 1. O(1) multi-segment Append, adjacent-file coalescing, self-append, empty
  //    append, and Reader move safety across both RAW and LZ4 extents.
  {
    auto file_a =
        std::make_shared<SpillBackingFile>(dir.string(), "fa", &engine);
    PartitionedSpillWriter wa1;
    PartitionedSpillWriter wa2;
    PartitionedSpillWriter wb;
    wa1.Init(2, dir.string(), "u1", SpillCompressionCodec::NONE, &engine, &pool,
             file_a);
    wa2.Init(2, dir.string(), "u2", SpillCompressionCodec::LZ4, &engine, &pool,
             file_a);
    wb.Init(2, dir.string(), "fb", SpillCompressionCodec::ZSTD, &engine, &pool);

    std::vector<std::string> expected;
    for (int i = 0; i < 10; ++i) {
      std::string rec = "a1_raw_" + std::to_string(i);
      expected.push_back(rec);
      ASSERT_TRUE(wa1.AppendRecord(0, rec).ok());
    }
    for (int i = 0; i < 10; ++i) {
      std::string rec =
          "a2_lz4_" + std::to_string(i) + "_" + std::string(300, 'L');
      expected.push_back(rec);
      ASSERT_TRUE(wa2.AppendRecord(0, rec).ok());
    }
    for (int i = 0; i < 10; ++i) {
      std::string rec =
          "b_zstd_" + std::to_string(i) + "_" + std::string(300, 'Z');
      expected.push_back(rec);
      ASSERT_TRUE(wb.AppendRecord(0, rec).ok());
    }

    ASSERT_TRUE(wa1.FlushAll().ok());
    ASSERT_TRUE(wa2.FlushAll().ok());
    ASSERT_TRUE(wb.FlushAll().ok());

    SpillPartitionHandle h = wa1.TakePartition(0);
    EXPECT_EQ(h.SegmentCount(), 1u);

    // Adjacent segment sharing exact same `file_a` must coalesce (still 1 seg).
    SpillPartitionHandle h_same_file = wa2.TakePartition(0);
    h.Append(std::move(h_same_file));
    EXPECT_TRUE(h_same_file.Empty());
    EXPECT_EQ(h_same_file.SegmentCount(), 0u);
    EXPECT_EQ(h.SegmentCount(), 1u);

    // Distinct backing file appends a second segment.
    SpillPartitionHandle h_other_file = wb.TakePartition(0);
    h.Append(std::move(h_other_file));
    EXPECT_TRUE(h_other_file.Empty());
    EXPECT_EQ(h.SegmentCount(), 2u);

    // Self-append and empty-handle append are safe no-ops.
    const size_t before_count = h.RecordCount();
    const uint64_t before_disk = h.TotalDiskBytes();
    SpillPartitionHandle& self_ref = h;
    h.Append(std::move(self_ref));
    EXPECT_EQ(h.RecordCount(), before_count);
    EXPECT_EQ(h.TotalDiskBytes(), before_disk);

    SpillPartitionHandle empty_handle;
    h.Append(std::move(empty_handle));
    EXPECT_EQ(h.RecordCount(), before_count);

    // Drop all writers before reading to prove handle owns both backing files.
    wa1.Reset();
    wa2.Reset();
    wb.Reset();
    file_a.reset();
    EXPECT_EQ(engine.GetStats().active_stream_files, 2u);

    // Verify Reader move ctor & move assignment mid-scan on RAW (using_raw_buf_
    // == true) and compressed (using_raw_buf_ == false) extents.
    auto r1 = h.NewReader(&pool);
    ASSERT_TRUE(r1.Valid());
    std::vector<std::string> got;
    for (int i = 0; i < 3; ++i) {
      got.emplace_back(r1.Payload());
      r1.Next();
    }
    SpillPartitionHandle::Reader r2(std::move(r1));
    EXPECT_FALSE(r1.Valid());
    ASSERT_TRUE(r2.Valid());

    // Advance into the LZ4 extent, then move-assign into r3.
    for (int i = 0; i < 10; ++i) {
      got.emplace_back(r2.Payload());
      r2.Next();
    }
    SpillPartitionHandle::Reader r3;
    r3 = std::move(r2);
    EXPECT_FALSE(r2.Valid());
    while (r3.Valid()) {
      got.emplace_back(r3.Payload());
      r3.Next();
    }
    ASSERT_TRUE(r3.status().ok()) << r3.status().message();
    EXPECT_EQ(got, expected);
  }

  EXPECT_EQ(pool.UsedBytes(), 0u);
  EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
  EXPECT_EQ(engine.GetStats().live_disk_bytes, 0u);

  // 2. Corrupt extent metadata and corrupt on-disk frame header validation.
  {
    PartitionedSpillWriter writer;
    writer.Init(1, dir.string(), "corrupt_part", SpillCompressionCodec::LZ4,
                &engine, nullptr);
    for (int i = 0; i < 40; ++i) {
      ASSERT_TRUE(writer.AppendRecord(0, std::string(128, 'C')).ok());
    }
    ASSERT_TRUE(writer.FlushAll().ok());

    auto backing = writer.BackingFile();
    ASSERT_TRUE(backing->is_open());
    const std::string backing_path = backing->file_path();
    SpillPartitionHandle valid_handle = writer.TakePartition(0);
    ASSERT_EQ(valid_handle.SegmentCount(), 1u);
    const SpillBlockExtent good_ext = valid_handle.segments()[0].extents[0];

    auto expect_bad_extent = [&](SpillBlockExtent bad_ext) {
      SpillPartitionHandle bad_h(backing, {bad_ext}, 1, bad_ext.disk_bytes,
                                 bad_ext.raw_bytes);
      auto r = bad_h.NewReader();
      EXPECT_FALSE(r.Valid());
      EXPECT_FALSE(r.status().ok());
      EXPECT_EQ(r.status().sql_state(), SqlState::INTERNAL_ERROR);
    };

    // (a) disk_bytes < 9
    expect_bad_extent(SpillBlockExtent{0, 5, good_ext.raw_bytes});
    // (b) raw_bytes == 0
    expect_bad_extent(SpillBlockExtent{0, good_ext.disk_bytes, 0});
    // (c) raw_bytes > kMaxFrameRawBytes (must fail before allocation!)
    expect_bad_extent(SpillBlockExtent{
        0, 0x7FFFFFFFu,
        static_cast<uint32_t>(SpillStream::kMaxFrameRawBytes + 1)});
    // (d) disk_bytes > 9 + raw_bytes
    expect_bad_extent(
        SpillBlockExtent{0,
                         static_cast<uint32_t>(SpillStream::kFrameHeaderBytes +
                                               good_ext.raw_bytes + 1),
                         good_ext.raw_bytes});
    // (e) header raw_len != extent raw_bytes
    expect_bad_extent(
        SpillBlockExtent{0, good_ext.disk_bytes, good_ext.raw_bytes + 4});

    // (f) Patch on-disk flag byte to invalid 0x7F.
    {
      std::fstream f(backing_path,
                     std::ios::in | std::ios::out | std::ios::binary);
      ASSERT_TRUE(f.is_open());
      f.seekp(0);
      const char bad_flag = 0x7F;
      f.write(&bad_flag, 1);
      f.flush();
    }
    auto r_corrupt = valid_handle.NewReader();
    EXPECT_FALSE(r_corrupt.Valid());
    EXPECT_FALSE(r_corrupt.status().ok());
    EXPECT_EQ(r_corrupt.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
  EXPECT_EQ(engine.GetStats().live_disk_bytes, 0u);
  EXPECT_EQ(CountSpillFiles(dir.path()), 0u);
}

TEST(SpillEngineTest,
     PartitionedSpillWriterIdempotentDeltaRecordingAndIterativeReader) {
  TempDirGuard dir("se_delta_iterative");
  SpillEngine engine(dir.string());
  RootMemoryPool root(0, 0);
  OperatorMemoryPool scratch_pool(&root, 0, /*is_spillable=*/false,
                                  MemoryClass::STANDARD);
  OperatorMemoryPool tracker(&root, 0, /*is_spillable=*/true,
                             MemoryClass::STANDARD);

  PartitionedSpillWriter writer;
  writer.Init(4, dir.string(), "iter_seen", SpillCompressionCodec::LZ4, &engine,
              &scratch_pool);

  // Wave 1: append to partitions 0 and 2 (unflushed bytes must NOT appear in
  // flushed-only TotalDiskBytes/TotalUncompressedBytes until flushed).
  ASSERT_TRUE(writer.AppendRecord(0, "w1_p0_a").ok());
  ASSERT_TRUE(writer.AppendRecord(0, "w1_p0_b").ok());
  ASSERT_TRUE(writer.AppendRecord(2, "w1_p2_a").ok());
  EXPECT_EQ(writer.TotalDiskBytes(0), 0u);
  EXPECT_EQ(writer.TotalUncompressedBytes(0), 0u);

  // FlushPartitionAndRecord(0): records Wave 1 bytes with runs = 1.
  ASSERT_TRUE(writer.FlushPartitionAndRecord(0, &tracker).ok());
  const uint64_t p0_disk_w1 = writer.TotalDiskBytes(0);
  const uint64_t p0_raw_w1 = writer.TotalUncompressedBytes(0);
  EXPECT_GT(p0_disk_w1, 0u);
  EXPECT_GT(p0_raw_w1, 0u);
  EXPECT_EQ(tracker.SpillCount(), 1u);
  EXPECT_EQ(tracker.SpilledBytesDisk(), p0_disk_w1);
  EXPECT_EQ(tracker.SpilledBytesRaw(), p0_raw_w1);

  // Redundant FlushPartitionAndRecord(0) is a strict no-op (0 extra bytes/runs).
  ASSERT_TRUE(writer.FlushPartitionAndRecord(0, &tracker).ok());
  EXPECT_EQ(tracker.SpillCount(), 1u);
  EXPECT_EQ(tracker.SpilledBytesDisk(), p0_disk_w1);
  EXPECT_EQ(tracker.SpilledBytesRaw(), p0_raw_w1);

  // ReleaseWriteBuffers drains flushed slot 0 while preserving unflushed slot 2.
  writer.ReleaseWriteBuffers();
  EXPECT_GT(scratch_pool.UsedBytes(), 0u);

  // Non-consuming NewPartitionReader(0) reads Wave 1 without clearing slot 0.
  {
    auto reader = writer.NewPartitionReader(0);
    ASSERT_TRUE(reader.status().ok());
    std::vector<std::string> got;
    while (reader.Valid()) {
      got.emplace_back(reader.Payload());
      reader.Next();
    }
    ASSERT_TRUE(reader.status().ok());
    EXPECT_EQ(got, (std::vector<std::string>{"w1_p0_a", "w1_p0_b"}));
  }

  // Wave 2: append more records to partition 0, then FlushAllAndRecord().
  // Slot 0 increments bytes with `runs = 0`; slot 2 records its first flush
  // with `runs = 1` -> total runs == 2.
  ASSERT_TRUE(writer.AppendRecord(0, "w2_p0_c").ok());
  ASSERT_TRUE(writer.FlushAllAndRecord(&tracker).ok());
  EXPECT_EQ(tracker.SpillCount(), 2u);
  EXPECT_EQ(tracker.SpilledBytesDisk(),
            writer.TotalDiskBytes(0) + writer.TotalDiskBytes(2));
  EXPECT_EQ(tracker.SpilledBytesRaw(), writer.TotalUncompressedBytes(0) +
                                           writer.TotalUncompressedBytes(2));

  // Second NewPartitionReader(0) sees Wave 1 + Wave 2 seamlessly.
  {
    auto reader = writer.NewPartitionReader(0);
    ASSERT_TRUE(reader.status().ok());
    std::vector<std::string> got;
    while (reader.Valid()) {
      got.emplace_back(reader.Payload());
      reader.Next();
    }
    ASSERT_TRUE(reader.status().ok());
    EXPECT_EQ(got, (std::vector<std::string>{"w1_p0_a", "w1_p0_b", "w2_p0_c"}));
  }

  // Verify RebindMemPool transfers live scratch capacity cleanly.
  EXPECT_GT(scratch_pool.UsedBytes(), 0u);
  const uint64_t live_before_rebind = scratch_pool.UsedBytes();
  OperatorMemoryPool other_pool(&root, 0, /*is_spillable=*/false,
                                MemoryClass::STANDARD);
  writer.RebindMemPool(&other_pool);
  EXPECT_EQ(scratch_pool.UsedBytes(), 0u);
  EXPECT_EQ(other_pool.UsedBytes(), live_before_rebind);

  writer.ReleaseWriteBuffers();
  EXPECT_EQ(other_pool.UsedBytes(), 0u);

  writer.Reset();
  EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
  EXPECT_EQ(engine.GetStats().live_disk_bytes, 0u);
}

TEST(SpillEngineTest, ConcurrentMultiThreadPartitionedSpillWriterSharedFile) {
  TempDirGuard dir("se_conc_part_writer");
  SpillEngine engine(dir.string());
  RootMemoryPool root(0, 0);
  OperatorMemoryPool pool(&root, 0, /*is_spillable=*/false,
                          MemoryClass::STANDARD);

  constexpr size_t kNumThreads = 8;
  constexpr size_t kPartsPerWriter = 16;
  constexpr int kRecordsPerPart = 180;

  auto shared_file =
      std::make_shared<SpillBackingFile>(dir.string(), "conc_shared", &engine);

  PartitionedSpillWriter writer_a;
  PartitionedSpillWriter writer_b;
  writer_a.Init(kPartsPerWriter, dir.string(), "wa", SpillCompressionCodec::LZ4,
                &engine, &pool, shared_file);
  writer_b.Init(kPartsPerWriter, dir.string(), "wb",
                SpillCompressionCodec::ZSTD, &engine, &pool, shared_file);

  std::vector<std::vector<std::string>> expected_a(kPartsPerWriter);
  std::vector<std::vector<std::string>> expected_b(kPartsPerWriter);
  for (size_t p = 0; p < kPartsPerWriter; ++p) {
    expected_a[p].reserve(kRecordsPerPart);
    expected_b[p].reserve(kRecordsPerPart);
    for (int i = 0; i < kRecordsPerPart; ++i) {
      expected_a[p].push_back(
          "wa_p" + std::to_string(p) + "_r" + std::to_string(i) + "_" +
          std::string(240, static_cast<char>('a' + ((p + i) % 16))));
      expected_b[p].push_back(
          "wb_p" + std::to_string(p) + "_r" + std::to_string(i) + "_" +
          std::string(240, static_cast<char>('A' + ((p + i) % 16))));
    }
  }

  // 8 threads concurrently write disjoint partition pairs across BOTH writers
  // sharing 1 `SpillBackingFile`, exercising lock-free per-slot compression +
  // thread-safe `AppendPreframedBlock` under TSan.
  std::barrier start_barrier(static_cast<std::ptrdiff_t>(kNumThreads));
  std::atomic<bool> write_failed{false};
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);

  for (size_t t = 0; t < kNumThreads; ++t) {
    threads.emplace_back([&, t]() {
      start_barrier.arrive_and_wait();
      for (size_t offset = 0; offset < 2; ++offset) {
        const size_t p = t * 2 + offset;
        for (int i = 0; i < kRecordsPerPart; ++i) {
          if (!writer_a.AppendRecord(p, expected_a[p][i]).ok() ||
              !writer_b.AppendRecord(p, expected_b[p][i]).ok()) {
            write_failed.store(true, std::memory_order_relaxed);
            return;
          }
        }
        if (!writer_a.FlushPartition(p).ok() ||
            !writer_b.FlushPartition(p).ok()) {
          write_failed.store(true, std::memory_order_relaxed);
          return;
        }
      }
    });
  }
  for (std::thread& th : threads) {
    th.join();
  }
  ASSERT_FALSE(write_failed.load());

  // Strictly 1 backing spill file opened across all 8 threads & 32 partitions.
  EXPECT_EQ(CountSpillFiles(dir.path()), 1u);
  EXPECT_EQ(engine.GetStats().active_stream_files, 1u);

  writer_a.ReleaseWriteBuffers();
  writer_b.ReleaseWriteBuffers();
  EXPECT_EQ(pool.UsedBytes(), 0u);

  // Extract handles and read all 32 partitions concurrently from 8 reader
  // threads (exercising lock-free positional `pread()`).
  std::vector<SpillPartitionHandle> handles_a(kPartsPerWriter);
  std::vector<SpillPartitionHandle> handles_b(kPartsPerWriter);
  for (size_t p = 0; p < kPartsPerWriter; ++p) {
    handles_a[p] = writer_a.TakePartition(p);
    handles_b[p] = writer_b.TakePartition(p);
  }
  writer_a.Reset();
  writer_b.Reset();
  shared_file.reset();

  std::barrier read_barrier(static_cast<std::ptrdiff_t>(kNumThreads));
  std::atomic<bool> read_failed{false};
  std::vector<std::thread> readers;
  readers.reserve(kNumThreads);

  for (size_t t = 0; t < kNumThreads; ++t) {
    readers.emplace_back([&, t]() {
      read_barrier.arrive_and_wait();
      for (size_t offset = 0; offset < 2; ++offset) {
        const size_t p = t * 2 + offset;
        auto check_handle = [&](const SpillPartitionHandle& h,
                                const std::vector<std::string>& exp) -> bool {
          auto r = h.NewReader(&pool);
          size_t idx = 0;
          while (r.Valid()) {
            if (idx >= exp.size() || r.Payload() != exp[idx]) {
              return false;
            }
            ++idx;
            r.Next();
          }
          return r.status().ok() && idx == exp.size();
        };
        if (!check_handle(handles_a[p], expected_a[p]) ||
            !check_handle(handles_b[p], expected_b[p])) {
          read_failed.store(true, std::memory_order_relaxed);
          return;
        }
      }
    });
  }
  for (std::thread& th : readers) {
    th.join();
  }
  EXPECT_FALSE(read_failed.load());

  handles_a.clear();
  handles_b.clear();

  EXPECT_EQ(pool.UsedBytes(), 0u);
  EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
  EXPECT_EQ(engine.GetStats().live_disk_bytes, 0u);
  EXPECT_EQ(CountSpillFiles(dir.path()), 0u);
}

}  // namespace
}  // namespace rocksql
