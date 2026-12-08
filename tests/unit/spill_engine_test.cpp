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
#include <map>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "common/io/sorted_spill_file.hpp"
#include "common/io/spill_engine.hpp"
#include "common/memory_pool.hpp"
#include "common/status.hpp"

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
  auto b_res = engine.CreateBlock(b_payload, &pool_b, SpillCompressionCodec::LZ4);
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

  const std::vector<uint8_t> payload =
      MakeCompressiblePayload(64 * kKiB, 0x3C);

  constexpr int kRounds = 40;
  for (int r = 0; r < kRounds; ++r) {
    // 1. Cold eviction (`RESIDENT -> EVICTING -> EVICTED`) vs `DestroyBlock`
    //    followed immediately by `OperatorMemoryPool` destruction.
    {
      auto pool = std::make_unique<OperatorMemoryPool>(
          &root, 128 * kKiB, /*is_spillable=*/true, MemoryClass::STANDARD);
      auto id_res = engine.CreateBlock(payload, pool.get(),
                                       SpillCompressionCodec::ZSTD);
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
    std::string rec =
        "rec_" + std::to_string(i) + "_" +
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
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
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
  const auto cancel_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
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

}  // namespace
}  // namespace rocksql
