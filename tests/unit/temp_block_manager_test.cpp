// =============================================================================
// Unified SpillEngine, SpillStream & Spill Codec Unit Tests
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "runtime/resource/spill_engine.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

class TempDirGuard {
 public:
  explicit TempDirGuard(std::string prefix) {
    static std::atomic<uint64_t> seq{1};
    path_ = fs::temp_directory_path() /
            (prefix + "_" + std::to_string(seq.fetch_add(1)));
    fs::create_directories(path_);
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
    // Repeating structured pattern that compresses strongly under LZ4 & Zstd.
    data[i] = static_cast<uint8_t>(((i % 64) == 0) ? tag : (i % 16));
  }
  return data;
}

std::vector<uint8_t> MakeRandomPayload(size_t len, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> data(len);
  for (size_t i = 0; i < len; ++i) {
    data[i] = static_cast<uint8_t>(rng() & 0xffu);
  }
  return data;
}

TEST(TempBlockManagerTest, CodecParsingAndRoundTripNoneLz4ZstdAndRawFallback) {
  EXPECT_EQ(ParseSpillCompressionCodec("lz4").value(),
            SpillCompressionCodec::LZ4);
  EXPECT_EQ(ParseSpillCompressionCodec("  ZSTD ").value(),
            SpillCompressionCodec::ZSTD);
  EXPECT_EQ(ParseSpillCompressionCodec("none").value(),
            SpillCompressionCodec::NONE);
  EXPECT_EQ(ParseSpillCompressionCodec("OFF").value(),
            SpillCompressionCodec::NONE);
  auto bad = ParseSpillCompressionCodec("brotli");
  ASSERT_FALSE(bad.ok());
  EXPECT_EQ(bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  TempDirGuard dir("rocksql_tbm_codecs");
  SpillEngine mgr(dir.string());

  const std::vector<uint8_t> compressible = MakeCompressiblePayload(32768, 7);
  const std::vector<uint8_t> incompressible = MakeRandomPayload(8192, 42);

  for (SpillCompressionCodec codec :
       {SpillCompressionCodec::NONE, SpillCompressionCodec::LZ4,
        SpillCompressionCodec::ZSTD}) {
    auto id_res = mgr.CreateBlock(compressible, /*pool=*/nullptr, codec);
    ASSERT_TRUE(id_res.ok()) << id_res.status().message();
    SpillBlockHandle handle(&mgr, id_res.value());

    ASSERT_TRUE(mgr.EvictBlock(handle.id()).ok());
    const SpillEngineStats after_evict = mgr.GetStats();
    EXPECT_EQ(after_evict.resident_blocks, 0u);
    EXPECT_GT(CountSpillFiles(dir.path()), 0u);

    auto pin_res = mgr.PinBlock(handle.id());
    ASSERT_TRUE(pin_res.ok()) << pin_res.status().message();
    PinnedBlockGuard guard = std::move(pin_res).value();
    ASSERT_EQ(guard.data().size(), compressible.size());
    EXPECT_EQ(std::vector<uint8_t>(guard.data().begin(), guard.data().end()),
              compressible);

    // Evicting a pinned block must fail cleanly.
    EXPECT_FALSE(mgr.EvictBlock(handle.id()).ok());

    guard.Reset();
    handle.Reset();
  }

  // Verify Zstd achieves compression strictly smaller than raw on compressible
  // data and automatic raw fallback handles incompressible random data cleanly.
  {
    SpillStream zstd_stream(dir.string(), "zstd_check",
                            SpillCompressionCodec::ZSTD, &mgr);
    std::string comp_str(reinterpret_cast<const char*>(compressible.data()),
                         compressible.size());
    std::string rand_str(reinterpret_cast<const char*>(incompressible.data()),
                         incompressible.size());
    ASSERT_TRUE(zstd_stream.AppendRecord(comp_str).ok());
    ASSERT_TRUE(zstd_stream.Flush().ok());
    EXPECT_LT(zstd_stream.TotalDiskBytes(),
              zstd_stream.TotalUncompressedBytes() / 4u);

    const uint64_t mid_offset = zstd_stream.CurrentWriteOffset();
    ASSERT_TRUE(zstd_stream.AppendRecord(rand_str).ok());
    ASSERT_TRUE(zstd_stream.Flush().ok());
    const uint64_t end_offset = zstd_stream.CurrentWriteOffset();

    // Multi-range reader verification across Zstd and raw-fallback frames.
    auto r1 = zstd_stream.NewRangeReader(0, mid_offset);
    ASSERT_TRUE(r1.Valid());
    EXPECT_EQ(r1.Payload(), comp_str);
    r1.Next();
    EXPECT_FALSE(r1.Valid());
    EXPECT_TRUE(r1.status().ok());

    auto r2 = zstd_stream.NewRangeReader(mid_offset, end_offset);
    ASSERT_TRUE(r2.Valid());
    EXPECT_EQ(r2.Payload(), rand_str);
    r2.Next();
    EXPECT_FALSE(r2.Valid());
    EXPECT_TRUE(r2.status().ok());
  }

  EXPECT_EQ(mgr.GetStats().active_blocks, 0u);
  EXPECT_EQ(mgr.GetStats().active_stream_files, 0u);
  EXPECT_EQ(CountSpillFiles(dir.path()), 0u);
}

TEST(TempBlockManagerTest,
     PerPoolLruEvictionAndTwoPinProgressUnderTightBudget) {
  TempDirGuard dir("rocksql_tbm_lru");
  SpillEngine mgr(dir.string());

  // Budget of 10 KiB with 8 KiB blocks: at most 1 block fits cleanly via
  // `TryReserve`, yet 2 simultaneous pins MUST still make forward progress via
  // unconditional `Reserve` fallback after evicting all unpinned blocks.
  RootMemoryPool mem_mgr(/*max_query_memory_bytes=*/0);
  OperatorMemoryPool pool_a(&mem_mgr, /*work_mem_bytes=*/10 * 1024,
                            /*is_spillable=*/true);
  OperatorMemoryPool pool_b(&mem_mgr, /*work_mem_bytes=*/32 * 1024,
                            /*is_spillable=*/true);

  const std::vector<uint8_t> b_payload = MakeCompressiblePayload(8192, 99);
  auto b_id = mgr.CreateBlock(b_payload, &pool_b, SpillCompressionCodec::LZ4);
  ASSERT_TRUE(b_id.ok());
  SpillBlockHandle b_handle(&mgr, b_id.value());
  const uint64_t pool_b_used_before = pool_b.UsedBytes();
  EXPECT_EQ(pool_b_used_before, 8192u);

  const std::vector<uint8_t> a1 = MakeCompressiblePayload(8192, 1);
  const std::vector<uint8_t> a2 = MakeCompressiblePayload(8192, 2);
  const std::vector<uint8_t> a3 = MakeCompressiblePayload(8192, 3);

  auto id1 = mgr.CreateBlock(a1, &pool_a, SpillCompressionCodec::ZSTD);
  ASSERT_TRUE(id1.ok());
  SpillBlockHandle h1(&mgr, id1.value());

  // Creating `a2` exceeds `pool_a`'s 10 KiB work_mem -> evicts unpinned `a1`
  // strictly from `pool_a` without touching `pool_b`!
  auto id2 = mgr.CreateBlock(a2, &pool_a, SpillCompressionCodec::ZSTD);
  ASSERT_TRUE(id2.ok());
  SpillBlockHandle h2(&mgr, id2.value());
  EXPECT_EQ(pool_b.UsedBytes(), pool_b_used_before);
  EXPECT_GE(mgr.GetStats().eviction_count, 1u);
  // Regression check: `SpillEngine` must pass `runs = 1` and exact
  // uncompressed payload bytes (`8192`) to `OperatorMemoryPool::RecordSpill`.
  EXPECT_EQ(pool_a.SpillCount(), 1u);
  EXPECT_EQ(pool_a.SpilledBytesRaw(), 8192u);
  EXPECT_GT(pool_a.SpilledBytesDisk(), 0u);
  EXPECT_LT(pool_a.SpilledBytesDisk(), pool_a.SpilledBytesRaw());

  auto id3 = mgr.CreateBlock(a3, &pool_a, SpillCompressionCodec::ZSTD);
  ASSERT_TRUE(id3.ok());
  SpillBlockHandle h3(&mgr, id3.value());

  // Hold 2 simultaneous pins (`h1` and `h2`) whose combined 16 KiB exceeds
  // `pool_a`'s 10 KiB `work_mem`: `PinBlock` must evict unpinned `h3` and
  // over-reserve cleanly without returning `53200`.
  auto p1_res = mgr.PinBlock(h1.id());
  ASSERT_TRUE(p1_res.ok()) << p1_res.status().message();
  auto p2_res = mgr.PinBlock(h2.id());
  ASSERT_TRUE(p2_res.ok()) << p2_res.status().message();

  EXPECT_EQ(std::vector<uint8_t>(p1_res.value().data().begin(),
                                 p1_res.value().data().end()),
            a1);
  EXPECT_EQ(std::vector<uint8_t>(p2_res.value().data().begin(),
                                 p2_res.value().data().end()),
            a2);
  EXPECT_EQ(mgr.GetStats().pinned_blocks, 2u);
  EXPECT_EQ(pool_b.UsedBytes(), pool_b_used_before);

  // Release pins and destroy handles strictly before `~OperatorMemoryPool()`.
  p2_res.value().Reset();
  p1_res.value().Reset();
  h3.Reset();
  h2.Reset();
  h1.Reset();
  b_handle.Reset();

  EXPECT_EQ(pool_a.UsedBytes(), 0u);
  EXPECT_EQ(pool_b.UsedBytes(), 0u);
  EXPECT_EQ(mgr.GetStats().active_blocks, 0u);
  EXPECT_EQ(CountSpillFiles(dir.path()), 0u);
}

TEST(TempBlockManagerTest, SpillCompressionGucSyncAndAlterTableZstdSpill) {
  TempDirGuard dir("rocksql_tbm_guc_alter");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  auto show = [&](const char* sql) -> std::string {
    auto r = sess->Execute(sql);
    EXPECT_TRUE(r.ok()) << sql << ": " << r.status().message();
    return r.value()[0].rows[0][0].ToPgText();
  };

  EXPECT_EQ(show("SHOW spill_compression"), "lz4");
  EXPECT_EQ(show("SHOW enable_spill_compression"), "on");

  ASSERT_TRUE(sess->Execute("SET spill_compression = 'zstd'").ok());
  EXPECT_EQ(show("SHOW spill_compression"), "zstd");
  EXPECT_EQ(show("SHOW enable_spill_compression"), "on");

  // `SET enable_spill_compression = on` while already `zstd` preserves `zstd`.
  ASSERT_TRUE(sess->Execute("SET enable_spill_compression = on").ok());
  EXPECT_EQ(show("SHOW spill_compression"), "zstd");

  ASSERT_TRUE(sess->Execute("SET enable_spill_compression = off").ok());
  EXPECT_EQ(show("SHOW spill_compression"), "none");
  EXPECT_EQ(show("SHOW enable_spill_compression"), "off");

  ASSERT_TRUE(sess->Execute("SET enable_spill_compression = on").ok());
  EXPECT_EQ(show("SHOW spill_compression"), "lz4");

  auto bad = sess->Execute("SET spill_compression = 'invalid_codec'");
  ASSERT_FALSE(bad.ok());
  EXPECT_EQ(bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // Trigger a PK-changing `ALTER TABLE` spill under `zstd` and tight `work_mem`
  // so `SpillableRowStream` exercises `SpillStream` end-to-end.
  ASSERT_TRUE(sess->Execute("SET spill_compression = 'zstd'").ok());
  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());
  ASSERT_TRUE(
      sess->Execute(
              "CREATE TABLE t_spill (id INT PRIMARY KEY, payload TEXT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO t_spill "
              "SELECT g, repeat('rocksql_zstd_spill_payload_', 20) "
              "FROM generate_series(1, 500) AS g")
          .ok());

  const uint64_t disk_before =
      db->spill_engine()->GetStats().total_spilled_bytes_disk;
  ASSERT_TRUE(
      sess->Execute("ALTER TABLE t_spill ALTER COLUMN id TYPE BIGINT").ok());
  const SpillEngineStats stats_after = db->spill_engine()->GetStats();
  EXPECT_GT(stats_after.total_spilled_bytes_disk, disk_before);
  EXPECT_LT(stats_after.total_spilled_bytes_disk - disk_before,
            stats_after.total_spilled_bytes_raw);
  EXPECT_EQ(stats_after.active_stream_files, 0u);

  auto cnt = sess->Execute("SELECT count(*), min(id), max(id) FROM t_spill");
  ASSERT_TRUE(cnt.ok()) << cnt.status().message();
  EXPECT_EQ(cnt.value()[0].rows[0][0].ToPgText(), "500");
  EXPECT_EQ(cnt.value()[0].rows[0][1].ToPgText(), "1");
  EXPECT_EQ(cnt.value()[0].rows[0][2].ToPgText(), "500");
}

TEST(TempBlockManagerTest, ConcurrentPinReloadAndEvictRaceSafety) {
  TempDirGuard dir("rocksql_tbm_conc_pin_evict");
  SpillEngine mgr(dir.path().string());

  constexpr size_t kBlockSize = 64 * 1024;
  std::vector<uint8_t> payload(kBlockSize);
  for (size_t i = 0; i < kBlockSize; ++i) {
    payload[i] = static_cast<uint8_t>((i * 31u + 7u) & 0xFFu);
  }

  // Shared untracked block reloaded simultaneously by 4 threads across 25
  // eviction rounds: verifies zero UAF on live `PinnedBlockGuard::data()`,
  // exact `resident_blocks`/`resident_bytes` accounting, and zero leaked
  // `.spill` files when `EvictBlock` races concurrently.
  auto id_res =
      mgr.CreateBlock(payload, /*pool=*/nullptr, SpillCompressionCodec::LZ4);
  ASSERT_TRUE(id_res.ok()) << id_res.status().message();
  const SpillBlockId bid = id_res.value();

  // Also register a 0-byte tracked block to verify `EvictOldestUnpinnedForPool`
  // skips zero-byte entries rather than writing useless 9-byte files.
  RootMemoryPool mem_mgr(/*max_query_memory_bytes=*/256 * 1024);
  OperatorMemoryPool zero_pool(&mem_mgr, /*work_mem_bytes=*/64 * 1024,
                               /*is_spillable=*/true);
  auto zero_id_res =
      mgr.CreateBlock({}, &zero_pool, SpillCompressionCodec::LZ4);
  ASSERT_TRUE(zero_id_res.ok());
  const SpillBlockId zero_bid = zero_id_res.value();

  constexpr int kThreads = 4;
  constexpr int kRounds = 25;
  for (int round = 0; round < kRounds; ++round) {
    ASSERT_TRUE(mgr.EvictBlock(bid).ok());

    std::barrier start_gate(kThreads);
    std::atomic<bool> mismatch{false};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);

    for (int t = 0; t < kThreads; ++t) {
      workers.emplace_back([&]() {
        start_gate.arrive_and_wait();
        auto guard_res = mgr.PinBlock(bid);
        if (!guard_res.ok()) {
          mismatch.store(true, std::memory_order_relaxed);
          return;
        }
        auto guard = std::move(guard_res).value();
        if (guard.data().size() != payload.size() ||
            std::memcmp(guard.data().data(), payload.data(), payload.size()) !=
                0) {
          mismatch.store(true, std::memory_order_relaxed);
        }
      });
    }

    for (auto& w : workers) {
      w.join();
    }
    ASSERT_FALSE(mismatch.load());

    const SpillEngineStats st = mgr.GetStats();
    EXPECT_EQ(st.pinned_blocks, 0u);
    EXPECT_EQ(st.resident_blocks, 2u);
    EXPECT_EQ(st.resident_bytes, static_cast<uint64_t>(kBlockSize));
  }

  // Concurrent `EvictBlock` race on a fresh resident block must never leak
  // duplicate `.spill` files on disk.
  auto race_id_res = mgr.CreateBlock(payload, /*pool=*/nullptr,
                                     SpillCompressionCodec::ZSTD);
  ASSERT_TRUE(race_id_res.ok());
  const SpillBlockId race_bid = race_id_res.value();
  {
    std::barrier evict_gate(kThreads);
    std::vector<std::thread> evictors;
    evictors.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
      evictors.emplace_back([&]() {
        evict_gate.arrive_and_wait();
        (void)mgr.EvictBlock(race_bid);
      });
    }
    for (auto& w : evictors) {
      w.join();
    }
  }

  mgr.DestroyBlock(race_bid);
  mgr.DestroyBlock(bid);
  mgr.DestroyBlock(zero_bid);

  const SpillEngineStats final_st = mgr.GetStats();
  EXPECT_EQ(final_st.active_blocks, 0u);
  EXPECT_EQ(final_st.resident_blocks, 0u);
  EXPECT_EQ(final_st.resident_bytes, 0u);
  EXPECT_EQ(final_st.pinned_blocks, 0u);
  EXPECT_EQ(zero_pool.UsedBytes(), 0u);

  // Confirm zero orphaned `.spill` files remain in the spill directory.
  size_t remaining_files = 0;
  for (const auto& entry : fs::directory_iterator(dir.path())) {
    (void)entry;
    ++remaining_files;
  }
  EXPECT_EQ(remaining_files, 0u);
}

}  // namespace
}  // namespace rocksql
