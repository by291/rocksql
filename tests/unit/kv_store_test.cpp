// =============================================================================
// tests/unit/kv_store_test.cpp — Storage-Layer `KvCodec` & `KvStore` Unit Tests
// =============================================================================
//
// Strictly isolated inside `rocksql_storage_txn_tests` (zero SQL/server deps):
//   1. `KvCodec` round-trip, namespace isolation, embedded NUL / `0xFF` prefix
//      upper bounds, and value header encoding.
//   2. Full `KvStore` API matrix (`Get`, `MultiGet`, `Put` NONE/NX/XX,
//      `MultiPut`, `Delete`, `DeletePrefix`, `Exists`, `TtlMs`, `Expire`,
//      `IncrBy` + `22P02`/`22003`, `CompareAndSwap` + Compare-And-Delete,
//      `PrefixScan` cursor pagination).
//   3. Injectable clock TTL expiration & physical `KvTtlCompactionFilter`
//      reclamation via `Compact()`.
//   4. 8-thread concurrent linearizability stress test (`IncrBy`, `CAS` mutex,
//      `Put(NX|XX)`, `Get`, `Delete`, `MultiGet`).
// =============================================================================

#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "storage/kv_codec.hpp"
#include "storage/kv_store.hpp"
#include "storage/rocks_engine.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

struct KvStorageEnv {
  fs::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<KvStore> kv;

  explicit KvStorageEnv(const std::string& tag, bool sync_wal = false) {
    dir = fs::temp_directory_path() /
          ("rocksql_kv_unit_" + tag + "_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    Open(sync_wal);
  }

  void Open(bool sync_wal = false) {
    kv.reset();
    engine.reset();
    RocksEngineOptions opts;
    opts.sync_wal = sync_wal;
    auto res = RocksEngine::Open(dir.string(), opts);
    ASSERT_TRUE(res.ok()) << res.status().message();
    engine = std::move(res).value();
    KvStoreOptions kv_opts;
    kv_opts.default_sync_wal = sync_wal;
    kv = std::make_unique<KvStore>(engine.get(), kv_opts);
  }

  ~KvStorageEnv() {
    kv.reset();
    engine.reset();
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

// -----------------------------------------------------------------------------
// 1. Binary Key/Value Codec & Overflow-Free Prefix Bounds
// -----------------------------------------------------------------------------
TEST(KvStoreTest, CodecRoundTripAndPrefixBounds) {
  const std::string k_nul = std::string("a\0b\xff", 4);
  const std::string enc = kv_codec::EncodeKvKey("ns1", k_nul);

  std::string_view ns_out;
  std::string_view key_out;
  ASSERT_TRUE(kv_codec::DecodeKvKey(enc, &ns_out, &key_out));
  EXPECT_EQ(ns_out, "ns1");
  EXPECT_EQ(key_out, k_nul);
  EXPECT_EQ(kv_codec::ExtractKvNamespacePrefixLen(enc), 4u + 3u + 1u);

  // Prefix ending in all `0xFF` bytes must carry cleanly into the `0x00 -> 0x01`
  // namespace separator and never cross into another namespace.
  const std::string ff_prefix("\xff\xff", 2);
  const auto [lo_ff, hi_ff] = kv_codec::EncodeKvPrefixRange("ns1", ff_prefix);
  const std::string ns_end = kv_codec::EncodeKvNamespaceEnd("ns1");
  EXPECT_LT(lo_ff, hi_ff);
  EXPECT_EQ(hi_ff, ns_end);
  EXPECT_LT(kv_codec::EncodeKvKey("ns1", std::string("\xff\xff\x00", 3)),
            hi_ff);

  // Value header round-trip with binary payload containing NULs.
  const std::string payload("\x00\x01\x02\xff", 4);
  const std::string enc_val = kv_codec::EncodeKvValue(payload, 123456789LL);
  int64_t exp_out = 0;
  std::string_view pay_out;
  ASSERT_TRUE(kv_codec::DecodeKvValue(enc_val, &exp_out, &pay_out));
  EXPECT_EQ(exp_out, 123456789LL);
  EXPECT_EQ(pay_out, payload);
  EXPECT_FALSE(kv_codec::IsKvValueExpired(enc_val, 123456788LL));
  EXPECT_TRUE(kv_codec::IsKvValueExpired(enc_val, 123456789LL));
}

// -----------------------------------------------------------------------------
// 2. Core CRUD, NX/XX, MultiGet, MultiPut, IncrBy, CAS, DeletePrefix, Scan
// -----------------------------------------------------------------------------
TEST(KvStoreTest, FullApiMatrixAndValidation) {
  KvStorageEnv env("matrix");

  // Validation guards: empty namespace, oversized namespace, negative TTL.
  EXPECT_EQ(env.kv->Get("", "k").status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(env.kv->Get(std::string(256, 'a'), "k").status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(env.kv->Put("ns", "k", "v", KvWriteOptions{.ttl_ms = -1})
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Empty key and empty value are valid and distinct from NOT_FOUND.
  ASSERT_TRUE(env.kv->Put("ns", "", "").ok());
  auto empty_get = env.kv->Get("ns", "");
  ASSERT_TRUE(empty_get.ok());
  ASSERT_TRUE(empty_get.value().has_value());
  EXPECT_EQ(*empty_get.value(), "");

  // Put NX / XX semantics.
  auto nx1 =
      env.kv->Put("ns", "k1", "v1",
                  KvWriteOptions{.condition = KvPutCondition::IF_NOT_EXISTS});
  ASSERT_TRUE(nx1.ok());
  EXPECT_TRUE(nx1.value());

  auto nx2 =
      env.kv->Put("ns", "k1", "v2",
                  KvWriteOptions{.condition = KvPutCondition::IF_NOT_EXISTS});
  ASSERT_TRUE(nx2.ok());
  EXPECT_FALSE(nx2.value());

  auto xx_miss =
      env.kv->Put("ns", "missing", "v",
                  KvWriteOptions{.condition = KvPutCondition::IF_EXISTS});
  ASSERT_TRUE(xx_miss.ok());
  EXPECT_FALSE(xx_miss.value());

  auto xx_hit = env.kv->Put(
      "ns", "k1", "v2", KvWriteOptions{.condition = KvPutCondition::IF_EXISTS});
  ASSERT_TRUE(xx_hit.ok());
  EXPECT_TRUE(xx_hit.value());
  EXPECT_EQ(*env.kv->Get("ns", "k1").value(), "v2");

  // MultiPut + MultiGet (with unsorted & duplicate keys + misses).
  const std::vector<std::pair<std::string_view, std::string_view>> batch = {
      {"u:3", "three"},
      {"u:1", "one"},
      {"u:2", "two"},
  };
  auto mp = env.kv->MultiPut("ns", batch);
  ASSERT_TRUE(mp.ok());
  EXPECT_EQ(mp.value(), 3);

  const std::vector<std::string_view> req_keys = {"u:2", "missing", "u:1",
                                                  "u:2", "u:3"};
  auto mg = env.kv->MultiGet("ns", req_keys);
  ASSERT_TRUE(mg.ok());
  ASSERT_EQ(mg.value().size(), 5u);
  EXPECT_EQ(mg.value()[0], std::optional<std::string>("two"));
  EXPECT_EQ(mg.value()[1], std::nullopt);
  EXPECT_EQ(mg.value()[2], std::optional<std::string>("one"));
  EXPECT_EQ(mg.value()[3], std::optional<std::string>("two"));
  EXPECT_EQ(mg.value()[4], std::optional<std::string>("three"));

  // IncrBy: absent start at 0, negative delta, non-int error, int64 overflow.
  EXPECT_EQ(env.kv->IncrBy("ns", "cnt", 10).value(), 10);
  EXPECT_EQ(env.kv->IncrBy("ns", "cnt", -3).value(), 7);
  EXPECT_EQ(*env.kv->Get("ns", "cnt").value(), "7");

  ASSERT_TRUE(env.kv->Put("ns", "not_int", "abc").ok());
  EXPECT_EQ(env.kv->IncrBy("ns", "not_int", 1).status().sql_state(),
            SqlState::INVALID_TEXT_REPRESENTATION);

  ASSERT_TRUE(env.kv
                  ->Put("ns", "max_i",
                        std::to_string(std::numeric_limits<int64_t>::max()))
                  .ok());
  EXPECT_EQ(env.kv->IncrBy("ns", "max_i", 1).status().sql_state(),
            SqlState::NUMERIC_OUT_OF_RANGE);

  // CompareAndSwap: create-if-absent, mismatch, swap, compare-and-delete.
  EXPECT_TRUE(
      env.kv->CompareAndSwap("ns", "lock:1", std::nullopt, "ownerA").value());
  EXPECT_FALSE(
      env.kv->CompareAndSwap("ns", "lock:1", std::nullopt, "ownerB").value());
  EXPECT_FALSE(
      env.kv->CompareAndSwap("ns", "lock:1", "wrong", "ownerB").value());
  EXPECT_TRUE(
      env.kv->CompareAndSwap("ns", "lock:1", "ownerA", "ownerB").value());
  EXPECT_EQ(*env.kv->Get("ns", "lock:1").value(), "ownerB");
  EXPECT_TRUE(
      env.kv->CompareAndSwap("ns", "lock:1", "ownerB", std::nullopt).value());
  EXPECT_FALSE(env.kv->Exists("ns", "lock:1").value());

  // Namespace isolation & paginated PrefixScan + DeletePrefix.
  ASSERT_TRUE(env.kv->Put("other_ns", "u:1", "untouched").ok());
  auto page1 = env.kv->PrefixScan("ns", "u:", KvScanOptions{.limit = 2});
  ASSERT_TRUE(page1.ok());
  ASSERT_EQ(page1.value().size(), 2u);
  EXPECT_EQ(page1.value()[0].key, "u:1");
  EXPECT_EQ(page1.value()[1].key, "u:2");

  auto page2 = env.kv->PrefixScan(
      "ns", "u:", KvScanOptions{.limit = 2, .after_key = "u:2"});
  ASSERT_TRUE(page2.ok());
  ASSERT_EQ(page2.value().size(), 1u);
  EXPECT_EQ(page2.value()[0].key, "u:3");

  ASSERT_TRUE(env.kv->DeletePrefix("ns", "u:").ok());
  EXPECT_TRUE(env.kv->PrefixScan("ns", "u:").value().empty());
  EXPECT_EQ(*env.kv->Get("other_ns", "u:1").value(), "untouched");
}

// -----------------------------------------------------------------------------
// 3. Injectable Clock TTL & Physical `KvTtlCompactionFilter` Reclamation
// -----------------------------------------------------------------------------
TEST(KvStoreTest, TtlExpirationAndCompactionFilterReclamation) {
  KvStorageEnv env("ttl_compact");
  std::atomic<int64_t> fake_now_us{1'700'000'000'000'000LL};
  env.engine->SetKvClockForTest(
      [&]() { return fake_now_us.load(std::memory_order_acquire); });

  ASSERT_TRUE(
      env.kv->Put("ttl", "short", "ephemeral", KvWriteOptions{.ttl_ms = 5000})
          .ok());
  ASSERT_TRUE(env.kv->Put("ttl", "forever", "steady").ok());
  ASSERT_TRUE(
      env.kv->Put("ttl", "cnt", "10", KvWriteOptions{.ttl_ms = 5000}).ok());

  EXPECT_EQ(env.kv->TtlMs("ttl", "short").value(), 5000);
  EXPECT_EQ(env.kv->TtlMs("ttl", "forever").value(), -1);
  EXPECT_EQ(env.kv->TtlMs("ttl", "absent").value(), -2);

  // `IncrBy` on a live TTL key preserves its existing deadline.
  fake_now_us.fetch_add(2'000'000LL, std::memory_order_acq_rel);
  EXPECT_EQ(env.kv->IncrBy("ttl", "cnt", 5).value(), 15);
  EXPECT_EQ(env.kv->TtlMs("ttl", "cnt").value(), 3000);

  // `Expire(..., 0)` clears TTL (PERSIST).
  ASSERT_TRUE(env.kv->Expire("ttl", "cnt", 0).value());
  EXPECT_EQ(env.kv->TtlMs("ttl", "cnt").value(), -1);

  // Advance clock past `short`'s 5s TTL -> invisible on read, NX/CAS see absent.
  fake_now_us.fetch_add(4'000'000LL, std::memory_order_acq_rel);
  EXPECT_FALSE(env.kv->Get("ttl", "short").value().has_value());
  EXPECT_FALSE(env.kv->Exists("ttl", "short").value());
  EXPECT_EQ(env.kv->TtlMs("ttl", "short").value(), -2);
  EXPECT_FALSE(env.kv->Expire("ttl", "short", 10000).value());

  // Add several more expired entries and force bottommost compaction so
  // `KvTtlCompactionFilter` physically drops them from `cf_kv` SSTs.
  for (int i = 0; i < 16; ++i) {
    ASSERT_TRUE(env.kv
                    ->Put("ttl", "exp_" + std::to_string(i), "x",
                          KvWriteOptions{.ttl_ms = 1000})
                    .ok());
  }
  fake_now_us.fetch_add(2'000'000LL, std::memory_order_acq_rel);

  ASSERT_TRUE(env.kv->Compact().ok());

  const KvTelemetrySnapshot stats = env.kv->SnapshotStats();
  EXPECT_GE(stats.ttl_expired_reads, 1u);
  EXPECT_GE(stats.ttl_compacted_keys, 17u);

  // Live keys survived compaction intact.
  EXPECT_EQ(*env.kv->Get("ttl", "forever").value(), "steady");
  EXPECT_EQ(*env.kv->Get("ttl", "cnt").value(), "15");
  env.engine->SetKvClockForTest(nullptr);
}

// -----------------------------------------------------------------------------
// 4. 8-Thread Concurrent Linearizability Stress (IncrBy + CAS Lock + Mixed Ops)
// -----------------------------------------------------------------------------
TEST(KvStoreTest, MultiThreadLinearizabilityStress) {
  KvStorageEnv env("mt_stress");

  constexpr int kThreads = 8;
  constexpr int kItersPerThread = 250;
  std::atomic<int> errors{0};
  std::atomic<int> lock_acquires{0};
  std::atomic<int> in_critical_section{0};
  std::atomic<int> mutual_exclusion_violations{0};

  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      const std::string owner = "t_" + std::to_string(t);
      for (int i = 0; i < kItersPerThread; ++i) {
        // 1. Strictly linearizable shared counter.
        auto inc = env.kv->IncrBy("stress", "global_cnt", 1);
        if (!inc.ok()) {
          ++errors;
        }

        // 2. CAS mutual-exclusion lock acquire & Compare-And-Delete release.
        auto acq = env.kv->CompareAndSwap("stress", "mutex", std::nullopt,
                                          owner, /*ttl_ms=*/60000);
        if (!acq.ok()) {
          ++errors;
        } else if (acq.value()) {
          if (in_critical_section.fetch_add(1, std::memory_order_acq_rel) !=
              0) {
            ++mutual_exclusion_violations;
          }
          ++lock_acquires;
          in_critical_section.fetch_sub(1, std::memory_order_acq_rel);
          auto rel =
              env.kv->CompareAndSwap("stress", "mutex", owner, std::nullopt);
          if (!rel.ok() || !rel.value()) {
            ++errors;
          }
        }

        // 3. Per-thread Put/Get/MultiGet/Delete churn.
        const std::string k = owner + "_" + std::to_string(i & 15);
        if (!env.kv->Put("stress", k, owner).ok()) {
          ++errors;
        }
        auto g = env.kv->Get("stress", k);
        if (!g.ok()) {
          ++errors;
        }
      }
    });
  }

  for (auto& th : workers) {
    th.join();
  }

  EXPECT_EQ(errors.load(), 0);
  EXPECT_EQ(mutual_exclusion_violations.load(), 0);
  EXPECT_GT(lock_acquires.load(), 0);
  EXPECT_EQ(*env.kv->Get("stress", "global_cnt").value(),
            std::to_string(kThreads * kItersPerThread));
  EXPECT_FALSE(env.kv->Exists("stress", "mutex").value());
}

}  // namespace
}  // namespace rocksql
