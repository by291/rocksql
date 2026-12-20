#pragma once

// =============================================================================
// storage/kv_store.hpp — Thread-Safe Low-Latency Non-MVCC KV Engine
// =============================================================================
//
// Provides microsecond-grade, multi-namespace, TTL-aware key-value primitives
// directly over `RocksEngine`'s dedicated non-UDT `cf_kv` column family —
// completely bypassing SQL parsing, Catalog snapshots, MDL locks, MVCC UDT
// version chains, and relational execution pipelines.
//
// Concurrency & Linearizability Model:
//   - Point reads (`Get`, `MultiGet`, `Exists`, `TtlMs`) and prefix scans
//     (`PrefixScan`, `ForEachPrefix`, `NewPrefixScanCursor`) are 100% lock-free
//     inside `KvStore`, dispatching directly to RocksDB.
//   - Single-key mutations (`Put`, `Delete`, `IncrBy`, `CompareAndSwap`,
//     `Expire`) acquire one of 1,024 cache-line-aligned RMW stripe mutexes
//     indexed by `wyhash(encoded_key)`, guaranteeing strict per-key
//     linearizability across all writer types with ~15 ns uncontended cost.
//   - `MultiPut` acquires deduplicated stripe mutexes in ascending index order
//     (deadlock-free) and commits via one atomic `StorageWriteBatch`.
//   - `DeletePrefix` executes an O(1) RocksDB `DeleteRange` tombstone write.
//
// Layer Boundary Invariant:
//   - Zero `<rocksdb/...>` includes and zero upward dependencies (`txn/`,
//     `catalog/`, `function/`, `server/`).
// =============================================================================

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "storage/rocks_engine.hpp"

namespace rocksql {

// Conditional write mode for `KvStore::Put()`.
enum class KvPutCondition : uint8_t {
  NONE = 0,           // Unconditional upsert.
  IF_NOT_EXISTS = 1,  // NX: write only if key is absent or expired.
  IF_EXISTS = 2,      // XX: write only if key exists and is live.
};

// Tuning knobs for `KvStore::Put()`.
struct KvWriteOptions {
  // Relative TTL in milliseconds (`0` = persistent / no expiration; `< 0` -> 22023).
  int64_t ttl_ms = 0;
  KvPutCondition condition = KvPutCondition::NONE;
  // `std::nullopt` inherits `KvStore::Options::default_sync_wal`.
  std::optional<bool> sync_wal;
};

// Materialized entry returned by `KvStore::PrefixScan()`.
struct KvEntry {
  std::string key;
  std::string value;
  // Remaining TTL in milliseconds (`-1` = no expiration; `>= 0` = remaining ms).
  int64_t ttl_ms = -1;
};

// Pagination and projection options for `KvStore::PrefixScan()`.
struct KvScanOptions {
  // Maximum live entries to return (`0` = unbounded).
  uint64_t limit = 1000u;
  // Exclusive start cursor (`user_key > after_key`). Empty starts at `prefix`.
  std::string after_key;
  bool include_values = true;
};

// Construction options for `KvStore`.
struct KvStoreOptions {
  bool default_sync_wal = true;
  uint64_t max_key_bytes = 64ULL * 1024ULL;
  uint64_t max_value_bytes = 16ULL * 1024ULL * 1024ULL;
};

// Streaming prefix-scan cursor backed by a single RocksDB `cf_kv` iterator.
// Filters expired TTL entries lazily on the fly and avoids full-scan
// materialization when consumed by `rocksql_kv_scan` TVFs.
class KvPrefixScanCursor {
 public:
  KvPrefixScanCursor(std::unique_ptr<StorageIterator> iter,
                     std::string_view ns, std::string lower_bound,
                     int64_t now_unix_us,
                     std::atomic<uint64_t>* ttl_expired_counter,
                     std::string after_key);
  ~KvPrefixScanCursor() = default;

  KvPrefixScanCursor(const KvPrefixScanCursor&) = delete;
  KvPrefixScanCursor& operator=(const KvPrefixScanCursor&) = delete;
  KvPrefixScanCursor(KvPrefixScanCursor&&) noexcept = default;
  KvPrefixScanCursor& operator=(KvPrefixScanCursor&&) noexcept = default;

  // Advances to the next live entry. Returns `true` when populated (zero-copy
  // views valid until the next `Next()` call), `false` at EOF, or error status.
  [[nodiscard]] Result<bool> Next(std::string_view* key_out,
                                  std::string_view* value_out,
                                  int64_t* ttl_ms_out);

 private:
  std::unique_ptr<StorageIterator> iter_;
  std::string ns_;
  std::string lower_bound_;
  std::string after_key_;
  int64_t now_unix_us_ = 0;
  std::atomic<uint64_t>* ttl_expired_counter_ = nullptr;
  bool started_ = false;
  bool done_ = false;
};

// Thread-safe low-latency non-MVCC KV engine owned by `Database`.
class KvStore final {
 public:
  explicit KvStore(RocksEngine* engine, KvStoreOptions opts = {});
  ~KvStore() = default;

  KvStore(const KvStore&) = delete;
  KvStore& operator=(const KvStore&) = delete;
  KvStore(KvStore&&) = delete;
  KvStore& operator=(KvStore&&) = delete;

  // Point-reads `(ns, key)`. Returns `std::nullopt` when absent or expired.
  [[nodiscard]] Result<std::optional<std::string>> Get(
      std::string_view ns, std::string_view key) const;

  // Batched point-read via native `RocksDB::MultiGet`. Results are aligned 1:1
  // with `keys` (supporting duplicates and unsorted input).
  [[nodiscard]] Result<std::vector<std::optional<std::string>>> MultiGet(
      std::string_view ns, std::span<const std::string_view> keys) const;

  // Conditional/unconditional upsert with optional relative TTL (`ttl_ms`).
  // Returns `true` when written, `false` when skipped by `NX`/`XX` precondition.
  [[nodiscard]] Result<bool> Put(std::string_view ns, std::string_view key,
                                 std::string_view value,
                                 const KvWriteOptions& opts = {});

  // Atomic multi-key unconditional upsert committed in a single `WriteBatch`.
  // Returns the number of entries written.
  [[nodiscard]] Result<int64_t> MultiPut(
      std::string_view ns,
      std::span<const std::pair<std::string_view, std::string_view>> entries,
      int64_t ttl_ms = 0, std::optional<bool> sync_wal = std::nullopt);

  // Deletes a single key. Returns `true` iff a live key existed before delete.
  [[nodiscard]] Result<bool> Delete(
      std::string_view ns, std::string_view key,
      std::optional<bool> sync_wal = std::nullopt);

  // O(1) range delete covering all keys under `(ns, prefix)` via RocksDB
  // `DeleteRange`. Passing `prefix == ""` clears the entire namespace.
  [[nodiscard]] Status DeletePrefix(
      std::string_view ns, std::string_view prefix,
      std::optional<bool> sync_wal = std::nullopt);

  // Returns `true` iff `(ns, key)` exists and is not expired.
  [[nodiscard]] Result<bool> Exists(std::string_view ns,
                                    std::string_view key) const;

  // Returns remaining TTL in milliseconds:
  //   - `>= 0`: live key with expiration (rounded down, clamped to 0)
  //   - `-1`:   live key without expiration
  //   - `-2`:   absent or expired key (Redis `PTTL` convention)
  [[nodiscard]] Result<int64_t> TtlMs(std::string_view ns,
                                      std::string_view key) const;

  // Updates expiration on a live key (`ttl_ms == 0` clears expiration /
  // PERSIST; `ttl_ms > 0` sets a new relative deadline). Returns `true` iff
  // a live key was updated.
  [[nodiscard]] Result<bool> Expire(
      std::string_view ns, std::string_view key, int64_t ttl_ms,
      std::optional<bool> sync_wal = std::nullopt);

  // Atomic signed 64-bit integer increment over ASCII base-10 decimal payload.
  // Missing/expired key starts from `0` with no expiry; live key preserves its
  // existing expiration deadline.
  [[nodiscard]] Result<int64_t> IncrBy(
      std::string_view ns, std::string_view key, int64_t delta,
      std::optional<bool> sync_wal = std::nullopt);

  // Atomic Compare-And-Swap / Compare-And-Delete:
  //   - `expected == std::nullopt`: matches iff key is absent or expired.
  //   - `expected.has_value()`: matches iff key is live and payload == *expected.
  // On match, writes `new_value` (with `ttl_ms`) or deletes the key when
  // `new_value == std::nullopt`. Returns `true` on swap/delete, `false` on
  // precondition mismatch.
  [[nodiscard]] Result<bool> CompareAndSwap(
      std::string_view ns, std::string_view key,
      std::optional<std::string_view> expected,
      std::optional<std::string_view> new_value, int64_t ttl_ms = 0,
      std::optional<bool> sync_wal = std::nullopt);

  // Ordered lexicographical prefix scan skipping expired entries.
  [[nodiscard]] Result<std::vector<KvEntry>> PrefixScan(
      std::string_view ns, std::string_view prefix,
      const KvScanOptions& opts = {}) const;

  // Streaming prefix scan invoking `visitor(key, value, ttl_ms)` for each live
  // entry until EOF or `visitor` returns `false` / non-OK status.
  [[nodiscard]] Status ForEachPrefix(
      std::string_view ns, std::string_view prefix, std::string_view after_key,
      const std::function<Result<bool>(std::string_view key,
                                       std::string_view value,
                                       int64_t ttl_ms)>& visitor) const;

  // Opens a streaming cursor for incremental chunked scans (used by SQL TVFs).
  [[nodiscard]] Result<std::unique_ptr<KvPrefixScanCursor>> NewPrefixScanCursor(
      std::string_view ns, std::string_view prefix,
      std::string_view after_key = "") const;

  // Runs manual bottommost `cf_kv` compaction to physically reclaim expired TTL
  // keys and `DeleteRange` tombstones.
  [[nodiscard]] Status Compact(std::atomic<bool>* canceled = nullptr);

  // Default instance WAL sync setting (inherited when per-call `sync_wal` is
  // `std::nullopt`).
  [[nodiscard]] bool default_sync_wal() const noexcept {
    return opts_.default_sync_wal;
  }

  // Increments the `direct_plan_hits` counter when PG queries execute through
  // zero-txn / zero-pipeline `KvDirectPlan`.
  void RecordDirectPlanHit() noexcept {
    direct_plan_hits_.fetch_add(1u, std::memory_order_relaxed);
  }

  // O(1) telemetry snapshot powering `pg_catalog.rocksql_kv_stats`.
  [[nodiscard]] KvTelemetrySnapshot SnapshotStats() const;

 private:
  static constexpr size_t kNumRmwStripes = 1024u;

  struct alignas(64) StripeLock {
    std::mutex mu;
  };

  [[nodiscard]] Status ValidateNamespace(std::string_view ns) const;
  [[nodiscard]] Status ValidateKey(std::string_view key) const;
  [[nodiscard]] Status ValidateValue(std::string_view value) const;
  [[nodiscard]] Result<int64_t> ComputeExpireAtUs(int64_t ttl_ms,
                                                  int64_t now_us) const;
  [[nodiscard]] size_t StripeIndex(std::string_view encoded_key) const noexcept;
  [[nodiscard]] bool EffectiveSyncWal(
      std::optional<bool> override_sync) const noexcept {
    return override_sync.value_or(opts_.default_sync_wal);
  }

  RocksEngine* engine_ = nullptr;
  KvStoreOptions opts_;

  // 1,024 cache-line-padded stripe mutexes for strict single-key write
  // linearizability with minimal cross-core contention.
  mutable std::array<StripeLock, kNumRmwStripes> stripes_;

  // Lock-free operational counters (exposed via `pg_catalog.rocksql_kv_stats`).
  mutable std::atomic<uint64_t> gets_{0};
  mutable std::atomic<uint64_t> get_hits_{0};
  mutable std::atomic<uint64_t> get_misses_{0};
  mutable std::atomic<uint64_t> puts_{0};
  mutable std::atomic<uint64_t> deletes_{0};
  mutable std::atomic<uint64_t> prefix_deletes_{0};
  mutable std::atomic<uint64_t> incrs_{0};
  mutable std::atomic<uint64_t> cas_successes_{0};
  mutable std::atomic<uint64_t> cas_failures_{0};
  mutable std::atomic<uint64_t> scans_{0};
  mutable std::atomic<uint64_t> ttl_expired_reads_{0};
  mutable std::atomic<uint64_t> direct_plan_hits_{0};
};

}  // namespace rocksql
