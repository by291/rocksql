// =============================================================================
// txn/mvcc_gc.cpp — MVCC Version & Tombstone Garbage Collector Implementation
// =============================================================================

#include "txn/mvcc_gc.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

#include <rocksdb/slice.h>

#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"

namespace rocksql {
namespace {

// Per-compaction-job MVCC garbage collection filter installed on `cf_data`.
//
// Invariants:
//   1. `RocksEngine::Open` and `CompactRange` enforce `max_subcompactions = 1`,
//      so RocksDB feeds every entry of a `logical_key` sequentially into one
//      single-threaded `MvccCompactionFilter` instance, sorted newest-first
//      (`~commit_ts` big-endian ascending).
//   2. `safe_gc_ts_` is snapshotted once at job creation so visibility remains
//      uniform across the entire SST scan.
//   3. Zombie-resurrection guard: a top tombstone at `commit_ts <= safe_gc_ts_`
//      is dropped (`kRemove`) ONLY when `is_full_compaction_ == true`. In a
//      partial compaction (`!is_full_compaction_`), an older live version may
//      still reside in a lower, untouched SST; retaining the top tombstone
//      prevents readers from falling through to that older version, while
//      still allowing strictly older shadowed versions in this job to drop.
class MvccCompactionFilter final : public rocksdb::CompactionFilter {
 public:
  MvccCompactionFilter(std::shared_ptr<GcState> state, uint64_t safe_gc_ts,
                       bool is_full_compaction,
                       bool is_manual_compaction) noexcept
      : state_(std::move(state)),
        safe_gc_ts_(safe_gc_ts),
        is_full_compaction_(is_full_compaction),
        is_manual_compaction_(is_manual_compaction) {}

  ~MvccCompactionFilter() override {
    if (!state_) {
      return;
    }

    // Publish accumulated job counters once at destruction instead of doing
    // cross-thread atomic RMWs per KV in `FilterV2`. `acq_rel` pairs with
    // callers reading `total_*` / `manual_*` via `acquire` and preserves
    // sequential consistency of deltas across back-to-back compactions.
    state_->total_keys_scanned.fetch_add(keys_scanned_,
                                         std::memory_order_acq_rel);
    state_->total_versions_deleted.fetch_add(versions_deleted_,
                                             std::memory_order_acq_rel);
    state_->total_tombstones_deleted.fetch_add(tombstones_deleted_,
                                               std::memory_order_acq_rel);
    state_->total_compactions.fetch_add(1, std::memory_order_acq_rel);

    if (is_manual_compaction_) {
      state_->manual_keys_scanned.fetch_add(keys_scanned_,
                                            std::memory_order_acq_rel);
      state_->manual_versions_deleted.fetch_add(versions_deleted_,
                                                std::memory_order_acq_rel);
      state_->manual_tombstones_deleted.fetch_add(tombstones_deleted_,
                                                  std::memory_order_acq_rel);
      if (is_full_compaction_) {
        state_->manual_full_compactions.fetch_add(1, std::memory_order_acq_rel);
      }
    }
  }

  const char* Name() const override { return "rocksql.MvccCompactionFilter"; }

  Decision FilterV2(int /*level*/, const rocksdb::Slice& key,
                    ValueType value_type, const rocksdb::Slice& existing_value,
                    std::string* /*new_value*/,
                    std::string* /*skip_until*/) const override {
    // RocksDB is not exception-safe: no C++ exception (such as `std::bad_alloc`
    // while resizing `current_logical_key_`) may escape `FilterV2`.
    try {
      if (value_type != ValueType::kValue) {
        return Decision::kKeep;
      }

      const std::string_view raw_key(key.data(), key.size());
      std::string_view logical_key;
      uint64_t commit_ts = 0;
      if (!KeyCodec::DecodeMvccKey(raw_key, &logical_key, &commit_ts)) {
        // Malformed key (< 8 bytes): reset tracking state so subsequent valid
        // entries cannot inherit stale visibility flags, and keep defensively.
        has_current_key_ = false;
        saw_visible_at_safe_ts_ = false;
        return Decision::kKeep;
      }

      if (!has_current_key_ || logical_key != current_logical_key_) {
        current_logical_key_.assign(logical_key.data(), logical_key.size());
        has_current_key_ = true;
        saw_visible_at_safe_ts_ = false;
        ++keys_scanned_;
      }

      // Case 1: Committed strictly after `safe_gc_ts_`. Active or future
      // snapshots may read this exact version, so retain unconditionally.
      // (When `safe_gc_ts_ == 0`, every committed entry has `commit_ts >= 1`
      // and is naturally retained.)
      if (commit_ts > safe_gc_ts_) {
        return Decision::kKeep;
      }

      const std::string_view val_view(existing_value.data(),
                                      existing_value.size());
      const bool is_tombstone = RowCodec::IsTombstone(val_view);

      // Case 2: First (newest) version with `commit_ts <= safe_gc_ts_`.
      if (!saw_visible_at_safe_ts_) {
        saw_visible_at_safe_ts_ = true;

        if (!is_tombstone) {
          // Live baseline visible to readers at `safe_gc_ts_` (and up to the
          // next newer version above `safe_gc_ts_`): must be kept.
          return Decision::kKeep;
        }

        if (is_full_compaction_) {
          // Safe to drop the top tombstone: `is_full_compaction_ == true`
          // guarantees every SST in `cf_data` participates in this job, so no
          // older live version can remain hidden in a lower SST.
          ++versions_deleted_;
          ++tombstones_deleted_;
          return Decision::kRemove;
        }

        // Partial compaction (`!is_full_compaction_`): keep the top tombstone
        // so an older live version sitting in a lower untouched SST cannot
        // resurrect ("zombie resurrection").
        return Decision::kKeep;
      }

      // Case 3: Strictly older version (`saw_visible_at_safe_ts_ == true`).
      // Shadowed by the newer baseline/tombstone above for every active and
      // future snapshot (`read_ts >= safe_gc_ts_`), so safe to drop at any
      // compaction level.
      if (is_tombstone) {
        ++tombstones_deleted_;
      }
      ++versions_deleted_;
      return Decision::kRemove;
    } catch (...) {
      has_current_key_ = false;
      saw_visible_at_safe_ts_ = false;
      return Decision::kKeep;
    }
  }

 private:
  std::shared_ptr<GcState> state_;
  const uint64_t safe_gc_ts_;
  const bool is_full_compaction_;
  const bool is_manual_compaction_;

  // `FilterV2` is `const` in RocksDB's API, while each factory-created filter
  // belongs exclusively to a single compaction thread for one job.
  mutable std::string current_logical_key_;
  mutable bool has_current_key_ = false;
  mutable bool saw_visible_at_safe_ts_ = false;
  mutable uint64_t keys_scanned_ = 0;
  mutable uint64_t versions_deleted_ = 0;
  mutable uint64_t tombstones_deleted_ = 0;
};

class MvccCompactionFilterFactory final
    : public rocksdb::CompactionFilterFactory {
 public:
  explicit MvccCompactionFilterFactory(std::shared_ptr<GcState> state) noexcept
      : state_(std::move(state)) {}

  const char* Name() const override {
    return "rocksql.MvccCompactionFilterFactory";
  }

  bool ShouldFilterTableFileCreation(
      rocksdb::TableFileCreationReason reason) const override {
    // Only filter during compactions (`kCompaction`), never on MemTable
    // `kFlush`, keeping flushes non-blocking and letting full `CompactRange`
    // jobs observe complete contiguous logical-key runs.
    return reason == rocksdb::TableFileCreationReason::kCompaction;
  }

  std::unique_ptr<rocksdb::CompactionFilter> CreateCompactionFilter(
      const rocksdb::CompactionFilter::Context& context) override {
    // RocksDB is not exception-safe: catch allocation failures defensively and
    // return nullptr (no filtering for this job) rather than unwinding.
    try {
      const uint64_t safe_gc_ts =
          state_ ? state_->EffectiveSafeGcTs(context.is_manual_compaction) : 0;
      return std::make_unique<MvccCompactionFilter>(
          state_, safe_gc_ts, context.is_full_compaction,
          context.is_manual_compaction);
    } catch (...) {
      return nullptr;
    }
  }

 private:
  std::shared_ptr<GcState> state_;
};

// Restores `GcState::override_safe_gc_ts` to `kNoOverride` unconditionally on
// scope exit so failed or early-returning manual compactions never leak an
// override watermark to subsequent manual sweeps.
class ScopedOverrideGuard {
 public:
  ScopedOverrideGuard(GcState* state, uint64_t safe_gc_ts) noexcept
      : state_(state) {
    // Release store pairs with `acquire` in `GcState::EffectiveSafeGcTs()`.
    state_->override_safe_gc_ts.store(safe_gc_ts, std::memory_order_release);
  }

  ~ScopedOverrideGuard() {
    state_->override_safe_gc_ts.store(GcState::kNoOverride,
                                      std::memory_order_release);
  }

  ScopedOverrideGuard(const ScopedOverrideGuard&) = delete;
  ScopedOverrideGuard& operator=(const ScopedOverrideGuard&) = delete;
  ScopedOverrideGuard(ScopedOverrideGuard&&) = delete;
  ScopedOverrideGuard& operator=(ScopedOverrideGuard&&) = delete;

 private:
  GcState* state_;
};

}  // namespace

std::shared_ptr<rocksdb::CompactionFilterFactory>
CreateMvccCompactionFilterFactory(std::shared_ptr<GcState> state) {
  return std::make_shared<MvccCompactionFilterFactory>(std::move(state));
}

Result<GcStats> MvccGc::RunOnce(RocksEngine* engine, uint64_t safe_gc_ts,
                                bool sync_wal, std::atomic<bool>* canceled) {
  if (engine == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "MvccGc::RunOnce called with null RocksEngine");
  }

  std::shared_ptr<GcState> state = engine->gc_state();
  if (!state) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "MvccGc::RunOnce called with null GcState");
  }

  // Compaction outputs immutable SSTs and commits MANIFEST changes atomically
  // without issuing WAL writes; keep `sync_wal` in the signature solely for
  // API backward compatibility.
  (void)sync_wal;

  // Serialize explicit manual compaction sweeps so `override_safe_gc_ts` and
  // manual-compaction counter deltas never interleave across concurrent calls.
  std::lock_guard<std::mutex> lock(state->compact_mu);

  // Scope the explicit watermark solely to this manual compaction; background
  // compactions always ignore `override_safe_gc_ts` and read `live_safe_gc_ts`.
  ScopedOverrideGuard override_guard(state.get(), safe_gc_ts);

  // Snapshot cumulative manual counters before `CompactData()` (`acquire` pairs
  // with `acq_rel` updates in `~MvccCompactionFilter()`).
  const uint64_t before_keys =
      state->manual_keys_scanned.load(std::memory_order_acquire);
  const uint64_t before_versions =
      state->manual_versions_deleted.load(std::memory_order_acquire);
  const uint64_t before_tombstones =
      state->manual_tombstones_deleted.load(std::memory_order_acquire);

  Status compact_status = engine->CompactData(canceled);
  if (!compact_status.ok()) {
    return compact_status;
  }

  const uint64_t after_keys =
      state->manual_keys_scanned.load(std::memory_order_acquire);
  const uint64_t after_versions =
      state->manual_versions_deleted.load(std::memory_order_acquire);
  const uint64_t after_tombstones =
      state->manual_tombstones_deleted.load(std::memory_order_acquire);

  GcStats stats{};
  stats.keys_scanned = after_keys - before_keys;
  stats.versions_deleted = after_versions - before_versions;
  stats.tombstones_deleted = after_tombstones - before_tombstones;
  stats.safe_gc_ts = safe_gc_ts;
  return stats;
}

}  // namespace rocksql
