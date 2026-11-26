// =============================================================================
// txn/mvcc_gc.cpp — MVCC Version & Tombstone Garbage Collector Implementation
// =============================================================================

#include "txn/mvcc_gc.hpp"

#include <cstddef>
#include <string>
#include <string_view>

#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>
#include <rocksdb/write_batch.h>

#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"

namespace rocksql {
namespace {

// Flush accumulated deletes periodically so large `cf_data` GC sweeps keep
// WriteBatch memory bounded instead of buffering millions of keys at once.
constexpr size_t kDeleteBatchFlushLimit = 1024;

}  // namespace

Result<GcStats> MvccGc::RunOnce(RocksEngine* engine, uint64_t safe_gc_ts,
                                bool sync_wal) {
  if (engine == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "MvccGc::RunOnce called with null RocksEngine");
  }

  GcStats stats{};
  stats.safe_gc_ts = safe_gc_ts;

  // Avoid polluting the RocksDB block cache during full-keyspace background
  // sweeps while still reading the current point-in-time iterator snapshot.
  rocksdb::ReadOptions read_opts;
  read_opts.fill_cache = false;

  auto iter = engine->NewDataIterator(read_opts);
  if (!iter) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "MvccGc::RunOnce failed to allocate RocksDB iterator");
  }

  std::string current_logical_key;
  bool has_current_key = false;
  bool saw_visible_at_safe_ts = false;

  rocksdb::WriteBatch batch;
  size_t batch_deletes = 0;

  // ---------------------------------------------------------------------------
  // Per-Logical-Key MVCC GC State Machine:
  //
  // Within each contiguous run of `logical_key`, `cf_data` yields MVCC versions
  // newest-first (`commit_ts` descending):
  //
  //   1. `commit_ts > safe_gc_ts`:
  //        Committed after the oldest active snapshot. Keep unconditionally;
  //        newer or future transactions may require this exact version.
  //        (Edge case: when `safe_gc_ts == 0`, every committed write has
  //        `commit_ts >= 1 > 0`, so naturally 0 versions are ever deleted.)
  //
  //   2. First version with `commit_ts <= safe_gc_ts`
  //      (`!saw_visible_at_safe_ts`):
  //        Set `saw_visible_at_safe_ts = true`. This version is the baseline
  //        visible to any reader at `read_ts == safe_gc_ts` (and up to the next
  //        newer version above `safe_gc_ts`).
  //          - If live (table row or index entry tag `0x01`): keep it.
  //          - If tombstone (`0x00`): DELETE IT TOO!
  //
  //        Tombstone Reclamation Safety Proof:
  //          Every active transaction has `read_ts >= safe_gc_ts`, and every
  //          future transaction will receive `read_ts >= global_ts_ >=
  //          safe_gc_ts`. Because `commit_ts <= safe_gc_ts`, NO active or
  //          future reader has `read_ts < commit_ts`, so no reader can ever
  //          skip past this tombstone to an older version. Any reader whose
  //          snapshot satisfies `safe_gc_ts <= read_ts < next_newer_commit_ts`
  //          would observe this tombstone as `std::nullopt`. Deleting both this
  //          tombstone and all strictly older versions leaves zero versions
  //          `<= safe_gc_ts`, so those readers still observe `std::nullopt` —
  //          identical logical semantics with zero storage bloat.
  //
  //   3. Subsequent versions of the same `logical_key`
  //      (`saw_visible_at_safe_ts == true`):
  //        Strictly older than the newest version at `<= safe_gc_ts`, so they
  //        are shadowed for every active and future snapshot (`read_ts >=
  //        safe_gc_ts`). Always delete, and also increment `tombstones_deleted`
  //        whenever that older version is itself a tombstone.
  // ---------------------------------------------------------------------------
  for (iter->SeekToFirst(); iter->Valid(); iter->Next()) {
    const rocksdb::Slice raw_slice = iter->key();
    const std::string_view raw_key(raw_slice.data(), raw_slice.size());

    std::string_view logical_key;
    uint64_t commit_ts = 0;
    if (!KeyCodec::DecodeMvccKey(raw_key, &logical_key, &commit_ts)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "MvccGc::RunOnce encountered malformed MVCC key shorter than 8 bytes");
    }

    if (!has_current_key || logical_key != current_logical_key) {
      current_logical_key.assign(logical_key.data(), logical_key.size());
      has_current_key = true;
      saw_visible_at_safe_ts = false;
      ++stats.keys_scanned;
    }

    if (commit_ts > safe_gc_ts) {
      continue;
    }

    const rocksdb::Slice val_slice = iter->value();
    const std::string_view val_view(val_slice.data(), val_slice.size());
    const bool is_tombstone = RowCodec::IsTombstone(val_view);

    if (!saw_visible_at_safe_ts) {
      saw_visible_at_safe_ts = true;
      if (!is_tombstone) {
        // Live baseline version visible at `safe_gc_ts`: must be retained.
        continue;
      }
      // Newest version <= safe_gc_ts is a tombstone: reclaim it immediately.
      ++stats.tombstones_deleted;
    } else if (is_tombstone) {
      // Strictly older obsolete version that also happens to be a tombstone.
      ++stats.tombstones_deleted;
    }

    batch.Delete(engine->cf_data(), raw_slice);
    ++stats.versions_deleted;
    ++batch_deletes;

    if (batch_deletes >= kDeleteBatchFlushLimit) {
      Status flush_status = engine->WriteBatch(&batch, sync_wal);
      if (!flush_status.ok()) {
        return flush_status;
      }
      batch.Clear();
      batch_deletes = 0;
    }
  }

  // Verify the RocksDB iterator completed cleanly before committing any final
  // partial WriteBatch.
  if (!iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "MvccGc::RunOnce RocksDB scan failed: " + iter->status().ToString());
  }

  if (batch_deletes > 0) {
    Status flush_status = engine->WriteBatch(&batch, sync_wal);
    if (!flush_status.ok()) {
      return flush_status;
    }
  }

  return stats;
}

}  // namespace rocksql
