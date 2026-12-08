// =============================================================================
// txn/mvcc_gc.cpp — Native RocksDB UDT MVCC Garbage Collector Implementation
// =============================================================================

#include "txn/mvcc_gc.hpp"

#include <atomic>
#include <cstdint>

#include "storage/rocks_engine.hpp"

namespace rocksql {

Result<GcStats> MvccGc::AdvanceWatermark(RocksEngine* engine,
                                          uint64_t safe_gc_ts) {
  if (engine == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "MvccGc::AdvanceWatermark called with null RocksEngine");
  }

  // Advance RocksDB's MANIFEST-persisted `full_history_ts_low` so future
  // rate-limited background compactions (and any subsequent targeted/explicit
  // compaction) drop all shadowed versions, point tombstones, and range
  // tombstones with `ts < safe_gc_ts`.
  if (Status ts_st = engine->AdvanceFullHistoryTsLow(safe_gc_ts); !ts_st.ok()) {
    return ts_st;
  }

  GcStats stats{};
  stats.safe_gc_ts = safe_gc_ts;
  return stats;
}

Result<GcStats> MvccGc::RunOnce(RocksEngine* engine, uint64_t gc_ts_low,
                                std::atomic<bool>* canceled) {
  if (engine == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "MvccGc::RunOnce called with null RocksEngine");
  }

  // Advance `full_history_ts_low` strictly BEFORE running `CompactData` so
  // all three UDT column families prune entries with `ts < gc_ts_low` in the
  // same sweep.
  auto ts_res = AdvanceWatermark(engine, gc_ts_low);
  if (!ts_res.ok()) {
    return ts_res;
  }

  if (Status compact_st = engine->CompactData(canceled); !compact_st.ok()) {
    return compact_st;
  }

  return ts_res;
}

}  // namespace rocksql
