// =============================================================================
// txn/mvcc_gc.cpp — Native RocksDB UDT MVCC Garbage Collector Implementation
// =============================================================================

#include "txn/mvcc_gc.hpp"

#include <atomic>
#include <cstdint>

#include "storage/rocks_engine.hpp"

namespace rocksql {

Result<GcStats> MvccGc::RunOnce(RocksEngine* engine, uint64_t gc_ts_low,
                                std::atomic<bool>* canceled) {
  if (engine == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "MvccGc::RunOnce called with null RocksEngine");
  }

  // Advance RocksDB's MANIFEST-persisted `full_history_ts_low` strictly BEFORE
  // triggering compaction so both `cf_data` and `cf_index` drop all shadowed
  // versions, point tombstones, and range tombstones with `ts < gc_ts_low` in
  // the same sweep (and future background compactions inherit the watermark).
  if (Status ts_st = engine->AdvanceFullHistoryTsLow(gc_ts_low); !ts_st.ok()) {
    return ts_st;
  }

  if (Status compact_st = engine->CompactData(canceled); !compact_st.ok()) {
    return compact_st;
  }

  GcStats stats{};
  stats.safe_gc_ts = gc_ts_low;
  return stats;
}

}  // namespace rocksql
