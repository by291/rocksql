#pragma once

// =============================================================================
// storage/scan_options.hpp — Storage Scan Direction & Cache/Readahead Hints
// =============================================================================
//
// Defines storage-agnostic scan direction (`ScanDirection`) and HTAP I/O cache
// / readahead hints (`ScanReadOptions`) shared across `storage`, `txn`,
// `planner`, `execution`, and `server` without pulling RocksDB or spill-store
// headers into upstream layers.
//
// Dependency Invariant:
//   Depends ONLY on C++ standard library headers (zero RocksDB or `txn/`
//   dependencies).
// =============================================================================

#include <cstddef>
#include <cstdint>

namespace rocksql {

// Logical key scan direction shared across spilled runs, `TxnWriteBuffer`,
// `TxnIterator`, `Transaction::ScanRange`, and `IndexScanSpec`.
enum class ScanDirection : uint8_t {
  FORWARD = 0,
  BACKWARD = 1,
};

// Storage scan I/O hint propagated through `Transaction::Scan*` and
// `TxnIterator` so cold full-table OLAP scans, `ANALYZE`, `AUTO-ANALYZE`, and
// index backfills bypass the shared LRU Block Cache while engaging adaptive
// sequential readahead, leaving hot OLTP working sets cache-resident.
struct ScanReadOptions {
  bool fill_cache = true;
  bool auto_readahead = false;
  size_t readahead_size = 0;  // 0 = default (or adaptive when auto_readahead)
};

inline constexpr ScanReadOptions kOltpScanReadOptions{
    /*fill_cache=*/true, /*auto_readahead=*/false, /*readahead_size=*/0};

inline constexpr ScanReadOptions kOlapScanReadOptions{
    /*fill_cache=*/false, /*auto_readahead=*/true, /*readahead_size=*/0};

}  // namespace rocksql
