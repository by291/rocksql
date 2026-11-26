#pragma once

// =============================================================================
// txn/txn_iterator.hpp — Two-Way MVCC Merge Iterator
// =============================================================================
//
// `TxnIterator` presents a unified, sorted, tombstone-free logical-key scan over:
//   1. The transaction's committed-statement write buffer (`txn_write_set_`),
//      filtered to keys starting with `prefix`.
//   2. RocksDB `cf_data`, filtered to MVCC versions with `commit_ts <= read_ts`
//      whose logical key starts with `prefix`.
//
// Two-Way Merge & Visibility Invariants:
//   - Physical keys in `cf_data` have layout `[logical_key][~commit_ts: uint64 BE]`.
//     Because `~commit_ts` inverts every bit, versions of the same `logical_key`
//     sort newest-first.
//   - For each distinct `logical_key` in RocksDB, the iterator skips any version
//     with `commit_ts > read_ts`, inspects ONLY the first (newest) version with
//     `commit_ts <= read_ts`, and skips all older versions of that key. If that
//     newest visible version is a tombstone, the key is suppressed completely
//     without falling through to older live versions.
//   - When both `txn_write_set_` and RocksDB contain the same `logical_key`,
//     `txn_write_set_` unconditionally wins (Read-Your-Own-Writes). If the
//     write-set entry is a delete (`is_delete == true`), it suppresses any live
//     version in RocksDB as well.
//   - `stmt_write_set_` is intentionally excluded to prevent the Halloween
//     Problem during DML scans.
// =============================================================================

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>

#include <rocksdb/iterator.h>
#include <rocksdb/slice.h>

#include "common/status.hpp"
#include "txn/txn.hpp"

namespace rocksql {

class RocksEngine;

// Forward-only MVCC snapshot prefix iterator yielding live `(LogicalKey, Value)`
// pairs in ascending logical-key byte order.
class TxnIterator {
 public:
  TxnIterator(const RocksEngine* engine,
              const std::map<std::string, WriteEntry>& txn_write_set,
              uint64_t read_ts, std::string_view prefix);

  ~TxnIterator() = default;

  TxnIterator(const TxnIterator&) = delete;
  TxnIterator& operator=(const TxnIterator&) = delete;
  TxnIterator(TxnIterator&&) = delete;
  TxnIterator& operator=(TxnIterator&&) = delete;

  // True iff positioned on a valid live entry and no error has occurred.
  [[nodiscard]] bool Valid() const noexcept;

  // Advances to the next live logical key matching `prefix`.
  void Next();

  // Returns the current logical key (without the 8-byte MVCC suffix).
  // Precondition: `Valid()` is true. View remains valid until `Next()`.
  [[nodiscard]] std::string_view LogicalKey() const;

  // Returns the encoded row/index payload of the current live entry.
  // Precondition: `Valid()` is true. View remains valid until `Next()`.
  [[nodiscard]] std::string_view Value() const;

  // Returns any RocksDB or key-decoding error encountered during iteration.
  [[nodiscard]] const Status& status() const noexcept { return status_; }

 private:
  enum class Source {
    NONE,
    WRITE_SET,
    WRITE_SET_OVERRIDING_DB,
    ROCKSDB,
  };

  // Advances `db_iter_` from its current position until it lands on the newest
  // visible version (`commit_ts <= read_ts_`) of some logical key matching
  // `prefix_`, or exhausts the prefix range.
  void FindNextVisibleDbEntry();

  // Skips past all remaining (older) MVCC versions of `db_logical_key_` in
  // `db_iter_` and then positions at the next visible logical key via
  // `FindNextVisibleDbEntry()`.
  void AdvancePastCurrentDbKey();

  // Executes the two-way merge step between `mem_it_` and `db_logical_key_`,
  // suppressing tombstones and write-set deletes until a live row or EOF is
  // reached.
  void PositionToNextLiveEntry();

  const std::map<std::string, WriteEntry>& write_set_;
  std::map<std::string, WriteEntry>::const_iterator mem_it_;
  std::map<std::string, WriteEntry>::const_iterator active_mem_it_;

  uint64_t read_ts_ = 0;
  std::string prefix_;
  std::string upper_bound_;
  rocksdb::Slice upper_bound_slice_;

  // Declaration order ensures `db_iter_` is destroyed BEFORE `upper_bound_slice_`
  // and `upper_bound_` (which back `ReadOptions::iterate_upper_bound`).
  std::unique_ptr<rocksdb::Iterator> db_iter_;

  bool db_has_entry_ = false;
  std::string db_logical_key_;

  Source active_source_ = Source::NONE;
  Status status_ = Status::Ok();
};

}  // namespace rocksql
