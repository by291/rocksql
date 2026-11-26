#pragma once

// =============================================================================
// txn/txn_iterator.hpp — Two-Way MVCC Merge Iterator
// =============================================================================
//
// `TxnIterator` presents a unified, sorted, tombstone-free logical-key scan over:
//   1. The transaction's committed-statement write buffer (`txn_write_set_`),
//      filtered to logical keys in the half-open range `[start_key, end_key)`.
//   2. RocksDB `cf_data`, filtered to MVCC versions with `commit_ts <= read_ts`
//      whose logical key lies in `[start_key, end_key)` (empty `end_key` denotes
//      an unbounded upper end).
//
// Two-Way Merge, Range Bounds & Visibility Invariants:
//   - Physical keys in `cf_data` have layout `[logical_key][~commit_ts: uint64 BE]`.
//     Because `~commit_ts` inverts every bit, versions of the same `logical_key`
//     sort newest-first.
//   - Range Bounds & Prefix-Free Key Invariant:
//     When `end_key` is non-empty, `TxnIterator` passes `end_key` directly to
//     RocksDB as `ReadOptions::iterate_upper_bound` AND enforces
//     `logical_key < end_key` across both RocksDB and `txn_write_set_`. All
//     `KeyCodec` table and index logical keys are strictly prefix-free within
//     their table/index keyspace (no valid logical key `K` is a proper prefix
//     of another valid key or search prefix `end_key`). Consequently, any
//     `K < end_key` satisfies `K || ~commit_ts < end_key` as well, ensuring
//     `iterate_upper_bound` stops precisely before `end_key` without missing
//     any smaller key. At the lower bound, `Seek(start_key)` can still land on
//     a shorter key `K < start_key` that is a proper prefix of `start_key`
//     because of its `~commit_ts` bytes; `FindNextVisibleDbEntry()` skips those.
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

// Forward-only MVCC snapshot range iterator yielding live `(LogicalKey, Value)`
// pairs in ascending logical-key byte order over `[start_key, end_key)`.
class TxnIterator {
 public:
  TxnIterator(const RocksEngine* engine,
              const std::map<std::string, WriteEntry>& txn_write_set,
              uint64_t read_ts, std::string_view start_key,
              std::string_view end_key);

  ~TxnIterator() = default;

  TxnIterator(const TxnIterator&) = delete;
  TxnIterator& operator=(const TxnIterator&) = delete;
  TxnIterator(TxnIterator&&) = delete;
  TxnIterator& operator=(TxnIterator&&) = delete;

  // True iff positioned on a valid live entry and no error has occurred.
  [[nodiscard]] bool Valid() const noexcept;

  // Advances to the next live logical key inside `[start_key_, end_key_)`.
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
  // visible version (`commit_ts <= read_ts_`) of some logical key in
  // `[start_key_, end_key_)`, or exhausts the range.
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
  std::string start_key_;
  std::string end_key_;
  rocksdb::Slice upper_bound_slice_;

  // Declaration order ensures `db_iter_` is destroyed BEFORE `upper_bound_slice_`
  // and `end_key_` (which back `ReadOptions::iterate_upper_bound`).
  std::unique_ptr<rocksdb::Iterator> db_iter_;

  bool db_has_entry_ = false;
  std::string db_logical_key_;

  Source active_source_ = Source::NONE;
  Status status_ = Status::Ok();
};

}  // namespace rocksql
