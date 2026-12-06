// =============================================================================
// txn/txn_iterator.cpp — Two-Way MVCC Merge Iterator
// =============================================================================

#include "txn/txn_iterator.hpp"

#include <cassert>
#include <utility>

#include <rocksdb/options.h>

#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"

namespace rocksql {

TxnIterator::TxnIterator(const RocksEngine* engine,
                         TxnWriteBuffer::Iterator mem_iter, uint64_t read_ts,
                         std::string_view start_key, std::string_view end_key,
                         ScanDirection dir, ScanReadOptions scan_read_opts)
    : mem_iter_(std::move(mem_iter)),
      dir_(dir),
      read_ts_(read_ts),
      start_key_(start_key),
      end_key_(end_key),
      lower_bound_slice_(start_key_.data(), start_key_.size()),
      upper_bound_slice_(end_key_.data(), end_key_.size()) {
  if (engine == nullptr) {
    mem_iter_ = TxnWriteBuffer::Iterator{};
    status_ = Status::Error(SqlState::INTERNAL_ERROR,
                            "TxnIterator initialized with null RocksEngine");
    return;
  }

  // An empty or inverted half-open interval `[start_key_, end_key_)` contains
  // zero keys, so leave both streams exhausted without opening a DB iterator.
  if (!end_key_.empty() && start_key_ >= end_key_) {
    mem_iter_ = TxnWriteBuffer::Iterator{};
    return;
  }

  if (!mem_iter_.status().ok()) {
    status_ = mem_iter_.status();
    return;
  }

  // Guard against callers passing a broader `mem_iter` than `[start_key_,
  // end_key_)` by advancing past out-of-range entries at the leading edge.
  if (dir_ == ScanDirection::FORWARD) {
    while (mem_iter_.Valid() && mem_iter_.Key() < start_key_) {
      mem_iter_.Next();
      if (!mem_iter_.status().ok()) {
        status_ = mem_iter_.status();
        return;
      }
    }
  } else if (!end_key_.empty()) {
    while (mem_iter_.Valid() && mem_iter_.Key() >= end_key_) {
      mem_iter_.Next();
      if (!mem_iter_.status().ok()) {
        status_ = mem_iter_.status();
        return;
      }
    }
  }

  // Bound the RocksDB iterator to `[start_key_, end_key_)` so RocksDB skips
  // out-of-range tables, indexes, and SSTs in both forward and backward scans,
  // and apply HTAP cache/readahead hints (`kOltpScanReadOptions` vs
  // `kOlapScanReadOptions`).
  rocksdb::ReadOptions read_opts;
  read_opts.fill_cache = scan_read_opts.fill_cache;
  read_opts.auto_readahead_size = scan_read_opts.auto_readahead;
  if (scan_read_opts.readahead_size > 0) {
    read_opts.readahead_size = scan_read_opts.readahead_size;
  }
  if (!start_key_.empty() && dir_ == ScanDirection::BACKWARD) {
    read_opts.iterate_lower_bound = &lower_bound_slice_;
  }
  if (!end_key_.empty()) {
    read_opts.iterate_upper_bound = &upper_bound_slice_;
  }

  db_iter_ = engine->NewDataIterator(read_opts);
  if (!db_iter_) {
    status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnIterator failed to allocate RocksDB data iterator");
    return;
  }

  if (dir_ == ScanDirection::FORWARD) {
    db_iter_->Seek(start_key_);
    FindNextVisibleDbEntry();
  } else {
    // In RocksDB, `SeekToLast()` respects `iterate_upper_bound` and lands on
    // the largest physical key strictly `< end_key_` (or the last key in
    // `cf_data` when `end_key_` is empty).
    db_iter_->SeekToLast();
    FindPrevVisibleDbEntry();
  }
  PositionToNextLiveEntry();
}

TxnIterator::TxnIterator(Status err)
    : active_source_(Source::NONE), status_(std::move(err)) {
  if (status_.ok()) {
    assert(false && "TxnIterator::FromError called with OK status");
    status_ = Status::Error(SqlState::INTERNAL_ERROR,
                            "TxnIterator::FromError called with OK status");
  }
}

std::unique_ptr<TxnIterator> TxnIterator::FromError(Status err) {
  return std::unique_ptr<TxnIterator>(new TxnIterator(std::move(err)));
}

bool TxnIterator::Valid() const noexcept {
  return status_.ok() && active_source_ != Source::NONE;
}

void TxnIterator::Next() {
  if (!status_.ok() || !Valid()) {
    return;
  }

  // Advance `mem_iter_` here — rather than eagerly in
  // `PositionToNextLiveEntry()` — so `LogicalKey()` and `Value()` remain
  // zero-copy views directly into `mem_iter_`'s current node until `Next()`.
  if (active_source_ == Source::WRITE_SET ||
      active_source_ == Source::WRITE_SET_OVERRIDING_DB) {
    mem_iter_.Next();
    if (!mem_iter_.status().ok()) {
      status_ = mem_iter_.status();
      active_source_ = Source::NONE;
      return;
    }
  }

  // If the previously emitted entry came from RocksDB or shadowed a matching
  // key sitting at the head of `db_iter_`, advance `db_iter_` past all older
  // versions of `db_logical_key_` before merging again.
  if (active_source_ == Source::ROCKSDB ||
      active_source_ == Source::WRITE_SET_OVERRIDING_DB) {
    AdvancePastCurrentDbKey();
    if (!status_.ok()) {
      active_source_ = Source::NONE;
      return;
    }
  }

  PositionToNextLiveEntry();
}

std::string_view TxnIterator::LogicalKey() const {
  assert(Valid() && "TxnIterator::LogicalKey() called on invalid iterator");
  if (!Valid()) {
    return {};
  }

  if (active_source_ == Source::ROCKSDB) {
    return db_logical_key_;
  }
  return mem_iter_.Key();
}

std::string_view TxnIterator::Value() const {
  assert(Valid() && "TxnIterator::Value() called on invalid iterator");
  if (!Valid()) {
    return {};
  }

  if (active_source_ == Source::ROCKSDB) {
    if (dir_ == ScanDirection::BACKWARD) {
      return db_value_;
    }
    const rocksdb::Slice val = db_iter_->value();
    return std::string_view(val.data(), val.size());
  }
  return mem_iter_.Entry().value;
}

void TxnIterator::FindNextVisibleDbEntry() {
  db_has_entry_ = false;

  while (db_iter_->Valid()) {
    const rocksdb::Slice raw_slice = db_iter_->key();
    const std::string_view raw_key(raw_slice.data(), raw_slice.size());

    std::string_view lk;
    uint64_t commit_ts = 0;
    if (!KeyCodec::DecodeMvccKey(raw_key, &lk, &commit_ts)) {
      status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnIterator encountered malformed MVCC key shorter than 8 bytes");
      return;
    }

    if (!end_key_.empty() && lk >= end_key_) {
      // Half-open upper bound reached: stop RocksDB scan cleanly.
      return;
    }

    if (lk < start_key_) {
      // A logical key shorter than `start_key_` that is a proper prefix of
      // `start_key_` can appear >= `start_key_` in RocksDB because its trailing
      // `~commit_ts` bytes match or exceed `start_key_` tail bytes. Skip those.
      db_iter_->Next();
      continue;
    }

    if (commit_ts > read_ts_) {
      // Committed after our snapshot: skip to inspect older versions of `lk`
      // (or move on to the next logical key if none are visible).
      db_iter_->Next();
      continue;
    }

    // Because versions of `lk` are stored newest-first (`~commit_ts`), the
    // first version encountered with `commit_ts <= read_ts_` is guaranteed to
    // be the newest visible version of `lk`.
    db_logical_key_.assign(lk.data(), lk.size());
    db_has_entry_ = true;
    return;
  }

  if (!db_iter_->status().ok()) {
    status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnIterator RocksDB scan failed: " + db_iter_->status().ToString());
  }
}

void TxnIterator::FindPrevVisibleDbEntry() {
  db_has_entry_ = false;
  db_logical_key_.clear();
  db_value_.clear();

  while (db_iter_->Valid()) {
    const rocksdb::Slice raw_slice = db_iter_->key();
    const std::string_view raw_key(raw_slice.data(), raw_slice.size());

    std::string_view lk;
    uint64_t commit_ts = 0;
    if (!KeyCodec::DecodeMvccKey(raw_key, &lk, &commit_ts)) {
      status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnIterator encountered malformed MVCC key shorter than 8 bytes");
      return;
    }

    if (!end_key_.empty() && lk >= end_key_) {
      db_iter_->Prev();
      continue;
    }

    if (!start_key_.empty() && lk < start_key_) {
      // Lower bound crossed: all earlier physical keys have logical key
      // `<= lk < start_key_`, so the backward RocksDB scan is complete.
      return;
    }

    // Because versions of a logical key are stored newest-first (`~commit_ts`),
    // walking backward via `Prev()` visits versions of `candidate_lk` from
    // OLDEST to NEWEST. Scan the entire contiguous group sharing `candidate_lk`
    // and retain the LAST (newest) version with `commit_ts <= read_ts_`.
    std::string candidate_lk(lk.data(), lk.size());
    bool found_visible = false;
    std::string newest_val;

    while (db_iter_->Valid()) {
      const rocksdb::Slice cur_raw = db_iter_->key();
      const std::string_view cur_view(cur_raw.data(), cur_raw.size());
      std::string_view cur_lk;
      uint64_t cur_ts = 0;
      if (!KeyCodec::DecodeMvccKey(cur_view, &cur_lk, &cur_ts)) {
        status_ = Status::Error(
            SqlState::INTERNAL_ERROR,
            "TxnIterator encountered malformed MVCC key shorter than 8 bytes");
        return;
      }
      if (cur_lk != candidate_lk) {
        // `db_iter_` is already positioned on the oldest version of the next
        // smaller logical key, ready for the subsequent outer-loop iteration.
        break;
      }

      if (cur_ts <= read_ts_) {
        const rocksdb::Slice val_slice = db_iter_->value();
        newest_val.assign(val_slice.data(), val_slice.size());
        found_visible = true;
      }
      db_iter_->Prev();
    }

    if (!db_iter_->status().ok()) {
      status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnIterator RocksDB backward scan failed: " +
              db_iter_->status().ToString());
      return;
    }

    if (!found_visible || RowCodec::IsTombstone(newest_val)) {
      // Either no version was visible at `read_ts_` or the newest visible
      // version is a tombstone (suppressing all older live versions).
      continue;
    }

    db_logical_key_ = std::move(candidate_lk);
    db_value_ = std::move(newest_val);
    db_has_entry_ = true;
    return;
  }

  if (!db_iter_->status().ok()) {
    status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnIterator RocksDB backward scan failed: " +
            db_iter_->status().ToString());
  }
}

void TxnIterator::AdvancePastCurrentDbKey() {
  if (dir_ == ScanDirection::BACKWARD) {
    // `FindPrevVisibleDbEntry()` already stepped `db_iter_` past all versions
    // of `db_logical_key_`, so simply locate the next smaller visible key.
    FindPrevVisibleDbEntry();
    return;
  }

  // Move `db_logical_key_` out before advancing so `prev_lk` remains valid and
  // unaliased throughout the loop and across `FindNextVisibleDbEntry()`.
  const std::string prev_lk = std::move(db_logical_key_);
  db_logical_key_.clear();
  db_has_entry_ = false;

  db_iter_->Next();
  while (db_iter_->Valid()) {
    const rocksdb::Slice raw_slice = db_iter_->key();
    const std::string_view raw_key(raw_slice.data(), raw_slice.size());

    std::string_view lk;
    if (!KeyCodec::DecodeMvccKey(raw_key, &lk, nullptr)) {
      // Let FindNextVisibleDbEntry() surface the malformed key error cleanly.
      break;
    }

    if (lk != prev_lk) {
      break;
    }

    db_iter_->Next();
  }

  if (!db_iter_->status().ok()) {
    status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnIterator RocksDB advance failed: " + db_iter_->status().ToString());
    return;
  }

  FindNextVisibleDbEntry();
}

void TxnIterator::PositionToNextLiveEntry() {
  active_source_ = Source::NONE;

  while (status_.ok()) {
    if (!mem_iter_.status().ok()) {
      status_ = mem_iter_.status();
      return;
    }

    const bool has_mem =
        mem_iter_.Valid() &&
        ((dir_ == ScanDirection::FORWARD)
             ? (end_key_.empty() || mem_iter_.Key() < end_key_)
             : (start_key_.empty() || mem_iter_.Key() >= start_key_));
    const bool has_db = db_has_entry_;

    if (!has_mem && !has_db) {
      return;
    }

    // Branch 1: `mem_iter_` key comes strictly before RocksDB's key in the
    // active scan direction (or RocksDB is exhausted).
    const bool mem_precedes_db =
        has_mem &&
        (!has_db ||
         ((dir_ == ScanDirection::FORWARD)
              ? (mem_iter_.Key() < db_logical_key_)
              : (mem_iter_.Key() > db_logical_key_)));
    if (mem_precedes_db) {
      if (mem_iter_.Entry().is_delete) {
        // Tombstone for a key with no visible RocksDB version: suppress and
        // advance past it immediately since nothing is yielded to the caller.
        mem_iter_.Next();
        if (!mem_iter_.status().ok()) {
          status_ = mem_iter_.status();
          return;
        }
        continue;
      }

      // Keep `mem_iter_` parked on the live entry so `LogicalKey()` and
      // `Value()` serve zero-copy views until `Next()` advances `mem_iter_`.
      active_source_ = Source::WRITE_SET;
      return;
    }

    // Branch 2: Matching logical key in both streams — the transaction's own
    // write buffer overrides RocksDB (Read-Your-Own-Writes).
    if (has_mem && has_db && mem_iter_.Key() == db_logical_key_) {
      if (mem_iter_.Entry().is_delete) {
        // An in-transaction delete masks the live RocksDB version(s) below it;
        // consume both streams before scanning further.
        mem_iter_.Next();
        if (!mem_iter_.status().ok()) {
          status_ = mem_iter_.status();
          return;
        }
        AdvancePastCurrentDbKey();
        continue;
      }

      // Keep both cursors parked on the matching key until `Next()` advances
      // both `mem_iter_` and `db_iter_` together.
      active_source_ = Source::WRITE_SET_OVERRIDING_DB;
      return;
    }

    // Branch 3: RocksDB key comes strictly before the next write-buffer key
    // (or the write buffer is exhausted). Note: in `BACKWARD` mode,
    // `FindPrevVisibleDbEntry()` already filtered out tombstones.
    if (dir_ == ScanDirection::FORWARD) {
      const rocksdb::Slice val_slice = db_iter_->value();
      const std::string_view val_view(val_slice.data(), val_slice.size());
      if (RowCodec::IsTombstone(val_view)) {
        // Newest visible RocksDB version is a tombstone: suppress this key and
        // skip all older versions so deleted rows never resurrect.
        AdvancePastCurrentDbKey();
        continue;
      }
    }

    active_source_ = Source::ROCKSDB;
    return;
  }
}

}  // namespace rocksql
