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
                         const std::map<std::string, WriteEntry>& txn_write_set,
                         uint64_t read_ts, std::string_view start_key,
                         std::string_view end_key)
    : write_set_(txn_write_set),
      read_ts_(read_ts),
      start_key_(start_key),
      end_key_(end_key),
      upper_bound_slice_(end_key_.data(), end_key_.size()) {
  active_mem_it_ = write_set_.end();

  if (engine == nullptr) {
    mem_it_ = write_set_.end();
    status_ = Status::Error(SqlState::INTERNAL_ERROR,
                            "TxnIterator initialized with null RocksEngine");
    return;
  }

  // An empty or inverted half-open interval `[start_key_, end_key_)` contains
  // zero keys, so leave both streams exhausted without opening a DB iterator.
  if (!end_key_.empty() && start_key_ >= end_key_) {
    mem_it_ = write_set_.end();
    return;
  }

  // Seek the in-memory transaction write set to the first key >= `start_key_`.
  // Combined with the `< end_key_` bound during merge, this restricts write-set
  // traversal cleanly to `[start_key_, end_key_)`.
  mem_it_ = write_set_.lower_bound(start_key_);

  // Bound the RocksDB iterator to `[start_key_, end_key_)` when a finite
  // upper bound is provided so RocksDB skips trailing tables/indexes/SSTs.
  rocksdb::ReadOptions read_opts;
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

  db_iter_->Seek(start_key_);
  FindNextVisibleDbEntry();
  PositionToNextLiveEntry();
}

bool TxnIterator::Valid() const noexcept {
  return status_.ok() && active_source_ != Source::NONE;
}

void TxnIterator::Next() {
  if (!Valid()) {
    return;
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
  return active_mem_it_->first;
}

std::string_view TxnIterator::Value() const {
  assert(Valid() && "TxnIterator::Value() called on invalid iterator");
  if (!Valid()) {
    return {};
  }

  if (active_source_ == Source::ROCKSDB) {
    const rocksdb::Slice val = db_iter_->value();
    return std::string_view(val.data(), val.size());
  }
  return active_mem_it_->second.value;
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

void TxnIterator::AdvancePastCurrentDbKey() {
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
    const bool has_mem =
        (mem_it_ != write_set_.end() &&
         (end_key_.empty() || mem_it_->first < end_key_));
    const bool has_db = db_has_entry_;

    if (!has_mem && !has_db) {
      return;
    }

    // Branch 1: `txn_write_set_` key is strictly smaller than RocksDB's key
    // (or RocksDB is exhausted).
    if (has_mem && (!has_db || mem_it_->first < db_logical_key_)) {
      const auto current = mem_it_;
      ++mem_it_;

      if (current->second.is_delete) {
        // Tombstone for a key with no visible RocksDB version: suppress.
        continue;
      }

      active_mem_it_ = current;
      active_source_ = Source::WRITE_SET;
      return;
    }

    // Branch 2: Matching logical key in both streams — the transaction's own
    // write set overrides RocksDB (Read-Your-Own-Writes).
    if (has_mem && has_db && mem_it_->first == db_logical_key_) {
      const auto current = mem_it_;
      ++mem_it_;

      if (current->second.is_delete) {
        // An in-transaction delete masks the live RocksDB version(s) below it.
        AdvancePastCurrentDbKey();
        continue;
      }

      active_mem_it_ = current;
      active_source_ = Source::WRITE_SET_OVERRIDING_DB;
      return;
    }

    // Branch 3: RocksDB key is strictly smaller than the next write-set key
    // (or the write set is exhausted).
    const rocksdb::Slice val_slice = db_iter_->value();
    const std::string_view val_view(val_slice.data(), val_slice.size());
    if (RowCodec::IsTombstone(val_view)) {
      // Newest visible RocksDB version is a tombstone: suppress this key and
      // skip all older versions so deleted rows never resurrect.
      AdvancePastCurrentDbKey();
      continue;
    }

    active_source_ = Source::ROCKSDB;
    return;
  }
}

}  // namespace rocksql
