// =============================================================================
// txn/txn_iterator.cpp — Two-Way MVCC Merge Iterator
// =============================================================================

#include "txn/txn_iterator.hpp"

#include <cassert>
#include <utility>

#include "common/obs/session_activity.hpp"
#include "storage/rocks_engine.hpp"

namespace rocksql {

TxnIterator::TxnIterator(const RocksEngine* engine,
                         TxnWriteBuffer::Iterator mem_iter, uint64_t read_ts,
                         std::string_view start_key, std::string_view end_key,
                         ScanDirection dir, ScanReadOptions scan_read_opts,
                         const SessionActivity* activity)
    : mem_iter_(std::move(mem_iter)),
      dir_(dir),
      start_key_(start_key),
      end_key_(end_key),
      activity_(activity) {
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
      if (CheckCancelledOnSkip()) {
        return;
      }
      mem_iter_.Next();
      if (!mem_iter_.status().ok()) {
        status_ = mem_iter_.status();
        return;
      }
    }
  } else if (!end_key_.empty()) {
    while (mem_iter_.Valid() && mem_iter_.Key() >= end_key_) {
      if (CheckCancelledOnSkip()) {
        return;
      }
      mem_iter_.Next();
      if (!mem_iter_.status().ok()) {
        status_ = mem_iter_.status();
        return;
      }
    }
  }

  // Route to `cf_index` when scanning `0x02` secondary index keyspaces, or
  // `cf_data` for `0x01` table rows. RocksDB UDT resolves snapshot visibility
  // (`commit_ts <= read_ts`) and suppresses deletion tombstones natively.
  const std::string_view cf_hint = !start_key_.empty()
                                       ? std::string_view(start_key_)
                                       : std::string_view(end_key_);
  db_iter_ = engine->NewStorageIterator(cf_hint, read_ts, start_key_, end_key_,
                                        scan_read_opts, dir_);
  if (!db_iter_) {
    status_ = Status::Error(SqlState::INTERNAL_ERROR,
                            "TxnIterator failed to allocate storage iterator");
    return;
  }

  if (dir_ == ScanDirection::FORWARD) {
    if (start_key_.empty()) {
      db_iter_->SeekToFirst();
    } else {
      db_iter_->Seek(start_key_);
    }
  } else {
    // With `iterate_upper_bound = end_key_`, `SeekToLast()` lands directly on
    // the largest live key strictly `< end_key_` (or the last key in the CF
    // when `end_key_` is empty).
    db_iter_->SeekToLast();
    if (!end_key_.empty() && db_iter_->Valid() && db_iter_->Key() >= end_key_) {
      db_iter_->Prev();
    }
  }

  if (Status db_st = db_iter_->status(); !db_st.ok()) {
    status_ = std::move(db_st);
    return;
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

bool TxnIterator::CheckCancelledOnSkip() {
  if (activity_ != nullptr && (++skipped_entries_ & 1023u) == 0u) {
    if (Status cancel_st = activity_->CheckCancelled(); !cancel_st.ok()) {
      status_ = std::move(cancel_st);
      active_source_ = Source::NONE;
      return true;
    }
  }
  return false;
}

void TxnIterator::StepDbIterator() {
  if (CheckCancelledOnSkip()) {
    return;
  }

  if (dir_ == ScanDirection::FORWARD) {
    db_iter_->Next();
  } else {
    db_iter_->Prev();
  }

  if (Status db_st = db_iter_->status(); !db_st.ok()) {
    status_ = std::move(db_st);
  }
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

  // If the previously emitted entry came from storage or shadowed a matching
  // key sitting at the head of `db_iter_`, advance `db_iter_` by one key.
  if (active_source_ == Source::STORAGE ||
      active_source_ == Source::WRITE_SET_OVERRIDING_DB) {
    StepDbIterator();
    if (!status_.ok()) {
      active_source_ = Source::NONE;
      return;
    }
  }

  PositionToNextLiveEntry();
}

void TxnIterator::Seek(std::string_view target_key) {
  assert(dir_ == ScanDirection::FORWARD &&
         "TxnIterator::Seek is only supported for FORWARD scans");
  if (!status_.ok() || !Valid() || dir_ != ScanDirection::FORWARD) {
    return;
  }
  if (target_key <= LogicalKey()) {
    return;  // Monotonic no-op
  }
  if (!end_key_.empty() && target_key >= end_key_) {
    active_source_ = Source::NONE;
    return;
  }

  if (mem_iter_.Valid() && mem_iter_.Key() < target_key) {
    mem_iter_.Seek(target_key);
    if (!mem_iter_.status().ok()) {
      status_ = mem_iter_.status();
      active_source_ = Source::NONE;
      return;
    }
  }

  if (db_iter_ != nullptr && db_iter_->Valid() &&
      db_iter_->Key() < target_key) {
    db_iter_->Seek(target_key);
    if (!db_iter_->status().ok()) {
      status_ = db_iter_->status();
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

  if (active_source_ == Source::STORAGE) {
    return db_iter_->Key();
  }
  return mem_iter_.Key();
}

std::string_view TxnIterator::Value() const {
  assert(Valid() && "TxnIterator::Value() called on invalid iterator");
  if (!Valid()) {
    return {};
  }

  if (active_source_ == Source::STORAGE) {
    return db_iter_->Value();
  }
  return mem_iter_.Entry().value;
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
    const bool has_db =
        db_iter_ != nullptr && db_iter_->Valid() &&
        ((dir_ == ScanDirection::FORWARD)
             ? (end_key_.empty() || db_iter_->Key() < end_key_)
             : (start_key_.empty() || db_iter_->Key() >= start_key_));

    if (!has_mem && !has_db) {
      return;
    }

    // Branch 1: `mem_iter_` key precedes storage's key in the active scan
    // direction (or storage is exhausted).
    const bool mem_precedes_db =
        has_mem && (!has_db || ((dir_ == ScanDirection::FORWARD)
                                    ? (mem_iter_.Key() < db_iter_->Key())
                                    : (mem_iter_.Key() > db_iter_->Key())));
    if (mem_precedes_db) {
      if (mem_iter_.Entry().is_delete) {
        // Tombstone for a key with no visible storage version: suppress and
        // advance past it immediately.
        if (CheckCancelledOnSkip()) {
          return;
        }
        mem_iter_.Next();
        if (!mem_iter_.status().ok()) {
          status_ = mem_iter_.status();
          return;
        }
        continue;
      }

      active_source_ = Source::WRITE_SET;
      return;
    }

    // Branch 2: Matching logical key in both streams — the transaction's own
    // write buffer overrides storage (Read-Your-Own-Writes).
    if (has_mem && has_db && mem_iter_.Key() == db_iter_->Key()) {
      if (mem_iter_.Entry().is_delete) {
        // In-transaction delete masks the live storage entry below it; advance
        // both streams before continuing.
        if (CheckCancelledOnSkip()) {
          return;
        }
        mem_iter_.Next();
        if (!mem_iter_.status().ok()) {
          status_ = mem_iter_.status();
          return;
        }
        StepDbIterator();
        continue;
      }

      active_source_ = Source::WRITE_SET_OVERRIDING_DB;
      return;
    }

    // Branch 3: Storage key precedes the next write-buffer key (or the write
    // buffer is exhausted). UDT already filtered out tombstones and newer
    // versions, so `db_iter_` is guaranteed to sit on a live visible entry.
    active_source_ = Source::STORAGE;
    return;
  }
}

}  // namespace rocksql
