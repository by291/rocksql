// =============================================================================
// catalog/sequence_manager.cpp — Monotonic Object IDs, `_rowid` & SEQUENCE Runtime
// =============================================================================

#include "catalog/sequence_manager.hpp"

#include <algorithm>
#include <charconv>
#include <limits>
#include <string_view>

#include "catalog/catalog_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

bool ParseUnsignedDecimalU32(std::string_view text, uint32_t* out) noexcept {
  if (text.empty()) {
    return false;
  }
  uint32_t val = 0;
  const char* begin = text.data();
  const char* end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec != std::errc{} || ptr != end) {
    return false;
  }
  *out = val;
  return true;
}

bool ParseSignedDecimalI64(std::string_view text, int64_t* out) noexcept {
  if (text.empty()) {
    return false;
  }
  int64_t val = 0;
  const char* begin = text.data();
  const char* end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec != std::errc{} || ptr != end) {
    return false;
  }
  *out = val;
  return true;
}

std::pair<int64_t, int64_t> SequenceTypeBounds(LogicalType dt) noexcept {
  if (dt.id == TypeId::INT4) {
    return {static_cast<int64_t>(std::numeric_limits<int32_t>::min()),
            static_cast<int64_t>(std::numeric_limits<int32_t>::max())};
  }
  return {std::numeric_limits<int64_t>::min(),
          std::numeric_limits<int64_t>::max()};
}

// Advances `(cur_val, is_called)` by one step using overflow-safe `__int128`
// arithmetic so `INT64_MIN` / `INT64_MAX` boundaries never invoke UB.
Result<std::pair<int64_t, bool>> ComputeNextSequenceValue(
    const SequenceCatalogEntry& entry, int64_t cur_val, bool is_called) {
  if (!is_called) {
    return std::make_pair(cur_val, /*wrapped=*/false);
  }

  const __int128 candidate =
      static_cast<__int128>(cur_val) + static_cast<__int128>(entry.increment);
  if (candidate < static_cast<__int128>(entry.min_value)) {
    if (entry.cycle) {
      return std::make_pair(entry.max_value, /*wrapped=*/true);
    }
    return Status::Errorf(
        SqlState::SEQUENCE_GENERATOR_LIMIT_EXCEEDED,
        "nextval: reached minimum value of sequence \"{}\" ({})",
        entry.seq_name, entry.min_value);
  }
  if (candidate > static_cast<__int128>(entry.max_value)) {
    if (entry.cycle) {
      return std::make_pair(entry.min_value, /*wrapped=*/true);
    }
    return Status::Errorf(
        SqlState::SEQUENCE_GENERATOR_LIMIT_EXCEEDED,
        "nextval: reached maximum value of sequence \"{}\" ({})",
        entry.seq_name, entry.max_value);
  }

  return std::make_pair(static_cast<int64_t>(candidate), /*wrapped=*/false);
}

// Computes the clamped chunk high-water mark to persist in `cf_sys["seq_val:
// <sid>"]` without wrapping across `CYCLE` boundaries.
int64_t ComputeSequenceChunkHwm(const SequenceCatalogEntry& entry,
                                int64_t next_val) noexcept {
  const int64_t chunk_steps =
      std::max<int64_t>(entry.cache_size, SequenceManager::kMinSeqChunkSteps);
  const __int128 projected =
      static_cast<__int128>(next_val) +
      static_cast<__int128>(entry.increment) *
          static_cast<__int128>(chunk_steps - 1);
  if (projected < static_cast<__int128>(entry.min_value)) {
    return entry.min_value;
  }
  if (projected > static_cast<__int128>(entry.max_value)) {
    return entry.max_value;
  }
  return static_cast<int64_t>(projected);
}

// Rounds an uncommitted keyless table's `next_rowid` up to the next chunk-64
// high-water mark boundary (matching PostgreSQL/RockSQL `_rowid` durability).
int64_t RoundUpRowIdHwm(int64_t next_rowid) noexcept {
  const int64_t max_used = std::max<int64_t>(1, next_rowid - 1);
  const int64_t chunks =
      ((max_used - 1) / SequenceManager::kRowIdChunkSize) + 1;
  return chunks * SequenceManager::kRowIdChunkSize;
}

}  // namespace

std::string SequenceManager::RowIdKey(uint32_t table_id) {
  return std::string(kRowIdSeqKeyPrefix) + std::to_string(table_id);
}

std::string SequenceManager::SeqValKey(uint32_t seq_id) {
  return std::string(kSeqValKeyPrefix) + std::to_string(seq_id);
}

// =============================================================================
// Sequence Spec Validation & Option Normalization
// =============================================================================

Status SequenceManager::ValidateSequenceEntry(
    const SequenceCatalogEntry& entry) {
  if (entry.seq_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "sequence name cannot be empty");
  }
  if (entry.data_type.id != TypeId::INT4 &&
      entry.data_type.id != TypeId::INT8) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "sequence data type must be integer or bigint");
  }
  if (entry.increment == 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "INCREMENT must not be zero");
  }
  if (entry.cache_size < 1) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "CACHE ({}) must be greater than zero",
                          entry.cache_size);
  }

  const auto [type_min, type_max] = SequenceTypeBounds(entry.data_type);
  if (entry.min_value < type_min || entry.min_value > type_max) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "MINVALUE ({}) is out of range for sequence data type {}",
        entry.min_value, entry.data_type.Name());
  }
  if (entry.max_value < type_min || entry.max_value > type_max) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "MAXVALUE ({}) is out of range for sequence data type {}",
        entry.max_value, entry.data_type.Name());
  }
  if (entry.min_value >= entry.max_value) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "MINVALUE ({}) must be less than MAXVALUE ({})",
                          entry.min_value, entry.max_value);
  }
  if (entry.start_value < entry.min_value) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "START value ({}) cannot be less than MINVALUE ({})",
                          entry.start_value, entry.min_value);
  }
  if (entry.start_value > entry.max_value) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "START value ({}) cannot be greater than MAXVALUE ({})",
        entry.start_value, entry.max_value);
  }
  return Status::Ok();
}

Status SequenceManager::BuildValidatedSequenceEntry(
    const CreateSequenceRequest& req, SequenceCatalogEntry* out_entry) {
  if (req.seq_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "sequence name cannot be empty");
  }
  if (req.data_type.id != TypeId::INT4 && req.data_type.id != TypeId::INT8) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "sequence data type must be integer or bigint");
  }
  if (req.increment == 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "INCREMENT must not be zero");
  }

  const auto [type_min, type_max] = SequenceTypeBounds(req.data_type);
  const bool ascending = (req.increment > 0);

  SequenceCatalogEntry entry;
  entry.seq_id = 0;
  entry.schema_name =
      req.schema_name.empty() ? std::string("public") : req.schema_name;
  entry.seq_name = req.seq_name;
  entry.data_type = req.data_type;
  entry.increment = req.increment;
  entry.min_value = req.min_value.value_or(ascending ? int64_t{1} : type_min);
  entry.max_value = req.max_value.value_or(ascending ? type_max : int64_t{-1});
  entry.start_value =
      req.start_value.value_or(ascending ? entry.min_value : entry.max_value);
  entry.cache_size = req.cache_size;
  entry.cycle = req.cycle;

  if (Status st = ValidateSequenceEntry(entry); !st.ok()) {
    return st;
  }

  *out_entry = std::move(entry);
  return Status::Ok();
}

Status SequenceManager::ApplyAlterSequenceOptions(
    const SequenceCatalogEntry& base, const AlterSequenceRequest& req,
    int64_t cur_val, bool is_called, SequenceCatalogEntry* out_entry,
    int64_t* out_new_val, bool* out_new_is_called) {
  SequenceCatalogEntry updated = base;

  const auto [old_type_min, old_type_max] = SequenceTypeBounds(base.data_type);
  const bool old_ascending = (base.increment > 0);
  const bool had_default_min =
      (base.min_value == (old_ascending ? int64_t{1} : old_type_min));
  const bool had_default_max =
      (base.max_value == (old_ascending ? old_type_max : int64_t{-1}));

  if (req.data_type.has_value()) {
    updated.data_type = *req.data_type;
  }
  if (req.increment.has_value()) {
    updated.increment = *req.increment;
  }
  if (updated.increment == 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "INCREMENT must not be zero");
  }

  const auto [new_type_min, new_type_max] =
      SequenceTypeBounds(updated.data_type);
  const bool new_ascending = (updated.increment > 0);

  if (req.min_value.has_value()) {
    updated.min_value = *req.min_value;
  } else if (req.no_min_value ||
             (had_default_min &&
              (req.data_type.has_value() || new_ascending != old_ascending))) {
    updated.min_value = new_ascending ? int64_t{1} : new_type_min;
  }

  if (req.max_value.has_value()) {
    updated.max_value = *req.max_value;
  } else if (req.no_max_value ||
             (had_default_max &&
              (req.data_type.has_value() || new_ascending != old_ascending))) {
    updated.max_value = new_ascending ? new_type_max : int64_t{-1};
  }

  if (req.start_value.has_value()) {
    updated.start_value = *req.start_value;
  }
  if (req.cache_size.has_value()) {
    updated.cache_size = *req.cache_size;
  }
  if (req.cycle.has_value()) {
    updated.cycle = *req.cycle;
  }

  if (Status st = ValidateSequenceEntry(updated); !st.ok()) {
    return st;
  }

  int64_t next_cur_val = cur_val;
  bool next_is_called = is_called;
  if (req.has_restart) {
    next_cur_val = req.restart_value.value_or(updated.start_value);
    next_is_called = false;
  }

  if (next_cur_val < updated.min_value) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "RESTART value ({}) cannot be less than MINVALUE ({})", next_cur_val,
        updated.min_value);
  }
  if (next_cur_val > updated.max_value) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "RESTART value ({}) cannot be greater than MAXVALUE ({})",
        next_cur_val, updated.max_value);
  }

  *out_entry = std::move(updated);
  *out_new_val = next_cur_val;
  *out_new_is_called = next_is_called;
  return Status::Ok();
}

// =============================================================================
// Startup Recovery (`cf_sys`)
// =============================================================================

Status SequenceManager::LoadFromDisk(
    const LoadedIdFloors& floors,
    const ankerl::unordered_dense::map<uint32_t, SequenceCatalogEntry>&
        committed_sequences) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SequenceManager::LoadFromDisk called with null "
                         "RocksEngine");
  }

  auto load_id_counter = [&](ChunkedIdCounter* counter,
                             uint32_t min_floor) -> Status {
    auto val_res = engine_->GetSys(counter->sys_key);
    if (!val_res.ok()) {
      return val_res.status();
    }
    uint32_t persisted = 0;
    if (val_res.value().has_value()) {
      if (!ParseUnsignedDecimalU32(*val_res.value(), &persisted)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "SequenceManager: corrupt cf_sys counter '" +
                std::string(counter->sys_key) + "'");
      }
    }
    const uint32_t effective_next = std::max(min_floor, persisted);
    counter->next_id = effective_next;
    counter->persisted_hwm = persisted;
    return Status::Ok();
  };

  {
    std::lock_guard<std::mutex> id_lock(id_mu_);
    if (Status st = load_id_counter(&table_id_counter_,
                                    std::max<uint32_t>(1, floors.max_table_id + 1));
        !st.ok()) {
      return st;
    }
    if (Status st = load_id_counter(&index_id_counter_,
                                    std::max<uint32_t>(1, floors.max_index_id + 1));
        !st.ok()) {
      return st;
    }
    if (Status st = load_id_counter(&seq_id_counter_,
                                    std::max<uint32_t>(1, floors.max_seq_id + 1));
        !st.ok()) {
      return st;
    }
    if (Status st = load_id_counter(
            &schema_id_counter_,
            std::max<uint32_t>(2, floors.max_schema_id + 1));
        !st.ok()) {
      return st;
    }
    if (Status st = load_id_counter(&view_id_counter_,
                                    std::max<uint32_t>(1, floors.max_view_id + 1));
        !st.ok()) {
      return st;
    }
    if (Status st = load_id_counter(
            &type_id_counter_,
            std::max<uint32_t>(20000, floors.max_type_id + 1));
        !st.ok()) {
      return st;
    }
    if (Status st = load_id_counter(&stat_id_counter_,
                                    std::max<uint32_t>(1, floors.max_stat_id + 1));
        !st.ok()) {
      return st;
    }
  }

  // Load persisted `_rowid` high-water marks (`cf_sys["seq:rowid:<tid>"]`).
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<RowIdSlot>>
      loaded_rowids;
  {
    const std::string_view prefix(kRowIdSeqKeyPrefix);
    auto iter = engine_->NewSysPrefixIterator(prefix);
    for (iter->Seek(prefix); iter->Valid(); iter->Next()) {
      const std::string_view key = iter->Key();
      if (!key.starts_with(prefix)) {
        break;
      }
      uint32_t tid = 0;
      int64_t hwm = 0;
      if (!ParseUnsignedDecimalU32(key.substr(prefix.size()), &tid) ||
          !ParseSignedDecimalI64(iter->Value(), &hwm) || hwm < 0) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "SequenceManager: corrupt _rowid counter '" + std::string(key) +
                "'");
      }
      loaded_rowids.emplace(tid, std::make_shared<RowIdSlot>(hwm + 1, hwm));
    }
    if (Status st = iter->status(); !st.ok()) {
      return st;
    }
  }

  // Load persisted sequence runtime values (`cf_sys["seq_val:<sid>"]`).
  ankerl::unordered_dense::map<uint32_t, std::shared_ptr<SeqSlot>> loaded_seqs;
  {
    const std::string_view prefix(kSeqValKeyPrefix);
    auto iter = engine_->NewSysPrefixIterator(prefix);
    for (iter->Seek(prefix); iter->Valid(); iter->Next()) {
      const std::string_view key = iter->Key();
      if (!key.starts_with(prefix)) {
        break;
      }
      uint32_t sid = 0;
      if (!ParseUnsignedDecimalU32(key.substr(prefix.size()), &sid) ||
          sid == 0) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "SequenceManager: corrupt seq_val key '" + std::string(key) + "'");
      }

      const auto def_it = committed_sequences.find(sid);
      if (def_it == committed_sequences.end()) {
        // Orphaned seq_val for a dropped sequence: ignore safely.
        continue;
      }

      auto val_res = catalog_detail::DeserializeSequenceValueProto(iter->Value());
      if (!val_res.ok()) {
        return val_res.status();
      }
      const auto [last_val, is_called] = val_res.value();
      loaded_seqs.emplace(
          sid, std::make_shared<SeqSlot>(
                   def_it->second,
                   SeqRuntimeState{last_val, is_called, last_val, is_called}));
    }
    if (Status st = iter->status(); !st.ok()) {
      return st;
    }
  }

  // Seed default slots for any committed sequence lacking a persisted seq_val.
  for (const auto& [sid, def] : committed_sequences) {
    if (!loaded_seqs.contains(sid)) {
      loaded_seqs.emplace(
          sid, std::make_shared<SeqSlot>(
                   def, SeqRuntimeState{def.start_value, /*is_called=*/false,
                                        def.start_value,
                                        /*persisted_is_called=*/false}));
    }
  }

  std::lock_guard<std::mutex> lock(mu_);
  rowid_slots_ = std::move(loaded_rowids);
  seq_slots_ = std::move(loaded_seqs);
  return Status::Ok();
}

// =============================================================================
// Chunked Monotonic Object-ID Allocators
// =============================================================================

Result<uint32_t> SequenceManager::AllocateFromCounter(
    ChunkedIdCounter* counter) {
  std::lock_guard<std::mutex> lock(id_mu_);
  if (counter->next_id == std::numeric_limits<uint32_t>::max()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("SequenceManager exhausted uint32_t counter '") +
            counter->sys_key + "'");
  }

  const uint32_t assigned = counter->next_id;
  if (assigned >= counter->persisted_hwm) {
    const uint32_t remaining = std::numeric_limits<uint32_t>::max() - assigned;
    const uint32_t new_hwm = assigned + std::min<uint32_t>(kIdChunkSize, remaining);
    if (Status st =
            engine_->PutSys(counter->sys_key, std::to_string(new_hwm), sync_wal_);
        !st.ok()) {
      return st;
    }
    counter->persisted_hwm = new_hwm;
  }

  counter->next_id = assigned + 1;
  return assigned;
}

Result<uint32_t> SequenceManager::AllocateTableId() {
  return AllocateFromCounter(&table_id_counter_);
}

Result<uint32_t> SequenceManager::AllocateIndexId() {
  return AllocateFromCounter(&index_id_counter_);
}

Result<uint32_t> SequenceManager::AllocateSeqId() {
  return AllocateFromCounter(&seq_id_counter_);
}

Result<uint32_t> SequenceManager::AllocateSchemaId() {
  return AllocateFromCounter(&schema_id_counter_);
}

Result<uint32_t> SequenceManager::AllocateViewId() {
  return AllocateFromCounter(&view_id_counter_);
}

Result<uint32_t> SequenceManager::AllocateTypeId() {
  return AllocateFromCounter(&type_id_counter_);
}

Result<uint32_t> SequenceManager::AllocateStatId() {
  return AllocateFromCounter(&stat_id_counter_);
}

// =============================================================================
// Runtime Operations (`NextVal`, `SetVal`, `AllocateRowId`)
// =============================================================================

std::pair<int64_t, bool> SequenceManager::InspectSequenceRuntime(
    uint32_t seq_id, const SequenceCatalogEntry& visible_def,
    const Transaction* viewer_txn) const {
  if (viewer_txn != nullptr) {
    if (auto staged = viewer_txn->ddl_journal().FindLatestSeqRuntime(seq_id);
        staged.has_value() && !staged->altered_committed_without_restart) {
      return {staged->last_val, staged->is_called};
    }
  }

  std::shared_ptr<SeqSlot> slot;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (const auto it = seq_slots_.find(seq_id); it != seq_slots_.end()) {
      slot = it->second;
    }
  }
  if (slot) {
    std::lock_guard<std::mutex> slot_lock(slot->mu);
    return {slot->rt.cur_val, slot->rt.is_called};
  }
  return {visible_def.start_value, false};
}

Result<int64_t> SequenceManager::NextVal(
    uint32_t seq_id, const SequenceCatalogEntry& visible_def,
    bool exists_committed, Transaction* viewer_txn) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SequenceManager::NextVal called with null "
                         "RocksEngine");
  }

  // 1. If `seq_id` was created or `RESTART`ed inside `viewer_txn`, advance the
  //    transaction's staged runtime state purely in memory (zero disk I/O until
  //    COMMIT, rollbackable across savepoints).
  std::optional<TxnDdlJournal::StagedSeqRuntime> staged;
  if (viewer_txn != nullptr) {
    staged = viewer_txn->ddl_journal().FindLatestSeqRuntime(seq_id);
    if (!exists_committed ||
        (staged.has_value() && !staged->altered_committed_without_restart)) {
      const int64_t cur_val =
          staged.has_value() ? staged->last_val : visible_def.start_value;
      const bool cur_called = staged.has_value() ? staged->is_called : false;

      auto step = ComputeNextSequenceValue(visible_def, cur_val, cur_called);
      if (!step.ok()) {
        return step.status();
      }
      const int64_t next_val = step.value().first;
      viewer_txn->ddl_journal().RecordSeqRuntime(
          seq_id, next_val, /*is_called=*/true,
          staged.has_value() ? staged->is_reset : false,
          /*altered_committed_without_restart=*/false);
      return next_val;
    }
  }

  // 2. Committed sequence: look up the live `SeqSlot` without lazy creation so
  //    a concurrent `DROP SEQUENCE` that already erased `seq_slots_[seq_id]`
  //    can never be resurrected.
  std::shared_ptr<SeqSlot> slot;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = seq_slots_.find(seq_id);
    if (it == seq_slots_.end() || it->second == nullptr) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "sequence with id " + std::to_string(seq_id) + " does not exist");
    }
    slot = it->second;
  }

  std::lock_guard<std::mutex> slot_lock(slot->mu);
  if (slot->dropped) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "sequence with id " + std::to_string(seq_id) + " does not exist");
  }

  // 3. Determine the effective sequence definition: ONLY use `visible_def` when
  //    `viewer_txn` explicitly altered THIS sequence without `RESTART`; never
  //    fall back to unlocked `visible_def` for unrelated DDL in `viewer_txn`.
  const bool altered_this_seq_without_restart =
      staged.has_value() && staged->altered_committed_without_restart;
  const SequenceCatalogEntry& eff_def =
      altered_this_seq_without_restart ? visible_def : slot->def;
  SeqRuntimeState& rt = slot->rt;

  auto step = ComputeNextSequenceValue(eff_def, rt.cur_val, rt.is_called);
  if (!step.ok()) {
    return step.status();
  }
  const int64_t next_val = step.value().first;
  const bool wrapped = step.value().second;

  // If an uncommitted `ALTER SEQUENCE` widened bounds or flipped direction such
  // that `next_val` lies OUTSIDE committed `slot->def.[min_value, max_value]`,
  // stage the runtime in `ddl_journal()` instead of mutating `slot->rt` /
  // `cf_sys`, so `ROLLBACK` cannot leave committed runtime permanently out of
  // bounds of `slot->def`. Otherwise advance `slot->rt` non-transactionally
  // (preserving RockSQL's non-transactional `nextval()` contract on rollback).
  if (altered_this_seq_without_restart &&
      (next_val < slot->def.min_value || next_val > slot->def.max_value)) {
    viewer_txn->ddl_journal().RecordSeqRuntime(
        seq_id, next_val, /*is_called=*/true, /*is_reset=*/true,
        /*altered_committed_without_restart=*/false);
    return next_val;
  }

  const bool needs_flush =
      !rt.persisted_is_called || wrapped ||
      (eff_def.increment > 0 && next_val > rt.persisted_hwm) ||
      (eff_def.increment < 0 && next_val < rt.persisted_hwm);
  if (needs_flush) {
    // Clamp chunk HWM inside committed `slot->def` bounds when advancing under
    // an uncommitted `ALTER SEQUENCE`, so `ROLLBACK` + crash recovery never
    // reloads an out-of-bounds persisted HWM.
    int64_t new_hwm = ComputeSequenceChunkHwm(eff_def, next_val);
    if (altered_this_seq_without_restart) {
      new_hwm = std::clamp(new_hwm, slot->def.min_value, slot->def.max_value);
    }
    auto val_pb =
        catalog_detail::SerializeSequenceValueProto(new_hwm, /*is_called=*/true);
    if (!val_pb.ok()) {
      return val_pb.status();
    }
    if (Status st = engine_->PutSys(SeqValKey(seq_id), val_pb.value(), sync_wal_);
        !st.ok()) {
      return st;
    }
    rt.persisted_hwm = new_hwm;
    rt.persisted_is_called = true;
  }

  rt.cur_val = next_val;
  rt.is_called = true;
  return next_val;
}

Status SequenceManager::SetVal(uint32_t seq_id,
                               const SequenceCatalogEntry& visible_def,
                               bool exists_committed, int64_t val,
                               bool is_called, Transaction* viewer_txn) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SequenceManager::SetVal called with null RocksEngine");
  }

  // 1. If `seq_id` was created or `RESTART`ed inside `viewer_txn`, validate
  //    against `visible_def` and stage in `ddl_journal()`.
  std::optional<TxnDdlJournal::StagedSeqRuntime> staged;
  if (viewer_txn != nullptr) {
    staged = viewer_txn->ddl_journal().FindLatestSeqRuntime(seq_id);
    if (!exists_committed ||
        (staged.has_value() && !staged->altered_committed_without_restart)) {
      if (val < visible_def.min_value || val > visible_def.max_value) {
        return Status::Errorf(
            SqlState::NUMERIC_OUT_OF_RANGE,
            "setval: value {} is out of bounds for sequence \"{}\" ({}..{})",
            val, visible_def.seq_name, visible_def.min_value,
            visible_def.max_value);
      }
      viewer_txn->ddl_journal().RecordSeqRuntime(
          seq_id, val, is_called, /*is_reset=*/true,
          /*altered_committed_without_restart=*/false);
      return Status::Ok();
    }
  }

  // 2. Committed sequence: look up without lazy resurrection.
  std::shared_ptr<SeqSlot> slot;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = seq_slots_.find(seq_id);
    if (it == seq_slots_.end() || it->second == nullptr) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "sequence with id " + std::to_string(seq_id) + " does not exist");
    }
    slot = it->second;
  }

  std::lock_guard<std::mutex> slot_lock(slot->mu);
  if (slot->dropped) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "sequence with id " + std::to_string(seq_id) + " does not exist");
  }

  const bool altered_this_seq_without_restart =
      staged.has_value() && staged->altered_committed_without_restart;
  const SequenceCatalogEntry& eff_def =
      altered_this_seq_without_restart ? visible_def : slot->def;
  if (val < eff_def.min_value || val > eff_def.max_value) {
    return Status::Errorf(
        SqlState::NUMERIC_OUT_OF_RANGE,
        "setval: value {} is out of bounds for sequence \"{}\" ({}..{})", val,
        eff_def.seq_name, eff_def.min_value, eff_def.max_value);
  }

  // If `val` lies outside committed `slot->def.[min_value, max_value]` (valid
  // only under an uncommitted `ALTER SEQUENCE`), stage in `ddl_journal()` so
  // `ROLLBACK` cannot persist an out-of-bounds runtime value into `cf_sys`.
  if (altered_this_seq_without_restart &&
      (val < slot->def.min_value || val > slot->def.max_value)) {
    viewer_txn->ddl_journal().RecordSeqRuntime(
        seq_id, val, is_called, /*is_reset=*/true,
        /*altered_committed_without_restart=*/false);
    return Status::Ok();
  }

  auto val_pb = catalog_detail::SerializeSequenceValueProto(val, is_called);
  if (!val_pb.ok()) {
    return val_pb.status();
  }
  if (Status st = engine_->PutSys(SeqValKey(seq_id), val_pb.value(), sync_wal_);
      !st.ok()) {
    return st;
  }

  slot->rt = SeqRuntimeState{val, is_called, val, is_called};
  return Status::Ok();
}

Result<int64_t> SequenceManager::AllocateRowId(uint32_t table_id,
                                               bool exists_committed,
                                               Transaction* viewer_txn) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SequenceManager::AllocateRowId called with null "
                         "RocksEngine");
  }

  // Uncommitted keyless table created inside `viewer_txn`: stage monotonic
  // `_rowid` purely in memory so aborted `CREATE TABLE` leaves zero `cf_sys`
  // residue.
  if (!exists_committed && viewer_txn != nullptr) {
    return viewer_txn->ddl_journal().AllocateStagedRowId(table_id);
  }

  std::shared_ptr<RowIdSlot> slot;
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto& entry_slot = rowid_slots_[table_id];
    if (!entry_slot) {
      entry_slot = std::make_shared<RowIdSlot>(1, 0);
    }
    slot = entry_slot;
  }

  std::lock_guard<std::mutex> slot_lock(slot->mu);
  if (slot->dropped) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "table with id " + std::to_string(table_id) + " does not exist");
  }

  if (slot->next_id > slot->persisted_hwm) {
    const int64_t new_hwm = slot->persisted_hwm + kRowIdChunkSize;
    if (Status st = engine_->PutSys(RowIdKey(table_id), std::to_string(new_hwm),
                                    sync_wal_);
        !st.ok()) {
      return st;
    }
    slot->persisted_hwm = new_hwm;
  }

  const int64_t allocated = slot->next_id;
  ++slot->next_id;
  return allocated;
}

// =============================================================================
// Barrier DDL Commit Locking & Staging
// =============================================================================

SequenceManager::CommitLockGuard SequenceManager::AcquireCommitLocks(
    const std::vector<CommitLockGuard::SeqCommitOp>& seq_ops,
    const std::vector<uint32_t>& dropped_committed_table_ids) {
  CommitLockGuard guard;
  guard.mgr_ = this;

  std::vector<uint32_t> sorted_rowids = dropped_committed_table_ids;
  std::sort(sorted_rowids.begin(), sorted_rowids.end());
  sorted_rowids.erase(std::unique(sorted_rowids.begin(), sorted_rowids.end()),
                      sorted_rowids.end());

  std::vector<uint32_t> sorted_seqs;
  sorted_seqs.reserve(seq_ops.size());
  for (const auto& op : seq_ops) {
    if (op.existed_committed) {
      sorted_seqs.push_back(op.seq_id);
    }
  }
  std::sort(sorted_seqs.begin(), sorted_seqs.end());
  sorted_seqs.erase(std::unique(sorted_seqs.begin(), sorted_seqs.end()),
                    sorted_seqs.end());

  // Fetch all affected slots under `mu_` first, release `mu_`, then lock all
  // `RowIdSlot::mu` in ascending `table_id` order followed by all `SeqSlot::mu`
  // in ascending `seq_id` order.
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (uint32_t tid : sorted_rowids) {
      if (const auto it = rowid_slots_.find(tid);
          it != rowid_slots_.end() && it->second != nullptr) {
        guard.locked_rowid_slots_.emplace_back(tid, it->second);
      }
    }
    for (uint32_t sid : sorted_seqs) {
      auto& slot_ptr = seq_slots_[sid];
      if (!slot_ptr) {
        for (const auto& op : seq_ops) {
          if (op.seq_id == sid) {
            slot_ptr = std::make_shared<SeqSlot>(
                op.prev_def,
                SeqRuntimeState{op.prev_def.start_value, /*is_called=*/false,
                                op.prev_def.start_value,
                                /*persisted_is_called=*/false});
            break;
          }
        }
      }
      if (slot_ptr) {
        guard.locked_seq_slots_.emplace_back(sid, slot_ptr);
      }
    }
  }

  guard.rowid_locks_.reserve(guard.locked_rowid_slots_.size());
  for (auto& [tid, slot] : guard.locked_rowid_slots_) {
    (void)tid;
    guard.rowid_locks_.emplace_back(slot->mu);
  }
  guard.seq_locks_.reserve(guard.locked_seq_slots_.size());
  for (auto& [sid, slot] : guard.locked_seq_slots_) {
    (void)sid;
    guard.seq_locks_.emplace_back(slot->mu);
  }

  return guard;
}

Status SequenceManager::CommitLockGuard::ValidateAndStageSysWrites(
    const std::vector<SeqCommitOp>& seq_ops,
    const std::vector<uint32_t>& dropped_committed_table_ids,
    const std::vector<std::pair<uint32_t, int64_t>>& surviving_rowid_hwms,
    StorageWriteBatch* batch) {
  if (batch == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SequenceManager::ValidateAndStageSysWrites null "
                         "batch");
  }

  auto find_locked_seq = [&](uint32_t sid) -> std::shared_ptr<SeqSlot> {
    for (const auto& [id, slot] : locked_seq_slots_) {
      if (id == sid) {
        return slot;
      }
    }
    return nullptr;
  };

  // 1. Validate and stage sequence runtime values (`cf_sys["seq_val:<sid>"]`).
  for (const SeqCommitOp& op : seq_ops) {
    if (op.is_delete) {
      if (op.existed_committed) {
        batch->DeleteSys(SeqValKey(op.seq_id));
        PreparedSeqApply apply;
        apply.seq_id = op.seq_id;
        apply.is_delete = true;
        prepared_seq_applies_.push_back(std::move(apply));
      }
      continue;
    }

    PreparedSeqApply apply;
    apply.seq_id = op.seq_id;
    apply.is_delete = false;
    apply.new_def = op.new_def;

    if (op.has_staged_runtime) {
      auto val_pb = catalog_detail::SerializeSequenceValueProto(
          op.staged_last_val, op.staged_is_called);
      if (!val_pb.ok()) {
        return val_pb.status();
      }
      batch->PutSys(SeqValKey(op.seq_id), val_pb.value());
      apply.update_rt = true;
      apply.new_cur_val = op.staged_last_val;
      apply.new_is_called = op.staged_is_called;
      apply.new_hwm = op.staged_last_val;
      apply.new_persisted_is_called = op.staged_is_called;
    } else if (!op.existed_committed) {
      // Newly created sequence never invoked before commit: persist initial
      // `(start_value, is_called = false)`.
      auto val_pb = catalog_detail::SerializeSequenceValueProto(
          op.new_def.start_value, /*is_called=*/false);
      if (!val_pb.ok()) {
        return val_pb.status();
      }
      batch->PutSys(SeqValKey(op.seq_id), val_pb.value());
      apply.update_rt = true;
      apply.new_cur_val = op.new_def.start_value;
      apply.new_is_called = false;
      apply.new_hwm = op.new_def.start_value;
      apply.new_persisted_is_called = false;
    } else if (auto slot = find_locked_seq(op.seq_id); slot != nullptr) {
      // Pre-existing committed sequence altered WITHOUT `RESTART`: re-validate
      // locked live `cur_val` unconditionally (even when `is_called == false`,
      // matching `ApplyAlterSequenceOptions`) against new `[min_value,
      // max_value]` and flush `seq_val` whenever increment direction flipped or
      // `persisted_hwm` fell outside the tightened bounds.
      const SeqRuntimeState& live_rt = slot->rt;
      if (live_rt.cur_val < op.new_def.min_value ||
          live_rt.cur_val > op.new_def.max_value) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "current value ({}) of sequence \"{}\" is out of bounds ({}..{})",
            live_rt.cur_val, op.new_def.seq_name, op.new_def.min_value,
            op.new_def.max_value);
      }

      const bool dir_flipped =
          (op.prev_def.increment > 0) != (op.new_def.increment > 0);
      if (dir_flipped || live_rt.persisted_hwm < op.new_def.min_value ||
          live_rt.persisted_hwm > op.new_def.max_value) {
        auto val_pb = catalog_detail::SerializeSequenceValueProto(
            live_rt.cur_val, live_rt.is_called);
        if (!val_pb.ok()) {
          return val_pb.status();
        }
        batch->PutSys(SeqValKey(op.seq_id), val_pb.value());
        apply.update_rt = true;
        apply.new_cur_val = live_rt.cur_val;
        apply.new_is_called = live_rt.is_called;
        apply.new_hwm = live_rt.cur_val;
        apply.new_persisted_is_called = live_rt.is_called;
      }
    }

    prepared_seq_applies_.push_back(std::move(apply));
  }

  // 2. Stage `_rowid` deletions for dropped committed tables.
  for (uint32_t tid : dropped_committed_table_ids) {
    batch->DeleteSys(RowIdKey(tid));
    prepared_dropped_rowids_.push_back(tid);
  }

  // 3. Stage chunk-aligned `_rowid` HWMs for surviving uncommitted keyless
  //    tables that allocated at least one `_rowid` inside the transaction.
  for (const auto& [tid, next_rowid] : surviving_rowid_hwms) {
    if (next_rowid <= 1) {
      continue;
    }
    const int64_t hwm = RoundUpRowIdHwm(next_rowid);
    batch->PutSys(RowIdKey(tid), std::to_string(hwm));
    prepared_new_rowids_.push_back(PreparedNewRowId{tid, next_rowid, hwm});
  }

  return Status::Ok();
}

void SequenceManager::CommitLockGuard::ApplyCommitted() {
  if (mgr_ == nullptr) {
    return;
  }

  // Mark dropped slots while their per-slot mutexes are still held so any
  // concurrent thread waiting on `slot->mu` immediately observes `dropped =
  // true` and returns `42P01`.
  for (auto& [tid, slot] : locked_rowid_slots_) {
    if (std::find(prepared_dropped_rowids_.begin(),
                  prepared_dropped_rowids_.end(),
                  tid) != prepared_dropped_rowids_.end()) {
      slot->dropped = true;
    }
  }

  auto find_locked_seq = [&](uint32_t sid) -> std::shared_ptr<SeqSlot> {
    for (const auto& [id, slot] : locked_seq_slots_) {
      if (id == sid) {
        return slot;
      }
    }
    return nullptr;
  };

  std::vector<PreparedSeqApply> new_seq_inserts;
  for (const PreparedSeqApply& apply : prepared_seq_applies_) {
    if (auto slot = find_locked_seq(apply.seq_id); slot != nullptr) {
      if (apply.is_delete) {
        slot->dropped = true;
      } else {
        slot->def = apply.new_def;
        if (apply.update_rt) {
          slot->rt = SeqRuntimeState{
              apply.new_cur_val,
              apply.new_is_called,
              apply.new_hwm,
              apply.new_persisted_is_called,
          };
        }
      }
    } else if (!apply.is_delete) {
      new_seq_inserts.push_back(apply);
    }
  }

  // Release per-slot locks BEFORE acquiring `mgr_->mu_` to respect the strict
  // global lock order `mu_ -> slot->mu`! Because dropped slots already have
  // `dropped = true` and updated slots already have their new `def`/`rt`, no
  // waiter can observe stale state between unlock and map cleanup.
  seq_locks_.clear();
  rowid_locks_.clear();

  std::lock_guard<std::mutex> lock(mgr_->mu_);
  for (uint32_t tid : prepared_dropped_rowids_) {
    mgr_->rowid_slots_.erase(tid);
  }
  for (const PreparedNewRowId& nr : prepared_new_rowids_) {
    mgr_->rowid_slots_[nr.table_id] =
        std::make_shared<RowIdSlot>(nr.next_id, nr.persisted_hwm);
  }
  for (const PreparedSeqApply& apply : prepared_seq_applies_) {
    if (apply.is_delete) {
      mgr_->seq_slots_.erase(apply.seq_id);
    }
  }
  for (const PreparedSeqApply& apply : new_seq_inserts) {
    mgr_->seq_slots_[apply.seq_id] = std::make_shared<SeqSlot>(
        apply.new_def, SeqRuntimeState{apply.new_cur_val, apply.new_is_called,
                                       apply.new_hwm,
                                       apply.new_persisted_is_called});
  }
}

}  // namespace rocksql
