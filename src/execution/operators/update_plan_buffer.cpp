// =============================================================================
// execution/operators/update_plan_buffer.cpp — Spillable Update Plan Buffer
// =============================================================================

#include "execution/operators/update_plan_buffer.hpp"

#include <fmt/format.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "execution/inline_index_eval.hpp"
#include "execution/spill_telemetry.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// Under RocksDB UDT, `TxnWriteBuffer::BufferDelete()` stores an empty value
// (0 bytes); matching `TxnWriteBuffer::EntryEstimatedBytes` (`key.size() +
// val.size() + sizeof(uint64_t)`) keeps projected write-cap accounting exact.
constexpr size_t kTombstoneValBytes = 0;
constexpr size_t kSetNodeOverheadBytes = 64;
constexpr size_t kPlanOverheadBytes = 128;
constexpr size_t kIndexRecPairOverheadBytes = 64;
constexpr uint32_t kPkConstraintTag = std::numeric_limits<uint32_t>::max();

void AppendU32Le(uint32_t value, std::string* dst) {
  const uint8_t bytes[4] = {
      static_cast<uint8_t>(value & 0xFFU),
      static_cast<uint8_t>((value >> 8) & 0xFFU),
      static_cast<uint8_t>((value >> 16) & 0xFFU),
      static_cast<uint8_t>((value >> 24) & 0xFFU),
  };
  dst->append(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

std::string EncodeU32Le(uint32_t value) {
  std::string out;
  out.reserve(sizeof(uint32_t));
  AppendU32Le(value, &out);
  return out;
}

uint32_t DecodeU32Le(const char* src) noexcept {
  const auto* p = reinterpret_cast<const uint8_t*>(src);
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

void AppendU64Le(uint64_t value, std::string* dst) {
  uint8_t bytes[8];
  for (size_t i = 0; i < 8; ++i) {
    bytes[i] = static_cast<uint8_t>((value >> (i * 8)) & 0xFFU);
  }
  dst->append(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

uint64_t DecodeU64Le(const char* src) noexcept {
  const auto* p = reinterpret_cast<const uint8_t*>(src);
  uint64_t value = 0;
  for (size_t i = 0; i < 8; ++i) {
    value |= static_cast<uint64_t>(p[i]) << (i * 8);
  }
  return value;
}

uint32_t ReadU32Be(const char* src) noexcept {
  const auto* p = reinterpret_cast<const uint8_t*>(src);
  return (static_cast<uint32_t>(p[0]) << 24) |
         (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

Status AppendLengthPrefixed(std::string_view bytes, std::string* dst) {
  if (bytes.size() > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalUpdate spill record field exceeds uint32 length limit");
  }
  AppendU32Le(static_cast<uint32_t>(bytes.size()), dst);
  dst->append(bytes);
  return Status::Ok();
}

Status ReadLengthPrefixed(std::string_view payload, size_t* pos,
                          std::string* out) {
  if (*pos + sizeof(uint32_t) > payload.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "corrupted PhysicalUpdate plan spill record: truncated length");
  }
  const uint32_t len = DecodeU32Le(payload.data() + *pos);
  *pos += sizeof(uint32_t);
  if (*pos + len > payload.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "corrupted PhysicalUpdate plan spill record: truncated payload");
  }
  out->assign(payload.data() + *pos, len);
  *pos += len;
  return Status::Ok();
}

}  // namespace

PhysicalUpdate::UpdatePlanBuffer::UpdatePlanBuffer(
    const TableCatalogEntry* table, Transaction* txn, bool modifies_pk,
    std::span<const size_t> affected_index_indices,
    SpillCompressionCodec spill_compression, const ExecContext* exec_ctx,
    std::span<const CompiledInlineIndex> inline_indexes,
    std::span<const LogicalType> user_schema_types)
    : tracker_(MakeOperatorPool(
          exec_ctx, (txn != nullptr) ? txn->spill_config().spill_bytes : 0u,
          (txn != nullptr && txn->spill_config().spill_bytes > 0u))),
      spill_scratch_pool_(MakeOperatorPool(exec_ctx, /*work_mem_bytes=*/0,
                                           /*is_spillable=*/false)),
      table_(table),
      txn_(txn),
      exec_ctx_(exec_ctx),
      modifies_pk_(modifies_pk),
      affected_index_indices_(affected_index_indices.begin(),
                              affected_index_indices.end()),
      inline_indexes_(inline_indexes),
      user_schema_types_(user_schema_types) {
  for (size_t j = 0; j < affected_index_indices_.size(); ++j) {
    const IndexCatalogEntry& idx = table_->indexes[affected_index_indices_[j]];
    if (idx.is_unique) {
      unique_affected_positions_.push_back(j);
    }
    if (idx.IsGin()) {
      has_affected_gin_indexes_ = true;
    }
  }

  const TxnBufferConfig& cfg = txn_->spill_config();
  spill_bytes_ = cfg.spill_bytes;
  max_write_bytes_ = cfg.max_write_bytes;

  const uint64_t tid = txn_->txn_id();
  SpillEngine* engine = SpillEngineForExec(exec_ctx);
  plans_spill_.Configure(cfg.spill_dir, fmt::format("upd_{}_plans", tid),
                         spill_compression, engine, &spill_scratch_pool_);
  vacated_spill_.Configure(cfg.spill_dir, fmt::format("upd_{}_vacated", tid),
                           engine, &spill_scratch_pool_);
  target_spill_.Configure(cfg.spill_dir, fmt::format("upd_{}_targets", tid),
                          engine, &spill_scratch_pool_);
}

PhysicalUpdate::UpdatePlanBuffer::~UpdatePlanBuffer() noexcept {
  Reset();
}

Status PhysicalUpdate::UpdatePlanBuffer::Append(
    std::span<const Value> old_row, std::span<const Value> new_row,
    std::vector<Value>* old_pk_vals, std::vector<Value>* new_pk_vals,
    std::span<const Value> extra_returning_vals, std::string_view old_raw_row,
    std::span<const PreservedToastCell> preserved_toast,
    std::span<const std::string> old_blob_keys_to_delete,
    uint64_t epq_commit_ts) {
  RowMutationPlan plan;
  plan.old_pk_key =
      detail::EncodePkFromRowValues(*table_, old_row, old_pk_vals);
  plan.new_pk_key =
      detail::EncodePkFromRowValues(*table_, new_row, new_pk_vals);

  auto enc_new_res = detail::EncodeTableRowWithToastAndStageBlobs(
      *table_, new_row, txn_, preserved_toast);
  if (!enc_new_res.ok()) {
    return enc_new_res.status();
  }
  plan.new_encoded_row = std::move(enc_new_res).value();
  plan.epq_commit_ts = epq_commit_ts;
  plan.old_blob_keys_to_delete.assign(old_blob_keys_to_delete.begin(),
                                      old_blob_keys_to_delete.end());

  if (has_affected_gin_indexes_) {
    // Store the compact old row (preserving TOAST pointers verbatim when
    // `old_raw_row` is provided) only when an affected GIN index needs to
    // compute posting diffs/tombstones in `FinalizeSlowPath()`, avoiding
    // materializing wide GIN posting keys or detoasted blobs inside spill files.
    if (!old_raw_row.empty()) {
      plan.old_encoded_row.assign(old_raw_row.data(), old_raw_row.size());
    } else {
      plan.old_encoded_row =
          RowCodec::EncodeLiveRow(table_->schema_version, old_row);
    }
  }

  // Preserve joined `FROM` column values alongside the staged mutation plan so
  // `FinalizeSlowPath()` can decode and emit them into `RETURNING` even after
  // `plans_mem_` spills to disk.
  if (!extra_returning_vals.empty()) {
    plan.returning_extra_encoded =
        RowCodec::EncodeLiveRow(/*schema_version=*/0, extra_returning_vals);
  }

  uint64_t delta_projected_bytes = 0;
  if (plan.old_pk_key != plan.new_pk_key) {
    delta_projected_bytes +=
        plan.old_pk_key.size() + kTombstoneValBytes + sizeof(uint64_t);
  }
  delta_projected_bytes +=
      plan.new_pk_key.size() + plan.new_encoded_row.size() + sizeof(uint64_t);
  for (const std::string& old_blob_key : plan.old_blob_keys_to_delete) {
    delta_projected_bytes +=
        old_blob_key.size() + kTombstoneValBytes + sizeof(uint64_t);
  }

  const uint32_t write_sid = table_->effective_storage_id();
  txn_->RecordStorageTableMapping(write_sid, table_->table_id);
  const size_t k = affected_index_indices_.size();
  plan.old_idx.reserve(k);
  plan.new_idx.reserve(k);
  DataChunk reusable_chunk;
  for (size_t j = 0; j < k; ++j) {
    const IndexCatalogEntry& idx = table_->indexes[affected_index_indices_[j]];
    if (idx.IsGin()) {
      // GIN indexes are non-unique and maintain posting keys directly from
      // `old_encoded_row` / `new_encoded_row` during `FinalizeSlowPath()`.
      plan.old_idx.push_back(std::nullopt);
      plan.new_idx.push_back(std::nullopt);
      continue;
    }
    std::optional<detail::EncodedIndexRecord> old_opt;
    std::optional<detail::EncodedIndexRecord> new_opt;

    if (const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(inline_indexes_, idx.index_id);
        compiled != nullptr && !compiled->IsPlainBtree()) {
      auto old_res = EvalBtreeIndexRecord(*compiled, write_sid,
                                          user_schema_types_, old_row,
                                          *old_pk_vals, exec_ctx_,
                                          &reusable_chunk);
      if (!old_res.ok()) {
        return old_res.status();
      }
      auto new_res = EvalBtreeIndexRecord(*compiled, write_sid,
                                          user_schema_types_, new_row,
                                          *new_pk_vals, exec_ctx_,
                                          &reusable_chunk);
      if (!new_res.ok()) {
        return new_res.status();
      }
      old_opt = std::move(old_res).value();
      new_opt = std::move(new_res).value();
    } else {
      old_opt = detail::EncodeIndexRecordFromRow(write_sid, idx, old_row,
                                                 *old_pk_vals);
      new_opt = detail::EncodeIndexRecordFromRow(write_sid, idx, new_row,
                                                 *new_pk_vals);
    }

    if (old_opt.has_value() && !new_opt.has_value()) {
      delta_projected_bytes +=
          old_opt->key.size() + kTombstoneValBytes + sizeof(uint64_t);
    } else if (!old_opt.has_value() && new_opt.has_value()) {
      delta_projected_bytes +=
          new_opt->key.size() + new_opt->val.size() + sizeof(uint64_t);
    } else if (old_opt.has_value() && new_opt.has_value()) {
      if (old_opt->key != new_opt->key) {
        delta_projected_bytes +=
            old_opt->key.size() + kTombstoneValBytes + sizeof(uint64_t);
        delta_projected_bytes +=
            new_opt->key.size() + new_opt->val.size() + sizeof(uint64_t);
      } else if (old_opt->val != new_opt->val) {
        delta_projected_bytes +=
            new_opt->key.size() + new_opt->val.size() + sizeof(uint64_t);
      }
    }

    plan.old_idx.push_back(std::move(old_opt));
    plan.new_idx.push_back(std::move(new_opt));
  }

  // Fail fast in Consume() before spilling unbounded upd_*.spill files or
  // locking further rows if projected Phase C1+C2 writes exceed
  // `txn_max_write_bytes`.
  if (max_write_bytes_ > 0) {
    const uint64_t base_bytes = txn_->write_buffer_estimated_bytes();
    if (base_bytes > max_write_bytes_ ||
        projected_write_bytes_ > max_write_bytes_ - base_bytes ||
        delta_projected_bytes >
            max_write_bytes_ - base_bytes - projected_write_bytes_) {
      return Status::Errorf(SqlState::CONFIGURATION_LIMIT_EXCEEDED,
                            "transaction write buffer exceeded "
                            "txn_max_write_bytes limit ({} bytes)",
                            max_write_bytes_);
    }
  }

  // Keep `tracker_` synchronized even on early `UNIQUE_VIOLATION` returns
  // after inserting into `target_mem_`.
  struct SyncGuard {
    UpdatePlanBuffer* self;
    ~SyncGuard() noexcept { self->SyncTracker(); }
  } sync_guard{this};

  // Catch intra-run duplicate target PKs / non-NULL unique index keys
  // immediately via `std::set::insert` (`23505`). Cross-run duplicates across
  // spilled runs are caught in `FlushTargets()` compaction (if >= 16 runs)
  // and in `Finalize()` Step B0 before locking destination PKs.
  if (modifies_pk_) {
    if (!target_mem_.insert(plan.new_pk_key).second) {
      return Status::Error(SqlState::UNIQUE_VIOLATION,
                           "duplicate key value violates unique constraint \"" +
                               table_->table_name + "_pkey\"");
    }
    target_mem_bytes_ += kSetNodeOverheadBytes + plan.new_pk_key.size();
  }

  for (size_t j : unique_affected_positions_) {
    const std::optional<detail::EncodedIndexRecord>& new_opt = plan.new_idx[j];
    if (!new_opt.has_value() || !new_opt->is_unique_non_null) {
      continue;
    }
    if (!target_mem_.insert(new_opt->key).second) {
      const IndexCatalogEntry& idx =
          table_->indexes[affected_index_indices_[j]];
      return Status::Error(SqlState::UNIQUE_VIOLATION,
                           "duplicate key value violates unique constraint \"" +
                               idx.index_name + "\"");
    }
    target_mem_bytes_ += kSetNodeOverheadBytes + new_opt->key.size();
  }

  if (plan.old_pk_key != plan.new_pk_key) {
    if (vacated_mem_.insert(plan.old_pk_key).second) {
      vacated_mem_bytes_ += kSetNodeOverheadBytes + plan.old_pk_key.size();
    }
  }
  for (size_t j = 0; j < k; ++j) {
    const std::optional<detail::EncodedIndexRecord>& old_opt = plan.old_idx[j];
    const std::optional<detail::EncodedIndexRecord>& new_opt = plan.new_idx[j];
    if (old_opt.has_value() &&
        (!new_opt.has_value() || old_opt->key != new_opt->key)) {
      if (vacated_mem_.insert(old_opt->key).second) {
        vacated_mem_bytes_ += kSetNodeOverheadBytes + old_opt->key.size();
      }
    }
  }

  plans_mem_bytes_ += ComputePlanMemBytes(plan);
  plans_mem_.push_back(std::move(plan));
  projected_write_bytes_ += delta_projected_bytes;
  ++row_count_;
  SyncTracker();

  return MaybeSpill();
}

Status PhysicalUpdate::UpdatePlanBuffer::CheckIntraStatementDuplicates() const {
  if (!target_spill_.HasRuns()) {
    return Status::Ok();
  }

  class SetMemorySource final : public SpillMergeCursor::MemorySource {
   public:
    explicit SetMemorySource(const std::set<std::string, std::less<>>& set)
        : it_(set.begin()), end_(set.end()) {}

    [[nodiscard]] bool Valid() const noexcept override { return it_ != end_; }
    [[nodiscard]] std::string_view Key() const noexcept override {
      return *it_;
    }
    void Next() override { ++it_; }

   private:
    std::set<std::string, std::less<>>::const_iterator it_;
    std::set<std::string, std::less<>>::const_iterator end_;
  };

  SetMemorySource mem_src(target_mem_);
  SpillMergeCursor cursor(target_spill_, MergeOrder::OLDEST_FIRST, {}, {},
                          &mem_src);
  if (!cursor.status().ok()) {
    return cursor.status();
  }

  bool has_prev = false;
  std::string prev_key;

  while (cursor.Valid()) {
    const std::string_view key = cursor.Key();
    if (has_prev && key == prev_key) {
      return BuildUniqueViolationFromTag(ConstraintTagForKey(key));
    }

    // Materialize `key` BEFORE advancing `cursor`, since `RunCursor::Next()`
    // overwrites `cur_key_` in place.
    prev_key.assign(key.data(), key.size());
    has_prev = true;
    cursor.Next();
  }

  return cursor.status();
}

Result<bool> PhysicalUpdate::UpdatePlanBuffer::VacatedContains(
    std::string_view key) const {
  if (vacated_mem_.contains(key)) {
    return true;
  }
  if (!vacated_spill_.HasRuns()) {
    return false;
  }
  return vacated_spill_.Contains(key);
}

void PhysicalUpdate::UpdatePlanBuffer::Reset() noexcept {
  plans_mem_.clear();
  plans_mem_bytes_ = 0;
  vacated_mem_.clear();
  vacated_mem_bytes_ = 0;
  target_mem_.clear();
  target_mem_bytes_ = 0;
  projected_write_bytes_ = 0;
  row_count_ = 0;
  plans_spill_.Reset();
  vacated_spill_.Reset();
  target_spill_.Reset();
  SyncTracker();
}

void PhysicalUpdate::UpdatePlanBuffer::SyncTracker() noexcept {
  const uint64_t want = static_cast<uint64_t>(ResidentMemBytes());
  const uint64_t cur = tracker_.UsedBytes();
  if (want > cur) {
    tracker_.Reserve(want - cur);
  } else if (cur > want) {
    tracker_.Release(cur - want);
  }
}

size_t PhysicalUpdate::UpdatePlanBuffer::ComputePlanMemBytes(
    const RowMutationPlan& plan) noexcept {
  size_t bytes = kPlanOverheadBytes + plan.old_pk_key.size() +
                 plan.new_pk_key.size() + plan.old_encoded_row.size() +
                 plan.new_encoded_row.size() +
                 plan.returning_extra_encoded.size();
  for (size_t j = 0; j < plan.old_idx.size(); ++j) {
    bytes += kIndexRecPairOverheadBytes;
    if (plan.old_idx[j].has_value()) {
      bytes += plan.old_idx[j]->key.size() + plan.old_idx[j]->val.size();
    }
    if (plan.new_idx[j].has_value()) {
      bytes += plan.new_idx[j]->key.size() + plan.new_idx[j]->val.size();
    }
  }
  for (const std::string& old_blob_key : plan.old_blob_keys_to_delete) {
    bytes += sizeof(std::string) + old_blob_key.size();
  }
  return bytes;
}

// Table PK keys (`0x01...`) and each index's keys (`0x02 + tid + iid...`)
// occupy disjoint keyspace prefixes, letting one `SortedSpillFile` hold all
// target keys while still reporting the exact violated constraint name.
uint32_t PhysicalUpdate::UpdatePlanBuffer::ConstraintTagForKey(
    std::string_view key) const noexcept {
  if (!key.empty() && static_cast<uint8_t>(key[0]) == KeyCodec::kTablePrefix) {
    return kPkConstraintTag;
  }
  if (key.size() >= 9 &&
      static_cast<uint8_t>(key[0]) == KeyCodec::kIndexPrefix) {
    const uint32_t index_id = ReadU32Be(key.data() + 5);
    for (size_t idx_i = 0; idx_i < table_->indexes.size(); ++idx_i) {
      if (table_->indexes[idx_i].index_id == index_id) {
        return static_cast<uint32_t>(idx_i);
      }
    }
  }
  return kPkConstraintTag;
}

Status PhysicalUpdate::UpdatePlanBuffer::BuildUniqueViolationFromTag(
    uint32_t tag) const {
  if (tag == kPkConstraintTag) {
    return Status::Error(SqlState::UNIQUE_VIOLATION,
                         "duplicate key value violates unique constraint \"" +
                             table_->table_name + "_pkey\"");
  }
  if (tag < table_->indexes.size()) {
    return Status::Error(SqlState::UNIQUE_VIOLATION,
                         "duplicate key value violates unique constraint \"" +
                             table_->indexes[tag].index_name + "\"");
  }
  return Status::Error(SqlState::UNIQUE_VIOLATION,
                       "duplicate key value violates unique constraint");
}

Status PhysicalUpdate::UpdatePlanBuffer::BuildUniqueViolationFromEncodedTag(
    std::string_view encoded_tag) const {
  if (encoded_tag.size() != sizeof(uint32_t)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "corrupted PhysicalUpdate target spill constraint tag");
  }
  return BuildUniqueViolationFromTag(DecodeU32Le(encoded_tag.data()));
}

Status PhysicalUpdate::UpdatePlanBuffer::EncodePlan(const RowMutationPlan& plan,
                                                    std::string* out) const {
  out->clear();
  if (Status st = AppendLengthPrefixed(plan.old_pk_key, out); !st.ok()) {
    return st;
  }
  if (Status st = AppendLengthPrefixed(plan.new_pk_key, out); !st.ok()) {
    return st;
  }
  if (Status st = AppendLengthPrefixed(plan.old_encoded_row, out); !st.ok()) {
    return st;
  }
  if (Status st = AppendLengthPrefixed(plan.new_encoded_row, out); !st.ok()) {
    return st;
  }
  if (Status st = AppendLengthPrefixed(plan.returning_extra_encoded, out);
      !st.ok()) {
    return st;
  }
  if (plan.old_idx.size() > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalUpdate plan index count overflow");
  }
  AppendU32Le(static_cast<uint32_t>(plan.old_idx.size()), out);

  auto encode_opt_rec =
      [&](const std::optional<detail::EncodedIndexRecord>& rec) -> Status {
    if (!rec.has_value()) {
      out->push_back('\x00');
      return Status::Ok();
    }
    out->push_back('\x01');
    if (Status st = AppendLengthPrefixed(rec->key, out); !st.ok()) {
      return st;
    }
    if (Status st = AppendLengthPrefixed(rec->val, out); !st.ok()) {
      return st;
    }
    out->push_back(rec->is_unique_non_null ? '\x01' : '\x00');
    return Status::Ok();
  };

  for (size_t j = 0; j < plan.old_idx.size(); ++j) {
    if (Status st = encode_opt_rec(plan.old_idx[j]); !st.ok()) {
      return st;
    }
    if (Status st = encode_opt_rec(plan.new_idx[j]); !st.ok()) {
      return st;
    }
  }
  AppendU64Le(plan.epq_commit_ts, out);
  if (plan.old_blob_keys_to_delete.size() >
      std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalUpdate plan blob tombstone count overflow");
  }
  AppendU32Le(static_cast<uint32_t>(plan.old_blob_keys_to_delete.size()), out);
  for (const std::string& blob_key : plan.old_blob_keys_to_delete) {
    if (Status st = AppendLengthPrefixed(blob_key, out); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status PhysicalUpdate::UpdatePlanBuffer::DecodePlan(
    std::string_view payload, RowMutationPlan* out) const {
  size_t pos = 0;
  if (Status st = ReadLengthPrefixed(payload, &pos, &out->old_pk_key);
      !st.ok()) {
    return st;
  }
  if (Status st = ReadLengthPrefixed(payload, &pos, &out->new_pk_key);
      !st.ok()) {
    return st;
  }
  if (Status st = ReadLengthPrefixed(payload, &pos, &out->old_encoded_row);
      !st.ok()) {
    return st;
  }
  if (Status st = ReadLengthPrefixed(payload, &pos, &out->new_encoded_row);
      !st.ok()) {
    return st;
  }
  if (Status st =
          ReadLengthPrefixed(payload, &pos, &out->returning_extra_encoded);
      !st.ok()) {
    return st;
  }
  if (pos + sizeof(uint32_t) > payload.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "corrupted PhysicalUpdate plan spill record: missing index count");
  }
  const uint32_t count = DecodeU32Le(payload.data() + pos);
  pos += sizeof(uint32_t);
  if (count != affected_index_indices_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "corrupted PhysicalUpdate plan spill record: index count mismatch");
  }

  auto decode_opt_rec =
      [&](std::optional<detail::EncodedIndexRecord>* dst) -> Status {
    if (pos >= payload.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "corrupted PhysicalUpdate plan spill record: missing presence flag");
    }
    const uint8_t present = static_cast<uint8_t>(payload[pos++]);
    if (present == 0) {
      dst->reset();
      return Status::Ok();
    }
    if (present != 1) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "corrupted PhysicalUpdate plan spill record: invalid presence flag");
    }
    detail::EncodedIndexRecord rec;
    if (Status st = ReadLengthPrefixed(payload, &pos, &rec.key); !st.ok()) {
      return st;
    }
    if (Status st = ReadLengthPrefixed(payload, &pos, &rec.val); !st.ok()) {
      return st;
    }
    if (pos >= payload.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "corrupted PhysicalUpdate plan spill record: missing unique flag");
    }
    const uint8_t uflag = static_cast<uint8_t>(payload[pos++]);
    if (uflag > 1) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "corrupted PhysicalUpdate plan spill record: invalid unique flag");
    }
    rec.is_unique_non_null = (uflag == 1);
    *dst = std::move(rec);
    return Status::Ok();
  };

  out->old_idx.resize(count);
  out->new_idx.resize(count);
  for (uint32_t j = 0; j < count; ++j) {
    if (Status st = decode_opt_rec(&out->old_idx[j]); !st.ok()) {
      return st;
    }
    if (Status st = decode_opt_rec(&out->new_idx[j]); !st.ok()) {
      return st;
    }
  }

  if (pos + sizeof(uint64_t) + sizeof(uint32_t) > payload.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "corrupted PhysicalUpdate plan spill record: missing toast metadata");
  }
  out->epq_commit_ts = DecodeU64Le(payload.data() + pos);
  pos += sizeof(uint64_t);
  const uint32_t blob_del_count = DecodeU32Le(payload.data() + pos);
  pos += sizeof(uint32_t);
  out->old_blob_keys_to_delete.resize(blob_del_count);
  for (uint32_t b = 0; b < blob_del_count; ++b) {
    if (Status st =
            ReadLengthPrefixed(payload, &pos, &out->old_blob_keys_to_delete[b]);
        !st.ok()) {
      return st;
    }
  }

  if (pos != payload.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "corrupted PhysicalUpdate plan spill record: trailing bytes");
  }
  return Status::Ok();
}

Status PhysicalUpdate::UpdatePlanBuffer::MaybeSpill() {
  if (spill_bytes_ == 0) {
    return Status::Ok();
  }

  while (ResidentMemBytes() >= spill_bytes_ ||
         (ResidentMemBytes() > 0 && tracker_.ShouldSpill())) {
    if (!plans_mem_.empty() && plans_mem_bytes_ >= vacated_mem_bytes_ &&
        plans_mem_bytes_ >= target_mem_bytes_) {
      if (Status st = FlushPlans(); !st.ok()) {
        return st;
      }
    } else if (!vacated_mem_.empty() &&
               vacated_mem_bytes_ >= target_mem_bytes_) {
      if (Status st = FlushVacated(); !st.ok()) {
        return st;
      }
    } else if (!target_mem_.empty()) {
      if (Status st = FlushTargets(); !st.ok()) {
        return st;
      }
    } else {
      break;
    }
  }
  return Status::Ok();
}

Status PhysicalUpdate::UpdatePlanBuffer::FlushPlans() {
  if (plans_mem_.empty()) {
    return Status::Ok();
  }

  std::string encoded;
  for (const RowMutationPlan& plan : plans_mem_) {
    if (Status st = EncodePlan(plan, &encoded); !st.ok()) {
      return st;
    }
    if (Status st = plans_spill_.AppendRecord(encoded); !st.ok()) {
      return st;
    }
  }
  if (Status st = plans_spill_.Flush(); !st.ok()) {
    return st;
  }

  plans_mem_.clear();
  plans_mem_bytes_ = 0;
  SyncTracker();
  return Status::Ok();
}

Status PhysicalUpdate::UpdatePlanBuffer::FlushVacated() {
  if (vacated_mem_.empty()) {
    return Status::Ok();
  }

  auto it = vacated_mem_.begin();
  Status append_st = vacated_spill_.AppendSortedRun(
      [&](std::string_view* out_key, std::string_view* out_val) -> bool {
        if (it == vacated_mem_.end()) {
          return false;
        }
        *out_key = *it;
        *out_val = std::string_view{};
        ++it;
        return true;
      });
  if (!append_st.ok()) {
    return append_st;
  }

  vacated_mem_.clear();
  vacated_mem_bytes_ = 0;
  SyncTracker();

  if (vacated_spill_.RunCount() >= SortedSpillFile::kMaxRunsBeforeCompaction) {
    if (Status st = vacated_spill_.CompactRuns(/*merge_fn=*/nullptr);
        !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status PhysicalUpdate::UpdatePlanBuffer::FlushTargets() {
  if (target_mem_.empty()) {
    return Status::Ok();
  }

  auto it = target_mem_.begin();
  std::string tag_val;
  Status append_st = target_spill_.AppendSortedRun(
      [&](std::string_view* out_key, std::string_view* out_val) -> bool {
        if (it == target_mem_.end()) {
          return false;
        }
        tag_val = EncodeU32Le(ConstraintTagForKey(*it));
        *out_key = *it;
        *out_val = tag_val;
        ++it;
        return true;
      });
  if (!append_st.ok()) {
    return append_st;
  }

  target_mem_.clear();
  target_mem_bytes_ = 0;
  SyncTracker();

  if (target_spill_.RunCount() >= SortedSpillFile::kMaxRunsBeforeCompaction) {
    // Every run came from a `std::set`, so any collision encountered during
    // compaction proves two distinct rows in this statement targeted the same
    // PK or non-NULL unique index key. Never silently deduplicate!
    Status dup_err = Status::Ok();
    Status compact_st = target_spill_.CompactRuns(
        [&](std::string_view existing_val,
            std::string_view /*newer_val*/) -> std::string {
          if (dup_err.ok()) {
            dup_err = BuildUniqueViolationFromEncodedTag(existing_val);
          }
          return std::string(existing_val);
        });
    if (!dup_err.ok()) {
      return dup_err;
    }
    if (!compact_st.ok()) {
      return compact_st;
    }
  }
  return Status::Ok();
}

}  // namespace rocksql
