// =============================================================================
// execution/operators/update.cpp — Two-Path MVCC Update Sink
// =============================================================================

#include "execution/operator.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/spill_store.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// `RowCodec::EncodeTombstone()` emits a single `0x00` byte; matching
// `TxnWriteBuffer::EntryEstimatedBytes` (`key.size() + val.size() +
// sizeof(uint64_t)`) keeps projected write-cap accounting exact.
constexpr size_t kTombstoneValBytes = 1;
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

Status EvaluateAssignmentsOverChunk(
    const TableCatalogEntry& table,
    std::span<const BoundUpdateAssignment> assignments, const DataChunk& chunk,
    const ExecContext* exec_ctx, std::vector<Vector>* out_vecs) {
  const size_t total_cols = table.columns.size();
  const size_t row_count = chunk.size();
  out_vecs->clear();
  out_vecs->reserve(assignments.size());

  for (const BoundUpdateAssignment& assign : assignments) {
    if (assign.col_idx >= total_cols || assign.value == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalUpdate::Consume: invalid assignment column or expression");
    }

    const LogicalType target_type = table.columns[assign.col_idx].type;
    out_vecs->emplace_back(target_type, row_count);
    if (Status st = ExpressionExecutor::Evaluate(*assign.value, chunk,
                                                 &out_vecs->back(), exec_ctx);
        !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status ApplyAssignedValuesAndCheckNotNull(
    const TableCatalogEntry& table,
    std::span<const BoundUpdateAssignment> assignments,
    std::span<const Vector> assigned_vecs, size_t vec_row,
    std::span<const Value> old_row, std::vector<Value>* out_new_row) {
  const size_t total_cols = table.columns.size();
  out_new_row->assign(old_row.begin(), old_row.end());

  for (size_t a = 0; a < assignments.size(); ++a) {
    const uint32_t col_idx = assignments[a].col_idx;
    Value val = assigned_vecs[a].GetValue(vec_row);
    if (val.IsNull() && val.Type().id == TypeId::SQL_NULL) {
      val = Value::Null(table.columns[col_idx].type);
    }
    (*out_new_row)[col_idx] = std::move(val);
  }

  for (size_t c = 0; c < total_cols; ++c) {
    const ColumnDef& col_def = table.columns[c];
    if (!col_def.nullable && (*out_new_row)[c].IsNull()) {
      return Status::Error(
          SqlState::NOT_NULL_VIOLATION,
          "null value in column \"" + col_def.name + "\" of relation \"" +
              table.table_name + "\" violates not-null constraint");
    }
  }

  return Status::Ok();
}

}  // namespace

// =============================================================================
// PhysicalUpdate::UpdatePlanBuffer (PK / UNIQUE Slow-Path Spill Staging)
// =============================================================================

struct PhysicalUpdate::UpdatePlanBuffer {
  struct RowMutationPlan {
    std::string old_pk_key;
    std::string new_pk_key;
    std::string new_encoded_row;
    std::vector<detail::EncodedIndexRecord> old_idx;
    std::vector<detail::EncodedIndexRecord> new_idx;
  };

  UpdatePlanBuffer(const TableCatalogEntry* table, Transaction* txn,
                   bool modifies_pk,
                   std::span<const size_t> affected_index_indices)
      : table_(table),
        txn_(txn),
        modifies_pk_(modifies_pk),
        affected_index_indices_(affected_index_indices.begin(),
                                affected_index_indices.end()) {
    for (size_t j = 0; j < affected_index_indices_.size(); ++j) {
      if (table_->indexes[affected_index_indices_[j]].is_unique) {
        unique_affected_positions_.push_back(j);
      }
    }

    const TxnBufferConfig& cfg = txn_->spill_config();
    spill_bytes_ = cfg.spill_bytes;
    max_write_bytes_ = cfg.max_write_bytes;

    const uint64_t tid = txn_->txn_id();
    plans_spill_.Configure(cfg.spill_dir, fmt::format("upd_{}_plans", tid));
    vacated_spill_.Configure(cfg.spill_dir,
                             fmt::format("upd_{}_vacated", tid));
    target_spill_.Configure(cfg.spill_dir, fmt::format("upd_{}_targets", tid));
  }

  ~UpdatePlanBuffer() noexcept { Reset(); }

  UpdatePlanBuffer(const UpdatePlanBuffer&) = delete;
  UpdatePlanBuffer& operator=(const UpdatePlanBuffer&) = delete;

  [[nodiscard]] Status Append(std::span<const Value> old_row,
                              std::span<const Value> new_row,
                              std::vector<Value>* old_pk_vals,
                              std::vector<Value>* new_pk_vals) {
    RowMutationPlan plan;
    plan.old_pk_key =
        detail::EncodePkFromRowValues(*table_, old_row, old_pk_vals);
    plan.new_pk_key =
        detail::EncodePkFromRowValues(*table_, new_row, new_pk_vals);
    plan.new_encoded_row =
        RowCodec::EncodeLiveRow(table_->schema_version, new_row);

    uint64_t delta_projected_bytes = 0;
    if (plan.old_pk_key != plan.new_pk_key) {
      delta_projected_bytes +=
          plan.old_pk_key.size() + kTombstoneValBytes + sizeof(uint64_t);
    }
    delta_projected_bytes +=
        plan.new_pk_key.size() + plan.new_encoded_row.size() + sizeof(uint64_t);

    const size_t k = affected_index_indices_.size();
    plan.old_idx.reserve(k);
    plan.new_idx.reserve(k);
    for (size_t j = 0; j < k; ++j) {
      const IndexCatalogEntry& idx =
          table_->indexes[affected_index_indices_[j]];
      detail::EncodedIndexRecord old_rec = detail::EncodeIndexRecordFromRow(
          table_->table_id, idx, old_row, *old_pk_vals);
      detail::EncodedIndexRecord new_rec = detail::EncodeIndexRecordFromRow(
          table_->table_id, idx, new_row, *new_pk_vals);

      if (old_rec.key != new_rec.key) {
        delta_projected_bytes +=
            old_rec.key.size() + kTombstoneValBytes + sizeof(uint64_t);
        delta_projected_bytes +=
            new_rec.key.size() + new_rec.val.size() + sizeof(uint64_t);
      } else if (old_rec.val != new_rec.val) {
        delta_projected_bytes +=
            new_rec.key.size() + new_rec.val.size() + sizeof(uint64_t);
      }

      plan.old_idx.push_back(std::move(old_rec));
      plan.new_idx.push_back(std::move(new_rec));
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
        return Status::Errorf(
            SqlState::CONFIGURATION_LIMIT_EXCEEDED,
            "transaction write buffer exceeded txn_max_write_bytes limit ({} bytes)",
            max_write_bytes_);
      }
    }

    // Catch intra-run duplicate target PKs / non-NULL unique index keys
    // immediately via `std::set::insert` (`23505`). Cross-run duplicates across
    // spilled runs are caught in `FlushTargets()` compaction (if >= 16 runs)
    // and in `Finalize()` Step B0 before locking destination PKs.
    if (modifies_pk_) {
      if (!target_mem_.insert(plan.new_pk_key).second) {
        return Status::Error(
            SqlState::UNIQUE_VIOLATION,
            "duplicate key value violates unique constraint \"" +
                table_->table_name + "_pkey\"");
      }
      target_mem_bytes_ += kSetNodeOverheadBytes + plan.new_pk_key.size();
    }

    for (size_t j : unique_affected_positions_) {
      const detail::EncodedIndexRecord& new_rec = plan.new_idx[j];
      if (!new_rec.is_unique_non_null) {
        continue;
      }
      if (!target_mem_.insert(new_rec.key).second) {
        const IndexCatalogEntry& idx =
            table_->indexes[affected_index_indices_[j]];
        return Status::Error(
            SqlState::UNIQUE_VIOLATION,
            "duplicate key value violates unique constraint \"" +
                idx.index_name + "\"");
      }
      target_mem_bytes_ += kSetNodeOverheadBytes + new_rec.key.size();
    }

    if (plan.old_pk_key != plan.new_pk_key) {
      if (vacated_mem_.insert(plan.old_pk_key).second) {
        vacated_mem_bytes_ += kSetNodeOverheadBytes + plan.old_pk_key.size();
      }
    }
    for (size_t j = 0; j < k; ++j) {
      if (plan.old_idx[j].key != plan.new_idx[j].key) {
        if (vacated_mem_.insert(plan.old_idx[j].key).second) {
          vacated_mem_bytes_ +=
              kSetNodeOverheadBytes + plan.old_idx[j].key.size();
        }
      }
    }

    plans_mem_bytes_ += ComputePlanMemBytes(plan);
    plans_mem_.push_back(std::move(plan));
    projected_write_bytes_ += delta_projected_bytes;
    ++row_count_;

    return MaybeSpill();
  }

  // Step B0: Detect cross-run duplicate target PKs / non-NULL unique index
  // keys via a single linear K-Way merge before Step B1 acquires destination
  // PK locks.
  [[nodiscard]] Status CheckIntraStatementDuplicates() const {
    if (!target_spill_.HasRuns()) {
      return Status::Ok();
    }

    const size_t run_count = target_spill_.RunCount();
    const size_t mem_idx = run_count;

    struct HeapItem {
      size_t src_idx = 0;
      std::string_view key;
    };
    struct HeapCompare {
      bool operator()(const HeapItem& lhs, const HeapItem& rhs) const noexcept {
        return lhs.key > rhs.key;
      }
    };

    std::vector<SortedSpillStore::RunCursor> cursors;
    cursors.reserve(run_count);
    for (size_t r = 0; r < run_count; ++r) {
      SortedSpillStore::RunCursor rc = target_spill_.NewRunCursor(r, {}, {});
      if (!rc.status().ok()) {
        return rc.status();
      }
      cursors.push_back(std::move(rc));
    }

    std::priority_queue<HeapItem, std::vector<HeapItem>, HeapCompare> heap;
    for (size_t r = 0; r < run_count; ++r) {
      if (cursors[r].Valid()) {
        heap.push(HeapItem{r, cursors[r].Key()});
      }
    }

    auto mem_it = target_mem_.begin();
    if (mem_it != target_mem_.end()) {
      heap.push(HeapItem{mem_idx, *mem_it});
    }

    bool has_prev = false;
    std::string prev_key;

    while (!heap.empty()) {
      const HeapItem top = heap.top();
      heap.pop();

      if (has_prev && top.key == prev_key) {
        return BuildUniqueViolationFromTag(ConstraintTagForKey(top.key));
      }

      // Materialize `top.key` BEFORE advancing `cursors[top.src_idx]`, since
      // `RunCursor::Next()` overwrites `cur_key_` in place.
      prev_key.assign(top.key.data(), top.key.size());
      has_prev = true;

      if (top.src_idx == mem_idx) {
        ++mem_it;
        if (mem_it != target_mem_.end()) {
          heap.push(HeapItem{mem_idx, *mem_it});
        }
      } else {
        SortedSpillStore::RunCursor& rc = cursors[top.src_idx];
        rc.Next();
        if (!rc.status().ok()) {
          return rc.status();
        }
        if (rc.Valid()) {
          heap.push(HeapItem{top.src_idx, rc.Key()});
        }
      }
    }

    return Status::Ok();
  }

  [[nodiscard]] Result<bool> VacatedContains(std::string_view key) const {
    if (vacated_mem_.contains(key)) {
      return true;
    }
    if (!vacated_spill_.HasRuns()) {
      return false;
    }
    return vacated_spill_.Contains(key);
  }

  // Streams every staged `RowMutationPlan` sequentially (spilled plans first,
  // then any remaining in-memory tail) with O(1) memory overhead.
  template <typename Fn>
  [[nodiscard]] Status ForEachPlan(Fn&& fn) {
    if (plans_spill_.RecordCount() > 0) {
      SequentialSpillFile::Reader reader = plans_spill_.NewReader();
      RowMutationPlan decoded;
      while (reader.Valid()) {
        if (Status dec_st = DecodePlan(reader.Payload(), &decoded);
            !dec_st.ok()) {
          return dec_st;
        }
        if (Status st = fn(decoded); !st.ok()) {
          return st;
        }
        reader.Next();
      }
      if (!reader.status().ok()) {
        return reader.status();
      }
    }

    for (RowMutationPlan& plan : plans_mem_) {
      if (Status st = fn(plan); !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  void Reset() noexcept {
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
  }

  [[nodiscard]] uint64_t row_count() const noexcept { return row_count_; }
  [[nodiscard]] bool modifies_pk() const noexcept { return modifies_pk_; }
  [[nodiscard]] const std::vector<size_t>& affected_index_indices()
      const noexcept {
    return affected_index_indices_;
  }
  [[nodiscard]] const std::vector<size_t>& unique_affected_positions()
      const noexcept {
    return unique_affected_positions_;
  }

 private:
  [[nodiscard]] size_t ResidentMemBytes() const noexcept {
    return plans_mem_bytes_ + vacated_mem_bytes_ + target_mem_bytes_;
  }

  [[nodiscard]] static size_t ComputePlanMemBytes(
      const RowMutationPlan& plan) noexcept {
    size_t bytes = kPlanOverheadBytes + plan.old_pk_key.size() +
                   plan.new_pk_key.size() + plan.new_encoded_row.size();
    for (size_t j = 0; j < plan.old_idx.size(); ++j) {
      bytes += kIndexRecPairOverheadBytes + plan.old_idx[j].key.size() +
               plan.old_idx[j].val.size() + plan.new_idx[j].key.size() +
               plan.new_idx[j].val.size();
    }
    return bytes;
  }

  // Table PK keys (`0x01...`) and each index's keys (`0x02 + tid + iid...`)
  // occupy disjoint keyspace prefixes, letting one `SortedSpillStore` hold all
  // target keys while still reporting the exact violated constraint name.
  [[nodiscard]] uint32_t ConstraintTagForKey(
      std::string_view key) const noexcept {
    if (!key.empty() &&
        static_cast<uint8_t>(key[0]) == KeyCodec::kTablePrefix) {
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

  [[nodiscard]] Status BuildUniqueViolationFromTag(uint32_t tag) const {
    if (tag == kPkConstraintTag) {
      return Status::Error(
          SqlState::UNIQUE_VIOLATION,
          "duplicate key value violates unique constraint \"" +
              table_->table_name + "_pkey\"");
    }
    if (tag < table_->indexes.size()) {
      return Status::Error(
          SqlState::UNIQUE_VIOLATION,
          "duplicate key value violates unique constraint \"" +
              table_->indexes[tag].index_name + "\"");
    }
    return Status::Error(SqlState::UNIQUE_VIOLATION,
                         "duplicate key value violates unique constraint");
  }

  [[nodiscard]] Status BuildUniqueViolationFromEncodedTag(
      std::string_view encoded_tag) const {
    if (encoded_tag.size() != sizeof(uint32_t)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "corrupted PhysicalUpdate target spill constraint tag");
    }
    return BuildUniqueViolationFromTag(DecodeU32Le(encoded_tag.data()));
  }

  [[nodiscard]] Status EncodePlan(const RowMutationPlan& plan,
                                  std::string* out) const {
    out->clear();
    if (Status st = AppendLengthPrefixed(plan.old_pk_key, out); !st.ok()) {
      return st;
    }
    if (Status st = AppendLengthPrefixed(plan.new_pk_key, out); !st.ok()) {
      return st;
    }
    if (Status st = AppendLengthPrefixed(plan.new_encoded_row, out); !st.ok()) {
      return st;
    }
    if (plan.old_idx.size() > std::numeric_limits<uint32_t>::max()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PhysicalUpdate plan index count overflow");
    }
    AppendU32Le(static_cast<uint32_t>(plan.old_idx.size()), out);

    for (size_t j = 0; j < plan.old_idx.size(); ++j) {
      if (Status st = AppendLengthPrefixed(plan.old_idx[j].key, out);
          !st.ok()) {
        return st;
      }
      if (Status st = AppendLengthPrefixed(plan.old_idx[j].val, out);
          !st.ok()) {
        return st;
      }
      out->push_back(plan.old_idx[j].is_unique_non_null ? '\x01' : '\x00');

      if (Status st = AppendLengthPrefixed(plan.new_idx[j].key, out);
          !st.ok()) {
        return st;
      }
      if (Status st = AppendLengthPrefixed(plan.new_idx[j].val, out);
          !st.ok()) {
        return st;
      }
      out->push_back(plan.new_idx[j].is_unique_non_null ? '\x01' : '\x00');
    }
    return Status::Ok();
  }

  [[nodiscard]] Status DecodePlan(std::string_view payload,
                                  RowMutationPlan* out) const {
    size_t pos = 0;
    if (Status st = ReadLengthPrefixed(payload, &pos, &out->old_pk_key);
        !st.ok()) {
      return st;
    }
    if (Status st = ReadLengthPrefixed(payload, &pos, &out->new_pk_key);
        !st.ok()) {
      return st;
    }
    if (Status st = ReadLengthPrefixed(payload, &pos, &out->new_encoded_row);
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

    out->old_idx.resize(count);
    out->new_idx.resize(count);
    for (uint32_t j = 0; j < count; ++j) {
      if (Status st = ReadLengthPrefixed(payload, &pos, &out->old_idx[j].key);
          !st.ok()) {
        return st;
      }
      if (Status st = ReadLengthPrefixed(payload, &pos, &out->old_idx[j].val);
          !st.ok()) {
        return st;
      }
      if (pos >= payload.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "corrupted PhysicalUpdate plan spill record: missing old flag");
      }
      const uint8_t old_flag = static_cast<uint8_t>(payload[pos++]);
      if (old_flag > 1) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "corrupted PhysicalUpdate plan spill record: invalid old flag");
      }
      out->old_idx[j].is_unique_non_null = (old_flag == 1);

      if (Status st = ReadLengthPrefixed(payload, &pos, &out->new_idx[j].key);
          !st.ok()) {
        return st;
      }
      if (Status st = ReadLengthPrefixed(payload, &pos, &out->new_idx[j].val);
          !st.ok()) {
        return st;
      }
      if (pos >= payload.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "corrupted PhysicalUpdate plan spill record: missing new flag");
      }
      const uint8_t new_flag = static_cast<uint8_t>(payload[pos++]);
      if (new_flag > 1) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "corrupted PhysicalUpdate plan spill record: invalid new flag");
      }
      out->new_idx[j].is_unique_non_null = (new_flag == 1);
    }

    if (pos != payload.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "corrupted PhysicalUpdate plan spill record: trailing bytes");
    }
    return Status::Ok();
  }

  [[nodiscard]] Status MaybeSpill() {
    if (spill_bytes_ == 0) {
      return Status::Ok();
    }

    while (ResidentMemBytes() >= spill_bytes_) {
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

  [[nodiscard]] Status FlushPlans() {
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
    return Status::Ok();
  }

  [[nodiscard]] Status FlushVacated() {
    if (vacated_mem_.empty()) {
      return Status::Ok();
    }

    auto it = vacated_mem_.begin();
    const Status append_st = vacated_spill_.AppendSortedRun(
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

    if (vacated_spill_.RunCount() >=
        SortedSpillStore::kMaxRunsBeforeCompaction) {
      if (Status st = vacated_spill_.CompactRuns(/*merge_fn=*/nullptr);
          !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  [[nodiscard]] Status FlushTargets() {
    if (target_mem_.empty()) {
      return Status::Ok();
    }

    auto it = target_mem_.begin();
    std::string tag_val;
    const Status append_st = target_spill_.AppendSortedRun(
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

    if (target_spill_.RunCount() >=
        SortedSpillStore::kMaxRunsBeforeCompaction) {
      // Every run came from a `std::set`, so any collision encountered during
      // compaction proves two distinct rows in this statement targeted the same
      // PK or non-NULL unique index key. Never silently deduplicate!
      Status dup_err = Status::Ok();
      const Status compact_st = target_spill_.CompactRuns(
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

  const TableCatalogEntry* table_ = nullptr;
  Transaction* txn_ = nullptr;
  bool modifies_pk_ = false;
  std::vector<size_t> affected_index_indices_;
  std::vector<size_t> unique_affected_positions_;
  uint64_t spill_bytes_ = 0;
  uint64_t max_write_bytes_ = 0;

  std::vector<RowMutationPlan> plans_mem_;
  size_t plans_mem_bytes_ = 0;
  SequentialSpillFile plans_spill_;

  std::set<std::string, std::less<>> vacated_mem_;
  size_t vacated_mem_bytes_ = 0;
  SortedSpillStore vacated_spill_;

  std::set<std::string, std::less<>> target_mem_;
  size_t target_mem_bytes_ = 0;
  SortedSpillStore target_spill_;

  uint64_t projected_write_bytes_ = 0;
  uint64_t row_count_ = 0;
};

// =============================================================================
// PhysicalUpdate
// =============================================================================

PhysicalUpdate::PhysicalUpdate(std::shared_ptr<const TableCatalogEntry> table,
                               std::vector<BoundUpdateAssignment> assignments,
                               Transaction* txn,
                               std::unique_ptr<BoundExpr> where_predicate,
                               const ExecContext* exec_ctx)
    : table_(std::move(table)),
      assignments_(std::move(assignments)),
      txn_(txn),
      where_predicate_(std::move(where_predicate)),
      exec_ctx_(exec_ctx) {
  if (table_ != nullptr) {
    detail::BuildFullTableSchemaTypes(*table_, &full_schema_types_,
                                      &all_col_indices_);

    std::vector<bool> assigned_col_mask(table_->columns.size(), false);
    for (const BoundUpdateAssignment& assign : assignments_) {
      if (assign.col_idx < assigned_col_mask.size()) {
        assigned_col_mask[assign.col_idx] = true;
      }
    }

    for (uint32_t pk_idx : table_->pk_col_indices) {
      if (pk_idx < assigned_col_mask.size() && assigned_col_mask[pk_idx]) {
        modifies_pk_ = true;
        break;
      }
    }

    for (size_t idx_i = 0; idx_i < table_->indexes.size(); ++idx_i) {
      const IndexCatalogEntry& idx = table_->indexes[idx_i];
      bool idx_col_modified = false;
      for (const IndexColumnDef& kc : idx.key_columns) {
        if (kc.col_idx < assigned_col_mask.size() &&
            assigned_col_mask[kc.col_idx]) {
          idx_col_modified = true;
          break;
        }
      }
      if (idx.is_unique && idx_col_modified) {
        modifies_unique_index_ = true;
      }
      // Modifying the primary key changes every index's embedded `pk_vals`
      // (both key suffix on non-unique / NULL-unique entries and value payload
      // on non-NULL unique entries), so untouched indexes can be skipped ONLY
      // when neither PK nor that index's columns are updated.
      if (modifies_pk_ || idx_col_modified) {
        affected_index_indices_.push_back(idx_i);
      }
    }

    if (txn_ != nullptr && (modifies_pk_ || modifies_unique_index_)) {
      slow_path_buffer_ = std::make_unique<UpdatePlanBuffer>(
          table_.get(), txn_, modifies_pk_, affected_index_indices_);
    }
  }
}

PhysicalUpdate::~PhysicalUpdate() {
  if (slow_path_buffer_ != nullptr) {
    slow_path_buffer_->Reset();
  }
}

Status PhysicalUpdate::ApplyStreamingUpdateRow(std::span<const Value> old_row,
                                               std::span<const Value> new_row,
                                               std::vector<Value>* pk_vals) {
  // Fast-path invariant: `!modifies_pk_ && !modifies_unique_index_`, so
  // `old_pk_key == new_pk_key`, no unique index keys change, and every
  // affected non-unique index key includes immutable `pk_vals`, preventing
  // intra-statement collisions. `TxnIterator` reads only `(RocksDB @ read_ts_)
  // MERGE committed_` and never observes `stmt_write_set_`, so streaming
  // directly into `txn_` preserves Halloween immunity with O(1) memory.
  const std::string old_pk_key =
      detail::EncodePkFromRowValues(*table_, old_row, pk_vals);
  std::string new_encoded_row =
      RowCodec::EncodeLiveRow(table_->schema_version, new_row);

  if (Status st = txn_->BufferPut(old_pk_key, std::move(new_encoded_row),
                                  WriteIntent::UPDATE_OR_DELETE);
      !st.ok()) {
    return st;
  }

  for (size_t idx_i : affected_index_indices_) {
    const IndexCatalogEntry& idx = table_->indexes[idx_i];
    detail::EncodedIndexRecord old_rec = detail::EncodeIndexRecordFromRow(
        table_->table_id, idx, old_row, *pk_vals);
    detail::EncodedIndexRecord new_rec = detail::EncodeIndexRecordFromRow(
        table_->table_id, idx, new_row, *pk_vals);

    if (old_rec.key != new_rec.key) {
      if (Status st = txn_->BufferDelete(std::move(old_rec.key)); !st.ok()) {
        return st;
      }
      if (Status st = txn_->BufferPut(std::move(new_rec.key),
                                      std::move(new_rec.val),
                                      WriteIntent::INSERT);
          !st.ok()) {
        return st;
      }
    } else if (old_rec.val != new_rec.val) {
      if (Status st = txn_->BufferPut(std::move(new_rec.key),
                                      std::move(new_rec.val),
                                      WriteIntent::UPDATE_OR_DELETE);
          !st.ok()) {
        return st;
      }
    }
  }

  ++rows_updated_;
  return Status::Ok();
}

Status PhysicalUpdate::EmitOrBufferRow(std::span<const Value> old_row,
                                       std::span<const Value> new_row,
                                       std::vector<Value>* old_pk_vals,
                                       std::vector<Value>* new_pk_vals) {
  if (!modifies_pk_ && !modifies_unique_index_) {
    return ApplyStreamingUpdateRow(old_row, new_row, old_pk_vals);
  }
  assert(slow_path_buffer_ != nullptr);
  return slow_path_buffer_->Append(old_row, new_row, old_pk_vals, new_pk_vals);
}

Result<SinkResult> PhysicalUpdate::Consume(const DataChunk& chunk) {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalUpdate::Consume called with null table or txn");
  }

  const size_t total_cols = table_->columns.size();
  if (chunk.column_count() != total_cols) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalUpdate::Consume: expected full table width chunk");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  struct ConsumeErrorResetGuard {
    UpdatePlanBuffer* buf = nullptr;
    bool succeeded = false;
    ~ConsumeErrorResetGuard() {
      if (!succeeded && buf != nullptr) {
        buf->Reset();
      }
    }
  } err_guard{slow_path_buffer_.get()};

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->lock_timeout_ms : 0;

  // Phase 1: Acquire an EXCLUSIVE row lock on every candidate `old_pk_key`
  // BEFORE evaluating `SET` assignments so:
  //   - `REPEATABLE READ` immediately detects concurrent updates (`40001`).
  //   - `READ COMMITTED` skips rows concurrently deleted or moved out of
  //     `WHERE` (avoiding spurious `SET` faults such as `/ 0` on skipped rows)
  //     and re-evaluates `SET` against the fresh committed row.
  struct RowEvalPrep {
    bool skipped = false;
    bool epq_refreshed = false;
    std::vector<Value> fresh_row;
  };
  std::vector<RowEvalPrep> prep(row_count);
  std::vector<uint32_t> unrefreshed_rows;
  unrefreshed_rows.reserve(row_count);
  bool any_skipped = false;
  bool any_epq_refreshed = false;

  std::vector<Value> pk_vals;
  pk_vals.reserve(table_->pk_col_indices.size());

  for (size_t r = 0; r < row_count; ++r) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    pk_vals.clear();
    for (uint32_t pk_idx : table_->pk_col_indices) {
      pk_vals.push_back(chunk.data(pk_idx).GetValue(r));
    }
    const std::string old_pk_key =
        KeyCodec::EncodeTableLogicalKey(table_->table_id, pk_vals);

    const size_t row_lock_mark = txn_->CaptureLockUndoMark();
    auto lock_res = txn_->AcquireRowLock(
        old_pk_key, table_->table_id, RowLockMode::EXCLUSIVE,
        LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
    if (!lock_res.ok()) {
      return lock_res.status();
    }

    auto epq_res = detail::CheckPostLockRow(
        full_schema_types_, all_col_indices_, old_pk_key,
        /*allow_single_table_epq=*/true, where_predicate_.get(), txn_,
        exec_ctx_);
    if (!epq_res.ok()) {
      return epq_res.status();
    }

    switch (epq_res.value().action) {
      case detail::PostLockCheckAction::SKIP_ROW:
        txn_->RollbackLocksToMark(row_lock_mark);
        prep[r].skipped = true;
        any_skipped = true;
        break;

      case detail::PostLockCheckAction::REFRESHED:
        if (Status st = txn_->RecordReadCommittedConflictTs(
                old_pk_key, epq_res.value().commit_ts);
            !st.ok()) {
          return st;
        }
        if (Status st = detail::RecordRowIndexConflictTs(
                *table_, epq_res.value().fresh_row, pk_vals,
                epq_res.value().commit_ts, txn_);
            !st.ok()) {
          return st;
        }
        prep[r].epq_refreshed = true;
        prep[r].fresh_row = std::move(epq_res.value().fresh_row);
        any_epq_refreshed = true;
        break;

      case detail::PostLockCheckAction::KEEP_ORIGINAL:
        unrefreshed_rows.push_back(static_cast<uint32_t>(r));
        break;
    }
  }

  // Phase 2: Evaluate `SET` assignments and enforce `NOT NULL` (`23502`), then
  // immediately stream (fast path) or compactly stage/spill (slow path).
  std::vector<Value> old_row_buf;
  std::vector<Value> new_row_buf;
  std::vector<Value> new_pk_vals;
  old_row_buf.reserve(total_cols);
  new_row_buf.reserve(total_cols);
  new_pk_vals.reserve(table_->pk_col_indices.size());

  if (!any_skipped && !any_epq_refreshed) {
    // Uncontended vectorized fast path over the full incoming chunk.
    std::vector<Vector> assigned_vecs;
    if (Status st = EvaluateAssignmentsOverChunk(
            *table_, assignments_, chunk, exec_ctx_, &assigned_vecs);
        !st.ok()) {
      return st;
    }

    for (size_t r = 0; r < row_count; ++r) {
      old_row_buf.clear();
      for (size_t c = 0; c < total_cols; ++c) {
        old_row_buf.push_back(chunk.data(c).GetValue(r));
      }

      if (Status st = ApplyAssignedValuesAndCheckNotNull(
              *table_, assignments_, assigned_vecs, r, old_row_buf,
              &new_row_buf);
          !st.ok()) {
        return st;
      }

      if (Status st =
              EmitOrBufferRow(old_row_buf, new_row_buf, &pk_vals, &new_pk_vals);
          !st.ok()) {
        return st;
      }
    }

    err_guard.succeeded = true;
    return SinkResult::NEED_MORE_INPUT;
  }

  // Contended EPQ path: slice surviving non-refreshed rows into one vectorized
  // batch, and evaluate `SET` per row on a 1-row `DataChunk` for concurrently
  // updated rows so `SET bal = bal + 10` sees `fresh_row` values (`150 -> 160`).
  std::vector<Vector> fast_assigned_vecs;
  if (!unrefreshed_rows.empty()) {
    DataChunk fast_chunk;
    fast_chunk.Initialize(full_schema_types_, unrefreshed_rows.size());
    SelectionVector fast_sel{unrefreshed_rows};
    for (size_t c = 0; c < total_cols; ++c) {
      fast_chunk.data(c).ReferenceAndSlice(chunk.data(c), fast_sel,
                                           unrefreshed_rows.size());
    }
    fast_chunk.SetCardinality(unrefreshed_rows.size());
    if (Status st = EvaluateAssignmentsOverChunk(
            *table_, assignments_, fast_chunk, exec_ctx_, &fast_assigned_vecs);
        !st.ok()) {
      return st;
    }
  }

  DataChunk epq_chunk;
  std::vector<Vector> epq_assigned_vecs;

  for (size_t r = 0, fast_idx = 0; r < row_count; ++r) {
    if (prep[r].skipped) {
      continue;
    }

    if (!prep[r].epq_refreshed) {
      old_row_buf.clear();
      for (size_t c = 0; c < total_cols; ++c) {
        old_row_buf.push_back(chunk.data(c).GetValue(r));
      }
      if (Status st = ApplyAssignedValuesAndCheckNotNull(
              *table_, assignments_, fast_assigned_vecs, fast_idx++,
              old_row_buf, &new_row_buf);
          !st.ok()) {
        return st;
      }
    } else {
      old_row_buf = std::move(prep[r].fresh_row);
      detail::PopulateOneRowChunk(full_schema_types_, old_row_buf, &epq_chunk);
      if (Status st = EvaluateAssignmentsOverChunk(
              *table_, assignments_, epq_chunk, exec_ctx_, &epq_assigned_vecs);
          !st.ok()) {
        return st;
      }
      if (Status st = ApplyAssignedValuesAndCheckNotNull(
              *table_, assignments_, epq_assigned_vecs, /*vec_row=*/0,
              old_row_buf, &new_row_buf);
          !st.ok()) {
        return st;
      }
    }

    if (Status st =
            EmitOrBufferRow(old_row_buf, new_row_buf, &pk_vals, &new_pk_vals);
        !st.ok()) {
      return st;
    }
  }

  err_guard.succeeded = true;
  return SinkResult::NEED_MORE_INPUT;
}

Status PhysicalUpdate::Finalize() {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalUpdate::Finalize called with null table or txn");
  }

  if (!modifies_pk_ && !modifies_unique_index_) {
    return Status::Ok();
  }

  return FinalizeSlowPath();
}

Status PhysicalUpdate::FinalizeSlowPath() {
  assert(slow_path_buffer_ != nullptr);

  struct SpillResetGuard {
    UpdatePlanBuffer* buf = nullptr;
    ~SpillResetGuard() {
      if (buf != nullptr) {
        buf->Reset();
      }
    }
  } reset_guard{slow_path_buffer_.get()};

  if (slow_path_buffer_->row_count() == 0) {
    return Status::Ok();
  }

  // Step B0: Check intra-statement uniqueness across spilled + in-memory
  // targets BEFORE acquiring destination PK locks in Step B1 so invalid
  // multi-row collisions fail fast without blocking on destination row locks.
  if (Status st = slow_path_buffer_->CheckIntraStatementDuplicates();
      !st.ok()) {
    return st;
  }

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->lock_timeout_ms : 0;

  // Check whether a non-vacated destination PK or unique-index key currently
  // exists:
  //   - If the current transaction already wrote `key` in an earlier statement,
  //     `txn_->Get(key)` reflects our own RYOW state (live insert or tombstone).
  //   - Under `REPEATABLE_READ`, snapshot visibility (`txn_->Get`) governs
  //     pre-commit uniqueness checks (concurrent inserts are still caught at
  //     `Commit()` with `23505`).
  //   - Under `READ_COMMITTED`, after waiting on row locks and running EPQ, a
  //     concurrent transaction may have tombstoned (or inserted) `key` after
  //     this statement's initial `read_ts_`. Reading the latest committed
  //     version prevents both false `23505` when reusing a newly vacated key
  //     and deferred `23505` on a concurrently inserted key.
  auto key_exists_for_unique_check =
      [&](const std::string& key) -> Result<bool> {
    auto has_local = txn_->HasLocalWrite(key);
    if (!has_local.ok()) {
      return has_local.status();
    }
    if (has_local.value() ||
        txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
      auto existing = txn_->Get(key);
      if (!existing.ok()) {
        return existing.status();
      }
      return existing.value().has_value();
    }

    auto latest = txn_->GetLatestCommittedRow(key);
    if (!latest.ok()) {
      return latest.status();
    }
    return latest.value().exists && !latest.value().is_tombstone;
  };

  // Step B1: Stream plans to lock changed destination PKs and verify external
  // uniqueness for all non-vacated destination PK and UNIQUE index keys
  // before buffering any mutation into `txn_`.
  if (slow_path_buffer_->modifies_pk()) {
    const Status pk_st = slow_path_buffer_->ForEachPlan(
        [&](UpdatePlanBuffer::RowMutationPlan& plan) -> Status {
          if (plan.old_pk_key == plan.new_pk_key) {
            return Status::Ok();
          }

          if (exec_ctx_ != nullptr) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              return st;
            }
          }

          auto dst_lock = txn_->AcquireRowLock(
              plan.new_pk_key, table_->table_id, RowLockMode::EXCLUSIVE,
              LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
          if (!dst_lock.ok()) {
            return dst_lock.status();
          }

          auto vac_res = slow_path_buffer_->VacatedContains(plan.new_pk_key);
          if (!vac_res.ok()) {
            return vac_res.status();
          }
          if (!vac_res.value()) {
            auto exists = key_exists_for_unique_check(plan.new_pk_key);
            if (!exists.ok()) {
              return exists.status();
            }
            if (exists.value()) {
              return Status::Error(
                  SqlState::UNIQUE_VIOLATION,
                  "duplicate key value violates unique constraint \"" +
                      table_->table_name + "_pkey\"");
            }
          }
          return Status::Ok();
        });
    if (!pk_st.ok()) {
      return pk_st;
    }
  }

  const auto& affected_idx = slow_path_buffer_->affected_index_indices();
  const auto& unique_pos = slow_path_buffer_->unique_affected_positions();
  if (!unique_pos.empty()) {
    const Status uq_st = slow_path_buffer_->ForEachPlan(
        [&](UpdatePlanBuffer::RowMutationPlan& plan) -> Status {
          if (exec_ctx_ != nullptr) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              return st;
            }
          }

          for (size_t j : unique_pos) {
            const detail::EncodedIndexRecord& old_rec = plan.old_idx[j];
            const detail::EncodedIndexRecord& new_rec = plan.new_idx[j];
            if (!new_rec.is_unique_non_null || old_rec.key == new_rec.key) {
              continue;
            }

            auto vac_res = slow_path_buffer_->VacatedContains(new_rec.key);
            if (!vac_res.ok()) {
              return vac_res.status();
            }
            if (!vac_res.value()) {
              auto exists = key_exists_for_unique_check(new_rec.key);
              if (!exists.ok()) {
                return exists.status();
              }
              if (exists.value()) {
                const IndexCatalogEntry& idx =
                    table_->indexes[affected_idx[j]];
                return Status::Error(
                    SqlState::UNIQUE_VIOLATION,
                    "duplicate key value violates unique constraint \"" +
                        idx.index_name + "\"");
              }
            }
          }
          return Status::Ok();
        });
    if (!uq_st.ok()) {
      return uq_st;
    }
  }

  // Step C1: Buffer tombstones for all vacated old PK and affected index keys
  // FIRST so any subsequent `BufferPut` overwriting a vacated key in Step C2
  // cleanly transitions to `WriteIntent::UPDATE_OR_DELETE`.
  // Note: copy keys instead of moving out of `plan` so in-memory `plans_mem_`
  // retains intact `old_pk_key` / `old_idx` comparisons during Step C2.
  const Status c1_st = slow_path_buffer_->ForEachPlan(
      [&](UpdatePlanBuffer::RowMutationPlan& plan) -> Status {
        if (plan.old_pk_key != plan.new_pk_key) {
          if (Status st = txn_->BufferDelete(plan.old_pk_key); !st.ok()) {
            return st;
          }
        }
        for (size_t j = 0; j < plan.old_idx.size(); ++j) {
          if (plan.old_idx[j].key != plan.new_idx[j].key) {
            if (Status st = txn_->BufferDelete(plan.old_idx[j].key); !st.ok()) {
              return st;
            }
          }
        }
        return Status::Ok();
      });
  if (!c1_st.ok()) {
    return c1_st;
  }

  // Step C2: Buffer puts for all updated rows and changed affected index
  // entries with exact `WriteIntent`.
  const Status c2_st = slow_path_buffer_->ForEachPlan(
      [&](UpdatePlanBuffer::RowMutationPlan& plan) -> Status {
        WriteIntent pk_intent = WriteIntent::UPDATE_OR_DELETE;
        if (plan.old_pk_key != plan.new_pk_key) {
          auto vac_res = slow_path_buffer_->VacatedContains(plan.new_pk_key);
          if (!vac_res.ok()) {
            return vac_res.status();
          }
          pk_intent = vac_res.value() ? WriteIntent::UPDATE_OR_DELETE
                                      : WriteIntent::INSERT;
        }
        if (Status st = txn_->BufferPut(std::move(plan.new_pk_key),
                                        std::move(plan.new_encoded_row),
                                        pk_intent);
            !st.ok()) {
          return st;
        }

        for (size_t j = 0; j < plan.old_idx.size(); ++j) {
          const detail::EncodedIndexRecord& old_rec = plan.old_idx[j];
          detail::EncodedIndexRecord& new_rec = plan.new_idx[j];

          if (old_rec.key == new_rec.key) {
            if (old_rec.val == new_rec.val) {
              continue;
            }
            if (Status st = txn_->BufferPut(std::move(new_rec.key),
                                            std::move(new_rec.val),
                                            WriteIntent::UPDATE_OR_DELETE);
                !st.ok()) {
              return st;
            }
          } else {
            auto vac_res = slow_path_buffer_->VacatedContains(new_rec.key);
            if (!vac_res.ok()) {
              return vac_res.status();
            }
            const WriteIntent idx_intent = vac_res.value()
                                               ? WriteIntent::UPDATE_OR_DELETE
                                               : WriteIntent::INSERT;
            if (Status st = txn_->BufferPut(std::move(new_rec.key),
                                            std::move(new_rec.val), idx_intent);
                !st.ok()) {
              return st;
            }
          }
        }
        return Status::Ok();
      });
  if (!c2_st.ok()) {
    return c2_st;
  }

  rows_updated_ = slow_path_buffer_->row_count();
  return Status::Ok();
}

}  // namespace rocksql
