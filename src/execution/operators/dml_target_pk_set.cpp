// =============================================================================
// execution/operators/dml_target_pk_set.cpp — Spillable DML Target PK Dedup Set
// =============================================================================

#include "execution/operators/dml_target_pk_set.hpp"

#include <algorithm>
#include <fmt/format.h>
#include <unordered_set>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/hash_utils.hpp"
#include "runtime/resource/sorted_spill_file.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "execution/exec_context.hpp"
#include "execution/spill_telemetry.hpp"
#include "txn/txn.hpp"

namespace rocksql {

namespace {

constexpr size_t kDmlPkMaxRunsBeforeCompaction = 8;
constexpr uint64_t kHashNodeOverheadBytes = 48ULL;

struct TransparentStringEq {
  using is_transparent = void;
  bool operator()(std::string_view a, std::string_view b) const noexcept {
    return a == b;
  }
};

}  // namespace

struct DmlTargetPkSet::Impl {
  explicit Impl(const ExecContext* exec_ctx, const Transaction* txn)
      : tracker(MakeOperatorPool(exec_ctx, ComputeBudgetBytes(exec_ctx, txn),
                               ComputeBudgetBytes(exec_ctx, txn) > 0)),
        spill_dir(ResolveSpillDir(exec_ctx, txn)),
        spill_engine(SpillEngineForExec(exec_ctx)),
        max_write_bytes((txn != nullptr) ? txn->spill_config().max_write_bytes
                                         : 0u),
        txn_id((txn != nullptr) ? txn->txn_id() : 0u) {}

  ~Impl() noexcept {
    std::unordered_set<std::string, TransparentStringHash,
                       TransparentStringEq>()
        .swap(mem_set);
    if (spill_store != nullptr) {
      spill_store->Reset();
      spill_store.reset();
    }
    tracker.Release(tracker.UsedBytes());
  }

  static uint64_t ComputeBudgetBytes(const ExecContext* exec_ctx,
                                     const Transaction* txn) noexcept {
    if (exec_ctx != nullptr && exec_ctx->config.work_mem_bytes > 0) {
      return exec_ctx->config.work_mem_bytes;
    }
    if (txn != nullptr && txn->spill_config().spill_bytes > 0) {
      return txn->spill_config().spill_bytes;
    }
    return kDefaultWorkMemBytes;
  }

  static std::string ResolveSpillDir(const ExecContext* exec_ctx,
                                     const Transaction* txn) {
    if (exec_ctx != nullptr && !exec_ctx->config.spill_dir.empty()) {
      return exec_ctx->config.spill_dir;
    }
    if (txn != nullptr && !txn->spill_config().spill_dir.empty()) {
      return txn->spill_config().spill_dir;
    }
    return {};
  }

  [[nodiscard]] Status FlushMemSetToSpill() {
    if (mem_set.empty()) {
      return Status::Ok();
    }

    if (spill_store == nullptr) {
      spill_store = std::make_unique<SortedSpillFile>();
      spill_store->Configure(spill_dir, fmt::format("dml_seen_pk_{}", txn_id),
                             spill_engine, &tracker);
    }

    // Sort in-memory PK keys ascending so `SortedSpillFile` builds an indexed
    // immutable run searchable via binary search (`Contains`).
    std::vector<std::string> sorted_keys;
    sorted_keys.reserve(mem_set.size());
    for (const std::string& k : mem_set) {
      sorted_keys.push_back(k);
    }
    std::sort(sorted_keys.begin(), sorted_keys.end());

    const uint64_t bytes_before = spill_store->TotalDiskBytes();
    size_t idx = 0;
    const Status app_st = spill_store->AppendSortedRun(
        [&](std::string_view* out_key, std::string_view* out_val) -> bool {
          if (idx >= sorted_keys.size()) {
            return false;
          }
          *out_key = sorted_keys[idx++];
          *out_val = std::string_view{};
          return true;
        });
    if (!app_st.ok()) {
      return app_st;
    }

    const uint64_t bytes_after = spill_store->TotalDiskBytes();
    const uint64_t delta_disk =
        (bytes_after >= bytes_before) ? (bytes_after - bytes_before) : 0u;
    tracker.RecordSpill(delta_disk, delta_disk, /*runs=*/1);

    // Swap-clear releases `std::unordered_set` hash buckets back to the
    // allocator (unlike `.clear()`, which retains the bucket array in RSS).
    std::unordered_set<std::string, TransparentStringHash,
                       TransparentStringEq>()
        .swap(mem_set);
    tracker.Release(tracker.UsedBytes());

    if (spill_store->RunCount() >= kDmlPkMaxRunsBeforeCompaction) {
      if (Status cmp_st = spill_store->CompactRuns(/*merge_fn=*/nullptr);
          !cmp_st.ok()) {
        return cmp_st;
      }
    }

    total_disk_bytes = spill_store->TotalDiskBytes();
    if (max_write_bytes > 0 && total_disk_bytes > max_write_bytes) {
      return Status::Error(
          SqlState::CONFIGURATION_LIMIT_EXCEEDED,
          "DML target deduplication spill exceeded txn_max_write_bytes");
    }

    return Status::Ok();
  }

  OperatorMemoryPool tracker;
  std::string spill_dir;
  SpillEngine* spill_engine = nullptr;
  uint64_t max_write_bytes = 0;
  uint64_t txn_id = 0;
  uint64_t total_disk_bytes = 0;

  std::unordered_set<std::string, TransparentStringHash, TransparentStringEq>
      mem_set;
  std::unique_ptr<SortedSpillFile> spill_store;
};

DmlTargetPkSet::DmlTargetPkSet(const ExecContext* exec_ctx,
                               const Transaction* txn)
    : impl_(std::make_unique<Impl>(exec_ctx, txn)) {}

DmlTargetPkSet::~DmlTargetPkSet() noexcept = default;

Result<bool> DmlTargetPkSet::MarkAndCheckFirstSeen(std::string_view pk_key) {
  // 1. O(1) in-memory probe (hot path for small / OLTP multi-table DML).
  if (impl_->mem_set.find(pk_key) != impl_->mem_set.end()) {
    return false;
  }

  // 2. If prior runs spilled to disk, probe immutable sorted runs via binary
  //    search without decoding any value payload.
  if (impl_->spill_store != nullptr && impl_->spill_store->HasRuns()) {
    auto hit_res = impl_->spill_store->Contains(pk_key);
    if (!hit_res.ok()) {
      return hit_res.status();
    }
    if (hit_res.value()) {
      return false;
    }
  }

  const uint64_t entry_bytes =
      static_cast<uint64_t>(sizeof(std::string) + pk_key.size()) +
      kHashNodeOverheadBytes;

  // 3. Cooperatively spill resident keys before exceeding `work_mem` or the
  //    global `RootMemoryPool` budget.
  if (!impl_->spill_dir.empty() && !impl_->mem_set.empty() &&
      impl_->tracker.ShouldSpill(entry_bytes)) {
    if (Status st = impl_->FlushMemSetToSpill(); !st.ok()) {
      return st;
    }
  }

  impl_->mem_set.emplace(pk_key);
  impl_->tracker.Reserve(entry_bytes);
  return true;
}

uint32_t DmlTargetPkSet::spill_count() const noexcept {
  return (impl_ != nullptr) ? impl_->tracker.SpillCount() : 0u;
}

uint64_t DmlTargetPkSet::resident_bytes() const noexcept {
  return (impl_ != nullptr) ? impl_->tracker.UsedBytes() : 0u;
}

}  // namespace rocksql
