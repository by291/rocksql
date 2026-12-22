// =============================================================================
// sidecar/sidecar_index_manager_base.cpp — Compile-Firewall Bridge Helpers
// =============================================================================

#include "sidecar/sidecar_index_manager_base.hpp"

#include "catalog/catalog.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "common/base/atomic_file.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql::sidecar_detail {

ChangeStream* GetChangeStream(TxnManager* txn_mgr) noexcept {
  return (txn_mgr != nullptr) ? txn_mgr->change_stream() : nullptr;
}

uint64_t GetCurrentTimestamp(TxnManager* txn_mgr) noexcept {
  return (txn_mgr != nullptr) ? txn_mgr->CurrentTimestamp() : 0u;
}

bool HasTableWritesAfter(TxnManager* txn_mgr, uint32_t table_id, uint64_t ts) {
  return (txn_mgr != nullptr) && txn_mgr->HasTableWritesAfter(table_id, ts);
}

std::vector<uint64_t> CollectPendingSidecarArtifacts(Catalog* catalog,
                                                     SidecarKind kind) {
  if (catalog == nullptr) {
    return {};
  }
  DeferredDropQueue* drop_q = catalog->deferred_drop_queue();
  if (drop_q == nullptr) {
    return {};
  }
  return drop_q->CollectPendingSidecarArtifacts(kind);
}

bool IsMissingBlobError(const Status& st) noexcept {
  return ToastCodec::IsMissingBlobError(st);
}

size_t SweepOrphanPrefixDirs(
    const std::filesystem::path& root_dir, std::string_view prefix,
    const std::function<bool(uint64_t)>& is_live_id) noexcept {
  return atomic_file::SweepOrphanPrefixDirs(root_dir, prefix, is_live_id);
}

size_t SweepTempFiles(const std::filesystem::path& dir_path) noexcept {
  return atomic_file::SweepTempFiles(dir_path);
}

}  // namespace rocksql::sidecar_detail
