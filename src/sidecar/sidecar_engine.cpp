// =============================================================================
// sidecar/sidecar_engine.cpp — Cold Control-Plane Sidecar Engine Helpers
// =============================================================================

#include "sidecar/sidecar_engine.hpp"

#include <filesystem>
#include <system_error>
#include <utility>

#include "common/obs/logging.hpp"

namespace rocksql {

PrebuiltSidecarBackfill::~PrebuiltSidecarBackfill() noexcept {
  if (cleanup_on_destroy) {
    CleanupStagingDirNow();
  }
}

PrebuiltSidecarBackfill::PrebuiltSidecarBackfill(
    PrebuiltSidecarBackfill&& other) noexcept
    : kind(other.kind),
      table_id(std::exchange(other.table_id, 0)),
      index_id(std::exchange(other.index_id, 0)),
      new_replica_id(std::exchange(other.new_replica_id, 0)),
      old_replica_id(std::exchange(other.old_replica_id, 0)),
      backfill_read_ts(std::exchange(other.backfill_read_ts, 0)),
      staging_dir(std::move(other.staging_dir)),
      pre_backfill_sub(std::move(other.pre_backfill_sub)),
      cleanup_on_destroy(std::exchange(other.cleanup_on_destroy, false)) {}

PrebuiltSidecarBackfill& PrebuiltSidecarBackfill::operator=(
    PrebuiltSidecarBackfill&& other) noexcept {
  if (this != &other) {
    if (cleanup_on_destroy) {
      CleanupStagingDirNow();
    }
    kind = other.kind;
    table_id = std::exchange(other.table_id, 0);
    index_id = std::exchange(other.index_id, 0);
    new_replica_id = std::exchange(other.new_replica_id, 0);
    old_replica_id = std::exchange(other.old_replica_id, 0);
    backfill_read_ts = std::exchange(other.backfill_read_ts, 0);
    staging_dir = std::move(other.staging_dir);
    pre_backfill_sub = std::move(other.pre_backfill_sub);
    cleanup_on_destroy = std::exchange(other.cleanup_on_destroy, false);
  }
  return *this;
}

void PrebuiltSidecarBackfill::CleanupStagingDirNow() noexcept {
  cleanup_on_destroy = false;
  if (staging_dir.empty()) {
    return;
  }

  std::error_code ec;
  std::filesystem::remove_all(staging_dir, ec);
  if (ec) {
    try {
      if (kind == SidecarKind::COLUMNAR_REPLICA) {
        RSQL_LOG(COLUMNAR, WARN, "sidecar_staging_cleanup_failed",
                 KV("sidecar", SidecarKindName(kind)), KV("table_id", table_id),
                 KV("artifact_id", new_replica_id), KV("dir", staging_dir),
                 KV("msg", ec.message()));
      } else {
        RSQL_LOG(OPS, WARN, "sidecar_staging_cleanup_failed",
                 KV("sidecar", SidecarKindName(kind)), KV("table_id", table_id),
                 KV("artifact_id", new_replica_id), KV("dir", staging_dir),
                 KV("msg", ec.message()));
      }
    } catch (...) {}
  }
}

Status SidecarEngine::PrebuildIndexSnapshotToDir(
    const std::shared_ptr<const TableCatalogEntry>& /*table*/,
    const IndexCatalogEntry& /*index_entry*/, uint64_t /*snapshot_ts*/,
    const std::function<Status()>& /*cancel_check*/) {
  return Status::Errorf(
      SqlState::FEATURE_NOT_SUPPORTED,
      "sidecar engine \"{}\" does not support index snapshot prebuilding",
      SidecarKindName(kind()));
}

}  // namespace rocksql
