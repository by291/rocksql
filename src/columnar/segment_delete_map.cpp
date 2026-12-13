// =============================================================================
// columnar/segment_delete_map.cpp — Timestamped Per-Segment MVCC Delete Map
// =============================================================================

#include "columnar/segment_delete_map.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <limits>
#include <utility>

#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/types/type.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

std::atomic<uint64_t> g_del_tmp_seq{0};

[[nodiscard]] Status WriteAllFd(int fd, const void* data, size_t len,
                                std::string_view label) {
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t written = 0;

  while (written < len) {
    const ssize_t n = ::write(fd, ptr + written, len - written);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "SegmentDeleteMap: write failed for {}: {}", label,
                            std::strerror(errno));
    }
    if (n == 0) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "SegmentDeleteMap: short write for {}", label);
    }
    written += static_cast<size_t>(n);
  }

  return Status::Ok();
}

[[nodiscard]] Status ReadAllFile(const std::string& path, std::string* out) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SegmentDeleteMap: failed to open {}: {}", path,
                          std::strerror(errno));
  }

  const off_t sz = ::lseek(fd, 0, SEEK_END);
  if (sz < 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SegmentDeleteMap: lseek failed for {}: {}", path,
                          std::strerror(err));
  }
  if (::lseek(fd, 0, SEEK_SET) < 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SegmentDeleteMap: rewind failed for {}: {}", path,
                          std::strerror(err));
  }

  out->assign(static_cast<size_t>(sz), '\0');
  size_t total_read = 0;
  while (total_read < out->size()) {
    const ssize_t n =
        ::read(fd, out->data() + total_read, out->size() - total_read);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int err = errno;
      ::close(fd);
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "SegmentDeleteMap: read failed for {}: {}", path,
                            std::strerror(err));
    }
    if (n == 0) {
      break;
    }
    total_read += static_cast<size_t>(n);
  }

  ::close(fd);
  if (total_read != out->size()) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SegmentDeleteMap: truncated read for {}", path);
  }

  return Status::Ok();
}

[[nodiscard]] Status FsyncFd(int fd, std::string_view label) {
  while (::fsync(fd) != 0) {
    if (errno == EINTR) {
      continue;
    }
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SegmentDeleteMap: fsync failed for {}: {}", label,
                          std::strerror(errno));
  }
  return Status::Ok();
}

[[nodiscard]] Status FsyncParentDir(const std::string& file_path) {
  const fs::path parent = fs::path(file_path).parent_path();
  const std::string dir_str = parent.empty() ? "." : parent.string();

  const int dir_fd = ::open(dir_str.c_str(), O_RDONLY);
  if (dir_fd < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SegmentDeleteMap: open parent dir {} failed: {}",
                          dir_str, std::strerror(errno));
  }

  Status st = Status::Ok();
  while (::fsync(dir_fd) != 0) {
    if (errno == EINTR) {
      continue;
    }
    if (errno == EINVAL) {
      break;
    }
    st = Status::Errorf(SqlState::INTERNAL_ERROR,
                        "SegmentDeleteMap: fsync parent dir {} failed: {}",
                        dir_str, std::strerror(errno));
    break;
  }

  ::close(dir_fd);
  return st;
}

}  // namespace

SegmentDeleteMap::SegmentDeleteMap(RootMemoryPool* memory_pool) noexcept
    : memory_pool_(memory_pool) {}

SegmentDeleteMap::~SegmentDeleteMap() noexcept { ReleaseTrackedMemory(); }

Result<std::unique_ptr<SegmentDeleteMap>> SegmentDeleteMap::Load(
    const std::string& file_path, RootMemoryPool* memory_pool) {
  std::string buf;
  if (Status st = ReadAllFile(file_path, &buf); !st.ok()) {
    return st;
  }

  constexpr size_t kMinBytes = kDeleteMapHeaderBytes + kDeleteMapTrailerBytes;
  if (buf.size() < kMinBytes) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SegmentDeleteMap: file {} too small ({} bytes, minimum {})", file_path,
        buf.size(), kMinBytes);
  }

  if (std::memcmp(buf.data(), kDeleteMapMagic.data(), kDeleteMapMagic.size()) !=
      0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SegmentDeleteMap: invalid magic header in {}",
                          file_path);
  }

  const auto* raw = reinterpret_cast<const uint8_t*>(buf.data());
  const uint16_t version = binary_codec::DecodeU16Le(raw + 4);
  if (version != kDeleteMapFormatVersion) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SegmentDeleteMap: unsupported format version {} in {}", version,
        file_path);
  }

  // Flags at bytes [6..7] reserved for future use; currently must be 0.
  const uint16_t flags = binary_codec::DecodeU16Le(raw + 6);
  if (flags != 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SegmentDeleteMap: unsupported flags {} in {}", flags,
                          file_path);
  }

  const uint32_t count = binary_codec::DecodeU32Le(raw + 8);
  const uint64_t expected_size =
      static_cast<uint64_t>(kDeleteMapHeaderBytes) +
      static_cast<uint64_t>(count) * kDeleteMapEntryBytes +
      static_cast<uint64_t>(kDeleteMapTrailerBytes);
  if (buf.size() != expected_size) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SegmentDeleteMap: size mismatch in {} (got {} bytes, expected {})",
        file_path, buf.size(), expected_size);
  }

  const size_t payload_len = buf.size() - kDeleteMapTrailerBytes;
  const uint64_t stored_checksum =
      binary_codec::DecodeU64Le(raw + payload_len);
  const uint64_t computed_checksum = HashRawBytes64(buf.data(), payload_len);
  if (stored_checksum != computed_checksum) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SegmentDeleteMap: XXH3 checksum mismatch in {} (stored={}, "
        "computed={})",
        file_path, stored_checksum, computed_checksum);
  }

  auto map = std::make_unique<SegmentDeleteMap>(memory_pool);
  {
    std::unique_lock<std::shared_mutex> lock(map->mu_);
    map->row_id_to_delete_ts_.reserve(count);

    size_t pos = kDeleteMapHeaderBytes;
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t row_id = binary_codec::DecodeU32Le(raw + pos);
      const uint64_t del_ts = binary_codec::DecodeU64Le(raw + pos + 4);
      pos += kDeleteMapEntryBytes;

      auto [it, inserted] = map->row_id_to_delete_ts_.emplace(row_id, del_ts);
      if (!inserted && del_ts < it->second) {
        it->second = del_ts;
      }
    }

    map->deleted_count_.store(map->row_id_to_delete_ts_.size(),
                              std::memory_order_release);
    map->dirty_.store(false, std::memory_order_release);
    map->SyncTrackedMemoryLocked();
  }

  return map;
}

Status SegmentDeleteMap::SaveAtomic(const std::string& file_path) const {
  std::vector<std::pair<uint32_t, uint64_t>> entries = SnapshotEntries();
  if (entries.size() > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SegmentDeleteMap: entry count exceeds uint32_t");
  }

  std::sort(entries.begin(), entries.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

  std::string out;
  out.reserve(kDeleteMapHeaderBytes + entries.size() * kDeleteMapEntryBytes +
              kDeleteMapTrailerBytes);

  out.append(kDeleteMapMagic.data(), kDeleteMapMagic.size());
  binary_codec::AppendU16Le(&out, kDeleteMapFormatVersion);
  binary_codec::AppendU16Le(&out, 0u);  // flags
  binary_codec::AppendU32Le(&out, static_cast<uint32_t>(entries.size()));

  for (const auto& [row_id, del_ts] : entries) {
    binary_codec::AppendU32Le(&out, row_id);
    binary_codec::AppendU64Le(&out, del_ts);
  }

  const uint64_t checksum = HashRawBytes64(out.data(), out.size());
  binary_codec::AppendU64Le(&out, checksum);

  const fs::path dst_path(file_path);
  if (dst_path.has_parent_path()) {
    std::error_code ec;
    fs::create_directories(dst_path.parent_path(), ec);
    if (ec) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "SegmentDeleteMap: failed to create parent dir for "
                            "{}: {}",
                            file_path, ec.message());
    }
  }

  const uint64_t seq = g_del_tmp_seq.fetch_add(1, std::memory_order_relaxed);
  const std::string tmp_path = file_path + ".tmp." +
                               std::to_string(static_cast<uint64_t>(::getpid())) +
                               "." + std::to_string(seq);

  const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SegmentDeleteMap: failed to open staging file {}: {}",
                          tmp_path, std::strerror(errno));
  }

  Status st = WriteAllFd(fd, out.data(), out.size(), tmp_path);
  if (st.ok()) {
    st = FsyncFd(fd, tmp_path);
  }
  ::close(fd);

  if (!st.ok()) {
    std::error_code ec;
    fs::remove(tmp_path, ec);
    return st;
  }

  if (::rename(tmp_path.c_str(), file_path.c_str()) != 0) {
    const int err = errno;
    std::error_code ec;
    fs::remove(tmp_path, ec);
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SegmentDeleteMap: atomic rename {} -> {} failed: {}",
                          tmp_path, file_path, std::strerror(err));
  }

  if (Status dir_st = FsyncParentDir(file_path); !dir_st.ok()) {
    return dir_st;
  }

  return Status::Ok();
}

bool SegmentDeleteMap::MarkRowDeleted(uint32_t global_row_id,
                                      uint64_t delete_ts) {
  std::unique_lock<std::shared_mutex> lock(mu_);

  auto [it, inserted] = row_id_to_delete_ts_.emplace(global_row_id, delete_ts);
  if (inserted) {
    deleted_count_.store(row_id_to_delete_ts_.size(),
                         std::memory_order_release);
    dirty_.store(true, std::memory_order_release);
    SyncTrackedMemoryLocked();
    return true;
  }

  if (delete_ts < it->second) {
    it->second = delete_ts;
    dirty_.store(true, std::memory_order_release);
    return true;
  }

  return false;
}

Result<size_t> SegmentDeleteMap::MarkPkDeleted(const PaxSegmentReader& reader,
                                               std::string_view pk_bytes,
                                               uint64_t delete_ts) {
  // Fast skip: if this segment has zero rows or every row in the segment was
  // committed at or after `delete_ts`, no physical row in this segment can be
  // superseded by `delete_ts`.
  const PaxSegmentFooter& footer = reader.Footer();
  if (footer.total_rows == 0 || footer.min_commit_ts >= delete_ts) {
    return size_t{0};
  }

  if (Status st = EnsurePkIndexBuilt(reader); !st.ok()) {
    return st;
  }

  const uint64_t pk_hash = HashBytes64(pk_bytes);

  // Copy candidate `global_row_id`s under a brief shared lock so exact-PK
  // verification reads from disk outside `mu_`.
  std::vector<uint32_t> candidates;
  {
    std::shared_lock<std::shared_mutex> lock(mu_);
    const auto it = pk_hash_to_row_ids_.find(pk_hash);
    if (it == pk_hash_to_row_ids_.end() || it->second.empty()) {
      return size_t{0};
    }

    candidates.reserve(it->second.size());
    for (uint32_t row_id : it->second) {
      // Skip physical rows already deleted at an earlier or equal timestamp.
      const auto del_it = row_id_to_delete_ts_.find(row_id);
      if (del_it != row_id_to_delete_ts_.end() && del_it->second <= delete_ts) {
        continue;
      }
      candidates.push_back(row_id);
    }
  }

  if (candidates.empty()) {
    return size_t{0};
  }

  // Verify exact `pk_bytes` equality AND `commit_ts < delete_ts` on every
  // hash-colliding candidate before mutating `row_id_to_delete_ts_`.
  std::vector<uint32_t> confirmed_row_ids;
  Vector pk_vec(LogicalType{TypeId::BYTEA}, 1);
  SelectionVector single_sel;
  single_sel.indices.resize(1);
  std::vector<uint64_t> commit_ts_buf;

  for (uint32_t row_id : candidates) {
    uint32_t rg_idx = 0;
    uint32_t mb_idx = 0;
    uint32_t row_in_mb = 0;
    if (!LocateRowInReader(reader, row_id, &rg_idx, &mb_idx, &row_in_mb)) {
      continue;
    }

    single_sel.indices[0] = row_in_mb;
    if (Status st = reader.DecodeMiniBlockPkBytes(rg_idx, mb_idx, &pk_vec,
                                                  &single_sel, 1);
        !st.ok()) {
      return st;
    }

    UnifiedVectorFormat pk_uf;
    pk_vec.ToUnifiedFormat(1, &pk_uf);
    const uint32_t phys = pk_uf.get_index(0);
    if (!pk_uf.IsValid(phys)) {
      continue;
    }
    const std::string_view decoded_pk =
        pk_uf.GetData<std::string_view>()[phys];
    if (decoded_pk != pk_bytes) {
      continue;
    }

    // Confirm `commit_ts < delete_ts` so idempotent replay of the exact same
    // commit timestamp never marks a physical row as self-deleted.
    if (footer.max_commit_ts >= delete_ts) {
      if (Status st =
              reader.DecodeMiniBlockCommitTs(rg_idx, mb_idx, &commit_ts_buf);
          !st.ok()) {
        return st;
      }
      if (row_in_mb >= commit_ts_buf.size() ||
          commit_ts_buf[row_in_mb] >= delete_ts) {
        continue;
      }
    }

    confirmed_row_ids.push_back(row_id);
  }

  if (confirmed_row_ids.empty()) {
    return size_t{0};
  }

  size_t newly_marked = 0;
  {
    std::unique_lock<std::shared_mutex> lock(mu_);
    for (uint32_t row_id : confirmed_row_ids) {
      auto [it, inserted] = row_id_to_delete_ts_.emplace(row_id, delete_ts);
      if (inserted) {
        ++newly_marked;
      } else if (delete_ts < it->second) {
        it->second = delete_ts;
        ++newly_marked;
      }
    }

    if (newly_marked > 0) {
      deleted_count_.store(row_id_to_delete_ts_.size(),
                           std::memory_order_release);
      dirty_.store(true, std::memory_order_release);
      SyncTrackedMemoryLocked();
    }
  }

  return newly_marked;
}

bool SegmentDeleteMap::IsRowVisible(uint32_t global_row_id, uint64_t commit_ts,
                                    uint64_t read_ts) const noexcept {
  if (commit_ts > read_ts) {
    return false;
  }

  // Lock-free fast path when this segment has zero deletions.
  if (deleted_count_.load(std::memory_order_acquire) == 0) {
    return true;
  }

  std::shared_lock<std::shared_mutex> lock(mu_);
  const auto it = row_id_to_delete_ts_.find(global_row_id);
  return it == row_id_to_delete_ts_.end() || it->second > read_ts;
}

void SegmentDeleteMap::FilterVisibleMiniBlockRows(
    uint64_t base_row_id, uint32_t row_count, const uint64_t* commit_ts,
    uint64_t read_ts, SelectionVector* out_sel, uint32_t* out_count) const {
  out_sel->indices.clear();
  if (row_count == 0) {
    *out_count = 0;
    return;
  }

  if (deleted_count_.load(std::memory_order_acquire) == 0) {
    if (commit_ts == nullptr) {
      *out_count = row_count;
      return;
    }
    out_sel->indices.reserve(row_count);
    for (uint32_t r = 0; r < row_count; ++r) {
      if (commit_ts[r] <= read_ts) {
        out_sel->indices.push_back(r);
      }
    }
    *out_count = static_cast<uint32_t>(out_sel->indices.size());
    return;
  }

  out_sel->indices.reserve(row_count);
  std::shared_lock<std::shared_mutex> lock(mu_);
  for (uint32_t r = 0; r < row_count; ++r) {
    if (commit_ts != nullptr && commit_ts[r] > read_ts) {
      continue;
    }
    const uint32_t global_row_id = static_cast<uint32_t>(base_row_id + r);
    const auto it = row_id_to_delete_ts_.find(global_row_id);
    if (it == row_id_to_delete_ts_.end() || it->second > read_ts) {
      out_sel->indices.push_back(r);
    }
  }

  *out_count = static_cast<uint32_t>(out_sel->indices.size());
}

std::optional<uint64_t> SegmentDeleteMap::FindDeleteTs(
    uint32_t global_row_id) const noexcept {
  if (deleted_count_.load(std::memory_order_acquire) == 0) {
    return std::nullopt;
  }

  std::shared_lock<std::shared_mutex> lock(mu_);
  const auto it = row_id_to_delete_ts_.find(global_row_id);
  if (it == row_id_to_delete_ts_.end()) {
    return std::nullopt;
  }
  return it->second;
}

size_t SegmentDeleteMap::CountDeletedAtOrBefore(uint64_t watermark_ts) const {
  if (deleted_count_.load(std::memory_order_acquire) == 0) {
    return 0;
  }

  std::shared_lock<std::shared_mutex> lock(mu_);
  size_t count = 0;
  for (const auto& [_, del_ts] : row_id_to_delete_ts_) {
    if (del_ts <= watermark_ts) {
      ++count;
    }
  }
  return count;
}

std::vector<std::pair<uint32_t, uint64_t>> SegmentDeleteMap::SnapshotEntries()
    const {
  std::shared_lock<std::shared_mutex> lock(mu_);
  std::vector<std::pair<uint32_t, uint64_t>> entries;
  entries.reserve(row_id_to_delete_ts_.size());
  for (const auto& [row_id, del_ts] : row_id_to_delete_ts_) {
    entries.emplace_back(row_id, del_ts);
  }
  return entries;
}

Status SegmentDeleteMap::EnsurePkIndexBuilt(const PaxSegmentReader& reader) {
  if (pk_index_built_.load(std::memory_order_acquire)) {
    return Status::Ok();
  }

  std::lock_guard<std::mutex> build_lock(pk_index_build_mu_);
  if (pk_index_built_.load(std::memory_order_acquire)) {
    return Status::Ok();
  }

  ankerl::unordered_dense::map<uint64_t, std::vector<uint32_t>> local_index;
  const PaxSegmentFooter& footer = reader.Footer();
  local_index.reserve(static_cast<size_t>(footer.total_rows));

  uint64_t vector_entries = 0;
  Vector pk_vec(LogicalType{TypeId::BYTEA}, kMiniBlockRows);

  for (uint32_t rg_idx = 0; rg_idx < reader.RowGroupCount(); ++rg_idx) {
    const RowGroupMeta& rg = reader.RowGroup(rg_idx);
    const uint32_t mb_count = rg.MiniBlockCount();

    for (uint32_t mb_idx = 0; mb_idx < mb_count; ++mb_idx) {
      const uint32_t mb_start_in_rg = mb_idx * rg.mini_block_rows;
      const uint32_t mb_rows =
          std::min<uint32_t>(rg.mini_block_rows, rg.row_count - mb_start_in_rg);

      if (Status st = reader.DecodeMiniBlockPkBytes(rg_idx, mb_idx, &pk_vec);
          !st.ok()) {
        return st;
      }

      UnifiedVectorFormat pk_uf;
      pk_vec.ToUnifiedFormat(mb_rows, &pk_uf);
      const auto* pks = pk_uf.GetData<std::string_view>();

      for (uint32_t r = 0; r < mb_rows; ++r) {
        const uint32_t phys = pk_uf.get_index(r);
        if (!pk_uf.IsValid(phys)) {
          continue;
        }
        const uint64_t h = HashBytes64(pks[phys]);
        const uint64_t gid = rg.base_row_id + mb_start_in_rg + r;
        if (gid > std::numeric_limits<uint32_t>::max()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "SegmentDeleteMap: segment row_id exceeds uint32_t");
        }
        local_index[h].push_back(static_cast<uint32_t>(gid));
        ++vector_entries;
      }
    }
  }

  {
    std::unique_lock<std::shared_mutex> lock(mu_);
    pk_hash_to_row_ids_ = std::move(local_index);
    pk_index_vector_entries_ = vector_entries;
    SyncTrackedMemoryLocked();
    pk_index_built_.store(true, std::memory_order_release);
  }

  return Status::Ok();
}

bool SegmentDeleteMap::LocateRowInReader(const PaxSegmentReader& reader,
                                         uint32_t global_row_id,
                                         uint32_t* rg_idx_out,
                                         uint32_t* mb_idx_out,
                                         uint32_t* row_in_mb_out) noexcept {
  const auto& rgs = reader.Footer().row_groups;
  if (rgs.empty()) {
    return false;
  }

  // Binary search RowGroups by monotonic `base_row_id`.
  auto it = std::upper_bound(
      rgs.begin(), rgs.end(), static_cast<uint64_t>(global_row_id),
      [](uint64_t target, const RowGroupMeta& rg) {
        return target < rg.base_row_id;
      });
  if (it == rgs.begin()) {
    return false;
  }
  --it;

  const uint64_t offset_in_rg = static_cast<uint64_t>(global_row_id) -
                                it->base_row_id;
  if (offset_in_rg >= it->row_count || it->mini_block_rows == 0) {
    return false;
  }

  *rg_idx_out = static_cast<uint32_t>(it - rgs.begin());
  *mb_idx_out = static_cast<uint32_t>(offset_in_rg / it->mini_block_rows);
  *row_in_mb_out = static_cast<uint32_t>(offset_in_rg % it->mini_block_rows);
  return true;
}

uint64_t SegmentDeleteMap::EstimateTrackedBytesLocked() const noexcept {
  uint64_t bytes =
      static_cast<uint64_t>(row_id_to_delete_ts_.size()) *
      (sizeof(uint32_t) + sizeof(uint64_t) + sizeof(uint64_t));
  bytes += static_cast<uint64_t>(pk_hash_to_row_ids_.size()) *
           (sizeof(uint64_t) + sizeof(std::vector<uint32_t>) + sizeof(uint64_t));
  bytes += pk_index_vector_entries_ * sizeof(uint32_t);
  return bytes;
}

void SegmentDeleteMap::SyncTrackedMemoryLocked() noexcept {
  if (memory_pool_ == nullptr) {
    return;
  }

  const uint64_t desired = EstimateTrackedBytesLocked();
  if (desired > tracked_bytes_) {
    memory_pool_->ForceReserve(desired - tracked_bytes_,
                               MemoryPoolKind::COLUMNAR_CACHE);
    tracked_bytes_ = desired;
  } else if (desired < tracked_bytes_) {
    memory_pool_->Release(tracked_bytes_ - desired,
                          MemoryPoolKind::COLUMNAR_CACHE);
    tracked_bytes_ = desired;
  }
}

void SegmentDeleteMap::ReleaseTrackedMemory() noexcept {
  if (memory_pool_ != nullptr && tracked_bytes_ > 0) {
    memory_pool_->Release(tracked_bytes_, MemoryPoolKind::COLUMNAR_CACHE);
    tracked_bytes_ = 0;
  }
}

}  // namespace rocksql
