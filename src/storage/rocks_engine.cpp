// =============================================================================
// storage/rocks_engine.cpp — RocksDB Column Family Storage Wrapper
// =============================================================================

#include "storage/rocks_engine.hpp"

#include <filesystem>
#include <system_error>
#include <utility>
#include <vector>

namespace rocksql {

RocksEngine::RocksEngine(std::unique_ptr<rocksdb::DB> db,
                         rocksdb::ColumnFamilyHandle* cf_default,
                         rocksdb::ColumnFamilyHandle* cf_meta,
                         rocksdb::ColumnFamilyHandle* cf_data) noexcept
    : db_(std::move(db)),
      cf_default_(cf_default),
      cf_meta_(cf_meta),
      cf_data_(cf_data) {}

RocksEngine::~RocksEngine() {
  if (!db_) {
    return;
  }

  // RocksDB mandates destroying every ColumnFamilyHandle opened via DB::Open
  // BEFORE closing or deleting the DB object; otherwise RocksDB leaks handles
  // and trips internal debug assertions on teardown.
  if (cf_data_ != nullptr) {
    db_->DestroyColumnFamilyHandle(cf_data_);
    cf_data_ = nullptr;
  }
  if (cf_meta_ != nullptr) {
    db_->DestroyColumnFamilyHandle(cf_meta_);
    cf_meta_ = nullptr;
  }
  if (cf_default_ != nullptr) {
    db_->DestroyColumnFamilyHandle(cf_default_);
    cf_default_ = nullptr;
  }

  // Explicitly close files/background threads before releasing the DB pointer.
  (void)db_->Close();
  db_.reset();
}

Result<std::unique_ptr<RocksEngine>> RocksEngine::Open(
    const std::string& data_dir) {
  std::error_code ec;
  std::filesystem::create_directories(data_dir, ec);
  if (ec) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Failed to create RocksDB data directory '" + data_dir +
            "': " + ec.message());
  }

  rocksdb::DBOptions db_options;
  db_options.create_if_missing = true;
  db_options.create_missing_column_families = true;

  const rocksdb::ColumnFamilyOptions cf_options;
  const std::vector<rocksdb::ColumnFamilyDescriptor> descriptors = {
      {rocksdb::kDefaultColumnFamilyName, cf_options},
      {kCfMetaName, cf_options},
      {kCfDataName, cf_options},
  };

  std::vector<rocksdb::ColumnFamilyHandle*> handles;
  std::unique_ptr<rocksdb::DB> db;
  const rocksdb::Status status =
      rocksdb::DB::Open(db_options, data_dir, descriptors, &handles, &db);

  if (!status.ok() || handles.size() != descriptors.size() || !db) {
    // Clean up any partially returned handles before releasing `db`.
    if (db) {
      for (rocksdb::ColumnFamilyHandle* handle : handles) {
        if (handle != nullptr) {
          db->DestroyColumnFamilyHandle(handle);
        }
      }
    }
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Failed to open RocksDB at '" + data_dir + "': " + status.ToString());
  }

  return std::unique_ptr<RocksEngine>(
      new RocksEngine(std::move(db), handles[0], handles[1], handles[2]));
}

Result<std::optional<std::string>> RocksEngine::GetMeta(
    std::string_view key) const {
  std::string value;
  const rocksdb::Status status = db_->Get(
      rocksdb::ReadOptions(), cf_meta_,
      rocksdb::Slice(key.data(), key.size()), &value);

  if (status.IsNotFound()) {
    return std::optional<std::string>{std::nullopt};
  }

  if (!status.ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksDB GetMeta failed: " + status.ToString());
  }

  return std::optional<std::string>{std::move(value)};
}

Status RocksEngine::WriteBatch(rocksdb::WriteBatch* batch, bool sync_wal) {
  if (batch == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksEngine::WriteBatch called with null batch");
  }

  rocksdb::WriteOptions write_opts;
  write_opts.sync = sync_wal;
  write_opts.disableWAL = false;

  const rocksdb::Status status = db_->Write(write_opts, batch);
  if (!status.ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksDB WriteBatch failed: " + status.ToString());
  }

  return Status::Ok();
}

std::unique_ptr<rocksdb::Iterator> RocksEngine::NewDataIterator(
    const rocksdb::ReadOptions& opts) const {
  return std::unique_ptr<rocksdb::Iterator>(db_->NewIterator(opts, cf_data_));
}

}  // namespace rocksql
