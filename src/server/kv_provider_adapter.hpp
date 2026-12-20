#pragma once

// =============================================================================
// server/kv_provider_adapter.hpp — Bridge from `KvStore` to `KvStoreProvider`
// =============================================================================
//
// Thin server-layer adapter implementing `src/function/kv_store_provider.hpp`
// over `src/storage/kv_store.hpp`, preserving strict compile-firewall isolation
// between `src/function/` and `src/storage/`.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "function/kv_store_provider.hpp"
#include "storage/kv_store.hpp"

namespace rocksql {

class KvScanCursorAdapter final : public KvScanCursorProvider {
 public:
  explicit KvScanCursorAdapter(std::unique_ptr<KvPrefixScanCursor> inner)
      : inner_(std::move(inner)) {}

  Result<bool> Next(std::string_view* key_out, std::string_view* value_out,
                    int64_t* ttl_ms_out) override {
    if (inner_ == nullptr) {
      return false;
    }
    return inner_->Next(key_out, value_out, ttl_ms_out);
  }

 private:
  std::unique_ptr<KvPrefixScanCursor> inner_;
};

class KvProviderAdapter final : public KvStoreProvider {
 public:
  explicit KvProviderAdapter(KvStore* store) noexcept : store_(store) {}

  Result<std::optional<std::string>> Get(std::string_view ns,
                                         std::string_view key) const override {
    return store_->Get(ns, key);
  }

  Result<std::vector<std::optional<std::string>>> MultiGet(
      std::string_view ns,
      std::span<const std::string_view> keys) const override {
    return store_->MultiGet(ns, keys);
  }

  Result<bool> Put(std::string_view ns, std::string_view key,
                   std::string_view value, int64_t ttl_ms,
                   KvProviderPutMode mode,
                   std::optional<bool> sync_wal) override {
    KvWriteOptions opts;
    opts.ttl_ms = ttl_ms;
    opts.sync_wal = sync_wal;
    switch (mode) {
      case KvProviderPutMode::UPSERT:
        opts.condition = KvPutCondition::NONE;
        break;
      case KvProviderPutMode::IF_NOT_EXISTS:
        opts.condition = KvPutCondition::IF_NOT_EXISTS;
        break;
      case KvProviderPutMode::IF_EXISTS:
        opts.condition = KvPutCondition::IF_EXISTS;
        break;
    }
    return store_->Put(ns, key, value, opts);
  }

  Result<int64_t> MultiPut(
      std::string_view ns,
      std::span<const std::pair<std::string_view, std::string_view>> entries,
      int64_t ttl_ms, std::optional<bool> sync_wal) override {
    return store_->MultiPut(ns, entries, ttl_ms, sync_wal);
  }

  Result<bool> Delete(std::string_view ns, std::string_view key,
                      std::optional<bool> sync_wal) override {
    return store_->Delete(ns, key, sync_wal);
  }

  Status DeletePrefix(std::string_view ns, std::string_view prefix,
                      std::optional<bool> sync_wal) override {
    return store_->DeletePrefix(ns, prefix, sync_wal);
  }

  Result<bool> Exists(std::string_view ns,
                      std::string_view key) const override {
    return store_->Exists(ns, key);
  }

  Result<int64_t> TtlMs(std::string_view ns,
                        std::string_view key) const override {
    return store_->TtlMs(ns, key);
  }

  Result<bool> Expire(std::string_view ns, std::string_view key, int64_t ttl_ms,
                      std::optional<bool> sync_wal) override {
    return store_->Expire(ns, key, ttl_ms, sync_wal);
  }

  Result<int64_t> IncrBy(std::string_view ns, std::string_view key,
                         int64_t delta,
                         std::optional<bool> sync_wal) override {
    return store_->IncrBy(ns, key, delta, sync_wal);
  }

  Result<bool> CompareAndSwap(std::string_view ns, std::string_view key,
                              std::optional<std::string_view> expected,
                              std::optional<std::string_view> new_value,
                              int64_t ttl_ms,
                              std::optional<bool> sync_wal) override {
    return store_->CompareAndSwap(ns, key, expected, new_value, ttl_ms,
                                  sync_wal);
  }

  Result<std::unique_ptr<KvScanCursorProvider>> NewPrefixScanCursor(
      std::string_view ns, std::string_view prefix,
      std::string_view after_key) const override {
    auto cur_res = store_->NewPrefixScanCursor(ns, prefix, after_key);
    if (!cur_res.ok()) {
      return cur_res.status();
    }
    return std::make_unique<KvScanCursorAdapter>(std::move(cur_res).value());
  }

  Status Compact(std::atomic<bool>* canceled) override {
    return store_->Compact(canceled);
  }

 private:
  KvStore* store_ = nullptr;
};

}  // namespace rocksql
