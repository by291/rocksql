#pragma once

// =============================================================================
// function/kv_store_provider.hpp — Abstract Low-Latency KV Store Provider
// =============================================================================
//
// Decouples `src/function/builtins/kv.cpp` (scalar `rocksql_kv_*` builtins and
// `rocksql_kv_scan[_bytes]` streaming TVFs) from `src/storage/kv_store.hpp`
// and `src/server/database.hpp`, preserving strict acyclic layering
// (`src/function/` has zero `storage/`, `txn/`, `execution/`, or `server/`
// includes).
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

#include "common/base/status.hpp"

namespace rocksql {

// Conditional write mode mirrored from `KvPutCondition` without pulling
// `src/storage/` headers into `src/function/`.
enum class KvProviderPutMode : uint8_t {
  UPSERT = 0,
  IF_NOT_EXISTS = 1,
  IF_EXISTS = 2,
};

// Streaming cursor interface for `rocksql_kv_scan` / `rocksql_kv_scan_bytes`.
class KvScanCursorProvider {
 public:
  virtual ~KvScanCursorProvider() = default;

  // Advances to the next live entry. Returns `true` when populated (zero-copy
  // views valid until the next `Next()` call), `false` at EOF, or error status.
  [[nodiscard]] virtual Result<bool> Next(std::string_view* key_out,
                                          std::string_view* value_out,
                                          int64_t* ttl_ms_out) = 0;
};

// Non-owning abstract KV provider threaded into `FunctionContext::kv_provider`.
class KvStoreProvider {
 public:
  virtual ~KvStoreProvider() = default;

  [[nodiscard]] virtual Result<std::optional<std::string>> Get(
      std::string_view ns, std::string_view key) const = 0;

  [[nodiscard]] virtual Result<std::vector<std::optional<std::string>>>
  MultiGet(std::string_view ns,
           std::span<const std::string_view> keys) const = 0;

  [[nodiscard]] virtual Result<bool> Put(
      std::string_view ns, std::string_view key, std::string_view value,
      int64_t ttl_ms, KvProviderPutMode mode,
      std::optional<bool> sync_wal) = 0;

  [[nodiscard]] virtual Result<int64_t> MultiPut(
      std::string_view ns,
      std::span<const std::pair<std::string_view, std::string_view>> entries,
      int64_t ttl_ms, std::optional<bool> sync_wal) = 0;

  [[nodiscard]] virtual Result<bool> Delete(
      std::string_view ns, std::string_view key,
      std::optional<bool> sync_wal) = 0;

  [[nodiscard]] virtual Status DeletePrefix(
      std::string_view ns, std::string_view prefix,
      std::optional<bool> sync_wal) = 0;

  [[nodiscard]] virtual Result<bool> Exists(std::string_view ns,
                                            std::string_view key) const = 0;

  [[nodiscard]] virtual Result<int64_t> TtlMs(std::string_view ns,
                                              std::string_view key) const = 0;

  [[nodiscard]] virtual Result<bool> Expire(
      std::string_view ns, std::string_view key, int64_t ttl_ms,
      std::optional<bool> sync_wal) = 0;

  [[nodiscard]] virtual Result<int64_t> IncrBy(
      std::string_view ns, std::string_view key, int64_t delta,
      std::optional<bool> sync_wal) = 0;

  [[nodiscard]] virtual Result<bool> CompareAndSwap(
      std::string_view ns, std::string_view key,
      std::optional<std::string_view> expected,
      std::optional<std::string_view> new_value, int64_t ttl_ms,
      std::optional<bool> sync_wal) = 0;

  [[nodiscard]] virtual Result<std::unique_ptr<KvScanCursorProvider>>
  NewPrefixScanCursor(std::string_view ns, std::string_view prefix,
                      std::string_view after_key) const = 0;

  [[nodiscard]] virtual Status Compact(std::atomic<bool>* canceled) = 0;
};

}  // namespace rocksql
