// =============================================================================
// storage/kv_store.cpp — Thread-Safe Low-Latency Non-MVCC KV Engine
// =============================================================================
//
// Implements `KvStore` and `KvPrefixScanCursor` over `RocksEngine`'s dedicated
// non-UDT `cf_kv` column family. Zero `<rocksdb/...>` includes and zero upward
// dependencies (`txn/`, `catalog/`, `function/`, `server/`).
// =============================================================================

#include "storage/kv_store.hpp"

#include <ankerl/unordered_dense.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "storage/kv_codec.hpp"

namespace rocksql {
namespace {

constexpr int64_t kMicrosPerMilli = 1000LL;

// Computes remaining TTL in milliseconds for a live entry (`expire_at_us == 0`
// -> `-1`, otherwise `max(0, (expire_at_us - now_us) / 1000)`).
[[nodiscard]] int64_t RemainingTtlMs(int64_t expire_at_us,
                                     int64_t now_us) noexcept {
  if (expire_at_us <= 0) {
    return -1;
  }
  const int64_t rem_us = expire_at_us - now_us;
  return (rem_us > 0) ? (rem_us / kMicrosPerMilli) : 0;
}

// Parses a strict ASCII base-10 signed 64-bit integer with zero leading or
// trailing whitespace / junk characters (matching Redis `INCRBY`).
[[nodiscard]] Result<int64_t> ParseStrictInt64(std::string_view payload) {
  if (payload.empty()) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "KV value is not a valid 64-bit integer");
  }
  int64_t val = 0;
  const char* begin = payload.data();
  const char* end = begin + payload.size();
  const auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec == std::errc::result_out_of_range) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "KV integer value out of 64-bit signed range");
  }
  if (ec != std::errc{} || ptr != end) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "KV value is not a valid 64-bit integer");
  }
  return val;
}

// Formats a signed 64-bit integer as canonical ASCII base-10 decimal bytes.
[[nodiscard]] std::string FormatInt64(int64_t val) {
  char buf[32];
  const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), val);
  if (ec != std::errc{}) {
    return std::to_string(val);
  }
  return std::string(buf, static_cast<size_t>(ptr - buf));
}

}  // namespace

// =============================================================================
// KvPrefixScanCursor
// =============================================================================

KvPrefixScanCursor::KvPrefixScanCursor(
    std::unique_ptr<StorageIterator> iter, std::string_view ns,
    std::string lower_bound, int64_t now_unix_us,
    std::atomic<uint64_t>* ttl_expired_counter, std::string after_key)
    : iter_(std::move(iter)),
      ns_(ns),
      lower_bound_(std::move(lower_bound)),
      after_key_(std::move(after_key)),
      now_unix_us_(now_unix_us),
      ttl_expired_counter_(ttl_expired_counter),
      done_(iter_ == nullptr) {}

Result<bool> KvPrefixScanCursor::Next(std::string_view* key_out,
                                      std::string_view* value_out,
                                      int64_t* ttl_ms_out) {
  if (done_ || iter_ == nullptr) {
    return false;
  }

  if (!started_) {
    started_ = true;
    iter_->Seek(lower_bound_);
  } else {
    iter_->Next();
  }

  while (iter_->Valid()) {
    std::string_view dec_ns;
    std::string_view dec_key;
    if (!kv_codec::DecodeKvKey(iter_->Key(), &dec_ns, &dec_key) ||
        dec_ns != ns_) {
      done_ = true;
      return false;
    }

    // Exclusive pagination cursor: skip keys <= `after_key_`.
    if (!after_key_.empty() && dec_key <= after_key_) {
      iter_->Next();
      continue;
    }

    int64_t expire_at_us = 0;
    std::string_view payload;
    if (!kv_codec::DecodeKvValue(iter_->Value(), &expire_at_us, &payload)) {
      iter_->Next();
      continue;
    }

    if (expire_at_us > 0 && now_unix_us_ >= expire_at_us) {
      if (ttl_expired_counter_ != nullptr) {
        ttl_expired_counter_->fetch_add(1u, std::memory_order_relaxed);
      }
      iter_->Next();
      continue;
    }

    if (key_out != nullptr) {
      *key_out = dec_key;
    }
    if (value_out != nullptr) {
      *value_out = payload;
    }
    if (ttl_ms_out != nullptr) {
      *ttl_ms_out = RemainingTtlMs(expire_at_us, now_unix_us_);
    }
    return true;
  }

  done_ = true;
  if (Status st = iter_->status(); !st.ok()) {
    return st;
  }
  return false;
}

// =============================================================================
// KvStore — Construction & Input Validation
// =============================================================================

KvStore::KvStore(RocksEngine* engine, KvStoreOptions opts)
    : engine_(engine), opts_(opts) {}

Status KvStore::ValidateNamespace(std::string_view ns) const {
  if (!kv_codec::IsValidNamespace(ns)) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "KV namespace length must be between 1 and {} bytes (got {})",
        kv_codec::kMaxKvNamespaceBytes, ns.size());
  }
  return Status::Ok();
}

Status KvStore::ValidateKey(std::string_view key) const {
  if (key.size() > opts_.max_key_bytes) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "KV key size {} exceeds maximum allowed {} bytes",
                          key.size(), opts_.max_key_bytes);
  }
  return Status::Ok();
}

Status KvStore::ValidateValue(std::string_view value) const {
  if (value.size() > opts_.max_value_bytes) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "KV value size {} exceeds maximum allowed {} bytes",
                          value.size(), opts_.max_value_bytes);
  }
  return Status::Ok();
}

Result<int64_t> KvStore::ComputeExpireAtUs(int64_t ttl_ms,
                                           int64_t now_us) const {
  if (ttl_ms < 0) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "KV ttl_ms must be non-negative (got {})", ttl_ms);
  }
  if (ttl_ms == 0) {
    return int64_t{0};
  }

  int64_t ttl_us = 0;
  if (__builtin_mul_overflow(ttl_ms, kMicrosPerMilli, &ttl_us)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "KV ttl_ms overflows microsecond timestamp range");
  }
  int64_t expire_at_us = 0;
  if (__builtin_add_overflow(now_us, ttl_us, &expire_at_us) ||
      expire_at_us <= 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "KV expiration deadline overflows 64-bit range");
  }
  return expire_at_us;
}

size_t KvStore::StripeIndex(std::string_view encoded_key) const noexcept {
  const uint64_t h =
      ankerl::unordered_dense::hash<std::string_view>{}(encoded_key);
  return static_cast<size_t>(h & (kNumRmwStripes - 1u));
}

// =============================================================================
// Lock-Free Point & Batch Reads
// =============================================================================

Result<std::optional<std::string>> KvStore::Get(std::string_view ns,
                                                std::string_view key) const {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KvStore is not attached to a RocksEngine");
  }
  if (Status st = ValidateNamespace(ns); !st.ok()) {
    return st;
  }
  if (Status st = ValidateKey(key); !st.ok()) {
    return st;
  }

  gets_.fetch_add(1u, std::memory_order_relaxed);
  const std::string enc_key = kv_codec::EncodeKvKey(ns, key);
  auto raw_res = engine_->GetKv(enc_key);
  if (!raw_res.ok()) {
    return raw_res.status();
  }
  if (!raw_res.value().has_value()) {
    get_misses_.fetch_add(1u, std::memory_order_relaxed);
    return std::optional<std::string>{std::nullopt};
  }

  int64_t expire_at_us = 0;
  std::string_view payload;
  if (!kv_codec::DecodeKvValue(*raw_res.value(), &expire_at_us, &payload)) {
    get_misses_.fetch_add(1u, std::memory_order_relaxed);
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt cf_kv value record");
  }

  if (expire_at_us > 0 && engine_->NowKvUnixUs() >= expire_at_us) {
    ttl_expired_reads_.fetch_add(1u, std::memory_order_relaxed);
    get_misses_.fetch_add(1u, std::memory_order_relaxed);
    return std::optional<std::string>{std::nullopt};
  }

  get_hits_.fetch_add(1u, std::memory_order_relaxed);
  return std::optional<std::string>{std::string(payload)};
}

Result<std::vector<std::optional<std::string>>> KvStore::MultiGet(
    std::string_view ns, std::span<const std::string_view> keys) const {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KvStore is not attached to a RocksEngine");
  }
  if (Status st = ValidateNamespace(ns); !st.ok()) {
    return st;
  }

  const size_t n = keys.size();
  std::vector<std::optional<std::string>> results(n);
  if (n == 0u) {
    return results;
  }

  // Encode all requested keys and sort indices in ascending byte order so
  // `RocksEngine::MultiGetKv` uses RocksDB's `sorted_input = true` fast path.
  std::vector<std::string> encoded_keys;
  encoded_keys.reserve(n);
  for (std::string_view k : keys) {
    if (Status st = ValidateKey(k); !st.ok()) {
      return st;
    }
    encoded_keys.push_back(kv_codec::EncodeKvKey(ns, k));
  }

  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), 0u);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return encoded_keys[a] < encoded_keys[b];
  });

  // Deduplicate identical keys before issuing `DB::MultiGet`.
  std::vector<std::string_view> unique_sorted_keys;
  unique_sorted_keys.reserve(n);
  std::vector<size_t> uniq_idx_for_pos(n, 0u);
  for (size_t i = 0; i < n; ++i) {
    const size_t orig = order[i];
    if (unique_sorted_keys.empty() ||
        unique_sorted_keys.back() != encoded_keys[orig]) {
      unique_sorted_keys.emplace_back(encoded_keys[orig]);
    }
    uniq_idx_for_pos[orig] = unique_sorted_keys.size() - 1u;
  }

  gets_.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
  auto raw_res = engine_->MultiGetKv(unique_sorted_keys);
  if (!raw_res.ok()) {
    return raw_res.status();
  }
  const auto& raw_vals = raw_res.value();

  // Snapshot clock once across the batch for consistent expiration filtering.
  const int64_t now_us = engine_->NowKvUnixUs();
  std::vector<std::optional<std::string>> decoded_unique(raw_vals.size());
  std::vector<bool> expired_unique(raw_vals.size(), false);
  for (size_t u = 0; u < raw_vals.size(); ++u) {
    if (!raw_vals[u].has_value()) {
      continue;
    }
    int64_t expire_at_us = 0;
    std::string_view payload;
    if (!kv_codec::DecodeKvValue(*raw_vals[u], &expire_at_us, &payload)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt cf_kv value record in MultiGet");
    }
    if (expire_at_us > 0 && now_us >= expire_at_us) {
      expired_unique[u] = true;
      continue;
    }
    decoded_unique[u].emplace(payload);
  }

  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t expired_reads = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t u = uniq_idx_for_pos[i];
    if (decoded_unique[u].has_value()) {
      results[i] = decoded_unique[u];
      ++hits;
    } else {
      ++misses;
      if (expired_unique[u]) {
        ++expired_reads;
      }
    }
  }
  get_hits_.fetch_add(hits, std::memory_order_relaxed);
  get_misses_.fetch_add(misses, std::memory_order_relaxed);
  if (expired_reads > 0u) {
    ttl_expired_reads_.fetch_add(expired_reads, std::memory_order_relaxed);
  }

  return results;
}

Result<bool> KvStore::Exists(std::string_view ns, std::string_view key) const {
  auto ttl_res = TtlMs(ns, key);
  if (!ttl_res.ok()) {
    return ttl_res.status();
  }
  return ttl_res.value() != -2;
}

Result<int64_t> KvStore::TtlMs(std::string_view ns,
                               std::string_view key) const {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KvStore is not attached to a RocksEngine");
  }
  if (Status st = ValidateNamespace(ns); !st.ok()) {
    return st;
  }
  if (Status st = ValidateKey(key); !st.ok()) {
    return st;
  }

  const std::string enc_key = kv_codec::EncodeKvKey(ns, key);
  auto raw_res = engine_->GetKv(enc_key);
  if (!raw_res.ok()) {
    return raw_res.status();
  }
  if (!raw_res.value().has_value()) {
    return int64_t{-2};
  }

  int64_t expire_at_us = 0;
  if (!kv_codec::DecodeKvValue(*raw_res.value(), &expire_at_us, nullptr)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt cf_kv value record");
  }

  const int64_t now_us = engine_->NowKvUnixUs();
  if (expire_at_us > 0 && now_us >= expire_at_us) {
    ttl_expired_reads_.fetch_add(1u, std::memory_order_relaxed);
    return int64_t{-2};
  }
  return RemainingTtlMs(expire_at_us, now_us);
}

// =============================================================================
// Linearizable Single-Key & Batch Mutations
// =============================================================================

Result<bool> KvStore::Put(std::string_view ns, std::string_view key,
                          std::string_view value, const KvWriteOptions& opts) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KvStore is not attached to a RocksEngine");
  }
  if (Status st = ValidateNamespace(ns); !st.ok()) {
    return st;
  }
  if (Status st = ValidateKey(key); !st.ok()) {
    return st;
  }
  if (Status st = ValidateValue(value); !st.ok()) {
    return st;
  }

  const std::string enc_key = kv_codec::EncodeKvKey(ns, key);
  std::lock_guard<std::mutex> guard(stripes_[StripeIndex(enc_key)].mu);

  const int64_t now_us = engine_->NowKvUnixUs();
  auto exp_res = ComputeExpireAtUs(opts.ttl_ms, now_us);
  if (!exp_res.ok()) {
    return exp_res.status();
  }

  if (opts.condition != KvPutCondition::NONE) {
    auto cur_res = engine_->GetKv(enc_key);
    if (!cur_res.ok()) {
      return cur_res.status();
    }

    bool live = false;
    if (cur_res.value().has_value()) {
      int64_t cur_exp = 0;
      if (!kv_codec::DecodeKvValue(*cur_res.value(), &cur_exp, nullptr)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt cf_kv value record");
      }
      if (cur_exp > 0 && now_us >= cur_exp) {
        ttl_expired_reads_.fetch_add(1u, std::memory_order_relaxed);
      } else {
        live = true;
      }
    }

    if (opts.condition == KvPutCondition::IF_NOT_EXISTS && live) {
      return false;
    }
    if (opts.condition == KvPutCondition::IF_EXISTS && !live) {
      return false;
    }
  }

  const std::string enc_val = kv_codec::EncodeKvValue(value, exp_res.value());
  if (Status st =
          engine_->PutKv(enc_key, enc_val, EffectiveSyncWal(opts.sync_wal));
      !st.ok()) {
    return st;
  }

  puts_.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

Result<int64_t> KvStore::MultiPut(
    std::string_view ns,
    std::span<const std::pair<std::string_view, std::string_view>> entries,
    int64_t ttl_ms, std::optional<bool> sync_wal) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KvStore is not attached to a RocksEngine");
  }
  if (Status st = ValidateNamespace(ns); !st.ok()) {
    return st;
  }

  // Validate TTL eagerly even when `entries` is empty so invalid negative or
  // overflowing TTLs are never silently accepted.
  if (entries.empty()) {
    auto exp_res = ComputeExpireAtUs(ttl_ms, engine_->NowKvUnixUs());
    if (!exp_res.ok()) {
      return exp_res.status();
    }
    return int64_t{0};
  }

  std::vector<std::string> encoded_keys;
  encoded_keys.reserve(entries.size());
  std::vector<size_t> stripe_ids;
  stripe_ids.reserve(entries.size());
  for (const auto& [k, v] : entries) {
    if (Status st = ValidateKey(k); !st.ok()) {
      return st;
    }
    if (Status st = ValidateValue(v); !st.ok()) {
      return st;
    }
    encoded_keys.push_back(kv_codec::EncodeKvKey(ns, k));
    stripe_ids.push_back(StripeIndex(encoded_keys.back()));
  }

  // Acquire deduplicated stripe mutexes in strictly ascending index order to
  // guarantee deadlock-free atomicity across concurrent `MultiPut` calls.
  std::sort(stripe_ids.begin(), stripe_ids.end());
  stripe_ids.erase(std::unique(stripe_ids.begin(), stripe_ids.end()),
                   stripe_ids.end());

  std::vector<std::unique_lock<std::mutex>> locks;
  locks.reserve(stripe_ids.size());
  for (size_t sid : stripe_ids) {
    locks.emplace_back(stripes_[sid].mu);
  }

  const int64_t now_us = engine_->NowKvUnixUs();
  auto exp_res = ComputeExpireAtUs(ttl_ms, now_us);
  if (!exp_res.ok()) {
    return exp_res.status();
  }
  const int64_t expire_at_us = exp_res.value();

  StorageWriteBatch batch = engine_->NewWriteBatch();
  for (size_t i = 0; i < entries.size(); ++i) {
    const std::string enc_val =
        kv_codec::EncodeKvValue(entries[i].second, expire_at_us);
    batch.PutKv(encoded_keys[i], enc_val);
  }

  if (Status st = engine_->WriteBatch(&batch, EffectiveSyncWal(sync_wal));
      !st.ok()) {
    return st;
  }

  puts_.fetch_add(static_cast<uint64_t>(entries.size()),
                  std::memory_order_relaxed);
  return static_cast<int64_t>(entries.size());
}

Result<bool> KvStore::Delete(std::string_view ns, std::string_view key,
                             std::optional<bool> sync_wal) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KvStore is not attached to a RocksEngine");
  }
  if (Status st = ValidateNamespace(ns); !st.ok()) {
    return st;
  }
  if (Status st = ValidateKey(key); !st.ok()) {
    return st;
  }

  const std::string enc_key = kv_codec::EncodeKvKey(ns, key);
  std::lock_guard<std::mutex> guard(stripes_[StripeIndex(enc_key)].mu);

  auto cur_res = engine_->GetKv(enc_key);
  if (!cur_res.ok()) {
    return cur_res.status();
  }
  if (!cur_res.value().has_value()) {
    return false;
  }

  int64_t cur_exp = 0;
  if (!kv_codec::DecodeKvValue(*cur_res.value(), &cur_exp, nullptr)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt cf_kv value record");
  }
  const bool was_live = !(cur_exp > 0 && engine_->NowKvUnixUs() >= cur_exp);
  if (!was_live) {
    ttl_expired_reads_.fetch_add(1u, std::memory_order_relaxed);
  }

  if (Status st = engine_->DeleteKv(enc_key, EffectiveSyncWal(sync_wal));
      !st.ok()) {
    return st;
  }

  if (was_live) {
    deletes_.fetch_add(1u, std::memory_order_relaxed);
  }
  return was_live;
}

Status KvStore::DeletePrefix(std::string_view ns, std::string_view prefix,
                             std::optional<bool> sync_wal) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KvStore is not attached to a RocksEngine");
  }
  if (Status st = ValidateNamespace(ns); !st.ok()) {
    return st;
  }
  if (Status st = ValidateKey(prefix); !st.ok()) {
    return st;
  }

  const auto [lower, upper] = kv_codec::EncodeKvPrefixRange(ns, prefix);

  // Acquire all RMW stripe mutexes in strictly ascending index order around
  // `DeleteRangeKv` so concurrent `IncrBy`, `CompareAndSwap`, `Put(NX/XX)`,
  // `Expire`, `Delete`, and `MultiPut` remain strictly linearizable with
  // `DeletePrefix` (zero hot-path overhead for single-key operations).
  std::vector<std::unique_lock<std::mutex>> locks;
  locks.reserve(kNumRmwStripes);
  for (size_t sid = 0; sid < kNumRmwStripes; ++sid) {
    locks.emplace_back(stripes_[sid].mu);
  }

  if (Status st =
          engine_->DeleteRangeKv(lower, upper, EffectiveSyncWal(sync_wal));
      !st.ok()) {
    return st;
  }

  prefix_deletes_.fetch_add(1u, std::memory_order_relaxed);
  return Status::Ok();
}

Result<bool> KvStore::Expire(std::string_view ns, std::string_view key,
                             int64_t ttl_ms, std::optional<bool> sync_wal) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KvStore is not attached to a RocksEngine");
  }
  if (Status st = ValidateNamespace(ns); !st.ok()) {
    return st;
  }
  if (Status st = ValidateKey(key); !st.ok()) {
    return st;
  }

  const std::string enc_key = kv_codec::EncodeKvKey(ns, key);
  std::lock_guard<std::mutex> guard(stripes_[StripeIndex(enc_key)].mu);

  const int64_t now_us = engine_->NowKvUnixUs();
  auto exp_res = ComputeExpireAtUs(ttl_ms, now_us);
  if (!exp_res.ok()) {
    return exp_res.status();
  }

  auto cur_res = engine_->GetKv(enc_key);
  if (!cur_res.ok()) {
    return cur_res.status();
  }
  if (!cur_res.value().has_value()) {
    return false;
  }

  int64_t cur_exp = 0;
  std::string_view payload;
  if (!kv_codec::DecodeKvValue(*cur_res.value(), &cur_exp, &payload)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt cf_kv value record");
  }
  if (cur_exp > 0 && now_us >= cur_exp) {
    ttl_expired_reads_.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }

  const std::string enc_val = kv_codec::EncodeKvValue(payload, exp_res.value());
  if (Status st = engine_->PutKv(enc_key, enc_val, EffectiveSyncWal(sync_wal));
      !st.ok()) {
    return st;
  }

  puts_.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

Result<int64_t> KvStore::IncrBy(std::string_view ns, std::string_view key,
                                int64_t delta, std::optional<bool> sync_wal) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KvStore is not attached to a RocksEngine");
  }
  if (Status st = ValidateNamespace(ns); !st.ok()) {
    return st;
  }
  if (Status st = ValidateKey(key); !st.ok()) {
    return st;
  }

  const std::string enc_key = kv_codec::EncodeKvKey(ns, key);
  std::lock_guard<std::mutex> guard(stripes_[StripeIndex(enc_key)].mu);

  int64_t current = 0;
  int64_t expire_at_us = 0;

  auto cur_res = engine_->GetKv(enc_key);
  if (!cur_res.ok()) {
    return cur_res.status();
  }
  if (cur_res.value().has_value()) {
    int64_t cur_exp = 0;
    std::string_view payload;
    if (!kv_codec::DecodeKvValue(*cur_res.value(), &cur_exp, &payload)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt cf_kv value record");
    }
    if (cur_exp > 0 && engine_->NowKvUnixUs() >= cur_exp) {
      ttl_expired_reads_.fetch_add(1u, std::memory_order_relaxed);
    } else {
      auto parsed_res = ParseStrictInt64(payload);
      if (!parsed_res.ok()) {
        return parsed_res.status();
      }
      current = parsed_res.value();
      expire_at_us = cur_exp;
    }
  }

  int64_t next_val = 0;
  if (__builtin_add_overflow(current, delta, &next_val)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "KV integer increment overflows 64-bit signed range");
  }

  const std::string formatted = FormatInt64(next_val);
  const std::string enc_val = kv_codec::EncodeKvValue(formatted, expire_at_us);
  if (Status st = engine_->PutKv(enc_key, enc_val, EffectiveSyncWal(sync_wal));
      !st.ok()) {
    return st;
  }

  incrs_.fetch_add(1u, std::memory_order_relaxed);
  puts_.fetch_add(1u, std::memory_order_relaxed);
  return next_val;
}

Result<bool> KvStore::CompareAndSwap(std::string_view ns, std::string_view key,
                                     std::optional<std::string_view> expected,
                                     std::optional<std::string_view> new_value,
                                     int64_t ttl_ms,
                                     std::optional<bool> sync_wal) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KvStore is not attached to a RocksEngine");
  }
  if (Status st = ValidateNamespace(ns); !st.ok()) {
    return st;
  }
  if (Status st = ValidateKey(key); !st.ok()) {
    return st;
  }
  if (new_value.has_value()) {
    if (Status st = ValidateValue(*new_value); !st.ok()) {
      return st;
    }
  }

  const std::string enc_key = kv_codec::EncodeKvKey(ns, key);
  std::lock_guard<std::mutex> guard(stripes_[StripeIndex(enc_key)].mu);

  const int64_t now_us = engine_->NowKvUnixUs();
  int64_t expire_at_us = 0;
  if (new_value.has_value()) {
    auto exp_res = ComputeExpireAtUs(ttl_ms, now_us);
    if (!exp_res.ok()) {
      return exp_res.status();
    }
    expire_at_us = exp_res.value();
  } else if (ttl_ms < 0) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "KV ttl_ms must be non-negative (got {})", ttl_ms);
  }

  auto cur_res = engine_->GetKv(enc_key);
  if (!cur_res.ok()) {
    return cur_res.status();
  }

  bool cur_live = false;
  std::string_view cur_payload;
  if (cur_res.value().has_value()) {
    int64_t cur_exp = 0;
    if (!kv_codec::DecodeKvValue(*cur_res.value(), &cur_exp, &cur_payload)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt cf_kv value record");
    }
    if (cur_exp > 0 && now_us >= cur_exp) {
      ttl_expired_reads_.fetch_add(1u, std::memory_order_relaxed);
    } else {
      cur_live = true;
    }
  }

  const bool matched = expected.has_value()
                           ? (cur_live && cur_payload == *expected)
                           : (!cur_live);
  if (!matched) {
    cas_failures_.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }

  if (!new_value.has_value()) {
    // Compare-And-Delete (e.g., atomic lease/lock release).
    if (cur_res.value().has_value()) {
      if (Status st = engine_->DeleteKv(enc_key, EffectiveSyncWal(sync_wal));
          !st.ok()) {
        return st;
      }
      if (cur_live) {
        deletes_.fetch_add(1u, std::memory_order_relaxed);
      }
    }
  } else {
    const std::string enc_val =
        kv_codec::EncodeKvValue(*new_value, expire_at_us);
    if (Status st =
            engine_->PutKv(enc_key, enc_val, EffectiveSyncWal(sync_wal));
        !st.ok()) {
      return st;
    }
    puts_.fetch_add(1u, std::memory_order_relaxed);
  }

  cas_successes_.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

// =============================================================================
// Prefix Scans, Manual Compaction & Observability
// =============================================================================

Result<std::unique_ptr<KvPrefixScanCursor>> KvStore::NewPrefixScanCursor(
    std::string_view ns, std::string_view prefix,
    std::string_view after_key) const {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KvStore is not attached to a RocksEngine");
  }
  if (Status st = ValidateNamespace(ns); !st.ok()) {
    return st;
  }
  if (Status st = ValidateKey(prefix); !st.ok()) {
    return st;
  }

  scans_.fetch_add(1u, std::memory_order_relaxed);
  auto [lower, upper] = kv_codec::EncodeKvPrefixRange(ns, prefix);
  if (!after_key.empty()) {
    std::string after_enc = kv_codec::EncodeKvKey(ns, after_key);
    if (after_enc > lower) {
      lower = std::move(after_enc);
    }
  }

  // If `after_key` already moved `lower` at or past `upper`, the range is
  // provably empty — return an exhausted cursor without violating RocksDB's
  // `iterate_lower_bound <= iterate_upper_bound` contract.
  if (lower >= upper) {
    return std::make_unique<KvPrefixScanCursor>(
        nullptr, ns, std::move(lower), engine_->NowKvUnixUs(),
        &ttl_expired_reads_, std::string(after_key));
  }

  // `cf_kv` uses `KvNamespacePrefixTransform` (`[4B ns_len][ns][0x00]`) with
  // `prefix_same_as_start = true`. When `upper` is the namespace-end sentinel
  // `[4B ns_len][ns][0x01]` (empty prefix or all-`0xFF` prefix), omit
  // `iterate_upper_bound` so `iterate_upper_bound` never lies outside `lower`'s
  // extracted prefix domain — `prefix_same_as_start = true` already enforces
  // the exact namespace boundary.
  const size_t ns_prefix_len = sizeof(uint32_t) + ns.size() + 1u;
  const bool upper_in_same_ns_prefix =
      (upper.size() >= ns_prefix_len &&
       std::string_view(upper).substr(0, ns_prefix_len) ==
           std::string_view(lower).substr(0, ns_prefix_len));
  const std::string_view iter_upper =
      upper_in_same_ns_prefix ? std::string_view(upper) : std::string_view();

  auto iter = engine_->NewKvRangeIterator(lower, iter_upper);
  if (iter == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "failed to allocate cf_kv range iterator");
  }

  return std::make_unique<KvPrefixScanCursor>(
      std::move(iter), ns, std::move(lower), engine_->NowKvUnixUs(),
      &ttl_expired_reads_, std::string(after_key));
}

Status KvStore::ForEachPrefix(
    std::string_view ns, std::string_view prefix, std::string_view after_key,
    const std::function<Result<bool>(std::string_view key,
                                     std::string_view value, int64_t ttl_ms)>&
        visitor) const {
  auto cur_res = NewPrefixScanCursor(ns, prefix, after_key);
  if (!cur_res.ok()) {
    return cur_res.status();
  }
  auto& cursor = *cur_res.value();

  std::string_view k;
  std::string_view v;
  int64_t ttl_ms = -1;
  while (true) {
    auto next_res = cursor.Next(&k, &v, &ttl_ms);
    if (!next_res.ok()) {
      return next_res.status();
    }
    if (!next_res.value()) {
      break;
    }
    auto keep_res = visitor(k, v, ttl_ms);
    if (!keep_res.ok()) {
      return keep_res.status();
    }
    if (!keep_res.value()) {
      break;
    }
  }
  return Status::Ok();
}

Result<std::vector<KvEntry>> KvStore::PrefixScan(
    std::string_view ns, std::string_view prefix,
    const KvScanOptions& opts) const {
  std::vector<KvEntry> out;
  if (opts.limit > 0u) {
    out.reserve(std::min<size_t>(opts.limit, 1024u));
  }

  Status st = ForEachPrefix(ns, prefix, opts.after_key,
                            [&](std::string_view k, std::string_view v,
                                int64_t ttl_ms) -> Result<bool> {
                              KvEntry entry;
                              entry.key.assign(k);
                              if (opts.include_values) {
                                entry.value.assign(v);
                              }
                              entry.ttl_ms = ttl_ms;
                              out.push_back(std::move(entry));
                              if (opts.limit > 0u && out.size() >= opts.limit) {
                                return false;
                              }
                              return true;
                            });
  if (!st.ok()) {
    return st;
  }
  return out;
}

Status KvStore::Compact(std::atomic<bool>* canceled) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "KvStore is not attached to a RocksEngine");
  }
  return engine_->CompactKv(canceled);
}

KvTelemetrySnapshot KvStore::SnapshotStats() const {
  KvTelemetrySnapshot snap;
  snap.gets = gets_.load(std::memory_order_relaxed);
  snap.get_hits = get_hits_.load(std::memory_order_relaxed);
  snap.get_misses = get_misses_.load(std::memory_order_relaxed);
  snap.puts = puts_.load(std::memory_order_relaxed);
  snap.deletes = deletes_.load(std::memory_order_relaxed);
  snap.prefix_deletes = prefix_deletes_.load(std::memory_order_relaxed);
  snap.incrs = incrs_.load(std::memory_order_relaxed);
  snap.cas_successes = cas_successes_.load(std::memory_order_relaxed);
  snap.cas_failures = cas_failures_.load(std::memory_order_relaxed);
  snap.scans = scans_.load(std::memory_order_relaxed);
  snap.ttl_expired_reads = ttl_expired_reads_.load(std::memory_order_relaxed);
  snap.direct_plan_hits = direct_plan_hits_.load(std::memory_order_relaxed);

  if (engine_ != nullptr) {
    const KvCfStorageStats cf_stats = engine_->GetKvCfStats();
    snap.ttl_compacted_keys = cf_stats.ttl_compacted_keys;
    snap.estimated_keys = cf_stats.estimated_keys;
    snap.sst_bytes = cf_stats.sst_bytes;
    snap.memtable_bytes = cf_stats.memtable_bytes;
  }
  return snap;
}

}  // namespace rocksql
