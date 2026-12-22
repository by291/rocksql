#pragma once

// =============================================================================
// storage/toast_codec.hpp — Per-Column TOAST Encoding, Compression & Resolution
// =============================================================================
//
// Implements RockSQL's PostgreSQL-style per-column TOAST codec for large
// variable-length columns (`JSONB`, `TEXT`, `BYTEA`), separating compact hot
// rows in `cf_data` from multi-kilobyte/megabyte values in `cf_blob` (`0x04`):
//
//   1. `INLINE_COMPRESSED` (`tag = 0x01`, `6 + N` bytes):
//        `[tag=0x01: 1B][codec: 1B][raw_size: 4B LE][compressed_bytes: N B]`
//      Self-contained inside `cf_data`; decompresses with zero `cf_blob` I/O
//      even when `ToastResolver* == nullptr`.
//
//   2. `EXTERNAL_POINTER` (`tag = 0x02`, fixed `28` bytes):
//        `[tag=0x02: 1B][codec: 1B][reserved=0: 2B]`
//        `[raw_size: 4B LE][stored_size: 4B LE]`
//        `[storage_id: 4B LE][col_id: 4B LE][blob_id: 8B LE]`
//      Self-describing pointer reconstructing the 17-byte `cf_blob` key
//      `[0x04][storage_id: 4B BE][col_id: 4B BE][blob_id: 8B BE]` across
//      arbitrary schema evolutions.
//
// Layer Boundary Invariant:
//   Depends strictly on `common/` and `storage/` (zero `txn/`, `catalog/`, or
//   `<lz4.h>`/`<zstd.h>` in headers; compression libraries are confined to
//   `src/storage/toast_codec.cpp`).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "storage/scan_options.hpp"
#include "storage/storage_access.hpp"

namespace rocksql {

// Leading 1-byte wire tag carried by every cell whose `toast_bitmap` bit is 1.
enum class ToastCellTag : uint8_t {
  INLINE_COMPRESSED = 0x01,
  EXTERNAL_POINTER = 0x02,
};

// Compression algorithm applied before storing a TOAST cell inline or into
// `cf_blob` (where RocksDB BlobDB keeps `blob_compression_type = kNoCompression`
// to prevent double compression).
enum class ToastCompression : uint8_t {
  NONE = 0,
  LZ4 = 1,
  ZSTD = 2,
};

// Per-table TOAST storage policy persisted in `TableCatalogEntry` and exposed
// via `WITH (toast_threshold = ..., toast_compression = ...)`.
struct ToastStorageOptions {
  static constexpr uint32_t kDefaultToastThreshold = 4096;
  static constexpr uint32_t kMinToastThreshold = 256;
  static constexpr uint32_t kMaxToastThreshold = 16u * 1024u * 1024u;
  static constexpr uint32_t kDefaultInlineCompressMin = 1024;

  // Minimum raw byte size before externalizing a column to `cf_blob`.
  // `0` disables externalization (inline compression still applies when
  // `compression != NONE`). Valid non-zero range: `[256, 16 MiB]`.
  uint32_t toast_threshold = kDefaultToastThreshold;

  // Minimum raw byte size before attempting inline compression (internally
  // clamped to `toast_threshold` when `0 < toast_threshold < 1024`).
  uint32_t inline_compress_min = kDefaultInlineCompressMin;

  ToastCompression compression = ToastCompression::LZ4;

  bool operator==(const ToastStorageOptions&) const = default;
};

// Returns true iff `id` participates in per-column TOAST encoding/detoasting.
constexpr bool IsToastEligibleType(TypeId id) noexcept {
  return id == TypeId::JSONB || id == TypeId::TEXT || id == TypeId::BYTEA ||
         id == TypeId::GEOMETRY;
}

// Self-describing 28-byte out-of-line blob reference persisted inside `cf_data`
// whenever a column value is externalized to `cf_blob`.
struct ExternalToastPointer {
  static constexpr size_t kEncodedBytes = 28;

  ToastCompression codec = ToastCompression::NONE;
  uint32_t raw_size = 0;
  uint32_t stored_size = 0;
  uint32_t storage_id = 0;
  uint32_t col_id = 0;
  uint64_t blob_id = 0;

  [[nodiscard]] std::string Encode() const;
  void EncodeInto(std::string* out) const;
  [[nodiscard]] static Result<ExternalToastPointer> Decode(
      std::string_view bytes);

  // Reconstructs the exact 17-byte `cf_blob` key for this external value.
  [[nodiscard]] std::string BlobKey() const;

  bool operator==(const ExternalToastPointer&) const = default;
};

// Abstract snapshot/transaction-scoped resolver for out-of-line `cf_blob`
// values. Keeps `storage/` and `catalog/` decoupled from `Transaction`.
class ToastResolver {
 public:
  virtual ~ToastResolver() = default;

  // Resolves a single `cf_blob` key (`0x04...`). Returns `std::nullopt` if
  // absent or tombstoned at the resolver's visibility timestamp.
  [[nodiscard]] virtual Result<std::optional<std::string>> GetBlob(
      std::string_view blob_key) const = 0;

  // Resolves a batch of `cf_blob` keys in 1:1 positional correspondence.
  [[nodiscard]] virtual Result<std::vector<std::optional<std::string>>>
  MultiGetBlobs(std::span<const std::string_view> blob_keys) const = 0;

  // Optional telemetry hook called by scan/decode paths whenever physical
  // `cf_blob` payloads are fetched.
  virtual void RecordToastFetch(uint64_t /*fetches*/,
                                uint64_t /*bytes*/) const noexcept {}
};

// Snapshot-scoped `ToastResolver` reading directly from `StorageAccess` at a
// fixed MVCC timestamp `read_ts`. Used by background HTAP/sidecar readers,
// `ANALYZE`, and post-snapshot `READ COMMITTED` visibility checks
// (`effective_ts = std::max(row_commit_ts, txn->read_ts())`).
class SnapshotToastResolver final : public ToastResolver {
 public:
  SnapshotToastResolver(const StorageAccess* storage, uint64_t read_ts,
                        ScanReadOptions scan_opts = kOltpScanReadOptions)
      : storage_(storage), read_ts_(read_ts), scan_opts_(scan_opts) {}

  [[nodiscard]] Result<std::optional<std::string>> GetBlob(
      std::string_view blob_key) const override;

  [[nodiscard]] Result<std::vector<std::optional<std::string>>> MultiGetBlobs(
      std::span<const std::string_view> blob_keys) const override;

  void RecordToastFetch(uint64_t fetches,
                        uint64_t bytes) const noexcept override {
    toast_fetches_ += fetches;
    toast_bytes_ += bytes;
  }

  [[nodiscard]] uint64_t toast_fetches() const noexcept {
    return toast_fetches_;
  }
  [[nodiscard]] uint64_t toast_bytes() const noexcept { return toast_bytes_; }
  void ResetTelemetry() const noexcept {
    toast_fetches_ = 0;
    toast_bytes_ = 0;
  }

 private:
  const StorageAccess* storage_ = nullptr;
  uint64_t read_ts_ = 0;
  ScanReadOptions scan_opts_ = kOltpScanReadOptions;
  mutable uint64_t toast_fetches_ = 0;
  mutable uint64_t toast_bytes_ = 0;
};

// Encoded representation of a single cell produced by `ToastCodec::EncodeCell`.
struct ToastEncodedCell {
  // True iff `cell_bytes` carries a `ToastCellTag` header and requires the
  // column's `toast_bitmap` bit to be set.
  bool is_toasted = false;

  // Cell payload to append into the `cf_data` row (`raw_bytes`,
  // `INLINE_COMPRESSED`, or 28-byte `EXTERNAL_POINTER`).
  std::string cell_bytes;

  // Populated iff `cell_bytes` is an `EXTERNAL_POINTER`: `(blob_key, payload)`
  // to stage into `cf_blob` atomically alongside the `cf_data` row write.
  std::optional<std::pair<std::string, std::string>> external_blob;
};

// Per-column passthrough descriptor used by `ToastCodec::EncodeRowWithToast`
// to copy unmodified cells (including 28-byte `EXTERNAL_POINTER`s or
// `INLINE_COMPRESSED` cells) verbatim from `old_raw_row` with zero `cf_blob`
// reads or writes.
struct PreservedToastCell {
  bool use_raw = false;
  bool is_null = false;
  bool is_toasted = false;
  std::string_view raw_cell;
};

// Encoded `cf_data` row together with any newly allocated `cf_blob` entries
// that the caller must buffer via `Transaction::BufferPut`.
struct ToastEncodedRow {
  std::string encoded_row;
  std::vector<std::pair<std::string, std::string>> new_blobs;
};

// Stateless utility class implementing TOAST compression, decompression,
// encoding, single-cell resolution, and row-level encoding/pointer extraction.
class ToastCodec {
 public:
  static constexpr size_t kInlineCompressedHeaderBytes = 6;
  static constexpr uint32_t kMaxDecompressedBytes = 256u * 1024u * 1024u;

  // Canonical lowercase name (`"none"`, `"lz4"`, `"zstd"`) for reloptions and
  // `pg_class.reloptions` formatting.
  [[nodiscard]] static std::string_view CompressionName(
      ToastCompression c) noexcept;

  // Case-insensitive parser for `toast_compression` reloption values.
  [[nodiscard]] static std::optional<ToastCompression> ParseCompressionName(
      std::string_view name) noexcept;

  // Attempts to compress `raw` using `codec`, succeeding only if the output
  // fits within `max_output_bytes`. Returns `std::nullopt` when incompressible
  // or `codec == NONE`, and an error only on unexpected codec failure.
  [[nodiscard]] static Result<std::optional<std::string>> CompressBounded(
      std::string_view raw, ToastCompression codec, size_t max_output_bytes);

  // Decompresses `compressed` produced by `codec` into an exact `raw_size`
  // byte string. Rejects corrupt lengths or codecs with `INTERNAL_ERROR`.
  [[nodiscard]] static Result<std::string> DecompressPayload(
      std::string_view compressed, ToastCompression codec, uint32_t raw_size);

  // Encodes one non-NULL toast-eligible varlen payload (`JSONB`/`TEXT`/`BYTEA`)
  // according to `opts`, allocating a fresh `blob_id` via `alloc_blob_id` only
  // when externalization is chosen.
  [[nodiscard]] static Result<ToastEncodedCell> EncodeCell(
      std::string_view raw_bytes, uint32_t storage_id, uint32_t col_id,
      const ToastStorageOptions& opts,
      const std::function<Result<uint64_t>()>& alloc_blob_id);

  // Convenience overload allocating blob IDs directly from `StorageAccess`.
  [[nodiscard]] static Result<ToastEncodedCell> EncodeCell(
      std::string_view raw_bytes, uint32_t storage_id, uint32_t col_id,
      const ToastStorageOptions& opts, StorageAccess* storage);

  // Decompresses an `INLINE_COMPRESSED` cell payload (`tag == 0x01`).
  [[nodiscard]] static Result<std::string> ResolveInlineCompressed(
      std::string_view cell_bytes);

  // Validates `stored_payload.size() == ptr.stored_size` and decompresses (if
  // `ptr.codec != NONE`) an external `cf_blob` value to its exact `raw_size`.
  [[nodiscard]] static Result<std::string> ResolveExternalBlob(
      const ExternalToastPointer& ptr, std::string_view stored_payload);

  // Resolves any TOAST-encoded cell (`INLINE_COMPRESSED` or `EXTERNAL_POINTER`)
  // to its raw uncompressed varlen bytes. `INLINE_COMPRESSED` cells succeed
  // even when `resolver == nullptr`; `EXTERNAL_POINTER` cells require a
  // non-null `resolver` and invoke `resolver->RecordToastFetch(1, stored_size)`.
  [[nodiscard]] static Result<std::string> ResolveCellBytes(
      std::string_view cell_bytes, const ToastResolver* resolver);

  // Resolves a TOAST-encoded cell and constructs the typed `Value`
  // (`TEXT`, `BYTEA`, `JSONB`, or fallback `DecodeCellPayload`).
  [[nodiscard]] static Result<Value> DecodeToastedCellValue(
      const LogicalType& type, std::string_view cell_bytes,
      const ToastResolver* resolver);

  // Returns true iff `st` reports a missing `cf_blob` entry (used by async
  // sidecar delta replay / flush paths to trigger a clean snapshot rebuild
  // after MVCC GC reclaims superseded blobs).
  [[nodiscard]] static bool IsMissingBlobError(const Status& st) noexcept {
    return !st.ok() &&
           st.message().find("missing cf_blob entry") != std::string::npos;
  }

  // Extracts all `EXTERNAL_POINTER` descriptors embedded in `raw_row` without
  // reading `cf_blob` or consulting any catalog schema. Runs in O(1) when
  // `!RowCodec::HasToastMeta(raw_row)`.
  [[nodiscard]] static Status ExtractExternalToastPointers(
      std::string_view raw_row, std::vector<ExternalToastPointer>* out_ptrs);

  // Encodes a full live table row with per-column TOAST decisions.
  //
  // When `preserved` is non-empty (size == `values.size()`), any column `i`
  // with `preserved[i].use_raw == true` copies `preserved[i]` verbatim into
  // the new row without touching `values[i]` or `cf_blob`. Small rows with
  // zero toasted cells automatically compact back to zero-overhead v2 layout.
  [[nodiscard]] static Result<ToastEncodedRow> EncodeRowWithToast(
      uint16_t schema_version, uint32_t storage_id,
      std::span<const uint32_t> col_ids, std::span<const Value> values,
      const ToastStorageOptions& opts, StorageAccess* storage,
      std::span<const PreservedToastCell> preserved = {});
};

}  // namespace rocksql
