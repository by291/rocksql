// =============================================================================
// storage/toast_codec.cpp — Per-Column TOAST Compression & Resolution Engine
// =============================================================================
//
// Confines `<lz4.h>` and `<zstd.h>` strictly to this translation unit inside
// `rocksql_storage` (enforced by `scripts/check_layer_deps.py`).
// =============================================================================

#include "storage/toast_codec.hpp"

#include <lz4.h>
#include <zstd.h>

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/types/composite_codec.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"

namespace rocksql {
namespace {

// ZSTD level 3 balances strong compression ratio on large JSONB/TEXT documents
// with fast single-document ingestion latency.
constexpr int kZstdToastLevel = 3;

// Computes the maximum acceptable output byte size satisfying our >= 12.5%
// compression savings rule (`out_size <= raw_size - (raw_size >> 3)`).
size_t MaxSavingsTarget(size_t raw_size) noexcept {
  return raw_size - (raw_size >> 3);
}

// Returns raw payload bytes for a non-NULL toast-eligible `Value`.
std::string_view ExtractToastEligibleBytes(const Value& val) noexcept {
  switch (val.Type().id) {
    case TypeId::TEXT:
      return val.GetText();
    case TypeId::BYTEA:
      return val.GetBytea();
    case TypeId::JSONB:
      return val.GetJsonb();
    case TypeId::GEOMETRY:
      return val.GetGeometryBytes();
    default:
      return {};
  }
}

}  // namespace

// =============================================================================
// ExternalToastPointer Wire Serialization (Fixed 28 Bytes)
// =============================================================================

void ExternalToastPointer::EncodeInto(std::string* out) const {
  assert(out != nullptr);
  const size_t start = out->size();
  out->resize(start + kEncodedBytes);
  char* dst = out->data() + start;

  dst[0] = static_cast<char>(ToastCellTag::EXTERNAL_POINTER);
  dst[1] = static_cast<char>(codec);
  dst[2] = '\0';
  dst[3] = '\0';

  binary_codec::EncodeU32Le(raw_size, dst + 4);
  binary_codec::EncodeU32Le(stored_size, dst + 8);
  binary_codec::EncodeU32Le(storage_id, dst + 12);
  binary_codec::EncodeU32Le(col_id, dst + 16);
  binary_codec::EncodeU64Le(blob_id, dst + 20);
}

std::string ExternalToastPointer::Encode() const {
  std::string out;
  out.reserve(kEncodedBytes);
  EncodeInto(&out);
  return out;
}

Result<ExternalToastPointer> ExternalToastPointer::Decode(
    std::string_view bytes) {
  if (bytes.size() != kEncodedBytes) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ExternalToastPointer::Decode: expected {} bytes, got {}",
        kEncodedBytes, bytes.size());
  }

  const uint8_t tag = static_cast<uint8_t>(bytes[0]);
  if (tag != static_cast<uint8_t>(ToastCellTag::EXTERNAL_POINTER)) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ExternalToastPointer::Decode: unexpected tag 0x{:02x}", tag);
  }

  const uint8_t raw_codec = static_cast<uint8_t>(bytes[1]);
  if (raw_codec > static_cast<uint8_t>(ToastCompression::ZSTD)) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ExternalToastPointer::Decode: unknown compression codec {}",
        raw_codec);
  }

  const uint16_t reserved = binary_codec::DecodeU16Le(bytes.data() + 2);
  if (reserved != 0) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ExternalToastPointer::Decode: non-zero reserved field 0x{:04x}",
        reserved);
  }

  ExternalToastPointer ptr;
  ptr.codec = static_cast<ToastCompression>(raw_codec);
  ptr.raw_size = binary_codec::DecodeU32Le(bytes.data() + 4);
  ptr.stored_size = binary_codec::DecodeU32Le(bytes.data() + 8);
  ptr.storage_id = binary_codec::DecodeU32Le(bytes.data() + 12);
  ptr.col_id = binary_codec::DecodeU32Le(bytes.data() + 16);
  ptr.blob_id = binary_codec::DecodeU64Le(bytes.data() + 20);

  if (ptr.raw_size > ToastCodec::kMaxDecompressedBytes ||
      ptr.stored_size > ToastCodec::kMaxDecompressedBytes) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExternalToastPointer::Decode: pointer size exceeds maximum limit");
  }

  if (ptr.codec == ToastCompression::NONE && ptr.raw_size != ptr.stored_size) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ExternalToastPointer::Decode: uncompressed pointer raw_size ({}) != "
        "stored_size ({})",
        ptr.raw_size, ptr.stored_size);
  }

  return ptr;
}

std::string ExternalToastPointer::BlobKey() const {
  return KeyCodec::EncodeBlobKey(storage_id, col_id, blob_id);
}

// =============================================================================
// SnapshotToastResolver
// =============================================================================

Result<std::optional<std::string>> SnapshotToastResolver::GetBlob(
    std::string_view blob_key) const {
  if (storage_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SnapshotToastResolver::GetBlob: null StorageAccess");
  }
  return storage_->GetBlobAtTimestamp(blob_key, read_ts_, scan_opts_);
}

Result<std::vector<std::optional<std::string>>>
SnapshotToastResolver::MultiGetBlobs(
    std::span<const std::string_view> blob_keys) const {
  if (storage_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SnapshotToastResolver::MultiGetBlobs: null StorageAccess");
  }
  return storage_->MultiGetBlobsAtTimestamp(blob_keys, read_ts_, scan_opts_);
}

// =============================================================================
// ToastCodec Helpers: Compression, Decompression, Encoding & Resolution
// =============================================================================

std::string_view ToastCodec::CompressionName(ToastCompression c) noexcept {
  switch (c) {
    case ToastCompression::NONE:
      return "none";
    case ToastCompression::LZ4:
      return "lz4";
    case ToastCompression::ZSTD:
      return "zstd";
  }
  return "lz4";
}

std::optional<ToastCompression> ToastCodec::ParseCompressionName(
    std::string_view name) noexcept {
  std::string lower;
  lower.reserve(name.size());
  for (char ch : name) {
    lower.push_back(
        static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }

  if (lower == "none") {
    return ToastCompression::NONE;
  }
  if (lower == "lz4") {
    return ToastCompression::LZ4;
  }
  if (lower == "zstd") {
    return ToastCompression::ZSTD;
  }
  return std::nullopt;
}

Result<std::optional<std::string>> ToastCodec::CompressBounded(
    std::string_view raw, ToastCompression codec, size_t max_output_bytes) {
  if (codec == ToastCompression::NONE || raw.empty() || max_output_bytes == 0) {
    return std::optional<std::string>{std::nullopt};
  }

  if (codec == ToastCompression::LZ4) {
    if (raw.size() > static_cast<size_t>(LZ4_MAX_INPUT_SIZE) ||
        max_output_bytes >
            static_cast<size_t>(std::numeric_limits<int>::max())) {
      return std::optional<std::string>{std::nullopt};
    }

    std::string comp(max_output_bytes, '\0');
    const int written = LZ4_compress_default(
        raw.data(), comp.data(), static_cast<int>(raw.size()),
        static_cast<int>(max_output_bytes));
    if (written <= 0 || static_cast<size_t>(written) > max_output_bytes) {
      return std::optional<std::string>{std::nullopt};
    }
    comp.resize(static_cast<size_t>(written));
    return std::optional<std::string>{std::move(comp)};
  }

  if (codec == ToastCompression::ZSTD) {
    std::string comp(max_output_bytes, '\0');
    const size_t written = ZSTD_compress(
        comp.data(), max_output_bytes, raw.data(), raw.size(), kZstdToastLevel);
    if (ZSTD_isError(written)) {
      // Treat destination-too-small as incompressible; surface genuine errors
      // only if something unexpected happens, otherwise fall back cleanly.
      return std::optional<std::string>{std::nullopt};
    }
    if (written == 0 || written > max_output_bytes) {
      return std::optional<std::string>{std::nullopt};
    }
    comp.resize(written);
    return std::optional<std::string>{std::move(comp)};
  }

  return Status::Errorf(SqlState::INTERNAL_ERROR,
                        "ToastCodec::CompressBounded: unknown codec {}",
                        static_cast<uint8_t>(codec));
}

Result<std::string> ToastCodec::DecompressPayload(std::string_view compressed,
                                                  ToastCompression codec,
                                                  uint32_t raw_size) {
  if (raw_size > kMaxDecompressedBytes) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ToastCodec::DecompressPayload: raw_size ({}) exceeds maximum ({})",
        raw_size, kMaxDecompressedBytes);
  }

  if (codec == ToastCompression::NONE) {
    if (compressed.size() != raw_size) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "ToastCodec::DecompressPayload: uncompressed size "
                            "mismatch ({} != {})",
                            compressed.size(), raw_size);
    }
    return std::string(compressed);
  }

  if (raw_size == 0) {
    if (!compressed.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ToastCodec::DecompressPayload: non-empty payload for 0 raw_size");
    }
    return std::string{};
  }

  std::string out(raw_size, '\0');

  if (codec == ToastCompression::LZ4) {
    if (compressed.size() >
            static_cast<size_t>(std::numeric_limits<int>::max()) ||
        raw_size > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ToastCodec::DecompressPayload: LZ4 buffer exceeds INT_MAX");
    }

    const int decoded = LZ4_decompress_safe(compressed.data(), out.data(),
                                            static_cast<int>(compressed.size()),
                                            static_cast<int>(raw_size));
    if (decoded < 0 || static_cast<uint32_t>(decoded) != raw_size) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "ToastCodec::DecompressPayload: LZ4 decompression failed "
          "(decoded={}, expected={})",
          decoded, raw_size);
    }
    return out;
  }

  if (codec == ToastCompression::ZSTD) {
    const size_t decoded = ZSTD_decompress(
        out.data(), raw_size, compressed.data(), compressed.size());
    if (ZSTD_isError(decoded) || decoded != raw_size) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "ToastCodec::DecompressPayload: ZSTD decompression failed: {}",
          ZSTD_isError(decoded) ? ZSTD_getErrorName(decoded)
                                : "decoded length mismatch");
    }
    return out;
  }

  return Status::Errorf(SqlState::INTERNAL_ERROR,
                        "ToastCodec::DecompressPayload: unknown codec {}",
                        static_cast<uint8_t>(codec));
}

Result<ToastEncodedCell> ToastCodec::EncodeCell(
    std::string_view raw_bytes, uint32_t storage_id, uint32_t col_id,
    const ToastStorageOptions& opts,
    const std::function<Result<uint64_t>()>& alloc_blob_id) {
  ToastEncodedCell result;
  const size_t raw_size = raw_bytes.size();

  if (raw_size > kMaxDecompressedBytes) {
    return Status::Errorf(
        SqlState::PROGRAM_LIMIT_EXCEEDED,
        "ToastCodec::EncodeCell: value size ({}) exceeds maximum ({})",
        raw_size, kMaxDecompressedBytes);
  }

  const uint32_t threshold = opts.toast_threshold;
  uint32_t eff_inline_min = opts.inline_compress_min;
  if (threshold > 0 && threshold < eff_inline_min) {
    eff_inline_min = threshold;
  }

  auto make_inline_compressed = [&](ToastCompression codec,
                                    const std::string& comp_bytes) {
    result.is_toasted = true;
    result.cell_bytes.resize(kInlineCompressedHeaderBytes + comp_bytes.size());
    result.cell_bytes[0] = static_cast<char>(ToastCellTag::INLINE_COMPRESSED);
    result.cell_bytes[1] = static_cast<char>(codec);
    binary_codec::EncodeU32Le(static_cast<uint32_t>(raw_size),
                              &result.cell_bytes[2]);
    std::memcpy(result.cell_bytes.data() + kInlineCompressedHeaderBytes,
                comp_bytes.data(), comp_bytes.size());
  };

  // Case 1: Small value strictly below both inline compression and
  // externalization thresholds — store raw inline with zero TOAST overhead.
  if (raw_size < eff_inline_min && (threshold == 0 || raw_size < threshold)) {
    result.is_toasted = false;
    result.cell_bytes.assign(raw_bytes.data(), raw_size);
    return result;
  }

  const size_t savings_target = MaxSavingsTarget(raw_size);

  // Case 2: Medium value (below externalization threshold, or externalization
  // disabled with `toast_threshold == 0`). Attempt inline compression only when
  // `compressed_size + 6 <= raw_size - (raw_size >> 3)` (>= 12.5% savings).
  if (threshold == 0 || raw_size < threshold) {
    if (opts.compression != ToastCompression::NONE &&
        savings_target > kInlineCompressedHeaderBytes) {
      const size_t max_comp = savings_target - kInlineCompressedHeaderBytes;
      auto comp_res = CompressBounded(raw_bytes, opts.compression, max_comp);
      if (!comp_res.ok()) {
        return comp_res.status();
      }
      if (comp_res.value().has_value()) {
        make_inline_compressed(opts.compression, *comp_res.value());
        return result;
      }
    }

    result.is_toasted = false;
    result.cell_bytes.assign(raw_bytes.data(), raw_size);
    return result;
  }

  // Case 3: Large value (`threshold > 0 && raw_size >= threshold`).
  // Try compression first:
  //   - If compressed payload + 6B header fits strictly below `threshold` AND
  //     saves >= 12.5%, keep it `INLINE_COMPRESSED` inside `cf_data`.
  //   - Otherwise externalize to `cf_blob`, storing compressed bytes if
  //     compression saved >= 12.5% or raw bytes (`codec = NONE`) otherwise.
  std::optional<std::string> compressed;
  if (opts.compression != ToastCompression::NONE && savings_target > 0) {
    auto comp_res =
        CompressBounded(raw_bytes, opts.compression, savings_target);
    if (!comp_res.ok()) {
      return comp_res.status();
    }
    compressed = std::move(comp_res).value();
  }

  if (compressed.has_value() &&
      compressed->size() + kInlineCompressedHeaderBytes < threshold &&
      compressed->size() + kInlineCompressedHeaderBytes <= savings_target) {
    make_inline_compressed(opts.compression, *compressed);
    return result;
  }

  if (!alloc_blob_id) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ToastCodec::EncodeCell: externalization requires blob ID allocator");
  }

  auto blob_id_res = alloc_blob_id();
  if (!blob_id_res.ok()) {
    return blob_id_res.status();
  }
  const uint64_t blob_id = blob_id_res.value();

  ToastCompression blob_codec = ToastCompression::NONE;
  std::string blob_payload;
  if (compressed.has_value()) {
    blob_codec = opts.compression;
    blob_payload = std::move(*compressed);
  } else {
    blob_payload.assign(raw_bytes.data(), raw_size);
  }

  ExternalToastPointer ptr;
  ptr.codec = blob_codec;
  ptr.raw_size = static_cast<uint32_t>(raw_size);
  ptr.stored_size = static_cast<uint32_t>(blob_payload.size());
  ptr.storage_id = storage_id;
  ptr.col_id = col_id;
  ptr.blob_id = blob_id;

  result.is_toasted = true;
  result.cell_bytes = ptr.Encode();
  result.external_blob.emplace(ptr.BlobKey(), std::move(blob_payload));
  return result;
}

Result<ToastEncodedCell> ToastCodec::EncodeCell(std::string_view raw_bytes,
                                                uint32_t storage_id,
                                                uint32_t col_id,
                                                const ToastStorageOptions& opts,
                                                StorageAccess* storage) {
  if (storage == nullptr) {
    return EncodeCell(raw_bytes, storage_id, col_id, opts,
                      std::function<Result<uint64_t>()>{});
  }
  return EncodeCell(
      raw_bytes, storage_id, col_id, opts,
      [storage]() -> Result<uint64_t> { return storage->AllocateBlobId(); });
}

Result<std::string> ToastCodec::ResolveInlineCompressed(
    std::string_view cell_bytes) {
  if (cell_bytes.size() < kInlineCompressedHeaderBytes) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ToastCodec::ResolveInlineCompressed: truncated inline TOAST header");
  }

  const uint8_t tag = static_cast<uint8_t>(cell_bytes[0]);
  if (tag != static_cast<uint8_t>(ToastCellTag::INLINE_COMPRESSED)) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ToastCodec::ResolveInlineCompressed: unexpected tag 0x{:02x}", tag);
  }

  const uint8_t raw_codec = static_cast<uint8_t>(cell_bytes[1]);
  if (raw_codec != static_cast<uint8_t>(ToastCompression::LZ4) &&
      raw_codec != static_cast<uint8_t>(ToastCompression::ZSTD)) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ToastCodec::ResolveInlineCompressed: invalid inline codec {}",
        raw_codec);
  }

  const uint32_t raw_size = binary_codec::DecodeU32Le(cell_bytes.data() + 2);
  const std::string_view compressed =
      cell_bytes.substr(kInlineCompressedHeaderBytes);
  return DecompressPayload(compressed, static_cast<ToastCompression>(raw_codec),
                           raw_size);
}

Result<std::string> ToastCodec::ResolveExternalBlob(
    const ExternalToastPointer& ptr, std::string_view stored_payload) {
  if (stored_payload.size() != ptr.stored_size) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ToastCodec::ResolveExternalBlob: cf_blob payload length ({}) does "
        "not match pointer stored_size ({}) for blob_id={}",
        stored_payload.size(), ptr.stored_size, ptr.blob_id);
  }
  return DecompressPayload(stored_payload, ptr.codec, ptr.raw_size);
}

Result<std::string> ToastCodec::ResolveCellBytes(
    std::string_view cell_bytes, const ToastResolver* resolver) {
  if (cell_bytes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ToastCodec::ResolveCellBytes: empty TOAST cell");
  }

  const uint8_t tag = static_cast<uint8_t>(cell_bytes[0]);
  if (tag == static_cast<uint8_t>(ToastCellTag::INLINE_COMPRESSED)) {
    return ResolveInlineCompressed(cell_bytes);
  }

  if (tag == static_cast<uint8_t>(ToastCellTag::EXTERNAL_POINTER)) {
    auto ptr_res = ExternalToastPointer::Decode(cell_bytes);
    if (!ptr_res.ok()) {
      return ptr_res.status();
    }
    if (resolver == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ToastCodec::ResolveCellBytes: external TOAST pointer requires "
          "non-null ToastResolver");
    }

    const ExternalToastPointer& ptr = ptr_res.value();
    const std::string blob_key = ptr.BlobKey();
    auto blob_res = resolver->GetBlob(blob_key);
    if (!blob_res.ok()) {
      return blob_res.status();
    }
    if (!blob_res.value().has_value()) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "ToastCodec::ResolveCellBytes: missing cf_blob entry for "
          "storage_id={} col_id={} blob_id={}",
          ptr.storage_id, ptr.col_id, ptr.blob_id);
    }

    const std::string& stored = *blob_res.value();
    resolver->RecordToastFetch(1u, stored.size());
    return ResolveExternalBlob(ptr, stored);
  }

  return Status::Errorf(
      SqlState::INTERNAL_ERROR,
      "ToastCodec::ResolveCellBytes: unknown TOAST tag 0x{:02x}", tag);
}

Result<Value> ToastCodec::DecodeToastedCellValue(
    const LogicalType& type, std::string_view cell_bytes,
    const ToastResolver* resolver) {
  auto raw_res = ResolveCellBytes(cell_bytes, resolver);
  if (!raw_res.ok()) {
    return raw_res.status();
  }

  switch (type.id) {
    case TypeId::TEXT:
      return Value::MakeText(std::move(raw_res).value());
    case TypeId::BYTEA:
      return Value::MakeBytea(std::move(raw_res).value());
    case TypeId::JSONB:
      return Value::MakeJsonb(std::move(raw_res).value());
    case TypeId::GEOMETRY:
      return Value::MakeGeometry(std::move(raw_res).value(), type.GeomSubtype(),
                                 type.GeomSrid());
    default:
      return DecodeCellPayload(type, raw_res.value());
  }
}

Status ToastCodec::ExtractExternalToastPointers(
    std::string_view raw_row, std::vector<ExternalToastPointer>* out_ptrs) {
  assert(out_ptrs != nullptr);
  if (!RowCodec::HasToastMeta(raw_row)) {
    return Status::Ok();
  }

  const uint16_t col_count = binary_codec::DecodeU16Le(raw_row.data() + 2);
  const size_t bitmap_bytes = (static_cast<size_t>(col_count) + 7u) / 8u;
  const size_t toast_bitmap_pos = RowCodec::kHeaderFixedBytes + bitmap_bytes;
  const size_t offsets_pos = RowCodec::kHeaderFixedBytes + 2u * bitmap_bytes;
  const size_t header_size = offsets_pos + static_cast<size_t>(col_count) * 4u;
  if (raw_row.size() < header_size) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ToastCodec::ExtractExternalToastPointers: truncated row directory");
  }

  const size_t payload_size = raw_row.size() - header_size;

  for (uint16_t i = 0; i < col_count; ++i) {
    const uint8_t toast_byte =
        static_cast<uint8_t>(raw_row[toast_bitmap_pos + (i / 8u)]);
    if ((toast_byte & (1u << (i % 8u))) == 0) {
      continue;
    }

    const uint8_t null_byte =
        static_cast<uint8_t>(raw_row[RowCodec::kHeaderFixedBytes + (i / 8u)]);
    if ((null_byte & (1u << (i % 8u))) != 0) {
      continue;
    }

    const uint32_t start_off =
        (i == 0) ? 0u
                 : binary_codec::DecodeU32Le(raw_row.data() + offsets_pos +
                                             static_cast<size_t>(i - 1u) * 4u);
    const uint32_t end_off = binary_codec::DecodeU32Le(
        raw_row.data() + offsets_pos + static_cast<size_t>(i) * 4u);
    if (start_off > end_off || end_off > payload_size) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ToastCodec::ExtractExternalToastPointers: corrupt column offsets");
    }

    const std::string_view cell =
        raw_row.substr(header_size + start_off, end_off - start_off);
    if (cell.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ToastCodec::ExtractExternalToastPointers: empty TOAST cell");
    }

    if (static_cast<uint8_t>(cell[0]) ==
        static_cast<uint8_t>(ToastCellTag::EXTERNAL_POINTER)) {
      auto ptr_res = ExternalToastPointer::Decode(cell);
      if (!ptr_res.ok()) {
        return ptr_res.status();
      }
      out_ptrs->push_back(ptr_res.value());
    }
  }

  return Status::Ok();
}

Result<ToastEncodedRow> ToastCodec::EncodeRowWithToast(
    uint16_t schema_version, uint32_t storage_id,
    std::span<const uint32_t> col_ids, std::span<const Value> values,
    const ToastStorageOptions& opts, StorageAccess* storage,
    std::span<const PreservedToastCell> preserved) {
  if (values.size() != col_ids.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ToastCodec::EncodeRowWithToast: values and col_ids size mismatch");
  }
  if (!preserved.empty() && preserved.size() != values.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ToastCodec::EncodeRowWithToast: preserved span size mismatch");
  }
  if (values.size() > std::numeric_limits<uint16_t>::max()) {
    return Status::Error(
        SqlState::PROGRAM_LIMIT_EXCEEDED,
        "ToastCodec::EncodeRowWithToast: column count exceeds uint16_t");
  }

  bool may_have_toast = false;
  for (size_t i = 0; i < values.size(); ++i) {
    if (!preserved.empty() && preserved[i].use_raw) {
      if (!preserved[i].is_null && preserved[i].is_toasted) {
        may_have_toast = true;
        break;
      }
      continue;
    }
    if (!values[i].IsNull() && IsToastEligibleType(values[i].Type().id)) {
      may_have_toast = true;
      break;
    }
  }

  ToastEncodedRow out;
  RowCodec::LiveRowBuilder builder;
  builder.Begin(schema_version, static_cast<uint16_t>(values.size()),
                &out.encoded_row, /*reserve_toast_meta=*/may_have_toast);

  for (size_t i = 0; i < values.size(); ++i) {
    if (!preserved.empty() && preserved[i].use_raw) {
      if (preserved[i].is_null) {
        builder.AppendNull();
      } else if (preserved[i].is_toasted) {
        builder.AppendToastedCell(preserved[i].raw_cell);
      } else {
        builder.AppendRawBytes(preserved[i].raw_cell);
      }
      continue;
    }

    const Value& val = values[i];
    if (val.IsNull()) {
      builder.AppendNull();
      continue;
    }

    if (IsToastEligibleType(val.Type().id)) {
      const std::string_view raw_bytes = ExtractToastEligibleBytes(val);
      auto enc_res =
          EncodeCell(raw_bytes, storage_id, col_ids[i], opts, storage);
      if (!enc_res.ok()) {
        return enc_res.status();
      }

      ToastEncodedCell& enc = enc_res.value();
      if (enc.is_toasted) {
        builder.AppendToastedCell(enc.cell_bytes);
      } else {
        builder.AppendRawBytes(enc.cell_bytes);
      }
      if (enc.external_blob.has_value()) {
        out.new_blobs.push_back(std::move(*enc.external_blob));
      }
      continue;
    }

    builder.AppendValue(val);
  }

  builder.Finish();
  return out;
}

}  // namespace rocksql
