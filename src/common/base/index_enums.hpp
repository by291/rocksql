#pragma once

// =============================================================================
// common/base/index_enums.hpp — Shared Index Access Method & Sidecar Enums
// =============================================================================
//
// Pure stateless value enums and constexpr metadata helpers shared across the
// catalog, transaction DDL journal, optimizer, execution operators, and sidecar
// engines (`columnar`, `vector_index`, `text_index`) without pulling heavy
// tokenizer, query-compiler, or storage headers into catalog types:
//   - `SidecarKind`: identifies an asynchronous HTAP/index sidecar subsystem
//   - `IndexAccessMethod`: secondary index access method (`BTREE`, `HNSW`,
//     `BM25`, `TRIGRAM`)
//   - `TextTokenizerKind` + `TextTokenizerName`: persistent full-text tokenizer
//     selector stored on `Bm25IndexSpec` and `.bm25` segment headers
//   - `VectorDistanceMetric` & `VectorQuantization` (+ name / default rerank
//     helpers): persistent HNSW metric and quantization selectors
//
// Dependency Invariant:
//   Tier 1 (`src/common/base/`): depends ONLY on C++ standard library headers
//   (zero internal includes).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace rocksql {

// -----------------------------------------------------------------------------
// Asynchronous Sidecar Subsystems & Secondary Index Access Methods
// -----------------------------------------------------------------------------

// Identifies which asynchronous sidecar subsystem owns a prebuilt staging
// directory, deferred drop artifact, or transactional post-commit DDL event.
enum class SidecarKind : uint8_t {
  COLUMNAR_REPLICA = 0,
  VECTOR_INDEX = 1,
  TEXT_INDEX = 2,
};

// Secondary index access method registered in `pg_catalog.pg_am`.
enum class IndexAccessMethod : uint8_t {
  BTREE = 0,
  HNSW = 1,
  BM25 = 2,
  TRIGRAM = 3,
};

// -----------------------------------------------------------------------------
// Full-Text Tokenizer Selector
// -----------------------------------------------------------------------------

// Persistent tokenizer selector stored on `Bm25IndexSpec` and `.bm25` headers.
enum class TextTokenizerKind : uint8_t {
  STANDARD = 0,
  ENGLISH = 1,
  SIMPLE = 2,
  JIEBA = 3,
};

// Returns the canonical lowercase SQL/telemetry name for a tokenizer kind.
[[nodiscard]] inline constexpr std::string_view TextTokenizerName(
    TextTokenizerKind kind) noexcept {
  switch (kind) {
    case TextTokenizerKind::STANDARD:
      return "standard";
    case TextTokenizerKind::ENGLISH:
      return "english";
    case TextTokenizerKind::SIMPLE:
      return "simple";
    case TextTokenizerKind::JIEBA:
      return "jieba";
  }

  return "standard";
}

namespace detail {

[[nodiscard]] inline constexpr bool EqualsAsciiIgnoreCase(
    std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }

  for (size_t i = 0; i < a.size(); ++i) {
    unsigned char ca = static_cast<unsigned char>(a[i]);
    unsigned char cb = static_cast<unsigned char>(b[i]);
    if (ca >= 'A' && ca <= 'Z') {
      ca = static_cast<unsigned char>(ca + ('a' - 'A'));
    }
    if (cb >= 'A' && cb <= 'Z') {
      cb = static_cast<unsigned char>(cb + ('a' - 'A'));
    }
    if (ca != cb) {
      return false;
    }
  }

  return true;
}

}  // namespace detail

// Parses a case-insensitive SQL tokenizer option (`standard`/`unicode`,
// `english`/`en`, `simple`, `jieba`/`zh`/`chinese`). Returns `false` if
// unrecognized.
[[nodiscard]] inline constexpr bool ParseTextTokenizerKind(
    std::string_view raw, TextTokenizerKind* out) noexcept {
  if (out == nullptr) {
    return false;
  }

  if (detail::EqualsAsciiIgnoreCase(raw, "standard") ||
      detail::EqualsAsciiIgnoreCase(raw, "unicode")) {
    *out = TextTokenizerKind::STANDARD;
    return true;
  }
  if (detail::EqualsAsciiIgnoreCase(raw, "english") ||
      detail::EqualsAsciiIgnoreCase(raw, "en")) {
    *out = TextTokenizerKind::ENGLISH;
    return true;
  }
  if (detail::EqualsAsciiIgnoreCase(raw, "simple")) {
    *out = TextTokenizerKind::SIMPLE;
    return true;
  }
  if (detail::EqualsAsciiIgnoreCase(raw, "jieba") ||
      detail::EqualsAsciiIgnoreCase(raw, "zh") ||
      detail::EqualsAsciiIgnoreCase(raw, "chinese")) {
    *out = TextTokenizerKind::JIEBA;
    return true;
  }

  return false;
}

// -----------------------------------------------------------------------------
// Vector Distance Metric & Quantization Selectors
// -----------------------------------------------------------------------------

// Distance metric associated with a vector index operator class.
enum class VectorDistanceMetric : uint8_t {
  L2 = 0,      // vector_l2_ops (<->)
  COSINE = 1,  // vector_cosine_ops (<=>)
  IP = 2,      // vector_ip_ops (<#>)
};

// Index-level vector quantization encoding stored inside an HNSW graph.
// Base table rows remain exact `float32` so batched MVCC row verification
// performs exact `float32` reranking transparently.
enum class VectorQuantization : uint8_t {
  NONE = 0,  // Exact float32 (4 bytes/dim)
  FP16 = 1,  // IEEE-754 binary16 (2 bytes/dim)
  SQ8 = 2,   // Per-vector dynamic int8/uint8 (16B header + 1 byte/dim)
  BQ = 3,    // 1-bit sign binary quantization (ceil(dim/64) * 8 bytes)
};

// Returns the canonical lowercase SQL/telemetry name for a quantization mode.
[[nodiscard]] inline constexpr std::string_view VectorQuantizationName(
    VectorQuantization quant) noexcept {
  switch (quant) {
    case VectorQuantization::NONE:
      return "none";
    case VectorQuantization::FP16:
      return "fp16";
    case VectorQuantization::SQ8:
      return "sq8";
    case VectorQuantization::BQ:
      return "bq";
  }

  return "none";
}

// Returns the automatic rerank oversampling multiplier used when
// `hnsw.rerank_factor = 0` (auto).
[[nodiscard]] inline constexpr uint32_t DefaultRerankFactor(
    VectorQuantization quant) noexcept {
  switch (quant) {
    case VectorQuantization::NONE:
      return 1;
    case VectorQuantization::FP16:
      return 1;
    case VectorQuantization::SQ8:
      return 2;
    case VectorQuantization::BQ:
      return 4;
  }

  return 1;
}

}  // namespace rocksql
