#pragma once

// =============================================================================
// catalog/index_am.hpp — Index AM Specs & Access Method Descriptor Registry
// =============================================================================
//
// Centralizes per-access-method option structs, capability flags, PG catalog
// OIDs, and SQL / `pg_class.reloptions` formatting callbacks for all RockSQL
// secondary index access methods (`BTREE`, `HNSW`, `BM25`, `TRIGRAM`,
// `GRAPH`, `GIN`, `GIST`):
//   - Concrete immutable `IndexAmSpec` subclasses (`HnswIndexSpec`,
//     `Bm25IndexSpec`, `TrigramIndexSpec`, `GraphIndexSpec`, `GinIndexSpec`,
//     `SpatialIndexSpec`) — kept strictly outside `catalog_types.hpp` so
//     adding future AMs never modifies `IndexCatalogEntry`.
//   - `IndexAmDescriptor`: static descriptor table entry indexed by
//     `IndexAccessMethod` (single source of truth for `pg_catalog.pg_am`,
//     `pg_catalog.pg_class`, `pg_get_indexdef`, and `BindCreateIndex`).
//   - `GetIndexAmDescriptor(IndexAccessMethod)`: O(1) lookup by enum value.
//   - `ParseIndexAccessMethod(std::string_view)`: case-insensitive SQL `USING`
//     clause parser (`""` defaults to `BTREE`).
//   - `AllIndexAmDescriptors()`: immutable span over all registered index AMs
//     in deterministic `IndexAccessMethod` registration order (`403`, `600`,
//     `601`, `602`, `603`, `2742`, `783`).
//
// Layer Boundary Invariant:
//   Lives strictly inside `src/catalog/` (`rocksql_storage`): depends ONLY on
//   `common/base/index_enums.hpp`, `catalog/catalog_types.hpp`, and standard
//   C++20 headers (zero `text/`, `vector_index/`, `text_index/`,
//   `graph_index/`, `spatial_index/`, `storage/`, or Protobuf `.pb.h`
//   includes).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/index_enums.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// Concrete Immutable `IndexAmSpec` Subclasses
// -----------------------------------------------------------------------------
//
// Sidecar artifact ownership (`sidecar_artifact_id`) lives directly on
// `IndexCatalogEntry` / `CreateIndexRequest`; these structs carry strictly
// AM-specific immutable index options.

// Persistent configuration for an HNSW vector index (`USING hnsw`).
struct HnswIndexSpec final : public IndexAmSpec {
  static constexpr IndexAccessMethod kAccessMethod = IndexAccessMethod::HNSW;

  VectorDistanceMetric metric = VectorDistanceMetric::L2;
  uint16_t m = 16;
  uint16_t ef_construction = 64;
  VectorQuantization quantization = VectorQuantization::NONE;

  HnswIndexSpec() = default;
  HnswIndexSpec(VectorDistanceMetric dist_metric, uint16_t m_param = 16,
                uint16_t ef_param = 64,
                VectorQuantization quant = VectorQuantization::NONE) noexcept
      : metric(dist_metric),
        m(m_param),
        ef_construction(ef_param),
        quantization(quant) {}

  [[nodiscard]] IndexAccessMethod method() const noexcept override {
    return kAccessMethod;
  }

  [[nodiscard]] bool Equals(const IndexAmSpec& other) const noexcept override {
    if (other.method() != kAccessMethod) {
      return false;
    }
    return *this == static_cast<const HnswIndexSpec&>(other);
  }

  [[nodiscard]] bool operator==(const HnswIndexSpec& other) const noexcept {
    return metric == other.metric && m == other.m &&
           ef_construction == other.ef_construction &&
           quantization == other.quantization;
  }
};

// Persistent configuration for a native BM25/BM25F full-text inverted index
// covering 1..8 TEXT/VARCHAR columns (`USING bm25`).
struct Bm25IndexSpec final : public IndexAmSpec {
  static constexpr IndexAccessMethod kAccessMethod = IndexAccessMethod::BM25;

  TextTokenizerKind tokenizer = TextTokenizerKind::STANDARD;
  float k1 = 1.2f;
  float b = 0.75f;
  // Per-column BM25F weights aligned 1-to-1 with
  // `IndexCatalogEntry::key_columns` (length 1..8, every weight finite and
  // > 0.0f).
  std::vector<float> field_weights = {1.0f};

  Bm25IndexSpec() = default;
  Bm25IndexSpec(TextTokenizerKind tok, float k1_param = 1.2f,
                float b_param = 0.75f, std::vector<float> weights = {1.0f})
      : tokenizer(tok),
        k1(k1_param),
        b(b_param),
        field_weights(std::move(weights)) {}

  [[nodiscard]] IndexAccessMethod method() const noexcept override {
    return kAccessMethod;
  }

  [[nodiscard]] bool Equals(const IndexAmSpec& other) const noexcept override {
    if (other.method() != kAccessMethod) {
      return false;
    }
    return *this == static_cast<const Bm25IndexSpec&>(other);
  }

  [[nodiscard]] bool operator==(const Bm25IndexSpec& other) const noexcept {
    return tokenizer == other.tokenizer && k1 == other.k1 && b == other.b &&
           field_weights == other.field_weights;
  }
};

// Persistent configuration for a native Trigram/N-gram inverted index covering
// one TEXT/VARCHAR column (`USING trigram`).
struct TrigramIndexSpec final : public IndexAmSpec {
  static constexpr IndexAccessMethod kAccessMethod = IndexAccessMethod::TRIGRAM;

  uint8_t gram_size = 3;
  bool cjk_bigram = true;

  TrigramIndexSpec() = default;
  TrigramIndexSpec(uint8_t g_size, bool cjk_bi = true) noexcept
      : gram_size(g_size), cjk_bigram(cjk_bi) {}

  [[nodiscard]] IndexAccessMethod method() const noexcept override {
    return kAccessMethod;
  }

  [[nodiscard]] bool Equals(const IndexAmSpec& other) const noexcept override {
    if (other.method() != kAccessMethod) {
      return false;
    }
    return *this == static_cast<const TrigramIndexSpec&>(other);
  }

  [[nodiscard]] bool operator==(const TrigramIndexSpec& other) const noexcept {
    return gram_size == other.gram_size && cjk_bigram == other.cjk_bigram;
  }
};

// Persistent configuration for a native CSR/CSC graph index covering two
// endpoint columns `(src_col, dst_col)` plus optional edge weight and label
// payload columns (`USING graph`).
struct GraphIndexSpec final : public IndexAmSpec {
  static constexpr IndexAccessMethod kAccessMethod = IndexAccessMethod::GRAPH;

  GraphNodeKeyKind key_kind = GraphNodeKeyKind::INT64;
  bool directed = true;
  std::optional<uint32_t> weight_col_id;
  std::optional<uint32_t> label_col_id;
  std::string weight_col_name;
  std::string label_col_name;

  GraphIndexSpec() = default;
  GraphIndexSpec(GraphNodeKeyKind kind, bool is_directed = true,
                 std::optional<uint32_t> weight_id = std::nullopt,
                 std::optional<uint32_t> label_id = std::nullopt,
                 std::string weight_name = {}, std::string label_name = {})
      : key_kind(kind),
        directed(is_directed),
        weight_col_id(weight_id),
        label_col_id(label_id),
        weight_col_name(std::move(weight_name)),
        label_col_name(std::move(label_name)) {}

  [[nodiscard]] IndexAccessMethod method() const noexcept override {
    return kAccessMethod;
  }

  [[nodiscard]] bool Equals(const IndexAmSpec& other) const noexcept override {
    if (other.method() != kAccessMethod) {
      return false;
    }
    return *this == static_cast<const GraphIndexSpec&>(other);
  }

  [[nodiscard]] bool ReferencesExtraColumnId(
      uint32_t col_id) const noexcept override {
    return (weight_col_id.has_value() && *weight_col_id == col_id) ||
           (label_col_id.has_value() && *label_col_id == col_id);
  }

  [[nodiscard]] std::shared_ptr<const IndexAmSpec> WithRenamedColumn(
      uint32_t col_id, std::string_view new_name) const override {
    const bool match_weight =
        weight_col_id.has_value() && *weight_col_id == col_id;
    const bool match_label =
        label_col_id.has_value() && *label_col_id == col_id;
    if (!match_weight && !match_label) {
      return nullptr;
    }

    auto copy = std::make_shared<GraphIndexSpec>(*this);
    if (match_weight) {
      copy->weight_col_name = std::string(new_name);
    }
    if (match_label) {
      copy->label_col_name = std::string(new_name);
    }
    return copy;
  }

  [[nodiscard]] bool operator==(const GraphIndexSpec& other) const noexcept {
    return key_kind == other.key_kind && directed == other.directed &&
           weight_col_id == other.weight_col_id &&
           label_col_id == other.label_col_id &&
           weight_col_name == other.weight_col_name &&
           label_col_name == other.label_col_name;
  }
};

// Persistent GIN inverted index parameters (`USING gin`) stored inline in
// RocksDB `cf_index` with full MVCC / RYOW / SSI transactional semantics.
struct GinIndexSpec final : public IndexAmSpec {
  static constexpr IndexAccessMethod kAccessMethod = IndexAccessMethod::GIN;

  GinOpClassKind opclass = GinOpClassKind::JSONB_OPS;

  GinIndexSpec() = default;
  explicit GinIndexSpec(GinOpClassKind op) noexcept : opclass(op) {}

  [[nodiscard]] IndexAccessMethod method() const noexcept override {
    return kAccessMethod;
  }

  [[nodiscard]] bool Equals(const IndexAmSpec& other) const noexcept override {
    if (other.method() != kAccessMethod) {
      return false;
    }
    return *this == static_cast<const GinIndexSpec&>(other);
  }

  [[nodiscard]] bool operator==(const GinIndexSpec& other) const noexcept {
    return opclass == other.opclass;
  }
};

// Persistent configuration for a native STR-Tree spatial index (`USING gist`
// or `USING rtree` alias) covering one `GEOMETRY` column.
struct SpatialIndexSpec final : public IndexAmSpec {
  static constexpr IndexAccessMethod kAccessMethod = IndexAccessMethod::GIST;

  SpatialOpClassKind opclass = SpatialOpClassKind::GIST_GEOMETRY_OPS_2D;
  uint16_t node_capacity = kDefaultSpatialNodeCapacity;

  SpatialIndexSpec() = default;
  explicit SpatialIndexSpec(
      SpatialOpClassKind op,
      uint16_t cap = kDefaultSpatialNodeCapacity) noexcept
      : opclass(op), node_capacity(cap) {}

  [[nodiscard]] IndexAccessMethod method() const noexcept override {
    return kAccessMethod;
  }

  [[nodiscard]] bool Equals(const IndexAmSpec& other) const noexcept override {
    if (other.method() != kAccessMethod) {
      return false;
    }
    return *this == static_cast<const SpatialIndexSpec&>(other);
  }

  [[nodiscard]] bool operator==(const SpatialIndexSpec& other) const noexcept {
    return opclass == other.opclass && node_capacity == other.node_capacity;
  }
};

// -----------------------------------------------------------------------------
// Static `IndexAmDescriptor` Registry
// -----------------------------------------------------------------------------

// Canonical PostgreSQL-compatible `pg_am.oid` constants for RockSQL's
// secondary index access methods (matching `pg_catalog_virtual.hpp`).
inline constexpr int64_t kIndexAmOidBtree = 403;
inline constexpr int64_t kIndexAmOidHnsw = 600;
inline constexpr int64_t kIndexAmOidBm25 = 601;
inline constexpr int64_t kIndexAmOidTrigram = 602;
inline constexpr int64_t kIndexAmOidGraph = 603;
inline constexpr int64_t kIndexAmOidGin = 2742;
inline constexpr int64_t kIndexAmOidGist = 783;

// Static metadata and formatting contract for one secondary index access
// method. Hot optimizer candidate generators and physical execution operators
// remain explicitly typed per AM so zero virtual dispatch occurs per row.
struct IndexAmDescriptor {
  IndexAccessMethod method = IndexAccessMethod::BTREE;

  // Canonical lowercase SQL name surfaced in `pg_am.amname` and
  // `CREATE INDEX ... USING <sql_name>`.
  std::string_view sql_name;

  // Human-readable name used in diagnostic messages (e.g., `"B-Tree"`,
  // `"HNSW"`, `"BM25"`, `"trigram"`).
  std::string_view display_name;

  // Deterministic `pg_am.oid` (`403`, `600`, `601`, `602`, `603`, `2742`, `783`).
  int64_t pg_am_oid = 0;

  // Asynchronous sidecar subsystem owning persistent index artifacts, or
  // `std::nullopt` for inline RocksDB `cf_index` B-Tree indexes.
  std::optional<SidecarKind> sidecar_kind;

  // DDL capability matrix validated uniformly by `BindCreateIndex`.
  bool supports_unique = false;
  bool supports_ordering = false;
  bool supports_with_options = false;
  bool supports_opclass = false;
  uint32_t min_key_columns = 1;
  uint32_t max_key_columns = 1;

  // Returns the optional per-column trailing modifier rendered in
  // `pg_get_indexdef` (e.g., `"DESC"` for descending B-Tree keys or
  // `"vector_cosine_ops"` for HNSW keys; empty string if none).
  std::string (*format_key_column_suffix)(const IndexCatalogEntry& idx,
                                          size_t col_pos) = nullptr;

  // Returns the inner body of the `WITH (...)` clause rendered by
  // `pg_get_indexdef` (without surrounding `WITH (` / `)`), or empty string if
  // this AM emits no `WITH` clause.
  std::string (*format_with_clause)(const IndexCatalogEntry& idx) = nullptr;

  // Returns the `key=value` entries exposed in `pg_catalog.pg_class.reloptions`
  // (`TEXT[]`), or an empty vector when `reloptions` should be SQL `NULL`.
  std::vector<std::string> (*format_reloptions)(const IndexCatalogEntry& idx) =
      nullptr;
};

// Returns the immutable descriptor for `am`. Falls back to `BTREE` if passed
// an out-of-range enum value.
[[nodiscard]] const IndexAmDescriptor& GetIndexAmDescriptor(
    IndexAccessMethod am) noexcept;

// Parses a SQL `USING <am>` clause case-insensitively (`""` defaults to
// `IndexAccessMethod::BTREE`). Returns `std::nullopt` for unknown AM names.
[[nodiscard]] std::optional<IndexAccessMethod> ParseIndexAccessMethod(
    std::string_view raw) noexcept;

// Returns all registered secondary index access method descriptors in
// canonical `pg_am.oid` order.
[[nodiscard]] std::span<const IndexAmDescriptor>
AllIndexAmDescriptors() noexcept;

}  // namespace rocksql
