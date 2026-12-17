// =============================================================================
// catalog/index_am.cpp — Secondary Index Access Method Descriptor Table
// =============================================================================
//
// Defines the single static `IndexAmDescriptor` registry for RockSQL's 4
// secondary index access methods (`BTREE`, `HNSW`, `BM25`, `TRIGRAM`) together
// with their `pg_get_indexdef` and `pg_class.reloptions` formatters.
// =============================================================================

#include "catalog/index_am.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// Shared Formatting Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] std::string_view HnswOpclassName(
    VectorDistanceMetric metric) noexcept {
  switch (metric) {
    case VectorDistanceMetric::L2:
      return "vector_l2_ops";
    case VectorDistanceMetric::COSINE:
      return "vector_cosine_ops";
    case VectorDistanceMetric::IP:
      return "vector_ip_ops";
  }

  return "vector_l2_ops";
}

[[nodiscard]] std::string FormatNoSuffix(const IndexCatalogEntry& /*idx*/,
                                         size_t /*col_pos*/) {
  return {};
}

[[nodiscard]] std::string FormatEmptyWithClause(
    const IndexCatalogEntry& /*idx*/) {
  return {};
}

[[nodiscard]] std::vector<std::string> FormatEmptyRelOptions(
    const IndexCatalogEntry& /*idx*/) {
  return {};
}

// -----------------------------------------------------------------------------
// B-Tree Formatters
// -----------------------------------------------------------------------------

[[nodiscard]] std::string FormatBtreeKeySuffix(const IndexCatalogEntry& idx,
                                               size_t col_pos) {
  if (col_pos < idx.key_columns.size() && idx.key_columns[col_pos].is_desc) {
    return "DESC";
  }

  return {};
}

// -----------------------------------------------------------------------------
// GIN Inverted Index Formatters
// -----------------------------------------------------------------------------

// Matches PostgreSQL `pg_get_indexdef`: omit default `jsonb_ops` and emit
// `jsonb_path_ops` explicitly when configured.
[[nodiscard]] std::string FormatGinKeySuffix(const IndexCatalogEntry& idx,
                                             size_t col_pos) {
  const GinIndexSpec* spec = idx.SpecAs<GinIndexSpec>();
  if (col_pos != 0 || spec == nullptr ||
      spec->opclass == GinOpClassKind::JSONB_OPS) {
    return {};
  }

  return std::string(GinOpClassName(spec->opclass));
}

// -----------------------------------------------------------------------------
// HNSW Vector Index Formatters
// -----------------------------------------------------------------------------

[[nodiscard]] std::string FormatHnswKeySuffix(const IndexCatalogEntry& idx,
                                              size_t col_pos) {
  const HnswIndexSpec* spec = idx.SpecAs<HnswIndexSpec>();
  if (col_pos != 0 || spec == nullptr) {
    return {};
  }

  return std::string(HnswOpclassName(spec->metric));
}

[[nodiscard]] std::string FormatHnswWithClause(const IndexCatalogEntry& idx) {
  const HnswIndexSpec* spec = idx.SpecAs<HnswIndexSpec>();
  if (spec == nullptr) {
    return {};
  }

  if (spec->quantization != VectorQuantization::NONE) {
    return fmt::format("m={}, ef_construction={}, quantization='{}'", spec->m,
                       spec->ef_construction,
                       VectorQuantizationName(spec->quantization));
  }

  return fmt::format("m={}, ef_construction={}", spec->m,
                     spec->ef_construction);
}

[[nodiscard]] std::vector<std::string> FormatHnswRelOptions(
    const IndexCatalogEntry& idx) {
  const HnswIndexSpec* spec = idx.SpecAs<HnswIndexSpec>();
  if (spec == nullptr) {
    return {};
  }

  std::vector<std::string> opts;
  opts.reserve(spec->quantization != VectorQuantization::NONE ? 3u : 2u);
  opts.push_back(fmt::format("m={}", spec->m));
  opts.push_back(fmt::format("ef_construction={}", spec->ef_construction));
  if (spec->quantization != VectorQuantization::NONE) {
    opts.push_back(fmt::format("quantization={}",
                               VectorQuantizationName(spec->quantization)));
  }

  return opts;
}

// -----------------------------------------------------------------------------
// BM25 Full-Text Index Formatters
// -----------------------------------------------------------------------------

[[nodiscard]] std::string FormatBm25WeightsList(
    const std::vector<float>& weights) {
  std::vector<std::string> parts;
  parts.reserve(weights.size());
  for (float w : weights) {
    parts.push_back(fmt::format("{:g}", w));
  }

  return fmt::format("{}", fmt::join(parts, ","));
}

[[nodiscard]] std::string FormatBm25WithClause(const IndexCatalogEntry& idx) {
  const Bm25IndexSpec* spec = idx.SpecAs<Bm25IndexSpec>();
  if (spec == nullptr) {
    return {};
  }

  return fmt::format("tokenizer='{}', k1={:g}, b={:g}, weights='{}'",
                     TextTokenizerName(spec->tokenizer), spec->k1, spec->b,
                     FormatBm25WeightsList(spec->field_weights));
}

[[nodiscard]] std::vector<std::string> FormatBm25RelOptions(
    const IndexCatalogEntry& idx) {
  const Bm25IndexSpec* spec = idx.SpecAs<Bm25IndexSpec>();
  if (spec == nullptr) {
    return {};
  }

  std::vector<std::string> opts;
  opts.reserve(4u);
  opts.push_back(
      fmt::format("tokenizer={}", TextTokenizerName(spec->tokenizer)));
  opts.push_back(fmt::format("k1={:g}", spec->k1));
  opts.push_back(fmt::format("b={:g}", spec->b));
  opts.push_back(
      fmt::format("weights={}", FormatBm25WeightsList(spec->field_weights)));

  return opts;
}

// -----------------------------------------------------------------------------
// Trigram / N-Gram Index Formatters
// -----------------------------------------------------------------------------

[[nodiscard]] std::string FormatTrigramWithClause(
    const IndexCatalogEntry& idx) {
  const TrigramIndexSpec* spec = idx.SpecAs<TrigramIndexSpec>();
  if (spec == nullptr) {
    return {};
  }

  return fmt::format("gram_size={}, cjk_bigram={}", spec->gram_size,
                     spec->cjk_bigram ? "true" : "false");
}

[[nodiscard]] std::vector<std::string> FormatTrigramRelOptions(
    const IndexCatalogEntry& idx) {
  const TrigramIndexSpec* spec = idx.SpecAs<TrigramIndexSpec>();
  if (spec == nullptr) {
    return {};
  }

  return {
      fmt::format("gram_size={}", spec->gram_size),
      spec->cjk_bigram ? std::string("cjk_bigram=true")
                       : std::string("cjk_bigram=false"),
  };
}

// -----------------------------------------------------------------------------
// Native CSR/CSC Graph Index Formatters
// -----------------------------------------------------------------------------

[[nodiscard]] std::string EscapeSqlSingleQuotesLocal(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  for (char ch : raw) {
    if (ch == '\'') {
      out.push_back('\'');
    }
    out.push_back(ch);
  }
  return out;
}

[[nodiscard]] std::string FormatGraphWithClause(const IndexCatalogEntry& idx) {
  const GraphIndexSpec* spec = idx.SpecAs<GraphIndexSpec>();
  if (spec == nullptr) {
    return {};
  }

  std::string out =
      fmt::format("directed={}", spec->directed ? "true" : "false");
  if (spec->weight_col_id.has_value() && !spec->weight_col_name.empty()) {
    out += fmt::format(", weight_col='{}'",
                       EscapeSqlSingleQuotesLocal(spec->weight_col_name));
  }
  if (spec->label_col_id.has_value() && !spec->label_col_name.empty()) {
    out += fmt::format(", label_col='{}'",
                       EscapeSqlSingleQuotesLocal(spec->label_col_name));
  }
  return out;
}

[[nodiscard]] std::vector<std::string> FormatGraphRelOptions(
    const IndexCatalogEntry& idx) {
  const GraphIndexSpec* spec = idx.SpecAs<GraphIndexSpec>();
  if (spec == nullptr) {
    return {};
  }

  std::vector<std::string> opts;
  opts.reserve(3u);
  opts.push_back(spec->directed ? std::string("directed=true")
                                : std::string("directed=false"));
  if (spec->weight_col_id.has_value() && !spec->weight_col_name.empty()) {
    opts.push_back(fmt::format("weight_col={}", spec->weight_col_name));
  }
  if (spec->label_col_id.has_value() && !spec->label_col_name.empty()) {
    opts.push_back(fmt::format("label_col={}", spec->label_col_name));
  }
  return opts;
}

// -----------------------------------------------------------------------------
// Spatial GiST / STR-Tree Index Formatters
// -----------------------------------------------------------------------------

// Matches PostgreSQL `pg_get_indexdef`: omit default `gist_geometry_ops_2d`
// opclass suffix.
[[nodiscard]] std::string FormatGistKeySuffix(const IndexCatalogEntry& idx,
                                              size_t col_pos) {
  const SpatialIndexSpec* spec = idx.SpecAs<SpatialIndexSpec>();
  if (col_pos != 0 || spec == nullptr ||
      spec->opclass == SpatialOpClassKind::GIST_GEOMETRY_OPS_2D) {
    return {};
  }

  return std::string(SpatialOpClassName(spec->opclass));
}

[[nodiscard]] std::string FormatGistWithClause(const IndexCatalogEntry& idx) {
  const SpatialIndexSpec* spec = idx.SpecAs<SpatialIndexSpec>();
  if (spec == nullptr || spec->node_capacity == kDefaultSpatialNodeCapacity) {
    return {};
  }

  return fmt::format("node_capacity={}", spec->node_capacity);
}

[[nodiscard]] std::vector<std::string> FormatGistRelOptions(
    const IndexCatalogEntry& idx) {
  const SpatialIndexSpec* spec = idx.SpecAs<SpatialIndexSpec>();
  if (spec == nullptr) {
    return {};
  }

  return {fmt::format("node_capacity={}", spec->node_capacity)};
}

// -----------------------------------------------------------------------------
// Static Descriptor Table (Indexed Directly by `IndexAccessMethod`)
// -----------------------------------------------------------------------------

// Upper bound matching PostgreSQL's `INDEX_MAX_KEYS` for B-Tree indexes.
constexpr uint32_t kBtreeMaxKeyColumns = 32;
constexpr uint32_t kBm25MaxKeyColumns = 8;

constexpr std::array<IndexAmDescriptor, 7> kIndexAmDescriptors = {{
    IndexAmDescriptor{
        .method = IndexAccessMethod::BTREE,
        .sql_name = "btree",
        .display_name = "B-Tree",
        .pg_am_oid = kIndexAmOidBtree,
        .sidecar_kind = std::nullopt,
        .supports_unique = true,
        .supports_ordering = true,
        .supports_with_options = false,
        .supports_opclass = false,
        .min_key_columns = 1,
        .max_key_columns = kBtreeMaxKeyColumns,
        .format_key_column_suffix = &FormatBtreeKeySuffix,
        .format_with_clause = &FormatEmptyWithClause,
        .format_reloptions = &FormatEmptyRelOptions,
    },
    IndexAmDescriptor{
        .method = IndexAccessMethod::HNSW,
        .sql_name = "hnsw",
        .display_name = "HNSW",
        .pg_am_oid = kIndexAmOidHnsw,
        .sidecar_kind = SidecarKind::VECTOR_INDEX,
        .supports_unique = false,
        .supports_ordering = false,
        .supports_with_options = true,
        .supports_opclass = true,
        .min_key_columns = 1,
        .max_key_columns = 1,
        .format_key_column_suffix = &FormatHnswKeySuffix,
        .format_with_clause = &FormatHnswWithClause,
        .format_reloptions = &FormatHnswRelOptions,
    },
    IndexAmDescriptor{
        .method = IndexAccessMethod::BM25,
        .sql_name = "bm25",
        .display_name = "BM25",
        .pg_am_oid = kIndexAmOidBm25,
        .sidecar_kind = SidecarKind::TEXT_INDEX,
        .supports_unique = false,
        .supports_ordering = false,
        .supports_with_options = true,
        .supports_opclass = false,
        .min_key_columns = 1,
        .max_key_columns = kBm25MaxKeyColumns,
        .format_key_column_suffix = &FormatNoSuffix,
        .format_with_clause = &FormatBm25WithClause,
        .format_reloptions = &FormatBm25RelOptions,
    },
    IndexAmDescriptor{
        .method = IndexAccessMethod::TRIGRAM,
        .sql_name = "trigram",
        .display_name = "trigram",
        .pg_am_oid = kIndexAmOidTrigram,
        .sidecar_kind = SidecarKind::TEXT_INDEX,
        .supports_unique = false,
        .supports_ordering = false,
        .supports_with_options = true,
        .supports_opclass = false,
        .min_key_columns = 1,
        .max_key_columns = 1,
        .format_key_column_suffix = &FormatNoSuffix,
        .format_with_clause = &FormatTrigramWithClause,
        .format_reloptions = &FormatTrigramRelOptions,
    },
    IndexAmDescriptor{
        .method = IndexAccessMethod::GRAPH,
        .sql_name = "graph",
        .display_name = "graph",
        .pg_am_oid = kIndexAmOidGraph,
        .sidecar_kind = SidecarKind::GRAPH_INDEX,
        .supports_unique = false,
        .supports_ordering = false,
        .supports_with_options = true,
        .supports_opclass = false,
        .min_key_columns = 2,
        .max_key_columns = 2,
        .format_key_column_suffix = &FormatNoSuffix,
        .format_with_clause = &FormatGraphWithClause,
        .format_reloptions = &FormatGraphRelOptions,
    },
    IndexAmDescriptor{
        .method = IndexAccessMethod::GIN,
        .sql_name = "gin",
        .display_name = "GIN",
        .pg_am_oid = kIndexAmOidGin,
        .sidecar_kind = std::nullopt,
        .supports_unique = false,
        .supports_ordering = false,
        .supports_with_options = false,
        .supports_opclass = true,
        .min_key_columns = 1,
        .max_key_columns = 1,
        .format_key_column_suffix = &FormatGinKeySuffix,
        .format_with_clause = &FormatEmptyWithClause,
        .format_reloptions = &FormatEmptyRelOptions,
    },
    IndexAmDescriptor{
        .method = IndexAccessMethod::GIST,
        .sql_name = "gist",
        .display_name = "GiST",
        .pg_am_oid = kIndexAmOidGist,
        .sidecar_kind = SidecarKind::SPATIAL_INDEX,
        .supports_unique = false,
        .supports_ordering = false,
        .supports_with_options = true,
        .supports_opclass = true,
        .min_key_columns = 1,
        .max_key_columns = 1,
        .format_key_column_suffix = &FormatGistKeySuffix,
        .format_with_clause = &FormatGistWithClause,
        .format_reloptions = &FormatGistRelOptions,
    },
}};

static_assert(kIndexAmDescriptors[0].method == IndexAccessMethod::BTREE);
static_assert(kIndexAmDescriptors[1].method == IndexAccessMethod::HNSW);
static_assert(kIndexAmDescriptors[2].method == IndexAccessMethod::BM25);
static_assert(kIndexAmDescriptors[3].method == IndexAccessMethod::TRIGRAM);
static_assert(kIndexAmDescriptors[4].method == IndexAccessMethod::GRAPH);
static_assert(kIndexAmDescriptors[5].method == IndexAccessMethod::GIN);
static_assert(kIndexAmDescriptors[6].method == IndexAccessMethod::GIST);

}  // namespace

const IndexAmDescriptor& GetIndexAmDescriptor(IndexAccessMethod am) noexcept {
  const auto idx = static_cast<size_t>(am);
  if (idx < kIndexAmDescriptors.size()) {
    return kIndexAmDescriptors[idx];
  }

  return kIndexAmDescriptors[0];
}

std::optional<IndexAccessMethod> ParseIndexAccessMethod(
    std::string_view raw) noexcept {
  if (raw.empty()) {
    return IndexAccessMethod::BTREE;
  }

  for (const IndexAmDescriptor& desc : kIndexAmDescriptors) {
    if (detail::EqualsAsciiIgnoreCase(raw, desc.sql_name)) {
      return desc.method;
    }
  }
  if (detail::EqualsAsciiIgnoreCase(raw, "rtree")) {
    return IndexAccessMethod::GIST;
  }

  return std::nullopt;
}

std::span<const IndexAmDescriptor> AllIndexAmDescriptors() noexcept {
  return kIndexAmDescriptors;
}

std::optional<SidecarKind> IndexCatalogEntry::SidecarKindOpt() const noexcept {
  return GetIndexAmDescriptor(access_method).sidecar_kind;
}

bool CreateIndexRequest::IsSidecarIndex() const noexcept {
  return GetIndexAmDescriptor(access_method).sidecar_kind.has_value();
}

}  // namespace rocksql
