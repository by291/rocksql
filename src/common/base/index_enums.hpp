#pragma once

// =============================================================================
// common/base/index_enums.hpp — Shared Index Access Method & Sidecar Enums
// =============================================================================
//
// Pure stateless value enums and constexpr metadata helpers shared across the
// catalog, transaction DDL journal, optimizer, execution operators, and sidecar
// engines (`columnar`, `vector_index`, `text_index`, `graph_index`,
// `spatial_index`) without pulling heavy tokenizer, query-compiler, or storage
// headers into catalog types:
//   - `SidecarKind`: identifies an asynchronous HTAP/index sidecar subsystem
//   - `IndexAccessMethod`: secondary index access method (`BTREE`, `HNSW`,
//     `BM25`, `TRIGRAM`, `GRAPH`, `GIN`, `GIST`)
//   - `SpatialOpClassKind` + `SpatialOpClassName` + node capacity bounds
//   - `TextTokenizerKind` + `TextTokenizerName`: persistent full-text tokenizer
//     selector stored on `Bm25IndexSpec` and `.bm25` segment headers
//   - `VectorDistanceMetric` & `VectorQuantization` (+ name / default rerank
//     helpers): persistent HNSW metric and quantization selectors
//
// Dependency Invariant:
//   Tier 1 (`src/common/base/`): depends ONLY on C++ standard library headers
//   (zero internal includes).
// =============================================================================

#include <array>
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
  GRAPH_INDEX = 3,
  SPATIAL_INDEX = 4,
};

// Total number of sidecar subsystems (`SidecarKind` values `0 .. N-1`).
inline constexpr size_t kSidecarKindCount = 5;

// All secondary-index sidecar subsystems (excludes `COLUMNAR_REPLICA`, which is
// a table-level HTAP replica rather than an index access method). Used to drive
// array-indexed loops in catalog DDL and barrier commit without per-kind
// boolean duplication.
inline constexpr SidecarKind kSecondaryIndexSidecarKinds[4] = {
    SidecarKind::VECTOR_INDEX,
    SidecarKind::TEXT_INDEX,
    SidecarKind::GRAPH_INDEX,
    SidecarKind::SPATIAL_INDEX,
};

// Returns the canonical lowercase log/telemetry name for a sidecar subsystem.
[[nodiscard]] inline constexpr std::string_view SidecarKindName(
    SidecarKind kind) noexcept {
  switch (kind) {
    case SidecarKind::COLUMNAR_REPLICA:
      return "columnar";
    case SidecarKind::VECTOR_INDEX:
      return "vector_index";
    case SidecarKind::TEXT_INDEX:
      return "text_index";
    case SidecarKind::GRAPH_INDEX:
      return "graph_index";
    case SidecarKind::SPATIAL_INDEX:
      return "spatial_index";
  }

  return "columnar";
}

// Identifies one retired on-disk sidecar artifact directory queued in
// `DeferredDropQueue` (`cf_sys["gc_drop:<id>"]`) until all older MVCC snapshots
// finish.
struct RetiredSidecarArtifact {
  SidecarKind kind = SidecarKind::COLUMNAR_REPLICA;
  uint64_t artifact_id = 0;

  bool operator==(const RetiredSidecarArtifact&) const = default;
};

// Lifecycle transition emitted by `TxnDdlJournal` and delivered strictly
// post-commit after `ReleaseOrHandoffLeader()` (never on rollback).
enum class SidecarDdlAction : uint8_t {
  ACTIVATE_OR_REFRESH = 0,      // Table/replica created, altered, or truncated
  DISABLE_OR_DROP_REPLICA = 1,  // Columnar replica explicitly disabled/detached
  DROP_INDEX = 2,               // Single secondary sidecar index dropped
  DROP_TABLE = 3,               // Owning table dropped (detach all sidecars)
};

// Unified transactional sidecar DDL event carried by `TxnDdlJournal` and
// fanned out post-commit by `SidecarCoordinator` to each `SidecarEngine`:
//   - For `COLUMNAR_REPLICA`, `old_artifact_id` / `new_artifact_id` /
//     `prebuilt_already_activated` drive per-table multi-DDL coalescing inside
//     both `TxnManager` (`suppress_change_capture_tids`) and `ColumnarManager`.
//   - For `VECTOR_INDEX` / `TEXT_INDEX`, `index_id` identifies single-index
//     drops while `preserves_existing` / `rotates_all` inform `TxnManager`
//     whether any surviving index kept its artifact across an `ALTER TABLE`
//     (requiring `ChangeStream` capture to remain enabled for same-txn DML).
struct SidecarDdlOp {
  SidecarKind kind = SidecarKind::COLUMNAR_REPLICA;
  SidecarDdlAction action = SidecarDdlAction::ACTIVATE_OR_REFRESH;
  uint32_t table_id = 0;
  uint32_t index_id = 0;
  uint64_t new_artifact_id = 0;
  uint64_t old_artifact_id = 0;
  bool prebuilt_already_activated = false;
  bool preserves_existing = false;
  bool rotates_all = false;
};

// Secondary index access method registered in `pg_catalog.pg_am`.
enum class IndexAccessMethod : uint8_t {
  BTREE = 0,
  HNSW = 1,
  BM25 = 2,
  TRIGRAM = 3,
  GRAPH = 4,
  GIN = 5,
  GIST = 6,
};

// Generated column storage mode (`GENERATED ALWAYS AS (<expr>) STORED`).
// `VIRTUAL` is reserved in persistent catalog enums for zero-migration future
// PostgreSQL 18 virtual generated column support.
enum class GeneratedKind : uint8_t {
  NONE = 0,
  STORED = 1,
  VIRTUAL = 2,
};

// Operator class selector persisted on `GinIndexSpec` for `USING gin` indexes.
// `ARRAY_OPS = 2` is reserved for future non-JSONB array GIN support.
enum class GinOpClassKind : uint8_t {
  JSONB_OPS = 0,       // Default: accelerates @>, <@ (flipped), ?, ?|, ?&
  JSONB_PATH_OPS = 1,  // Compact leaf-path hashes: accelerates @>, <@ (flipped)
};

// Returns the canonical PostgreSQL SQL operator class name for a GIN opclass.
[[nodiscard]] inline constexpr std::string_view GinOpClassName(
    GinOpClassKind kind) noexcept {
  switch (kind) {
    case GinOpClassKind::JSONB_OPS:
      return "jsonb_ops";
    case GinOpClassKind::JSONB_PATH_OPS:
      return "jsonb_path_ops";
  }

  return "jsonb_ops";
}

// -----------------------------------------------------------------------------
// Spatial GiST / STR-Tree Index Selectors & Capacity Bounds
// -----------------------------------------------------------------------------

// STR-Tree fanout capacity bounds shared across catalog specs (`SpatialIndexSpec`)
// and binder validation (mirrored in `common/types/str_tree.hpp` to keep
// `index_enums.hpp` strictly Tier-1 stdlib-only).
inline constexpr uint16_t kDefaultSpatialNodeCapacity = 16;
inline constexpr uint16_t kMinSpatialNodeCapacity = 4;
inline constexpr uint16_t kMaxSpatialNodeCapacity = 64;

// Operator class selector persisted on `SpatialIndexSpec` for `USING gist`
// (`USING rtree` alias) spatial indexes over `GEOMETRY`.
enum class SpatialOpClassKind : uint8_t {
  GIST_GEOMETRY_OPS_2D = 0,
};

// Returns the canonical PostgreSQL/PostGIS SQL operator class name for a
// spatial GiST opclass.
[[nodiscard]] inline constexpr std::string_view SpatialOpClassName(
    SpatialOpClassKind kind) noexcept {
  switch (kind) {
    case SpatialOpClassKind::GIST_GEOMETRY_OPS_2D:
      return "gist_geometry_ops_2d";
  }

  return "gist_geometry_ops_2d";
}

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

// -----------------------------------------------------------------------------
// Native Graph CSR Index Key Family & Traversal Direction Selectors
// -----------------------------------------------------------------------------

// External SQL node-key family mapped by a graph index onto dense internal
// `uint32_t` vertex IDs (`0 .. N-1`).
enum class GraphNodeKeyKind : uint8_t {
  INT64 = 0,  // Canonical BIGINT (widens INT2/INT4/INT8)
  UUID = 1,   // 16-byte RFC 4122 big-endian PgUuid
  TEXT = 2,   // UTF-8 TEXT / VARCHAR
};

// Returns the canonical lowercase SQL/telemetry name for a graph node key kind.
[[nodiscard]] inline constexpr std::string_view GraphNodeKeyKindName(
    GraphNodeKeyKind kind) noexcept {
  switch (kind) {
    case GraphNodeKeyKind::INT64:
      return "bigint";
    case GraphNodeKeyKind::UUID:
      return "uuid";
    case GraphNodeKeyKind::TEXT:
      return "text";
  }

  return "bigint";
}

// Edge traversal direction for graph queries over directed CSR/CSC indexes.
// On undirected indexes (`directed == false`), `OUT`, `IN`, and `BOTH` all
// traverse the symmetric adjacency list once per edge.
enum class GraphDirection : uint8_t {
  OUT = 0,
  IN = 1,
  BOTH = 2,
};

// Returns the canonical lowercase SQL/telemetry name for a traversal direction.
[[nodiscard]] inline constexpr std::string_view GraphDirectionName(
    GraphDirection dir) noexcept {
  switch (dir) {
    case GraphDirection::OUT:
      return "out";
    case GraphDirection::IN:
      return "in";
    case GraphDirection::BOTH:
      return "both";
  }

  return "out";
}

// Parses a case-insensitive SQL traversal direction (`out`, `in`, `both`).
// Returns `false` if `out` is null or `raw` is unrecognized.
[[nodiscard]] inline constexpr bool ParseGraphDirection(
    std::string_view raw, GraphDirection* out) noexcept {
  if (out == nullptr) {
    return false;
  }

  if (detail::EqualsAsciiIgnoreCase(raw, "out")) {
    *out = GraphDirection::OUT;
    return true;
  }
  if (detail::EqualsAsciiIgnoreCase(raw, "in")) {
    *out = GraphDirection::IN;
    return true;
  }
  if (detail::EqualsAsciiIgnoreCase(raw, "both")) {
    *out = GraphDirection::BOTH;
    return true;
  }

  return false;
}

// -----------------------------------------------------------------------------
// Shared 2D Spatial Predicate Metadata (Optimizer, Execution & EXPLAIN)
// -----------------------------------------------------------------------------

// Pushed 2D spatial predicate kind normalized with the primary operand (indexed
// column or Build geometry) on the left-hand side (`lhs <pred> rhs`).
enum class SpatialPredKind : uint8_t {
  BBOX_OVERLAPS = 0,    // && / st_bbox_overlaps
  INTERSECTS = 1,       // st_intersects
  CONTAINS = 2,         // st_contains(lhs, rhs)  -> leaf BBoxContains(lhs, rhs)
  WITHIN = 3,           // st_within(lhs, rhs)    -> leaf BBoxContains(rhs, lhs)
  COVERS = 4,           // st_covers(lhs, rhs)    -> leaf BBoxContains(lhs, rhs)
  COVERED_BY = 5,       // st_coveredby(lhs, rhs) -> leaf BBoxContains(rhs, lhs)
  TOUCHES = 6,          // st_touches
  CROSSES = 7,          // st_crosses
  OVERLAPS = 8,         // st_overlaps
  EQUALS = 9,           // st_equals              -> leaf BBoxEquals(lhs, rhs)
  DWITHIN = 10,         // st_dwithin(lhs, rhs, r)
  DWITHIN_SPHERE = 11,  // st_dwithinsphere(lhs, rhs, meters)
};

// Canonical metadata row describing one pushable/joinable spatial predicate.
struct SpatialPredSpec {
  std::string_view func_name;  // lowercase canonical SQL name
  uint8_t arity = 2;           // 2 or 3
  SpatialPredKind fwd_kind = SpatialPredKind::BBOX_OVERLAPS;
  SpatialPredKind rev_kind = SpatialPredKind::BBOX_OVERLAPS;
};

// Shared table of all 12 spatial predicates recognized by spatial selectivity,
// GiST index scans, PAX ZoneMaps, and native `SPATIAL_JOIN`.
inline constexpr std::array<SpatialPredSpec, 12> kSpatialPredTable = {{
    {"st_bbox_overlaps", 2, SpatialPredKind::BBOX_OVERLAPS,
     SpatialPredKind::BBOX_OVERLAPS},
    {"st_intersects", 2, SpatialPredKind::INTERSECTS,
     SpatialPredKind::INTERSECTS},
    {"st_contains", 2, SpatialPredKind::CONTAINS, SpatialPredKind::WITHIN},
    {"st_within", 2, SpatialPredKind::WITHIN, SpatialPredKind::CONTAINS},
    {"st_covers", 2, SpatialPredKind::COVERS, SpatialPredKind::COVERED_BY},
    {"st_coveredby", 2, SpatialPredKind::COVERED_BY, SpatialPredKind::COVERS},
    {"st_touches", 2, SpatialPredKind::TOUCHES, SpatialPredKind::TOUCHES},
    {"st_crosses", 2, SpatialPredKind::CROSSES, SpatialPredKind::CROSSES},
    {"st_overlaps", 2, SpatialPredKind::OVERLAPS, SpatialPredKind::OVERLAPS},
    {"st_equals", 2, SpatialPredKind::EQUALS, SpatialPredKind::EQUALS},
    {"st_dwithin", 3, SpatialPredKind::DWITHIN, SpatialPredKind::DWITHIN},
    {"st_dwithinsphere", 3, SpatialPredKind::DWITHIN_SPHERE,
     SpatialPredKind::DWITHIN_SPHERE},
}};

// Case-insensitive lookup matching both canonical SQL function name and arity.
[[nodiscard]] inline constexpr const SpatialPredSpec* LookupSpatialPredSpec(
    std::string_view func_name, size_t arg_count) noexcept {
  for (const SpatialPredSpec& spec : kSpatialPredTable) {
    if (spec.arity == arg_count &&
        detail::EqualsAsciiIgnoreCase(spec.func_name, func_name)) {
      return &spec;
    }
  }
  return nullptr;
}

// Reverses operand order for directional spatial predicates (`CONTAINS <->
// WITHIN`, `COVERS <-> COVERED_BY`) and leaves symmetric predicates unchanged.
[[nodiscard]] inline constexpr SpatialPredKind FlipSpatialPredKind(
    SpatialPredKind kind) noexcept {
  switch (kind) {
    case SpatialPredKind::CONTAINS:
      return SpatialPredKind::WITHIN;
    case SpatialPredKind::WITHIN:
      return SpatialPredKind::CONTAINS;
    case SpatialPredKind::COVERS:
      return SpatialPredKind::COVERED_BY;
    case SpatialPredKind::COVERED_BY:
      return SpatialPredKind::COVERS;
    case SpatialPredKind::BBOX_OVERLAPS:
    case SpatialPredKind::INTERSECTS:
    case SpatialPredKind::TOUCHES:
    case SpatialPredKind::CROSSES:
    case SpatialPredKind::OVERLAPS:
    case SpatialPredKind::EQUALS:
    case SpatialPredKind::DWITHIN:
    case SpatialPredKind::DWITHIN_SPHERE:
      return kind;
  }
  return kind;
}

// Returns the SQL display name rendered in `EXPLAIN` output for `kind`.
[[nodiscard]] inline constexpr std::string_view SpatialPredSqlName(
    SpatialPredKind kind) noexcept {
  switch (kind) {
    case SpatialPredKind::BBOX_OVERLAPS:
      return "&&";
    case SpatialPredKind::INTERSECTS:
      return "ST_Intersects";
    case SpatialPredKind::CONTAINS:
      return "ST_Contains";
    case SpatialPredKind::WITHIN:
      return "ST_Within";
    case SpatialPredKind::COVERS:
      return "ST_Covers";
    case SpatialPredKind::COVERED_BY:
      return "ST_CoveredBy";
    case SpatialPredKind::TOUCHES:
      return "ST_Touches";
    case SpatialPredKind::CROSSES:
      return "ST_Crosses";
    case SpatialPredKind::OVERLAPS:
      return "ST_Overlaps";
    case SpatialPredKind::EQUALS:
      return "ST_Equals";
    case SpatialPredKind::DWITHIN:
      return "ST_DWithin";
    case SpatialPredKind::DWITHIN_SPHERE:
      return "ST_DWithinSphere";
  }
  return "unknown";
}

// -----------------------------------------------------------------------------
// Declarative Partitioning & Three-Mode Columnar Storage Enums
// -----------------------------------------------------------------------------

// Per-table columnar storage mode (general-purpose HTAP / tiered / append-only).
enum class ColumnarStorageMode : uint8_t {
  NONE = 0,         // Pure RocksDB row store (`cf_data` / `cf_index`)
  REPLICA = 1,      // RocksDB authoritative + async PAX replica (existing mode)
  TIERED = 2,       // Partitioned hot/cold lifecycle (Stage 2B)
  APPEND_ONLY = 3,  // Pure PAX authoritative storage (`USING pax`, Stage 2C)
};

// Lifecycle storage tier of a child partition belonging to a `TIERED` parent.
enum class PartitionStorageTier : uint8_t {
  HOT = 0,      // Authoritative in `cf_data` (optional async PAX replica)
  SEALING = 1,  // Online prebuild in progress (`HOT -> COLD`)
  COLD = 2,     // Authoritative in PAX Segment Ledger + lightweight `S_patch`
  THAWING = 3,  // Online decompression in progress (`COLD -> HOT`)
};

// Declarative partitioning strategy persisted on a partitioned parent table.
enum class PartitionStrategy : uint8_t {
  NONE = 0,
  RANGE = 1,
  LIST = 2,
  HASH = 3,
};

// Endpoint kind for a single column in a `RANGE` or `LIST` partition bound.
enum class PartitionBoundKind : uint8_t {
  VALUE = 0,
  MINVALUE = 1,
  MAXVALUE = 2,
};

// Canonical PostgreSQL `pg_catalog.pg_am.oid` values for Table Access Methods
// (`amtype = 't'`). `heap` matches PostgreSQL's built-in OID `2`; `pax` uses a
// dedicated RockSQL table-AM OID.
inline constexpr int64_t kPgHeapTableAmOid = 2;
inline constexpr int64_t kPgPaxTableAmOid = 3301;

// Returns the canonical lowercase string name for `mode`.
[[nodiscard]] inline constexpr std::string_view ColumnarStorageModeName(
    ColumnarStorageMode mode) noexcept {
  switch (mode) {
    case ColumnarStorageMode::NONE:
      return "none";
    case ColumnarStorageMode::REPLICA:
      return "replica";
    case ColumnarStorageMode::TIERED:
      return "tiered";
    case ColumnarStorageMode::APPEND_ONLY:
      return "append_only";
  }

  return "none";
}

// Returns the canonical lowercase string name for `tier`.
[[nodiscard]] inline constexpr std::string_view PartitionStorageTierName(
    PartitionStorageTier tier) noexcept {
  switch (tier) {
    case PartitionStorageTier::HOT:
      return "hot";
    case PartitionStorageTier::SEALING:
      return "sealing";
    case PartitionStorageTier::COLD:
      return "cold";
    case PartitionStorageTier::THAWING:
      return "thawing";
  }

  return "hot";
}

// Returns the PostgreSQL `pg_partitioned_table.partstrat` single-char code
// (`"r"`, `"l"`, `"h"`) for `strategy`.
[[nodiscard]] inline constexpr std::string_view PartitionStrategyPgCode(
    PartitionStrategy strategy) noexcept {
  switch (strategy) {
    case PartitionStrategy::RANGE:
      return "r";
    case PartitionStrategy::LIST:
      return "l";
    case PartitionStrategy::HASH:
      return "h";
    case PartitionStrategy::NONE:
      return "";
  }

  return "";
}

}  // namespace rocksql
