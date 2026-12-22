# Changelog

All notable changes to RockSQL will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-22

### Breaking Changes

- **On-disk format v2**: `RocksEngine::Open` now writes `meta:format_version = "2"` atomically on fresh initialization, rejects pre-0.2.0 data directories, and disables `create_missing_column_families` on existing databases. Fresh initialization is required.
- **PAX columnar & manifest format v2**: Columnar PAX files and manifests advance to format v2 with nested `SpatialZoneMapPb` metadata.
- **Table option `columnar_mode`**: Removed legacy `columnar_replica` table option in favor of `columnar_mode`.
- **GUC `spill_compression`**: Removed `enable_spill_compression` GUC; use `spill_compression`.
- **Spatial index access method `USING gist`**: Removed the `USING rtree` alias; use `USING gist`.
- **Strict PG16 JSONB & array typing**: Enforced strict PostgreSQL 16 bind-time array literal coercion and removed legacy `TEXT` fallbacks in `array_funcs` and JSONB/GIN helpers.
- **`SidecarBinaryFrame` v2**: Unified all secondary index manifest and segment binary formats on the checksummed `SidecarBinaryFrame` v2 envelope (`XXH3-64` trailer).
- **Catalog schema & codec cleanup**: Required explicit `storage_id`, `pk_constraint_name`, and `toast_options`; unified `DeferredDrop` and `IndexCatalogEntryPb` oneof schemas; enforced `sidecar_artifact_id` invariants in the catalog codec.
- **Embedded C++ API**: Collapsed per-sidecar `Database::Flush*` wrappers into `Database::FlushSidecar(SidecarKind)` and exposed centralized `Database::runtime_config()` (`GlobalRuntimeConfig`).

### Added

- **Zero-boxing embedded query API**: Added `Session::ExecuteChunks()` returning `ChunkedQueryResult` vectors backed directly by `DataChunk`s.
- **Unified `src/sidecar/` framework**: Added `SidecarEngine`, CRTP `SidecarIndexManagerBase`, `ArtifactIoGate`, `MvccPkDeltaMap`, and `SidecarBinaryFrame`, and upgraded Gen-1 `VectorIndexManager` and `TextIndexManager` to Gen-2 parity alongside `GraphIndexManager` and `SpatialIndexManager`.
- **Columnar artifact safety**: Adopted `ArtifactIoGate`, startup orphan sweep, drop tombstones, and `MinDurableAppliedTs` pinning in `ColumnarManager`.
- **5/5 sidecar `SIGKILL` crash recovery**: Added end-to-end `fork() + execve()` `SIGKILL` recovery and orphan-sweep coverage across all five sidecars (columnar PAX, graph, vector, text, and spatial zero-WAL crash recovery).
- **Spatial HTAP**: Added GIS geometry/R-tree GiST indexing, PAX spatial zone maps, spatial joins, and cost-based spatial planning.
- **Declarative partitioning & three-mode columnar storage**: Added partitioned table DDL, partition pruning/lifecycle management, and three-mode columnar storage.
- **Time-series & continuous aggregates**: Added time-series storage policies, continuous aggregate materialized views, dirty-bucket tracking, realtime fusion, and chunked background refresh via `ContinuousAggManager`.
- **Low-latency KV engine**: Added non-MVCC `cf_kv` column family, TTL compaction filter, thread-safe `KvStore`, `rocksql_kv_*` SQL builtins/TVFs, `rocksql_kv_stats`, `kv_sync_wal` GUC, and catalog-free `KvDirectPlan`.

### Changed

- **2-thread `ResourceScheduler`**: Consolidated background maintenance into a timer-wheel coordinator thread and a dedicated GC thread.
- **Shared `online_storage_ops`**: Extracted common online storage operations across tiered, append-only, and partition lifecycle managers.
- **Centralized `GlobalRuntimeConfig`**: Hoisted maintenance limits out of `GucRegistry` into `GlobalRuntimeConfig` and exposed `Database::runtime_config()`.
- **Pure-`DataChunk` PG Wire**: Cut the PostgreSQL v3 wire path over to pure `DataChunk` streaming and removed `MaterializeRowsToChunks`.
- **7-library / 24-module DAG**: Extracted `rocksql_sidecars`, decomposed `catalog_types.hpp`, `catalog_codec.cpp`, `physical_plan.hpp`, and `fk_enforcer.cpp`, eliminated all `> 2,500`-LOC translation units, removed dead overloads and legacy codecs, and rewrote `scripts/check_layer_deps.py` as a declarative architecture guard.
- **Version reporting**: Updated CMake project version, `vcpkg.json`, PG Wire `server_version`, `SHOW server_version`, and `version()` to report `0.2.0` (`PostgreSQL 16.0 (RockSQL 0.2.0)` / `16.0 (RockSQL 0.2.0)`).
