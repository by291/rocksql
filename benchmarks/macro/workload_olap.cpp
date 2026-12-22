// =============================================================================
// benchmarks/macro/workload_olap.cpp — Embedded Layer 2 OLAP Benchmark Suite
// =============================================================================
//
// Executes external `.sql` analytical workloads discovered dynamically from
// `opts.sql_dir / {tpch, wide_table, spill}` without recompilation:
//   - `olap/tpch_*` (`row` & `columnar`): 9 TPC-H-style queries over 7 tables
//     created `WITH (columnar_mode = 'replica', columnar_compression = 'zstd')`,
//     covering full scans, multi-way DPhyp joins, correlated `EXISTS` and
//     scalar subquery decorrelation, ZoneMap range pruning, `HAVING`, and
//     `PartitionedTopN`.
//   - `olap/wide_*` (`row` & `columnar`): 50-column wide-table selective
//     ZoneMap + 46-column projection skipping vs. full narrow scan.
//   - `olap/spill_*`: Constrained `work_mem = '2MB'` external `HashAgg` and
//     external K-way merge `Sort` capturing `SpillStatsSnapshot` disk-spill
//     deltas (`spill_bytes`) and `peak_mem_bytes`.
//
// Enforces deterministic bulk loading (`VACUUM` + `FlushSidecar` +
// `ANALYZE`), schema+scale fingerprinting for `--reuse-data`, bit-exact Row
// vs. Columnar result parity validation, optional `EXPLAIN (ANALYZE, BUFFERS)`
// telemetry capture, and `--steady-seconds` profiling loops.
// =============================================================================

#include "macro_harness.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view kOlapSchemaVersion = "olap_schema_v1";

enum class QueryCategory {
  TPCH,
  WIDE_TABLE,
  SPILL,
};

struct OlapScaleSpec {
  uint64_t region_rows = 5;
  uint64_t nation_rows = 25;
  uint64_t supplier_rows = 0;
  uint64_t customer_rows = 0;
  uint64_t part_rows = 0;
  uint64_t orders_rows = 0;
  uint64_t lineitem_rows = 0;
  uint64_t wide_rows = 0;
  uint64_t spill_rows = 0;
};

OlapScaleSpec GetOlapScaleSpec(BenchScale scale) noexcept {
  switch (scale) {
    case BenchScale::QUICK:
      return OlapScaleSpec{
          .region_rows = 5,
          .nation_rows = 25,
          .supplier_rows = 500,
          .customer_rows = 3'000,
          .part_rows = 4'000,
          .orders_rows = 30'000,
          .lineitem_rows = 120'000,
          .wide_rows = 20'480,
          .spill_rows = 100'000,
      };
    case BenchScale::STANDARD:
      return OlapScaleSpec{
          .region_rows = 5,
          .nation_rows = 25,
          .supplier_rows = 2'000,
          .customer_rows = 15'000,
          .part_rows = 20'000,
          .orders_rows = 150'000,
          .lineitem_rows = 600'000,
          .wide_rows = 65'536,
          .spill_rows = 500'000,
      };
    case BenchScale::LARGE:
      return OlapScaleSpec{
          .region_rows = 5,
          .nation_rows = 25,
          .supplier_rows = 10'000,
          .customer_rows = 75'000,
          .part_rows = 100'000,
          .orders_rows = 750'000,
          .lineitem_rows = 3'000'000,
          .wide_rows = 262'144,
          .spill_rows = 2'000'000,
      };
  }
  return GetOlapScaleSpec(BenchScale::STANDARD);
}

struct SqlWorkloadCase {
  std::string stem;
  QueryCategory category;
  fs::path path;
  std::string sql;
};

std::string TrimCopy(std::string_view sv) {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                         sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                         sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  return std::string(sv);
}

std::string LoadSqlText(const fs::path& path) {
  std::ifstream ifs(path, std::ios::in | std::ios::binary);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open SQL workload file: " +
                             path.string());
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  std::string sql = TrimCopy(oss.str());
  while (!sql.empty() && sql.back() == ';') {
    sql.pop_back();
    sql = TrimCopy(sql);
  }
  if (sql.empty()) {
    throw std::runtime_error("Empty SQL workload file: " + path.string());
  }
  return sql;
}

void DiscoverCategoryCases(const fs::path& dir, QueryCategory category,
                           std::vector<SqlWorkloadCase>* out) {
  std::error_code ec;
  if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) {
    return;
  }
  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (ec) {
      break;
    }
    if (entry.is_regular_file(ec) && entry.path().extension() == ".sql") {
      files.push_back(entry.path());
    }
  }
  std::sort(files.begin(), files.end());
  for (const fs::path& p : files) {
    out->push_back(SqlWorkloadCase{
        .stem = p.stem().string(),
        .category = category,
        .path = p,
        .sql = LoadSqlText(p),
    });
  }
}

std::vector<SqlWorkloadCase> DiscoverAllSqlCases(const std::string& sql_dir) {
  const fs::path root(sql_dir.empty() ? std::string("benchmarks/macro/sql")
                                      : sql_dir);
  std::vector<SqlWorkloadCase> cases;
  DiscoverCategoryCases(root / "tpch", QueryCategory::TPCH, &cases);
  DiscoverCategoryCases(root / "wide_table", QueryCategory::WIDE_TABLE, &cases);
  DiscoverCategoryCases(root / "spill", QueryCategory::SPILL, &cases);
  return cases;
}

uint64_t Fnv1aHashUpdate(uint64_t h, std::string_view sv) noexcept {
  for (unsigned char ch : sv) {
    h ^= static_cast<uint64_t>(ch);
    h *= 1099511628211ULL;
  }
  return h;
}

std::string BuildCreateWideEventsSql() {
  std::ostringstream oss;
  oss << "CREATE TABLE wide_events ("
      << "id BIGINT PRIMARY KEY, "
      << "grp INT NOT NULL, "
      << "amount BIGINT NOT NULL, "
      << "tag INT NOT NULL";
  for (int c = 1; c <= 46; ++c) {
    oss << ", pad" << (c < 10 ? "0" : "") << c << " TEXT NOT NULL";
  }
  oss << ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
      << "columnar_row_group_rows = 4096)";
  return oss.str();
}

std::string BuildInsertWideEventsBatchSql(uint64_t start_id, uint64_t end_id) {
  std::ostringstream oss;
  oss << "INSERT INTO wide_events "
      << "SELECT CAST(g AS BIGINT), "
      << "       CAST((g - 1) / 512 AS INT), "
      << "       CAST(((g * 37) % 10000) + 1 AS BIGINT), "
      << "       CAST((g * 13) % 100 AS INT)";
  for (int c = 1; c <= 46; ++c) {
    const char ch = static_cast<char>('a' + ((c - 1) % 26));
    oss << ", 'w" << c << "_' || CAST(g AS TEXT) || '_' || repeat('" << ch
        << "', 40)";
  }
  oss << " FROM generate_series(CAST(" << start_id << " AS BIGINT), CAST("
      << end_id << " AS BIGINT)) AS g";
  return oss.str();
}

std::string ComputeOlapSchemaFingerprint(BenchScale scale,
                                         const OlapScaleSpec& spec) {
  uint64_t h = 14695981039346656037ULL;
  h = Fnv1aHashUpdate(h, kOlapSchemaVersion);
  h = Fnv1aHashUpdate(h, BuildCreateWideEventsSql());
  h = Fnv1aHashUpdate(
      h, "region|nation|supplier|customer|part|orders|lineitem|spill_data");

  std::ostringstream fp;
  fp << kOlapSchemaVersion << ":scale=" << BenchScaleName(scale)
     << ":lineitem=" << spec.lineitem_rows << ":wide=" << spec.wide_rows
     << ":spill=" << spec.spill_rows << ":schema_hash=" << std::hex << h;
  return fp.str();
}

void ExecSqlOrThrow(Session* sess, std::string_view sql,
                    std::string_view context) {
  auto res = sess->Execute(sql);
  if (!res.ok()) {
    throw std::runtime_error(
        std::string(context) + ": [" +
        std::string(SqlStateCode(res.status().sql_state())) + "] " +
        std::string(res.status().message()));
  }
}

void PopulateOlapDataset(Database* db, const OlapScaleSpec& spec) {
  auto sess = db->CreateSession();

  // ---------------------------------------------------------------------------
  // 1. TPC-H Tables (all created with ZSTD PAX columnar replicas)
  // ---------------------------------------------------------------------------
  ExecSqlOrThrow(
      sess.get(),
      "CREATE TABLE region ("
      "  r_regionkey INT PRIMARY KEY,"
      "  r_name      TEXT NOT NULL,"
      "  r_comment   TEXT NOT NULL"
      ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
      "        columnar_row_group_rows = 1024)",
      "OLAP CREATE TABLE region");

  ExecSqlOrThrow(sess.get(),
                 "INSERT INTO region VALUES "
                 "(0, 'AFRICA', 'region_africa'), "
                 "(1, 'AMERICA', 'region_america'), "
                 "(2, 'ASIA', 'region_asia'), "
                 "(3, 'EUROPE', 'region_europe'), "
                 "(4, 'MIDDLE EAST', 'region_middle_east')",
                 "OLAP INSERT region");

  ExecSqlOrThrow(
      sess.get(),
      "CREATE TABLE nation ("
      "  n_nationkey INT PRIMARY KEY,"
      "  n_name      TEXT NOT NULL,"
      "  n_regionkey INT NOT NULL,"
      "  n_comment   TEXT NOT NULL"
      ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
      "        columnar_row_group_rows = 1024)",
      "OLAP CREATE TABLE nation");

  ExecSqlOrThrow(sess.get(),
                 "INSERT INTO nation "
                 "SELECT CAST(g AS INT), "
                 "       'NATION_' || CAST(g AS TEXT), "
                 "       CAST(g % 5 AS INT), "
                 "       'nation_comment_' || CAST(g AS TEXT) "
                 "FROM generate_series(0, 24) AS g",
                 "OLAP INSERT nation");

  ExecSqlOrThrow(
      sess.get(),
      "CREATE TABLE supplier ("
      "  s_suppkey   BIGINT PRIMARY KEY,"
      "  s_name      TEXT NOT NULL,"
      "  s_address   TEXT NOT NULL,"
      "  s_nationkey INT NOT NULL,"
      "  s_phone     TEXT NOT NULL,"
      "  s_acctbal   NUMERIC(12, 2) NOT NULL,"
      "  s_comment   TEXT NOT NULL"
      ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
      "        columnar_row_group_rows = 4096)",
      "OLAP CREATE TABLE supplier");

  constexpr uint64_t kTpchBatch = 25'000;
  for (uint64_t start = 1; start <= spec.supplier_rows; start += kTpchBatch) {
    if (IsStopRequested()) {
      return;
    }
    const uint64_t end =
        std::min<uint64_t>(spec.supplier_rows, start + kTpchBatch - 1u);
    const std::string sql =
        "INSERT INTO supplier "
        "SELECT CAST(g AS BIGINT), "
        "       'Supplier#' || CAST(g AS TEXT), "
        "       'Addr_' || CAST(g AS TEXT), "
        "       CAST((g - 1) % 25 AS INT), "
        "       '10-' || CAST(100 + (g % 900) AS TEXT), "
        "       CAST(((g * 131) % 100000 - 10000) * 0.01 AS NUMERIC(12, 2)), "
        "       'sup_comment_' || CAST(g AS TEXT) "
        "FROM generate_series(CAST(" +
        std::to_string(start) + " AS BIGINT), CAST(" + std::to_string(end) +
        " AS BIGINT)) AS g";
    ExecSqlOrThrow(sess.get(), sql, "OLAP INSERT supplier");
  }

  ExecSqlOrThrow(
      sess.get(),
      "CREATE TABLE customer ("
      "  c_custkey    BIGINT PRIMARY KEY,"
      "  c_name       TEXT NOT NULL,"
      "  c_address    TEXT NOT NULL,"
      "  c_nationkey  INT NOT NULL,"
      "  c_phone      TEXT NOT NULL,"
      "  c_acctbal    NUMERIC(12, 2) NOT NULL,"
      "  c_mktsegment TEXT NOT NULL,"
      "  c_comment    TEXT NOT NULL"
      ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
      "        columnar_row_group_rows = 4096)",
      "OLAP CREATE TABLE customer");

  for (uint64_t start = 1; start <= spec.customer_rows; start += kTpchBatch) {
    if (IsStopRequested()) {
      return;
    }
    const uint64_t end =
        std::min<uint64_t>(spec.customer_rows, start + kTpchBatch - 1u);
    const std::string sql =
        "INSERT INTO customer "
        "SELECT CAST(g AS BIGINT), "
        "       'Customer#' || CAST(g AS TEXT), "
        "       'CustAddr_' || CAST(g AS TEXT), "
        "       CAST((g - 1) % 25 AS INT), "
        "       '20-' || CAST(100 + (g % 900) AS TEXT), "
        "       CAST(((g * 173) % 100000 - 10000) * 0.01 AS NUMERIC(12, 2)), "
        "       CASE (g % 5) "
        "         WHEN 0 THEN 'BUILDING' "
        "         WHEN 1 THEN 'AUTOMOBILE' "
        "         WHEN 2 THEN 'FURNITURE' "
        "         WHEN 3 THEN 'HOUSEHOLD' "
        "         ELSE 'MACHINERY' "
        "       END, "
        "       'cust_comment_' || CAST(g AS TEXT) "
        "FROM generate_series(CAST(" +
        std::to_string(start) + " AS BIGINT), CAST(" + std::to_string(end) +
        " AS BIGINT)) AS g";
    ExecSqlOrThrow(sess.get(), sql, "OLAP INSERT customer");
  }

  ExecSqlOrThrow(
      sess.get(),
      "CREATE TABLE part ("
      "  p_partkey     BIGINT PRIMARY KEY,"
      "  p_name        TEXT NOT NULL,"
      "  p_mfgr        TEXT NOT NULL,"
      "  p_brand       TEXT NOT NULL,"
      "  p_type        TEXT NOT NULL,"
      "  p_size        INT NOT NULL,"
      "  p_container   TEXT NOT NULL,"
      "  p_retailprice NUMERIC(12, 2) NOT NULL,"
      "  p_comment     TEXT NOT NULL"
      ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
      "        columnar_row_group_rows = 4096)",
      "OLAP CREATE TABLE part");

  for (uint64_t start = 1; start <= spec.part_rows; start += kTpchBatch) {
    if (IsStopRequested()) {
      return;
    }
    const uint64_t end =
        std::min<uint64_t>(spec.part_rows, start + kTpchBatch - 1u);
    const std::string sql =
        "INSERT INTO part "
        "SELECT CAST(g AS BIGINT), "
        "       'Part_' || CAST(g AS TEXT), "
        "       'Manufacturer#' || CAST(((g - 1) % 5) + 1 AS TEXT), "
        "       'Brand#' || CAST(((g - 1) % 5) + 1 AS TEXT) || "
        "         CAST((((g - 1) / 5) % 5) + 1 AS TEXT), "
        "       'STANDARD ANODIZED TIN', "
        "       CAST(((g - 1) % 50) + 1 AS INT), "
        "       CASE (((g - 1) / 25) % 8) "
        "         WHEN 0 THEN 'MED BOX' "
        "         WHEN 1 THEN 'SM CASE' "
        "         WHEN 2 THEN 'SM BOX' "
        "         WHEN 3 THEN 'MED PKG' "
        "         WHEN 4 THEN 'LG CASE' "
        "         WHEN 5 THEN 'LG BOX' "
        "         WHEN 6 THEN 'JUMBO JAR' "
        "         ELSE 'WRAP BAG' "
        "       END, "
        "       CAST((90000 + (g % 20000)) * 0.01 AS NUMERIC(12, 2)), "
        "       'part_comment_' || CAST(g AS TEXT) "
        "FROM generate_series(CAST(" +
        std::to_string(start) + " AS BIGINT), CAST(" + std::to_string(end) +
        " AS BIGINT)) AS g";
    ExecSqlOrThrow(sess.get(), sql, "OLAP INSERT part");
  }

  ExecSqlOrThrow(
      sess.get(),
      "CREATE TABLE orders ("
      "  o_orderkey      BIGINT PRIMARY KEY,"
      "  o_custkey       BIGINT NOT NULL,"
      "  o_orderstatus   TEXT NOT NULL,"
      "  o_totalprice    NUMERIC(12, 2) NOT NULL,"
      "  o_orderdate     DATE NOT NULL,"
      "  o_orderpriority TEXT NOT NULL,"
      "  o_clerk         TEXT NOT NULL,"
      "  o_shippriority  INT NOT NULL,"
      "  o_comment       TEXT NOT NULL"
      ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
      "        columnar_row_group_rows = 8192)",
      "OLAP CREATE TABLE orders");

  for (uint64_t start = 1; start <= spec.orders_rows; start += kTpchBatch) {
    if (IsStopRequested()) {
      return;
    }
    const uint64_t end =
        std::min<uint64_t>(spec.orders_rows, start + kTpchBatch - 1u);
    const std::string sql =
        "INSERT INTO orders "
        "SELECT CAST(g AS BIGINT), "
        "       CAST(((g * 2654435761) % " +
        std::to_string(spec.customer_rows) +
        ") + 1 AS BIGINT), "
        "       CASE (g % 3) WHEN 0 THEN 'F' WHEN 1 THEN 'O' ELSE 'P' END, "
        "       CAST((5000 + ((g * 97) % 250000)) * 0.01 AS NUMERIC(12, 2)), "
        "       DATE '1992-01-01' + CAST(((g - 1) * 2400) / " +
        std::to_string(spec.orders_rows) +
        " AS INT), "
        "       CASE (g % 5) "
        "         WHEN 0 THEN '1-URGENT' "
        "         WHEN 1 THEN '2-HIGH' "
        "         WHEN 2 THEN '3-MEDIUM' "
        "         WHEN 3 THEN '4-NOT SPECIFIED' "
        "         ELSE '5-LOW' "
        "       END, "
        "       'Clerk#' || CAST((g % 1000) + 1 AS TEXT), "
        "       CAST(0 AS INT), "
        "       'order_' || CAST(g AS TEXT) || '_' || repeat('o', 24) "
        "FROM generate_series(CAST(" +
        std::to_string(start) + " AS BIGINT), CAST(" + std::to_string(end) +
        " AS BIGINT)) AS g";
    ExecSqlOrThrow(sess.get(), sql, "OLAP INSERT orders");
  }

  ExecSqlOrThrow(
      sess.get(),
      "CREATE TABLE lineitem ("
      "  l_orderkey      BIGINT NOT NULL,"
      "  l_partkey       BIGINT NOT NULL,"
      "  l_suppkey       BIGINT NOT NULL,"
      "  l_linenumber    INT NOT NULL,"
      "  l_quantity      NUMERIC(10, 2) NOT NULL,"
      "  l_extendedprice NUMERIC(12, 2) NOT NULL,"
      "  l_discount      NUMERIC(4, 2) NOT NULL,"
      "  l_tax           NUMERIC(4, 2) NOT NULL,"
      "  l_returnflag    TEXT NOT NULL,"
      "  l_linestatus    TEXT NOT NULL,"
      "  l_shipdate      DATE NOT NULL,"
      "  l_commitdate    DATE NOT NULL,"
      "  l_receiptdate   DATE NOT NULL,"
      "  l_shipinstruct  TEXT NOT NULL,"
      "  l_shipmode      TEXT NOT NULL,"
      "  l_comment       TEXT NOT NULL,"
      "  PRIMARY KEY (l_orderkey, l_linenumber)"
      ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
      "        columnar_row_group_rows = 8192)",
      "OLAP CREATE TABLE lineitem");

  // 4 lineitems per order; dates advance monotonically with `l_orderkey`
  // (plus bounded local jitter) so PAX RowGroups retain tight ZoneMap bounds.
  for (uint64_t start = 1; start <= spec.lineitem_rows; start += kTpchBatch) {
    if (IsStopRequested()) {
      return;
    }
    const uint64_t end =
        std::min<uint64_t>(spec.lineitem_rows, start + kTpchBatch - 1u);
    const std::string ord_div = std::to_string(spec.orders_rows);
    const std::string sql =
        "INSERT INTO lineitem "
        "SELECT CAST(((g - 1) / 4) + 1 AS BIGINT), "
        "       CAST(((g * 7919) % " +
        std::to_string(spec.part_rows) +
        ") + 1 AS BIGINT), "
        "       CAST(((g * 104723 + (g / 11) * 7) % " +
        std::to_string(spec.supplier_rows) +
        ") + 1 AS BIGINT), "
        "       CAST(((g - 1) % 4) + 1 AS INT), "
        "       CAST(1 + ((((g - 1) / 4) * 7 + ((g - 1) % 4)) % 50) "
        "            AS NUMERIC(10, 2)), "
        "       CAST((1000 + ((g * 137) % 90000)) * 0.01 * "
        "            (1 + ((((g - 1) / 4) * 7 + ((g - 1) % 4)) % 50)) "
        "            AS NUMERIC(12, 2)), "
        "       CAST((g % 11) * 0.01 AS NUMERIC(4, 2)), "
        "       CAST((g % 9) * 0.01 AS NUMERIC(4, 2)), "
        "       CASE WHEN (DATE '1992-01-01' + "
        "                  CAST(((((g - 1) / 4) * 2400) / " +
        ord_div +
        ") + 1 + ((g * 13) % 110) AS INT)) <= DATE '1995-06-17' "
        "            THEN CASE WHEN (g % 2) = 0 THEN 'R' ELSE 'A' END "
        "            ELSE 'N' END, "
        "       CASE WHEN (DATE '1992-01-01' + "
        "                  CAST(((((g - 1) / 4) * 2400) / " +
        ord_div +
        ") + 1 + ((g * 13) % 110) AS INT)) > DATE '1995-06-17' "
        "            THEN 'O' ELSE 'F' END, "
        "       DATE '1992-01-01' + CAST(((((g - 1) / 4) * 2400) / " +
        ord_div +
        ") + 1 + ((g * 13) % 110) AS INT), "
        "       DATE '1992-01-01' + CAST(((((g - 1) / 4) * 2400) / " +
        ord_div +
        ") + 30 + ((g * 7) % 60) AS INT), "
        "       DATE '1992-01-01' + CAST(((((g - 1) / 4) * 2400) / " +
        ord_div +
        ") + 1 + ((g * 13) % 110) + 1 + (g % 30) AS INT), "
        "       'DELIVER IN PERSON', "
        "       CASE (g % 7) "
        "         WHEN 0 THEN 'AIR' "
        "         WHEN 1 THEN 'RAIL' "
        "         WHEN 2 THEN 'SHIP' "
        "         WHEN 3 THEN 'TRUCK' "
        "         WHEN 4 THEN 'MAIL' "
        "         WHEN 5 THEN 'FOB' "
        "         ELSE 'REG AIR' "
        "       END, "
        "       'li_' || CAST(g AS TEXT) || '_' || repeat('l', 16) "
        "FROM generate_series(CAST(" +
        std::to_string(start) + " AS BIGINT), CAST(" + std::to_string(end) +
        " AS BIGINT)) AS g";
    ExecSqlOrThrow(sess.get(), sql, "OLAP INSERT lineitem");
  }

  // ---------------------------------------------------------------------------
  // 2. 50-Column Wide Table (`wide_events`: 4 narrow + 46 wide TEXT cols)
  // ---------------------------------------------------------------------------
  ExecSqlOrThrow(sess.get(), BuildCreateWideEventsSql(),
                 "OLAP CREATE TABLE wide_events");

  constexpr uint64_t kWideBatch = 4'096;
  for (uint64_t start = 1; start <= spec.wide_rows; start += kWideBatch) {
    if (IsStopRequested()) {
      return;
    }
    const uint64_t end =
        std::min<uint64_t>(spec.wide_rows, start + kWideBatch - 1u);
    ExecSqlOrThrow(sess.get(), BuildInsertWideEventsBatchSql(start, end),
                   "OLAP INSERT wide_events");
  }

  // ---------------------------------------------------------------------------
  // 3. Spill Table (`spill_data`)
  // ---------------------------------------------------------------------------
  ExecSqlOrThrow(sess.get(),
                 "CREATE TABLE spill_data ("
                 "  id  BIGINT PRIMARY KEY,"
                 "  k1  INT NOT NULL,"
                 "  k2  TEXT NOT NULL,"
                 "  val BIGINT NOT NULL"
                 ")",
                 "OLAP CREATE TABLE spill_data");

  for (uint64_t start = 1; start <= spec.spill_rows; start += kTpchBatch) {
    if (IsStopRequested()) {
      return;
    }
    const uint64_t end =
        std::min<uint64_t>(spec.spill_rows, start + kTpchBatch - 1u);
    const std::string sql =
        "INSERT INTO spill_data "
        "SELECT CAST(g AS BIGINT), "
        "       CAST((g * 37) % 200000 AS INT), "
        "       'spill_' || CAST(g % 200000 AS TEXT) || '_' || "
        "         repeat(substr('ABCDEFGHIJKLMNOPQRSTUVWXYZ', "
        "                CAST((g % 26) + 1 AS INT), 1), 64), "
        "       CAST(((g * 7919) % 100000) + 1 AS BIGINT) "
        "FROM generate_series(CAST(" +
        std::to_string(start) + " AS BIGINT), CAST(" + std::to_string(end) +
        " AS BIGINT)) AS g";
    ExecSqlOrThrow(sess.get(), sql, "OLAP INSERT spill_data");
  }

  if (IsStopRequested()) {
    return;
  }

  // Flush PAX columnar replicas, run synchronous VACUUM compaction, and
  // analyze every OLAP table for accurate CBO plans.
  if (Status st = db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA); !st.ok()) {
    throw std::runtime_error("OLAP FlushSidecar(COLUMNAR_REPLICA) failed: " +
                             std::string(st.message()));
  }
  if (auto vac = db->RunVacuum(); !vac.ok()) {
    throw std::runtime_error("OLAP RunVacuum failed: " +
                             std::string(vac.status().message()));
  }

  for (const char* tbl : {"region", "nation", "supplier", "customer", "part",
                          "orders", "lineitem", "wide_events", "spill_data"}) {
    if (IsStopRequested()) {
      return;
    }
    ExecSqlOrThrow(sess.get(), std::string("ANALYZE ") + tbl,
                   std::string("OLAP ANALYZE ") + tbl);
  }
}

bool ValuesBitIdentical(const Value& a, const Value& b) {
  if (a.IsNull() != b.IsNull()) {
    return false;
  }
  if (a.IsNull()) {
    return true;
  }
  if (a.Type() != b.Type()) {
    return false;
  }
  if (a.Type().id == TypeId::FLOAT8) {
    const double da = a.GetFloat8();
    const double db = b.GetFloat8();
    if (std::isnan(da) && std::isnan(db)) {
      return true;
    }
    return std::bit_cast<uint64_t>(da) == std::bit_cast<uint64_t>(db);
  }
  return a == b && a.ToPgText() == b.ToPgText();
}

std::string FormatRow(const std::vector<Value>& row) {
  std::ostringstream oss;
  oss << "(";
  for (size_t i = 0; i < row.size(); ++i) {
    if (i > 0u) {
      oss << ", ";
    }
    oss << (row[i].IsNull() ? "NULL" : row[i].ToPgText());
  }
  oss << ")";
  return oss.str();
}

bool CheckResultParity(const QueryResult& row_qr, const QueryResult& col_qr,
                       std::string_view stem) {
  if (row_qr.rows.size() != col_qr.rows.size()) {
    std::cerr << "[PARITY FAILURE] olap/" << stem
              << ": row count mismatch (row=" << row_qr.rows.size()
              << ", columnar=" << col_qr.rows.size() << ")\n";
    return false;
  }
  for (size_t r = 0; r < row_qr.rows.size(); ++r) {
    if (row_qr.rows[r].size() != col_qr.rows[r].size()) {
      std::cerr << "[PARITY FAILURE] olap/" << stem << " row=" << r
                << ": column count mismatch (row=" << row_qr.rows[r].size()
                << ", columnar=" << col_qr.rows[r].size() << ")\n";
      return false;
    }
    for (size_t c = 0; c < row_qr.rows[r].size(); ++c) {
      if (!ValuesBitIdentical(row_qr.rows[r][c], col_qr.rows[r][c])) {
        std::cerr << "[PARITY FAILURE] olap/" << stem << " row=" << r
                  << " col=" << c
                  << "\n  row:      " << FormatRow(row_qr.rows[r])
                  << "\n  columnar: " << FormatRow(col_qr.rows[r]) << "\n";
        return false;
      }
    }
  }
  return true;
}

std::string RunExplainCapture(Session* sess, std::string_view sql) {
  const std::string ex_sql = "EXPLAIN (ANALYZE, BUFFERS) " + std::string(sql);
  auto res = sess->Execute(ex_sql);
  if (!res.ok() || res.value().empty()) {
    return {};
  }
  std::string out;
  for (const auto& row : res.value().back().rows) {
    if (!out.empty()) {
      out.push_back('\n');
    }
    if (!row.empty()) {
      out.append(row[0].ToPgText());
    }
  }
  return out;
}

bool ExecuteTimedQueryBatch(Database* db, Session* sess,
                            const MacroOptions& opts, std::string_view sql,
                            std::vector<double>* samples_ms,
                            QueryResult* out_last_qr,
                            uint64_t* out_peak_mem_bytes,
                            uint64_t* out_median_spill_disk_bytes,
                            uint64_t* out_median_spill_raw_bytes) {
  const int warmup_runs = EffectiveWarmup(opts);
  const int measured_runs = EffectiveRuns(opts);

  for (int w = 0; w < warmup_runs; ++w) {
    if (IsStopRequested()) {
      return false;
    }
    auto res = sess->Execute(sql);
    if (!res.ok()) {
      throw std::runtime_error(
          "OLAP warmup query failed: [" +
          std::string(SqlStateCode(res.status().sql_state())) + "] " +
          std::string(res.status().message()));
    }
  }

  std::vector<uint64_t> spill_disk_deltas;
  std::vector<uint64_t> spill_raw_deltas;
  uint64_t peak_mem = 0;

  if (db->memory_pool() != nullptr) {
    db->memory_pool()->ResetQueryPeakBytes();
  }

  auto run_once = [&](bool capture_last) {
    const SpillStatsSnapshot spill_before = db->SnapshotSpillStats();
    const auto t0 = std::chrono::steady_clock::now();
    auto res = sess->Execute(sql);
    const auto t1 = std::chrono::steady_clock::now();
    if (!res.ok()) {
      throw std::runtime_error(
          "OLAP query execution failed: [" +
          std::string(SqlStateCode(res.status().sql_state())) + "] " +
          std::string(res.status().message()));
    }
    const SpillStatsSnapshot spill_after = db->SnapshotSpillStats();

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    samples_ms->push_back(elapsed_ms);

    const uint64_t d_disk = (spill_after.total_spilled_bytes_disk >=
                             spill_before.total_spilled_bytes_disk)
                                ? (spill_after.total_spilled_bytes_disk -
                                   spill_before.total_spilled_bytes_disk)
                                : 0u;
    const uint64_t d_raw = (spill_after.total_spilled_bytes_raw >=
                            spill_before.total_spilled_bytes_raw)
                               ? (spill_after.total_spilled_bytes_raw -
                                  spill_before.total_spilled_bytes_raw)
                               : 0u;
    spill_disk_deltas.push_back(d_disk);
    spill_raw_deltas.push_back(d_raw);

    if (capture_last && out_last_qr != nullptr) {
      if (!res.value().empty()) {
        *out_last_qr = std::move(res.value().back());
      } else {
        *out_last_qr = QueryResult{};
      }
    }
  };

  if (opts.steady_seconds > 0.0) {
    const auto deadline =
        std::chrono::steady_clock::now() +
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(opts.steady_seconds));
    do {
      if (IsStopRequested()) {
        return false;
      }
      run_once(/*capture_last=*/true);
    } while (!IsStopRequested() && std::chrono::steady_clock::now() < deadline);
  } else {
    samples_ms->reserve(static_cast<size_t>(measured_runs));
    for (int r = 0; r < measured_runs; ++r) {
      if (IsStopRequested()) {
        return false;
      }
      run_once(/*capture_last=*/(r + 1 == measured_runs));
    }
  }

  if (db->memory_pool() != nullptr) {
    peak_mem = db->memory_pool()->QueryPeakBytes();
  }
  if (out_peak_mem_bytes != nullptr) {
    *out_peak_mem_bytes = peak_mem;
  }

  auto median_u64 = [](std::vector<uint64_t> vals) -> uint64_t {
    if (vals.empty()) {
      return 0;
    }
    std::sort(vals.begin(), vals.end());
    return vals[vals.size() / 2u];
  };

  if (out_median_spill_disk_bytes != nullptr) {
    *out_median_spill_disk_bytes = median_u64(std::move(spill_disk_deltas));
  }
  if (out_median_spill_raw_bytes != nullptr) {
    *out_median_spill_raw_bytes = median_u64(std::move(spill_raw_deltas));
  }
  return true;
}

void RunDualStorageQuery(Database* db, Session* sess, const MacroOptions& opts,
                         const SqlWorkloadCase& q,
                         std::vector<MacroBenchResult>* out) {
  const std::string row_id = "olap/" + q.stem + "/row";
  const std::string col_id = "olap/" + q.stem + "/columnar";

  const bool run_row = (opts.storage == "row" || opts.storage == "both") &&
                       MatchesFilter(row_id, opts.filter);
  const bool run_col = (opts.storage == "columnar" || opts.storage == "both") &&
                       MatchesFilter(col_id, opts.filter);

  if (!run_row && !run_col) {
    return;
  }

  QueryResult row_qr;
  QueryResult col_qr;
  bool have_row = false;
  bool have_col = false;
  size_t row_res_idx = 0;
  size_t col_res_idx = 0;

  auto run_mode = [&](const std::string& id, bool columnar_on,
                      QueryResult* dst_qr, size_t* dst_idx) -> bool {
    ExecSqlOrThrow(sess,
                   columnar_on ? "SET enable_columnar_scan = on"
                               : "SET enable_columnar_scan = off",
                   "OLAP SET enable_columnar_scan");

    std::vector<double> samples_ms;
    uint64_t pool_peak_bytes = 0;
    if (!ExecuteTimedQueryBatch(db, sess, opts, q.sql, &samples_ms, dst_qr,
                                &pool_peak_bytes, nullptr, nullptr)) {
      return false;
    }

    MacroBenchResult res;
    res.id = id;
    res.suite = "olap";
    res.unit = "ms";
    res.primary_metric = "median";
    res.lower_is_better = true;
    ApplySummaryStats(ComputeStats(std::move(samples_ms)), &res);

    res.counters["row_count"] = static_cast<double>(dst_qr->TotalRowCount());
    res.counters["error_count"] = 0.0;
    res.counters["peak_mem_bytes"] = static_cast<double>(pool_peak_bytes);

    if (opts.explain && !IsStopRequested()) {
      const std::string ex_text = RunExplainCapture(sess, q.sql);
      if (!ex_text.empty()) {
        ParseExplainTelemetry(ex_text, &res.counters, &res.explain_top_ops);
        const auto pk_it = res.counters.find("peak_mem_bytes");
        const double explain_peak_bytes =
            (pk_it != res.counters.end()) ? pk_it->second : 0.0;
        res.counters["peak_mem_bytes"] =
            std::max(static_cast<double>(pool_peak_bytes), explain_peak_bytes);
      }
    }

    *dst_idx = out->size();
    out->push_back(std::move(res));
    return true;
  };

  if (run_row) {
    have_row = run_mode(row_id, /*columnar_on=*/false, &row_qr, &row_res_idx);
    if (!have_row || IsStopRequested()) {
      return;
    }
  }

  if (run_col) {
    have_col = run_mode(col_id, /*columnar_on=*/true, &col_qr, &col_res_idx);
    if (!have_col || IsStopRequested()) {
      return;
    }
  }

  ExecSqlOrThrow(sess, "SET enable_columnar_scan = on",
                 "OLAP restore enable_columnar_scan");

  if (have_row && have_col) {
    if (!CheckResultParity(row_qr, col_qr, q.stem)) {
      (*out)[row_res_idx].counters["parity_failed"] = 1.0;
      (*out)[col_res_idx].counters["parity_failed"] = 1.0;
    }
  }
}

void RunSpillQuery(Database* db, Session* sess, const MacroOptions& opts,
                   const SqlWorkloadCase& q,
                   std::vector<MacroBenchResult>* out) {
  const std::string id = "olap/" + q.stem;
  if (!MatchesFilter(id, opts.filter)) {
    return;
  }

  ExecSqlOrThrow(sess, "SET work_mem = '2MB'", "OLAP spill SET work_mem");

  std::vector<double> samples_ms;
  QueryResult last_qr;
  uint64_t pool_peak_bytes = 0;
  uint64_t spill_disk_bytes = 0;
  uint64_t spill_raw_bytes = 0;

  const bool completed = ExecuteTimedQueryBatch(
      db, sess, opts, q.sql, &samples_ms, &last_qr, &pool_peak_bytes,
      &spill_disk_bytes, &spill_raw_bytes);
  if (!completed || IsStopRequested()) {
    (void)sess->Execute("RESET work_mem");
    return;
  }

  MacroBenchResult res;
  res.id = id;
  res.suite = "olap";
  res.unit = "ms";
  res.primary_metric = "median";
  res.lower_is_better = true;
  ApplySummaryStats(ComputeStats(std::move(samples_ms)), &res);

  res.counters["row_count"] = static_cast<double>(last_qr.TotalRowCount());
  res.counters["error_count"] = 0.0;
  res.counters["spill_bytes"] = static_cast<double>(spill_disk_bytes);
  res.counters["spill_bytes_raw"] = static_cast<double>(spill_raw_bytes);
  res.counters["peak_mem_bytes"] = static_cast<double>(pool_peak_bytes);

  if (opts.explain && !IsStopRequested()) {
    const std::string ex_text = RunExplainCapture(sess, q.sql);
    if (!ex_text.empty()) {
      std::map<std::string, double> ex_counters;
      ParseExplainTelemetry(ex_text, &ex_counters, &res.explain_top_ops);
      for (const auto& [k, v] : ex_counters) {
        if (k == "spill_bytes") {
          // Prefer exact `SpillStatsSnapshot` delta when non-zero; fall back
          // to EXPLAIN telemetry otherwise.
          if (spill_disk_bytes == 0 && v > 0.0) {
            res.counters["spill_bytes"] = v;
          }
        } else if (k == "peak_mem_bytes") {
          res.counters["peak_mem_bytes"] =
              std::max(v, static_cast<double>(pool_peak_bytes));
        } else {
          res.counters[k] = v;
        }
      }
    }
  }

  ExecSqlOrThrow(sess, "RESET work_mem", "OLAP spill RESET work_mem");
  out->push_back(std::move(res));
}

bool AnyCaseMatchesFilter(const std::vector<SqlWorkloadCase>& cases,
                          const MacroOptions& opts) {
  for (const auto& q : cases) {
    if (q.category == QueryCategory::SPILL) {
      if (MatchesFilter("olap/" + q.stem, opts.filter)) {
        return true;
      }
    } else {
      if ((opts.storage == "row" || opts.storage == "both") &&
          MatchesFilter("olap/" + q.stem + "/row", opts.filter)) {
        return true;
      }
      if ((opts.storage == "columnar" || opts.storage == "both") &&
          MatchesFilter("olap/" + q.stem + "/columnar", opts.filter)) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

void RunOlapSuite(const MacroOptions& opts,
                  std::vector<MacroBenchResult>* out) {
  if (out == nullptr || IsStopRequested()) {
    return;
  }

  const std::vector<SqlWorkloadCase> cases = DiscoverAllSqlCases(opts.sql_dir);
  if (cases.empty()) {
    throw std::runtime_error(
        "No OLAP .sql workload files found under sql_dir: " + opts.sql_dir);
  }

  if (!AnyCaseMatchesFilter(cases, opts)) {
    return;
  }

  const OlapScaleSpec spec = GetOlapScaleSpec(opts.scale);
  std::unique_ptr<ScopedTempDir> owned_temp;
  const std::string suite_dir = ResolveSuiteDataDir(opts, "olap", &owned_temp);
  const std::string fingerprint =
      ComputeOlapSchemaFingerprint(opts.scale, spec);

  bool reused = false;
  if (opts.reuse_data && !opts.data_dir.empty()) {
    reused = CheckOrInitDataFingerprint(suite_dir, fingerprint);
  } else {
    std::error_code ec;
    fs::remove_all(suite_dir, ec);
    fs::create_directories(suite_dir, ec);
  }

  const DbConfig cfg = BuildBenchDbConfig(opts, suite_dir, /*sync_wal=*/false);
  auto db_res = Database::Open(cfg);
  if (!db_res.ok()) {
    throw std::runtime_error("Database::Open (OLAP) failed: " +
                             std::string(db_res.status().message()));
  }
  std::unique_ptr<Database> db = std::move(db_res).value();
  ScopedSignalCancelGuard sig_guard(db.get());

  if (!reused) {
    PopulateOlapDataset(db.get(), spec);
    if (IsStopRequested()) {
      return;
    }
    WriteDataFingerprint(suite_dir, fingerprint);
  }

  db->scheduler()->EnsureStarted();
  auto sess = db->CreateSession();

  for (const auto& q : cases) {
    if (IsStopRequested()) {
      return;
    }
    if (q.category == QueryCategory::SPILL) {
      RunSpillQuery(db.get(), sess.get(), opts, q, out);
    } else {
      RunDualStorageQuery(db.get(), sess.get(), opts, q, out);
    }
  }
}

}  // namespace rocksql
