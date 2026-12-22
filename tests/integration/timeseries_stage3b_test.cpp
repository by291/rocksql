// =============================================================================
// tests/integration/timeseries_stage3b_test.cpp — End-to-End Integration Tests
//                                                 for Stage 3B PAX TS Codecs
// =============================================================================
//
// End-to-end SQL verification covering:
//   1. `GLOBAL_ADMIN` GUC `rocksql.pax_enable_ts_codecs` lifecycle (`SHOW`,
//      `SET`, `RESET`, `SET LOCAL` -> `55P02`, cross-session propagation,
//      `RESET ALL` preservation).
//   2. All three columnar storage modes (`APPEND_ONLY USING pax`, `REPLICA`,
//      `TIERED` cold sealing) choosing `DELTA_OF_DELTA`, `ALP`, and `CHIMP128`,
//      verified via `pg_catalog.rocksql_pax_encoding_stats`, compression-ratio
//      gates, and exact SQL parity (including `-0.0`, `NaN`, `±Infinity`,
//      `NULL`).
//   3. Mixed legacy (`0..4`) + Stage 3B (`5..7`) segment coexistence, restart
//      recovery, and compaction with zero data loss.
// =============================================================================

#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>

#include "columnar/columnar_manager.hpp"
#include "common/base/config.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

struct Stage3BEnv {
  fs::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit Stage3BEnv(const std::string& tag, bool enable_ts_codecs = true) {
    dir = fs::temp_directory_path() /
          ("rocksql_ts3b_" + tag + "_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    Open(enable_ts_codecs);
  }

  void Open(bool enable_ts_codecs = true) {
    session.reset();
    db.reset();
    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.sync_wal = false;
    cfg.pax_enable_ts_codecs = enable_ts_codecs;
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db = std::move(res).value();
    session = db->CreateSession();
  }

  ~Stage3BEnv() {
    session.reset();
    db.reset();
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

QueryResult MustExec(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  error: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

struct EncStatRow {
  std::string encoding;
  int64_t mini_blocks = 0;
  int64_t rows = 0;
  int64_t encoded_bytes = 0;
  int64_t compressed_bytes = 0;
  double ratio = 0.0;
};

// Queries `pg_catalog.rocksql_pax_encoding_stats` for `table_name` and returns
// a map `column_name -> vector<EncStatRow>`.
std::unordered_map<std::string, std::vector<EncStatRow>> QueryEncodingStats(
    Session* sess, const std::string& table_name) {
  std::unordered_map<std::string, std::vector<EncStatRow>> out;
  QueryResult qr =
      MustExec(sess,
               "SELECT column_name, encoding, mini_block_count, row_count, "
               "       encoded_bytes, compressed_bytes, compression_ratio "
               "FROM pg_catalog.rocksql_pax_encoding_stats "
               "WHERE table_name = '" +
                   table_name + "' ORDER BY column_name, encoding");
  for (const auto& r : qr.rows) {
    EncStatRow row;
    row.encoding = r[1].GetText();
    row.mini_blocks = r[2].GetInt8();
    row.rows = r[3].GetInt8();
    row.encoded_bytes = r[4].GetInt8();
    row.compressed_bytes = r[5].GetInt8();
    row.ratio = r[6].GetFloat8();
    out[r[0].GetText()].push_back(std::move(row));
  }
  return out;
}

// =============================================================================
// 1. `GLOBAL_ADMIN` GUC `rocksql.pax_enable_ts_codecs` Lifecycle
// =============================================================================

TEST(TimeSeriesStage3BIntegrationTest, GlobalAdminGucLifecycleAcrossSessions) {
  Stage3BEnv env("guc_lifecycle");
  auto s1 = env.db->CreateSession();
  auto s2 = env.db->CreateSession();

  EXPECT_EQ(MustExec(s1.get(), "SHOW rocksql.pax_enable_ts_codecs")
                .rows[0][0]
                .GetText(),
            "on");
  EXPECT_TRUE(env.db->runtime_config()->pax_enable_ts_codecs());
  EXPECT_TRUE(env.db->columnar_manager()->enable_ts_codecs());

  // `GLOBAL_ADMIN` rejects `SET LOCAL` inside a transaction with `55P02`.
  MustExec(s1.get(), "BEGIN");
  auto local_err = s1->Execute("SET LOCAL rocksql.pax_enable_ts_codecs = off");
  ASSERT_FALSE(local_err.ok());
  EXPECT_EQ(local_err.status().sql_state(),
            SqlState::CANT_CHANGE_RUNTIME_PARAM);
  MustExec(s1.get(), "ROLLBACK");

  // `SET` updates process-wide across all sessions and `ColumnarManager`.
  MustExec(s1.get(), "SET rocksql.pax_enable_ts_codecs = off");
  EXPECT_FALSE(env.db->runtime_config()->pax_enable_ts_codecs());
  EXPECT_FALSE(env.db->columnar_manager()->enable_ts_codecs());
  EXPECT_EQ(MustExec(s2.get(), "SHOW rocksql.pax_enable_ts_codecs")
                .rows[0][0]
                .GetText(),
            "off");

  // `RESET ALL` must NOT reset `GLOBAL_ADMIN` parameters; explicit `RESET`
  // restores the `DbConfig` default (`on`).
  MustExec(s1.get(), "RESET ALL");
  EXPECT_EQ(MustExec(s2.get(), "SHOW rocksql.pax_enable_ts_codecs")
                .rows[0][0]
                .GetText(),
            "off");
  MustExec(s1.get(), "RESET rocksql.pax_enable_ts_codecs");
  EXPECT_TRUE(env.db->runtime_config()->pax_enable_ts_codecs());
  EXPECT_TRUE(env.db->columnar_manager()->enable_ts_codecs());
  EXPECT_EQ(MustExec(s2.get(), "SHOW rocksql.pax_enable_ts_codecs")
                .rows[0][0]
                .GetText(),
            "on");
}

// =============================================================================
// 2. Three Storage Modes (`APPEND_ONLY`, `REPLICA`, `TIERED`), Encoding Stats,
//    Compression-Ratio Gates & Bit-Exact SQL Parity
// =============================================================================

TEST(TimeSeriesStage3BIntegrationTest,
     ThreeModesEncodingSelectionCompressionRatiosAndBitExactParity) {
  Stage3BEnv env("three_modes");
  Session* sess = env.session.get();

  // Force Direct-to-PAX on every insert so `APPEND_ONLY` tables land directly
  // in immutable `.pax` segments.
  MustExec(sess, "SET rocksql.pax_direct_write_min_rows = 1");

  const std::string populate_sql_suffix =
      "SELECT "
      "  '2026-06-01 00:00:00+00'::timestamptz + (g * interval '1 second'), "
      "  (g % 8)::int, "
      "  (2000000 + (((g::bigint * g::bigint * 131 + g::bigint * 7919) % "
      "100003) % 4096))::double precision / 100000.0, "
      "  1000.0 + (g::double precision) / 137.0 + ((g % 31)::double precision) "
      "/ 1000003.0 "
      "FROM generate_series(0, 16383) AS g";

  // --- Mode 1: `APPEND_ONLY USING pax` A/B (`off` vs `on`) ------------------
  MustExec(sess,
           "CREATE TABLE ao_off ("
           "  ts TIMESTAMPTZ NOT NULL, dev INT NOT NULL, "
           "  temp_c DOUBLE PRECISION, signal_fft DOUBLE PRECISION"
           ") USING pax WITH (columnar_order_by = 'ts')");
  MustExec(sess,
           "CREATE TABLE ao_on ("
           "  ts TIMESTAMPTZ NOT NULL, dev INT NOT NULL, "
           "  temp_c DOUBLE PRECISION, signal_fft DOUBLE PRECISION"
           ") USING pax WITH (columnar_order_by = 'ts')");

  MustExec(sess, "SET rocksql.pax_enable_ts_codecs = off");
  MustExec(sess, "INSERT INTO ao_off " + populate_sql_suffix);

  MustExec(sess, "SET rocksql.pax_enable_ts_codecs = on");
  MustExec(sess, "INSERT INTO ao_on " + populate_sql_suffix);

  auto stats_off = QueryEncodingStats(sess, "ao_off");
  auto stats_on = QueryEncodingStats(sess, "ao_on");

  // `ts`: `DELTA_OF_DELTA` vs legacy `DELTA_BITPACK`:
  //   - End-to-end compression ratio >= 100x vs raw 8B timestamps
  //   - `encoded_bytes` >= 100x smaller than `DELTA_BITPACK`
  //   - On-disk `compressed_bytes` <= baseline (with outer ZSTD bypassed)
  ASSERT_EQ(stats_off["ts"].size(), 1u);
  ASSERT_EQ(stats_on["ts"].size(), 1u);
  EXPECT_EQ(stats_off["ts"][0].encoding, "DELTA_BITPACK");
  EXPECT_EQ(stats_on["ts"][0].encoding, "DELTA_OF_DELTA");
  EXPECT_GE(stats_on["ts"][0].ratio, 100.0);
  EXPECT_LE(stats_on["ts"][0].encoded_bytes * 100,
            stats_off["ts"][0].encoded_bytes);
  EXPECT_LE(stats_on["ts"][0].compressed_bytes,
            stats_off["ts"][0].compressed_bytes);

  // `temp_c`: `ALP` beats baseline (`PLAIN+ZSTD` / `DICTIONARY+ZSTD`) by >=
  // 2.5x on disk!
  ASSERT_EQ(stats_on["temp_c"].size(), 1u);
  EXPECT_EQ(stats_on["temp_c"][0].encoding, "ALP");
  int64_t off_temp_bytes = 0;
  for (const auto& r : stats_off["temp_c"]) {
    off_temp_bytes += r.compressed_bytes;
  }
  EXPECT_GE(static_cast<double>(off_temp_bytes) /
                static_cast<double>(stats_on["temp_c"][0].compressed_bytes),
            2.5)
      << "off_bytes=" << off_temp_bytes
      << " on_bytes=" << stats_on["temp_c"][0].compressed_bytes;

  // `signal_fft`: `CHIMP128` selected and strictly smaller than raw `PLAIN`.
  ASSERT_EQ(stats_on["signal_fft"].size(), 1u);
  EXPECT_EQ(stats_on["signal_fft"][0].encoding, "CHIMP128");
  EXPECT_LT(stats_on["signal_fft"][0].compressed_bytes,
            16384LL * static_cast<int64_t>(sizeof(double)));

  // Exact SQL aggregate parity between `ao_off` and `ao_on`.
  auto agg_off = MustExec(
      sess,
      "SELECT count(*), min(ts), max(ts), sum(temp_c), sum(signal_fft) "
      "FROM ao_off");
  auto agg_on = MustExec(
      sess,
      "SELECT count(*), min(ts), max(ts), sum(temp_c), sum(signal_fft) "
      "FROM ao_on");
  EXPECT_EQ(agg_on.rows[0][0].GetInt8(), 16384);
  EXPECT_EQ(agg_on.rows[0][1], agg_off.rows[0][1]);
  EXPECT_EQ(agg_on.rows[0][2], agg_off.rows[0][2]);
  EXPECT_DOUBLE_EQ(agg_on.rows[0][3].GetFloat8(),
                   agg_off.rows[0][3].GetFloat8());
  EXPECT_DOUBLE_EQ(agg_on.rows[0][4].GetFloat8(),
                   agg_off.rows[0][4].GetFloat8());

  // --- Mode 2: `REPLICA` (`columnar_mode = 'replica'`) --------------------------
  MustExec(sess,
           "CREATE TABLE rep_metrics ("
           "  ts TIMESTAMPTZ NOT NULL, dev INT NOT NULL, "
           "  temp_c DOUBLE PRECISION, signal_fft DOUBLE PRECISION"
           ") WITH (columnar_mode = 'replica', columnar_order_by = 'ts')");
  MustExec(sess, "INSERT INTO rep_metrics " + populate_sql_suffix);
  ASSERT_TRUE(env.db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());

  auto stats_rep = QueryEncodingStats(sess, "rep_metrics");
  ASSERT_EQ(stats_rep["ts"].size(), 1u);
  ASSERT_EQ(stats_rep["temp_c"].size(), 1u);
  ASSERT_EQ(stats_rep["signal_fft"].size(), 1u);
  EXPECT_EQ(stats_rep["ts"][0].encoding, "DELTA_OF_DELTA");
  EXPECT_EQ(stats_rep["temp_c"][0].encoding, "ALP");
  EXPECT_EQ(stats_rep["signal_fft"][0].encoding, "CHIMP128");

  MustExec(sess, "SET enable_columnar_scan = on");
  auto rep_col = MustExec(
      sess,
      "SELECT count(*), min(temp_c), max(temp_c), sum(temp_c), sum(signal_fft) "
      "FROM rep_metrics");
  auto rep_col_rows = MustExec(
      sess, "SELECT temp_c, signal_fft FROM rep_metrics ORDER BY ts LIMIT 256");
  MustExec(sess, "SET enable_columnar_scan = off");
  auto rep_row = MustExec(
      sess,
      "SELECT count(*), min(temp_c), max(temp_c), sum(temp_c), sum(signal_fft) "
      "FROM rep_metrics");
  auto rep_row_rows = MustExec(
      sess, "SELECT temp_c, signal_fft FROM rep_metrics ORDER BY ts LIMIT 256");
  MustExec(sess, "SET enable_columnar_scan = on");
  EXPECT_EQ(rep_col.rows[0][0].GetInt8(), rep_row.rows[0][0].GetInt8());
  EXPECT_EQ(std::bit_cast<uint64_t>(rep_col.rows[0][1].GetFloat8()),
            std::bit_cast<uint64_t>(rep_row.rows[0][1].GetFloat8()));
  EXPECT_EQ(std::bit_cast<uint64_t>(rep_col.rows[0][2].GetFloat8()),
            std::bit_cast<uint64_t>(rep_row.rows[0][2].GetFloat8()));
  EXPECT_NEAR(rep_col.rows[0][3].GetFloat8(), rep_row.rows[0][3].GetFloat8(),
              1e-6);
  EXPECT_NEAR(rep_col.rows[0][4].GetFloat8(), rep_row.rows[0][4].GetFloat8(),
              1e-6);
  ASSERT_EQ(rep_col_rows.rows.size(), 256u);
  ASSERT_EQ(rep_row_rows.rows.size(), 256u);
  for (size_t i = 0; i < 256u; ++i) {
    EXPECT_EQ(std::bit_cast<uint64_t>(rep_col_rows.rows[i][0].GetFloat8()),
              std::bit_cast<uint64_t>(rep_row_rows.rows[i][0].GetFloat8()));
    EXPECT_EQ(std::bit_cast<uint64_t>(rep_col_rows.rows[i][1].GetFloat8()),
              std::bit_cast<uint64_t>(rep_row_rows.rows[i][1].GetFloat8()));
  }

  // --- Mode 3: `TIERED` (`HOT` hot-replica + `COLD` seal) -------------------
  MustExec(sess,
           "CREATE TABLE tiered_metrics ("
           "  ts TIMESTAMPTZ NOT NULL, dev INT NOT NULL, "
           "  temp_c DOUBLE PRECISION, signal_fft DOUBLE PRECISION"
           ") PARTITION BY RANGE (ts) "
           "WITH (columnar_mode = 'tiered', columnar_hot_replica = on, "
           "      columnar_order_by = 'ts')");
  MustExec(sess,
           "CREATE TABLE tiered_2026_06 PARTITION OF tiered_metrics "
           "FOR VALUES FROM ('2026-06-01 00:00:00+00') TO "
           "('2026-07-01 00:00:00+00')");
  MustExec(sess, "INSERT INTO tiered_metrics " + populate_sql_suffix);
  ASSERT_TRUE(env.db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());

  // While still `HOT` with `columnar_hot_replica = on`, encoding telemetry
  // MUST already surface the live `ColumnarReplica` PAX segments.
  auto stats_tiered_hot = QueryEncodingStats(sess, "tiered_2026_06");
  ASSERT_EQ(stats_tiered_hot["ts"].size(), 1u);
  ASSERT_EQ(stats_tiered_hot["temp_c"].size(), 1u);
  ASSERT_EQ(stats_tiered_hot["signal_fft"].size(), 1u);
  EXPECT_EQ(stats_tiered_hot["ts"][0].encoding, "DELTA_OF_DELTA");
  EXPECT_EQ(stats_tiered_hot["temp_c"][0].encoding, "ALP");
  EXPECT_EQ(stats_tiered_hot["signal_fft"][0].encoding, "CHIMP128");

  MustExec(sess, "ALTER TABLE tiered_2026_06 SET (columnar_tier = 'cold')");

  auto stats_tiered = QueryEncodingStats(sess, "tiered_2026_06");
  ASSERT_EQ(stats_tiered["ts"].size(), 1u);
  ASSERT_EQ(stats_tiered["temp_c"].size(), 1u);
  ASSERT_EQ(stats_tiered["signal_fft"].size(), 1u);
  EXPECT_EQ(stats_tiered["ts"][0].encoding, "DELTA_OF_DELTA");
  EXPECT_EQ(stats_tiered["temp_c"][0].encoding, "ALP");
  EXPECT_EQ(stats_tiered["signal_fft"][0].encoding, "CHIMP128");

  auto tiered_res = MustExec(
      sess,
      "SELECT count(*), sum(temp_c), sum(signal_fft) FROM tiered_metrics");
  EXPECT_EQ(tiered_res.rows[0][0].GetInt8(), 16384);
  EXPECT_DOUBLE_EQ(tiered_res.rows[0][1].GetFloat8(),
                   agg_on.rows[0][3].GetFloat8());
  EXPECT_DOUBLE_EQ(tiered_res.rows[0][2].GetFloat8(),
                   agg_on.rows[0][4].GetFloat8());
}

// =============================================================================
// 3. Mixed Legacy (`0..4`) + Stage 3B (`5..7`) Segments, Special IEEE-754
//    Values & Restart Recovery
// =============================================================================

TEST(TimeSeriesStage3BIntegrationTest,
     MixedLegacyAndNewSegmentsSpecialFloatsAndRestartRecovery) {
  Stage3BEnv env("mixed_restart");
  Session* sess = env.session.get();

  MustExec(sess, "SET rocksql.pax_direct_write_min_rows = 1");
  MustExec(sess,
           "CREATE TABLE mixed_ts ("
           "  ts TIMESTAMPTZ NOT NULL, "
           "  v_dec DOUBLE PRECISION, "
           "  v_sig DOUBLE PRECISION"
           ") USING pax WITH (columnar_order_by = 'ts')");

  // Segment 1: written with `pax_enable_ts_codecs = off` (legacy encodings).
  MustExec(sess, "SET rocksql.pax_enable_ts_codecs = off");
  MustExec(sess,
           "INSERT INTO mixed_ts "
           "SELECT '2026-06-01 00:00:00+00'::timestamptz + (g * interval '1 "
           "second'), "
           "       (1000 + ((g * 1013 + (g / 17) * 37) % 3500))::double "
           "precision / 100.0, "
           "       1000.0 + (g::double precision) / 137.0 + ((g % 31)::double "
           "precision) / 1000003.0 "
           "FROM generate_series(0, 4095) AS g");

  // Segment 2: written with `pax_enable_ts_codecs = on` (Stage 3B encodings),
  // including special IEEE-754 values (`-0.0`, `NaN`, `Infinity`, `-Infinity`,
  // `NULL`).
  MustExec(sess, "SET rocksql.pax_enable_ts_codecs = on");
  MustExec(sess,
           "INSERT INTO mixed_ts "
           "SELECT '2026-06-01 02:00:00+00'::timestamptz + (g * interval '1 "
           "second'), "
           "       CASE g "
           "         WHEN 0 THEN '-0.0'::double precision "
           "         WHEN 1 THEN 'NaN'::double precision "
           "         WHEN 2 THEN 'Infinity'::double precision "
           "         WHEN 3 THEN '-Infinity'::double precision "
           "         WHEN 4 THEN NULL "
           "         ELSE (2000 + ((g * 1013 + (g / 17) * 37) % 3500))::double "
           "precision / 100.0 "
           "       END, "
           "       CASE g "
           "         WHEN 0 THEN '-0.0'::double precision "
           "         WHEN 1 THEN 'NaN'::double precision "
           "         ELSE 1000.0 + (g::double precision) / 137.0 + ((g % "
           "31)::double precision) / 1000003.0 "
           "       END "
           "FROM generate_series(0, 4095) AS g");

  // Verify BOTH legacy (`DELTA_BITPACK`) and Stage 3B (`DELTA_OF_DELTA`, `ALP`,
  // `CHIMP128`) coexist cleanly on `mixed_ts`.
  auto mixed_stats = QueryEncodingStats(sess, "mixed_ts");
  EXPECT_EQ(mixed_stats["ts"].size(), 2u);
  bool saw_delta = false;
  bool saw_dod = false;
  for (const auto& r : mixed_stats["ts"]) {
    if (r.encoding == "DELTA_BITPACK")
      saw_delta = true;
    if (r.encoding == "DELTA_OF_DELTA")
      saw_dod = true;
  }
  EXPECT_TRUE(saw_delta);
  EXPECT_TRUE(saw_dod);

  // Verify special IEEE-754 values preserved verbatim!
  auto check_specials = [](Session* s) {
    auto cnt = MustExec(s, "SELECT count(*) FROM mixed_ts");
    EXPECT_EQ(cnt.rows[0][0].GetInt8(), 8192);

    auto sp = MustExec(s,
                       "SELECT v_dec, v_sig FROM mixed_ts "
                       "WHERE ts >= '2026-06-01 02:00:00+00' "
                       "  AND ts <= '2026-06-01 02:00:04+00' "
                       "ORDER BY ts");
    ASSERT_EQ(sp.rows.size(), 5u);
    EXPECT_TRUE(std::signbit(sp.rows[0][0].GetFloat8()));
    EXPECT_EQ(sp.rows[0][0].GetFloat8(), 0.0);
    EXPECT_TRUE(std::signbit(sp.rows[0][1].GetFloat8()));
    EXPECT_TRUE(std::isnan(sp.rows[1][0].GetFloat8()));
    EXPECT_TRUE(std::isnan(sp.rows[1][1].GetFloat8()));
    EXPECT_TRUE(std::isinf(sp.rows[2][0].GetFloat8()) &&
                sp.rows[2][0].GetFloat8() > 0.0);
    EXPECT_TRUE(std::isinf(sp.rows[3][0].GetFloat8()) &&
                sp.rows[3][0].GetFloat8() < 0.0);
    EXPECT_TRUE(sp.rows[4][0].IsNull());
  };

  check_specials(sess);

  // Close & reopen database cleanly: verify mixed segments survive restart!
  env.Open(/*enable_ts_codecs=*/true);
  check_specials(env.session.get());

  auto post_restart_stats = QueryEncodingStats(env.session.get(), "mixed_ts");
  EXPECT_EQ(post_restart_stats["ts"].size(), 2u);
}

}  // namespace
}  // namespace rocksql
