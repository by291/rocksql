// =============================================================================
// tests/unit/logging_core_test.cpp — Logging Core & Subsystem Error Diagnostics
// =============================================================================
//
// Exercises:
//   - `ParseLogLevel`, `FormatSqlForLog`, and rotating-file `InitLogging`.
//   - Live structured log emission and NDJSON validation across engine ops.
//   - Structured Logging v2 core: component filtering, text/JSON escaping,
//     `ScopedLogContext` (incl. scheduler propagation), rate limiting, and
//     dual-track async JSON pipeline emergency flush & shutdown.
//   - Milestone 2 diagnostics: `SqlStateLogLevel`, RocksDB tee logger &
//     event listener, WAL fail-stop poisoning, uncaught scheduler exceptions,
//     elastic cache rollback, and corrupt columnar PAX rebuild logging.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/obs/logging.hpp"
#include "common/types/jsonb_utils.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "tests/unit/logging_cli_test_helpers.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;
using namespace logging_cli_test;

// -----------------------------------------------------------------------------
// Logging Utilities & Initialization
// -----------------------------------------------------------------------------

TEST(LoggingTest, ParsesLogLevelsCaseInsensitively) {
  EXPECT_EQ(ParseLogLevel("TRACE").value(), LogLevel::TRACE);
  EXPECT_EQ(ParseLogLevel("debug").value(), LogLevel::DEBUG);
  EXPECT_EQ(ParseLogLevel("Info").value(), LogLevel::INFO);
  EXPECT_EQ(ParseLogLevel("WARN").value(), LogLevel::WARN);
  EXPECT_EQ(ParseLogLevel("warning").value(), LogLevel::WARN);
  EXPECT_EQ(ParseLogLevel("ERROR").value(), LogLevel::ERROR);
  EXPECT_EQ(ParseLogLevel("err").value(), LogLevel::ERROR);
  EXPECT_EQ(ParseLogLevel("OFF").value(), LogLevel::OFF);

  auto bad = ParseLogLevel("verbose");
  EXPECT_FALSE(bad.ok());
  EXPECT_EQ(bad.status().sql_state(), SqlState::INVALID_TEXT_REPRESENTATION);
}

TEST(LoggingTest, FormatSqlForLogCollapsesNewlinesAndTruncatesUtf8Safely) {
  EXPECT_EQ(FormatSqlForLog("  SELECT   1,\n\t2\r\nFROM   t  "),
            "SELECT 1, 2 FROM t");

  // Exact `max_len` followed only by trailing whitespace must NOT truncate.
  EXPECT_EQ(FormatSqlForLog("SELECT 123   \r\n", 10), "SELECT 123");

  // ASCII truncation appends "...".
  EXPECT_EQ(FormatSqlForLog("SELECT 1234567890", 10), "SELECT 123...");

  // UTF-8 Chinese characters (3 bytes each) must never be split mid-codepoint.
  const std::string utf8_sql = "SELECT '你好世界测试'";
  // "SELECT '" is 8 bytes; "你" is bytes 8..10; cutting at 10 bytes must drop
  // the incomplete "你" leading/continuation bytes cleanly.
  const std::string truncated = FormatSqlForLog(utf8_sql, 10);
  EXPECT_EQ(truncated, "SELECT '...");
}

TEST(LoggingTest, InitLoggingWritesRotatingFileAndHandlesBadPathsCleanly) {
  ScopedLoggingReset reset_guard;
  ScopedTempDir tmp("log_file");

  // Unwritable path (file under a regular file -> ENOTDIR) must return a Status
  // error without letting `spdlog::spdlog_ex` escape.
  const fs::path blocking_file = tmp.path() / "not_a_dir";
  {
    std::ofstream ofs(blocking_file);
    ofs << "blocker";
  }

  LogConfig bad_cfg;
  bad_cfg.level = "info";
  bad_cfg.file_path = (blocking_file / "rocksql.log").string();
  const Status bad_st = InitLogging(bad_cfg);
  EXPECT_FALSE(bad_st.ok());
  EXPECT_EQ(bad_st.sql_state(), SqlState::INTERNAL_ERROR);

  // Valid file path writes WARN messages immediately via flush_on(warn).
  LogConfig good_cfg;
  good_cfg.level = "info";
  good_cfg.file_path = (tmp.path() / "rocksql.log").string();
  ASSERT_TRUE(InitLogging(good_cfg).ok());

  RSQL_LOG(OPS, WARN, "p0_rotating_sink_probe", KV("key", 42));
  FlushLogging();

  std::ifstream ifs(good_cfg.file_path);
  std::ostringstream contents;
  contents << ifs.rdbuf();
  EXPECT_NE(contents.str().find("[ops] p0_rotating_sink_probe key=42"),
            std::string::npos);
}

// -----------------------------------------------------------------------------
// Live Engine Observability Events
// -----------------------------------------------------------------------------

TEST(LoggingTest, EmitsStructuredDatabaseDdlSlowQueryAndConflictLogs) {
  ScopedLogCapture capture(LogLevel::DEBUG, LogFormat::TEXT);
  ScopedTempDir tmp("engine_logs");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.slow_query_ms =
      1;  // 1 ms threshold to exercise slow_query deterministically.

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto s1 = db->CreateSession(/*conn_id=*/42);
  auto s2 = db->CreateSession(/*conn_id=*/43);

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE items (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO items VALUES (1, 10), (2, 20)").ok());
  ASSERT_TRUE(s1->Execute("ANALYZE items").ok());
  ASSERT_TRUE(s1->Execute("VACUUM").ok());

  // Syntax error (`42601`) must log at DEBUG, NOT WARN.
  auto bad_sql = s1->Execute("SELEC broken");
  EXPECT_FALSE(bad_sql.ok());
  EXPECT_EQ(bad_sql.status().sql_state(), SqlState::SYNTAX_ERROR);

  // Trigger a deterministic MVCC write-write conflict (`40001`), which MUST
  // log at WARN. Under pessimistic row locking, `s1` commits first (releasing
  // the row lock on id=1), and `s2`'s subsequent REPEATABLE READ UPDATE fails
  // immediately with `40001`.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  ASSERT_TRUE(s1->Execute("UPDATE items SET v = 11 WHERE id = 1").ok());
  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  auto conflict = s2->Execute("UPDATE items SET v = 12 WHERE id = 1");
  EXPECT_FALSE(conflict.ok());
  EXPECT_EQ(conflict.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  ASSERT_TRUE(s2->Execute("ROLLBACK").ok());

  // Exercise Extended Query protocol logging (success + 08P01 bind error).
  ASSERT_TRUE(
      s1->Parse("st1", "SELECT id, v FROM items WHERE id = $1", {23}).ok());
  const Status bad_bind = s1->BindText("p_bad", "st1", {});
  EXPECT_FALSE(bad_bind.ok());
  EXPECT_EQ(bad_bind.sql_state(), SqlState::PROTOCOL_VIOLATION);

  ASSERT_TRUE(s1->BindText("p1", "st1", {std::string("1")}).ok());
  auto portal_res = s1->ExecutePortal("p1", 0);
  ASSERT_TRUE(portal_res.ok()) << portal_res.status().message();

  // Exercise slow-query warning with a small 3-way cross-join (~576k rows)
  // that reliably exceeds 1 ms even under optimized (-O2/RelWithDebInfo) builds
  // while still completing well under 100 ms in Debug builds.
  ASSERT_TRUE(s1->Execute("CREATE TABLE nums (n INT PRIMARY KEY)").ok());
  {
    std::string insert_sql = "INSERT INTO nums VALUES ";
    for (int i = 1; i <= 120; ++i) {
      if (i > 1)
        insert_sql += ", ";
      insert_sql += "(" + std::to_string(i) + ")";
    }
    ASSERT_TRUE(s1->Execute(insert_sql).ok());
  }
  ASSERT_TRUE(s1->Execute("SELECT COUNT(*) FROM nums a CROSS JOIN nums b "
                          "CROSS JOIN (SELECT n FROM nums WHERE n <= 40) c")
                  .ok());

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[info] [ops] database_opened"), std::string::npos);
  EXPECT_NE(logs.find("work_mem_bytes=4194304"), std::string::npos);
  EXPECT_NE(logs.find("[info] [audit]"), std::string::npos);
  EXPECT_NE(logs.find("ddl_create_table conn_id=42"), std::string::npos);
  EXPECT_NE(logs.find("analyze_complete conn_id=42"), std::string::npos);
  EXPECT_NE(logs.find("mvcc_gc trigger=\"vacuum\""), std::string::npos);
  EXPECT_NE(logs.find("query_complete protocol=\"simple\" conn_id=42"),
            std::string::npos);
  EXPECT_NE(logs.find("query_complete protocol=\"extended\" conn_id=42"),
            std::string::npos);
  EXPECT_NE(logs.find("query_error protocol=\"simple\" conn_id=42"),
            std::string::npos);
  EXPECT_NE(logs.find("sqlstate=\"42601\""), std::string::npos);
  EXPECT_NE(logs.find("[warn] [sql]"), std::string::npos);
  EXPECT_NE(logs.find("query_error protocol=\"simple\" conn_id=43"),
            std::string::npos);
  EXPECT_NE(logs.find("sqlstate=\"40001\""), std::string::npos);
  EXPECT_NE(logs.find("query_error protocol=\"extended_bind\" conn_id=42"),
            std::string::npos);
  EXPECT_NE(logs.find("sqlstate=\"08P01\""), std::string::npos);
  EXPECT_NE(logs.find("slow_query protocol=\"simple\" conn_id=42"),
            std::string::npos);
}

TEST(LoggingTest, EmitsValidNdjsonAcrossLiveEngineLifecycle) {
  ScopedLogCapture capture(LogLevel::DEBUG, LogFormat::JSON);
  ScopedTempDir tmp("engine_json_logs");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.slow_query_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto s1 = db->CreateSession(/*conn_id=*/99);
  ASSERT_TRUE(
      s1->Execute("CREATE TABLE t (id INT PRIMARY KEY, note TEXT)").ok());
  ASSERT_TRUE(
      s1->Execute("INSERT INTO t VALUES (1, 'hello \"quoted\"\nworld')").ok());
  ASSERT_TRUE(s1->Execute("ANALYZE t").ok());
  ASSERT_TRUE(s1->Execute("VACUUM").ok());

  const std::vector<std::string> lines = capture.Lines();
  ASSERT_FALSE(lines.empty());

  bool saw_db_open = false;
  bool saw_ddl = false;
  bool saw_analyze = false;
  bool saw_gc = false;

  for (const std::string& line : lines) {
    auto bin_res = jsonb::ParseTextToBinary(line);
    ASSERT_TRUE(bin_res.ok())
        << "invalid NDJSON emitted by live engine: " << line
        << " err: " << bin_res.status().message();
    const std::string& bin = bin_res.value();

    ASSERT_TRUE(jsonb::BinaryGetField(bin, "ts").has_value());
    ASSERT_TRUE(jsonb::BinaryGetField(bin, "level").has_value());
    ASSERT_TRUE(jsonb::BinaryGetField(bin, "tid").has_value());
    ASSERT_TRUE(jsonb::BinaryGetField(bin, "comp").has_value());
    auto ev_field = jsonb::BinaryGetField(bin, "event");
    ASSERT_TRUE(ev_field.has_value());

    const std::string ev = jsonb::FormatBinaryToText(*ev_field);
    if (ev == "\"database_opened\"")
      saw_db_open = true;
    if (ev == "\"ddl_create_table\"")
      saw_ddl = true;
    if (ev == "\"analyze_complete\"")
      saw_analyze = true;
    if (ev == "\"mvcc_gc\"")
      saw_gc = true;
  }

  EXPECT_TRUE(saw_db_open);
  EXPECT_TRUE(saw_ddl);
  EXPECT_TRUE(saw_analyze);
  EXPECT_TRUE(saw_gc);
}

// -----------------------------------------------------------------------------
// Structured Logging v2 Core Tests
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, ParsesLogCompFormatAndComponentOverrides) {
  EXPECT_EQ(ParseLogLevel("CRITICAL").value(), LogLevel::CRITICAL);
  EXPECT_EQ(ParseLogLevel("crit").value(), LogLevel::CRITICAL);

  EXPECT_EQ(ParseLogComp("OPS").value(), LogComp::OPS);
  EXPECT_EQ(ParseLogComp("audit").value(), LogComp::AUDIT);
  EXPECT_EQ(ParseLogComp("sql").value(), LogComp::SQL);
  EXPECT_EQ(ParseLogComp("storage").value(), LogComp::STORAGE);
  EXPECT_EQ(ParseLogComp("txn").value(), LogComp::TXN);
  EXPECT_EQ(ParseLogComp("columnar").value(), LogComp::COLUMNAR);
  EXPECT_EQ(ParseLogComp("governance").value(), LogComp::GOVERNANCE);
  EXPECT_EQ(ParseLogComp("exec").value(), LogComp::EXEC);
  EXPECT_EQ(ParseLogComp("optimizer").value(), LogComp::OPTIMIZER);
  EXPECT_FALSE(ParseLogComp("unknown_comp").ok());

  EXPECT_EQ(ParseLogFormat("TEXT").value(), LogFormat::TEXT);
  EXPECT_EQ(ParseLogFormat(" json ").value(), LogFormat::JSON);
  EXPECT_FALSE(ParseLogFormat("yaml").ok());

  // Empty spec yields empty override list cleanly.
  auto empty_res = ParseComponentLogLevels("   ");
  ASSERT_TRUE(empty_res.ok());
  EXPECT_TRUE(empty_res.value().empty());

  // Valid mixed overrides including `default` / `inherit` clear tokens.
  auto valid_res = ParseComponentLogLevels(
      "columnar=debug, TXN = trace , ops=default, sql=inherit");
  ASSERT_TRUE(valid_res.ok()) << valid_res.status().message();
  ASSERT_EQ(valid_res.value().size(), 4u);
  EXPECT_EQ(valid_res.value()[0].comp, LogComp::COLUMNAR);
  EXPECT_EQ(valid_res.value()[0].level, LogLevel::DEBUG);
  EXPECT_EQ(valid_res.value()[1].comp, LogComp::TXN);
  EXPECT_EQ(valid_res.value()[1].level, LogLevel::TRACE);
  EXPECT_EQ(valid_res.value()[2].comp, LogComp::OPS);
  EXPECT_FALSE(valid_res.value()[2].level.has_value());
  EXPECT_EQ(valid_res.value()[3].comp, LogComp::SQL);
  EXPECT_FALSE(valid_res.value()[3].level.has_value());

  // Malformed specs fail with SQLSTATE 22023.
  for (std::string_view bad :
       {"columnar", "=debug", "columnar=", "bad=debug", "columnar=verbose",
        "columnar=debug,", ",columnar=debug"}) {
    auto res = ParseComponentLogLevels(bad);
    EXPECT_FALSE(res.ok()) << "expected failure for: " << bad;
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }
}

TEST(LoggingV2Test, ComponentLevelFilteringInheritanceAndLazyEvaluation) {
  ScopedLogCapture cap(LogLevel::INFO, LogFormat::TEXT,
                       "columnar=debug,txn=warn");

  EXPECT_EQ(GetGlobalLogLevel(), LogLevel::INFO);
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::OPS), LogLevel::INFO);
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::COLUMNAR), LogLevel::DEBUG);
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::TXN), LogLevel::WARN);

  // Disabled call sites must NOT evaluate argument expressions.
  int evaluated = 0;
  auto side_effect = [&]() -> int {
    ++evaluated;
    return 7;
  };
  RSQL_LOG(OPS, DEBUG, "filtered_ops_debug", KV("v", side_effect()));
  RSQL_LOG(TXN, INFO, "filtered_txn_info", KV("v", side_effect()));
  EXPECT_EQ(evaluated, 0);

  // Overridden component emits DEBUG even though global is INFO.
  RSQL_LOG(COLUMNAR, DEBUG, "columnar_debug_hit", KV("v", side_effect()));
  EXPECT_EQ(evaluated, 1);

  // Changing global level updates inheriting components without clobbering
  // explicit per-component overrides.
  SetGlobalLogLevel(LogLevel::WARN);
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::OPS), LogLevel::WARN);
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::COLUMNAR), LogLevel::DEBUG);

  ResetComponentLogLevel(LogComp::COLUMNAR);
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::COLUMNAR), LogLevel::WARN);

  const std::vector<std::string> lines = cap.Lines();
  ASSERT_EQ(lines.size(), 1u);
  EXPECT_EQ(lines[0], "[debug] [columnar] columnar_debug_hit v=7");
}

TEST(LoggingV2Test, StructuredTextAndJsonSerializationEscapesAndValidatesJson) {
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  const double inf_val = std::numeric_limits<double>::infinity();
  const double neg_inf_val = -std::numeric_limits<double>::infinity();
  const std::optional<int> opt_present = 99;
  const std::optional<int> opt_empty = std::nullopt;
  const char* null_cstr = nullptr;
  const std::string tricky = "line1\n\t\"quoted\"\\slash";

  // 1. Verify logfmt TEXT serialization.
  {
    ScopedLogCapture cap(LogLevel::DEBUG, LogFormat::TEXT);
    RSQL_LOG(STORAGE, WARN, "codec_probe", KV("flag", true), KV("neg", -42),
             KV("ch", 'P'), KV("ms", LogFixed2{12.345}), KV("nan_v", nan_val),
             KV("inf_v", inf_val), KV("ninf_v", neg_inf_val),
             KV("opt_ok", opt_present), KV("opt_nil", opt_empty),
             KV("nil_str", null_cstr),
             KV("sqlstate", SqlState::SERIALIZATION_FAILURE), KV("msg", tricky),
             KV("sql", LogSql{"SELECT '你好世界测试'", 10}));

    const std::vector<std::string> lines = cap.Lines();
    ASSERT_EQ(lines.size(), 1u);
    const std::string& line = lines[0];
    EXPECT_EQ(line.find('\n'), std::string::npos);
    EXPECT_NE(line.find("[warn] [storage] codec_probe"), std::string::npos);
    EXPECT_NE(line.find("flag=true"), std::string::npos);
    EXPECT_NE(line.find("neg=-42"), std::string::npos);
    EXPECT_NE(line.find("ch=\"P\""), std::string::npos);
    EXPECT_NE(line.find("ms=12.35"), std::string::npos);
    EXPECT_NE(line.find("nan_v=nan"), std::string::npos);
    EXPECT_NE(line.find("inf_v=inf"), std::string::npos);
    EXPECT_NE(line.find("ninf_v=-inf"), std::string::npos);
    EXPECT_NE(line.find("opt_ok=99"), std::string::npos);
    EXPECT_NE(line.find("opt_nil=null"), std::string::npos);
    EXPECT_NE(line.find("nil_str=\"\""), std::string::npos);
    EXPECT_NE(line.find("sqlstate=\"40001\""), std::string::npos);
    EXPECT_NE(line.find("msg=\"line1 \\\"quoted\\\"\\\\slash\""),
              std::string::npos);
    EXPECT_NE(line.find("sql=\"SELECT '...\""), std::string::npos);
  }

  // 2. Verify flat RFC 8259 NDJSON serialization via `simdjson`-backed JSONB.
  {
    ScopedLogCapture cap(LogLevel::DEBUG, LogFormat::JSON);
    RSQL_LOG(TXN, ERROR, "json_probe", KV("ok", false), KV("count", 123u),
             KV("ms", LogFixed2{3.5}), KV("nan_v", nan_val),
             KV("inf_v", inf_val), KV("ninf_v", neg_inf_val),
             KV("opt_nil", opt_empty), KV("msg", tricky),
             KV("sql", LogSql{"SELECT \"a\"\nFROM t"}));

    const std::vector<std::string> lines = cap.Lines();
    ASSERT_EQ(lines.size(), 1u);
    const std::string& json_line = lines[0];
    EXPECT_EQ(json_line.find('\n'), std::string::npos);

    auto bin_res = jsonb::ParseTextToBinary(json_line);
    ASSERT_TRUE(bin_res.ok()) << "invalid JSON line: " << json_line
                              << " err: " << bin_res.status().message();
    const std::string& bin = bin_res.value();

    auto get_text = [&](std::string_view key) -> std::string {
      auto field = jsonb::BinaryGetField(bin, key);
      EXPECT_TRUE(field.has_value()) << "missing JSON key: " << key;
      return field.has_value() ? jsonb::FormatBinaryToText(*field) : "";
    };

    EXPECT_EQ(get_text("level"), "\"error\"");
    EXPECT_EQ(get_text("comp"), "\"txn\"");
    EXPECT_EQ(get_text("event"), "\"json_probe\"");
    EXPECT_EQ(get_text("ok"), "false");
    EXPECT_EQ(get_text("count"), "123");
    EXPECT_EQ(get_text("ms"), "3.50");
    EXPECT_EQ(get_text("nan_v"), "\"NaN\"");
    EXPECT_EQ(get_text("inf_v"), "\"Infinity\"");
    EXPECT_EQ(get_text("ninf_v"), "\"-Infinity\"");
    EXPECT_EQ(get_text("opt_nil"), "null");
    EXPECT_EQ(get_text("msg"), "\"line1 \\\"quoted\\\"\\\\slash\"");
    EXPECT_EQ(get_text("sql"), "\"SELECT \\\"a\\\" FROM t\"");
    EXPECT_TRUE(jsonb::BinaryGetField(bin, "ts").has_value());
    EXPECT_TRUE(jsonb::BinaryGetField(bin, "tid").has_value());
  }
}

TEST(LoggingV2Test, ScopedLogContextAttachesAndDeduplicatesKeys) {
  ScopedLogCapture cap(LogLevel::DEBUG, LogFormat::JSON);

  {
    const uint64_t qid = NextQueryId();
    EXPECT_GT(qid, 0u);

    ScopedLogContext outer(LogContext{
        .conn_id = 1001,
        .txn_id = 55,
        .query_id = qid,
        .workload_tier = "L0_OLTP",
    });

    RSQL_LOG(EXEC, INFO, "with_context", KV("rows", 10));

    // In-place updates propagate immediately.
    ScopedLogContext::SetTxnId(77);
    ScopedLogContext::SetWorkloadTier("L2_OLAP");
    RSQL_LOG(EXEC, INFO, "after_demote");

    // Explicit `KV("conn_id", ...)` overrides TLS without emitting duplicate
    // `"conn_id"` keys in JSON.
    RSQL_LOG(EXEC, INFO, "explicit_override", KV("conn_id", 2002u));
  }

  // Outside scope, context is restored cleanly to zero.
  EXPECT_EQ(CurrentLogContext().conn_id, 0u);
  EXPECT_EQ(CurrentLogContext().txn_id, 0u);
  EXPECT_EQ(CurrentLogContext().query_id, 0u);
  EXPECT_EQ(CurrentLogContext().workload_tier, nullptr);

  const std::vector<std::string> lines = cap.Lines();
  ASSERT_EQ(lines.size(), 3u);

  // Verify line 0 carries all 4 correlation fields.
  auto bin0 = jsonb::ParseTextToBinary(lines[0]);
  ASSERT_TRUE(bin0.ok()) << lines[0];
  EXPECT_EQ(jsonb::FormatBinaryToText(
                *jsonb::BinaryGetField(bin0.value(), "conn_id")),
            "1001");
  EXPECT_EQ(
      jsonb::FormatBinaryToText(*jsonb::BinaryGetField(bin0.value(), "txn_id")),
      "55");
  EXPECT_EQ(
      jsonb::FormatBinaryToText(*jsonb::BinaryGetField(bin0.value(), "tier")),
      "\"L0_OLTP\"");

  // Verify line 1 reflects updated txn_id & tier.
  auto bin1 = jsonb::ParseTextToBinary(lines[1]);
  ASSERT_TRUE(bin1.ok()) << lines[1];
  EXPECT_EQ(
      jsonb::FormatBinaryToText(*jsonb::BinaryGetField(bin1.value(), "txn_id")),
      "77");
  EXPECT_EQ(
      jsonb::FormatBinaryToText(*jsonb::BinaryGetField(bin1.value(), "tier")),
      "\"L2_OLAP\"");

  // Verify line 2 contains `"conn_id"` exactly once with overridden value 2002.
  const size_t first_pos = lines[2].find("\"conn_id\":");
  ASSERT_NE(first_pos, std::string::npos);
  EXPECT_EQ(lines[2].find("\"conn_id\":", first_pos + 1), std::string::npos);
  auto bin2 = jsonb::ParseTextToBinary(lines[2]);
  ASSERT_TRUE(bin2.ok()) << lines[2];
  EXPECT_EQ(jsonb::FormatBinaryToText(
                *jsonb::BinaryGetField(bin2.value(), "conn_id")),
            "2002");
}

TEST(LoggingV2Test, RateLimiterLogOnceAndLogIfErrorWorkDeterministically) {
  // Deterministic `TryAcquireAt` test (zero sleeps).
  LogRateLimiter rl;
  uint64_t suppressed = 999;
  EXPECT_TRUE(rl.TryAcquireAt(1'000'000'000LL, 1000, &suppressed));
  EXPECT_EQ(suppressed, 0u);

  for (int i = 0; i < 5; ++i) {
    EXPECT_FALSE(rl.TryAcquireAt(1'000'000'000LL + (i + 1) * 100'000'000LL,
                                 1000, &suppressed));
  }

  EXPECT_TRUE(rl.TryAcquireAt(2'100'000'000LL, 1000, &suppressed));
  EXPECT_EQ(suppressed, 5u);

  // Macro integration: `RSQL_LOG_EVERY_N_MS`, `RSQL_LOG_ONCE`, `LogIfError`.
  ScopedLogCapture cap(LogLevel::DEBUG, LogFormat::TEXT);

  for (int i = 0; i < 10; ++i) {
    RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 60000, "storm_warn", KV("i", i));
    RSQL_LOG_ONCE(OPTIMIZER, WARN, "once_warn", KV("i", i));
  }

  LogIfError(LogComp::STORAGE, LogLevel::WARN, "ok_ignored", Status::Ok());
  LogIfError(LogComp::STORAGE, LogLevel::WARN, "cleanup_failed",
             Status::Error(SqlState::INTERNAL_ERROR, "disk io err"),
             KV("path", "/tmp/x.spill"));

  const std::vector<std::string> lines = cap.Lines();
  ASSERT_EQ(lines.size(), 3u);
  EXPECT_NE(lines[0].find("[warn] [governance] storm_warn i=0"),
            std::string::npos);
  EXPECT_NE(lines[1].find("[warn] [optimizer] once_warn i=0"),
            std::string::npos);
  EXPECT_NE(lines[2].find("[warn] [storage] cleanup_failed sqlstate=\"XX000\" "
                          "msg=\"disk io err\" path=\"/tmp/x.spill\""),
            std::string::npos);
}

TEST(LoggingV2Test, DualTrackAsyncJsonPipelineEmergencyFlushAndShutdown) {
  ScopedLoggingReset reset_guard;
  ScopedTempDir tmp("async_json_logs");
  const fs::path log_path = tmp.path() / "server.jsonl";

  LogConfig cfg;
  cfg.level = "info";
  cfg.file_path = log_path.string();
  cfg.format = LogFormat::JSON;
  cfg.component_levels = "columnar=debug";
  cfg.async_mode = true;
  cfg.async_queue_size = 256;
  cfg.flush_interval_sec = 1;

  ASSERT_TRUE(InitLogging(cfg).ok());

  const LogStatsSnapshot before = GetLogStats();
  EXPECT_TRUE(before.async_mode);
  EXPECT_EQ(before.async_queue_size, 256u);

  // `ERROR` bypasses the async queue synchronously with immediate flush, so it
  // must already be readable on disk BEFORE `ShutdownLogging()` or `FlushLogging()`.
  RSQL_LOG(TXN, ERROR, "wal_sync_poisoned_probe", KV("first_ts", 100u));
  {
    std::ifstream ifs(log_path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    EXPECT_NE(oss.str().find("wal_sync_poisoned_probe"), std::string::npos);
  }

  // `INFO` and overridden `COLUMNAR` `DEBUG` go through the async pipeline.
  RSQL_LOG(OPS, INFO, "async_info_probe", KV("step", 1));
  RSQL_LOG(COLUMNAR, DEBUG, "async_col_debug_probe", KV("rows", 42));
  RSQL_LOG(OPS, DEBUG, "filtered_out_debug");

  // `ShutdownLogging()` must drain and flush the async queue cleanly and be
  // safe to invoke repeatedly.
  ShutdownLogging();
  ShutdownLogging();

  // Re-initialize in sync mode to verify repeated `InitLogging()` + teardown
  // stays clean under sanitizers.
  LogConfig sync_cfg;
  sync_cfg.level = "info";
  sync_cfg.async_mode = false;
  ASSERT_TRUE(InitLogging(sync_cfg).ok());

  std::ifstream ifs(log_path);
  std::vector<std::string> file_lines;
  std::string line;
  while (std::getline(ifs, line)) {
    if (!line.empty()) {
      file_lines.push_back(line);
    }
  }

  ASSERT_EQ(file_lines.size(), 3u);
  for (const std::string& json_line : file_lines) {
    auto bin_res = jsonb::ParseTextToBinary(json_line);
    ASSERT_TRUE(bin_res.ok()) << "invalid NDJSON in log file: " << json_line
                              << " err: " << bin_res.status().message();
  }

  const std::string joined =
      file_lines[0] + "\n" + file_lines[1] + "\n" + file_lines[2];
  EXPECT_NE(joined.find("\"event\":\"wal_sync_poisoned_probe\""),
            std::string::npos);
  EXPECT_NE(joined.find("\"event\":\"async_info_probe\""), std::string::npos);
  EXPECT_NE(joined.find("\"event\":\"async_col_debug_probe\""),
            std::string::npos);
  EXPECT_EQ(joined.find("filtered_out_debug"), std::string::npos);
}

TEST(LoggingV2Test,
     PropagatesLogContextAcrossSchedulerRunParallelAndSubmitAsync) {
  CooperativeSchedulerConfig sched_cfg;
  sched_cfg.compute_cores = 4;
  sched_cfg.olap_max_cores = 4;
  sched_cfg.lazy_start = false;
  CooperativeScheduler sched(sched_cfg);

  ScopedLogCapture cap(LogLevel::DEBUG, LogFormat::JSON);

  const uint64_t qid = NextQueryId();
  {
    ScopedLogContext parent_guard(LogContext{
        .conn_id = 707,
        .txn_id = 888,
        .query_id = qid,
        .workload_tier = "L2_OLAP",
    });

    // 1. `RunParallel` propagates parent `LogContext` to all 4 workers.
    Status par_st = sched.RunParallel(
        4, WorkloadTier::L2_OLAP, []() { return Status::Ok(); },
        [](uint32_t worker_id) {
          RSQL_LOG(EXEC, DEBUG, "parallel_worker_tick", KV("wid", worker_id));
          return Status::Ok();
        });
    ASSERT_TRUE(par_st.ok()) << par_st.message();

    // 2. `SubmitAsync` propagates parent `LogContext` to the async helper.
    std::promise<void> async_done;
    auto fut = async_done.get_future();
    ASSERT_TRUE(sched.SubmitAsync(WorkloadTier::L1_INTERACTIVE,
                                  sched.NextFairKey(), [&async_done]() {
                                    RSQL_LOG(EXEC, DEBUG, "submit_async_tick");
                                    async_done.set_value();
                                  }));
    fut.wait();
  }

  sched.Stop();

  const std::vector<std::string> lines = cap.Lines();
  ASSERT_EQ(lines.size(), 5u);
  for (const std::string& line : lines) {
    auto bin = jsonb::ParseTextToBinary(line);
    ASSERT_TRUE(bin.ok()) << line;
    EXPECT_EQ(jsonb::FormatBinaryToText(
                  *jsonb::BinaryGetField(bin.value(), "conn_id")),
              "707")
        << line;
    EXPECT_EQ(jsonb::FormatBinaryToText(
                  *jsonb::BinaryGetField(bin.value(), "txn_id")),
              "888")
        << line;
    EXPECT_EQ(
        jsonb::FormatBinaryToText(*jsonb::BinaryGetField(bin.value(), "qid")),
        std::to_string(qid))
        << line;
    EXPECT_EQ(
        jsonb::FormatBinaryToText(*jsonb::BinaryGetField(bin.value(), "tier")),
        "\"L2_OLAP\"")
        << line;
  }
}

// -----------------------------------------------------------------------------
// Milestone 2: Unified SqlStateLogLevel & Operational Query Error Elevation
// -----------------------------------------------------------------------------

TEST(LoggingV2Test,
     SqlStateLogLevelClassifiesOperationalInternalAndClientErrors) {
  // Internal invariant failures always map to ERROR.
  EXPECT_EQ(SqlStateLogLevel(SqlState::INTERNAL_ERROR), LogLevel::ERROR);

  // All 12 operational/resource/contention/timeout/protocol SQLSTATEs map to WARN.
  constexpr SqlState kWarnStates[] = {
      SqlState::SERIALIZATION_FAILURE,
      SqlState::DEADLOCK_DETECTED,
      SqlState::DISK_FULL,
      SqlState::OUT_OF_MEMORY,
      SqlState::TOO_MANY_CONNECTIONS,
      SqlState::CONFIGURATION_LIMIT_EXCEEDED,
      SqlState::LOCK_NOT_AVAILABLE,
      SqlState::QUERY_CANCELED,
      SqlState::ADMIN_SHUTDOWN,
      SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT,
      SqlState::PROTOCOL_VIOLATION,
      SqlState::SEQUENCE_GENERATOR_LIMIT_EXCEEDED,
  };
  for (const SqlState st : kWarnStates) {
    EXPECT_EQ(SqlStateLogLevel(st), LogLevel::WARN)
        << "expected WARN for SQLSTATE " << SqlStateCode(st);
  }

  // Client syntax, binding, constraint, conversion, and unsupported errors map
  // to DEBUG so routine application mistakes do not flood production logs.
  constexpr SqlState kDebugStates[] = {
      SqlState::OK,
      SqlState::SYNTAX_ERROR,
      SqlState::UNDEFINED_TABLE,
      SqlState::UNDEFINED_COLUMN,
      SqlState::UNIQUE_VIOLATION,
      SqlState::FOREIGN_KEY_VIOLATION,
      SqlState::CHECK_VIOLATION,
      SqlState::DIVISION_BY_ZERO,
      SqlState::INVALID_TEXT_REPRESENTATION,
      SqlState::IN_FAILED_SQL_TRANSACTION,
      SqlState::FEATURE_NOT_SUPPORTED,
  };
  for (const SqlState st : kDebugStates) {
    EXPECT_EQ(SqlStateLogLevel(st), LogLevel::DEBUG)
        << "expected DEBUG for SQLSTATE " << SqlStateCode(st);
  }
}

TEST(LoggingV2Test, SessionLogsOperationalErrorsAtWarnUnderDefaultInfo) {
  ScopedTempDir tmp("m2_sqlstate_warn");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.max_query_memory_bytes = 256u * 1024u;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto s1 = db->CreateSession(/*conn_id=*/101);
  auto s2 = db->CreateSession(/*conn_id=*/102);

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE ops_err (id INT PRIMARY KEY, pad TEXT)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO ops_err "
                          "SELECT g, repeat('X', 2000) || g::TEXT "
                          "FROM generate_series(1, 250) AS g")
                  .ok());

  // Capture at default production INFO verbosity (DEBUG client errors filtered).
  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  // 1. Client syntax error (42601) must stay at DEBUG and NOT appear at INFO.
  auto syn_res = s1->Execute("SELEC broken_syntax");
  ASSERT_FALSE(syn_res.ok());
  EXPECT_EQ(syn_res.status().sql_state(), SqlState::SYNTAX_ERROR);

  // 2. Query OOM (53200) must surface at WARN under default INFO.
  auto oom_res = s1->Execute(
      "SELECT 1 WHERE (SELECT ARRAY(SELECT pad FROM ops_err)) IS NOT NULL");
  ASSERT_FALSE(oom_res.ok());
  EXPECT_EQ(oom_res.status().sql_state(), SqlState::OUT_OF_MEMORY)
      << oom_res.status().message();

  // 3. Row lock contention NOWAIT (55P03) must surface at WARN under default INFO.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(
      s1->Execute("SELECT id FROM ops_err WHERE id = 1 FOR UPDATE").ok());
  auto lock_res =
      s2->Execute("SELECT id FROM ops_err WHERE id = 1 FOR UPDATE NOWAIT");
  ASSERT_FALSE(lock_res.ok());
  EXPECT_EQ(lock_res.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE)
      << lock_res.status().message();
  ASSERT_TRUE(s1->Execute("ROLLBACK").ok());

  std::vector<std::string> sql_lines;
  for (const std::string& line : capture.Lines()) {
    if (line.find("[sql]") != std::string::npos) {
      sql_lines.push_back(line);
    }
  }
  ASSERT_EQ(sql_lines.size(), 2u) << capture.Joined();

  // Both operational errors must appear at WARN under default INFO, while the
  // client syntax error (42601) is completely filtered out.
  EXPECT_EQ(capture.Joined().find("sqlstate=\"42601\""), std::string::npos);
  EXPECT_EQ(sql_lines[0].find("[warn] [sql] "), 0u) << sql_lines[0];
  EXPECT_NE(sql_lines[0].find("query_error protocol=\"simple\" conn_id=101"),
            std::string::npos)
      << sql_lines[0];
  EXPECT_NE(sql_lines[0].find("sqlstate=\"53200\""), std::string::npos)
      << sql_lines[0];

  EXPECT_EQ(sql_lines[1].find("[warn] [sql] "), 0u) << sql_lines[1];
  EXPECT_NE(sql_lines[1].find("query_error protocol=\"simple\" conn_id=102"),
            std::string::npos)
      << sql_lines[1];
  EXPECT_NE(sql_lines[1].find("sqlstate=\"55P03\""), std::string::npos)
      << sql_lines[1];
}

// -----------------------------------------------------------------------------
// Milestone 2: RocksDB Tee Logger & EventListener Bridge
// -----------------------------------------------------------------------------

TEST(LoggingV2Test,
     RocksDbTeeLoggerPreservesNativeLogAndEventListenerEmitsFlushLogs) {
  ScopedTempDir tmp("m2_rocksdb_bridge");
  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT, "storage=debug");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto sess = db->CreateSession(/*conn_id=*/201);
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE rdb_ev (id INT PRIMARY KEY, v TEXT)").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO rdb_ev VALUES (1, 'alpha'), (2, 'beta')")
          .ok());

  // VACUUM invokes `RocksEngine::CompactData()`, flushing dirty memtables into
  // L0 SSTs and triggering `RocksEventListener::OnFlushCompleted`.
  ASSERT_TRUE(sess->Execute("VACUUM").ok());

  // Native `<data_dir>/LOG` must be preserved by `TeeRocksLogger` and contain
  // RocksDB's startup header/options dump.
  const fs::path native_log = fs::path(cfg.data_dir) / "LOG";
  ASSERT_TRUE(fs::exists(native_log)) << native_log;
  EXPECT_GT(fs::file_size(native_log), 0u);

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[debug] [storage] rocksdb_flush_completed"),
            std::string::npos)
      << logs;
  // RocksDB `InfoLogLevel::HEADER_LEVEL` (value 5) must NEVER be misclassified
  // as `CRITICAL` during startup header emission.
  EXPECT_EQ(logs.find("[critical]"), std::string::npos) << logs;
}

// -----------------------------------------------------------------------------
// Milestone 2: WAL Fail-Stop Poisoning, Scheduler & MemoryPool Diagnostics
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, TxnManagerLogsWriteBatchFailureAndWalSyncPoisonedCritical) {
  ScopedTempDir tmp("m2_wal_poison");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto sess = db->CreateSession(/*conn_id=*/301);
  ASSERT_TRUE(sess->Execute("CREATE TABLE wal_t (id INT PRIMARY KEY)").ok());

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  // 1. Stage 1 WriteBatch failure must log ERROR without poisoning TxnManager.
  db->txn_manager()->SetBeforeWriteBatchHookForTest([](size_t) -> Status {
    return Status::Error(SqlState::DISK_FULL, "injected stage1 write failure");
  });
  auto wb_fail = sess->Execute("INSERT INTO wal_t VALUES (1)");
  db->txn_manager()->SetBeforeWriteBatchHookForTest(nullptr);
  ASSERT_FALSE(wb_fail.ok());
  EXPECT_EQ(wb_fail.status().sql_state(), SqlState::DISK_FULL);

  // Subsequent write still succeeds because Stage 1 failure unwound cleanly.
  ASSERT_TRUE(sess->Execute("INSERT INTO wal_t VALUES (1)").ok());

  // 2. Stage 2 SyncWAL failure must poison TxnManager fail-stop and emit
  //    CRITICAL `wal_sync_poisoned` outside core commit mutexes (exactly once).
  db->txn_manager()->SetBeforeWalSyncHookForTest([](uint64_t) -> Status {
    return Status::Error(SqlState::DISK_FULL, "injected wal sync failure");
  });
  auto wal_fail = sess->Execute("INSERT INTO wal_t VALUES (2)");
  db->txn_manager()->SetBeforeWalSyncHookForTest(nullptr);
  ASSERT_FALSE(wal_fail.ok());
  EXPECT_EQ(wal_fail.status().sql_state(), SqlState::DISK_FULL);

  // A subsequent write fails immediately without re-emitting CRITICAL.
  auto after_poison = sess->Execute("INSERT INTO wal_t VALUES (3)");
  ASSERT_FALSE(after_poison.ok());

  const std::vector<std::string> lines = capture.Lines();
  size_t wb_err_count = 0;
  size_t poison_crit_count = 0;
  for (const std::string& line : lines) {
    if (line.find("[error] [txn]") != std::string::npos &&
        line.find("group_commit_write_batch_failed") != std::string::npos &&
        line.find("injected stage1 write failure") != std::string::npos) {
      ++wb_err_count;
    }
    if (line.find("[critical] [txn]") != std::string::npos &&
        line.find("wal_sync_poisoned") != std::string::npos &&
        line.find("source=\"group_commit\"") != std::string::npos &&
        line.find("injected wal sync failure") != std::string::npos) {
      ++poison_crit_count;
    }
  }
  EXPECT_EQ(wb_err_count, 1u) << capture.Joined();
  EXPECT_EQ(poison_crit_count, 1u) << capture.Joined();
}

TEST(LoggingV2Test,
     SchedulerLogsUncaughtTaskExceptionOnGeneralAndControlLanes) {
  CooperativeSchedulerConfig sched_cfg;
  sched_cfg.compute_cores = 1;
  sched_cfg.olap_max_cores = 1;
  sched_cfg.l0_control_reserved_threads = 1;
  sched_cfg.lazy_start = false;
  CooperativeScheduler sched(sched_cfg);

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  // Occupy the single general worker so the `L0_TXN_CONTROL` task must run on
  // the dedicated control lane, exercising both `GeneralWorkerLoop` and
  // `ControlWorkerLoop` uncaught-exception handlers deterministically.
  std::promise<void> general_started;
  std::promise<void> release_general;
  std::promise<void> control_started;
  auto release_fut = release_general.get_future();

  ASSERT_TRUE(sched.SubmitAsync(WorkloadTier::L1_INTERACTIVE,
                                sched.NextFairKey(),
                                [&general_started, &release_fut]() {
                                  general_started.set_value();
                                  release_fut.wait();
                                  throw std::runtime_error("boom general lane");
                                }));

  general_started.get_future().wait();

  ASSERT_TRUE(sched.SubmitAsync(WorkloadTier::L0_TXN_CONTROL,
                                sched.NextFairKey(), [&control_started]() {
                                  control_started.set_value();
                                  throw std::runtime_error("boom control lane");
                                }));

  control_started.get_future().wait();
  release_general.set_value();

  // `Stop()` drains all queued tasks and joins worker threads deterministically.
  sched.Stop();

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[error] [governance] scheduler_task_uncaught_exception"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("lane=\"general\" msg=\"boom general lane\""),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("lane=\"control\" msg=\"boom control lane\""),
            std::string::npos)
      << logs;
}

TEST(LoggingV2Test, RootMemoryPoolElasticCacheExceptionRollsBackAndLogsError) {
  constexpr uint64_t kMiB = 1ULL << 20;
  RootMemoryPool pool(/*global_limit_bytes=*/128u * kMiB);
  pool.SetElasticCacheThrottleForTest(std::chrono::milliseconds(0));

  std::atomic<bool> should_throw{false};
  ElasticCacheConfig ecfg;
  ecfg.min_cache_bytes = 16u * kMiB;
  ecfg.max_cache_bytes = 64u * kMiB;
  ecfg.shared_budget_bytes = 64u * kMiB;
  ecfg.resize_fn = [&should_throw](size_t) {
    if (should_throw.load(std::memory_order_acquire)) {
      throw std::runtime_error("injected elastic cache resize failure");
    }
  };
  pool.SetElasticCacheHook(std::move(ecfg));
  ASSERT_EQ(pool.CurrentElasticCacheBytes(), 64u * kMiB);

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);
  should_throw.store(true, std::memory_order_release);

  // Reserving 32 MiB drops target cache from 64 MiB -> 32 MiB (>= hysteresis),
  // invoking `resize_fn`. The exception must be caught inside `noexcept`
  // `MaybeAdjustElasticCache()`, rolling back `CurrentElasticCacheBytes()` to
  // 64 MiB and logging ERROR outside `elastic_mu_`.
  ASSERT_TRUE(pool.TryReserve(32u * kMiB, MemoryClass::STANDARD,
                              /*is_spillable=*/true));
  EXPECT_EQ(pool.CurrentElasticCacheBytes(), 64u * kMiB);

  // Release without triggering another throw.
  should_throw.store(false, std::memory_order_release);
  pool.Release(32u * kMiB, MemoryPoolKind::OLAP_SPILLABLE);
  pool.ClearElasticCacheHook();

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[error] [governance] elastic_cache_resize_exception"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("old_bytes=67108864 target_bytes=33554432"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("injected elastic cache resize failure"),
            std::string::npos)
      << logs;
}

// -----------------------------------------------------------------------------
// Milestone 2: Columnar PAX Corruption vs. Self-Healing Rebuild Diagnostics
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, ColumnarRecoverOnOpenLogsCorruptPaxErrorBeforeFullRebuild) {
  ScopedTempDir tmp("m2_pax_corrupt");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  // Phase 1: Create a columnar-replicated table, insert rows, flush a durable
  // `.pax` segment to disk, and close the database cleanly.
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    auto sess = db->CreateSession(/*conn_id=*/401);
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE pax_corrupt_t (id INT PRIMARY KEY, v TEXT) "
                      "WITH (columnar_mode = 'replica')")
            .ok());
    ASSERT_TRUE(sess->Execute("INSERT INTO pax_corrupt_t VALUES "
                              "(1, 'alpha'), (2, 'beta'), (3, 'gamma')")
                    .ok());
    ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  }

  // Phase 2: Locate the persisted `.pax` file under `<data_dir>/columnar/` and
  // corrupt a byte near the footer to break XXH3 checksum validation.
  fs::path pax_file;
  const fs::path col_root = fs::path(cfg.data_dir) / "columnar";
  ASSERT_TRUE(fs::exists(col_root)) << col_root;
  for (const auto& entry : fs::recursive_directory_iterator(col_root)) {
    if (entry.is_regular_file() && entry.path().extension() == ".pax") {
      pax_file = entry.path();
      break;
    }
  }
  ASSERT_FALSE(pax_file.empty()) << "expected at least one flushed .pax file";

  {
    std::fstream fs_io(pax_file,
                       std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(fs_io.is_open()) << pax_file;
    fs_io.seekg(0, std::ios::end);
    const std::streamoff sz = fs_io.tellg();
    ASSERT_GT(sz, 16);
    const std::streamoff target_pos = sz - 12;
    fs_io.seekg(target_pos, std::ios::beg);
    char byte = 0;
    fs_io.read(&byte, 1);
    byte ^= static_cast<char>(0xFF);
    fs_io.seekp(target_pos, std::ios::beg);
    fs_io.write(&byte, 1);
    fs_io.flush();
    ASSERT_TRUE(fs_io.good());
  }

  // Phase 3: Reopen database at default INFO. `RecoverOnOpen` must emit
  // `ERROR columnar_recovery_corrupt_replica_dir` strictly BEFORE self-healing
  // via `INFO columnar_recovery_full_rebuild`, and all 3 rows remain readable.
  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);
  auto reopen_res = Database::Open(cfg);
  ASSERT_TRUE(reopen_res.ok()) << reopen_res.status().message();
  auto reopened = std::move(reopen_res).value();

  auto sess2 = reopened->CreateSession(/*conn_id=*/402);
  auto cnt_res = sess2->Execute("SELECT COUNT(*) FROM pax_corrupt_t");
  ASSERT_TRUE(cnt_res.ok()) << cnt_res.status().message();
  ASSERT_EQ(cnt_res.value().size(), 1u);
  ASSERT_EQ(cnt_res.value()[0].rows.size(), 1u);
  EXPECT_EQ(cnt_res.value()[0].rows[0][0].GetInt8(), 3);

  const std::string logs = capture.Joined();
  const size_t err_pos =
      logs.find("[error] [columnar] columnar_recovery_corrupt_replica_dir");
  const size_t rebuild_pos =
      logs.find("[info] [columnar] columnar_recovery_full_rebuild");
  ASSERT_NE(err_pos, std::string::npos) << logs;
  ASSERT_NE(rebuild_pos, std::string::npos) << logs;
  EXPECT_LT(err_pos, rebuild_pos) << logs;
}

}  // namespace
}  // namespace rocksql
