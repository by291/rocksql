// =============================================================================
// tests/unit/logging_diagnostics_test.cpp — Lifecycle, Flight Recorder & Diag
// =============================================================================
//
// Exercises:
//   - Milestone 3: startup recovery & phased shutdown logs; `LockManager`,
//     SSI, and `ChangeStream` diagnostics; `MemoryPool`, `SpillEngine`, and
//     `CooperativeScheduler` governance logs; columnar replica lifecycle logs;
//     DDL/MDL/admin audit trails; runtime log GUCs, `ReopenLogFile`,
//     `rocksql_log_stats`, and health summary heartbeat logs.
//   - Milestone 4: lock-free sharded flight recorder, CRITICAL auto-dump,
//     SQL dump view, execution engine diagnostics (AQE, spill, skew), and
//     optimizer/plan-cache diagnostics (GOO fallback, missing stats, PSP).
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/scope_exit.hpp"
#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "tests/unit/logging_cli_test_helpers.hpp"
#include "txn/change_stream.hpp"
#include "txn/lock_manager.hpp"

namespace rocksql {
namespace {

using namespace logging_cli_test;

// -----------------------------------------------------------------------------
// Milestone 3: Startup Recovery & Phased Shutdown Visibility
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, EmitsStartupRecoveryAndPhasedShutdownLogs) {
  ScopedTempDir tmp("m3_lifecycle");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession(/*conn_id=*/501);
    ASSERT_TRUE(sess->Execute("CREATE TABLE lc_t (id INT PRIMARY KEY)").ok());
  }

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[info] [storage] rocksdb_opened"), std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[info] [ops] catalog_recovered"), std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[info] [ops] database_opened"), std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[info] [ops] database_closed"), std::string::npos)
      << logs;
  EXPECT_NE(logs.find("scheduler_ms="), std::string::npos) << logs;
  EXPECT_NE(logs.find("columnar_flush_ms="), std::string::npos) << logs;
  EXPECT_NE(logs.find("total_ms="), std::string::npos) << logs;
}

// -----------------------------------------------------------------------------
// Milestone 3: LockManager, SSI & ChangeStream Concurrency Diagnostics
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, LockManagerLogsDeadlockTimeoutAndEscalationOutsideLocks) {
  LockManagerConfig lm_cfg;
  lm_cfg.row_lock_escalation_threshold = 3;
  LockManager lm(lm_cfg);

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  // 1. Row-to-table escalation (3 row locks on table_id=7).
  ASSERT_TRUE(lm.Acquire(10, 1001, 7, "k1", RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK)
                  .ok());
  ASSERT_TRUE(lm.Acquire(10, 1001, 7, "k2", RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK)
                  .ok());
  ASSERT_TRUE(lm.Acquire(10, 1001, 7, "k3", RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK)
                  .ok());
  lm.ReleaseAll(10);

  // 2. Lock timeout (`55P03`) emits `WARN lock_timeout`.
  ASSERT_TRUE(lm.Acquire(20, 2001, 8, "row_a", RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK)
                  .ok());
  auto to_res = lm.Acquire(21, 2002, 8, "row_a", RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, /*activity=*/nullptr,
                           /*lock_timeout_ms=*/20);
  ASSERT_FALSE(to_res.ok());
  EXPECT_EQ(to_res.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);

  // 3. Deadlock (`40P01`) emits `WARN deadlock_detected`.
  ASSERT_TRUE(lm.Acquire(21, 2002, 8, "row_b", RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK)
                  .ok());
  std::promise<void> waiter_started;
  std::thread t2([&]() {
    waiter_started.set_value();
    (void)lm.Acquire(21, 2002, 8, "row_a", RowLockMode::EXCLUSIVE,
                     LockWaitPolicy::BLOCK, /*activity=*/nullptr,
                     /*lock_timeout_ms=*/2000);
  });
  waiter_started.get_future().wait();
  // Wait briefly until txn 21 enters the wait queue on `row_a`.
  for (int i = 0; i < 100 && !lm.HasWaiterForHolder(20); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  auto dl_res = lm.Acquire(20, 2001, 8, "row_b", RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, /*activity=*/nullptr,
                           /*lock_timeout_ms=*/2000);
  ASSERT_FALSE(dl_res.ok());
  EXPECT_EQ(dl_res.status().sql_state(), SqlState::DEADLOCK_DETECTED);

  lm.ReleaseAll(20);
  t2.join();
  lm.ReleaseAll(21);

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[info] [txn] lock_escalated txn_id=10 table_id=7"),
            std::string::npos)
      << logs;
  EXPECT_NE(
      logs.find("[warn] [txn] lock_timeout txn_id=21 pid=2002 table_id=8"),
      std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[warn] [txn] deadlock_detected victim_txn_id=20"),
            std::string::npos)
      << logs;
}

TEST(LoggingV2Test, ChangeStreamLogsOversizedResetAndResyncRequired) {
  ChangeStreamConfig cs_cfg;
  cs_cfg.max_ring_bytes = 256;
  cs_cfg.max_ring_batches = 4;
  ChangeStream cs(cs_cfg, []() { return uint64_t{10}; });
  auto sub = cs.Subscribe({1});

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  ChangeBatch huge;
  huge.min_commit_ts = 11;
  huge.max_commit_ts = 11;
  ChangeEvent ev;
  ev.table_id = 1;
  ev.commit_ts = 11;
  ev.logical_pk = "k";
  ev.row_payload = std::string(512, 'Z');
  huge.events.push_back(std::move(ev));
  cs.Publish(std::move(huge));

  std::vector<ChangeBatch> polled;
  uint64_t resync_ts = 0;
  EXPECT_EQ(cs.Poll(&sub, /*timeout_ms=*/0, &polled, &resync_ts),
            ChangePollStatus::RESYNC_REQUIRED);

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[warn] [txn] change_stream_oversized_reset"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[warn] [txn] change_stream_resync_required"),
            std::string::npos)
      << logs;
}

// -----------------------------------------------------------------------------
// Milestone 3: MemoryPool, SpillEngine & CooperativeScheduler Governance Logs
// -----------------------------------------------------------------------------

TEST(LoggingV2Test,
     GovernanceLogsElasticResizeSpillQuotaAndSchedulerQueueFull) {
  constexpr uint64_t kMiB = 1ULL << 20;
  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  // 1. RootMemoryPool: normal elastic cache resize emits INFO; spillable
  //    STANDARD probe returns false silently (no WARN spam); non-spillable
  //    exhaustion emits WARN.
  {
    RootMemoryPool pool(/*global_limit_bytes=*/64u * kMiB);
    pool.SetElasticCacheThrottleForTest(std::chrono::milliseconds(0));
    ElasticCacheConfig ecfg;
    ecfg.min_cache_bytes = 16u * kMiB;
    ecfg.max_cache_bytes = 64u * kMiB;
    ecfg.shared_budget_bytes = 64u * kMiB;
    ecfg.resize_fn = [](size_t) {
    };
    pool.SetElasticCacheHook(std::move(ecfg));

    ASSERT_TRUE(pool.TryReserve(32u * kMiB, MemoryClass::STANDARD,
                                /*is_spillable=*/true));
    // Spillable probe exceeding remaining cap must NOT spam WARN.
    EXPECT_FALSE(pool.TryReserve(64u * kMiB, MemoryClass::STANDARD,
                                 /*is_spillable=*/true));
    EXPECT_EQ(capture.Joined().find("memory_pool_exhausted"),
              std::string::npos);

    // Non-spillable exhaustion emits WARN.
    EXPECT_FALSE(pool.TryReserve(64u * kMiB, MemoryClass::STANDARD,
                                 /*is_spillable=*/false));
    pool.Release(32u * kMiB, MemoryPoolKind::OLAP_SPILLABLE);
    pool.ClearElasticCacheHook();
  }

  // 2. SpillEngine quota breach emits WARN `spill_quota_exceeded`.
  {
    ScopedTempDir tmp("m3_spill_quota");
    SpillEngineConfig scfg;
    scfg.spill_dir = tmp.path().string();
    scfg.max_disk_bytes = 64u;
    SpillEngine spill(scfg);
    Status qst = spill.TryReserveDiskBytes(128u);
    ASSERT_FALSE(qst.ok());
    EXPECT_EQ(qst.sql_state(), SqlState::DISK_FULL);
  }

  // 3. CooperativeScheduler QUEUE_FULL & ReconfigureLimits logs.
  {
    CooperativeSchedulerConfig ccfg;
    ccfg.compute_cores = 1;
    ccfg.olap_max_cores = 1;
    ccfg.max_threads = 1;
    ccfg.max_queued_tasks = 1;
    ccfg.lazy_start = false;
    CooperativeScheduler sched(ccfg);

    std::promise<void> running;
    std::promise<void> release;
    auto release_fut = release.get_future();
    ASSERT_EQ(sched.TrySubmit(
                  WorkloadTier::L1_INTERACTIVE,
                  [&running, &release_fut]() {
                    running.set_value();
                    release_fut.wait();
                  },
                  sched.NextFairKey()),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    running.get_future().wait();

    ASSERT_EQ(sched.TrySubmit(
                  WorkloadTier::L1_INTERACTIVE, []() {}, sched.NextFairKey()),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    EXPECT_EQ(sched.TrySubmit(
                  WorkloadTier::L1_INTERACTIVE, []() {}, sched.NextFairKey()),
              CooperativeScheduler::SubmitStatus::QUEUE_FULL);

    ccfg.max_queued_tasks = 8;
    sched.ReconfigureLimits(ccfg);
    release.set_value();
    sched.Stop();
  }

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[info] [governance] elastic_cache_resized"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[warn] [governance] memory_pool_exhausted"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[warn] [storage] spill_quota_exceeded"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[warn] [governance] scheduler_queue_full"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[info] [governance] scheduler_limits_reconfigured"),
            std::string::npos)
      << logs;
}

// -----------------------------------------------------------------------------
// Milestone 3: Columnar Replica Lifecycle Logs
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, ColumnarLifecycleLogsBackfillActivateFlushAndDisable) {
  ScopedTempDir tmp("m3_col_lifecycle");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession(/*conn_id=*/601);

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE col_lc (id INT PRIMARY KEY, v TEXT)").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO col_lc VALUES (1, 'a'), (2, 'b')").ok());

  ScopedLogCapture capture(LogLevel::DEBUG, LogFormat::TEXT);

  // Enable columnar replica via online backfill -> backfill_started/complete +
  // replica_activated (prebuilt=true).
  ASSERT_TRUE(
      sess->Execute("ALTER TABLE col_lc SET (columnar_mode = 'replica')").ok());

  // Insert post-activation row and force flush -> columnar_delta_flushed.
  ASSERT_TRUE(sess->Execute("INSERT INTO col_lc VALUES (3, 'c')").ok());
  ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());

  // TRUNCATE -> retires old replica and activates fresh replacement replica
  // (prebuilt=false).
  ASSERT_TRUE(sess->Execute("TRUNCATE TABLE col_lc").ok());
  ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());

  // Disable columnar replica -> columnar_replica_disabled.
  ASSERT_TRUE(
      sess->Execute("ALTER TABLE col_lc SET (columnar_mode = 'none')").ok());

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[info] [columnar]"), std::string::npos) << logs;
  EXPECT_NE(logs.find("columnar_backfill_started"), std::string::npos) << logs;
  EXPECT_NE(logs.find("columnar_backfill_complete"), std::string::npos) << logs;
  EXPECT_NE(logs.find("columnar_replica_activated"), std::string::npos) << logs;
  EXPECT_NE(logs.find("prebuilt=true"), std::string::npos) << logs;
  EXPECT_NE(logs.find("prebuilt=false"), std::string::npos) << logs;
  EXPECT_NE(logs.find("columnar_delta_flushed"), std::string::npos) << logs;
  EXPECT_NE(logs.find("columnar_replica_disabled"), std::string::npos) << logs;
}

// -----------------------------------------------------------------------------
// Milestone 3: DDL, MDL & Admin Audit Trail Logs
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, DdlAlterTableViewsSchemasTruncateAndAdminBackendAuditLogs) {
  ScopedTempDir tmp("m3_ddl_admin_audit");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession(/*conn_id=*/701);

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  ASSERT_TRUE(sess->Execute("CREATE SCHEMA audit_s1").ok());
  ASSERT_TRUE(sess->Execute("ALTER SCHEMA audit_s1 RENAME TO audit_s2").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TYPE audit_s2.pair_t AS (a INT, b TEXT)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE audit_s2.t (id INT PRIMARY KEY, v INT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO audit_s2.t VALUES (1, 10), (2, 20)").ok());

  // Instant metadata-only ALTER TABLE ADD COLUMN.
  ASSERT_TRUE(
      sess->Execute("ALTER TABLE audit_s2.t ADD COLUMN tag TEXT DEFAULT 'ok'")
          .ok());

  // Full-rewrite ALTER TABLE ALTER COLUMN TYPE.
  ASSERT_TRUE(
      sess->Execute("ALTER TABLE audit_s2.t ALTER COLUMN v TYPE BIGINT").ok());

  // Columnar replica toggle audit.
  ASSERT_TRUE(
      sess->Execute("ALTER TABLE audit_s2.t SET (columnar_mode = 'replica')")
          .ok());
  ASSERT_TRUE(
      sess->Execute("ALTER TABLE audit_s2.t SET (columnar_mode = 'none')")
          .ok());

  // Views, extended stats, CTAS, TRUNCATE, DROP TABLE, DROP SCHEMA CASCADE.
  ASSERT_TRUE(
      sess->Execute("CREATE VIEW audit_s2.v1 AS SELECT id, v FROM audit_s2.t")
          .ok());
  ASSERT_TRUE(sess->Execute("ALTER VIEW audit_s2.v1 RENAME TO v2").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE STATISTICS audit_s2.st1 ON id, v FROM audit_s2.t")
          .ok());
  ASSERT_TRUE(sess->Execute("DROP STATISTICS audit_s2.st1").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE audit_s2.ctas_t AS SELECT id FROM audit_s2.t")
          .ok());
  ASSERT_TRUE(sess->Execute("TRUNCATE TABLE audit_s2.ctas_t").ok());
  ASSERT_TRUE(sess->Execute("DROP VIEW audit_s2.v2").ok());
  ASSERT_TRUE(sess->Execute("DROP TABLE audit_s2.ctas_t").ok());
  ASSERT_TRUE(sess->Execute("DROP SCHEMA audit_s2 CASCADE").ok());

  // Admin backend cancel/terminate audit (targeting nonexistent PID is safe and
  // still logged with found=false).
  ASSERT_TRUE(sess->Execute("SELECT pg_cancel_backend(999999)").ok());
  ASSERT_TRUE(sess->Execute("SELECT pg_terminate_backend(999999)").ok());

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("ddl_create_schema"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_alter_schema"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_create_type"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_alter_table"), std::string::npos) << logs;
  EXPECT_NE(logs.find("mode=\"instant\""), std::string::npos) << logs;
  EXPECT_NE(logs.find("mode=\"full_rewrite\""), std::string::npos) << logs;
  EXPECT_NE(logs.find("rows_rewritten=2"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_alter_columnar_replica"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_create_view"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_alter_view"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_create_statistics"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_drop_statistics"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_create_table_as"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_truncate"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_drop_view"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_drop_table"), std::string::npos) << logs;
  EXPECT_NE(logs.find("tables=\"audit_s2.ctas_t\""), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_drop_schema"), std::string::npos) << logs;
  EXPECT_NE(logs.find("dropped_tables=1"), std::string::npos) << logs;
  EXPECT_NE(logs.find("admin_cancel_backend target_pid=999999 found=false"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("admin_terminate_backend target_pid=999999 found=false"),
            std::string::npos)
      << logs;
}

// -----------------------------------------------------------------------------
// Milestone 3: Runtime Log GUCs, ReopenLogFile, rocksql_log_stats & Heartbeat
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, RuntimeLogGucsLogMinDurationGlobalAdminAndLogStatsView) {
  ScopedTempDir tmp("m3_log_gucs");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.slow_query_ms = 0;
  cfg.log_level = "info";
  cfg.log_components = "";

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession(/*conn_id=*/801);

  // Ensure process-global log levels restore cleanly after the test.
  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  auto show_single = [&](const std::string& guc) -> std::string {
    auto r = sess->Execute("SHOW " + guc);
    EXPECT_TRUE(r.ok()) << guc << ": " << r.status().message();
    if (!r.ok() || r.value().empty() || r.value()[0].rows.empty()) {
      return {};
    }
    return r.value()[0].rows[0][0].GetText();
  };

  // 1. `log_min_duration_statement`: starts at -1 when slow_query_ms == 0.
  EXPECT_EQ(show_single("log_min_duration_statement"), "-1");
  ASSERT_TRUE(sess->Execute("SET log_min_duration_statement = 0").ok());
  EXPECT_EQ(show_single("log_min_duration_statement"), "0");

  capture.Clear();
  ASSERT_TRUE(sess->Execute("SELECT 1").ok());
  EXPECT_NE(capture.Joined().find("slow_query"), std::string::npos)
      << capture.Joined();

  // `SET LOCAL` inside BEGIN ... ROLLBACK reverts cleanly.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("SET LOCAL log_min_duration_statement = -1").ok());
  EXPECT_EQ(show_single("log_min_duration_statement"), "-1");
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());
  EXPECT_EQ(show_single("log_min_duration_statement"), "0");

  // Invalid negative threshold rejected with 22023.
  auto bad_dur = sess->Execute("SET log_min_duration_statement = -5");
  ASSERT_FALSE(bad_dur.ok());
  EXPECT_EQ(bad_dur.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // 2. `rocksql.log_level` & `rocksql.log_components` (`GLOBAL_ADMIN`).
  ASSERT_TRUE(sess->Execute("SET rocksql.log_level = 'debug'").ok());
  EXPECT_EQ(show_single("rocksql.log_level"), "debug");
  EXPECT_EQ(GetGlobalLogLevel(), LogLevel::DEBUG);

  ASSERT_TRUE(
      sess->Execute("SET rocksql.log_components = 'txn=trace,columnar=warn'")
          .ok());
  EXPECT_EQ(show_single("rocksql.log_components"), "txn=trace,columnar=warn");
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::TXN), LogLevel::TRACE);
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::COLUMNAR), LogLevel::WARN);

  // `SET LOCAL` on GLOBAL_ADMIN MUST be rejected with 55P02 BOTH outside and
  // inside a transaction block.
  auto local_outside = sess->Execute("SET LOCAL rocksql.log_level = 'warn'");
  ASSERT_FALSE(local_outside.ok());
  EXPECT_EQ(local_outside.status().sql_state(),
            SqlState::CANT_CHANGE_RUNTIME_PARAM);

  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  auto local_inside =
      sess->Execute("SET LOCAL rocksql.log_components = 'ops=debug'");
  ASSERT_FALSE(local_inside.ok());
  EXPECT_EQ(local_inside.status().sql_state(),
            SqlState::CANT_CHANGE_RUNTIME_PARAM);
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

  // `RESET ALL` resets USERSET `log_min_duration_statement` to `-1` while
  // preserving process-global `rocksql.log_level` and `rocksql.log_components`.
  ASSERT_TRUE(sess->Execute("RESET ALL").ok());
  EXPECT_EQ(show_single("log_min_duration_statement"), "-1");
  EXPECT_EQ(show_single("rocksql.log_level"), "debug");
  EXPECT_EQ(show_single("rocksql.log_components"), "txn=trace,columnar=warn");

  // 3. `pg_catalog.rocksql_log_stats` live single-row view.
  auto view_res = sess->Execute(
      "SELECT global_level, format, component_levels, async_mode, "
      "async_queue_size, dropped_messages, emitted_info "
      "FROM pg_catalog.rocksql_log_stats");
  ASSERT_TRUE(view_res.ok()) << view_res.status().message();
  ASSERT_EQ(view_res.value().size(), 1u);
  ASSERT_EQ(view_res.value()[0].rows.size(), 1u);
  const auto& row = view_res.value()[0].rows[0];
  EXPECT_EQ(row[0].GetText(), "debug");
  EXPECT_EQ(row[2].GetText(), "txn=trace,columnar=warn");
  EXPECT_GT(row[6].GetInt8(), 0);

  // Explicit `RESET` restores startup `DbConfig` defaults.
  ASSERT_TRUE(sess->Execute("RESET rocksql.log_level").ok());
  ASSERT_TRUE(sess->Execute("RESET rocksql.log_components").ok());
  EXPECT_EQ(show_single("rocksql.log_level"), "info");
  EXPECT_EQ(show_single("rocksql.log_components"), "");
}

TEST(LoggingV2Test, ReopenLogFilePreservesRuntimeLevelsAfterLogrotateRename) {
  ScopedTempDir tmp("m3_reopen_log");
  const std::filesystem::path log_path = tmp.path() / "server.log";
  const std::filesystem::path rotated_path = tmp.path() / "server.log.1";

  ScopeExit restore_levels([]() noexcept {
    SetGlobalLogLevel(LogLevel::INFO);
    ResetAllComponentLogLevels();
  });

  LogConfig cfg;
  cfg.level = "info";
  cfg.file_path = log_path.string();
  cfg.format = LogFormat::JSON;
  cfg.async_mode = true;
  cfg.async_queue_size = 1024;
  cfg.flush_interval_sec = 0;

  ASSERT_TRUE(InitLogging(cfg).ok());

  // Live-tune global & component levels after startup, then write before rotate.
  SetGlobalLogLevel(LogLevel::DEBUG);
  ASSERT_TRUE(ApplyComponentLogLevels("txn=trace").ok());
  RSQL_LOG(OPS, INFO, "before_rotate_marker");
  FlushLogging();

  // Simulate external `logrotate` renaming the active log file.
  std::filesystem::rename(log_path, rotated_path);
  ASSERT_FALSE(std::filesystem::exists(log_path));

  ASSERT_TRUE(ReopenLogFile().ok());
  EXPECT_EQ(GetGlobalLogLevel(), LogLevel::DEBUG);
  EXPECT_EQ(FormatComponentLogLevels(), "txn=trace");

  RSQL_LOG(OPS, DEBUG, "after_rotate_debug_marker");
  FlushLogging();
  ShutdownLogging();

  // Verify the newly opened file exists and contains both `log_reopened` and
  // the post-rotate DEBUG event (proving runtime level survived reopen).
  ASSERT_TRUE(std::filesystem::exists(log_path));
  std::ifstream ifs(log_path);
  std::string content((std::istreambuf_iterator<char>(ifs)),
                      std::istreambuf_iterator<char>());
  EXPECT_NE(content.find("\"event\":\"log_reopened\""), std::string::npos)
      << content;
  EXPECT_NE(content.find("\"event\":\"after_rotate_debug_marker\""),
            std::string::npos)
      << content;
}

TEST(LoggingV2Test, HealthSummarySkipsIdleAndEmitsWhenActiveOrForced) {
  ScopedTempDir tmp("m3_health_summary");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.health_log_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  // 1. Completely idle database (0 sessions, 0 new commits, 0 backlog) skips.
  EXPECT_FALSE(db->EmitHealthSummaryNow(/*force=*/false));
  EXPECT_TRUE(capture.Lines().empty()) << capture.Joined();

  // 2. Forced tick emits complete health_summary snapshot.
  EXPECT_TRUE(db->EmitHealthSummaryNow(/*force=*/true));
  const std::string forced_logs = capture.Joined();
  EXPECT_NE(forced_logs.find("[info] [ops] health_summary"), std::string::npos)
      << forced_logs;
  EXPECT_NE(forced_logs.find("active_conns=0"), std::string::npos)
      << forced_logs;
  EXPECT_NE(forced_logs.find("mem_used_bytes="), std::string::npos)
      << forced_logs;
  EXPECT_NE(forced_logs.find("l0_files="), std::string::npos) << forced_logs;
  EXPECT_NE(forced_logs.find("gc_ts_lag="), std::string::npos) << forced_logs;
  EXPECT_NE(forced_logs.find("dropped_logs="), std::string::npos)
      << forced_logs;

  // 3. Opening a session makes `EmitHealthSummaryNow(false)` emit actively.
  capture.Clear();
  auto sess = db->CreateSession(/*conn_id=*/802);
  EXPECT_TRUE(db->EmitHealthSummaryNow(/*force=*/false));
  EXPECT_NE(capture.Joined().find("active_conns=1"), std::string::npos)
      << capture.Joined();
}

// -----------------------------------------------------------------------------
// Milestone 4: Lock-Free Sharded Flight Recorder, CRITICAL Dump & SQL Export
// -----------------------------------------------------------------------------

TEST(LoggingV2Test,
     FlightRecorderConcurrentStressWrapAroundAndCriticalAutoDump) {
  ClearFlightRecorderForTest();

  constexpr int kWriters = 8;
  constexpr int kEventsPerWriter = 500;
  std::atomic<bool> stop_readers{false};

  std::vector<std::thread> readers;
  readers.reserve(2);
  for (int r = 0; r < 2; ++r) {
    readers.emplace_back([&]() {
      while (!stop_readers.load(std::memory_order_acquire)) {
        const auto snap = SnapshotFlightRecorder(32);
        for (const FlightRecord& rec : snap) {
          EXPECT_NE(rec.seq, 0u);
        }
      }
    });
  }

  std::vector<std::thread> writers;
  writers.reserve(kWriters);
  for (int w = 0; w < kWriters; ++w) {
    writers.emplace_back([w]() {
      LogContext ctx;
      ctx.conn_id = static_cast<uint32_t>(900 + w);
      ctx.txn_id = static_cast<uint64_t>(1000 + w);
      ctx.query_id = static_cast<uint64_t>(2000 + w);
      ScopedLogContext guard(ctx);

      for (int i = 0; i < kEventsPerWriter; ++i) {
        RecordFlightEvent(LogComp::EXEC, FlightEvent::OP_SPILL_START, w, i,
                          w * 1000 + i);
      }
    });
  }

  for (auto& t : writers) {
    t.join();
  }
  stop_readers.store(true, std::memory_order_release);
  for (auto& t : readers) {
    t.join();
  }

  const auto snap = SnapshotFlightRecorder(64);
  ASSERT_EQ(snap.size(), 64u);
  for (size_t i = 1; i < snap.size(); ++i) {
    EXPECT_GE(snap[i - 1].ts_ns, snap[i].ts_ns);
  }

  // Verify `CRITICAL` triggers automatic Flight Recorder dump without recursion
  // in both TEXT and JSON formats.
  {
    ScopedLogCapture capture(LogLevel::CRITICAL, LogFormat::TEXT);
    RSQL_LOG(TXN, CRITICAL, "flight_recorder_critical_probe", KV("code", 77));
    const std::string logs = capture.Joined();
    EXPECT_NE(logs.find("[critical] [txn] flight_recorder_critical_probe"),
              std::string::npos)
        << logs;
    EXPECT_NE(logs.find("[error] [ops] flight_recorder_dump_begin"),
              std::string::npos)
        << logs;
    EXPECT_NE(logs.find("[error] [ops] flight_recorder_event"),
              std::string::npos)
        << logs;
    EXPECT_NE(logs.find("ev=\"op_spill_start\""), std::string::npos) << logs;
    EXPECT_NE(logs.find("[error] [ops] flight_recorder_dump_end"),
              std::string::npos)
        << logs;
  }

  {
    ScopedLogCapture capture(LogLevel::CRITICAL, LogFormat::JSON);
    RSQL_LOG(TXN, CRITICAL, "flight_recorder_critical_json_probe");
    const std::vector<std::string> lines = capture.Lines();
    ASSERT_GT(lines.size(), 3u);
    for (const std::string& ln : lines) {
      auto parsed = jsonb::ParseTextToBinary(ln);
      EXPECT_TRUE(parsed.ok()) << ln << " -> " << parsed.status().message();
    }
  }
}

TEST(LoggingV2Test, FlightRecorderSqlDumpDiagnosticsAndVirtualViewLockFree) {
  ClearFlightRecorderForTest();
  ScopedTempDir tmp("m4_flight_sql");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession(/*conn_id=*/910);

  // `Database::Open` recorded `db_open`; record one extra known event.
  RecordFlightEvent(LogComp::OPTIMIZER, FlightEvent::JOIN_GOO_FALLBACK, 24, 1,
                    999);

  // 1. Default 0-arg `rocksql_dump_diagnostics()`.
  auto dump0 = sess->Execute("SELECT rocksql_dump_diagnostics()");
  ASSERT_TRUE(dump0.ok()) << dump0.status().message();
  ASSERT_EQ(dump0.value()[0].rows.size(), 1u);
  const std::string text0 = dump0.value()[0].rows[0][0].GetText();
  EXPECT_NE(text0.find("=== RockSQL Diagnostics Dump ==="), std::string::npos)
      << text0;
  EXPECT_NE(text0.find("db_open"), std::string::npos) << text0;
  EXPECT_NE(text0.find("join_goo_fallback"), std::string::npos) << text0;

  // 2. Bounded 1-arg `rocksql_dump_diagnostics(1)`.
  auto dump1 = sess->Execute("SELECT rocksql_dump_diagnostics(1)");
  ASSERT_TRUE(dump1.ok()) << dump1.status().message();
  EXPECT_NE(
      dump1.value()[0].rows[0][0].GetText().find("flight_recorder_events=1"),
      std::string::npos);

  // 3. Explicit NULL returns NULL; non-positive returns 22023.
  auto dump_null = sess->Execute("SELECT rocksql_dump_diagnostics(NULL)");
  ASSERT_TRUE(dump_null.ok()) << dump_null.status().message();
  EXPECT_TRUE(dump_null.value()[0].rows[0][0].IsNull());

  auto dump_bad = sess->Execute("SELECT rocksql_dump_diagnostics(0)");
  ASSERT_FALSE(dump_bad.ok());
  EXPECT_EQ(dump_bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // 4. Structured 11-column virtual view `pg_catalog.rocksql_flight_recorder`.
  auto view_res = sess->Execute(
      "SELECT seq, ts, tid, comp, event, conn_id, txn_id, query_id, "
      "arg0, arg1, arg2 FROM pg_catalog.rocksql_flight_recorder "
      "WHERE event = 'join_goo_fallback'");
  ASSERT_TRUE(view_res.ok()) << view_res.status().message();
  ASSERT_EQ(view_res.value()[0].rows.size(), 1u);
  const auto& row = view_res.value()[0].rows[0];
  EXPECT_EQ(row[3].GetText(), "optimizer");
  EXPECT_EQ(row[4].GetText(), "join_goo_fallback");
  EXPECT_EQ(row[8].GetInt8(), 24);
  EXPECT_EQ(row[9].GetInt8(), 1);
  EXPECT_EQ(row[10].GetInt8(), 999);
}

// -----------------------------------------------------------------------------
// Milestone 4: Execution Engine Diagnostics (AQE, Spill, Skew)
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, ExecutionDiagnosticsLogsAqeEmptyBuildAndOperatorSpills) {
  ClearFlightRecorderForTest();
  ScopedTempDir tmp("m4_exec_diag");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession(/*conn_id=*/920);

  ASSERT_TRUE(sess->Execute("CREATE TABLE exec_big (k INT, pad TEXT)").ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE exec_empty (k INT)").ok());
  // Insert ~1200 rows with wide payload so 64kB work_mem triggers spill
  // deterministically in < 20ms.
  ASSERT_TRUE(sess->Execute("INSERT INTO exec_big "
                            "SELECT g % 50, repeat('x', 200) "
                            "FROM generate_series(1, 1200) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE exec_big").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE exec_empty").ok());

  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());
  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 0").ok());
  ASSERT_TRUE(sess->Execute("SET enable_nestloop = off").ok());
  ASSERT_TRUE(sess->Execute("SET enable_mergejoin = off").ok());
  ASSERT_TRUE(sess->Execute("SET enable_inlj = off").ok());

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT, "exec=debug");

  // 1. AQE-1 empty build skip (`INNER JOIN` against 0-row build table).
  ASSERT_TRUE(sess->Execute("SELECT count(*) FROM exec_big b "
                            "JOIN exec_empty e ON b.k = e.k")
                  .ok());

  // 2. External sort spill (no LIMIT so planner uses full Sort, not TopN).
  ASSERT_TRUE(
      sess->Execute("SELECT k, pad FROM exec_big ORDER BY pad, k").ok());

  // 3. HashAgg spill (wide group keys exceeding 64kB).
  ASSERT_TRUE(sess->Execute("SELECT pad || CAST(k AS TEXT), count(*) "
                            "FROM exec_big GROUP BY pad || CAST(k AS TEXT)")
                  .ok());

  // 4. Window spill (carry wide `pad` column into the partition store).
  ASSERT_TRUE(sess->Execute("SELECT k, pad, count(*) OVER (ORDER BY k) "
                            "FROM exec_big")
                  .ok());

  // 5. HashJoin spill (build carries wide `pad` exceeding 64kB).
  ASSERT_TRUE(
      sess->Execute(
              "SELECT count(*) FROM exec_big a "
              "JOIN exec_big b ON a.k = b.k WHERE a.pad <> '' AND b.pad <> ''")
          .ok());

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("aqe_empty_build_skip"), std::string::npos) << logs;
  EXPECT_NE(logs.find("sort_spill_started"), std::string::npos) << logs;
  EXPECT_NE(logs.find("window_spill_started"), std::string::npos) << logs;
  EXPECT_NE(logs.find("hash_join_spill_started"), std::string::npos) << logs;

  // Verify Flight Recorder captured execution events as well.
  const auto snap = SnapshotFlightRecorder(128);
  bool saw_spill = false;
  bool saw_aqe = false;
  for (const FlightRecord& r : snap) {
    if (r.event == FlightEvent::OP_SPILL_START) {
      saw_spill = true;
    }
    if (r.event == FlightEvent::AQE_EMPTY_BUILD_SKIP) {
      saw_aqe = true;
    }
  }
  EXPECT_TRUE(saw_aqe);
  EXPECT_TRUE(saw_spill);
}

// -----------------------------------------------------------------------------
// Milestone 4: Optimizer & Plan Cache Diagnostics (GOO, Stats, Plan Cache, PSP)
// -----------------------------------------------------------------------------

TEST(LoggingV2Test,
     OptimizerDiagnosticsLogsGooFallbackMissingStatsAndPlanCache) {
  ClearFlightRecorderForTest();
  ScopedTempDir tmp("m4_opt_diag");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession(/*conn_id=*/925);

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE opt_nostats (k INT PRIMARY KEY, v INT)")
          .ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE opt_j (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE opt_pc (k INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO opt_pc "
                            "SELECT g, g FROM generate_series(1, 20) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE opt_pc").ok());

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE opt_psp (k INT PRIMARY KEY, skew_col INT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE INDEX idx_opt_psp_skew ON opt_psp (skew_col)")
          .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO opt_psp "
                            "SELECT g, CASE WHEN g <= 90 THEN 1 ELSE g END "
                            "FROM generate_series(1, 100) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE opt_psp").ok());

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT, "optimizer=debug");

  // 1. Missing statistics fallback (`opt_nostats` has never been ANALYZEd).
  ASSERT_TRUE(
      sess->Execute("SELECT count(*) FROM opt_nostats WHERE v > 0").ok());

  // 2. 21-way join exceeds `kMaxDphypNodes (20)` -> GOO + Linearized DP.
  std::string join_sql = "SELECT count(*) FROM opt_j t0";
  for (int i = 1; i <= 20; ++i) {
    join_sql += " JOIN opt_j t" + std::to_string(i) + " ON t" +
                std::to_string(i - 1) + ".id = t" + std::to_string(i) + ".id";
  }
  ASSERT_TRUE(sess->Execute(join_sql).ok());

  // 3. Generic vs Custom mode decision (6 executions via Extended Protocol) +
  //    DDL invalidation.
  ASSERT_TRUE(
      sess->Parse("q_pc", "SELECT count(*) FROM opt_pc WHERE v > $1", {}).ok());
  for (int i = 0; i < 6; ++i) {
    ASSERT_TRUE(sess->BindText("p_pc", "q_pc", {"5"}).ok());
    ASSERT_TRUE(sess->ExecutePortal("p_pc", 0).ok());
    sess->Sync();
  }
  ASSERT_TRUE(sess->Execute("ALTER TABLE opt_pc ADD COLUMN extra INT").ok());
  ASSERT_TRUE(sess->BindText("p_pc", "q_pc", {"5"}).ok());
  ASSERT_TRUE(sess->ExecutePortal("p_pc", 0).ok());
  sess->Sync();

  // 4. PSP bucket classification, miss, and hit on skewed indexed column.
  ASSERT_TRUE(sess->Parse("q_psp",
                          "SELECT count(*) FROM opt_psp WHERE skew_col = $1",
                          {})
                  .ok());
  ASSERT_TRUE(sess->BindText("p_psp", "q_psp", {"1"}).ok());
  ASSERT_TRUE(sess->ExecutePortal("p_psp", 0).ok());
  sess->Sync();
  ASSERT_TRUE(sess->BindText("p_psp", "q_psp", {"1"}).ok());
  ASSERT_TRUE(sess->ExecutePortal("p_psp", 0).ok());
  sess->Sync();

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("cost_model_missing_stats_fallback"), std::string::npos)
      << logs;
  EXPECT_NE(logs.find("join_order_goo_fallback"), std::string::npos) << logs;
  EXPECT_NE(logs.find("plan_cache_mode_decision"), std::string::npos) << logs;
  EXPECT_NE(logs.find("plan_cache_invalidated"), std::string::npos) << logs;
  EXPECT_NE(logs.find("psp_bucket_classified"), std::string::npos) << logs;
  EXPECT_NE(logs.find("psp_cache_miss"), std::string::npos) << logs;
  EXPECT_NE(logs.find("psp_cache_hit"), std::string::npos) << logs;

  // Verify Flight Recorder captured both `join_goo_fallback` and
  // `plan_cache_invalidate`.
  const auto snap = SnapshotFlightRecorder(128);
  bool saw_goo = false;
  bool saw_inval = false;
  for (const FlightRecord& r : snap) {
    if (r.event == FlightEvent::JOIN_GOO_FALLBACK) {
      saw_goo = true;
    }
    if (r.event == FlightEvent::PLAN_CACHE_INVALIDATE) {
      saw_inval = true;
    }
  }
  EXPECT_TRUE(saw_goo);
  EXPECT_TRUE(saw_inval);
}

}  // namespace
}  // namespace rocksql
