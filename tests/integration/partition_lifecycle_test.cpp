// =============================================================================
// tests/integration/partition_lifecycle_test.cpp — Partition Lifecycle Tests
// =============================================================================
//
// End-to-end integration, deadlock, concurrency, and restart persistence tests
// for Partition Lifecycle Management:
//   - On-demand auto-partition creation (`INSERT`, `COPY FROM`, `ON CONFLICT
//     DO UPDATE` cross-partition move, `UPDATE` cross-partition move)
//   - Explicit `BEGIN ... COMMIT` + `REPEATABLE READ` multi-partition RYOW,
//     `ROLLBACK`, `LOCK TABLE` self-conflict (`55000`), and concurrent `DROP
//     TABLE parent` cross-owner FIFO deadlock (`40P01`)
//   - 57-byte parent name alphabetical inversion (`child_name < parent_name`)
//   - Temporal lookahead pre-creation (`partition_precreate = 2` & `0`) via
//     injectable `PartitionClockFn` + `RunPartitionMaintenanceNow()`
//   - TTL `retention` reclamation (`range_upper <= now - retention`, `NOWAIT`
//     skip under active `SELECT`, incoming-FK skip, dependent-view skip,
//     `DeferredDropQueue` GC, `PlanCache` refresh, `pg_class.reloptions`)
//   - Online `ALTER TABLE parent SET/RESET (...)` (pure + mixed with
//     `toast_threshold`, explicit txn, zero `40001` on `REPEATABLE READ`)
//   - Multi-threaded rollover + live `PartitionLifecycleWorker` stress test
//   - Restart persistence across `Database::Close()` + `Database::Open()`
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/resource_scheduler.hpp"
#include "server/session.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

int64_t ParseUtcTs(std::string_view text) {
  auto res = Value::ParseFromText(LogicalType{TypeId::TIMESTAMPTZ}, text);
  EXPECT_TRUE(res.ok()) << "Failed to parse timestamp '" << text
                        << "': " << res.status().message();
  return res.value().GetTimestampTz();
}

struct LifecycleTestDb {
  std::filesystem::path dir;
  std::filesystem::path copy_dir;
  DbConfig cfg;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit LifecycleTestDb(std::string_view suffix,
                           uint64_t part_maint_interval_ms = 0) {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    dir = std::filesystem::temp_directory_path() /
          ("rocksql_part_lifecycle_" + std::string(suffix) + "_" +
           std::to_string(ts));
    copy_dir = dir / "copy_in";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(copy_dir, ec);

    cfg.data_dir = (dir / "db").string();
    cfg.copy_allowed_dir = copy_dir.string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    cfg.partition_maintenance_interval_ms = part_maint_interval_ms;

    Reopen();
  }

  ~LifecycleTestDb() {
    session.reset();
    db.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  void Reopen() {
    session.reset();
    db.reset();
    auto open_res = Database::Open(cfg);
    ASSERT_TRUE(open_res.ok()) << open_res.status().message();
    db = std::move(open_res).value();
    session = db->CreateSession();
  }

  QueryResult MustExec(std::string_view sql, Session* s = nullptr) {
    Session* target = (s != nullptr) ? s : session.get();
    auto res = target->Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  -> "
                          << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecStatus(std::string_view sql, Session* s = nullptr) {
    Session* target = (s != nullptr) ? s : session.get();
    auto res = target->Execute(sql);
    return res.ok() ? Status::Ok() : res.status();
  }

  int64_t ScalarInt(std::string_view sql, Session* s = nullptr) {
    QueryResult qr = MustExec(sql, s);
    EXPECT_EQ(qr.rows.size(), 1u);
    if (qr.rows.empty() || qr.rows[0].empty()) {
      return -1;
    }
    const Value& v = qr.rows[0][0];
    if (v.Type().id == TypeId::INT4) {
      return v.GetInt4();
    }
    return v.GetInt8();
  }
};

TEST(PartitionLifecycleTest,
     AutoCreateOnInsertCopyUpsertAndCrossPartitionUpdate) {
  LifecycleTestDb t("auto_dml");

  // Reference table for inherited outgoing FK enforcement.
  t.MustExec("CREATE TABLE tenants (tid INT PRIMARY KEY)");
  t.MustExec("INSERT INTO tenants VALUES (1), (2)");

  // 1. Temporal auto-partitioned parent with inherited CHECK, FK, secondary
  //    B-Tree index, and `columnar_mode = 'replica'`.
  t.MustExec(
      "CREATE TABLE events ("
      "  ts TIMESTAMPTZ NOT NULL,"
      "  id INT NOT NULL,"
      "  tid INT NOT NULL REFERENCES tenants(tid),"
      "  val INT CHECK (val >= 0),"
      "  PRIMARY KEY (ts, id)"
      ") PARTITION BY RANGE (ts) "
      "WITH (partition_interval = '1 day', retention = '7 days', "
      "      partition_precreate = 3, columnar_mode = 'replica')");

  // Metadata-only CREATE TABLE starts with 0 children.
  auto parent = t.db->catalog()->GetTable("public", "events").value();
  EXPECT_TRUE(t.db->catalog()->GetChildPartitionIds(parent->table_id).empty());

  // Verify `pg_class.reloptions` exposes Stage 1C lifecycle options.
  QueryResult relopts = t.MustExec(
      "SELECT reloptions::text FROM pg_catalog.pg_class "
      "WHERE relname = 'events'");
  ASSERT_EQ(relopts.rows.size(), 1u);
  const std::string opt_str = relopts.rows[0][0].ToPgText();
  EXPECT_NE(opt_str.find("partition_interval=1 day"), std::string::npos)
      << opt_str;
  EXPECT_NE(opt_str.find("retention=7 days"), std::string::npos) << opt_str;
  EXPECT_NE(opt_str.find("partition_precreate=3"), std::string::npos)
      << opt_str;

  // Add logical secondary index on parent BEFORE auto-partitions exist so
  // auto-created children must automatically clone it.
  t.MustExec("CREATE INDEX idx_events_val ON events (val)");

  // On-demand `INSERT` across two days creates 2 children automatically.
  t.MustExec(
      "INSERT INTO events VALUES "
      "('2026-03-10 08:00:00+00', 1, 1, 100),"
      "('2026-03-11 22:30:00+00', 2, 2, 200)");

  auto child_ids = t.db->catalog()->GetChildPartitionIds(parent->table_id);
  ASSERT_EQ(child_ids.size(), 2u);
  for (uint32_t cid : child_ids) {
    auto child = t.db->catalog()->GetTableById(cid).value();
    EXPECT_TRUE(child->auto_created_partition);
    EXPECT_EQ(child->indexes.size(), 1u);
    EXPECT_TRUE(child->columnar_replica.has_value());
    EXPECT_GT(child->columnar_replica->replica_id, 0u);
  }

  // Inherited outgoing FK and CHECK constraints are enforced on auto children.
  EXPECT_EQ(t.ExecStatus("INSERT INTO events VALUES "
                         "('2026-03-10 09:00:00+00', 3, 999, 50)")
                .sql_state(),
            SqlState::FOREIGN_KEY_VIOLATION);
  EXPECT_EQ(t.ExecStatus("INSERT INTO events VALUES "
                         "('2026-03-10 09:00:00+00', 4, 1, -5)")
                .sql_state(),
            SqlState::CHECK_VIOLATION);

  // `COPY FROM` into a brand-new day (`2026-03-12`) auto-creates a 3rd child!
  const std::filesystem::path csv_path = t.copy_dir / "events.csv";
  {
    std::ofstream ofs(csv_path);
    ofs << "2026-03-12 04:15:00+00,3,1,300\n";
    ofs << "2026-03-12 19:45:00+00,4,2,400\n";
  }
  t.MustExec("COPY events FROM '" + csv_path.string() + "' (FORMAT csv)");
  EXPECT_EQ(t.db->catalog()->GetChildPartitionIds(parent->table_id).size(), 3u);
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM events"), 4);

  // `ON CONFLICT DO UPDATE` moving a row into a brand-new day (`2026-03-13`)
  // triggers on-demand auto-creation of a 4th child!
  t.MustExec(
      "INSERT INTO events VALUES ('2026-03-10 08:00:00+00', 1, 1, 111) "
      "ON CONFLICT (ts, id) DO UPDATE "
      "SET ts = '2026-03-13 01:00:00+00', val = EXCLUDED.val");
  EXPECT_EQ(t.db->catalog()->GetChildPartitionIds(parent->table_id).size(), 4u);
  EXPECT_EQ(t.ScalarInt("SELECT val FROM events WHERE id = 1"), 111);

  // `UPDATE` moving a row into a brand-new day (`2026-03-14`) auto-creates a
  // 5th child!
  t.MustExec("UPDATE events SET ts = '2026-03-14 12:00:00+00' WHERE id = 2");
  EXPECT_EQ(t.db->catalog()->GetChildPartitionIds(parent->table_id).size(), 5u);
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM events"), 4);

  // 2. Integer `RANGE` auto-partitioning (including negative keys!).
  t.MustExec(
      "CREATE TABLE buckets (k INT NOT NULL, label TEXT, PRIMARY KEY (k)) "
      "PARTITION BY RANGE (k) WITH (partition_interval = 100)");
  t.MustExec(
      "INSERT INTO buckets VALUES (-50, 'neg'), (0, 'zero'), (250, 'p')");
  auto b_parent = t.db->catalog()->GetTable("public", "buckets").value();
  EXPECT_EQ(t.db->catalog()->GetChildPartitionIds(b_parent->table_id).size(),
            3u);
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM buckets WHERE k < 0"), 1);
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM buckets"), 3);
}

TEST(PartitionLifecycleTest,
     ExplicitTxnRepeatableReadRyowRollbackAndDeadlockGuards) {
  LifecycleTestDb t("rr_ryow_deadlock");

  t.MustExec(
      "CREATE TABLE metrics ("
      "  ts INT NOT NULL,"
      "  id INT NOT NULL,"
      "  v INT,"
      "  PRIMARY KEY (ts, id)"
      ") PARTITION BY RANGE (ts) WITH (partition_interval = '100')");

  // 1. Explicit `REPEATABLE READ` transaction adopting 3 consecutive newly
  //    auto-created partitions (INSERT -> SELECT -> INSERT -> SELECT ->
  //    cross-partition UPDATE -> COMMIT).
  t.MustExec("BEGIN ISOLATION LEVEL REPEATABLE READ");
  t.MustExec("INSERT INTO metrics VALUES (10, 1, 100)");
  EXPECT_EQ(t.ScalarInt("SELECT sum(v) FROM metrics"), 100);

  t.MustExec("INSERT INTO metrics VALUES (110, 2, 200)");
  EXPECT_EQ(t.ScalarInt("SELECT sum(v) FROM metrics"), 300);

  t.MustExec("UPDATE metrics SET ts = 210, v = 250 WHERE id = 2");
  EXPECT_EQ(t.ScalarInt("SELECT sum(v) FROM metrics"), 350);
  t.MustExec("COMMIT");

  // Verify fresh session sees all committed rows across all 3 partitions.
  auto reader = t.db->CreateSession();
  EXPECT_EQ(t.ScalarInt("SELECT sum(v) FROM metrics", reader.get()), 350);
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM metrics", reader.get()), 2);

  // 2. Explicit `ROLLBACK`: newly auto-created partition persists (autonomous
  //    DDL), while the user's rolled-back row does NOT persist.
  t.MustExec("BEGIN");
  t.MustExec("INSERT INTO metrics VALUES (310, 3, 999)");
  t.MustExec("ROLLBACK");
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM metrics"), 2);
  auto parent = t.db->catalog()->GetTable("public", "metrics").value();
  EXPECT_EQ(t.db->catalog()->GetChildPartitionIds(parent->table_id).size(), 4u);

  // 3. Direct self-conflict inside explicit transaction (`ALTER TABLE metrics`
  //    holds `ACCESS_EXCLUSIVE(metrics)` inside `BEGIN`, followed by
  //    auto-partition `INSERT`) fails immediately with `55000`.
  t.MustExec("BEGIN");
  t.MustExec("ALTER TABLE metrics ADD COLUMN extra INT");
  Status self_st = t.ExecStatus("INSERT INTO metrics VALUES (410, 4, 400, 1)");
  EXPECT_EQ(self_st.sql_state(), SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE);
  t.MustExec("ROLLBACK");

  // 4. Cross-owner FIFO deadlock guard:
  //    - Session A holds `ROW_EXCLUSIVE(metrics)` via an active `BEGIN; INSERT`
  //      into an existing bucket.
  //    - Session B runs `DROP TABLE metrics` (blocks on `ACCESS_EXCLUSIVE`
  //      waiting behind Session A).
  //    - Session A then inserts into a brand-new bucket (`510`), spawning an
  //      autonomous DDL owner requesting `SUE(metrics)` which queues behind
  //      Session B (`A -> auto -> B -> A`).
  //    - Delegated WFG cycle detection must immediately fail Session A with
  //      `40P01` (zero hang!), letting Session B's `DROP TABLE` complete!
  auto sess_a = t.db->CreateSession();
  auto sess_b = t.db->CreateSession();

  t.MustExec("BEGIN", sess_a.get());
  t.MustExec("INSERT INTO metrics VALUES (20, 99, 1)", sess_a.get());

  const std::string parent_mdl_key =
      LockManager::EncodeTableMdlKey("public", "metrics");
  LockManager* lm = t.db->txn_manager()->lock_manager();
  ASSERT_NE(lm, nullptr);

  std::atomic<bool> drop_ok{false};
  std::thread t_drop([&]() {
    auto res = sess_b->Execute("DROP TABLE metrics");
    drop_ok.store(res.ok(), std::memory_order_release);
  });

  while (!lm->HasWaiterOnKey(parent_mdl_key)) {
    std::this_thread::yield();
  }

  const auto t0 = std::chrono::steady_clock::now();
  Status dl_st =
      t.ExecStatus("INSERT INTO metrics VALUES (510, 5, 500)", sess_a.get());
  const auto elapsed = std::chrono::steady_clock::now() - t0;

  EXPECT_EQ(dl_st.sql_state(), SqlState::DEADLOCK_DETECTED);
  EXPECT_LT(elapsed, std::chrono::milliseconds(2000));

  t.MustExec("ROLLBACK", sess_a.get());
  t_drop.join();
  EXPECT_TRUE(drop_ok.load(std::memory_order_acquire));
}

TEST(PartitionLifecycleTest, LongParentNameAlphabeticalInversionZeroDeadlock) {
  LifecycleTestDb t("long_name_inversion");

  // 60-byte parent name starting with `'z'`: every bucket suffix (`__p_0` =
  // 5 bytes, total 65 > 63) triggers 63-byte truncation with `"_<8hex>__p_..."`
  // (`'_' < 'z'`), so EVERY auto-created child name sorts `< parent_name`!
  const std::string parent_name =
      "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz_ev";
  ASSERT_EQ(parent_name.size(), 60u);

  t.MustExec("CREATE TABLE " + parent_name +
             " (k INT NOT NULL, v INT, PRIMARY KEY (k)) "
             "PARTITION BY RANGE (k) WITH (partition_interval = 100)");

  // Run concurrent writers + online `ALTER TABLE SET` to verify zero AB-BA
  // deadlocks even when `child_name < parent_name`.
  constexpr int kWriters = 4;
  constexpr int kRowsPerWriter = 15;
  std::atomic<int> errors{0};
  std::vector<std::thread> threads;
  threads.reserve(kWriters + 1);

  for (int w = 0; w < kWriters; ++w) {
    threads.emplace_back([&, w]() {
      auto s = t.db->CreateSession();
      for (int i = 0; i < kRowsPerWriter; ++i) {
        const int key = (w * kRowsPerWriter + i) * 100 + 7;
        Status st = t.ExecStatus("INSERT INTO " + parent_name + " VALUES (" +
                                     std::to_string(key) + ", " +
                                     std::to_string(i) + ")",
                                 s.get());
        if (!st.ok()) {
          errors.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  threads.emplace_back([&]() {
    auto s = t.db->CreateSession();
    for (int i = 0; i < 6; ++i) {
      (void)t.ExecStatus(
          "ALTER TABLE " + parent_name + " SET (partition_interval = 100)",
          s.get());
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  });

  for (auto& th : threads) {
    th.join();
  }

  EXPECT_EQ(errors.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM " + parent_name),
            kWriters * kRowsPerWriter);

  // Verify every auto-created child name obeys PG's 63-byte identifier cap.
  auto parent = t.db->catalog()->GetTable("public", parent_name).value();
  auto child_ids = t.db->catalog()->GetChildPartitionIds(parent->table_id);
  ASSERT_EQ(child_ids.size(), static_cast<size_t>(kWriters * kRowsPerWriter));
  for (uint32_t cid : child_ids) {
    auto child = t.db->catalog()->GetTableById(cid).value();
    EXPECT_LE(child->table_name.size(), 63u);
    EXPECT_LT(child->table_name, parent_name);
  }
}

TEST(PartitionLifecycleTest, LookaheadPreCreationAndZeroPrecreateOption) {
  std::atomic<int64_t> fake_now{ParseUtcTs("2026-06-01 10:00:00+00")};
  LifecycleTestDb t("lookahead");

  t.db->SetPartitionClockForTest(
      [&fake_now]() { return fake_now.load(std::memory_order_acquire); });

  t.MustExec(
      "CREATE TABLE ts_look (ts TIMESTAMPTZ NOT NULL, v INT) "
      "PARTITION BY RANGE (ts) "
      "WITH (partition_interval = '1 day')");  // default partition_precreate = 2

  t.MustExec(
      "CREATE TABLE ts_no_look (ts TIMESTAMPTZ NOT NULL, v INT) "
      "PARTITION BY RANGE (ts) "
      "WITH (partition_interval = '1 day', partition_precreate = 0)");

  // Pass 1: `ts_look` gets 3 partitions (2026-06-01, 02, 03); `ts_no_look` gets
  // 0 background partitions.
  auto pass1 = t.db->RunPartitionMaintenanceNow();
  ASSERT_TRUE(pass1.ok()) << pass1.status().message();
  EXPECT_EQ(pass1.value().parents_scanned, 2u);
  EXPECT_EQ(pass1.value().partitions_precreated, 3u);

  auto p_look = t.db->catalog()->GetTable("public", "ts_look").value();
  auto p_no = t.db->catalog()->GetTable("public", "ts_no_look").value();
  EXPECT_EQ(t.db->catalog()->GetChildPartitionIds(p_look->table_id).size(), 3u);
  EXPECT_EQ(t.db->catalog()->GetChildPartitionIds(p_no->table_id).size(), 0u);

  // Pass 2 at same timestamp is completely idempotent (`0` newly created).
  auto pass2 = t.db->RunPartitionMaintenanceNow();
  ASSERT_TRUE(pass2.ok());
  EXPECT_EQ(pass2.value().partitions_precreated, 0u);

  // Advance clock by 1 day -> creates exactly 1 new future bucket (2026-06-04).
  fake_now.store(ParseUtcTs("2026-06-02 10:00:00+00"),
                 std::memory_order_release);
  auto pass3 = t.db->RunPartitionMaintenanceNow();
  ASSERT_TRUE(pass3.ok());
  EXPECT_EQ(pass3.value().partitions_precreated, 1u);
  EXPECT_EQ(t.db->catalog()->GetChildPartitionIds(p_look->table_id).size(), 4u);

  // On-demand `INSERT` still works cleanly on `ts_no_look` (`precreate = 0`).
  t.MustExec("INSERT INTO ts_no_look VALUES ('2026-06-02 12:00:00+00', 42)");
  EXPECT_EQ(t.db->catalog()->GetChildPartitionIds(p_no->table_id).size(), 1u);
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM ts_no_look"), 1);
}

TEST(PartitionLifecycleTest, TtlRetentionDropNowaitFkViewGuardsAndPlanCache) {
  std::atomic<int64_t> fake_now{ParseUtcTs("2026-03-10 00:00:00+00")};
  LifecycleTestDb t("ttl_guards");

  t.db->SetPartitionClockForTest(
      [&fake_now]() { return fake_now.load(std::memory_order_acquire); });

  // 1. Create parent with `partition_interval = '1 day'`, `retention = '3
  //    days'`, `partition_precreate = 0` so we control exact child creation.
  t.MustExec(
      "CREATE TABLE logs ("
      "  ts TIMESTAMPTZ NOT NULL,"
      "  id INT NOT NULL,"
      "  msg TEXT,"
      "  PRIMARY KEY (ts, id)"
      ") PARTITION BY RANGE (ts) "
      "WITH (partition_interval = '1 day', retention = '3 days', "
      "      partition_precreate = 0)");

  // Create 4 daily partitions: Mar 05, Mar 06, Mar 07, Mar 08.
  t.MustExec(
      "INSERT INTO logs VALUES "
      "('2026-03-05 12:00:00+00', 1, 'd05'),"
      "('2026-03-06 12:00:00+00', 2, 'd06'),"
      "('2026-03-07 12:00:00+00', 3, 'd07'),"
      "('2026-03-08 12:00:00+00', 4, 'd08')");
  // Also attach a manual `MAXVALUE` future partition — must NEVER be dropped.
  t.MustExec(
      "CREATE TABLE logs_future PARTITION OF logs "
      "FOR VALUES FROM ('2026-03-20 00:00:00+00') TO (MAXVALUE)");

  // Prepare a cached query on `logs` via Extended Query Protocol (`Parse` /
  // `Bind` / `ExecutePortal`) to verify `PlanCache` invalidation via
  // `topology_epoch` after TTL drops.
  ASSERT_TRUE(
      t.session->Parse("count_logs", "SELECT count(*) FROM logs", {}).ok());
  auto exec_prepared_count = [&]() -> int64_t {
    Status b_st = t.session->BindValues("p_cnt", "count_logs", {});
    EXPECT_TRUE(b_st.ok()) << b_st.message();
    auto e_res = t.session->ExecutePortal("p_cnt", /*max_rows=*/0);
    EXPECT_TRUE(e_res.ok()) << e_res.status().message();
    if (!e_res.ok() || e_res.value().rows.empty()) {
      return -1;
    }
    return e_res.value().rows[0][0].GetInt8();
  };
  EXPECT_EQ(exec_prepared_count(), 4);

  // Hold an active `SELECT` lock on `logs__p_20260306` in another session to
  // prove `NOWAIT` skips contended children without stalling OLTP.
  auto reader_sess = t.db->CreateSession();
  t.MustExec("BEGIN", reader_sess.get());
  EXPECT_EQ(
      t.ScalarInt("SELECT count(*) FROM logs__p_20260306", reader_sess.get()),
      1);

  // Attach an incoming FK referencing `logs__p_20260305` directly? Wait: let's
  // test incoming FK on a separate parent's child AND dependent view on
  // `logs__p_20260305`? Let's test `logs__p_20260305` with a dependent view,
  // and `logs__p_20260306` under `NOWAIT` lock, while `logs__p_20260307` has
  // `upper = 2026-03-08 > cutoff (2026-03-07)` so it's retained!
  // Let's also create a second parent `fk_logs` whose child has an incoming FK.
  t.MustExec("CREATE VIEW v_logs_05 AS SELECT id FROM logs__p_20260305");

  t.MustExec(
      "CREATE TABLE fk_logs (ts TIMESTAMPTZ NOT NULL, id INT NOT NULL, "
      "PRIMARY KEY (ts, id)) PARTITION BY RANGE (ts) "
      "WITH (partition_interval = '1 day', retention = '3 days', "
      "      partition_precreate = 0)");
  t.MustExec("INSERT INTO fk_logs VALUES ('2026-03-05 12:00:00+00', 10)");
  t.MustExec(
      "CREATE TABLE ext_ref (ts TIMESTAMPTZ, id INT, "
      "FOREIGN KEY (ts, id) REFERENCES fk_logs__p_20260305 (ts, id))");

  // At `now = 2026-03-10 00:00:00+00`, `cutoff = 2026-03-07 00:00:00+00`:
  //   - `logs__p_20260305` (`upper = Mar 06 <= Mar 07`): skipped (view)
  //   - `logs__p_20260306` (`upper = Mar 07 <= Mar 07`): skipped (NOWAIT lock)
  //   - `logs__p_20260307` (`upper = Mar 08 >  Mar 07`): retained!
  //   - `logs__p_20260308` (`upper = Mar 09 >  Mar 07`): retained!
  //   - `logs_future`      (`upper = MAXVALUE`):         retained!
  //   - `fk_logs__p_20260305` (`upper = Mar 06 <= Mar 07`): skipped (incoming FK)
  auto s1 = t.db->RunPartitionMaintenanceNow();
  ASSERT_TRUE(s1.ok()) << s1.status().message();
  EXPECT_EQ(s1.value().partitions_dropped_ttl, 0u);
  EXPECT_EQ(s1.value().partitions_skipped_views, 1u);
  EXPECT_EQ(s1.value().partitions_skipped_locked, 1u);
  EXPECT_EQ(s1.value().partitions_skipped_fk, 1u);

  // Release `reader_sess` lock on `logs__p_20260306` -> next tick drops it!
  t.MustExec("COMMIT", reader_sess.get());
  auto s2 = t.db->RunPartitionMaintenanceNow();
  ASSERT_TRUE(s2.ok());
  EXPECT_EQ(s2.value().partitions_dropped_ttl, 1u);
  EXPECT_FALSE(t.db->catalog()->GetTable("public", "logs__p_20260306").ok());
  EXPECT_TRUE(t.db->catalog()->GetTable("public", "logs__p_20260307").ok());
  EXPECT_TRUE(t.db->catalog()->GetTable("public", "logs_future").ok());

  // Prepared statement on parent transparently refreshes via `topology_epoch`!
  EXPECT_EQ(exec_prepared_count(), 3);

  // Drop the view & incoming FK, then run maintenance + GC to confirm clean
  // reclamation of both expired partitions and `DeferredDropQueue` ranges.
  t.MustExec("DROP VIEW v_logs_05");
  t.MustExec("DROP TABLE ext_ref");
  auto s3 = t.db->RunPartitionMaintenanceNow();
  ASSERT_TRUE(s3.ok());
  EXPECT_EQ(s3.value().partitions_dropped_ttl, 2u);
  EXPECT_EQ(exec_prepared_count(), 2);

  auto gc_res = t.db->RunGcNow();
  ASSERT_TRUE(gc_res.ok()) << gc_res.status().message();
}

TEST(PartitionLifecycleTest, OnlineAlterTableSetResetPolicyWithChildren) {
  LifecycleTestDb t("online_alter_policy");

  t.MustExec(
      "CREATE TABLE sensor ("
      "  ts TIMESTAMPTZ NOT NULL,"
      "  val TEXT"
      ") PARTITION BY RANGE (ts) "
      "WITH (partition_interval = '1 day', retention = '7 days')");

  // Create an existing child partition first.
  t.MustExec("INSERT INTO sensor VALUES ('2026-04-01 05:00:00+00', 'a')");

  // Open a concurrent `REPEATABLE READ` writer on the existing child BEFORE
  // reconfiguring parent's lifecycle policy: online policy mutation bumps ONLY
  // `replica_epoch`, so this writer must NOT abort with `40001`!
  auto writer = t.db->CreateSession();
  t.MustExec("BEGIN ISOLATION LEVEL REPEATABLE READ", writer.get());
  t.MustExec("INSERT INTO sensor VALUES ('2026-04-01 06:00:00+00', 'b')",
             writer.get());

  // Pure policy `ALTER TABLE parent SET (...)` inside an explicit transaction
  // succeeds and skips child propagation cleanly (zero `22023` on child!).
  t.MustExec("BEGIN");
  t.MustExec(
      "ALTER TABLE sensor SET (partition_interval = '12 hours', "
      "retention = '30 days', partition_precreate = 5)");
  t.MustExec("COMMIT");

  // Mixed parent-only + child-propagating `SET (...)` updates parent policy
  // AND propagates `toast_threshold` to existing child without failing `22023`.
  t.MustExec(
      "ALTER TABLE sensor SET (retention = '14 days', toast_threshold = 4096)");

  auto child =
      t.db->catalog()->GetTable("public", "sensor__p_20260401").value();
  EXPECT_EQ(child->toast_options.toast_threshold, 4096u);

  // Concurrent `REPEATABLE READ` writer commits cleanly with zero `40001`!
  t.MustExec("COMMIT", writer.get());
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM sensor"), 2);

  // Reject policy option directly on concrete child partition (`22023`).
  EXPECT_EQ(
      t.ExecStatus(
           "ALTER TABLE sensor__p_20260401 SET (partition_interval = '1 day')")
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);

  // `RESET` clears policy options cleanly; once `partition_interval` is reset,
  // creating a `DEFAULT` partition becomes allowed, and re-enabling
  // `partition_interval` while `DEFAULT` exists is rejected with `22023`!
  t.MustExec(
      "ALTER TABLE sensor RESET (partition_interval, retention, "
      "partition_precreate)");
  auto p_reset = t.db->catalog()->GetTable("public", "sensor").value();
  EXPECT_FALSE(p_reset->partition_policy.has_value());

  t.MustExec("CREATE TABLE sensor_def PARTITION OF sensor DEFAULT");
  EXPECT_EQ(
      t.ExecStatus("ALTER TABLE sensor SET (partition_interval = '1 day')")
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);
}

TEST(PartitionLifecycleTest,
     MultiThreadedRolloverAndLiveBackgroundWorkerStress) {
  // Declare `fake_now` strictly BEFORE `LifecycleTestDb t` so it outlives the
  // live `PartitionLifecycleWorker` thread joined in `~Database()`.
  std::atomic<int64_t> fake_now{ParseUtcTs("2026-08-10 00:00:00+00")};

  // Enable live `PartitionLifecycleWorker` thread (`50 ms` interval).
  LifecycleTestDb t("mt_live_worker", /*part_maint_interval_ms=*/50);

  // Verify `POSTMASTER_RO` GUC `partition_maintenance_interval_ms` and live
  // `ResourceSchedulerSnapshot::partition_maintenance_thread_running`.
  QueryResult show_guc = t.MustExec("SHOW partition_maintenance_interval_ms");
  ASSERT_EQ(show_guc.rows.size(), 1u);
  EXPECT_EQ(show_guc.rows[0][0].ToPgText(), "50");
  EXPECT_TRUE(t.db->resource_scheduler()
                  ->GetSnapshot()
                  .partition_maintenance_thread_running);

  t.db->SetPartitionClockForTest(
      [&fake_now]() { return fake_now.load(std::memory_order_acquire); });

  t.MustExec(
      "CREATE TABLE stream_ev ("
      "  ts TIMESTAMPTZ NOT NULL,"
      "  worker_id INT NOT NULL,"
      "  seq INT NOT NULL,"
      "  PRIMARY KEY (ts, worker_id, seq)"
      ") PARTITION BY RANGE (ts) "
      "WITH (partition_interval = '1 day', retention = '5 days', "
      "      partition_precreate = 2)");

  // 8 concurrent writers slamming across 6 rolling days while the live
  // background `PartitionLifecycleWorker` pre-creates & drops old partitions.
  constexpr int kWorkers = 8;
  constexpr int kRowsPerWorker = 24;
  std::atomic<int> failures{0};
  std::vector<std::thread> writers;
  writers.reserve(kWorkers);

  for (int w = 0; w < kWorkers; ++w) {
    writers.emplace_back([&, w]() {
      auto s = t.db->CreateSession();
      for (int i = 0; i < kRowsPerWorker; ++i) {
        const int day = 10 + (i % 6);  // Aug 10 .. Aug 15
        const std::string sql = "INSERT INTO stream_ev VALUES ('2026-08-" +
                                std::to_string(day) + " 12:00:00+00', " +
                                std::to_string(w) + ", " + std::to_string(i) +
                                ")";
        Status st = t.ExecStatus(sql, s.get());
        if (!st.ok()) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  for (auto& th : writers) {
    th.join();
  }

  EXPECT_EQ(failures.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM stream_ev"),
            kWorkers * kRowsPerWorker);

  // Advance clock so Aug 10..11 expire under 5-day retention (`now = Aug 17`,
  // `cutoff = Aug 12`, dropping `upper <= Aug 12`, i.e., Aug 10 and Aug 11),
  // and wait for the live background thread to drop them!
  fake_now.store(ParseUtcTs("2026-08-17 00:00:00+00"),
                 std::memory_order_release);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    if (!t.db->catalog()->GetTable("public", "stream_ev__p_20260810").ok() &&
        !t.db->catalog()->GetTable("public", "stream_ev__p_20260811").ok()) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }

  EXPECT_FALSE(
      t.db->catalog()->GetTable("public", "stream_ev__p_20260810").ok());
  EXPECT_FALSE(
      t.db->catalog()->GetTable("public", "stream_ev__p_20260811").ok());
  EXPECT_TRUE(
      t.db->catalog()->GetTable("public", "stream_ev__p_20260812").ok());

  t.db->SetPartitionClockForTest(nullptr);
}

TEST(PartitionLifecycleTest, RestartPersistencePreservesPolicyAndAutoCreated) {
  LifecycleTestDb t("restart_persist");

  t.MustExec(
      "CREATE TABLE persist_ev (d DATE NOT NULL, v INT, PRIMARY KEY (d, v)) "
      "PARTITION BY RANGE (d) "
      "WITH (partition_interval = '1 month', retention = '2 months', "
      "      partition_precreate = 1)");
  t.MustExec("INSERT INTO persist_ev VALUES ('2026-01-15', 1)");

  // Close & reopen cleanly from RocksDB disk state.
  t.Reopen();

  auto p = t.db->catalog()->GetTable("public", "persist_ev").value();
  ASSERT_TRUE(p->partition_policy.has_value());
  EXPECT_TRUE(p->partition_policy->partition_interval.is_set);
  EXPECT_EQ(p->partition_policy->partition_interval.time_interval.months, 1);
  EXPECT_TRUE(p->partition_policy->retention.is_set);
  EXPECT_EQ(p->partition_policy->retention.time_interval.months, 2);
  EXPECT_EQ(p->partition_policy->auto_create_lookahead, 1u);

  auto c = t.db->catalog()->GetTable("public", "persist_ev__p_202601").value();
  EXPECT_TRUE(c->auto_created_partition);

  // Post-restart `INSERT` continues auto-creating new monthly partitions, and
  // TTL drop reclaims the expired January bucket cleanly.
  t.MustExec("INSERT INTO persist_ev VALUES ('2026-04-10', 2)");
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM persist_ev"), 2);

  t.db->SetPartitionClockForTest(
      []() { return ParseUtcTs("2026-04-15 00:00:00+00"); });
  auto maint = t.db->RunPartitionMaintenanceNow();
  ASSERT_TRUE(maint.ok()) << maint.status().message();
  EXPECT_EQ(maint.value().partitions_dropped_ttl, 1u);
  EXPECT_FALSE(
      t.db->catalog()->GetTable("public", "persist_ev__p_202601").ok());
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM persist_ev"), 1);
}

TEST(PartitionLifecycleTest,
     RepeatableReadFkIntegrityDetachRenameOverlayAndMasterDetail) {
  LifecycleTestDb t("rr_fk_detach_rename");

  // 1. `REPEATABLE READ` parent `DELETE` after concurrent child auto-partition
  //    creation with inherited FK MUST fail with `40001 SERIALIZATION_FAILURE`
  //    (zero orphaned FK rows).
  t.MustExec("CREATE TABLE customers (id INT PRIMARY KEY, name TEXT)");
  t.MustExec("INSERT INTO customers VALUES (42, 'acme')");
  t.MustExec(
      "CREATE TABLE orders ("
      "  ts TIMESTAMPTZ NOT NULL,"
      "  id INT NOT NULL,"
      "  cust_id INT REFERENCES customers(id) ON DELETE RESTRICT,"
      "  PRIMARY KEY (ts, id)"
      ") PARTITION BY RANGE (ts) "
      "WITH (partition_interval = '1 day', partition_precreate = 0)");

  auto rr_sess = t.db->CreateSession();
  ASSERT_TRUE(rr_sess->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
  // Pin `rr_sess`'s snapshot at `t0` (when `orders` has 0 child partitions).
  ASSERT_TRUE(rr_sess->Execute("SELECT count(*) FROM customers").ok());

  // Concurrent writer auto-creates `orders__p_20260315` and inserts a row
  // referencing `customers(42)`.
  t.MustExec("INSERT INTO orders VALUES ('2026-03-15 10:00:00+00', 1, 42)");

  auto del_res = rr_sess->Execute("DELETE FROM customers WHERE id = 42");
  ASSERT_FALSE(del_res.ok());
  EXPECT_EQ(del_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  ASSERT_TRUE(rr_sess->Execute("ROLLBACK").ok());

  // Customer `42` remains intact; referential integrity is preserved.
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM customers WHERE id = 42"), 1);
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM orders WHERE cust_id = 42"), 1);

  // 2. Master-detail explicit transaction holding `RE(customers)` then
  //    inserting into an uncreated FK child bucket fails fast with `55000`
  //    (no self-deadlock), while inserting into an already-created bucket
  //    succeeds cleanly.
  t.MustExec("BEGIN");
  t.MustExec("INSERT INTO customers VALUES (99, 'beta')");
  auto self_conflict = t.session->Execute(
      "INSERT INTO orders VALUES ('2026-03-20 08:00:00+00', 2, 99)");
  ASSERT_FALSE(self_conflict.ok());
  EXPECT_EQ(self_conflict.status().sql_state(),
            SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE);
  t.MustExec("ROLLBACK");

  // Same master-detail transaction succeeds when targeting existing bucket
  // `2026-03-15`.
  t.MustExec("BEGIN");
  t.MustExec("INSERT INTO customers VALUES (99, 'beta')");
  t.MustExec("INSERT INTO orders VALUES ('2026-03-15 11:00:00+00', 2, 99)");
  t.MustExec("COMMIT");
  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM orders WHERE cust_id = 99"), 1);

  // 3. `REPEATABLE READ` adopted auto-partition RYOW overlay survives both
  //    concurrent `DETACH PARTITION` (overlapping range) and `RENAME TABLE`
  //    (reused partition name) without falling back to `base`.
  t.MustExec(
      "CREATE TABLE detach_ev (ts TIMESTAMPTZ NOT NULL, v INT) "
      "PARTITION BY RANGE (ts) "
      "WITH (partition_interval = '1 day', partition_precreate = 0)");
  t.MustExec(
      "CREATE TABLE detach_ev__p_20260401 PARTITION OF detach_ev "
      "FOR VALUES FROM ('2026-04-01 12:00:00+00') TO ('2026-04-02 "
      "00:00:00+00')");

  auto rr_detach = t.db->CreateSession();
  ASSERT_TRUE(rr_detach->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
  // Pin `rr_detach`'s `read_ts` on an unrelated table so its catalog snapshot
  // `base` sees `detach_ev__p_20260401` attached without holding `AS` on it.
  ASSERT_TRUE(rr_detach->Execute("SELECT count(*) FROM customers").ok());

  // Concurrently detach AND rename `detach_ev__p_20260401` so `old_tid` still
  // exists in `latest` (as a renamed standalone table) while both its old name
  // and its `[12:00, 24:00)` range are freed.
  t.MustExec("ALTER TABLE detach_ev DETACH PARTITION detach_ev__p_20260401");
  t.MustExec("ALTER TABLE detach_ev__p_20260401 RENAME TO detach_ev_archived");

  // `rr_detach` inserts `'2026-04-01 06:00:00+00'` (missed `base`'s partial
  // range) -> triggers auto-creation of `detach_ev__p_20260401` (`[00:00,
  // 24:00)`) and adopts it into `rr_detach`'s RYOW overlay!
  auto ins_detach = rr_detach->Execute(
      "INSERT INTO detach_ev VALUES ('2026-04-01 06:00:00+00', 7)");
  ASSERT_TRUE(ins_detach.ok()) << ins_detach.status().message();
  auto cnt_in_rr = rr_detach->Execute("SELECT count(*) FROM detach_ev");
  ASSERT_TRUE(cnt_in_rr.ok()) << cnt_in_rr.status().message();
  EXPECT_EQ(cnt_in_rr.value()[0].rows[0][0].ToPgText(), "1");
  ASSERT_TRUE(rr_detach->Execute("COMMIT").ok());

  EXPECT_EQ(t.ScalarInt("SELECT count(*) FROM detach_ev"), 1);
}

}  // namespace
}  // namespace rocksql
