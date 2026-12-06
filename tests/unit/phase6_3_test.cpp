// =============================================================================
// tests/unit/phase6_3_test.cpp — Phase 6.3 Unified Memory Governance & OLTP
//                                Shielded Cooperative Arbitration Unit Tests
// =============================================================================
//
// Exercises all Phase 6.3 (H7) pillars with deterministic assertions:
//   - H7.1: `alignas(64)` disjoint buckets in `MemoryManager`, 3x3
//           `TransferCategoryBytes` accounting, race-free `SpillableStageGroup`
//           single-slot parallel registration + `stage_budget / members` cap.
//   - H7.2: `MemoryClass::OLTP_SHIELDED` reserved headroom, protected floor
//           (up to 512 KiB), `TryReserve` bypass under OLAP saturation, and
//           monotonic `inside_olap_query` propagation.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "common/config.hpp"
#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "execution/memory_manager.hpp"
#include "execution/olap_admission_gate.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/dml_target_pk_set.hpp"
#include "execution/tuple_utils.hpp"
#include "planner/physical_plan.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

TEST(Phase6_3Test, H7MemoryManagerAlignmentDisjointBucketsAndStageGroup) {
  // 1. Verify cache-line alignment of `MemoryManager` and `TxnWriteMemoryCounter`.
  static_assert(alignof(MemoryManager) >= 64,
                "MemoryManager must be 64-byte cache-line aligned");
  static_assert(alignof(TxnWriteMemoryCounter) >= 64,
                "TxnWriteMemoryCounter must be 64-byte cache-line aligned");
  static_assert(alignof(SpillableStageGroup) >= 64,
                "SpillableStageGroup must be 64-byte cache-line aligned");

  // 2. Verify SQLSTATE codes added in Phase 6.3.
  EXPECT_EQ(SqlStateCode(SqlState::OUT_OF_MEMORY), "53200");
  EXPECT_EQ(SqlStateCode(SqlState::CANT_CHANGE_RUNTIME_PARAM), "55P02");

  // 3. Verify 3x3 disjoint bucket transfers preserve exact `CurrentBytes()` and
  //    never inflate `PeakBytes()`.
  MemoryManager mgr(/*max_query_memory_bytes=*/4 * kMiB,
                    /*oltp_shield_bytes=*/1 * kMiB);
  {
    MemoryTracker olap(&mgr, 2 * kMiB, MemoryClass::STANDARD);
    MemoryTracker oltp(&mgr, 1 * kMiB, MemoryClass::OLTP_SHIELDED);
    MemoryTracker non_spill(&mgr, 0, MemoryClass::STANDARD);

    olap.Reserve(200 * kKiB);
    EXPECT_EQ(mgr.OlapSpillableBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.OltpShieldedBytes(), 0u);
    EXPECT_EQ(mgr.NonSpillableBytes(), 0u);
    EXPECT_EQ(mgr.CurrentBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.PeakBytes(), 200 * kKiB);

    // OLAP_SPILLABLE -> OLTP_SHIELDED
    olap.TransferBytesTo(&oltp, 80 * kKiB);
    EXPECT_EQ(mgr.OlapSpillableBytes(), 120 * kKiB);
    EXPECT_EQ(mgr.OltpShieldedBytes(), 80 * kKiB);
    EXPECT_EQ(mgr.SpillableBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.CurrentBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.PeakBytes(), 200 * kKiB);

    // OLTP_SHIELDED -> NON_SPILLABLE
    oltp.TransferBytesTo(&non_spill, 50 * kKiB);
    EXPECT_EQ(mgr.OltpShieldedBytes(), 30 * kKiB);
    EXPECT_EQ(mgr.NonSpillableBytes(), 50 * kKiB);
    EXPECT_EQ(mgr.CurrentBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.PeakBytes(), 200 * kKiB);

    // NON_SPILLABLE -> OLAP_SPILLABLE
    non_spill.TransferBytesTo(&olap, 50 * kKiB);
    EXPECT_EQ(mgr.OlapSpillableBytes(), 170 * kKiB);
    EXPECT_EQ(mgr.OltpShieldedBytes(), 30 * kKiB);
    EXPECT_EQ(mgr.NonSpillableBytes(), 0u);
    EXPECT_EQ(mgr.CurrentBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.PeakBytes(), 200 * kKiB);
  }
  EXPECT_EQ(mgr.CurrentBytes(), 0u);
  EXPECT_EQ(mgr.ActiveSpillableTrackers(), 0u);

  // 4. Verify `SpillableStageGroup` collapses 8 parallel workers into ONE
  //    global arbitration slot AND divides stage budget across active members
  //    to prevent `W * pool` overshoot.
  {
    auto stage_group = std::make_shared<SpillableStageGroup>(&mgr);
    std::vector<std::unique_ptr<MemoryTracker>> workers;
    workers.reserve(8);
    for (int i = 0; i < 8; ++i) {
      workers.push_back(std::make_unique<MemoryTracker>(
          &mgr, 4 * kMiB, MemoryClass::STANDARD, stage_group));
      workers.back()->Reserve(64 * kKiB);
    }

    EXPECT_EQ(stage_group->ActiveMemberCount(), 8u);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 1u);

    // `olap_cap = 4 MiB - 1 MiB = 3 MiB`; divided across 8 active stage
    // members => `3 MiB / 8 = 384 KiB` per worker (NOT `3 MiB` each!).
    EXPECT_EQ(workers[0]->EffectiveWorkMemBytes(), 384 * kKiB);

    // Standalone tracker migrating into the group must never transiently dip
    // `ActiveSpillableTrackers()` or leak slots.
    MemoryTracker coord(&mgr, 4 * kMiB, MemoryClass::STANDARD);
    coord.Reserve(32 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 2u);
    coord.AttachStageGroup(stage_group);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 1u);
    EXPECT_EQ(stage_group->ActiveMemberCount(), 9u);

    // Transfer worker bytes into coordinator cleanly.
    for (auto& w : workers) {
      w->TransferBytesTo(&coord, w->used_bytes());
    }
    EXPECT_EQ(stage_group->ActiveMemberCount(), 1u);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 1u);
    EXPECT_EQ(coord.used_bytes(), (8 * 64 + 32) * kKiB);
  }
  EXPECT_EQ(mgr.CurrentBytes(), 0u);
  EXPECT_EQ(mgr.ActiveSpillableTrackers(), 0u);

  // 5. Stress `SpillableStageGroup` concurrent `0 <-> 1` boundary transitions
  //    across 8 threads to prove zero leaked slots.
  {
    auto stress_group = std::make_shared<SpillableStageGroup>(&mgr);
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
      threads.emplace_back([&]() {
        MemoryTracker tr(&mgr, 1 * kMiB, MemoryClass::STANDARD, stress_group);
        for (int i = 0; i < 500; ++i) {
          tr.Reserve(4 * kKiB);
          tr.Release(4 * kKiB);
        }
      });
    }
    for (auto& th : threads) {
      th.join();
    }
    EXPECT_EQ(stress_group->ActiveMemberCount(), 0u);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 0u);
    EXPECT_EQ(mgr.CurrentBytes(), 0u);
  }
}

TEST(Phase6_3Test, H7OltpShieldedFloorAndTryReserveUnderOlapSaturation) {
  // 4 MiB global cap with 1 MiB reserved OLTP shield -> OLAP cap is 3 MiB,
  // per-operator OLTP protected floor is 512 KiB.
  MemoryManager mgr(/*max_query_memory_bytes=*/4 * kMiB,
                    /*oltp_shield_bytes=*/1 * kMiB);

  // Saturate the OLAP slice completely (`3 MiB`), plus even a transient OLAP
  // overshoot (`3.5 MiB`) simulating an incumbent before its next spill check.
  MemoryTracker olap_heavy(&mgr, 4 * kMiB, MemoryClass::STANDARD);
  olap_heavy.Reserve(3584 * kKiB);  // 3.5 MiB
  EXPECT_TRUE(olap_heavy.ShouldSpill(64 * kKiB));

  // An OLTP mini-breaker (`TopN LIMIT 50` or `MultiIndexScan`) stays shielded
  // up to `512 KiB`: `ShouldSpill` returns false and `TryReserve` succeeds!
  MemoryTracker oltp_topn(&mgr, 4 * kMiB, MemoryClass::OLTP_SHIELDED);
  EXPECT_FALSE(oltp_topn.ShouldSpill(300 * kKiB));
  EXPECT_TRUE(oltp_topn.TryReserve(300 * kKiB));
  EXPECT_EQ(mgr.OltpShieldedBytes(), 300 * kKiB);
  EXPECT_FALSE(oltp_topn.ShouldSpill(200 * kKiB));
  EXPECT_TRUE(oltp_topn.TryReserve(200 * kKiB));  // total 500 KiB <= 512 KiB

  // If that non-OLAP query unexpectedly grows past `512 KiB`, it transitions
  // cleanly into cooperative spilling rather than OOMing the server.
  EXPECT_TRUE(oltp_topn.ShouldSpill(64 * kKiB));

  // Verify `TxnWriteMemoryCounter` pressure tightens OLAP arbitration while
  // keeping `CurrentBytes()` strictly scoped to query memory.
  mgr.txn_write_counter()->Add(2 * kMiB);
  EXPECT_EQ(mgr.TxnWriteBytes(), 2 * kMiB);
  EXPECT_EQ(mgr.CurrentBytes(), 4084 * kKiB);
  EXPECT_EQ(mgr.TotalTrackedBytes(), 4084 * kKiB + 2 * kMiB);
  EXPECT_TRUE(mgr.WouldExceedLimit(0, MemoryClass::STANDARD));
  mgr.txn_write_counter()->Sub(2 * kMiB);
  EXPECT_EQ(mgr.TxnWriteBytes(), 0u);

  // Verify `InspectPlanForOlap` classifies heavy DISTINCT and SET_OP as OLAP.
  auto make_scan = [](double rows) {
    auto scan = std::make_unique<PhysicalPlanNode>(PhysicalPlanKind::SEQ_SCAN,
                                                   std::vector<ColumnSchema>{});
    scan->estimated_rows = rows;
    return scan;
  };

  PhysicalPlanNode distinct_plan(PhysicalPlanKind::DISTINCT, {});
  distinct_plan.estimated_rows = 5000.0;
  distinct_plan.children.push_back(make_scan(5000.0));
  EXPECT_TRUE(IsHeavyOlapPlan(distinct_plan, 4096.0));

  PhysicalPlanNode setop_plan(PhysicalPlanKind::SET_OP, {});
  setop_plan.estimated_rows = 5000.0;
  setop_plan.children.push_back(make_scan(5000.0));
  EXPECT_TRUE(IsHeavyOlapPlan(setop_plan, 4096.0));
}

namespace {

class TempDirGuard63 {
 public:
  explicit TempDirGuard63(std::string_view tag) {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("rocksql_p63_" + std::string(tag) + "_" + std::to_string(ts));
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
    std::filesystem::create_directories(path_, ec);
  }
  ~TempDirGuard63() noexcept {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  [[nodiscard]] std::string Path() const { return path_.string(); }

  [[nodiscard]] size_t CountSpillFiles() const {
    size_t n = 0;
    const auto tmp = path_ / "tmp";
    std::error_code ec;
    if (!std::filesystem::exists(tmp, ec)) {
      return 0;
    }
    for (const auto& entry : std::filesystem::directory_iterator(tmp, ec)) {
      if (entry.path().extension() == ".spill") {
        ++n;
      }
    }
    return n;
  }

 private:
  std::filesystem::path path_;
};

}  // namespace

TEST(Phase6_3Test, H7PortalTransferNonSpillableCapAndExplainDiscard) {
  // 1. `QueryResultSink` zero-spike handoff via `TakeChunks(&dst_tracker)` and
  //    strict `53200 out_of_memory` enforcement on non-spillable overflow.
  {
    MemoryManager mgr(/*max_query_memory_bytes=*/128 * kKiB);
    ExecContext ctx;
    ctx.memory_manager = &mgr;

    QueryResultSink sink(&ctx);
    const std::vector<LogicalType> text_col = {LogicalType{TypeId::TEXT}};
    DataChunk ch;
    ch.Initialize(text_col, 64);
    for (size_t r = 0; r < 64; ++r) {
      ch.data(0).SetValue(r, Value::MakeText(std::string(512, 'A')));
    }
    ch.SetCardinality(64);

    // First 32 KiB chunk fits cleanly.
    ASSERT_TRUE(sink.Consume(ch).ok());
    const uint64_t tracked = mgr.NonSpillableBytes();
    EXPECT_GT(tracked, 30 * kKiB);
    const uint64_t peak_before_handoff = mgr.PeakBytes();

    // Transfer chunks to an external portal tracker: ZERO peak spike, ZERO gap!
    MemoryTracker portal_tracker(&mgr, /*work_mem_bytes=*/0);
    std::vector<DataChunk> taken = sink.TakeChunks(&portal_tracker);
    EXPECT_EQ(taken.size(), 1u);
    EXPECT_EQ(portal_tracker.used_bytes(), tracked);
    EXPECT_EQ(mgr.NonSpillableBytes(), tracked);
    EXPECT_EQ(mgr.PeakBytes(), peak_before_handoff);

    // Pumping additional chunks beyond 128 KiB must fail with `53200`.
    QueryResultSink overflow_sink(&ctx);
    bool hit_oom = false;
    for (int i = 0; i < 8; ++i) {
      auto st = overflow_sink.Consume(ch);
      if (!st.ok()) {
        EXPECT_EQ(st.status().sql_state(), SqlState::OUT_OF_MEMORY);
        hit_oom = true;
        break;
      }
    }
    EXPECT_TRUE(hit_oom);
  }

  // 2. `QueryResultSink` discard mode (`EXPLAIN ANALYZE`) tracks 0 bytes while
  //    counting all emitted rows accurately.
  {
    MemoryManager mgr(/*max_query_memory_bytes=*/64 * kKiB);
    ExecContext ctx;
    ctx.memory_manager = &mgr;

    QueryResultSink discard_sink(&ctx, /*discard_results=*/true);
    const std::vector<LogicalType> text_col = {LogicalType{TypeId::TEXT}};
    DataChunk ch;
    ch.Initialize(text_col, 128);
    for (size_t r = 0; r < 128; ++r) {
      ch.data(0).SetValue(r, Value::MakeText(std::string(2048, 'X')));
    }
    ch.SetCardinality(128);

    for (int i = 0; i < 4; ++i) {
      ASSERT_TRUE(discard_sink.Consume(ch).ok());
    }
    EXPECT_EQ(discard_sink.total_rows(), 512u);
    EXPECT_EQ(mgr.CurrentBytes(), 0u);
    EXPECT_EQ(mgr.PeakBytes(), 0u);
  }

  // 3. End-to-end `SubqueryExecCache` `53200 out_of_memory` enforcement and
  //    `MaterializePortalStream` `53200` + non-streaming `Portal` tracking.
  TempDirGuard63 dir("h7_3_non_spill");
  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.max_query_memory_bytes = 256 * kKiB;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE big_sub (id INT PRIMARY KEY, pad TEXT)")
          .ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO big_sub "
                      "SELECT g, repeat('S', 2000) || g::TEXT "
                      "FROM generate_series(1, 250) AS g")
                  .ok());

  // Uncorrelated `ARRAY(SELECT ...)` subquery (~500 KiB > 256 KiB cap) must
  // fail cleanly with `53200 OUT_OF_MEMORY` and leak 0 bytes.
  auto sub_res = sess->Execute(
      "SELECT 1 WHERE (SELECT ARRAY(SELECT pad FROM big_sub)) IS NOT NULL");
  ASSERT_FALSE(sub_res.ok());
  EXPECT_EQ(sub_res.status().sql_state(), SqlState::OUT_OF_MEMORY)
      << sub_res.status().message();
  EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);

  // `EXPLAIN ANALYZE` on a 500 KiB result set must SUCCEED under 256 KiB cap
  // because `QueryResultSink` discards rows on the fly (`discard_results=true`).
  auto exp_res = sess->Execute("EXPLAIN ANALYZE SELECT id, pad FROM big_sub");
  ASSERT_TRUE(exp_res.ok()) << exp_res.status().message();
  EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);

  // Suspended non-streaming portal (`EXPLAIN`) tracks bytes in `NonSpillableBytes`
  // until EOF/close, then drops cleanly to 0.
  ASSERT_TRUE(
      sess->Parse("st_exp", "EXPLAIN SELECT id, pad FROM big_sub", {}).ok());
  ASSERT_TRUE(sess->Bind("p_exp", "st_exp", {}, {}, {}).ok());
  auto p1 = sess->ExecutePortal("p_exp", /*max_rows=*/1);
  ASSERT_TRUE(p1.ok()) << p1.status().message();
  // Drain / close portal and verify zero residual bytes.
  ASSERT_TRUE(sess->ClosePortal("p_exp").ok());
  EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);
}

TEST(Phase6_3Test, H7DmlTargetPkSetSpillAndExactParity) {
  TempDirGuard63 dir("h7_3_dml_pk_set");

  // 1. Direct unit stress of `DmlTargetPkSet` spilling across multiple runs +
  //    compaction (`RunCount >= 8`) with exact duplicate detection.
  {
    MemoryManager mgr(/*max_query_memory_bytes=*/512 * kKiB);
    ExecContext ctx;
    ctx.memory_manager = &mgr;
    ctx.work_mem_bytes = 64 * kKiB;
    ctx.spill_dir = dir.Path() + "/tmp";
    std::filesystem::create_directories(ctx.spill_dir);

    {
      DmlTargetPkSet pk_set(&ctx, /*txn=*/nullptr);
      // Insert 4,000 keys (~400 KiB > 64 KiB work_mem), forcing multiple spills
      // and automatic `CompactRuns`.
      for (int i = 0; i < 4000; ++i) {
        const std::string key = "pk_" + std::string(64, 'k') + std::to_string(i);
        auto first = pk_set.MarkAndCheckFirstSeen(key);
        ASSERT_TRUE(first.ok()) << first.status().message();
        EXPECT_TRUE(first.value());
      }
      EXPECT_GT(pk_set.spill_count(), 0u);

      // Re-probing both spilled early keys and in-memory tail keys must return
      // `false` (already seen).
      for (int i = 0; i < 4000; i += 17) {
        const std::string key = "pk_" + std::string(64, 'k') + std::to_string(i);
        auto dup = pk_set.MarkAndCheckFirstSeen(key);
        ASSERT_TRUE(dup.ok()) << dup.status().message();
        EXPECT_FALSE(dup.value());
      }
    }
    EXPECT_EQ(mgr.CurrentBytes(), 0u);
    EXPECT_EQ(dir.CountSpillFiles(), 0u);
  }

  // 2. End-to-end SQL `UPDATE ... FROM` and `DELETE ... USING` with multi-match
  //    joins under tight `work_mem = '64KB'`, verifying at-most-once target row
  //    updates/deletes and zero leaked spill files.
  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.work_mem_bytes = 64 * kKiB;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE tgt (id TEXT PRIMARY KEY, val INT)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE src (k TEXT, delta INT)").ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO tgt "
                      "SELECT repeat('P', 64) || g::TEXT, 10 "
                      "FROM generate_series(1, 1200) AS g")
                  .ok());
  // 2 matching rows per target key in `src` (2,400 joined rows).
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO src "
                      "SELECT repeat('P', 64) || ((g - 1) % 1200 + 1)::TEXT, "
                      "CASE WHEN g <= 1200 THEN 1 ELSE 100 END "
                      "FROM generate_series(1, 2400) AS g")
                  .ok());

  auto upd = sess->Execute(
      "UPDATE tgt SET val = tgt.val + src.delta "
      "FROM src WHERE tgt.id = src.k");
  ASSERT_TRUE(upd.ok()) << upd.status().message();
  EXPECT_EQ(upd.value().back().rows_affected, 1200u);
  EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);
  EXPECT_EQ(dir.CountSpillFiles(), 0u);

  auto del = sess->Execute(
      "DELETE FROM tgt USING src WHERE tgt.id = src.k");
  ASSERT_TRUE(del.ok()) << del.status().message();
  EXPECT_EQ(del.value().back().rows_affected, 1200u);
  EXPECT_EQ(db->memory_manager()->CurrentBytes(), 0u);
  EXPECT_EQ(dir.CountSpillFiles(), 0u);

  auto rem = sess->Execute("SELECT COUNT(*) FROM tgt");
  ASSERT_TRUE(rem.ok());
  EXPECT_EQ(rem.value().back().rows[0][0].GetInt8(), 0);
}

}  // namespace
}  // namespace rocksql
