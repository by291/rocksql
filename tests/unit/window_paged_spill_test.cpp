// =============================================================================
// tests/unit/window_paged_spill_test.cpp — Paged Window Spill Unit Tests
// =============================================================================
//
// Exercises all subsystems:
//   - Task 1: Wait-free cooperative `RootMemoryPool` dynamic arbitration
//             (`EffectiveWorkMemBytes`, non-zero floor guard, split spillable /
//             non-spillable counters, `OperatorMemoryPool::TransferTo`).
//   - Task 2: Chunk memory estimation (`EstimateChunkMemoryBytes`), owned
//             coalescing (`AppendChunkRows`), memory-tracked chunk-backed
//             `QueryResultSink`, and zero-spike `CombineWorkerSinks`.
//   - Task 3: Zero-copy chunk-backed `QueryResult`, PG Wire encoding parity,
//             and memory-tracked suspended materialized `Portal`s with EOF
//             cleanup.
//   - Task 4: `MinMaxState::dynamic_bytes`, byte-and-row-bounded Window paged
//             spill slicing (`min = 1` row), and LRU `WindowPageCache`.
//   - Task 5: Full out-of-core block-paged sliding window evaluator parity
//             (`ROWS`/`GROUPS`/`RANGE`/`EXCLUDE`, navigation, `NaN`/mixed-NULL,
//             error SQLSTATEs, early `LIMIT`) and strict bounded-RAM proof.
// =============================================================================

#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "binder/bound_expr.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/window_setop_operators.hpp"
#include "execution/tuple_utils.hpp"
#include "function/function_registry.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/wire/pg_wire.hpp"
#include "server/wire/wire_codec.hpp"
#include "wire_test_utils.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// Task 1: Cooperative Wait-Free RootMemoryPool Arbitration & TransferTo
// -----------------------------------------------------------------------------

TEST(WindowPagedSpillTest,
     MemoryPoolCooperativeArbitrationFloorTransferAndStress) {
  constexpr uint64_t kKiB = 1024ULL;

  // 1. Unlimited fast path (`max_query_memory_bytes == 0`): zero registration
  //    overhead and `EffectiveWorkMemBytes() == work_mem_bytes()`.
  {
    RootMemoryPool unlimited_mgr(/*max_query_memory_bytes=*/0);
    OperatorMemoryPool t(&unlimited_mgr, 256 * kKiB, /*is_spillable=*/true);

    EXPECT_EQ(t.EffectiveWorkMemBytes(), 256 * kKiB);
    EXPECT_EQ(unlimited_mgr.ActiveSpillableGroups(), 0u);

    t.Reserve(128 * kKiB);
    EXPECT_EQ(unlimited_mgr.ActiveSpillableGroups(), 0u);
    EXPECT_EQ(unlimited_mgr.QueryCurrentBytes(), 128 * kKiB);
    EXPECT_EQ(t.EffectiveWorkMemBytes(), 256 * kKiB);
    EXPECT_FALSE(t.ShouldSpill(64 * kKiB));
    EXPECT_TRUE(t.ShouldSpill(200 * kKiB));

    t.Release(128 * kKiB);
    EXPECT_EQ(unlimited_mgr.QueryCurrentBytes(), 0u);
  }

  // 2. Cooperative multi-operator arbitration (`M = 512 KiB`, `W = 512 KiB`,
  //    85% OLAP soft cushion `eff_cap = 445,644`): lone operator gets full soft
  //    cap; arriving peers tighten `EffectiveWorkMem` fairly to `pool / N`,
  //    causing over-budget incumbents to spill proactively.
  {
    constexpr uint64_t kGlobalCap = 512 * kKiB;
    constexpr uint64_t kSoftCap =
        (kGlobalCap / RootMemoryPool::kOlapSpillSoftRatioDen) *
            RootMemoryPool::kOlapSpillSoftRatioNum +
        ((kGlobalCap % RootMemoryPool::kOlapSpillSoftRatioDen) *
         RootMemoryPool::kOlapSpillSoftRatioNum) /
            RootMemoryPool::kOlapSpillSoftRatioDen;

    RootMemoryPool mgr(/*max_query_memory_bytes=*/kGlobalCap);
    OperatorMemoryPool t1(&mgr, 512 * kKiB, /*is_spillable=*/true);
    OperatorMemoryPool t2(&mgr, 512 * kKiB, /*is_spillable=*/true);
    OperatorMemoryPool t3(&mgr, 512 * kKiB, /*is_spillable=*/true);
    OperatorMemoryPool t4(&mgr, 512 * kKiB, /*is_spillable=*/true);

    // Unused pools do not register until their `0 -> >0` transition.
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 0u);
    EXPECT_EQ(t1.EffectiveWorkMemBytes(), kSoftCap);

    t1.Reserve(300 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 1u);
    EXPECT_EQ(mgr.OlapSpillableBytes(), 300 * kKiB);
    EXPECT_EQ(mgr.NonSpillableBytes(), 0u);
    EXPECT_EQ(t1.EffectiveWorkMemBytes(), kSoftCap);
    EXPECT_FALSE(t1.ShouldSpill(64 * kKiB));

    // Three concurrent peers arrive (`N = 4`, `total_used > eff_cap / 2`):
    // fair share tightens to `kSoftCap / 4`, so `t1` (holding 300 KiB) sees
    // `ShouldSpill() == true` immediately while `t2..t4` still have headroom.
    t2.Reserve(32 * kKiB);
    t3.Reserve(32 * kKiB);
    t4.Reserve(32 * kKiB);

    EXPECT_EQ(mgr.ActiveSpillableGroups(), 4u);
    EXPECT_EQ(t1.EffectiveWorkMemBytes(), kSoftCap / 4u);
    EXPECT_EQ(t2.EffectiveWorkMemBytes(), kSoftCap / 4u);
    EXPECT_TRUE(t1.ShouldSpill(0));
    EXPECT_FALSE(t2.ShouldSpill(32 * kKiB));

    // Releasing `t1` down to 0 unregisters it (`N = 3`) and immediately frees
    // headroom back to remaining active pools.
    t1.Release(300 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 3u);
    EXPECT_GE(t2.EffectiveWorkMemBytes(), kSoftCap / 3u);

    t2.Release(32 * kKiB);
    t3.Release(32 * kKiB);
    t4.Release(32 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 0u);
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
  }

  // 3. Non-zero floor guard & no 1-row spill thrash when non-spillable RAM
  //    (`QueryResultSink`) temporarily exceeds `M`.
  {
    RootMemoryPool mgr(/*max_query_memory_bytes=*/512 * kKiB);
    OperatorMemoryPool non_spill(&mgr, /*work_mem_bytes=*/0,
                                 /*is_spillable=*/false);
    OperatorMemoryPool spill_op(&mgr, /*work_mem_bytes=*/512 * kKiB,
                                /*is_spillable=*/true);

    non_spill.Reserve(600 * kKiB);
    EXPECT_EQ(mgr.NonSpillableBytes(), 600 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 0u);

    // Must NEVER return 0 (`UNLIMITED` sentinel) or drop below `64 KiB` floor!
    EXPECT_EQ(mgr.ComputeArbitratedBudget(512 * kKiB, 0, MemoryClass::STANDARD),
              RootMemoryPool::kMinArbitratedWorkMemBytes);
    EXPECT_EQ(spill_op.EffectiveWorkMemBytes(), 64 * kKiB);

    // Must NOT trigger 1-row thrash while `used + add <= min_floor (64 KiB)`,
    // yet MUST spill once `used + add > 64 KiB`.
    EXPECT_FALSE(spill_op.ShouldSpill(32 * kKiB));
    spill_op.Reserve(48 * kKiB);
    EXPECT_FALSE(spill_op.ShouldSpill(16 * kKiB));
    EXPECT_TRUE(spill_op.ShouldSpill(17 * kKiB));

    // Tiny explicit `work_mem < 64 KiB` is still strictly respected.
    OperatorMemoryPool tiny_op(&mgr, /*work_mem_bytes=*/16 * kKiB,
                               /*is_spillable=*/true);
    EXPECT_EQ(tiny_op.EffectiveWorkMemBytes(), 16 * kKiB);
    EXPECT_FALSE(tiny_op.ShouldSpill(16 * kKiB));
    EXPECT_TRUE(tiny_op.ShouldSpill(17 * kKiB));

    spill_op.Release(48 * kKiB);
    non_spill.Release(600 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 0u);
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
  }

  // 4. Failed `TryReserve()` must NOT leak `ActiveSpillableGroups()`.
  {
    RootMemoryPool mgr(/*max_query_memory_bytes=*/128 * kKiB);
    OperatorMemoryPool holder(&mgr, 128 * kKiB, /*is_spillable=*/true);
    OperatorMemoryPool probe(&mgr, 128 * kKiB, /*is_spillable=*/true);

    ASSERT_TRUE(holder.TryReserve(100 * kKiB));
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 1u);

    EXPECT_FALSE(probe.TryReserve(64 * kKiB));
    EXPECT_EQ(probe.UsedBytes(), 0u);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 1u);

    holder.Release(100 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 0u);
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
  }

  // 5. `TransferTo()` moves bytes across pools on the same
  //    `RootMemoryPool` with ZERO `QueryPeakBytes()` doubling.
  {
    RootMemoryPool mgr(/*max_query_memory_bytes=*/512 * kKiB);
    OperatorMemoryPool src(&mgr, 256 * kKiB, /*is_spillable=*/true);
    OperatorMemoryPool dst(&mgr, 256 * kKiB, /*is_spillable=*/true);

    src.Reserve(100 * kKiB);
    EXPECT_EQ(mgr.QueryCurrentBytes(), 100 * kKiB);
    EXPECT_EQ(mgr.QueryPeakBytes(), 100 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 1u);

    src.TransferTo(dst, 100 * kKiB);
    EXPECT_EQ(src.UsedBytes(), 0u);
    EXPECT_EQ(dst.UsedBytes(), 100 * kKiB);
    EXPECT_EQ(dst.PeakBytes(), 100 * kKiB);
    EXPECT_EQ(mgr.QueryCurrentBytes(), 100 * kKiB);
    EXPECT_EQ(mgr.QueryPeakBytes(), 100 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 1u);

    // Cross-category transfer (spillable -> non-spillable) also preserves
    // `QueryCurrentBytes()` and `QueryPeakBytes()` while updating split counters.
    OperatorMemoryPool non_spill_dst(&mgr, 0, /*is_spillable=*/false);
    dst.TransferTo(non_spill_dst, 100 * kKiB);
    EXPECT_EQ(dst.UsedBytes(), 0u);
    EXPECT_EQ(non_spill_dst.UsedBytes(), 100 * kKiB);
    EXPECT_EQ(mgr.OlapSpillableBytes(), 0u);
    EXPECT_EQ(mgr.NonSpillableBytes(), 100 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 0u);
    EXPECT_EQ(mgr.QueryPeakBytes(), 100 * kKiB);
  }

  // 6. 8-thread concurrent reserve/release/transfer stress test.
  {
    RootMemoryPool mgr(/*max_query_memory_bytes=*/1024 * kKiB);
    std::vector<std::thread> threads;
    threads.reserve(8);

    for (int tid = 0; tid < 8; ++tid) {
      threads.emplace_back([&mgr, tid]() {
        const bool b_spill = (tid % 2 == 0);
        OperatorMemoryPool a(&mgr, 256 * kKiB, /*is_spillable=*/true);
        OperatorMemoryPool b(&mgr, b_spill ? 256 * kKiB : 0, b_spill);

        for (int iter = 0; iter < 500; ++iter) {
          a.Reserve(4 * kKiB);
          (void)a.EffectiveWorkMemBytes();
          (void)a.ShouldSpill(8 * kKiB);
          a.TransferTo(b, 2 * kKiB);
          a.Release(2 * kKiB);
          b.Release(2 * kKiB);
        }
      });
    }

    for (std::thread& th : threads) {
      th.join();
    }

    EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
    EXPECT_EQ(mgr.OlapSpillableBytes(), 0u);
    EXPECT_EQ(mgr.NonSpillableBytes(), 0u);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 0u);
  }
}

// -----------------------------------------------------------------------------
// Task 2: Chunk Memory Estimation, Coalescing, QueryResultSink & Zero-Spike
//         CombineWorkerSinks
// -----------------------------------------------------------------------------

TEST(WindowPagedSpillTest,
     QueryResultSinkChunkCoalescingMemoryTrackingAndZeroSpikeCombine) {
  const LogicalType kArrText = LogicalType::Array(LogicalType{TypeId::TEXT});
  const LogicalType kStructType = LogicalType::Struct({
      StructField{"a", LogicalType{TypeId::INT4}},
      StructField{"b", LogicalType{TypeId::TEXT}},
  });
  const std::vector<LogicalType> kSchema = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::TEXT},
      LogicalType::Numeric(10, 2),
      LogicalType{TypeId::TIMESTAMPTZ},
      kArrText,
      kStructType,
  };

  auto make_batch = [&](int32_t start_id, size_t count) {
    DataChunk chunk;
    chunk.Initialize(kSchema, count);
    for (size_t i = 0; i < count; ++i) {
      const int32_t id = start_id + static_cast<int32_t>(i);
      chunk.data(0).SetInt4(i, id);

      if (id % 5 == 0) {
        chunk.data(1).SetNull(i);
        chunk.data(2).SetNull(i);
        chunk.data(3).SetNull(i);
        chunk.data(4).SetNull(i);
        chunk.data(5).SetNull(i);
      } else {
        chunk.data(1).SetText(
            i, "payload_" + std::to_string(id) + "_" + std::string(64, 'x'));
        chunk.data(2).SetNumeric(i, static_cast<Int128>(id) * 100 + 25);
        chunk.data(3).SetTimestampTz(i, 1700000000000000LL + id * 1000LL);
        chunk.data(4).SetArray(
            i, {Value::MakeText("e0_" + std::to_string(id)),
                Value::Null(TypeId::TEXT), Value::MakeText("e2")});
        chunk.data(5).SetStruct(i,
                                {Value::MakeInt4(id * 2),
                                 Value::MakeText("sf_" + std::to_string(id))});
      }
    }
    chunk.SetCardinality(count);
    return chunk;
  };

  // 1. 1-row OLTP point query: compact first chunk (does NOT pre-allocate 1024
  //    slots), exact `EstimateChunkMemoryBytes` accounting, and lazy `rows()`
  //    invalidation on subsequent `Consume()` / `TakeChunks()`.
  {
    RootMemoryPool mgr(/*max_query_memory_bytes=*/0);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;

    QueryResultSink sink(&ctx);
    DataChunk single = make_batch(1, 1);
    ASSERT_TRUE(sink.Consume(single).ok());

    EXPECT_EQ(sink.total_rows(), 1u);
    EXPECT_GT(mgr.QueryCurrentBytes(), 0u);
    EXPECT_EQ(mgr.NonSpillableBytes(), mgr.QueryCurrentBytes());

    // Feed 50 small batches (10 rows each = 500 more rows): chunk 0 stayed
    // tight (cap == 1), chunk 1 allocates `kStandardVectorSize (1024)` and
    // coalesces all 50 batches into ONE chunk!
    for (int b = 0; b < 50; ++b) {
      DataChunk batch = make_batch(2 + b * 10, 10);
      ASSERT_TRUE(sink.Consume(batch).ok());
    }
    EXPECT_EQ(sink.total_rows(), 501u);

    // `QueryCurrentBytes()` must match exact sum of `EstimateChunkMemoryBytes`
    // across all resident chunks, then drop immediately to 0 upon `TakeChunks()`.
    const uint64_t bytes_before_take = mgr.QueryCurrentBytes();
    std::vector<DataChunk> taken = sink.TakeChunks();
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
    EXPECT_EQ(sink.total_rows(), 0u);
    EXPECT_TRUE(sink.TakeRows().empty());

    ASSERT_EQ(taken.size(), 2u);
    EXPECT_EQ(taken[0].capacity(), 1u);
    EXPECT_EQ(taken[0].size(), 1u);
    EXPECT_EQ(taken[0].data(0).GetValue(0).GetInt4(), 1);
    EXPECT_EQ(taken[1].capacity(), kStandardVectorSize);
    EXPECT_EQ(taken[1].size(), 500u);
    EXPECT_EQ(taken[1].data(0).GetValue(499).GetInt4(), 501);

    uint64_t expected_bytes = 0;
    for (const DataChunk& c : taken) {
      expected_bytes += EstimateChunkMemoryBytes(c);
    }
    EXPECT_EQ(bytes_before_take, expected_bytes);

    // Verify full data fidelity across all 501 rows & 6 types (including NULLs).
    int32_t expected_id = 1;
    for (const DataChunk& c : taken) {
      for (size_t r = 0; r < c.size(); ++r) {
        EXPECT_EQ(c.data(0).GetInt4(r), expected_id);
        if (expected_id % 5 == 0) {
          EXPECT_TRUE(c.data(1).IsNull(r));
          EXPECT_TRUE(c.data(4).IsNull(r));
          EXPECT_TRUE(c.data(5).IsNull(r));
        } else {
          EXPECT_EQ(c.data(1).GetText(r), "payload_" +
                                              std::to_string(expected_id) +
                                              "_" + std::string(64, 'x'));
          EXPECT_EQ(c.data(2).GetNumeric(r),
                    static_cast<Int128>(expected_id) * 100 + 25);
          EXPECT_EQ(c.data(3).GetTimestampTz(r),
                    1700000000000000LL + expected_id * 1000LL);
          const Value arr_v = c.data(4).GetValue(r);
          ASSERT_EQ(arr_v.GetArray().size(), 3u);
          EXPECT_EQ(arr_v.GetArray()[0].GetText(),
                    "e0_" + std::to_string(expected_id));
          EXPECT_TRUE(arr_v.GetArray()[1].IsNull());
          const Value struct_v = c.data(5).GetValue(r);
          ASSERT_EQ(struct_v.GetStruct().size(), 2u);
          EXPECT_EQ(struct_v.GetStruct()[0].GetInt4(), expected_id * 2);
        }
        ++expected_id;
      }
    }
    EXPECT_EQ(expected_id, 502);
  }

  // 2. Zero-column chunks (e.g. pruned `SELECT 1` / `COUNT(*)` style batches).
  {
    RootMemoryPool mgr(/*max_query_memory_bytes=*/0);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;

    QueryResultSink sink(&ctx);
    DataChunk empty_cols;
    empty_cols.Initialize({}, 16);
    empty_cols.SetCardinality(16);

    ASSERT_TRUE(sink.Consume(empty_cols).ok());
    ASSERT_TRUE(sink.Consume(empty_cols).ok());
    EXPECT_EQ(sink.total_rows(), 32u);
    EXPECT_GT(mgr.QueryCurrentBytes(), 0u);

    auto rows = sink.TakeRows();
    EXPECT_EQ(rows.size(), 32u);
    EXPECT_TRUE(rows[0].empty());
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
  }

  // 3. Parallel `CreateWorkerSink()` + `CombineWorkerSinks()` across 4 workers:
  //    deterministic `worker_id` ordering AND ZERO `QueryPeakBytes()` doubling!
  {
    RootMemoryPool mgr(/*max_query_memory_bytes=*/0);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;

    QueryResultSink coord_sink(&ctx);
    std::vector<std::unique_ptr<PhysicalSink>> worker_sinks;
    worker_sinks.reserve(4);
    for (int w = 0; w < 4; ++w) {
      worker_sinks.push_back(coord_sink.CreateWorkerSink());
    }

    // Worker 1 is intentionally empty; workers 0, 2, 3 produce distinct ranges.
    ASSERT_TRUE(worker_sinks[0]->Consume(make_batch(100, 300)).ok());
    ASSERT_TRUE(worker_sinks[2]->Consume(make_batch(2000, 400)).ok());
    ASSERT_TRUE(worker_sinks[3]->Consume(make_batch(3000, 500)).ok());

    const uint64_t bytes_before_combine = mgr.QueryCurrentBytes();
    const uint64_t peak_before_combine = mgr.QueryPeakBytes();
    ASSERT_GT(bytes_before_combine, 0u);
    ASSERT_EQ(peak_before_combine, bytes_before_combine);

    ASSERT_TRUE(coord_sink.CombineWorkerSinks(&worker_sinks).ok());
    ASSERT_TRUE(coord_sink.Finalize().ok());

    // Zero-spike transfer: `QueryPeakBytes()` and `QueryCurrentBytes()` MUST NOT
    // double!
    EXPECT_EQ(mgr.QueryCurrentBytes(), bytes_before_combine);
    EXPECT_EQ(mgr.QueryPeakBytes(), peak_before_combine);
    EXPECT_EQ(coord_sink.total_rows(), 1200u);

    // Deterministic `worker_id` ordering (`0 -> 2 -> 3`).
    std::vector<DataChunk> combined = coord_sink.TakeChunks();
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
    ASSERT_EQ(combined.size(), 3u);
    EXPECT_EQ(combined[0].size(), 300u);
    EXPECT_EQ(combined[0].data(0).GetInt4(0), 100);
    EXPECT_EQ(combined[1].size(), 400u);
    EXPECT_EQ(combined[1].data(0).GetInt4(0), 2000);
    EXPECT_EQ(combined[2].size(), 500u);
    EXPECT_EQ(combined[2].data(0).GetInt4(0), 3000);
  }
}

// -----------------------------------------------------------------------------
// Task 3: Zero-Copy Chunk PG Wire Parity & Materialized Portal Memory Cleanup
// -----------------------------------------------------------------------------

TEST(WindowPagedSpillTest,
     PgWireChunkZeroCopyParityAndMaterializedPortalCleanup) {
  // 1. Byte-for-byte PG Wire parity between `QueryResult::chunks` and
  //    `QueryResult::rows` across scalar, varlen, numeric, TIMESTAMPTZ (with
  //    explicit non-UTC timezone), ARRAY, and NULLs.
  {
    const auto tz = TimeZoneSpec::MakeFixed("+08:00", 8 * 3600, "CST");
    const LogicalType kArrInt4 = LogicalType::Array(LogicalType{TypeId::INT4});
    const std::vector<LogicalType> kTypes = {
        LogicalType{TypeId::INT4},
        LogicalType{TypeId::TEXT},
        LogicalType::Numeric(10, 2),
        LogicalType{TypeId::TIMESTAMPTZ},
        kArrInt4,
    };
    const std::vector<ColumnSchema> kCols = {
        ColumnSchema{"id", kTypes[0]},  ColumnSchema{"txt", kTypes[1]},
        ColumnSchema{"num", kTypes[2]}, ColumnSchema{"ts", kTypes[3]},
        ColumnSchema{"arr", kTypes[4]},
    };

    auto build_chunk = [&](int32_t base_id, size_t n) {
      DataChunk chunk;
      chunk.Initialize(kTypes, n);
      for (size_t i = 0; i < n; ++i) {
        const int32_t id = base_id + static_cast<int32_t>(i);
        chunk.data(0).SetInt4(i, id);
        if (id % 4 == 0) {
          chunk.data(1).SetNull(i);
          chunk.data(2).SetNull(i);
          chunk.data(3).SetNull(i);
          chunk.data(4).SetNull(i);
        } else {
          chunk.data(1).SetText(i, "val_" + std::to_string(id));
          chunk.data(2).SetNumeric(i, static_cast<Int128>(id) * 100 + 75);
          chunk.data(3).SetTimestampTz(i, 750000000000000LL + id * 1000000LL);
          chunk.data(4).SetArray(
              i, {Value::MakeInt4(id), Value::Null(TypeId::INT4),
                  Value::MakeInt4(id * 10)});
        }
      }
      chunk.SetCardinality(n);
      return chunk;
    };

    QueryResult chunk_res;
    chunk_res.columns = kCols;
    chunk_res.chunks.push_back(build_chunk(1, 25));
    chunk_res.chunks.push_back(build_chunk(26, 30));
    chunk_res.command_tag = "SELECT 55";
    EXPECT_EQ(chunk_res.TotalRowCount(), 55u);

    auto capture_wire = [&](const QueryResult& qr) -> std::string {
      int fds[2] = {-1, -1};
      EXPECT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);

      std::string bytes;
      std::thread reader([&]() {
        char buf[4096];
        for (;;) {
          ssize_t n = ::read(fds[0], buf, sizeof(buf));
          if (n <= 0) {
            break;
          }
          bytes.append(buf, static_cast<size_t>(n));
        }
      });

      EXPECT_TRUE(
          wire_test::RunOnFd(fds[1], [&](wire_async::BufferedAsyncStream& s) {
            return wire_async::SendQueryResult(s, qr, tz.get());
          }).ok());
      ::shutdown(fds[1], SHUT_WR);
      reader.join();
      ::close(fds[0]);
      ::close(fds[1]);
      return bytes;
    };

    const std::string wire_from_chunks = capture_wire(chunk_res);
    ASSERT_FALSE(wire_from_chunks.empty());

    // Skip the leading `RowDescription` ('T') frame and compare every emitted
    // `DataRow` ('D') and `CommandComplete` ('C') frame byte-for-byte against
    // `AppendDataRow` + `AppendCommandComplete` over the same logical rows.
    ASSERT_GE(wire_from_chunks.size(), 5u);
    ASSERT_EQ(wire_from_chunks[0], 'T');
    uint32_t rd_len_be = 0;
    std::memcpy(&rd_len_be, wire_from_chunks.data() + 1, 4);
    const size_t rd_frame_bytes = 1u + static_cast<size_t>(ntohl(rd_len_be));
    ASSERT_LE(rd_frame_bytes, wire_from_chunks.size());

    wire_detail::PacketBuffer expected_tail;
    for (const DataChunk& c : chunk_res.chunks) {
      for (size_t r = 0; r < c.size(); ++r) {
        wire_detail::AppendDataRow(&expected_tail,
                                   ExtractChunkRow(c, r, kTypes), tz.get());
      }
    }
    wire_detail::AppendCommandComplete(&expected_tail, "SELECT 55");
    EXPECT_EQ(wire_from_chunks.substr(rd_frame_bytes), expected_tail.data());
  }

  // 2. Suspended in-txn streaming portal materialized via interleaved DML:
  //    tracked in `RootMemoryPool::QueryCurrentBytes() > 0` while suspended,
  //    then immediately drops to `QueryCurrentBytes() == 0` upon reaching EOF in
  //    `ExecutePortalBatch()` (even BEFORE `ClosePortal()`), and re-executing
  //    the exhausted portal yields 0 rows + `SELECT <N>` command tag.
  {
    const auto unique_tag = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path db_dir =
        std::filesystem::temp_directory_path() /
        ("rocksql_p55a_portal_test_" + unique_tag);
    std::filesystem::remove_all(db_dir);

    struct DirCleanup {
      std::filesystem::path p;
      ~DirCleanup() {
        std::error_code ec;
        std::filesystem::remove_all(p, ec);
      }
    } cleanup{db_dir};

    DbConfig cfg;
    cfg.data_dir = db_dir.string();
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    std::unique_ptr<Database> db = std::move(db_res).value();

    auto sess = db->CreateSession();
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE t (id INT PRIMARY KEY, payload TEXT)")
            .ok());

    // Insert 40 rows with substantial text payloads so materialized portal RAM
    // is unmistakably non-zero in `RootMemoryPool`.
    ASSERT_TRUE(sess->Execute("INSERT INTO t "
                              "SELECT g, repeat('z', 256) || g::TEXT "
                              "FROM generate_series(1, 40) AS g")
                    .ok());
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

    ASSERT_TRUE(sess->Execute("BEGIN").ok());
    ASSERT_TRUE(
        sess->Parse("s1", "SELECT id, payload FROM t ORDER BY id", {}).ok());
    ASSERT_TRUE(sess->BindText("p1", "s1", {}).ok());

    // Fetch first 5 rows -> portal suspends in live streaming state.
    uint64_t fetched = 0;
    wire_detail::PgWireBatchSink sink1;
    auto batch1 =
        sess->ExecutePortalBatch("p1", /*max_rows=*/5,
                                 /*is_first_batch=*/true, &fetched, sink1);
    ASSERT_TRUE(batch1.ok()) << batch1.status().message();
    EXPECT_TRUE(batch1.value().finished);
    EXPECT_TRUE(batch1.value().suspended);
    EXPECT_EQ(fetched, 5u);

    // Interleaved DML inside the same transaction triggers
    // `MaterializeSuspendedInTxnPortals()`, draining remaining 35 rows into
    // memory-tracked `DataChunk`s.
    ASSERT_TRUE(
        sess->Execute("INSERT INTO t VALUES (999, 'interleaved')").ok());
    EXPECT_GT(db->memory_pool()->QueryCurrentBytes(), 0u);

    // Fetch 10 more rows from materialized chunks -> still suspended & tracked.
    uint64_t fetched2 = 0;
    wire_detail::PgWireBatchSink sink2;
    auto batch2 =
        sess->ExecutePortalBatch("p1", /*max_rows=*/10,
                                 /*is_first_batch=*/true, &fetched2, sink2);
    ASSERT_TRUE(batch2.ok()) << batch2.status().message();
    EXPECT_TRUE(batch2.value().finished);
    EXPECT_TRUE(batch2.value().suspended);
    EXPECT_EQ(fetched2, 10u);
    EXPECT_GT(db->memory_pool()->QueryCurrentBytes(), 0u);

    // Fetch remaining 25 rows to EOF (`max_rows = 0`).
    uint64_t fetched3 = 0;
    bool first = true;
    std::string final_wire;
    for (;;) {
      wire_detail::PgWireBatchSink sink3;
      auto b = sess->ExecutePortalBatch("p1", /*max_rows=*/0, first, &fetched3,
                                        sink3);
      ASSERT_TRUE(b.ok()) << b.status().message();
      first = false;
      final_wire.append(sink3.TakeWireBytes());
      if (b.value().finished) {
        EXPECT_FALSE(b.value().suspended);
        break;
      }
    }
    EXPECT_EQ(fetched3, 25u);
    EXPECT_NE(final_wire.find("SELECT 40"), std::string::npos);

    // CRITICAL: Immediately upon EOF (BEFORE `ClosePortal()`), materialized
    // chunks and `materialized_pool` MUST be released
    // (`QueryCurrentBytes() == 0`).
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

    // Re-executing the exhausted portal MUST still return 0 rows + `SELECT 40`.
    uint64_t re_fetched = 0;
    wire_detail::PgWireBatchSink re_sink;
    auto re_exec =
        sess->ExecutePortalBatch("p1", /*max_rows=*/0,
                                 /*is_first_batch=*/true, &re_fetched, re_sink);
    ASSERT_TRUE(re_exec.ok()) << re_exec.status().message();
    EXPECT_TRUE(re_exec.value().finished);
    EXPECT_FALSE(re_exec.value().suspended);
    EXPECT_EQ(re_fetched, 0u);
    EXPECT_NE(re_sink.TakeWireBytes().find("SELECT 40"), std::string::npos);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

    ASSERT_TRUE(sess->ClosePortal("p1").ok());
    ASSERT_TRUE(sess->Execute("ROLLBACK").ok());
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  }
}

// -----------------------------------------------------------------------------
// Task 4: MinMaxState::dynamic_bytes & Byte-Bounded Window Paged Spill Slicing
// -----------------------------------------------------------------------------

TEST(WindowPagedSpillTest,
     MinMaxDynamicBytesAndWindowPagedSpillWideRowSlicing) {
  // 1. Verify `MIN` / `MAX` aggregate functions expose `.dynamic_bytes`,
  //    reporting >= 10 KiB for a 10 KiB TEXT payload and 0 for fixed-width INT4.
  for (const char* name : {"min", "max"}) {
    const AggregateFunction* fn =
        FunctionRegistry::Instance().LookupAggregate(name);
    ASSERT_NE(fn, nullptr);
    ASSERT_NE(fn->dynamic_bytes, nullptr)
        << "missing dynamic_bytes on " << name;

    // Wide TEXT value -> dynamic_bytes reflects heap string size.
    {
      AggregateExecSpec spec;
      spec.func = fn;
      spec.arg_types = {LogicalType{TypeId::TEXT}};
      spec.return_type = LogicalType{TypeId::TEXT};

      alignas(16) std::vector<uint8_t> state(fn->state_size, 0);
      fn->init(spec, state.data());

      Vector txt_vec(LogicalType{TypeId::TEXT}, 1);
      const std::string wide_str(10240, 'm');
      txt_vec.SetText(0, wide_str);
      std::vector<const Vector*> arg_vecs = {&txt_vec};

      ASSERT_TRUE(fn->update(spec, arg_vecs, 0, state.data()).ok());
      EXPECT_GE(fn->dynamic_bytes(spec, state.data()), 10240u);

      if (fn->destroy != nullptr) {
        fn->destroy(spec, state.data());
      }
    }

    // Fixed-width INT4 -> dynamic_bytes == 0.
    {
      AggregateExecSpec spec;
      spec.func = fn;
      spec.arg_types = {LogicalType{TypeId::INT4}};
      spec.return_type = LogicalType{TypeId::INT4};

      alignas(16) std::vector<uint8_t> state(fn->state_size, 0);
      fn->init(spec, state.data());

      Vector int_vec(LogicalType{TypeId::INT4}, 1);
      int_vec.SetInt4(0, 42);
      std::vector<const Vector*> arg_vecs = {&int_vec};

      ASSERT_TRUE(fn->update(spec, arg_vecs, 0, state.data()).ok());
      EXPECT_EQ(fn->dynamic_bytes(spec, state.data()), 0u);

      if (fn->destroy != nullptr) {
        fn->destroy(spec, state.data());
      }
    }
  }

  // 2. Verify `PhysicalWindowOperator` spilling a partition with wide 16 KiB
  //    TEXT rows under `work_mem = 64 KiB` cuts byte-bounded pages (`min = 1`
  //    row, NO 64-row minimum blowup!), emits exact rows, leaves 0 `.spill`
  //    files, and returns `RootMemoryPool::QueryCurrentBytes() == 0`.
  {
    const auto unique_tag = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path spill_dir =
        std::filesystem::temp_directory_path() /
        ("rocksql_p55a_win_slice_" + unique_tag);
    std::filesystem::create_directories(spill_dir);

    struct DirCleanup {
      std::filesystem::path p;
      ~DirCleanup() {
        std::error_code ec;
        std::filesystem::remove_all(p, ec);
      }
    } cleanup{spill_dir};

    RootMemoryPool mgr(/*max_query_memory_bytes=*/0);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes =
        64ULL * 1024ULL;  // 64 KiB -> target_page_bytes = 8 KiB
    ctx.config.spill_dir = spill_dir.string();

    const std::vector<LogicalType> child_types = {
        LogicalType{TypeId::INT4},
        LogicalType{TypeId::TEXT},
    };
    const std::vector<LogicalType> out_types = {
        LogicalType{TypeId::INT4},
        LogicalType{TypeId::TEXT},
        LogicalType{TypeId::INT8},
    };

    // Single ROW_NUMBER() OVER (ORDER BY id) window over 30 wide 16 KiB rows
    // (~480 KiB total > 64 KiB work_mem -> guaranteed spill with 1-row pages!).
    std::vector<PhysicalOrderByItem> order_by;
    order_by.push_back(PhysicalOrderByItem{
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}),
        /*is_desc=*/false, /*nulls_first=*/false});

    PhysicalWindowSpec win_spec;
    win_spec.win_kind = WindowFuncKind::ROW_NUMBER;
    win_spec.return_type = LogicalType{TypeId::INT8};

    std::vector<PhysicalWindowSpec> wins;
    wins.push_back(std::move(win_spec));

    PhysicalWindowOperator op(
        /*partition_by=*/{}, std::move(order_by), std::move(wins), child_types,
        out_types, &ctx);

    const std::string wide_payload(16384, 'W');
    DataChunk in;
    in.Initialize(child_types, 30);
    for (size_t i = 0; i < 30; ++i) {
      in.data(0).SetInt4(i, static_cast<int32_t>(i + 1));
      in.data(1).SetText(i, wide_payload);
    }
    in.SetCardinality(30);

    DataChunk out;
    out.Initialize(out_types, kStandardVectorSize);

    auto exec_res = op.Execute(in, &out);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
    EXPECT_EQ(exec_res.value(), OperatorResult::NEED_MORE_INPUT);

    size_t total_out_rows = 0;
    for (;;) {
      auto drain_res = op.Drain(&out);
      ASSERT_TRUE(drain_res.ok()) << drain_res.status().message();
      for (size_t r = 0; r < out.size(); ++r) {
        EXPECT_EQ(out.data(0).GetInt4(r),
                  static_cast<int32_t>(total_out_rows + 1));
        EXPECT_EQ(out.data(2).GetInt8(r),
                  static_cast<int64_t>(total_out_rows + 1));
        ++total_out_rows;
      }
      if (drain_res.value() == OperatorResult::FINISHED) {
        break;
      }
    }
    EXPECT_EQ(total_out_rows, 30u);

    // Each 16 KiB row exceeds `target_page_bytes (8 KiB)`, so byte-bounded
    // slicing MUST produce 30 single-row pages (max_page_rows == 1, NOT 64!).
    EXPECT_EQ(op.last_spilled_page_count(), 30u);
    EXPECT_EQ(op.last_spilled_max_page_rows(), 1u);

    op.Close();
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);

    // Zero orphaned `.spill` files in `spill_dir`.
    size_t leftover_files = 0;
    for (const auto& entry : std::filesystem::directory_iterator(spill_dir)) {
      (void)entry;
      ++leftover_files;
    }
    EXPECT_EQ(leftover_files, 0u);
  }
}

// -----------------------------------------------------------------------------
// Task 5: Out-of-Core Block-Paged Sliding Window Parity & Bounded-RAM Proof
// -----------------------------------------------------------------------------

TEST(WindowPagedSpillTest,
     OutOfCoreBlockPagedSlidingWindowFullParityAndBoundedRam) {
  const auto unique_tag = std::to_string(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const std::filesystem::path db_dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_p55a_disk_window_" + unique_tag);
  std::filesystem::remove_all(db_dir);

  struct DirCleanup {
    std::filesystem::path p;
    ~DirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(p, ec);
    }
  } cleanup{db_dir};

  DbConfig cfg;
  cfg.data_dir = db_dir.string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();

  auto sess = db->CreateSession();

  // Disable parallel scans for this in-memory vs. spilled parity harness:
  // several queries below exercise tie-sensitive window functions
  // (`FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`/`LAG`/`LEAD`/`STRING_AGG`) over
  // non-unique `ORDER BY` keys (`grp`, `d`), where dynamic work-stealing in
  // `ParallelSeqScan` legitimately varies intra-peer-group arrival order
  // between runs. Parallel partition-aligned window parity is covered
  // separately in `UnifiedWindowMonotonicPrefixEmptySpillDirAndParallelEarlyLimit`.
  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 0").ok());

  auto exec_rows =
      [&](std::string_view sql) -> std::vector<std::vector<Value>> {
    auto r = sess->Execute(sql);
    EXPECT_TRUE(r.ok()) << "SQL failed: " << sql << " -> "
                        << r.status().message();
    if (!r.ok() || r.value().empty()) {
      return {};
    }
    return std::move(r.value().back().rows);
  };

  auto check_parity = [&](std::string_view label, std::string_view sql) {
    ASSERT_TRUE(sess->Execute("SET work_mem = '64MB'").ok());
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u) << label;
    auto expected = exec_rows(sql);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u) << label;

    ASSERT_TRUE(sess->Execute("SET work_mem = '64KB'").ok());
    auto actual = exec_rows(sql);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u) << label;

    ASSERT_EQ(actual.size(), expected.size()) << label;
    for (size_t i = 0; i < expected.size(); ++i) {
      ASSERT_EQ(actual[i].size(), expected[i].size()) << label << " row=" << i;
      for (size_t c = 0; c < expected[i].size(); ++c) {
        if (expected[i][c].IsNull()) {
          EXPECT_TRUE(actual[i][c].IsNull())
              << label << " row=" << i << " col=" << c;
        } else if (expected[i][c].Type().id == TypeId::FLOAT8 &&
                   std::isnan(expected[i][c].GetFloat8())) {
          EXPECT_FALSE(actual[i][c].IsNull()) << label << " row=" << i;
          EXPECT_TRUE(std::isnan(actual[i][c].GetFloat8()))
              << label << " row=" << i << " col=" << c;
        } else if (expected[i][c].Type().id == TypeId::FLOAT8) {
          EXPECT_DOUBLE_EQ(actual[i][c].GetFloat8(), expected[i][c].GetFloat8())
              << label << " row=" << i << " col=" << c;
        } else {
          EXPECT_EQ(actual[i][c], expected[i][c])
              << label << " row=" << i << " col=" << c;
        }
      }
    }
  };

  // 1. Wide 4,000-row spilled partition (~1.2 MiB): sliding ROWS + GROUPS +
  //    EXCLUDE + LAG/LEAD + FIRST/LAST/NTH_VALUE + RANK/NTILE + MAX(wide_txt)
  //    + STRING_AGG + FILTER + strict bounded-RAM proof!
  ASSERT_TRUE(sess->Execute("CREATE TABLE w_main ("
                            "  id INT PRIMARY KEY, "
                            "  grp INT, "
                            "  val INT, "
                            "  tag TEXT, "
                            "  pad TEXT)")
                  .ok());
  {
    auto ins = sess->Execute(
        "INSERT INTO w_main "
        "SELECT g, (g - 1) / 4, (g % 37) - 10, "
        "       't' || (g % 19)::TEXT, "
        "       repeat(substr('ABCDEFGHIJKLMNOPQRSTUVWXYZ', (g % 26) + 1, 1), "
        "256) || g::TEXT "
        "FROM generate_series(1, 4000) AS g");
    ASSERT_TRUE(ins.ok()) << ins.status().message();
  }

  // 1a. Strict Bounded-RAM Proof directly on `PhysicalWindowOperator` (isolating
  //     the window operator's own `tracker_.PeakBytes()` from upstream Sort
  //     and downstream `QueryResultSink`!):
  //     4,000 rows x ~280B = ~1.2 MiB full partition in RAM; out-of-core paged
  //     sliding window under `work_mem = 64 KiB` MUST peak strictly < 50% of
  //     in-memory `peak_memory_bytes()`!
  {
    const std::filesystem::path win_spill_dir = db_dir / "direct_win_spill";
    std::filesystem::create_directories(win_spill_dir);

    const std::vector<LogicalType> c_types = {
        LogicalType{TypeId::INT4},
        LogicalType{TypeId::INT4},
        LogicalType{TypeId::TEXT},
    };
    const std::vector<LogicalType> o_types = {
        LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
        LogicalType{TypeId::TEXT}, LogicalType{TypeId::INT8},
        LogicalType{TypeId::INT4},
    };

    auto run_direct_sliding = [&](uint64_t work_mem, uint64_t* out_peak) {
      RootMemoryPool mgr(/*max_query_memory_bytes=*/0);
      ExecContext ctx;
      ctx.services.memory_pool = &mgr;
      ctx.config.work_mem_bytes = work_mem;
      ctx.config.spill_dir = win_spill_dir.string();

      std::vector<PhysicalOrderByItem> ob;
      ob.push_back(PhysicalOrderByItem{std::make_unique<PhysicalColumnRefExpr>(
                                           0u, LogicalType{TypeId::INT4}),
                                       /*is_desc=*/false,
                                       /*nulls_first=*/false});

      // Window 0: SUM(val) OVER (ORDER BY id ROWS BETWEEN 250 PRECEDING AND
      //           250 FOLLOWING)
      const AggregateFunction* sum_fn =
          FunctionRegistry::Instance().LookupAggregate("sum");
      EXPECT_NE(sum_fn, nullptr);
      PhysicalWindowFrame f0;
      f0.mode = WindowFrameMode::ROWS;
      f0.start.kind = WindowFrameBoundKind::OFFSET_PRECEDING;
      f0.start.offset =
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt8(250));
      f0.end.kind = WindowFrameBoundKind::OFFSET_FOLLOWING;
      f0.end.offset =
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt8(250));
      f0.exclude = WindowFrameExclude::NO_OTHERS;

      PhysicalWindowSpec w0;
      w0.win_kind = WindowFuncKind::AGGREGATE;
      w0.agg_func = sum_fn;
      w0.return_type = LogicalType{TypeId::INT8};
      w0.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          1u, LogicalType{TypeId::INT4}));
      w0.frame = std::move(f0);

      // Window 1: LAG(val, 200, -999) OVER (ORDER BY id)
      PhysicalWindowSpec w1;
      w1.win_kind = WindowFuncKind::LAG;
      w1.return_type = LogicalType{TypeId::INT4};
      w1.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          1u, LogicalType{TypeId::INT4}));
      w1.args.push_back(
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(200)));
      w1.args.push_back(
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(-999)));

      std::vector<PhysicalWindowSpec> wins;
      wins.push_back(std::move(w0));
      wins.push_back(std::move(w1));

      PhysicalWindowOperator op({}, std::move(ob), std::move(wins), c_types,
                                o_types, &ctx);

      const std::string pad(256, 'P');
      DataChunk in;
      in.Initialize(c_types, 1000);
      DataChunk out;
      out.Initialize(o_types, kStandardVectorSize);

      for (int b = 0; b < 4; ++b) {
        in.Reset();
        for (size_t i = 0; i < 1000; ++i) {
          const int32_t id = b * 1000 + static_cast<int32_t>(i) + 1;
          in.data(0).SetInt4(i, id);
          in.data(1).SetInt4(i, (id % 37) - 10);
          in.data(2).SetText(i, pad);
        }
        in.SetCardinality(1000);
        auto res = op.Execute(in, &out);
        EXPECT_TRUE(res.ok()) << res.status().message();
      }

      std::vector<std::pair<int64_t, int32_t>> results;
      results.reserve(4000);
      for (;;) {
        auto res = op.Drain(&out);
        EXPECT_TRUE(res.ok()) << res.status().message();
        for (size_t r = 0; r < out.size(); ++r) {
          results.emplace_back(out.data(3).GetInt8(r), out.data(4).GetInt4(r));
        }
        if (res.value() == OperatorResult::FINISHED) {
          break;
        }
      }

      *out_peak = mgr.QueryPeakBytes();
      op.Close();
      EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
      return results;
    };

    uint64_t inmem_peak = 0;
    uint64_t spill_peak = 0;
    auto expected = run_direct_sliding(64ULL * 1024ULL * 1024ULL, &inmem_peak);
    auto actual = run_direct_sliding(64ULL * 1024ULL, &spill_peak);

    ASSERT_EQ(actual, expected);
    ASSERT_GT(inmem_peak, 512ULL * 1024ULL);
    // CRITICAL BOUNDED-RAM PROOF: spilled sliding window MUST NOT reload the
    // full partition into RAM (`spill_peak < 50%` of `inmem_peak`)!
    EXPECT_LT(spill_peak, inmem_peak / 2)
        << "inmem_peak=" << inmem_peak << " spill_peak=" << spill_peak;

    size_t leftover = 0;
    for (const auto& entry :
         std::filesystem::directory_iterator(win_spill_dir)) {
      (void)entry;
      ++leftover;
    }
    EXPECT_EQ(leftover, 0u);
  }

  // 1b. Full SQL parity: multi-page ROWS, EXCLUDE TIES / CURRENT ROW / GROUP,
  //     GROUPS cross-page, LAG/LEAD, FIRST/LAST/NTH_VALUE, STRING_AGG,
  //     MAX(wide_text), FILTER, ranking functions.
  check_parity("sliding_rows_exclude_nav_agg",
               "SELECT id, "
               "  SUM(val) FILTER (WHERE val > 0) OVER ("
               "    ORDER BY grp ROWS BETWEEN 150 PRECEDING AND 150 FOLLOWING "
               "EXCLUDE TIES), "
               "  MAX(pad) OVER ("
               "    ORDER BY grp ROWS BETWEEN 80 PRECEDING AND 80 FOLLOWING), "
               "  STRING_AGG(tag, ',') OVER ("
               "    ORDER BY grp ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING "
               "EXCLUDE CURRENT ROW), "
               "  LAG(val, 180, -77) OVER (ORDER BY grp), "
               "  LEAD(val, 180, -88) OVER (ORDER BY grp), "
               "  FIRST_VALUE(id) OVER ("
               "    ORDER BY grp GROUPS BETWEEN 2 PRECEDING AND 2 FOLLOWING "
               "EXCLUDE CURRENT ROW), "
               "  LAST_VALUE(id) OVER ("
               "    ORDER BY grp GROUPS BETWEEN 2 PRECEDING AND 2 FOLLOWING "
               "EXCLUDE GROUP), "
               "  NTH_VALUE(id, 3) OVER ("
               "    ORDER BY grp GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING "
               "EXCLUDE NO OTHERS), "
               "  RANK() OVER (ORDER BY grp), "
               "  DENSE_RANK() OVER (ORDER BY grp), "
               "  CUME_DIST() OVER (ORDER BY grp), "
               "  PERCENT_RANK() OVER (ORDER BY grp), "
               "  NTILE(7) OVER (ORDER BY grp) "
               "FROM w_main ORDER BY id");

  // 2. Constant multi-page peer group (`ORDER BY const`): verifies O(1)
  //    `crossing_peer_bounds_` without forward lookahead page thrashing.
  check_parity("constant_multipage_peer_group",
               "SELECT id, "
               "  COUNT(*) OVER (ORDER BY (id * 0) GROUPS BETWEEN CURRENT ROW "
               "AND CURRENT ROW EXCLUDE GROUP), "
               "  SUM(val) OVER (ORDER BY (id * 0) GROUPS BETWEEN CURRENT ROW "
               "AND CURRENT ROW EXCLUDE TIES), "
               "  CUME_DIST() OVER (ORDER BY (id * 0)), "
               "  DENSE_RANK() OVER (ORDER BY (id * 0)) "
               "FROM w_main WHERE id <= 2500 ORDER BY id");

  // 3. RANGE frames: FLOAT8 with NaN, +Inf, -Inf, NULL (mixed-NULL boundary
  //    pages, ASC/DESC, NULLS FIRST/LAST) + temporal DATE +/- INT4!
  ASSERT_TRUE(sess->Execute("CREATE TABLE w_range ("
                            "  id INT PRIMARY KEY, "
                            "  f DOUBLE PRECISION, "
                            "  d DATE, "
                            "  val INT, "
                            "  pad TEXT)")
                  .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO w_range "
                    "SELECT g, "
                    "  CASE "
                    "    WHEN g % 17 = 0 THEN NULL "
                    "    WHEN g % 29 = 0 THEN 'NaN'::DOUBLE PRECISION "
                    "    WHEN g % 31 = 0 THEN 'Infinity'::DOUBLE PRECISION "
                    "    WHEN g % 37 = 0 THEN '-Infinity'::DOUBLE PRECISION "
                    "    ELSE (g::DOUBLE PRECISION) * 0.5 "
                    "  END, "
                    "  CASE WHEN g % 19 = 0 THEN NULL ELSE DATE '2024-01-01' + "
                    "(g % 90) END, "
                    "  g % 13, "
                    "  repeat('R', 200) "
                    "FROM generate_series(1, 1500) AS g")
          .ok());

  check_parity("range_float8_nan_inf_nulls_first_asc",
               "SELECT id, "
               "  SUM(val) OVER (ORDER BY f ASC NULLS FIRST RANGE BETWEEN 5.0 "
               "PRECEDING AND 5.0 FOLLOWING), "
               "  COUNT(*) OVER (ORDER BY f ASC NULLS FIRST RANGE BETWEEN 5.0 "
               "PRECEDING AND 5.0 FOLLOWING EXCLUDE CURRENT ROW) "
               "FROM w_range ORDER BY id");

  check_parity("range_float8_nan_inf_nulls_last_desc",
               "SELECT id, "
               "  SUM(val) OVER (ORDER BY f DESC NULLS LAST RANGE BETWEEN 5.0 "
               "PRECEDING AND 5.0 FOLLOWING), "
               "  COUNT(*) OVER (ORDER BY f DESC NULLS LAST RANGE BETWEEN 5.0 "
               "PRECEDING AND 5.0 FOLLOWING EXCLUDE TIES) "
               "FROM w_range ORDER BY id");

  check_parity("range_date_temporal_nulls_first",
               "SELECT id, "
               "  SUM(val) OVER (ORDER BY d ASC NULLS FIRST RANGE BETWEEN 3 "
               "PRECEDING AND 3 FOLLOWING), "
               "  FIRST_VALUE(val) OVER (ORDER BY d ASC NULLS FIRST RANGE "
               "BETWEEN 2 PRECEDING AND 2 FOLLOWING) "
               "FROM w_range ORDER BY id");

  // 4. Error SQLSTATEs (`22013`, `2201G`, `22014`) & early `LIMIT` cleanup
  //    under spilled paged mode (`work_mem = '64KB'`).
  ASSERT_TRUE(sess->Execute("SET work_mem = '64KB'").ok());

  {
    auto r_22013 = sess->Execute(
        "SELECT SUM(val) OVER (ORDER BY id ROWS BETWEEN (id - 500) PRECEDING "
        "AND CURRENT ROW) "
        "FROM w_main");
    ASSERT_FALSE(r_22013.ok());
    EXPECT_EQ(r_22013.status().sql_state(),
              SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  }

  {
    auto r_2201g = sess->Execute(
        "SELECT NTILE(CASE WHEN id = 1000 THEN 0 ELSE 4 END) OVER (ORDER BY "
        "id), "
        "       LAG(val, 5) OVER (ORDER BY id) "
        "FROM w_main");
    ASSERT_FALSE(r_2201g.ok());
    EXPECT_EQ(r_2201g.status().sql_state(),
              SqlState::INVALID_ARGUMENT_FOR_NTILE);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  }

  {
    auto r_22014 = sess->Execute(
        "SELECT NTH_VALUE(val, CASE WHEN id = 1200 THEN 0 ELSE 1 END) "
        "       OVER (ORDER BY id ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING) "
        "FROM w_main");
    ASSERT_FALSE(r_22014.ok());
    EXPECT_EQ(r_22014.status().sql_state(),
              SqlState::INVALID_ARGUMENT_FOR_NTH_VALUE);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  }

  // Early `LIMIT 10` over a spilled sliding window must return exact rows and
  // clean up all tracked RAM & spill files immediately.
  check_parity("early_limit_spilled_sliding",
               "SELECT id, "
               "  SUM(val) OVER (ORDER BY id ROWS BETWEEN 100 PRECEDING AND "
               "100 FOLLOWING), "
               "  LAG(val, 50, -1) OVER (ORDER BY id) "
               "FROM w_main ORDER BY id LIMIT 10");
}

// Regression test for the unified paged Window evaluator over SpillEngine:
//   1. Monotonic-prefix `RANGE`/`ROWS` crossing multi-page peer groups +
//      whole-partition `COUNT(*) FILTER (WHERE ...)` parity between in-memory
//      and spilled `work_mem = 64KB`.
//   2. Empty `spill_dir` stays cleanly in memory when `work_mem` is exceeded
//      and releases 100% of tracked bytes on `Close()`.
//   3. Parallel partition-aligned `SortSource -> Window` with `SpillEngine`
//      spill + early `LIMIT` cleans up all blocks and spill files cleanly.
TEST(WindowPagedSpillTest,
     UnifiedWindowMonotonicPrefixEmptySpillDirAndParallelEarlyLimit) {
  const auto unique_tag = std::to_string(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const std::filesystem::path db_dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_p55a_unified_win_" + unique_tag);
  std::filesystem::remove_all(db_dir);

  struct DirCleanup {
    std::filesystem::path p;
    ~DirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(p, ec);
    }
  } cleanup{db_dir};

  // 1. Empty `spill_dir` stays cleanly in memory without error even when
  //    partition RAM exceeds `work_mem = 64 KiB`.
  {
    RootMemoryPool mgr(8ULL * 1024ULL * 1024ULL);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 64ULL * 1024ULL;
    ctx.config.spill_dir = "";  // intentionally empty

    std::vector<LogicalType> c_types{LogicalType{TypeId::INT4},
                                     LogicalType{TypeId::TEXT}};
    std::vector<LogicalType> o_types{LogicalType{TypeId::INT4},
                                     LogicalType{TypeId::TEXT},
                                     LogicalType{TypeId::INT8}};

    std::vector<PhysicalOrderByItem> ob;
    ob.push_back(PhysicalOrderByItem{
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}),
        false, false});

    std::vector<PhysicalWindowSpec> wins;
    {
      PhysicalWindowSpec w;
      w.win_kind = WindowFuncKind::ROW_NUMBER;
      w.return_type = LogicalType{TypeId::INT8};
      wins.push_back(std::move(w));
    }

    PhysicalWindowOperator op({}, std::move(ob), std::move(wins), c_types,
                              o_types, &ctx);

    const std::string wide(4096, 'M');
    DataChunk in;
    in.Initialize(c_types, 64);
    for (size_t i = 0; i < 64; ++i) {
      in.data(0).SetInt4(i, static_cast<int32_t>(i + 1));
      in.data(1).SetText(i, wide);
    }
    in.SetCardinality(64);

    DataChunk out;
    out.Initialize(o_types, kStandardVectorSize);
    auto exec_res = op.Execute(in, &out);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();

    size_t rows = 0;
    for (;;) {
      auto drain_res = op.Drain(&out);
      ASSERT_TRUE(drain_res.ok()) << drain_res.status().message();
      for (size_t r = 0; r < out.size(); ++r) {
        EXPECT_EQ(out.data(2).GetInt8(r), static_cast<int64_t>(rows + 1));
        ++rows;
      }
      if (drain_res.value() == OperatorResult::FINISHED) {
        break;
      }
    }
    EXPECT_EQ(rows, 64u);
    EXPECT_EQ(op.last_spilled_page_count(), 0u);

    op.Close();
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
  }

  // 2 & 3. End-to-end SQL monotonic-prefix crossing-page peer groups +
  //        parallel spilled partition-aligned Window with early `LIMIT`.
  DbConfig cfg;
  cfg.data_dir = db_dir.string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE w_mono ("
                            "  id INT PRIMARY KEY, "
                            "  part_k INT, "
                            "  peer_k INT, "
                            "  val INT, "
                            "  pad TEXT)")
                  .ok());

  // 2,400 rows across 4 partitions, with wide 220-byte padding and only 6
  // distinct `peer_k` values per partition so each peer group spans multiple
  // 8 KiB spill pages under `work_mem = 64KB`.
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO w_mono "
              "SELECT g, g % 4, (g / 4) % 6, (g % 29) - 10, repeat('X', 220) "
              "FROM generate_series(1, 2400) AS g")
          .ok());

  auto run_sql = [&](const std::string& work_mem, int workers,
                     const std::string& sql) {
    EXPECT_TRUE(sess->Execute("SET work_mem = '" + work_mem + "'").ok());
    EXPECT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = " +
                              std::to_string(workers))
                    .ok());
    auto res = sess->Execute(sql);
    EXPECT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
    EXPECT_EQ(db->spill_engine()->GetStats().active_blocks, 0u);
    if (!res.ok() || res.value().empty()) {
      return std::vector<std::vector<Value>>{};
    }
    return std::move(res.value().back().rows);
  };

  // Multi-page crossing peer group `RANGE` monotonic prefix + `ROWS` monotonic
  // prefix + `COUNT(*) FILTER (WHERE ...)` whole-partition aggregate.
  const std::string mono_sql =
      "SELECT id, "
      "  SUM(val) OVER (ORDER BY peer_k RANGE BETWEEN UNBOUNDED PRECEDING AND "
      "CURRENT ROW), "
      "  SUM(val) OVER (ORDER BY peer_k, id ROWS BETWEEN UNBOUNDED PRECEDING "
      "AND CURRENT ROW), "
      "  COUNT(*) FILTER (WHERE val > 0) OVER (), "
      "  DENSE_RANK() OVER (ORDER BY peer_k) "
      "FROM w_mono WHERE part_k = 0 ORDER BY id";

  auto expected_mono = run_sql("64MB", 0, mono_sql);
  auto spilled_mono = run_sql("64KB", 0, mono_sql);
  ASSERT_EQ(expected_mono.size(), 600u);
  EXPECT_EQ(spilled_mono, expected_mono);

  // Parallel partition-aligned `SortSource -> Window` with spill + early LIMIT.
  const std::string parallel_limit_sql =
      "SELECT id, part_k, "
      "  SUM(val) OVER (PARTITION BY part_k ORDER BY peer_k RANGE BETWEEN "
      "UNBOUNDED PRECEDING AND CURRENT ROW), "
      "  LAG(val, 25, -555) OVER (PARTITION BY part_k ORDER BY peer_k, id) "
      "FROM w_mono ORDER BY id LIMIT 15";

  auto expected_par = run_sql("64MB", 0, parallel_limit_sql);
  auto spilled_par = run_sql("64KB", 4, parallel_limit_sql);
  ASSERT_EQ(expected_par.size(), 15u);
  EXPECT_EQ(spilled_par, expected_par);

  // Confirm zero leftover `.spill` files after all runs.
  const std::filesystem::path live_spill_dir(db->spill_engine()->spill_dir());
  size_t leftover = 0;
  if (std::filesystem::exists(live_spill_dir)) {
    for (const auto& entry :
         std::filesystem::directory_iterator(live_spill_dir)) {
      (void)entry;
      ++leftover;
    }
  }
  EXPECT_EQ(leftover, 0u);
}

TEST(WindowPagedSpillTest,
     SpilledHashJoinAndHashAggReportSpillEngineStatsAndZeroLeaks) {
  const auto unique_tag = std::to_string(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const std::filesystem::path db_dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_tbm_hj_ha_stats_" + unique_tag);
  std::filesystem::remove_all(db_dir);

  struct DirCleanup {
    std::filesystem::path p;
    ~DirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(p, ec);
    }
  } cleanup{db_dir};

  DbConfig cfg;
  cfg.data_dir = db_dir.string();
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE tbm_left ("
                            "  id INT PRIMARY KEY, "
                            "  k INT, "
                            "  v INT, "
                            "  pad TEXT)")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE tbm_right ("
                            "  id INT PRIMARY KEY, "
                            "  k INT, "
                            "  v INT, "
                            "  pad TEXT)")
                  .ok());

  // 1,600 wide rows per table (~400 KiB raw payload each) so `work_mem = 64KB`
  // guarantees Grace-Hash spill on `HashJoin` and Partition-Freeze spill on
  // `HashAgg` (including `COUNT(DISTINCT ...)`).
  ASSERT_TRUE(sess->Execute("INSERT INTO tbm_left "
                            "SELECT g, g % 800, g % 97, repeat('L', 240) "
                            "FROM generate_series(1, 1600) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO tbm_right "
                            "SELECT g, g % 800, g % 53, repeat('R', 240) "
                            "FROM generate_series(1, 1600) AS g")
                  .ok());

  auto assert_clean_resources = [&](std::string_view label) {
    const auto st = db->spill_engine()->GetStats();
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u) << label;
    EXPECT_EQ(st.active_stream_files, 0u) << label;
    EXPECT_EQ(st.active_blocks, 0u) << label;
  };

  auto run_sql = [&](const std::string& work_mem, int workers,
                     const std::string& sql, std::string_view label) {
    EXPECT_TRUE(sess->Execute("SET work_mem = '" + work_mem + "'").ok());
    EXPECT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = " +
                              std::to_string(workers))
                    .ok());
    auto res = sess->Execute(sql);
    EXPECT_TRUE(res.ok()) << label << ": " << res.status().message();
    assert_clean_resources(label);
    if (!res.ok() || res.value().empty()) {
      return std::vector<std::vector<Value>>{};
    }
    return std::move(res.value().back().rows);
  };

  auto sort_rows = [](std::vector<std::vector<Value>> rows) {
    std::sort(rows.begin(), rows.end(),
              [](const std::vector<Value>& a, const std::vector<Value>& b) {
                const size_t n = std::min(a.size(), b.size());
                for (size_t i = 0; i < n; ++i) {
                  if (a[i].IsNull() != b[i].IsNull()) {
                    return a[i].IsNull();
                  }
                  if (a[i].IsNull()) {
                    continue;
                  }
                  const std::string sa = a[i].ToPgText();
                  const std::string sb = b[i].ToPgText();
                  if (sa != sb) {
                    return sa < sb;
                  }
                }
                return a.size() < b.size();
              });
    return rows;
  };

  // 1. Spilled HashJoin (sequential + parallel + early LIMIT): omit SQL
  //    `ORDER BY` so `HashJoin` is the SOLE spillable operator in the query and
  //    `SpillEngine::GetStats()` deltas strictly measure `HashJoin` spill.
  const std::string hj_sql =
      "SELECT l.id, r.id, length(l.pad) + length(r.pad) "
      "FROM tbm_left l INNER JOIN tbm_right r ON l.k = r.k";
  const auto expected_hj = sort_rows(run_sql("64MB", 0, hj_sql, "hj_in_mem"));

  const auto before_hj_seq = db->spill_engine()->GetStats();
  const auto spilled_hj_seq =
      sort_rows(run_sql("64KB", 0, hj_sql, "hj_spill_seq"));
  const auto after_hj_seq = db->spill_engine()->GetStats();
  EXPECT_EQ(spilled_hj_seq, expected_hj);
  EXPECT_GT(after_hj_seq.total_spilled_bytes_disk,
            before_hj_seq.total_spilled_bytes_disk);
  EXPECT_GT(after_hj_seq.total_spilled_bytes_raw,
            before_hj_seq.total_spilled_bytes_raw);

  const auto before_hj_par = db->spill_engine()->GetStats();
  const auto spilled_hj_par =
      sort_rows(run_sql("64KB", 4, hj_sql, "hj_spill_par"));
  const auto after_hj_par = db->spill_engine()->GetStats();
  EXPECT_EQ(spilled_hj_par, expected_hj);
  EXPECT_GT(after_hj_par.total_spilled_bytes_disk,
            before_hj_par.total_spilled_bytes_disk);
  EXPECT_GT(after_hj_par.total_spilled_bytes_raw,
            before_hj_par.total_spilled_bytes_raw);

  const auto before_hj_limit = db->spill_engine()->GetStats();
  const auto hj_limit =
      run_sql("64KB", 0,
              "SELECT l.id, r.id, length(l.pad) + length(r.pad) "
              "FROM tbm_left l INNER JOIN tbm_right r ON l.k = r.k LIMIT 7",
              "hj_spill_limit");
  const auto after_hj_limit = db->spill_engine()->GetStats();
  EXPECT_EQ(hj_limit.size(), 7u);
  EXPECT_GT(after_hj_limit.total_spilled_bytes_disk,
            before_hj_limit.total_spilled_bytes_disk);
  EXPECT_GT(after_hj_limit.total_spilled_bytes_raw,
            before_hj_limit.total_spilled_bytes_raw);

  // 2. Spilled HashAgg (grouped + COUNT(DISTINCT) + parallel + early LIMIT):
  //    omit SQL `ORDER BY` so `HashAgg` is the SOLE spillable operator in the
  //    query and `SpillEngine::GetStats()` deltas strictly measure
  //    `HashAgg` spill.
  const std::string ha_sql =
      "SELECT k, pad, COUNT(*), SUM(v), COUNT(DISTINCT v) "
      "FROM tbm_left GROUP BY k, pad";
  const auto expected_ha = sort_rows(run_sql("64MB", 0, ha_sql, "ha_in_mem"));

  const auto before_ha_seq = db->spill_engine()->GetStats();
  const auto spilled_ha_seq =
      sort_rows(run_sql("64KB", 0, ha_sql, "ha_spill_seq"));
  const auto after_ha_seq = db->spill_engine()->GetStats();
  EXPECT_EQ(spilled_ha_seq, expected_ha);
  EXPECT_GT(after_ha_seq.total_spilled_bytes_disk,
            before_ha_seq.total_spilled_bytes_disk);
  EXPECT_GT(after_ha_seq.total_spilled_bytes_raw,
            before_ha_seq.total_spilled_bytes_raw);

  const std::string ha_par_sql =
      "SELECT k, pad, COUNT(*), SUM(v) "
      "FROM tbm_left GROUP BY k, pad";
  const auto expected_ha_par =
      sort_rows(run_sql("64MB", 0, ha_par_sql, "ha_par_in_mem"));
  const auto before_ha_par = db->spill_engine()->GetStats();
  const auto spilled_ha_par =
      sort_rows(run_sql("64KB", 4, ha_par_sql, "ha_spill_par"));
  const auto after_ha_par = db->spill_engine()->GetStats();
  EXPECT_EQ(spilled_ha_par, expected_ha_par);
  EXPECT_GT(after_ha_par.total_spilled_bytes_disk,
            before_ha_par.total_spilled_bytes_disk);
  EXPECT_GT(after_ha_par.total_spilled_bytes_raw,
            before_ha_par.total_spilled_bytes_raw);

  const auto before_ha_limit = db->spill_engine()->GetStats();
  const auto ha_limit =
      run_sql("64KB", 0,
              "SELECT k, pad, COUNT(*) FROM tbm_left GROUP BY k, pad LIMIT 5",
              "ha_spill_limit");
  const auto after_ha_limit = db->spill_engine()->GetStats();
  EXPECT_EQ(ha_limit.size(), 5u);
  EXPECT_GT(after_ha_limit.total_spilled_bytes_disk,
            before_ha_limit.total_spilled_bytes_disk);
  EXPECT_GT(after_ha_limit.total_spilled_bytes_raw,
            before_ha_limit.total_spilled_bytes_raw);

  // Confirm zero leftover `.spill` files after all spilled join & agg runs.
  const std::filesystem::path live_spill_dir(db->spill_engine()->spill_dir());
  size_t leftover = 0;
  if (std::filesystem::exists(live_spill_dir)) {
    for (const auto& entry :
         std::filesystem::directory_iterator(live_spill_dir)) {
      (void)entry;
      ++leftover;
    }
  }
  EXPECT_EQ(leftover, 0u);
}

TEST(WindowPagedSpillTest, WindowPageSegmentTreeBuildHonorsCancellation) {
  // Construct a sliding-frame partition with 4,100 pages (`kSlidingMaxPageRows`
  // = 64 => 262,400 tiny INT4 rows in RAM, `leaf_base = 8192` => 8,191 internal
  // nodes). Wrap `sum`'s `combine` to trigger `activity.RequestCancel()` on its
  // 10th call — proving `WindowPageSegmentTree::Build()` catches cancellation
  // at its 4,096-node periodic check, propagates `SqlState::QUERY_CANCELED`,
  // and releases 100% of tracked memory cleanly!
  const AggregateFunction* sum_fn =
      FunctionRegistry::Instance().LookupAggregate("sum");
  ASSERT_NE(sum_fn, nullptr);
  ASSERT_NE(sum_fn->combine, nullptr);

  static std::atomic<SessionActivity*> g_cancel_target{nullptr};
  static std::atomic<uint64_t> g_combine_calls{0};
  static AggStateCombineFn g_real_combine = nullptr;
  g_real_combine = sum_fn->combine;
  g_combine_calls.store(0, std::memory_order_relaxed);

  SessionActivity activity(/*pid=*/77);
  activity.BeginStatementExecution(/*statement_timeout_ms=*/0);
  g_cancel_target.store(&activity, std::memory_order_release);

  AggregateFunction cancel_sum_fn = *sum_fn;
  cancel_sum_fn.combine = [](const AggregateExecSpec& spec, const uint8_t* src,
                             uint8_t* dst) -> Status {
    const uint64_t n = g_combine_calls.fetch_add(1, std::memory_order_relaxed);
    if (n == 10u) {
      if (SessionActivity* act =
              g_cancel_target.load(std::memory_order_acquire)) {
        act->RequestCancel();
      }
    }
    return g_real_combine(spec, src, dst);
  };

  RootMemoryPool mgr(/*max_query_memory_bytes=*/0);
  ExecContext ctx;
  ctx.services.memory_pool = &mgr;
  ctx.services.activity = &activity;
  ctx.config.work_mem_bytes = 64ULL * 1024ULL * 1024ULL;
  ctx.config.spill_dir = "";

  const std::vector<LogicalType> c_types{LogicalType{TypeId::INT4},
                                         LogicalType{TypeId::INT4}};
  const std::vector<LogicalType> o_types{LogicalType{TypeId::INT4},
                                         LogicalType{TypeId::INT4},
                                         LogicalType{TypeId::INT8}};

  std::vector<PhysicalOrderByItem> ob;
  ob.push_back(PhysicalOrderByItem{
      std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}),
      /*is_desc=*/false, /*nulls_first=*/false});

  PhysicalWindowFrame frame;
  frame.mode = WindowFrameMode::ROWS;
  frame.start.kind = WindowFrameBoundKind::OFFSET_PRECEDING;
  frame.start.offset =
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt8(100));
  frame.end.kind = WindowFrameBoundKind::OFFSET_FOLLOWING;
  frame.end.offset =
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt8(100));
  frame.exclude = WindowFrameExclude::NO_OTHERS;

  PhysicalWindowSpec w0;
  w0.win_kind = WindowFuncKind::AGGREGATE;
  w0.agg_func = &cancel_sum_fn;
  w0.return_type = LogicalType{TypeId::INT8};
  w0.args.push_back(
      std::make_unique<PhysicalColumnRefExpr>(1u, LogicalType{TypeId::INT4}));
  w0.frame = std::move(frame);

  std::vector<PhysicalWindowSpec> wins;
  wins.push_back(std::move(w0));

  PhysicalWindowOperator op({}, std::move(ob), std::move(wins), c_types,
                            o_types, &ctx);

  constexpr size_t kTotalRows = 4100u * 64u;
  DataChunk in;
  in.Initialize(c_types, kStandardVectorSize);
  DataChunk out;
  out.Initialize(o_types, kStandardVectorSize);

  for (size_t base = 0; base < kTotalRows; base += kStandardVectorSize) {
    const size_t n = std::min<size_t>(kStandardVectorSize, kTotalRows - base);
    in.Reset();
    for (size_t i = 0; i < n; ++i) {
      in.data(0).SetInt4(i, static_cast<int32_t>(base + i));
      in.data(1).SetInt4(i, 1);
    }
    in.SetCardinality(n);
    auto exec_res = op.Execute(in, &out);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
  }

  auto drain_res = op.Drain(&out);
  ASSERT_FALSE(drain_res.ok());
  EXPECT_EQ(drain_res.status().sql_state(), SqlState::QUERY_CANCELED);

  // Stopped at the 4,096-node checkpoint strictly before combining all 8,191
  // internal nodes (2 combines per populated internal node).
  const uint64_t combines = g_combine_calls.load(std::memory_order_relaxed);
  EXPECT_GT(combines, 10u);
  EXPECT_LT(combines, 8191u * 2u);

  op.Close();
  g_cancel_target.store(nullptr, std::memory_order_release);
  activity.EndStatementExecution();
  EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
