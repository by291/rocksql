// =============================================================================
// tests/unit/txn_pax_write_buffer_test.cpp — Stage 2A TxnPaxWriteBuffer &
//                                            Three-Path Commit Hook Tests
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

struct TempTxnEnv {
  fs::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<TxnManager> txn_mgr;

  explicit TempTxnEnv(std::string_view tag, GroupCommitConfig gc_cfg = {},
                      TxnBufferConfig buf_cfg = {}, bool sync_wal = false) {
    const auto now_ns =
        std::chrono::steady_clock::now().time_since_epoch().count();
    dir = fs::temp_directory_path() /
          ("rocksql_txn_pax_test_" + std::string(tag) + "_" +
           std::to_string(now_ns));
    fs::remove_all(dir);
    fs::create_directories(dir);

    auto eng_res = RocksEngine::Open(dir.string());
    EXPECT_TRUE(eng_res.ok()) << eng_res.status().message();
    engine = std::move(eng_res).value();
    txn_mgr = std::make_unique<TxnManager>(engine.get(), sync_wal, gc_cfg,
                                           std::move(buf_cfg));
    EXPECT_TRUE(txn_mgr->init_status().ok())
        << txn_mgr->init_status().message();
  }

  ~TempTxnEnv() {
    txn_mgr.reset();
    engine.reset();
    std::error_code ec;
    fs::remove_all(dir, ec);
  }

  std::string CreateDummyPaxFile(std::string_view name) const {
    const fs::path p = dir / name;
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs << "RSPX_TEST_PAYLOAD";
    return p.string();
  }
};

StagedPaxSegmentOp MakeRegisterOp(uint64_t artifact_id, uint64_t seg_id,
                                  uint32_t table_id, std::string file_path) {
  StagedPaxSegmentOp op;
  op.op = PaxLedgerOpKind::REGISTER_SEGMENT;
  op.artifact_id = artifact_id;
  op.segment_id = seg_id;
  op.table_id = table_id;
  op.storage_id = table_id;
  op.pax_filename = "seg_" + std::to_string(seg_id) + ".pax";
  op.staging_file_path = std::move(file_path);
  op.row_count = 100;
  op.file_size_bytes = 4096;
  op.is_sorted = true;
  op.uses_ledger_commit_ts = true;
  op.order_by_col_id = 1;
  return op;
}

TEST(TxnPaxWriteBufferTest, StatementSavepointAbortAndDtorUnlinkOrphans) {
  TempTxnEnv env("orphan_cleanup");

  // 1. Statement rollback immediately unlinks uncommitted staging file.
  {
    auto txn = env.txn_mgr->Begin();
    const std::string p1 = env.CreateDummyPaxFile("stmt_rb.pax");
    ASSERT_TRUE(fs::exists(p1));
    ASSERT_TRUE(txn->StagePaxSegmentOp(MakeRegisterOp(1, 1, 10, p1)).ok());
    EXPECT_TRUE(txn->pax_write_buffer().HasUncommittedStatementOps());
    txn->RollbackStatement();
    EXPECT_FALSE(fs::exists(p1));
    EXPECT_TRUE(txn->pax_write_buffer().Empty());
    env.txn_mgr->Abort(txn.get());
  }

  // 2. Savepoint rollback unlinks inner files while preserving outer files.
  {
    auto txn = env.txn_mgr->Begin();
    const std::string p_outer = env.CreateDummyPaxFile("sp_outer.pax");
    const std::string p_inner = env.CreateDummyPaxFile("sp_inner.pax");
    const std::string p_barrier = env.CreateDummyPaxFile("sp_barrier.pax");

    ASSERT_TRUE(txn->StagePaxSegmentOp(MakeRegisterOp(1, 2, 10, p_outer)).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    txn->Savepoint("sp1");
    ASSERT_TRUE(txn->StagePaxSegmentOp(MakeRegisterOp(1, 3, 10, p_inner)).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    txn->ddl_journal().RecordPaxSegmentOp(MakeRegisterOp(1, 4, 10, p_barrier));

    ASSERT_TRUE(txn->RollbackToSavepoint("sp1").ok());
    EXPECT_TRUE(fs::exists(p_outer));
    EXPECT_FALSE(fs::exists(p_inner));
    EXPECT_FALSE(fs::exists(p_barrier));
    EXPECT_EQ(txn->pax_write_buffer().CommittedCount(), 1u);
    EXPECT_TRUE(txn->ddl_journal().pax_segment_ops().empty());

    // Explicit Abort unlinks remaining outer file.
    env.txn_mgr->Abort(txn.get());
    EXPECT_FALSE(fs::exists(p_outer));
  }

  // 3. RAII ~Transaction() auto-abort unlinks uncommitted files cleanly.
  const std::string p_raii = env.CreateDummyPaxFile("raii_abort.pax");
  {
    auto txn = env.txn_mgr->Begin();
    ASSERT_TRUE(txn->StagePaxSegmentOp(MakeRegisterOp(1, 5, 10, p_raii)).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(fs::exists(p_raii));
  }
  EXPECT_FALSE(fs::exists(p_raii));
}

TEST(TxnPaxWriteBufferTest, ReadOnlyRejectedAndNonBarrierGroupCommitCoalesces) {
  GroupCommitConfig gc_cfg;
  gc_cfg.delay_us = 2000;
  gc_cfg.max_batch_size = 16;
  TempTxnEnv env("group_commit", gc_cfg);

  // READ_ONLY transaction must reject StagePaxSegmentOp with 25006.
  {
    auto ro_txn = env.txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                                     AccessMode::READ_ONLY);
    Status st = ro_txn->StagePaxSegmentOp(MakeRegisterOp(1, 1, 10, ""));
    ASSERT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::READ_ONLY_SQL_TRANSACTION);
    env.txn_mgr->Abort(ro_txn.get());
  }

  std::mutex pub_mu;
  std::vector<std::pair<uint64_t, uint64_t>> published_seg_ts;
  env.txn_mgr->SetPaxLedgerCallbacks(
      [](std::span<const StagedPaxSegmentOp> ops, uint64_t commit_ts,
         StorageWriteBatch* batch) -> Status {
        for (const StagedPaxSegmentOp& op : ops) {
          batch->PutSys("test_pax:" + std::to_string(op.segment_id),
                        std::to_string(commit_ts));
        }
        return Status::Ok();
      },
      [&](std::span<const StagedPaxSegmentOp> ops, uint64_t commit_ts) {
        std::lock_guard<std::mutex> lk(pub_mu);
        for (const StagedPaxSegmentOp& op : ops) {
          published_seg_ts.emplace_back(op.segment_id, commit_ts);
        }
      });

  // 8 concurrent writers commit non-barrier `TxnPaxWriteBuffer` ops ->
  // zero barrier batches, positive coalescing, and all 8 persisted in cf_sys.
  constexpr int kThreads = 8;
  std::atomic<int> ready{0};
  std::atomic<bool> go{false};
  std::vector<std::thread> threads;
  std::vector<Status> statuses(kThreads);
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&, i]() {
      auto txn = env.txn_mgr->Begin();
      const std::string p =
          env.CreateDummyPaxFile("gc_" + std::to_string(i) + ".pax");
      Status s = txn->StagePaxSegmentOp(
          MakeRegisterOp(1, static_cast<uint64_t>(i + 100), 42, p));
      if (s.ok()) {
        s = txn->CommitStatement();
      }
      ready.fetch_add(1, std::memory_order_release);
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      if (s.ok()) {
        s = env.txn_mgr->Commit(txn.get());
      }
      statuses[i] = std::move(s);
    });
  }
  while (ready.load(std::memory_order_acquire) < kThreads) {
    std::this_thread::yield();
  }
  go.store(true, std::memory_order_release);
  for (std::thread& th : threads) {
    th.join();
  }

  for (int i = 0; i < kThreads; ++i) {
    EXPECT_TRUE(statuses[i].ok()) << statuses[i].message();
    auto v = env.engine->GetSys("test_pax:" + std::to_string(i + 100));
    ASSERT_TRUE(v.ok());
    EXPECT_TRUE(v.value().has_value());
  }

  const CommitPipelineStats stats = env.txn_mgr->GetCommitPipelineStats();
  EXPECT_EQ(stats.barrier_batches, 0u);
  EXPECT_EQ(stats.committed_txns, static_cast<uint64_t>(kThreads));
  EXPECT_GE(stats.coalesced_batches, 1u);
  EXPECT_EQ(published_seg_ts.size(), static_cast<size_t>(kThreads));
  EXPECT_TRUE(env.txn_mgr->HasTableWritesAfter(42, 0));
}

TEST(TxnPaxWriteBufferTest,
     BarrierMergeDroppedFilterChunkedLargeTxnAndWalFailureGuard) {
  TxnBufferConfig buf_cfg;
  buf_cfg.commit_chunk_bytes = 512;  // Tiny threshold to exercise Path 3
  TempTxnEnv env("barrier_chunked", {}, buf_cfg);

  std::vector<uint64_t> published_ids;
  env.txn_mgr->SetPaxLedgerCallbacks(
      [](std::span<const StagedPaxSegmentOp> ops, uint64_t commit_ts,
         StorageWriteBatch* batch) -> Status {
        for (const StagedPaxSegmentOp& op : ops) {
          batch->PutSys("pax_k:" + std::to_string(op.segment_id),
                        std::to_string(commit_ts));
        }
        return Status::Ok();
      },
      [&](std::span<const StagedPaxSegmentOp> ops, uint64_t /*commit_ts*/) {
        for (const StagedPaxSegmentOp& op : ops) {
          published_ids.push_back(op.segment_id);
        }
      });

  // 1. Path 2 (Barrier): mixes pax_write_buffer_ + ddl_journal_.pax_segment_ops
  //    while filtering out a dropped table's REGISTER_SEGMENT and unlinking it.
  {
    auto txn = env.txn_mgr->Begin();
    const std::string p_keep1 = env.CreateDummyPaxFile("bar_keep1.pax");
    const std::string p_keep2 = env.CreateDummyPaxFile("bar_keep2.pax");
    const std::string p_drop = env.CreateDummyPaxFile("bar_drop.pax");

    ASSERT_TRUE(
        txn->StagePaxSegmentOp(MakeRegisterOp(1, 10, 50, p_keep1)).ok());
    ASSERT_TRUE(txn->StagePaxSegmentOp(MakeRegisterOp(2, 11, 99, p_drop)).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    txn->ddl_journal().RecordPaxSegmentOp(MakeRegisterOp(1, 12, 50, p_keep2));
    txn->ddl_journal().RecordDeferredDrop({},
                                          /*dropped_committed_table_id=*/99);

    ASSERT_TRUE(env.txn_mgr->Commit(txn.get()).ok());
    EXPECT_TRUE(fs::exists(p_keep1));
    EXPECT_TRUE(fs::exists(p_keep2));
    EXPECT_FALSE(fs::exists(p_drop));
    ASSERT_EQ(published_ids.size(), 2u);
    EXPECT_EQ(published_ids[0], 10u);
    EXPECT_EQ(published_ids[1], 12u);
  }

  // 2. Path 3 (Chunked large txn): large cf_data payload + PAX op stages PAX
  //    atomically into final chunk and publishes before watermark_->Complete().
  {
    auto txn = env.txn_mgr->Begin();
    for (int i = 0; i < 20; ++i) {
      std::string key = KeyCodec::EncodeTablePrefix(70) + std::to_string(i);
      ASSERT_TRUE(txn->BufferPut(std::move(key), std::string(100, 'x'),
                                 WriteIntent::INSERT)
                      .ok());
    }
    const std::string p_chunk = env.CreateDummyPaxFile("chunked.pax");
    ASSERT_TRUE(
        txn->StagePaxSegmentOp(MakeRegisterOp(3, 20, 71, p_chunk)).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    ASSERT_TRUE(env.txn_mgr->Commit(txn.get()).ok());
    auto v = env.engine->GetSys("pax_k:20");
    ASSERT_TRUE(v.ok());
    EXPECT_TRUE(v.value().has_value());
    EXPECT_EQ(published_ids.back(), 20u);
  }

  // 3. Stage 1 WriteBatch failure must NOT invoke publish callback.
  const size_t before_fail = published_ids.size();
  env.txn_mgr->SetBeforeWriteBatchHookForTest([](size_t) -> Status {
    return Status::Error(SqlState::IO_ERROR, "injected write failure");
  });
  {
    auto txn = env.txn_mgr->Begin();
    const std::string p_fail = env.CreateDummyPaxFile("fail.pax");
    ASSERT_TRUE(txn->StagePaxSegmentOp(MakeRegisterOp(4, 30, 80, p_fail)).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    Status st = env.txn_mgr->Commit(txn.get());
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(published_ids.size(), before_fail);
    env.txn_mgr->Abort(txn.get());
    EXPECT_FALSE(fs::exists(p_fail));
  }
  env.txn_mgr->SetBeforeWriteBatchHookForTest(nullptr);

  // 4. Intra-txn `REGISTER_SEGMENT` + `RETIRE_SEGMENT` without `DROP TABLE`
  //    unlinks the cancelled `.pax` file immediately post-commit; with `DROP
  //    TABLE`, the paired `RETIRE_SEGMENT` is also stripped so the ledger never
  //    receives an orphan retirement.
  {
    auto txn = env.txn_mgr->Begin();
    const std::string p_cancel = env.CreateDummyPaxFile("cancel_reg_ret.pax");
    const std::string p_drop_pair = env.CreateDummyPaxFile("drop_reg_ret.pax");
    ASSERT_TRUE(
        txn->StagePaxSegmentOp(MakeRegisterOp(5, 40, 81, p_cancel)).ok());
    ASSERT_TRUE(
        txn->StagePaxSegmentOp(MakeRegisterOp(6, 41, 82, p_drop_pair)).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    StagedPaxSegmentOp ret_cancel;
    ret_cancel.op = PaxLedgerOpKind::RETIRE_SEGMENT;
    ret_cancel.artifact_id = 5;
    ret_cancel.segment_id = 40;
    ret_cancel.table_id = 81;
    txn->ddl_journal().RecordPaxSegmentOp(ret_cancel);

    StagedPaxSegmentOp ret_drop;
    ret_drop.op = PaxLedgerOpKind::RETIRE_SEGMENT;
    ret_drop.artifact_id = 6;
    ret_drop.segment_id = 41;
    ret_drop.table_id = 82;
    txn->ddl_journal().RecordPaxSegmentOp(ret_drop);
    txn->ddl_journal().RecordDeferredDrop({},
                                          /*dropped_committed_table_id=*/82);

    const size_t before_cancel = published_ids.size();
    ASSERT_TRUE(env.txn_mgr->Commit(txn.get()).ok());
    EXPECT_FALSE(fs::exists(p_cancel));
    EXPECT_FALSE(fs::exists(p_drop_pair));
    // Only the non-dropped pair's ops reached the ledger stage/publish; the
    // dropped-table `REGISTER` + `RETIRE` pair (seg 41) was stripped cleanly.
    for (size_t i = before_cancel; i < published_ids.size(); ++i) {
      EXPECT_NE(published_ids[i], 41u);
    }
  }

  // 5. Stage 2 `SyncWAL()` failure AFTER Stage 1 WAL append MUST preserve the
  //    `.pax` file across `Abort()` / `~Transaction()` so crash recovery can
  //    reconcile safely against any WAL bytes that reached the OS page cache.
  {
    TempTxnEnv sync_env("wal_sync_preserve", GroupCommitConfig{},
                        TxnBufferConfig{}, /*sync_wal=*/true);
    sync_env.txn_mgr->SetPaxLedgerCallbacks(
        [](std::span<const StagedPaxSegmentOp> ops, uint64_t commit_ts,
           StorageWriteBatch* batch) -> Status {
          for (const StagedPaxSegmentOp& op : ops) {
            batch->PutSys("pax_sync:" + std::to_string(op.segment_id),
                          std::to_string(commit_ts));
          }
          return Status::Ok();
        },
        [](std::span<const StagedPaxSegmentOp>, uint64_t) {});
    sync_env.txn_mgr->SetBeforeWalSyncHookForTest([](uint64_t) -> Status {
      return Status::Error(SqlState::IO_ERROR, "injected SyncWAL EIO");
    });

    const std::string p_sync_fail =
        sync_env.CreateDummyPaxFile("sync_wal_fail.pax");
    {
      auto txn = sync_env.txn_mgr->Begin();
      ASSERT_TRUE(
          txn->StagePaxSegmentOp(MakeRegisterOp(7, 50, 90, p_sync_fail)).ok());
      EXPECT_TRUE(txn->has_uncommitted_statement_writes());
      ASSERT_TRUE(txn->CommitStatement().ok());
      EXPECT_FALSE(txn->has_uncommitted_statement_writes());

      Status st = sync_env.txn_mgr->Commit(txn.get());
      EXPECT_FALSE(st.ok());
      sync_env.txn_mgr->Abort(txn.get());
      EXPECT_TRUE(fs::exists(p_sync_fail));
    }
    EXPECT_TRUE(fs::exists(p_sync_fail));
  }
}

TEST(TxnPaxWriteBufferTest, ColdPatchTombstoneIntentFcwAndNetRowDeltaParity) {
  TempTxnEnv env("cold_tombstone_fcw");
  std::unordered_map<uint32_t, int64_t> net_deltas;
  env.txn_mgr->SetPostCommitMutationCallback(
      [&](const std::unordered_map<uint32_t, TableCommitStatsDelta>& muts) {
        for (const auto& [tid, delta] : muts) {
          net_deltas[tid] += delta.net_row_delta;
        }
      });

  const std::string live_row = RowCodec::EncodeLiveRow(
      /*schema_version=*/1, std::vector<Value>{Value::MakeInt4(7)});
  EXPECT_FALSE(RowCodec::IsColdPatchTombstone(live_row));
  EXPECT_TRUE(
      RowCodec::IsColdPatchTombstone(RowCodec::ColdPatchTombstoneView()));

  const std::string k1 = KeyCodec::EncodeTableLogicalKey(
      50, std::vector<Value>{Value::MakeInt4(1)});
  const std::string k2 = KeyCodec::EncodeTableLogicalKey(
      50, std::vector<Value>{Value::MakeInt4(2)});
  const std::string k3 = KeyCodec::EncodeTableLogicalKey(
      50, std::vector<Value>{Value::MakeInt4(3)});

  // 1. Pre-existing cold row deleted via `COLD_DELETE` (`{0x00, 0x00}`) yields
  //    `net_row_delta == -1`, and `GetPendingStatementWriteState` reports
  //    `PendingWriteKind::DELETE`.
  {
    auto txn = env.txn_mgr->Begin();
    ASSERT_TRUE(txn->BufferPut(k1,
                               std::string(RowCodec::ColdPatchTombstoneView()),
                               WriteIntent::COLD_DELETE)
                    .ok());
    auto pending = txn->GetPendingStatementWriteState(k1);
    ASSERT_TRUE(pending.ok());
    EXPECT_EQ(pending.value(), PendingWriteKind::DELETE);
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(env.txn_mgr->Commit(txn.get()).ok());
    EXPECT_EQ(net_deltas[50], -1);
  }

  // 2. Re-`INSERT` on `k1` after committed `{0x00, 0x00}` succeeds cleanly (no
  //    spurious `23505`), and a subsequent duplicate `INSERT` on live `k1`
  //    still fails with `23505`.
  {
    auto txn = env.txn_mgr->Begin();
    ASSERT_TRUE(txn->BufferPut(k1, live_row, WriteIntent::INSERT).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(env.txn_mgr->Commit(txn.get()).ok());
    EXPECT_EQ(net_deltas[50], 0);
  }
  {
    auto dup = env.txn_mgr->Begin();
    ASSERT_TRUE(dup->BufferPut(k1, live_row, WriteIntent::INSERT).ok());
    ASSERT_TRUE(dup->CommitStatement().ok());
    Status st = env.txn_mgr->Commit(dup.get());
    ASSERT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::UNIQUE_VIOLATION);
    env.txn_mgr->Abort(dup.get());
  }

  // 3. Same-txn `COLD_DELETE -> INSERT` on committed live `k1` succeeds without
  //    spurious `23505` (intent demoted to `UPDATE_OR_DELETE`).
  {
    auto txn = env.txn_mgr->Begin();
    ASSERT_TRUE(txn->BufferPut(k1,
                               std::string(RowCodec::ColdPatchTombstoneView()),
                               WriteIntent::COLD_DELETE)
                    .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn->BufferPut(k1, live_row, WriteIntent::INSERT).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(env.txn_mgr->Commit(txn.get()).ok());
  }

  // 4. Same-txn `INSERT -> COLD_DELETE` on `k2` persists `{0x00, 0x00}` with
  //    `COLD_DELETE_NEW` and exact `net_row_delta == 0`.
  const int64_t delta_before_k2 = net_deltas[50];
  {
    auto txn = env.txn_mgr->Begin();
    ASSERT_TRUE(txn->BufferPut(k2, live_row, WriteIntent::INSERT).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn->BufferPut(k2,
                               std::string(RowCodec::ColdPatchTombstoneView()),
                               WriteIntent::COLD_DELETE)
                    .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(env.txn_mgr->Commit(txn.get()).ok());
    EXPECT_EQ(net_deltas[50], delta_before_k2);

    std::string persisted;
    auto r = env.engine->GetAtTimestamp(
        k2, std::numeric_limits<uint64_t>::max(), &persisted);
    ASSERT_TRUE(r.ok() && r.value());
    EXPECT_TRUE(RowCodec::IsColdPatchTombstone(persisted));
  }

  // 5. Same-txn `INSERT -> COLD_DELETE -> INSERT` on `k3` preserves `INSERT`
  //    uniqueness intent and yields `net_row_delta == +1`.
  const int64_t delta_before_k3 = net_deltas[50];
  {
    auto txn = env.txn_mgr->Begin();
    ASSERT_TRUE(txn->BufferPut(k3, live_row, WriteIntent::INSERT).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn->BufferPut(k3,
                               std::string(RowCodec::ColdPatchTombstoneView()),
                               WriteIntent::COLD_DELETE)
                    .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn->BufferPut(k3, live_row, WriteIntent::INSERT).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(env.txn_mgr->Commit(txn.get()).ok());
    EXPECT_EQ(net_deltas[50], delta_before_k3 + 1);
  }
}

TEST(TxnPaxWriteBufferTest,
     TruncateStoragePrefixFilteringAndDirectPaxStatsSeparation) {
  TempTxnEnv env("truncate_pax_prefix_stats");

  std::vector<uint64_t> published_seg_ids;
  env.txn_mgr->SetPaxLedgerCallbacks(
      [](std::span<const StagedPaxSegmentOp> ops, uint64_t commit_ts,
         StorageWriteBatch* batch) -> Status {
        for (const StagedPaxSegmentOp& op : ops) {
          batch->PutSys("pax_trunc:" + std::to_string(op.segment_id),
                        std::to_string(commit_ts));
        }
        return Status::Ok();
      },
      [&](std::span<const StagedPaxSegmentOp> ops, uint64_t) {
        for (const StagedPaxSegmentOp& op : ops) {
          if (op.op == PaxLedgerOpKind::REGISTER_SEGMENT) {
            published_seg_ids.push_back(op.segment_id);
          }
        }
      });

  std::unordered_map<uint32_t, uint64_t> direct_rows_by_tid;
  std::unordered_map<uint32_t, uint64_t> rowstore_mods_by_tid;
  env.txn_mgr->SetPostCommitMutationCallback(
      [&](const std::unordered_map<uint32_t, TableCommitStatsDelta>& muts) {
        for (const auto& [tid, delta] : muts) {
          direct_rows_by_tid[tid] += delta.pax_direct_rows;
          rowstore_mods_by_tid[tid] += delta.total_modifications;
        }
      });

  // 1. Same-txn `INSERT (Direct-to-PAX, sid=100) -> TRUNCATE (drops sid=100,
  //    rotates to sid=101) -> INSERT (Direct-to-PAX, sid=101)` MUST strip
  //    seg 10 (pre-truncate) and preserve seg 11 (post-truncate), counting
  //    ONLY seg 11's `row_count` in `pax_direct_rows` and ZERO in
  //    `total_modifications`!
  const std::string p_pre = env.CreateDummyPaxFile("pre_trunc.pax");
  const std::string p_post = env.CreateDummyPaxFile("post_trunc.pax");
  const std::string p_maint = env.CreateDummyPaxFile("maint_flush.pax");
  {
    auto txn = env.txn_mgr->Begin();

    StagedPaxSegmentOp pre_op = MakeRegisterOp(10, 10, /*table_id=*/100, p_pre);
    pre_op.storage_id = 100;
    pre_op.row_count = 5000;
    ASSERT_TRUE(txn->StagePaxSegmentOp(pre_op).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    // Simulate `TRUNCATE` dropping physical `storage_id = 100`.
    txn->ddl_journal().RecordDroppedTableDataPrefix(/*table_id=*/100);

    StagedPaxSegmentOp post_op =
        MakeRegisterOp(10, 11, /*table_id=*/100, p_post);
    post_op.storage_id = 101;
    post_op.row_count = 7000;
    ASSERT_TRUE(txn->StagePaxSegmentOp(post_op).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    // Maintenance `ddl_journal().RecordPaxSegmentOp` MUST NOT contribute to
    // `pax_direct_rows` (avoids double-counting already-counted rows).
    StagedPaxSegmentOp maint_op =
        MakeRegisterOp(10, 12, /*table_id=*/100, p_maint);
    maint_op.storage_id = 101;
    maint_op.row_count = 9999;
    txn->ddl_journal().RecordPaxSegmentOp(maint_op);

    ASSERT_TRUE(env.txn_mgr->Commit(txn.get()).ok());
  }

  EXPECT_FALSE(fs::exists(p_pre));
  EXPECT_TRUE(fs::exists(p_post));
  EXPECT_TRUE(fs::exists(p_maint));
  ASSERT_EQ(published_seg_ids.size(), 2u);
  EXPECT_EQ(published_seg_ids[0], 11u);
  EXPECT_EQ(published_seg_ids[1], 12u);
  EXPECT_EQ(direct_rows_by_tid[100], 7000u);
  EXPECT_EQ(rowstore_mods_by_tid[100], 0u);
}

}  // namespace
}  // namespace rocksql
