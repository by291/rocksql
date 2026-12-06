// Unit tests for RockSQL MVCC Transaction Manager & TxnIterator:
//   - Snapshot visibility across concurrent/historical readers (REPEATABLE_READ)
//   - Persistent global_ts_ recovery from cf_meta["meta:last_commit_ts"]
//   - Statement-level write buffering (Halloween Problem immunity & rollback)
//   - Two-way merge ScanPrefix (Read-Your-Own-Writes, delete suppression, tombstones)
//   - First-Committer-Wins (40001) & concurrent duplicate INSERT (23505)

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include <rocksdb/comparator.h>
#include <rocksdb/write_batch.h>

#include "catalog/catalog.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/config.hpp"
#include "common/session_activity.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

std::string MakeRowKey(uint32_t table_id, int32_t pk) {
  return KeyCodec::EncodeTableLogicalKey(
      table_id, std::vector<Value>{Value::MakeInt4(pk)});
}

std::string MakeRowValue(int32_t val) {
  return RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(val)});
}

}  // namespace

TEST(TxnMvccTest, SnapshotVisibilityAndTimestampRecovery) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_txn_m1_test";
  std::filesystem::remove_all(tmp);

  std::string k1 = MakeRowKey(1, 1);
  std::string v1 = MakeRowValue(100);
  std::string v2 = MakeRowValue(200);
  uint64_t ts_before_close = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    EXPECT_EQ(mgr.CurrentTimestamp(), 0u);

    auto t1 = mgr.Begin();
    ASSERT_TRUE(t1->BufferPut(k1, v1, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t1.get()).ok());

    auto reader_old = mgr.Begin();  // pinned before v2
    auto t2 = mgr.Begin();
    ASSERT_TRUE(t2->BufferPut(k1, v2, WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t2->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t2.get()).ok());

    // Old snapshot still sees v1; new snapshot sees v2
    EXPECT_EQ(reader_old->Get(k1).value().value(), v1);
    auto reader_new = mgr.Begin();
    EXPECT_EQ(reader_new->Get(k1).value().value(), v2);
    mgr.Abort(reader_old.get());
    mgr.Abort(reader_new.get());
    ts_before_close = mgr.CurrentTimestamp();
    EXPECT_GE(ts_before_close, 2u);
  }

  // Reopen DB: global_ts_ must resume >= ts_before_close and committed v2 survives
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    EXPECT_GE(mgr.CurrentTimestamp(), ts_before_close);
    auto t3 = mgr.Begin();
    EXPECT_EQ(t3->Get(k1).value().value(), v2);
    {
      auto it = t3->ScanPrefix(KeyCodec::EncodeTablePrefix(1));
      ASSERT_TRUE(it->Valid());
      EXPECT_EQ(it->LogicalKey(), k1);
      EXPECT_EQ(it->Value(), v2);
      it->Next();
      EXPECT_FALSE(it->Valid());
      EXPECT_TRUE(it->status().ok());
    }
    mgr.Abort(t3.get());
  }
  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, StatementRollbackPreservesEarlierWritesAndHidesInFlightWrites) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_txn_stmt_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  std::string k1 = MakeRowKey(1, 1);
  std::string k2 = MakeRowKey(1, 2);
  std::string v = MakeRowValue(10);

  auto t = mgr.Begin();
  ASSERT_TRUE(t->BufferPut(k1, v, WriteIntent::INSERT).ok());
  EXPECT_TRUE(t->HasPendingStatementWrite(k1).value());
  // In-flight stmt write is invisible to Get() before CommitStatement()
  EXPECT_FALSE(t->Get(k1).value().has_value());
  ASSERT_TRUE(t->CommitStatement().ok());
  EXPECT_FALSE(t->HasPendingStatementWrite(k1).value());

  // In-flight stmt write to k2 is invisible to ScanPrefix and discarded on RollbackStatement
  ASSERT_TRUE(t->BufferPut(k2, v, WriteIntent::INSERT).ok());
  EXPECT_TRUE(t->HasPendingStatementWrite(k2).value());
  {
    auto it = t->ScanPrefix(KeyCodec::EncodeTablePrefix(1));
    ASSERT_TRUE(it->Valid());
    EXPECT_EQ(it->LogicalKey(), k1);
    it->Next();
    EXPECT_FALSE(it->Valid());
    EXPECT_TRUE(it->status().ok());
  }

  t->RollbackStatement();
  EXPECT_FALSE(t->HasPendingStatementWrite(k2).value());
  EXPECT_TRUE(t->Get(k1).value().has_value());
  EXPECT_FALSE(t->Get(k2).value().has_value());
  mgr.Abort(t.get());
  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, TwoWayMergeReadYourOwnWritesDeletesAndTableIsolation) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_txn_merge_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  std::string k1 = MakeRowKey(1, 1);  // stays in RocksDB untouched
  std::string k2 = MakeRowKey(1, 2);  // updated in txn_write_set_
  std::string k3 = MakeRowKey(1, 3);  // deleted in txn_write_set_
  std::string k4 = MakeRowKey(1, 4);  // inserted in txn_write_set_
  std::string k5 = MakeRowKey(1, 5);  // stays in RocksDB untouched
  std::string k6 = MakeRowKey(1, 6);  // inserted then deleted in same txn
  std::string t2_k1 = MakeRowKey(2, 1);  // different table

  {
    auto setup = mgr.Begin();
    ASSERT_TRUE(setup->BufferPut(k1, MakeRowValue(10), WriteIntent::INSERT).ok());
    ASSERT_TRUE(setup->BufferPut(k2, MakeRowValue(20), WriteIntent::INSERT).ok());
    ASSERT_TRUE(setup->BufferPut(k3, MakeRowValue(30), WriteIntent::INSERT).ok());
    ASSERT_TRUE(setup->BufferPut(k5, MakeRowValue(50), WriteIntent::INSERT).ok());
    ASSERT_TRUE(
        setup->BufferPut(t2_k1, MakeRowValue(999), WriteIntent::INSERT).ok());
    ASSERT_TRUE(setup->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(setup.get()).ok());
  }

  auto t = mgr.Begin();
  ASSERT_TRUE(
      t->BufferPut(k2, MakeRowValue(200), WriteIntent::UPDATE_OR_DELETE).ok());
  ASSERT_TRUE(t->BufferDelete(k3).ok());
  ASSERT_TRUE(t->BufferPut(k4, MakeRowValue(400), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t->BufferPut(k6, MakeRowValue(600), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t->CommitStatement().ok());

  // Delete k6 in a subsequent statement inside the same transaction
  ASSERT_TRUE(t->BufferDelete(k6).ok());
  ASSERT_TRUE(t->CommitStatement().ok());

  // Point lookups reflect Read-Your-Own-Writes and delete suppression
  EXPECT_EQ(t->Get(k1).value().value(), MakeRowValue(10));
  EXPECT_EQ(t->Get(k2).value().value(), MakeRowValue(200));
  EXPECT_FALSE(t->Get(k3).value().has_value());
  EXPECT_EQ(t->Get(k4).value().value(), MakeRowValue(400));
  EXPECT_EQ(t->Get(k5).value().value(), MakeRowValue(50));
  EXPECT_FALSE(t->Get(k6).value().has_value());

  // ScanPrefix over table 1 merges RocksDB + txn_write_set_ in order, excluding deletes & table 2
  std::vector<std::pair<std::string, std::string>> scanned;
  {
    auto it = t->ScanPrefix(KeyCodec::EncodeTablePrefix(1));
    while (it->Valid()) {
      scanned.emplace_back(std::string(it->LogicalKey()),
                           std::string(it->Value()));
      it->Next();
    }
    ASSERT_TRUE(it->status().ok());
  }
  ASSERT_EQ(scanned.size(), 4u);
  EXPECT_EQ(scanned[0], (std::pair{k1, MakeRowValue(10)}));
  EXPECT_EQ(scanned[1], (std::pair{k2, MakeRowValue(200)}));
  EXPECT_EQ(scanned[2], (std::pair{k4, MakeRowValue(400)}));
  EXPECT_EQ(scanned[3], (std::pair{k5, MakeRowValue(50)}));

  ASSERT_TRUE(mgr.Commit(t.get()).ok());

  // Fresh transaction reads the same committed view directly from RocksDB
  auto verify = mgr.Begin();
  EXPECT_FALSE(verify->Get(k3).value().has_value());
  EXPECT_FALSE(verify->Get(k6).value().has_value());
  EXPECT_EQ(verify->Get(k2).value().value(), MakeRowValue(200));
  EXPECT_EQ(verify->Get(t2_k1).value().value(), MakeRowValue(999));
  mgr.Abort(verify.get());
  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, RocksDbTombstoneBlocksFallthroughAndPreservesOlderSnapshot) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_txn_tombstone_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  std::string k1 = MakeRowKey(1, 1);
  std::string k2 = MakeRowKey(1, 2);
  std::string v1 = MakeRowValue(111);
  std::string v2 = MakeRowValue(222);

  {
    auto t1 = mgr.Begin();
    ASSERT_TRUE(t1->BufferPut(k1, v1, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t1->BufferPut(k2, v2, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t1.get()).ok());
  }

  auto snap_before_delete = mgr.Begin();

  {
    auto t_del = mgr.Begin();
    ASSERT_TRUE(t_del->BufferDelete(k1).ok());
    ASSERT_TRUE(t_del->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t_del.get()).ok());
  }

  // Older snapshot still sees k1 and k2
  EXPECT_EQ(snap_before_delete->Get(k1).value().value(), v1);
  {
    auto it = snap_before_delete->ScanPrefix(KeyCodec::EncodeTablePrefix(1));
    ASSERT_TRUE(it->Valid());
    EXPECT_EQ(it->LogicalKey(), k1);
    EXPECT_EQ(it->Value(), v1);
    it->Next();
    ASSERT_TRUE(it->Valid());
    EXPECT_EQ(it->LogicalKey(), k2);
    it->Next();
    EXPECT_FALSE(it->Valid());
  }
  mgr.Abort(snap_before_delete.get());

  // Newer snapshot sees k1 deleted (tombstone must not fall through to v1) and sees k2
  auto snap_after_delete = mgr.Begin();
  EXPECT_FALSE(snap_after_delete->Get(k1).value().has_value());
  {
    auto it = snap_after_delete->ScanPrefix(KeyCodec::EncodeTablePrefix(1));
    ASSERT_TRUE(it->Valid());
    EXPECT_EQ(it->LogicalKey(), k2);
    EXPECT_EQ(it->Value(), v2);
    it->Next();
    EXPECT_FALSE(it->Valid());
  }
  mgr.Abort(snap_after_delete.get());
  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, DeleteThenReinsertAndConflictDetection) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_txn_conflict_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  std::string k1 = MakeRowKey(1, 1);
  std::string k2 = MakeRowKey(1, 2);

  // Concurrent INSERT on k2: first wins, second gets UNIQUE_VIOLATION (23505)
  {
    auto t1 = mgr.Begin();
    auto t2 = mgr.Begin();
    ASSERT_TRUE(t1->BufferPut(k2, MakeRowValue(1), WriteIntent::INSERT).ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(t2->BufferPut(k2, MakeRowValue(2), WriteIntent::INSERT).ok());
    ASSERT_TRUE(t2->CommitStatement().ok());

    ASSERT_TRUE(mgr.Commit(t1.get()).ok());
    Status st2 = mgr.Commit(t2.get());
    EXPECT_FALSE(st2.ok());
    EXPECT_EQ(st2.sql_state(), SqlState::UNIQUE_VIOLATION);
    mgr.Abort(t2.get());
  }

  // Delete then re-insert k2 inside the same transaction succeeds
  {
    auto t = mgr.Begin();
    ASSERT_TRUE(t->BufferDelete(k2).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(t->BufferPut(k2, MakeRowValue(3), WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t.get()).ok());

    auto r = mgr.Begin();
    EXPECT_EQ(r->Get(k2).value().value(), MakeRowValue(3));
    mgr.Abort(r.get());
  }

  // Concurrent UPDATE on k2: first wins, second gets SERIALIZATION_FAILURE (40001)
  {
    auto t1 = mgr.Begin();
    auto t2 = mgr.Begin();
    ASSERT_TRUE(
        t1->BufferPut(k2, MakeRowValue(10), WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(
        t2->BufferPut(k2, MakeRowValue(20), WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t2->CommitStatement().ok());

    ASSERT_TRUE(mgr.Commit(t1.get()).ok());
    Status st2 = mgr.Commit(t2.get());
    EXPECT_FALSE(st2.ok());
    EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
    mgr.Abort(t2.get());
  }

  // Read-only commit does not advance global_ts_
  uint64_t ts_before = mgr.CurrentTimestamp();
  {
    auto ro = mgr.Begin();
    EXPECT_FALSE(ro->Get(k1).value().has_value());
    EXPECT_EQ(ro->Get(k2).value().value(), MakeRowValue(10));
    ASSERT_TRUE(mgr.Commit(ro.get()).ok());
  }
  EXPECT_EQ(mgr.CurrentTimestamp(), ts_before);

  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, MultiVersionScanSkipReadCommittedAndActiveRegistryCleanup) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_txn_multiver_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  std::string k1 = MakeRowKey(1, 1);
  std::string k2 = MakeRowKey(1, 2);
  std::string k3 = MakeRowKey(1, 3);
  std::string k4 = MakeRowKey(1, 4);

  // ts = 1: insert k1=10, k2=20
  {
    auto t = mgr.Begin();
    ASSERT_TRUE(t->BufferPut(k1, MakeRowValue(10), WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->BufferPut(k2, MakeRowValue(20), WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t.get()).ok());
  }
  // ts = 2: update k1=11, k2=21 -> pin snapshot here!
  {
    auto t = mgr.Begin();
    ASSERT_TRUE(
        t->BufferPut(k1, MakeRowValue(11), WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(
        t->BufferPut(k2, MakeRowValue(21), WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t.get()).ok());
  }
  auto snap_ts2 = mgr.Begin();
  EXPECT_EQ(mgr.ActiveTxnCount(), 1u);
  EXPECT_EQ(mgr.OldestActiveReadTs(), 2u);

  // ts = 3: update k1=12, insert future-only k3=30
  {
    auto t = mgr.Begin();
    ASSERT_TRUE(
        t->BufferPut(k1, MakeRowValue(12), WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t->BufferPut(k3, MakeRowValue(30), WriteIntent::INSERT).ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t.get()).ok());
  }

  // snap_ts2 overrides k2 with k2=299 and inserts k4=400 locally; must see
  // k1@ts2=11 (skipping ts3=12 and ts1=10), k2=299 (write_set override),
  // skip future-only k3@ts3, and emit k4=400.
  ASSERT_TRUE(
      snap_ts2->BufferPut(k2, MakeRowValue(299), WriteIntent::UPDATE_OR_DELETE)
          .ok());
  ASSERT_TRUE(
      snap_ts2->BufferPut(k4, MakeRowValue(400), WriteIntent::INSERT).ok());
  ASSERT_TRUE(snap_ts2->CommitStatement().ok());

  {
    std::vector<std::pair<std::string, std::string>> rows;
    auto it = snap_ts2->ScanPrefix(KeyCodec::EncodeTablePrefix(1));
    while (it->Valid()) {
      rows.emplace_back(std::string(it->LogicalKey()), std::string(it->Value()));
      it->Next();
    }
    ASSERT_TRUE(it->status().ok());
    ASSERT_EQ(rows.size(), 3u);
    EXPECT_EQ(rows[0], (std::pair{k1, MakeRowValue(11)}));
    EXPECT_EQ(rows[1], (std::pair{k2, MakeRowValue(299)}));
    EXPECT_EQ(rows[2], (std::pair{k4, MakeRowValue(400)}));
  }

  // Uncommitted stmt_write_set_ prevents accidental Commit(); RollbackStatement() clears it
  ASSERT_TRUE(
      snap_ts2->BufferPut(k3, MakeRowValue(333), WriteIntent::INSERT).ok());
  Status bad_commit = mgr.Commit(snap_ts2.get());
  EXPECT_FALSE(bad_commit.ok());
  EXPECT_EQ(bad_commit.sql_state(), SqlState::INTERNAL_ERROR);
  snap_ts2->RollbackStatement();
  mgr.Abort(snap_ts2.get());
  EXPECT_EQ(mgr.ActiveTxnCount(), 0u);

  // READ_COMMITTED refreshes read_ts on BeginStatement() and still catches lost updates
  {
    auto rc = mgr.Begin(IsolationLevel::READ_COMMITTED);
    EXPECT_EQ(rc->Get(k1).value().value(), MakeRowValue(12));

    // Concurrent commit ts=4 updates k1=14 and k4=44
    {
      auto other = mgr.Begin();
      ASSERT_TRUE(
          other->BufferPut(k1, MakeRowValue(14), WriteIntent::UPDATE_OR_DELETE)
              .ok());
      ASSERT_TRUE(
          other->BufferPut(k4, MakeRowValue(44), WriteIntent::INSERT).ok());
      ASSERT_TRUE(other->CommitStatement().ok());
      ASSERT_TRUE(mgr.Commit(other.get()).ok());
    }

    // Before BeginStatement(), rc still sees ts=3
    EXPECT_EQ(rc->Get(k1).value().value(), MakeRowValue(12));
    // Buffer an update to k1 using ts=3 snapshot, then advance statement
    ASSERT_TRUE(
        rc->BufferPut(k1, MakeRowValue(15), WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(rc->CommitStatement().ok());
    mgr.BeginStatement(rc.get());
    // Now rc sees k4=44 committed at ts=4, while keeping own write k1=15
    EXPECT_EQ(rc->Get(k4).value().value(), MakeRowValue(44));
    EXPECT_EQ(rc->Get(k1).value().value(), MakeRowValue(15));

    // Committing rc detects k1 conflict against ts=3 snapshot -> 40001
    Status rc_commit = mgr.Commit(rc.get());
    EXPECT_FALSE(rc_commit.ok());
    EXPECT_EQ(rc_commit.sql_state(), SqlState::SERIALIZATION_FAILURE);
  }

  // RAII destruction of an uncommitted Transaction unregisters it cleanly
  {
    auto dropped = mgr.Begin();
    EXPECT_EQ(mgr.ActiveTxnCount(), 1u);
  }
  EXPECT_EQ(mgr.ActiveTxnCount(), 0u);

  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, ReadOnlyTxnFastPathAndWriteGuard) {
  auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_txn_readonly_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  const std::string k1 = MakeRowKey(1, 1);
  const std::string v1 = MakeRowValue(10);
  const std::string v2 = MakeRowValue(20);

  // Seed k1 = v1 at ts = 1.
  {
    auto init = mgr.Begin();
    ASSERT_TRUE(init->BufferPut(k1, v1, WriteIntent::INSERT).ok());
    ASSERT_TRUE(init->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(init.get()).ok());
  }
  const uint64_t ts_after_seed = mgr.CurrentTimestamp();
  EXPECT_EQ(ts_after_seed, 1u);

  // 1. Explicit READ_ONLY transaction supports Get, ScanPrefix, and fast-path Commit.
  {
    auto ro = mgr.Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY);
    EXPECT_EQ(ro->access_mode(), AccessMode::READ_ONLY);
    EXPECT_TRUE(ro->is_read_only());
    EXPECT_EQ(ro->characteristics(),
              (TxnCharacteristics{IsolationLevel::REPEATABLE_READ,
                                  AccessMode::READ_ONLY}));
    EXPECT_EQ(ro->write_count(), 0u);
    EXPECT_FALSE(ro->query_executed());

    EXPECT_EQ(ro->Get(k1).value().value(), v1);
    {
      auto it = ro->ScanPrefix(KeyCodec::EncodeTablePrefix(1));
      ASSERT_TRUE(it->Valid());
      EXPECT_EQ(it->LogicalKey(), k1);
      EXPECT_EQ(it->Value(), v1);
      it->Next();
      EXPECT_FALSE(it->Valid());
      EXPECT_TRUE(it->status().ok());
    }

    ASSERT_TRUE(mgr.Commit(ro.get()).ok());
    EXPECT_EQ(ro->state(), Transaction::State::COMMITTED);
    EXPECT_EQ(mgr.CurrentTimestamp(), ts_after_seed);
    EXPECT_EQ(mgr.ActiveTxnCount(), 0u);
  }

  // 2. SetTransactionCharacteristics toggles mode/isolation before query_executed_,
  // refreshes read_ts_ when iso is supplied, and rejects changes (25001) after
  // MarkQueryExecuted() or while savepoints are active.
  {
    auto txn =
        mgr.Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE);
    EXPECT_EQ(txn->read_ts(), ts_after_seed);

    // Concurrent commit advances global_ts_ to 2 while `txn` sits idle.
    {
      auto writer = mgr.Begin();
      ASSERT_TRUE(
          writer->BufferPut(k1, v2, WriteIntent::UPDATE_OR_DELETE).ok());
      ASSERT_TRUE(writer->CommitStatement().ok());
      ASSERT_TRUE(mgr.Commit(writer.get()).ok());
    }
    const uint64_t ts_after_concurrent = mgr.CurrentTimestamp();
    EXPECT_GT(ts_after_concurrent, ts_after_seed);

    // Changing only AccessMode (iso = nullopt) must NOT refresh read_ts_.
    ASSERT_TRUE(
        mgr.SetTransactionCharacteristics(txn.get(), std::nullopt,
                                          AccessMode::READ_ONLY)
            .ok());
    EXPECT_TRUE(txn->is_read_only());
    EXPECT_EQ(txn->isolation_level(), IsolationLevel::REPEATABLE_READ);
    EXPECT_EQ(txn->read_ts(), ts_after_seed);
    EXPECT_EQ(txn->Get(k1).value().value(), v1);

    // Providing iso refreshes read_ts_ and registry watermark under registry_->mu.
    ASSERT_TRUE(
        mgr.SetTransactionCharacteristics(txn.get(),
                                          IsolationLevel::READ_COMMITTED,
                                          AccessMode::READ_WRITE)
            .ok());
    EXPECT_FALSE(txn->is_read_only());
    EXPECT_EQ(txn->isolation_level(), IsolationLevel::READ_COMMITTED);
    EXPECT_EQ(txn->read_ts(), ts_after_concurrent);
    EXPECT_EQ(mgr.OldestActiveReadTs(), ts_after_concurrent);
    EXPECT_EQ(txn->Get(k1).value().value(), v2);

    // Active savepoint blocks SetTransactionCharacteristics with SQLSTATE 25001.
    txn->Savepoint("sp1");
    EXPECT_EQ(txn->savepoint_depth(), 1u);
    Status sp_guard = mgr.SetTransactionCharacteristics(
        txn.get(), IsolationLevel::REPEATABLE_READ, std::nullopt);
    EXPECT_FALSE(sp_guard.ok());
    EXPECT_EQ(sp_guard.sql_state(), SqlState::ACTIVE_SQL_TRANSACTION);
    EXPECT_EQ(txn->characteristics(),
              (TxnCharacteristics{IsolationLevel::READ_COMMITTED,
                                  AccessMode::READ_WRITE}));

    // Releasing the savepoint re-enables SetTransactionCharacteristics prior to
    // MarkQueryExecuted().
    ASSERT_TRUE(txn->ReleaseSavepoint("sp1").ok());
    EXPECT_EQ(txn->savepoint_depth(), 0u);
    ASSERT_TRUE(
        mgr.SetTransactionCharacteristics(txn.get(), std::nullopt,
                                          AccessMode::READ_ONLY)
            .ok());
    EXPECT_TRUE(txn->is_read_only());

    // MarkQueryExecuted() locks characteristics with SQLSTATE 25001.
    txn->MarkQueryExecuted();
    EXPECT_TRUE(txn->query_executed());
    Status query_guard = mgr.SetTransactionCharacteristics(
        txn.get(), IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE);
    EXPECT_FALSE(query_guard.ok());
    EXPECT_EQ(query_guard.sql_state(), SqlState::ACTIVE_SQL_TRANSACTION);
    EXPECT_EQ(txn->characteristics(),
              (TxnCharacteristics{IsolationLevel::READ_COMMITTED,
                                  AccessMode::READ_ONLY}));

    ASSERT_TRUE(mgr.Commit(txn.get()).ok());
  }

  // 3. Defense-in-depth: Commit rejects a READ_ONLY transaction carrying buffered
  // writes with SQLSTATE 25006.
  {
    auto txn =
        mgr.Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE);
    ASSERT_TRUE(
        txn->BufferPut(MakeRowKey(1, 2), MakeRowValue(99), WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    EXPECT_EQ(txn->write_count(), 1u);

    ASSERT_TRUE(
        mgr.SetTransactionCharacteristics(txn.get(), std::nullopt,
                                          AccessMode::READ_ONLY)
            .ok());
    const uint64_t ts_before_bad_commit = mgr.CurrentTimestamp();
    Status st = mgr.Commit(txn.get());
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::READ_ONLY_SQL_TRANSACTION);
    EXPECT_EQ(mgr.CurrentTimestamp(), ts_before_bad_commit);
    mgr.Abort(txn.get());
  }

  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, SavepointCommitAndReadCommittedGcWatermark) {
  auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_txn_savepoint_gc_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  const std::string k0 = MakeRowKey(1, 1);
  const std::string k1 = MakeRowKey(1, 2);
  const std::string v0_init = MakeRowValue(10);
  const std::string v1_init = MakeRowValue(20);
  const std::string v1_t1 = MakeRowValue(21);
  const std::string v1_t2 = MakeRowValue(22);

  // Seed k0 and k1 so initial_ts == 1.
  {
    auto setup = mgr.Begin();
    ASSERT_TRUE(setup->BufferPut(k0, v0_init, WriteIntent::INSERT).ok());
    ASSERT_TRUE(setup->BufferPut(k1, v1_init, WriteIntent::INSERT).ok());
    ASSERT_TRUE(setup->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(setup.get()).ok());
  }
  const uint64_t initial_ts = mgr.CurrentTimestamp();

  // Part 1: Rolling back a savepoint unpins READ COMMITTED GC watermark and
  // avoids spurious 40001 on the rolled-back key.
  {
    auto t1 = mgr.Begin(IsolationLevel::READ_COMMITTED);
    EXPECT_EQ(mgr.OldestActiveReadTs(), initial_ts);

    // Missing savepoint returns 3B001 without altering state.
    EXPECT_EQ(t1->RollbackToSavepoint("missing").sql_state(),
              SqlState::INVALID_SAVEPOINT_SPECIFICATION);
    EXPECT_EQ(t1->ReleaseSavepoint("missing").sql_state(),
              SqlState::INVALID_SAVEPOINT_SPECIFICATION);

    t1->Savepoint("s1");
    EXPECT_EQ(t1->savepoint_depth(), 1u);
    EXPECT_EQ(t1->FindSavepointIndex("s1"), 0u);

    ASSERT_TRUE(
        t1->BufferPut(k1, v1_t1, WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    EXPECT_EQ(t1->write_count(), 1u);

    mgr.BeginStatement(t1.get());
    EXPECT_EQ(mgr.OldestActiveReadTs(), initial_ts);

    // Concurrent t2 commits k1 advancing global_ts_.
    {
      auto t2 = mgr.Begin();
      ASSERT_TRUE(
          t2->BufferPut(k1, v1_t2, WriteIntent::UPDATE_OR_DELETE).ok());
      ASSERT_TRUE(t2->CommitStatement().ok());
      ASSERT_TRUE(mgr.Commit(t2.get()).ok());
    }
    EXPECT_GT(mgr.CurrentTimestamp(), initial_ts);

    // Next statement before rollback refreshes read_ts_ while GC watermark stays
    // pinned at `initial_ts` due to the post-savepoint write on k1.
    mgr.BeginStatement(t1.get());
    EXPECT_EQ(mgr.OldestActiveReadTs(), initial_ts);

    // Rolling back to s1 discards k1 write and restores MinWriteConflictTs().
    ASSERT_TRUE(t1->RollbackToSavepoint("s1").ok());
    EXPECT_EQ(t1->write_count(), 0u);
    EXPECT_EQ(t1->savepoint_depth(), 1u);

    mgr.BeginStatement(t1.get());
    EXPECT_EQ(mgr.OldestActiveReadTs(), mgr.CurrentTimestamp());
    EXPECT_EQ(t1->Get(k1).value().value(), v1_t2);

    ASSERT_TRUE(mgr.Commit(t1.get()).ok());

    auto verify = mgr.Begin();
    EXPECT_EQ(verify->Get(k1).value().value(), v1_t2);
    mgr.Abort(verify.get());
  }

  // Part 2: Pre-savepoint write k0 retains its original conflict timestamp and
  // GC watermark even after rolling back a post-savepoint write to k1, so a
  // concurrent update to k0 still raises SQLSTATE 40001.
  {
    auto t1 = mgr.Begin(IsolationLevel::READ_COMMITTED);
    const uint64_t k0_conflict_ts = t1->read_ts();

    ASSERT_TRUE(
        t1->BufferPut(k0, MakeRowValue(101), WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    EXPECT_EQ(t1->write_count(), 1u);

    t1->Savepoint("s1");

    // Concurrent t2 overwrites k0 and advances global_ts_.
    {
      auto t2 = mgr.Begin();
      ASSERT_TRUE(
          t2->BufferPut(k0, MakeRowValue(102), WriteIntent::UPDATE_OR_DELETE)
              .ok());
      ASSERT_TRUE(t2->CommitStatement().ok());
      ASSERT_TRUE(mgr.Commit(t2.get()).ok());
    }

    mgr.BeginStatement(t1.get());
    EXPECT_EQ(mgr.OldestActiveReadTs(), k0_conflict_ts);

    // Post-savepoint write to k1 at the newer statement timestamp.
    ASSERT_TRUE(
        t1->BufferPut(k1, MakeRowValue(201), WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    EXPECT_EQ(t1->write_count(), 2u);

    // Roll back k1 while keeping pre-savepoint k0.
    ASSERT_TRUE(t1->RollbackToSavepoint("s1").ok());
    EXPECT_EQ(t1->write_count(), 1u);

    // GC watermark remains pinned at k0's original snapshot timestamp.
    mgr.BeginStatement(t1.get());
    EXPECT_EQ(mgr.OldestActiveReadTs(), k0_conflict_ts);

    // Two-way merge iterator must reflect k0=101 and NOT rolled-back k1=201.
    std::vector<std::pair<std::string, std::string>> rows;
    {
      auto it = t1->ScanPrefix(KeyCodec::EncodeTablePrefix(1));
      while (it->Valid()) {
        rows.emplace_back(std::string(it->LogicalKey()),
                          std::string(it->Value()));
        it->Next();
      }
      ASSERT_TRUE(it->status().ok());
    }
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(rows[0], (std::pair{k0, MakeRowValue(101)}));
    EXPECT_EQ(rows[1], (std::pair{k1, v1_t2}));

    // Commit detects concurrent update to pre-savepoint k0 -> 40001.
    Status st = mgr.Commit(t1.get());
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::SERIALIZATION_FAILURE);
    mgr.Abort(t1.get());
  }

  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, SerializableWriteSkewRangePhantomDisjointAndPruning) {
  auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_txn_ssi_skew_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  // Verify TxnIterator::FromError produces a safe, invalid error iterator.
  {
    auto err_it = TxnIterator::FromError(
        Status::Error(SqlState::SERIALIZATION_FAILURE, "forced ssi failure"));
    ASSERT_NE(err_it, nullptr);
    EXPECT_FALSE(err_it->Valid());
    EXPECT_EQ(err_it->status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    err_it->Next();
    EXPECT_FALSE(err_it->Valid());
    EXPECT_EQ(err_it->status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  }

  const std::string k1 = MakeRowKey(1, 1);
  const std::string k2 = MakeRowKey(1, 2);
  const std::string k3 = MakeRowKey(1, 3);

  // Seed k1, k2, k3 under REPEATABLE_READ (zero SsiManager overhead).
  {
    auto setup = mgr.Begin();
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);
    ASSERT_TRUE(setup->BufferPut(k1, MakeRowValue(10), WriteIntent::INSERT).ok());
    ASSERT_TRUE(setup->BufferPut(k2, MakeRowValue(20), WriteIntent::INSERT).ok());
    ASSERT_TRUE(setup->BufferPut(k3, MakeRowValue(30), WriteIntent::INSERT).ok());
    ASSERT_TRUE(setup->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(setup.get()).ok());
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);
  }

  // 1. Disjoint reads + writes in SERIALIZABLE both succeed and prune cleanly.
  {
    auto t1 = mgr.Begin(IsolationLevel::SERIALIZABLE);
    auto t2 = mgr.Begin(IsolationLevel::SERIALIZABLE);
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 2u);

    EXPECT_EQ(t1->Get(k1).value().value(), MakeRowValue(10));
    EXPECT_EQ(t2->Get(k2).value().value(), MakeRowValue(20));
    ASSERT_TRUE(
        t1->BufferPut(k1, MakeRowValue(11), WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(
        t2->BufferPut(k2, MakeRowValue(21), WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t2->CommitStatement().ok());

    ASSERT_TRUE(mgr.Commit(t1.get()).ok());
    ASSERT_TRUE(mgr.Commit(t2.get()).ok());
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);
  }

  // 2. Classic 2-transaction Write Skew -> first commits, second fails 40001.
  {
    auto t1 = mgr.Begin(IsolationLevel::SERIALIZABLE);
    auto t2 = mgr.Begin(IsolationLevel::SERIALIZABLE);

    EXPECT_EQ(t1->Get(k1).value().value(), MakeRowValue(11));
    EXPECT_EQ(t2->Get(k2).value().value(), MakeRowValue(21));

    ASSERT_TRUE(
        t1->BufferPut(k2, MakeRowValue(100), WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(
        t2->BufferPut(k1, MakeRowValue(200), WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t2->CommitStatement().ok());

    ASSERT_TRUE(mgr.Commit(t1.get()).ok());
    // Committed t1 remains tracked while concurrent active t2 exists.
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 2u);

    Status st2 = mgr.Commit(t2.get());
    EXPECT_FALSE(st2.ok());
    EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
    mgr.Abort(t2.get());

    // Once all active SERIALIZABLE transactions end, committed records prune.
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);

    auto verify = mgr.Begin();
    EXPECT_EQ(verify->Get(k1).value().value(), MakeRowValue(11));
    EXPECT_EQ(verify->Get(k2).value().value(), MakeRowValue(100));
    mgr.Abort(verify.get());
  }

  // 3. Range-scan phantom write skew: t1 scans empty range [10, 20), t2
  //    inserts pk=15 and commits, then t1's write on pk=30 fails 40001.
  {
    const std::string r_start = MakeRowKey(1, 10);
    const std::string r_end = MakeRowKey(1, 20);
    const std::string k_phantom = MakeRowKey(1, 15);
    const std::string k_other = MakeRowKey(1, 30);

    auto t1 = mgr.Begin(IsolationLevel::SERIALIZABLE);
    auto t2 = mgr.Begin(IsolationLevel::SERIALIZABLE);

    {
      auto it = t1->ScanRange(r_start, r_end);
      EXPECT_FALSE(it->Valid());
      ASSERT_TRUE(it->status().ok());
    }
    EXPECT_FALSE(t2->Get(k_other).value().has_value());

    ASSERT_TRUE(
        t2->BufferPut(k_phantom, MakeRowValue(150), WriteIntent::INSERT).ok());
    ASSERT_TRUE(t2->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t2.get()).ok());

    ASSERT_TRUE(
        t1->BufferPut(k_other, MakeRowValue(300), WriteIntent::INSERT).ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    Status st1 = mgr.Commit(t1.get());
    EXPECT_EQ(st1.sql_state(), SqlState::SERIALIZATION_FAILURE);
    mgr.Abort(t1.get());
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);
  }

  // 4. Immediate Pattern B failure on Get() and ScanRange() when two committed
  //    peers already form `T_reader --rw--> T2 --rw--> T3`.
  {
    auto t1 = mgr.Begin(IsolationLevel::SERIALIZABLE);
    auto t4 = mgr.Begin(IsolationLevel::SERIALIZABLE);
    auto t2 = mgr.Begin(IsolationLevel::SERIALIZABLE);
    auto t3 = mgr.Begin(IsolationLevel::SERIALIZABLE);

    EXPECT_TRUE(t2->Get(k2).value().has_value());
    EXPECT_TRUE(t3->Get(k3).value().has_value());

    // T3 writes k2 -> T2 --rw--> T3 (T3 commits first).
    ASSERT_TRUE(
        t3->BufferPut(k2, MakeRowValue(222), WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t3->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t3.get()).ok());

    // T2 writes k1 and commits -> T2 now has min_committed_out_ts = T3.commit_ts.
    ASSERT_TRUE(
        t2->BufferPut(k1, MakeRowValue(111), WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t2->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t2.get()).ok());

    // T1 reads k1 -> triggers T1 --rw--> T2 --rw--> T3 immediately in Get().
    auto r1 = t1->Get(k1);
    EXPECT_FALSE(r1.ok());
    EXPECT_EQ(r1.status().sql_state(), SqlState::SERIALIZATION_FAILURE);

    // T4 scans k1's range -> ScanRange propagates 40001 via TxnIterator.
    {
      auto it4 = t4->ScanRange(k1, KeyCodec::PrefixUpperBound(k1));
      EXPECT_FALSE(it4->Valid());
      EXPECT_EQ(it4->status().sql_state(), SqlState::SERIALIZATION_FAILURE);
      it4->Next();
      EXPECT_FALSE(it4->Valid());
    }

    mgr.Abort(t1.get());
    mgr.Abort(t4.get());
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);
  }

  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, SetTransactionCharacteristicsSerializableTransitions) {
  auto tmp = std::filesystem::temp_directory_path() /
             "rocksql_txn_set_chars_ssi_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  const std::string k1 = MakeRowKey(1, 1);
  const std::string v1 = MakeRowValue(10);
  const std::string v2 = MakeRowValue(20);
  const std::string v3 = MakeRowValue(30);

  // Seed k1 = v1 at ts = 1.
  {
    auto init = mgr.Begin();
    ASSERT_TRUE(init->BufferPut(k1, v1, WriteIntent::INSERT).ok());
    ASSERT_TRUE(init->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(init.get()).ok());
  }
  EXPECT_EQ(mgr.CurrentTimestamp(), 1u);

  // 1. Switching REPEATABLE_READ -> SERIALIZABLE refreshes snapshot and
  //    enrolls in SsiManager; switching SERIALIZABLE -> READ_COMMITTED cleans
  //    up SsiManager tracking and refreshes snapshot.
  {
    auto txn = mgr.Begin(IsolationLevel::REPEATABLE_READ,
                         AccessMode::READ_WRITE, /*deferrable=*/false, 501);
    EXPECT_EQ(txn->read_ts(), 1u);
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);

    // Advance global_ts_ to 2.
    {
      auto w = mgr.Begin();
      ASSERT_TRUE(
          w->BufferPut(k1, v2, WriteIntent::UPDATE_OR_DELETE).ok());
      ASSERT_TRUE(w->CommitStatement().ok());
      ASSERT_TRUE(mgr.Commit(w.get()).ok());
    }
    EXPECT_EQ(mgr.CurrentTimestamp(), 2u);

    ASSERT_TRUE(
        mgr.SetTransactionCharacteristics(txn.get(), IsolationLevel::SERIALIZABLE,
                                          AccessMode::READ_ONLY, true)
            .ok());
    EXPECT_EQ(txn->read_ts(), 2u);
    EXPECT_EQ(mgr.OldestActiveReadTs(), 2u);
    EXPECT_TRUE(txn->is_deferrable());
    EXPECT_EQ(txn->characteristics(),
              (TxnCharacteristics{IsolationLevel::SERIALIZABLE,
                                  AccessMode::READ_ONLY, true}));
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 1u);
    EXPECT_EQ(txn->Get(k1).value().value(), v2);

    // Leave SERIALIZABLE before MarkQueryExecuted() -> untracked by SSI.
    auto txn2 = mgr.Begin(IsolationLevel::SERIALIZABLE, AccessMode::READ_WRITE);
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 2u);

    {
      auto w = mgr.Begin();
      ASSERT_TRUE(
          w->BufferPut(k1, v3, WriteIntent::UPDATE_OR_DELETE).ok());
      ASSERT_TRUE(w->CommitStatement().ok());
      ASSERT_TRUE(mgr.Commit(w.get()).ok());
    }
    EXPECT_EQ(mgr.CurrentTimestamp(), 3u);

    ASSERT_TRUE(
        mgr.SetTransactionCharacteristics(
               txn2.get(), IsolationLevel::READ_COMMITTED, std::nullopt)
            .ok());
    EXPECT_EQ(txn2->read_ts(), 3u);
    EXPECT_EQ(txn2->isolation_level(), IsolationLevel::READ_COMMITTED);
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 1u);

    mgr.Abort(txn2.get());
    mgr.Abort(txn.get());
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);
  }

  // 2. Inside SERIALIZABLE, switching READ_ONLY -> READ_WRITE before the
  //    first query refreshes read_ts_ atomically under SsiManager::State::mu ->
  //    ActiveTxnRegistry::mu, whereas toggling deferrable alone does not.
  {
    auto txn = mgr.Begin(IsolationLevel::SERIALIZABLE, AccessMode::READ_ONLY,
                         /*deferrable=*/true, 502);
    const uint64_t initial_ts = txn->read_ts();
    EXPECT_EQ(initial_ts, 3u);

    {
      auto w = mgr.Begin();
      ASSERT_TRUE(
          w->BufferPut(k1, MakeRowValue(40), WriteIntent::UPDATE_OR_DELETE)
              .ok());
      ASSERT_TRUE(w->CommitStatement().ok());
      ASSERT_TRUE(mgr.Commit(w.get()).ok());
    }
    EXPECT_EQ(mgr.CurrentTimestamp(), 4u);

    // Toggling only `deferrable` while staying READ_ONLY preserves read_ts_.
    ASSERT_TRUE(mgr.SetTransactionCharacteristics(txn.get(), std::nullopt,
                                                  std::nullopt, false)
                    .ok());
    EXPECT_FALSE(txn->is_deferrable());
    EXPECT_EQ(txn->read_ts(), 3u);

    // Upgrading READ_ONLY -> READ_WRITE refreshes read_ts_ to 4.
    ASSERT_TRUE(mgr.SetTransactionCharacteristics(
                       txn.get(), std::nullopt, AccessMode::READ_WRITE)
                    .ok());
    EXPECT_FALSE(txn->is_read_only());
    EXPECT_EQ(txn->read_ts(), 4u);
    EXPECT_EQ(mgr.OldestActiveReadTs(), 4u);
    EXPECT_EQ(txn->Get(k1).value().value(), MakeRowValue(40));

    // Writes at updated snapshot commit cleanly without false FCW conflict.
    ASSERT_TRUE(
        txn->BufferPut(k1, MakeRowValue(41), WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(txn.get()).ok());
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);
  }

  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, AcquireSafeSnapshotWaitExemptAndCancel) {
  auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_txn_safe_snap_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  const std::string k1 = MakeRowKey(1, 1);
  const std::string k2 = MakeRowKey(1, 2);
  {
    auto setup = mgr.Begin();
    ASSERT_TRUE(setup->BufferPut(k1, MakeRowValue(10), WriteIntent::INSERT).ok());
    ASSERT_TRUE(setup->BufferPut(k2, MakeRowValue(20), WriteIntent::INSERT).ok());
    ASSERT_TRUE(setup->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(setup.get()).ok());
  }

  // Non-deferrable / non-serializable transactions fast-path without exempting.
  {
    auto rr = mgr.Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY,
                        true);
    ASSERT_TRUE(mgr.AcquireSafeSnapshot(rr.get()).ok());
    EXPECT_FALSE(rr->safe_snapshot_exempt());
    mgr.Abort(rr.get());

    auto ser_nd = mgr.Begin(IsolationLevel::SERIALIZABLE, AccessMode::READ_ONLY,
                            /*deferrable=*/false);
    ASSERT_TRUE(mgr.AcquireSafeSnapshot(ser_nd.get()).ok());
    EXPECT_FALSE(ser_nd->safe_snapshot_exempt());
    mgr.Abort(ser_nd.get());
  }

  auto wait_for_deferrable_waiters = [&](size_t min_waiters) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
      if (mgr.ssi_manager()->DeferrableWaiterCount() >= min_waiters) {
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
  };

  // 1. DEFERRABLE reader waits behind active RW SERIALIZABLE txn until it
  //    commits. Because `rw` has no outgoing rw-conflict, `def`'s initial
  //    snapshot S=1 is already safe; `def` becomes exempt and ignores 40001.
  {
    auto rw = mgr.Begin(IsolationLevel::SERIALIZABLE, AccessMode::READ_WRITE,
                        false, 601);
    EXPECT_EQ(rw->Get(k1).value().value(), MakeRowValue(10));

    auto def = mgr.Begin(IsolationLevel::SERIALIZABLE, AccessMode::READ_ONLY,
                         /*deferrable=*/true, 602);
    SessionActivity def_activity(602);

    std::atomic<bool> acquired{false};
    Status acquire_st = Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread waiter([&]() {
      acquire_st = mgr.AcquireSafeSnapshot(def.get(), &def_activity);
      acquired.store(true, std::memory_order_release);
    });

    // Exact happens-before synchronization: once `DeferrableWaiterCount() >= 1`,
    // `waiter` has pinned `S = 1`, built `wait_set = {rw}`, and slept on `cv`.
    ASSERT_TRUE(wait_for_deferrable_waiters(1));
    EXPECT_FALSE(acquired.load(std::memory_order_acquire));

    ASSERT_TRUE(
        rw->BufferPut(k1, MakeRowValue(11), WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(rw->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(rw.get()).ok());

    waiter.join();
    ASSERT_TRUE(acquire_st.ok()) << acquire_st.message();
    EXPECT_TRUE(def->safe_snapshot_exempt());
    EXPECT_EQ(def->read_ts(), 1u);
    // Exempt reader was removed from SsiManager; committed `rw` also pruned.
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);

    // Exempt reader sees pre-rw snapshot cleanly with zero SIRead locks.
    EXPECT_EQ(def->Get(k1).value().value(), MakeRowValue(10));
    EXPECT_TRUE(mgr.ssi_manager()->Snapshot().empty());
    ASSERT_TRUE(mgr.Commit(def.get()).ok());
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);
  }

  // 2. DEFERRABLE reader retries with a fresh snapshot `S` when a waited-on
  //    RW transaction commits with `min_committed_out_ts <= S`.
  {
    auto t_older = mgr.Begin(IsolationLevel::SERIALIZABLE,
                             AccessMode::READ_WRITE, false, 611);
    auto t_rw = mgr.Begin(IsolationLevel::SERIALIZABLE, AccessMode::READ_WRITE,
                          false, 612);
    EXPECT_EQ(t_rw->Get(k1).value().value(), MakeRowValue(11));

    // t_older writes k1 at ts=3 -> t_rw --rw--> t_older (min_committed_out_ts=3).
    ASSERT_TRUE(
        t_older->BufferPut(k1, MakeRowValue(12), WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t_older->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t_older.get()).ok());
    const uint64_t unsafe_out_ts = mgr.CurrentTimestamp();
    EXPECT_EQ(unsafe_out_ts, 3u);

    auto def = mgr.Begin(IsolationLevel::SERIALIZABLE, AccessMode::READ_ONLY,
                         /*deferrable=*/true, 613);
    EXPECT_EQ(def->read_ts(), unsafe_out_ts);
    SessionActivity def_activity(613);

    std::atomic<bool> acquired{false};
    Status acquire_st = Status::Error(SqlState::INTERNAL_ERROR, "not run");
    std::thread waiter([&]() {
      acquire_st = mgr.AcquireSafeSnapshot(def.get(), &def_activity);
      acquired.store(true, std::memory_order_release);
    });

    ASSERT_TRUE(wait_for_deferrable_waiters(1));
    EXPECT_FALSE(acquired.load(std::memory_order_acquire));

    // t_rw commits at ts=4 with min_committed_out_ts = 3 <= S (3), forcing
    // AcquireSafeSnapshot to reject S=3 and retry at S=4.
    ASSERT_TRUE(
        t_rw->BufferPut(k2, MakeRowValue(22), WriteIntent::UPDATE_OR_DELETE)
            .ok());
    ASSERT_TRUE(t_rw->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t_rw.get()).ok());

    waiter.join();
    ASSERT_TRUE(acquire_st.ok()) << acquire_st.message();
    EXPECT_TRUE(def->safe_snapshot_exempt());
    EXPECT_EQ(def->read_ts(), 4u);
    EXPECT_EQ(def->Get(k2).value().value(), MakeRowValue(22));
    ASSERT_TRUE(mgr.Commit(def.get()).ok());
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);
  }

  // 3. Cancelling a waiting DEFERRABLE reader returns 57014 cleanly.
  {
    auto rw = mgr.Begin(IsolationLevel::SERIALIZABLE, AccessMode::READ_WRITE,
                        false, 603);
    auto def = mgr.Begin(IsolationLevel::SERIALIZABLE, AccessMode::READ_ONLY,
                         /*deferrable=*/true, 604);
    SessionActivity def_activity(604);
    def_activity.BeginStatementExecution(0);

    Status acquire_st = Status::Ok();
    std::thread waiter([&]() {
      acquire_st = mgr.AcquireSafeSnapshot(def.get(), &def_activity);
    });

    ASSERT_TRUE(wait_for_deferrable_waiters(1));
    def_activity.RequestCancel();
    waiter.join();
    def_activity.EndStatementExecution();

    EXPECT_FALSE(acquire_st.ok());
    EXPECT_EQ(acquire_st.sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_FALSE(def->safe_snapshot_exempt());

    mgr.Abort(def.get());
    mgr.Abort(rw.get());
    EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);
  }

  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, PgLocksProjectsSiReadLocksAlongsideRowLocks) {
  auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_txn_pglocks_ssi_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  auto cat = Catalog::Load(eng.get(), false).value();
  cat->SetLockManager(mgr.lock_manager());
  cat->SetSsiManager(mgr.ssi_manager());

  const VirtualTable* pg_locks = LookupVirtualCatalogTable("pg_locks");
  ASSERT_NE(pg_locks, nullptr);
  std::vector<uint32_t> full_proj(pg_locks->columns.size());
  std::iota(full_proj.begin(), full_proj.end(), 0u);

  const std::string k_t1_r1 = MakeRowKey(1, 1);
  const std::string k_t1_r2 = MakeRowKey(1, 2);
  const std::string k_t3_r1 = MakeRowKey(3, 1);

  auto t1 = mgr.Begin(IsolationLevel::SERIALIZABLE, AccessMode::READ_WRITE,
                      false, /*session_pid=*/701);
  auto t2 = mgr.Begin(IsolationLevel::SERIALIZABLE, AccessMode::READ_WRITE,
                      false, /*session_pid=*/702);

  // t1 acquires one EXCLUSIVE row lock + one point SIReadLock + one full-table
  // relation SIReadLock.
  SessionActivity t1_activity(701);
  ASSERT_TRUE(t1->AcquireRowLock(k_t1_r1, /*table_id=*/1, RowLockMode::EXCLUSIVE,
                                 LockWaitPolicy::BLOCK, &t1_activity)
                  .ok());
  ASSERT_TRUE(t1->CommitStatement().ok());
  EXPECT_FALSE(t1->Get(k_t1_r2).value().has_value());
  {
    auto it = t1->ScanPrefix(KeyCodec::EncodeTablePrefix(2));
    EXPECT_FALSE(it->Valid());
    ASSERT_TRUE(it->status().ok());
  }

  EXPECT_DOUBLE_EQ(EstimateVirtualTableRows(pg_locks, cat.get()), 3.0);
  {
    auto rows = MaterializeVirtualTableRows(pg_locks, cat.get(), full_proj);
    ASSERT_EQ(rows.size(), 3u);

    // Row 0: pessimistic ExclusiveLock from LockManager.
    EXPECT_EQ(rows[0][0].GetText(), "tuple");
    EXPECT_EQ(rows[0][1].GetInt8(), 16384);
    EXPECT_EQ(rows[0][2].GetInt8(), PgTableOid(1));
    EXPECT_EQ(rows[0][3].GetInt8(), static_cast<int64_t>(t1->txn_id()));
    EXPECT_EQ(rows[0][4].GetInt4(), 701);
    EXPECT_EQ(rows[0][5].GetText(), "ExclusiveLock");
    EXPECT_TRUE(rows[0][6].GetBool());
    EXPECT_TRUE(rows[0][7].IsNull());

    // Row 1: point SIReadLock ("tuple") on table 1.
    EXPECT_EQ(rows[1][0].GetText(), "tuple");
    EXPECT_EQ(rows[1][1].GetInt8(), 16384);
    EXPECT_EQ(rows[1][2].GetInt8(), PgTableOid(1));
    EXPECT_EQ(rows[1][3].GetInt8(), static_cast<int64_t>(t1->txn_id()));
    EXPECT_EQ(rows[1][4].GetInt4(), 701);
    EXPECT_EQ(rows[1][5].GetText(), "SIReadLock");
    EXPECT_TRUE(rows[1][6].GetBool());
    EXPECT_TRUE(rows[1][7].IsNull());

    // Row 2: full-table ScanPrefix SIReadLock ("relation") on table 2.
    EXPECT_EQ(rows[2][0].GetText(), "relation");
    EXPECT_EQ(rows[2][1].GetInt8(), 16384);
    EXPECT_EQ(rows[2][2].GetInt8(), PgTableOid(2));
    EXPECT_EQ(rows[2][3].GetInt8(), static_cast<int64_t>(t1->txn_id()));
    EXPECT_EQ(rows[2][4].GetInt4(), 701);
    EXPECT_EQ(rows[2][5].GetText(), "SIReadLock");
    EXPECT_TRUE(rows[2][6].GetBool());
    EXPECT_TRUE(rows[2][7].IsNull());
  }

  // Commit t1 while t2 remains active: ExclusiveLock is released, while t1's
  // SIReadLocks stay retained post-commit with pid = NULL.
  ASSERT_TRUE(
      t1->BufferPut(k_t3_r1, MakeRowValue(77), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t1->CommitStatement().ok());
  ASSERT_TRUE(mgr.Commit(t1.get()).ok());

  EXPECT_DOUBLE_EQ(EstimateVirtualTableRows(pg_locks, cat.get()), 2.0);
  {
    auto rows = MaterializeVirtualTableRows(pg_locks, cat.get(), full_proj);
    ASSERT_EQ(rows.size(), 2u);

    EXPECT_EQ(rows[0][0].GetText(), "tuple");
    EXPECT_EQ(rows[0][2].GetInt8(), PgTableOid(1));
    EXPECT_EQ(rows[0][3].GetInt8(), static_cast<int64_t>(t1->txn_id()));
    EXPECT_TRUE(rows[0][4].IsNull());
    EXPECT_EQ(rows[0][5].GetText(), "SIReadLock");
    EXPECT_TRUE(rows[0][6].GetBool());

    EXPECT_EQ(rows[1][0].GetText(), "relation");
    EXPECT_EQ(rows[1][2].GetInt8(), PgTableOid(2));
    EXPECT_EQ(rows[1][3].GetInt8(), static_cast<int64_t>(t1->txn_id()));
    EXPECT_TRUE(rows[1][4].IsNull());
    EXPECT_EQ(rows[1][5].GetText(), "SIReadLock");
    EXPECT_TRUE(rows[1][6].GetBool());
  }

  // Abort t2 -> retained SIReadLocks prune immediately and pg_locks is empty.
  mgr.Abort(t2.get());
  EXPECT_TRUE(
      MaterializeVirtualTableRows(pg_locks, cat.get(), full_proj).empty());
  EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);

  std::filesystem::remove_all(tmp);
}
namespace {

bool WaitUntilQueueSize(const TxnManager& mgr, size_t expected_size) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    if (mgr.PendingCommitQueueSizeForTest() >= expected_size) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  return false;
}

}  // namespace

TEST(TxnMvccTest, GroupCommitCoalescesConcurrentWritesDeterministically) {
  auto tmp = std::filesystem::temp_directory_path() /
             "rocksql_txn_gc_coalesce_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/true);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool batch1_entered = false;
  bool release_batch1 = false;
  std::vector<size_t> hook_batch_sizes;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    hook_batch_sizes.push_back(batch_txn_count);
    if (hook_batch_sizes.size() == 1) {
      batch1_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_batch1; });
    }
    return Status::Ok();
  });

  auto t0 = mgr.Begin();
  ASSERT_TRUE(
      t0->BufferPut(MakeRowKey(1, 0), MakeRowValue(1000), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t0->CommitStatement().ok());

  std::vector<std::unique_ptr<Transaction>> followers;
  for (int i = 1; i <= 4; ++i) {
    auto t = mgr.Begin();
    ASSERT_TRUE(
        t->BufferPut(MakeRowKey(1, i), MakeRowValue(1000 + i), WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(t->CommitStatement().ok());
    followers.push_back(std::move(t));
  }

  Status st0 = Status::Error(SqlState::INTERNAL_ERROR, "not run");
  std::thread th0([&]() { st0 = mgr.Commit(t0.get()); });

  {
    std::unique_lock<std::mutex> lock(hook_mu);
    ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return batch1_entered; }));
  }

  std::vector<Status> follower_statuses(4, Status::Ok());
  std::vector<std::thread> follower_threads;
  for (int i = 0; i < 4; ++i) {
    follower_threads.emplace_back([&, i]() {
      follower_statuses[i] = mgr.Commit(followers[i].get());
    });
  }

  ASSERT_TRUE(WaitUntilQueueSize(mgr, 4));
  EXPECT_EQ(mgr.PendingCommitQueueSizeForTest(), 4u);

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_batch1 = true;
  }
  hook_cv.notify_all();

  th0.join();
  for (auto& th : follower_threads) {
    th.join();
  }

  ASSERT_TRUE(st0.ok()) << st0.message();
  for (int i = 0; i < 4; ++i) {
    ASSERT_TRUE(follower_statuses[i].ok()) << follower_statuses[i].message();
  }

  EXPECT_EQ(hook_batch_sizes, (std::vector<size_t>{1, 4}));
  const CommitPipelineStats stats = mgr.GetCommitPipelineStats();
  EXPECT_GE(stats.coalesced_batches, 1u);
  EXPECT_EQ(stats.max_batch_size, 4u);
  EXPECT_EQ(stats.total_batches, 2u);
  EXPECT_EQ(stats.committed_txns, 5u);
  EXPECT_EQ(stats.failed_batches, 0u);
  EXPECT_EQ(mgr.CurrentTimestamp(), 5u);

  auto reader = mgr.Begin();
  for (int i = 0; i <= 4; ++i) {
    auto row = reader->Get(MakeRowKey(1, i));
    ASSERT_TRUE(row.ok());
    ASSERT_TRUE(row.value().has_value());
    EXPECT_EQ(row.value().value(), MakeRowValue(1000 + i));
  }
  mgr.Abort(reader.get());
  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, GroupCommitIsolatesSameBatchConflicts23505And40001) {
  auto tmp = std::filesystem::temp_directory_path() /
             "rocksql_txn_gc_conflicts_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);

  const std::string k_hold = MakeRowKey(1, 0);
  const std::string k1 = MakeRowKey(1, 1);
  const std::string k4 = MakeRowKey(1, 4);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool hold_entered = false;
  bool release_hold = false;
  std::vector<size_t> hook_batch_sizes;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    hook_batch_sizes.push_back(batch_txn_count);
    if (hook_batch_sizes.size() == 1) {
      hold_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_hold; });
    }
    return Status::Ok();
  });

  auto t_hold = mgr.Begin();
  ASSERT_TRUE(
      t_hold->BufferPut(k_hold, MakeRowValue(0), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t_hold->CommitStatement().ok());

  // T1 inserts k1; T2 inserts duplicate k1 (23505); T3 updates k1 conflicting
  // with T1 in the same batch (40001); T4 inserts disjoint k4.
  auto t1 = mgr.Begin();
  ASSERT_TRUE(t1->BufferPut(k1, MakeRowValue(11), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t1->CommitStatement().ok());

  auto t2 = mgr.Begin();
  ASSERT_TRUE(t2->BufferPut(k1, MakeRowValue(22), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t2->CommitStatement().ok());

  auto t3 = mgr.Begin();
  ASSERT_TRUE(
      t3->BufferPut(k1, MakeRowValue(33), WriteIntent::UPDATE_OR_DELETE).ok());
  ASSERT_TRUE(t3->CommitStatement().ok());

  auto t4 = mgr.Begin();
  ASSERT_TRUE(t4->BufferPut(k4, MakeRowValue(44), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t4->CommitStatement().ok());

  Status st_hold = Status::Ok();
  std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });

  {
    std::unique_lock<std::mutex> lock(hook_mu);
    ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return hold_entered; }));
  }

  Status st1 = Status::Ok();
  Status st2 = Status::Ok();
  Status st3 = Status::Ok();
  Status st4 = Status::Ok();

  std::thread th1([&]() { st1 = mgr.Commit(t1.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 1));
  std::thread th2([&]() { st2 = mgr.Commit(t2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 2));
  std::thread th3([&]() { st3 = mgr.Commit(t3.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 3));
  std::thread th4([&]() { st4 = mgr.Commit(t4.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 4));

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_hold = true;
  }
  hook_cv.notify_all();

  th_hold.join();
  th1.join();
  th2.join();
  th3.join();
  th4.join();

  ASSERT_TRUE(st_hold.ok());
  ASSERT_TRUE(st1.ok()) << st1.message();
  EXPECT_EQ(st2.sql_state(), SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(st3.sql_state(), SqlState::SERIALIZATION_FAILURE);
  ASSERT_TRUE(st4.ok()) << st4.message();

  mgr.Abort(t2.get());
  mgr.Abort(t3.get());

  EXPECT_EQ(hook_batch_sizes, (std::vector<size_t>{1, 2}));
  EXPECT_EQ(mgr.CurrentTimestamp(), 3u);
  const CommitPipelineStats stats = mgr.GetCommitPipelineStats();
  EXPECT_EQ(stats.total_batches, 2u);
  EXPECT_EQ(stats.coalesced_batches, 1u);
  EXPECT_EQ(stats.committed_txns, 3u);

  auto reader = mgr.Begin();
  EXPECT_EQ(reader->Get(k_hold).value().value(), MakeRowValue(0));
  EXPECT_EQ(reader->Get(k1).value().value(), MakeRowValue(11));
  EXPECT_EQ(reader->Get(k4).value().value(), MakeRowValue(44));
  mgr.Abort(reader.get());
  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, GroupCommitSameBatchDeleteThenInsertSucceeds) {
  auto tmp = std::filesystem::temp_directory_path() /
             "rocksql_txn_gc_del_ins_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);

  const std::string k1 = MakeRowKey(1, 1);
  const std::string k_hold = MakeRowKey(1, 99);

  {
    auto setup = mgr.Begin();
    ASSERT_TRUE(
        setup->BufferPut(k1, MakeRowValue(100), WriteIntent::INSERT).ok());
    ASSERT_TRUE(setup->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(setup.get()).ok());
  }
  EXPECT_EQ(mgr.CurrentTimestamp(), 1u);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool hold_entered = false;
  bool release_hold = false;
  std::vector<size_t> hook_batch_sizes;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    hook_batch_sizes.push_back(batch_txn_count);
    if (hook_batch_sizes.size() == 1) {
      hold_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_hold; });
    }
    return Status::Ok();
  });

  auto t_hold = mgr.Begin();
  ASSERT_TRUE(
      t_hold->BufferPut(k_hold, MakeRowValue(999), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t_hold->CommitStatement().ok());

  auto t1 = mgr.Begin();
  ASSERT_TRUE(t1->BufferDelete(k1).ok());
  ASSERT_TRUE(t1->CommitStatement().ok());

  auto t2 = mgr.Begin();
  ASSERT_TRUE(t2->BufferPut(k1, MakeRowValue(200), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t2->CommitStatement().ok());

  Status st_hold = Status::Ok();
  std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });

  {
    std::unique_lock<std::mutex> lock(hook_mu);
    ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return hold_entered; }));
  }

  Status st1 = Status::Ok();
  Status st2 = Status::Ok();
  std::thread th1([&]() { st1 = mgr.Commit(t1.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 1));
  std::thread th2([&]() { st2 = mgr.Commit(t2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 2));

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_hold = true;
  }
  hook_cv.notify_all();

  th_hold.join();
  th1.join();
  th2.join();

  ASSERT_TRUE(st_hold.ok());
  ASSERT_TRUE(st1.ok()) << st1.message();
  ASSERT_TRUE(st2.ok()) << st2.message();
  EXPECT_EQ(hook_batch_sizes, (std::vector<size_t>{1, 2}));
  EXPECT_EQ(mgr.CurrentTimestamp(), 4u);

  auto reader = mgr.Begin();
  EXPECT_EQ(reader->Get(k1).value().value(), MakeRowValue(200));
  auto latest = reader->GetLatestCommittedRow(k1).value();
  EXPECT_TRUE(latest.exists);
  EXPECT_FALSE(latest.is_tombstone);
  EXPECT_EQ(latest.commit_ts, 4u);
  EXPECT_EQ(latest.value, MakeRowValue(200));
  mgr.Abort(reader.get());
  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, GroupCommitAllRejectedBatchSkipsWriteBatchAndHandsOffLeader) {
  auto tmp = std::filesystem::temp_directory_path() /
             "rocksql_txn_gc_all_rejected_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);

  const std::string k1 = MakeRowKey(1, 1);
  const std::string k2 = MakeRowKey(1, 2);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool hold_entered = false;
  bool release_hold = false;
  std::vector<size_t> hook_batch_sizes;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    hook_batch_sizes.push_back(batch_txn_count);
    if (hook_batch_sizes.size() == 1) {
      hold_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_hold; });
    }
    return Status::Ok();
  });

  // Prepare T1 (INSERT k1) and T2 (UPDATE k1) before setup commits k1, then
  // hold setup in Batch 1 so T1 & T2 coalesce into Batch 2 and both fail.
  auto setup = mgr.Begin();
  ASSERT_TRUE(setup->BufferPut(k1, MakeRowValue(10), WriteIntent::INSERT).ok());
  ASSERT_TRUE(setup->CommitStatement().ok());

  auto t1 = mgr.Begin();
  ASSERT_TRUE(t1->BufferPut(k1, MakeRowValue(20), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t1->CommitStatement().ok());

  auto t2 = mgr.Begin();
  ASSERT_TRUE(
      t2->BufferPut(k1, MakeRowValue(30), WriteIntent::UPDATE_OR_DELETE).ok());
  ASSERT_TRUE(t2->CommitStatement().ok());

  Status st_setup = Status::Ok();
  std::thread th_setup([&]() { st_setup = mgr.Commit(setup.get()); });

  {
    std::unique_lock<std::mutex> lock(hook_mu);
    ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return hold_entered; }));
  }

  Status st1 = Status::Ok();
  Status st2 = Status::Ok();
  std::thread th1([&]() { st1 = mgr.Commit(t1.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 1));
  std::thread th2([&]() { st2 = mgr.Commit(t2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 2));

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_hold = true;
  }
  hook_cv.notify_all();

  th_setup.join();
  th1.join();
  th2.join();

  ASSERT_TRUE(st_setup.ok());
  EXPECT_EQ(st1.sql_state(), SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
  mgr.Abort(t1.get());
  mgr.Abort(t2.get());

  // Rejected batch must NOT invoke WriteBatch hook or advance CurrentTimestamp.
  EXPECT_EQ(hook_batch_sizes, (std::vector<size_t>{1}));
  EXPECT_EQ(mgr.CurrentTimestamp(), 1u);
  EXPECT_EQ(mgr.GetCommitPipelineStats().total_batches, 1u);

  // Leadership was cleanly released/handed off so a subsequent commit succeeds.
  auto t3 = mgr.Begin();
  ASSERT_TRUE(t3->BufferPut(k2, MakeRowValue(40), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t3->CommitStatement().ok());
  ASSERT_TRUE(mgr.Commit(t3.get()).ok());
  EXPECT_EQ(hook_batch_sizes, (std::vector<size_t>{1, 1}));
  EXPECT_EQ(mgr.CurrentTimestamp(), 2u);
  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, GroupCommitWriteBatchFailureRewindsWatermarkAndCleansSsi) {
  auto tmp = std::filesystem::temp_directory_path() /
             "rocksql_txn_gc_wb_fail_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);

  const std::string k_seed = MakeRowKey(1, 1);
  const std::string k_hold = MakeRowKey(1, 2);
  const std::string k_s1 = MakeRowKey(1, 3);
  const std::string k_s2 = MakeRowKey(1, 4);
  const std::string k_next = MakeRowKey(1, 5);

  {
    auto seed = mgr.Begin();
    ASSERT_TRUE(
        seed->BufferPut(k_seed, MakeRowValue(10), WriteIntent::INSERT).ok());
    ASSERT_TRUE(seed->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(seed.get()).ok());
  }
  EXPECT_EQ(mgr.CurrentTimestamp(), 1u);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool hold_entered = false;
  bool release_hold = false;
  int hook_calls = 0;
  size_t failed_batch_txn_count = 0;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    ++hook_calls;
    if (hook_calls == 1) {
      hold_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_hold; });
      return Status::Ok();
    }
    if (hook_calls == 2) {
      failed_batch_txn_count = batch_txn_count;
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "injected write_batch failure");
    }
    return Status::Ok();
  });

  auto t_hold = mgr.Begin();
  ASSERT_TRUE(
      t_hold->BufferPut(k_hold, MakeRowValue(20), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t_hold->CommitStatement().ok());

  auto s1 = mgr.Begin(IsolationLevel::SERIALIZABLE);
  EXPECT_EQ(s1->Get(k_seed).value().value(), MakeRowValue(10));
  ASSERT_TRUE(s1->BufferPut(k_s1, MakeRowValue(30), WriteIntent::INSERT).ok());
  ASSERT_TRUE(s1->CommitStatement().ok());

  auto s_rej = mgr.Begin(IsolationLevel::SERIALIZABLE);
  ASSERT_TRUE(
      s_rej->BufferPut(k_seed, MakeRowValue(99), WriteIntent::INSERT).ok());
  ASSERT_TRUE(s_rej->CommitStatement().ok());

  auto s2 = mgr.Begin(IsolationLevel::SERIALIZABLE);
  EXPECT_FALSE(s2->Get(k_s2).value().has_value());
  ASSERT_TRUE(s2->BufferPut(k_s2, MakeRowValue(40), WriteIntent::INSERT).ok());
  ASSERT_TRUE(s2->CommitStatement().ok());

  Status st_hold = Status::Ok();
  std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });

  {
    std::unique_lock<std::mutex> lock(hook_mu);
    ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return hold_entered; }));
  }

  Status st_s1 = Status::Ok();
  Status st_rej = Status::Ok();
  Status st_s2 = Status::Ok();

  std::thread th1([&]() { st_s1 = mgr.Commit(s1.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 1));
  std::thread th_rej([&]() { st_rej = mgr.Commit(s_rej.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 2));
  std::thread th2([&]() { st_s2 = mgr.Commit(s2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 3));

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_hold = true;
  }
  hook_cv.notify_all();

  th_hold.join();
  th1.join();
  th_rej.join();
  th2.join();

  ASSERT_TRUE(st_hold.ok());
  EXPECT_EQ(failed_batch_txn_count, 2u);
  EXPECT_EQ(st_rej.sql_state(), SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(st_s1.sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_EQ(st_s2.sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_EQ(mgr.CurrentTimestamp(), 2u);
  EXPECT_EQ(mgr.GetCommitPipelineStats().failed_batches, 1u);

  mgr.Abort(s1.get());
  mgr.Abort(s_rej.get());
  mgr.Abort(s2.get());
  EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);

  // Reclaimed timestamp (3) is assigned to the next successful commit.
  auto t_next = mgr.Begin(IsolationLevel::SERIALIZABLE);
  ASSERT_TRUE(
      t_next->BufferPut(k_next, MakeRowValue(50), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t_next->CommitStatement().ok());
  ASSERT_TRUE(mgr.Commit(t_next.get()).ok());
  EXPECT_EQ(mgr.CurrentTimestamp(), 3u);
  EXPECT_EQ(mgr.ssi_manager()->TrackedTxnCount(), 0u);

  auto reader = mgr.Begin();
  EXPECT_FALSE(reader->Get(k_s1).value().has_value());
  EXPECT_FALSE(reader->Get(k_s2).value().has_value());
  EXPECT_EQ(reader->Get(k_next).value().value(), MakeRowValue(50));
  mgr.Abort(reader.get());
  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, GroupCommitRespectsMaxBatchSizeMaxBatchBytesAndOversizedSoloTxn) {
  // 1. max_batch_size = 2 splits 5 queued transactions into batches of 2, 2, 1.
  {
    auto tmp = std::filesystem::temp_directory_path() /
               "rocksql_txn_gc_max_size_test";
    std::filesystem::remove_all(tmp);
    auto eng = RocksEngine::Open(tmp.string()).value();
    GroupCommitConfig cfg;
    cfg.delay_us = 0;
    cfg.max_batch_size = 2;
    cfg.max_batch_bytes = 4ULL * 1024ULL * 1024ULL;
    TxnManager mgr(eng.get(), /*sync_wal=*/false, cfg);

    std::mutex hook_mu;
    std::condition_variable hook_cv;
    bool hold_entered = false;
    bool release_hold = false;
    std::vector<size_t> batch_sizes;

    mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
      std::unique_lock<std::mutex> lock(hook_mu);
      batch_sizes.push_back(batch_txn_count);
      if (batch_sizes.size() == 1) {
        hold_entered = true;
        hook_cv.notify_all();
        hook_cv.wait(lock, [&]() { return release_hold; });
      }
      return Status::Ok();
    });

    auto t_hold = mgr.Begin();
    ASSERT_TRUE(
        t_hold->BufferPut(MakeRowKey(1, 0), MakeRowValue(0), WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(t_hold->CommitStatement().ok());

    std::vector<std::unique_ptr<Transaction>> txns;
    for (int i = 1; i <= 5; ++i) {
      auto t = mgr.Begin();
      ASSERT_TRUE(
          t->BufferPut(MakeRowKey(1, i), MakeRowValue(i), WriteIntent::INSERT)
              .ok());
      ASSERT_TRUE(t->CommitStatement().ok());
      txns.push_back(std::move(t));
    }

    Status st_hold = Status::Ok();
    std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });
    {
      std::unique_lock<std::mutex> lock(hook_mu);
      ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                   [&]() { return hold_entered; }));
    }

    std::vector<Status> statuses(5, Status::Ok());
    std::vector<std::thread> threads;
    for (int i = 0; i < 5; ++i) {
      threads.emplace_back(
          [&, i]() { statuses[i] = mgr.Commit(txns[i].get()); });
      ASSERT_TRUE(WaitUntilQueueSize(mgr, static_cast<size_t>(i + 1)));
    }

    {
      std::lock_guard<std::mutex> lock(hook_mu);
      release_hold = true;
    }
    hook_cv.notify_all();

    th_hold.join();
    for (auto& th : threads) {
      th.join();
    }

    ASSERT_TRUE(st_hold.ok());
    for (const Status& st : statuses) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
    EXPECT_EQ(batch_sizes, (std::vector<size_t>{1, 2, 2, 1}));
    EXPECT_EQ(mgr.CurrentTimestamp(), 6u);
    EXPECT_EQ(mgr.GetCommitPipelineStats().max_batch_size, 2u);
    std::filesystem::remove_all(tmp);
  }

  // 2. max_batch_bytes splits batches cleanly AND oversized single txn commits
  // solo without stalling subsequent transactions.
  {
    auto tmp = std::filesystem::temp_directory_path() /
               "rocksql_txn_gc_max_bytes_test";
    std::filesystem::remove_all(tmp);
    auto eng = RocksEngine::Open(tmp.string()).value();

    // Measure exact EstimatedWriteBytes() of a standard single-row transaction.
    size_t normal_bytes = 0;
    {
      TxnWriteBuffer probe_buf;
      ASSERT_TRUE(probe_buf.BufferPut(MakeRowKey(1, 1), MakeRowValue(1),
                                      WriteIntent::INSERT)
                      .ok());
      ASSERT_TRUE(
          probe_buf.CommitStatement(0, IsolationLevel::REPEATABLE_READ).ok());
      normal_bytes = probe_buf.EstimatedWriteBytes();
    }
    ASSERT_GT(normal_bytes, 0u);

    GroupCommitConfig cfg;
    cfg.delay_us = 0;
    cfg.max_batch_size = 64;
    cfg.max_batch_bytes = normal_bytes * 2 + 1;  // Fits 2 normal txns, not 3.
    TxnManager mgr(eng.get(), /*sync_wal=*/false, cfg);

    std::mutex hook_mu;
    std::condition_variable hook_cv;
    bool hold_entered = false;
    bool release_hold = false;
    std::vector<size_t> batch_sizes;

    mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
      std::unique_lock<std::mutex> lock(hook_mu);
      batch_sizes.push_back(batch_txn_count);
      if (batch_sizes.size() == 1) {
        hold_entered = true;
        hook_cv.notify_all();
        hook_cv.wait(lock, [&]() { return release_hold; });
      }
      return Status::Ok();
    });

    auto t_hold = mgr.Begin();
    ASSERT_TRUE(
        t_hold->BufferPut(MakeRowKey(1, 0), MakeRowValue(0), WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(t_hold->CommitStatement().ok());

    // Queue [N1, N2, N3, Oversized, N4, N5]:
    //   - N1 + N2 fit within 2*normal_bytes + 1 (batch of 2).
    //   - N3 cannot coalesce with Oversized (batch of 1).
    //   - Oversized exceeds max_batch_bytes and commits solo (batch of 1).
    //   - N4 + N5 coalesce cleanly after Oversized (batch of 2).
    auto make_normal = [&](int pk) {
      auto t = mgr.Begin();
      EXPECT_TRUE(
          t->BufferPut(MakeRowKey(1, pk), MakeRowValue(pk), WriteIntent::INSERT)
              .ok());
      EXPECT_TRUE(t->CommitStatement().ok());
      return t;
    };
    auto n1 = make_normal(1);
    auto n2 = make_normal(2);
    auto n3 = make_normal(3);

    auto oversized = mgr.Begin();
    const std::string big_text(cfg.max_batch_bytes + 64, 'X');
    ASSERT_TRUE(
        oversized
            ->BufferPut(MakeRowKey(1, 100),
                        RowCodec::EncodeLiveRow(
                            1, std::vector<Value>{Value::MakeText(big_text)}),
                        WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(oversized->CommitStatement().ok());
    ASSERT_GT(oversized->write_count(), 0u);

    auto n4 = make_normal(4);
    auto n5 = make_normal(5);

    Status st_hold = Status::Ok();
    std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });
    {
      std::unique_lock<std::mutex> lock(hook_mu);
      ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                   [&]() { return hold_entered; }));
    }

    std::vector<Transaction*> ordered = {n1.get(), n2.get(), n3.get(),
                                         oversized.get(), n4.get(), n5.get()};
    std::vector<Status> statuses(ordered.size(), Status::Ok());
    std::vector<std::thread> threads;
    for (size_t i = 0; i < ordered.size(); ++i) {
      threads.emplace_back(
          [&, i]() { statuses[i] = mgr.Commit(ordered[i]); });
      ASSERT_TRUE(WaitUntilQueueSize(mgr, i + 1));
    }

    {
      std::lock_guard<std::mutex> lock(hook_mu);
      release_hold = true;
    }
    hook_cv.notify_all();

    th_hold.join();
    for (auto& th : threads) {
      th.join();
    }

    ASSERT_TRUE(st_hold.ok());
    for (const Status& st : statuses) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
    EXPECT_EQ(batch_sizes, (std::vector<size_t>{1, 2, 1, 1, 2}));
    EXPECT_EQ(mgr.CurrentTimestamp(), 7u);
    std::filesystem::remove_all(tmp);
  }
}

TEST(TxnMvccTest, GroupCommitDelayUsAccumulatesConcurrentWriters) {
  auto tmp = std::filesystem::temp_directory_path() /
             "rocksql_txn_gc_delay_us_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();

  GroupCommitConfig cfg;
  cfg.delay_us = 20000;  // 20 ms
  cfg.max_batch_size = 64;
  cfg.max_batch_bytes = 4ULL * 1024ULL * 1024ULL;
  TxnManager mgr(eng.get(), /*sync_wal=*/false, cfg);

  auto t1 = mgr.Begin();
  ASSERT_TRUE(
      t1->BufferPut(MakeRowKey(1, 1), MakeRowValue(11), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t1->CommitStatement().ok());

  auto t2 = mgr.Begin();
  ASSERT_TRUE(
      t2->BufferPut(MakeRowKey(1, 2), MakeRowValue(22), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t2->CommitStatement().ok());

  std::atomic<bool> t1_started{false};
  Status st1 = Status::Ok();
  Status st2 = Status::Ok();

  std::thread th1([&]() {
    t1_started.store(true, std::memory_order_release);
    st1 = mgr.Commit(t1.get());
  });

  while (!t1_started.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(1));

  std::thread th2([&]() { st2 = mgr.Commit(t2.get()); });

  th1.join();
  th2.join();

  ASSERT_TRUE(st1.ok()) << st1.message();
  ASSERT_TRUE(st2.ok()) << st2.message();
  const CommitPipelineStats stats = mgr.GetCommitPipelineStats();
  EXPECT_EQ(stats.total_batches, 1u);
  EXPECT_EQ(stats.coalesced_batches, 1u);
  EXPECT_EQ(stats.committed_txns, 2u);
  EXPECT_EQ(stats.max_batch_size, 2u);
  EXPECT_EQ(mgr.CurrentTimestamp(), 2u);
  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, GroupCommitBarrierInterleavesCommitExternalBatchCleanly) {
  auto tmp = std::filesystem::temp_directory_path() /
             "rocksql_txn_gc_barrier_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);

  const std::string k_hold = MakeRowKey(1, 0);
  const std::string k1 = MakeRowKey(1, 1);
  const std::string k_ext = MakeRowKey(1, 2);
  const std::string k2 = MakeRowKey(1, 3);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool hold_entered = false;
  bool release_hold = false;
  std::vector<size_t> batch_sizes;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    batch_sizes.push_back(batch_txn_count);
    if (batch_sizes.size() == 1) {
      hold_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_hold; });
    }
    return Status::Ok();
  });

  auto t_hold = mgr.Begin();
  ASSERT_TRUE(
      t_hold->BufferPut(k_hold, MakeRowValue(0), WriteIntent::INSERT).ok());
  ASSERT_TRUE(t_hold->CommitStatement().ok());

  auto dml1 = mgr.Begin();
  ASSERT_TRUE(dml1->BufferPut(k1, MakeRowValue(10), WriteIntent::INSERT).ok());
  ASSERT_TRUE(dml1->CommitStatement().ok());

  auto dml2 = mgr.Begin();
  ASSERT_TRUE(dml2->BufferPut(k2, MakeRowValue(30), WriteIntent::INSERT).ok());
  ASSERT_TRUE(dml2->CommitStatement().ok());

  Status st_hold = Status::Ok();
  std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });
  {
    std::unique_lock<std::mutex> lock(hook_mu);
    ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return hold_entered; }));
  }

  Status st1 = Status::Ok();
  Status st_ext = Status::Ok();
  Status st2 = Status::Ok();
  std::thread::id ext_caller_tid{};
  std::thread::id ext_populate_tid{};
  uint64_t ext_commit_ts = 0;

  std::thread th1([&]() { st1 = mgr.Commit(dml1.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 1));

  std::thread th_ext([&]() {
    ext_caller_tid = std::this_thread::get_id();
    st_ext = mgr.CommitExternalBatch(
        [&](uint64_t commit_ts, rocksdb::WriteBatch* batch) -> Status {
          ext_populate_tid = std::this_thread::get_id();
          ext_commit_ts = commit_ts;
          std::string ts_buf;
          rocksdb::EncodeU64Ts(commit_ts, &ts_buf);
          batch->Put(eng->cf_data(), k_ext, rocksdb::Slice(ts_buf),
                     MakeRowValue(20));
          return Status::Ok();
        });
  });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 2));

  std::thread th2([&]() { st2 = mgr.Commit(dml2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 3));

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_hold = true;
  }
  hook_cv.notify_all();

  th_hold.join();
  th1.join();
  th_ext.join();
  th2.join();

  ASSERT_TRUE(st_hold.ok());
  ASSERT_TRUE(st1.ok()) << st1.message();
  ASSERT_TRUE(st_ext.ok()) << st_ext.message();
  ASSERT_TRUE(st2.ok()) << st2.message();

  EXPECT_EQ(ext_populate_tid, ext_caller_tid);
  EXPECT_EQ(ext_commit_ts, 3u);
  EXPECT_EQ(batch_sizes, (std::vector<size_t>{1, 1, 1, 1}));

  const CommitPipelineStats stats = mgr.GetCommitPipelineStats();
  EXPECT_GE(stats.barrier_batches, 1u);
  EXPECT_EQ(stats.total_batches, 4u);
  EXPECT_EQ(stats.committed_txns, 4u);
  EXPECT_EQ(mgr.CurrentTimestamp(), 4u);

  auto reader = mgr.Begin();
  EXPECT_EQ(reader->Get(k_hold).value().value(), MakeRowValue(0));
  EXPECT_EQ(reader->Get(k1).value().value(), MakeRowValue(10));
  EXPECT_EQ(reader->Get(k_ext).value().value(), MakeRowValue(20));
  EXPECT_EQ(reader->Get(k2).value().value(), MakeRowValue(30));
  mgr.Abort(reader.get());
  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, GetLatestCommittedRowBoundedByVisibleTs) {
  auto tmp = std::filesystem::temp_directory_path() /
             "rocksql_txn_latest_row_watermark_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), /*sync_wal=*/false);

  const std::string k1 = MakeRowKey(1, 1);
  const std::string k2 = MakeRowKey(1, 2);
  const std::string k3 = MakeRowKey(1, 3);

  // Write synthetic unpublished MVCC key at ts=10 while CurrentTimestamp() == 0.
  {
    std::string ts10_buf;
    rocksdb::EncodeU64Ts(10, &ts10_buf);
    rocksdb::WriteBatch raw;
    raw.Put(eng->cf_data(), k1, rocksdb::Slice(ts10_buf), MakeRowValue(999));
    ASSERT_TRUE(eng->WriteBatch(&raw, false).ok());
  }
  EXPECT_EQ(mgr.CurrentTimestamp(), 0u);
  {
    auto probe = mgr.Begin();
    auto res = probe->GetLatestCommittedRow(k1);
    ASSERT_TRUE(res.ok());
    EXPECT_FALSE(res.value().exists);
    mgr.Abort(probe.get());
  }

  // Commit k2 at ts=1 via TxnManager, then write synthetic unpublished ts=100
  // versions for k2 (live) and k3 (tombstone) without advancing watermark_.
  {
    auto t1 = mgr.Begin();
    ASSERT_TRUE(t1->BufferPut(k2, MakeRowValue(10), WriteIntent::INSERT).ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t1.get()).ok());
  }
  EXPECT_EQ(mgr.CurrentTimestamp(), 1u);

  {
    std::string ts100_buf;
    rocksdb::EncodeU64Ts(100, &ts100_buf);
    const rocksdb::Slice ts100_slice(ts100_buf);
    rocksdb::WriteBatch raw;
    raw.Put(eng->cf_data(), k2, ts100_slice, MakeRowValue(777));
    raw.Delete(eng->cf_data(), k3, ts100_slice);
    ASSERT_TRUE(eng->WriteBatch(&raw, false).ok());
  }

  {
    auto probe = mgr.Begin();
    auto res2 = probe->GetLatestCommittedRow(k2);
    ASSERT_TRUE(res2.ok());
    EXPECT_TRUE(res2.value().exists);
    EXPECT_FALSE(res2.value().is_tombstone);
    EXPECT_EQ(res2.value().commit_ts, 1u);
    EXPECT_EQ(res2.value().value, MakeRowValue(10));

    auto res3 = probe->GetLatestCommittedRow(k3);
    ASSERT_TRUE(res3.ok());
    EXPECT_FALSE(res3.value().exists);
    mgr.Abort(probe.get());
  }

  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, SpilledTxnCommitsSoloWithoutCoalescingAndUnlinksTempFiles) {
  auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_txn_spilled_solo_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();

  GroupCommitConfig gc_cfg;
  gc_cfg.delay_us = 0;
  gc_cfg.max_batch_size = 64;
  gc_cfg.max_batch_bytes = 4ULL * 1024ULL * 1024ULL;

  TxnBufferConfig buf_cfg;
  buf_cfg.spill_bytes = 2048;
  buf_cfg.max_write_bytes = 10ULL * 1024ULL * 1024ULL;
  buf_cfg.spill_dir = (tmp / "tmp").string();

  TxnManager mgr(eng.get(), /*sync_wal=*/false, gc_cfg, buf_cfg);

  auto count_spill_files = [&]() -> size_t {
    const auto spill_path = tmp / "tmp";
    if (!std::filesystem::exists(spill_path)) {
      return 0;
    }
    size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(spill_path)) {
      if (entry.is_regular_file() &&
          entry.path().filename().string().ends_with(".spill")) {
        ++count;
      }
    }
    return count;
  };

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool hold_entered = false;
  bool release_hold = false;
  std::vector<size_t> batch_sizes;

  mgr.SetBeforeWriteBatchHookForTest([&](size_t batch_txn_count) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    batch_sizes.push_back(batch_txn_count);
    if (batch_sizes.size() == 1) {
      hold_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_hold; });
    }
    return Status::Ok();
  });

  // Hold the commit pipeline on `t_hold` while queuing:
  //   [t_spilled, t_small1, t_small2]
  // Verify `t_spilled` runs solo (batch_size == 1) and does NOT coalesce with
  // `t_small1`/`t_small2`, while `t_small1` & `t_small2` still coalesce (2).
  auto t_hold = mgr.Begin();
  ASSERT_TRUE(
      t_hold->BufferPut(MakeRowKey(1, 0), MakeRowValue(0), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t_hold->CommitStatement().ok());

  auto t_spilled = mgr.Begin();
  const std::string big_row = RowCodec::EncodeLiveRow(
      1, std::vector<Value>{Value::MakeText(std::string(256, 'S'))});
  for (int i = 1; i <= 60; ++i) {
    ASSERT_TRUE(
        t_spilled->BufferPut(MakeRowKey(1, i), big_row, WriteIntent::INSERT)
            .ok());
  }
  ASSERT_TRUE(t_spilled->CommitStatement().ok());
  EXPECT_TRUE(t_spilled->write_buffer_stats().has_spilled);
  EXPECT_GT(t_spilled->write_buffer_stats().spilled_disk_bytes, 0u);
  EXPECT_GT(count_spill_files(), 0u);

  auto t_small1 = mgr.Begin();
  ASSERT_TRUE(
      t_small1->BufferPut(MakeRowKey(1, 1001), MakeRowValue(1001),
                          WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t_small1->CommitStatement().ok());

  auto t_small2 = mgr.Begin();
  ASSERT_TRUE(
      t_small2->BufferPut(MakeRowKey(1, 1002), MakeRowValue(1002),
                          WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t_small2->CommitStatement().ok());

  Status st_hold = Status::Ok();
  std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });
  {
    std::unique_lock<std::mutex> lock(hook_mu);
    ASSERT_TRUE(hook_cv.wait_for(lock, std::chrono::seconds(5),
                                 [&]() { return hold_entered; }));
  }

  Status st_spilled = Status::Ok();
  Status st_small1 = Status::Ok();
  Status st_small2 = Status::Ok();

  std::thread th_spilled([&]() { st_spilled = mgr.Commit(t_spilled.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 1));
  std::thread th_s1([&]() { st_small1 = mgr.Commit(t_small1.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 2));
  std::thread th_s2([&]() { st_small2 = mgr.Commit(t_small2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 3));

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_hold = true;
  }
  hook_cv.notify_all();

  th_hold.join();
  th_spilled.join();
  th_s1.join();
  th_s2.join();

  ASSERT_TRUE(st_hold.ok()) << st_hold.message();
  ASSERT_TRUE(st_spilled.ok()) << st_spilled.message();
  ASSERT_TRUE(st_small1.ok()) << st_small1.message();
  ASSERT_TRUE(st_small2.ok()) << st_small2.message();

  // Immediately after Commit() (BEFORE t_spilled.reset()), temp spill files
  // must already be closed and unlinked.
  EXPECT_EQ(count_spill_files(), 0u);
  EXPECT_EQ(t_spilled->write_buffer_stats().spilled_disk_bytes, 0u);
  EXPECT_FALSE(t_spilled->write_buffer_stats().has_spilled);
  t_spilled.reset();

  // Batches: [1 (t_hold), 1 (t_spilled solo), 2 (t_small1 + t_small2)].
  EXPECT_EQ(batch_sizes, (std::vector<size_t>{1, 1, 2}));
  const CommitPipelineStats stats = mgr.GetCommitPipelineStats();
  EXPECT_EQ(stats.total_batches, 3u);
  EXPECT_EQ(stats.coalesced_batches, 1u);
  EXPECT_EQ(stats.committed_txns, 4u);
  EXPECT_EQ(stats.max_batch_size, 2u);

  auto reader = mgr.Begin();
  for (int i = 1; i <= 60; ++i) {
    auto got = reader->Get(MakeRowKey(1, i));
    ASSERT_TRUE(got.ok());
    ASSERT_TRUE(got.value().has_value());
    EXPECT_EQ(got.value().value(), big_row);
  }
  EXPECT_EQ(reader->Get(MakeRowKey(1, 1001)).value().value(),
            MakeRowValue(1001));
  EXPECT_EQ(reader->Get(MakeRowKey(1, 1002)).value().value(),
            MakeRowValue(1002));
  mgr.Abort(reader.get());

  std::filesystem::remove_all(tmp);
}

TEST(TxnMvccTest, PostSnapshotInsertThenDeleteAndSameBatchTombstoneConflict) {
  auto tmp = std::filesystem::temp_directory_path() /
             "rocksql_txn_post_snap_del_conflict_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  GroupCommitConfig gc_cfg;
  gc_cfg.delay_us = 0;
  gc_cfg.max_batch_size = 64;
  TxnManager mgr(eng.get(), /*sync_wal=*/false, gc_cfg);

  const std::string k_ins_del = MakeRowKey(1, 10);
  const std::string k_batch_del = MakeRowKey(1, 20);

  // Seed k_batch_del at ts=1; k_ins_del does NOT exist yet at ts=1.
  {
    auto seed = mgr.Begin();
    ASSERT_TRUE(
        seed->BufferPut(k_batch_del, MakeRowValue(20), WriteIntent::INSERT).ok());
    ASSERT_TRUE(seed->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(seed.get()).ok());
  }

  // 1. Reader takes snapshot at ts=1 (k_ins_del absent).
  //    Concurrent txn inserts k_ins_del at ts=2, then another deletes it at ts=3.
  //    `GetLatestCommittedRow(k_ins_del)` MUST report `{exists=true,
  //    is_tombstone=true, commit_ts=3}` via `HasPutInTimestampRange`, and an
  //    UPDATE_OR_DELETE from the ts=1 snapshot MUST fail with 40001!
  auto t_snap = mgr.Begin();
  ASSERT_EQ(t_snap->read_ts(), 1u);

  {
    auto t_ins = mgr.Begin();
    ASSERT_TRUE(
        t_ins->BufferPut(k_ins_del, MakeRowValue(100), WriteIntent::INSERT).ok());
    ASSERT_TRUE(t_ins->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t_ins.get()).ok());
  }
  {
    auto t_del = mgr.Begin();
    ASSERT_TRUE(t_del->BufferDelete(k_ins_del).ok());
    ASSERT_TRUE(t_del->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t_del.get()).ok());
  }

  auto latest = t_snap->GetLatestCommittedRow(k_ins_del);
  ASSERT_TRUE(latest.ok()) << latest.status().message();
  EXPECT_TRUE(latest.value().exists);
  EXPECT_TRUE(latest.value().is_tombstone);
  EXPECT_GT(latest.value().commit_ts, t_snap->read_ts());

  ASSERT_TRUE(
      t_snap->BufferPut(k_ins_del, MakeRowValue(999),
                        WriteIntent::UPDATE_OR_DELETE)
          .ok());
  ASSERT_TRUE(t_snap->CommitStatement().ok());
  Status st_snap = mgr.Commit(t_snap.get());
  EXPECT_FALSE(st_snap.ok());
  EXPECT_EQ(st_snap.sql_state(), SqlState::SERIALIZATION_FAILURE);
  mgr.Abort(t_snap.get());

  // 2. Same-batch tombstone 40001: T_del deletes `k_batch_del` while T_upd
  //    updates `k_batch_del` in the EXACT SAME coalesced Group Commit batch.
  //    T_del commits first, and T_upd MUST fail with 40001 via `in_batch_writes`!
  auto t_hold = mgr.Begin();
  ASSERT_TRUE(
      t_hold->BufferPut(MakeRowKey(1, 99), MakeRowValue(99), WriteIntent::INSERT)
          .ok());
  ASSERT_TRUE(t_hold->CommitStatement().ok());

  auto t_del2 = mgr.Begin();
  ASSERT_TRUE(t_del2->BufferDelete(k_batch_del).ok());
  ASSERT_TRUE(t_del2->CommitStatement().ok());

  auto t_upd2 = mgr.Begin();
  ASSERT_TRUE(
      t_upd2->BufferPut(k_batch_del, MakeRowValue(202),
                        WriteIntent::UPDATE_OR_DELETE)
          .ok());
  ASSERT_TRUE(t_upd2->CommitStatement().ok());

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool hold_entered = false;
  bool release_hold = false;
  mgr.SetBeforeWriteBatchHookForTest([&](size_t) -> Status {
    std::unique_lock<std::mutex> lock(hook_mu);
    if (!hold_entered) {
      hold_entered = true;
      hook_cv.notify_all();
      hook_cv.wait(lock, [&]() { return release_hold; });
    }
    return Status::Ok();
  });

  Status st_hold = Status::Ok();
  Status st_del2 = Status::Ok();
  Status st_upd2 = Status::Ok();
  std::thread th_hold([&]() { st_hold = mgr.Commit(t_hold.get()); });
  {
    std::unique_lock<std::mutex> lock(hook_mu);
    hook_cv.wait(lock, [&]() { return hold_entered; });
  }

  std::thread th_del2([&]() { st_del2 = mgr.Commit(t_del2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 1));
  std::thread th_upd2([&]() { st_upd2 = mgr.Commit(t_upd2.get()); });
  ASSERT_TRUE(WaitUntilQueueSize(mgr, 2));

  {
    std::lock_guard<std::mutex> lock(hook_mu);
    release_hold = true;
  }
  hook_cv.notify_all();

  th_hold.join();
  th_del2.join();
  th_upd2.join();

  ASSERT_TRUE(st_hold.ok());
  ASSERT_TRUE(st_del2.ok()) << st_del2.message();
  EXPECT_FALSE(st_upd2.ok());
  EXPECT_EQ(st_upd2.sql_state(), SqlState::SERIALIZATION_FAILURE);
  mgr.Abort(t_upd2.get());

  std::filesystem::remove_all(tmp);
}
