// Unit tests for RockSQL MVCC Transaction Manager & TxnIterator:
//   - Snapshot visibility across concurrent/historical readers (REPEATABLE_READ)
//   - Persistent global_ts_ recovery from cf_meta["meta:last_commit_ts"]
//   - Statement-level write buffering (Halloween Problem immunity & rollback)
//   - Two-way merge ScanPrefix (Read-Your-Own-Writes, delete suppression, tombstones)
//   - First-Committer-Wins (40001) & concurrent duplicate INSERT (23505)

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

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

TEST(TxnM1Test, SnapshotVisibilityAndTimestampRecovery) {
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
    t1->BufferPut(k1, v1, WriteIntent::INSERT);
    t1->CommitStatement();
    ASSERT_TRUE(mgr.Commit(t1.get()).ok());

    auto reader_old = mgr.Begin();  // pinned before v2
    auto t2 = mgr.Begin();
    t2->BufferPut(k1, v2, WriteIntent::UPDATE_OR_DELETE);
    t2->CommitStatement();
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
    auto it = t3->ScanPrefix(KeyCodec::EncodeTablePrefix(1));
    ASSERT_TRUE(it->Valid());
    EXPECT_EQ(it->LogicalKey(), k1);
    EXPECT_EQ(it->Value(), v2);
    it->Next();
    EXPECT_FALSE(it->Valid());
    EXPECT_TRUE(it->status().ok());
    mgr.Abort(t3.get());
  }
  std::filesystem::remove_all(tmp);
}

TEST(TxnM1Test, StatementRollbackPreservesEarlierWritesAndHidesInFlightWrites) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_txn_stmt_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  std::string k1 = MakeRowKey(1, 1);
  std::string k2 = MakeRowKey(1, 2);
  std::string v = MakeRowValue(10);

  auto t = mgr.Begin();
  t->BufferPut(k1, v, WriteIntent::INSERT);
  EXPECT_TRUE(t->HasPendingStatementWrite(k1));
  // In-flight stmt write is invisible to Get() before CommitStatement()
  EXPECT_FALSE(t->Get(k1).value().has_value());
  t->CommitStatement();
  EXPECT_FALSE(t->HasPendingStatementWrite(k1));

  // In-flight stmt write to k2 is invisible to ScanPrefix and discarded on RollbackStatement
  t->BufferPut(k2, v, WriteIntent::INSERT);
  EXPECT_TRUE(t->HasPendingStatementWrite(k2));
  auto it = t->ScanPrefix(KeyCodec::EncodeTablePrefix(1));
  ASSERT_TRUE(it->Valid());
  EXPECT_EQ(it->LogicalKey(), k1);
  it->Next();
  EXPECT_FALSE(it->Valid());
  EXPECT_TRUE(it->status().ok());

  t->RollbackStatement();
  EXPECT_FALSE(t->HasPendingStatementWrite(k2));
  EXPECT_TRUE(t->Get(k1).value().has_value());
  EXPECT_FALSE(t->Get(k2).value().has_value());
  mgr.Abort(t.get());
  std::filesystem::remove_all(tmp);
}

TEST(TxnM1Test, TwoWayMergeReadYourOwnWritesDeletesAndTableIsolation) {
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
    setup->BufferPut(k1, MakeRowValue(10), WriteIntent::INSERT);
    setup->BufferPut(k2, MakeRowValue(20), WriteIntent::INSERT);
    setup->BufferPut(k3, MakeRowValue(30), WriteIntent::INSERT);
    setup->BufferPut(k5, MakeRowValue(50), WriteIntent::INSERT);
    setup->BufferPut(t2_k1, MakeRowValue(999), WriteIntent::INSERT);
    setup->CommitStatement();
    ASSERT_TRUE(mgr.Commit(setup.get()).ok());
  }

  auto t = mgr.Begin();
  t->BufferPut(k2, MakeRowValue(200), WriteIntent::UPDATE_OR_DELETE);
  t->BufferDelete(k3);
  t->BufferPut(k4, MakeRowValue(400), WriteIntent::INSERT);
  t->BufferPut(k6, MakeRowValue(600), WriteIntent::INSERT);
  t->CommitStatement();

  // Delete k6 in a subsequent statement inside the same transaction
  t->BufferDelete(k6);
  t->CommitStatement();

  // Point lookups reflect Read-Your-Own-Writes and delete suppression
  EXPECT_EQ(t->Get(k1).value().value(), MakeRowValue(10));
  EXPECT_EQ(t->Get(k2).value().value(), MakeRowValue(200));
  EXPECT_FALSE(t->Get(k3).value().has_value());
  EXPECT_EQ(t->Get(k4).value().value(), MakeRowValue(400));
  EXPECT_EQ(t->Get(k5).value().value(), MakeRowValue(50));
  EXPECT_FALSE(t->Get(k6).value().has_value());

  // ScanPrefix over table 1 merges RocksDB + txn_write_set_ in order, excluding deletes & table 2
  std::vector<std::pair<std::string, std::string>> scanned;
  auto it = t->ScanPrefix(KeyCodec::EncodeTablePrefix(1));
  while (it->Valid()) {
    scanned.emplace_back(std::string(it->LogicalKey()), std::string(it->Value()));
    it->Next();
  }
  ASSERT_TRUE(it->status().ok());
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

TEST(TxnM1Test, RocksDbTombstoneBlocksFallthroughAndPreservesOlderSnapshot) {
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
    t1->BufferPut(k1, v1, WriteIntent::INSERT);
    t1->BufferPut(k2, v2, WriteIntent::INSERT);
    t1->CommitStatement();
    ASSERT_TRUE(mgr.Commit(t1.get()).ok());
  }

  auto snap_before_delete = mgr.Begin();

  {
    auto t_del = mgr.Begin();
    t_del->BufferDelete(k1);
    t_del->CommitStatement();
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

TEST(TxnM1Test, DeleteThenReinsertAndConflictDetection) {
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
    t1->BufferPut(k2, MakeRowValue(1), WriteIntent::INSERT);
    t1->CommitStatement();
    t2->BufferPut(k2, MakeRowValue(2), WriteIntent::INSERT);
    t2->CommitStatement();

    ASSERT_TRUE(mgr.Commit(t1.get()).ok());
    Status st2 = mgr.Commit(t2.get());
    EXPECT_FALSE(st2.ok());
    EXPECT_EQ(st2.sql_state(), SqlState::UNIQUE_VIOLATION);
    mgr.Abort(t2.get());
  }

  // Delete then re-insert k2 inside the same transaction succeeds
  {
    auto t = mgr.Begin();
    t->BufferDelete(k2);
    t->CommitStatement();
    t->BufferPut(k2, MakeRowValue(3), WriteIntent::INSERT);
    t->CommitStatement();
    ASSERT_TRUE(mgr.Commit(t.get()).ok());

    auto r = mgr.Begin();
    EXPECT_EQ(r->Get(k2).value().value(), MakeRowValue(3));
    mgr.Abort(r.get());
  }

  // Concurrent UPDATE on k2: first wins, second gets SERIALIZATION_FAILURE (40001)
  {
    auto t1 = mgr.Begin();
    auto t2 = mgr.Begin();
    t1->BufferPut(k2, MakeRowValue(10), WriteIntent::UPDATE_OR_DELETE);
    t1->CommitStatement();
    t2->BufferPut(k2, MakeRowValue(20), WriteIntent::UPDATE_OR_DELETE);
    t2->CommitStatement();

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

TEST(TxnM1Test, MultiVersionScanSkipReadCommittedAndActiveRegistryCleanup) {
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
    t->BufferPut(k1, MakeRowValue(10), WriteIntent::INSERT);
    t->BufferPut(k2, MakeRowValue(20), WriteIntent::INSERT);
    t->CommitStatement();
    ASSERT_TRUE(mgr.Commit(t.get()).ok());
  }
  // ts = 2: update k1=11, k2=21 -> pin snapshot here!
  {
    auto t = mgr.Begin();
    t->BufferPut(k1, MakeRowValue(11), WriteIntent::UPDATE_OR_DELETE);
    t->BufferPut(k2, MakeRowValue(21), WriteIntent::UPDATE_OR_DELETE);
    t->CommitStatement();
    ASSERT_TRUE(mgr.Commit(t.get()).ok());
  }
  auto snap_ts2 = mgr.Begin();
  EXPECT_EQ(mgr.ActiveTxnCount(), 1u);
  EXPECT_EQ(mgr.OldestActiveReadTs(), 2u);

  // ts = 3: update k1=12, insert future-only k3=30
  {
    auto t = mgr.Begin();
    t->BufferPut(k1, MakeRowValue(12), WriteIntent::UPDATE_OR_DELETE);
    t->BufferPut(k3, MakeRowValue(30), WriteIntent::INSERT);
    t->CommitStatement();
    ASSERT_TRUE(mgr.Commit(t.get()).ok());
  }

  // snap_ts2 overrides k2 with k2=299 and inserts k4=400 locally; must see
  // k1@ts2=11 (skipping ts3=12 and ts1=10), k2=299 (write_set override),
  // skip future-only k3@ts3, and emit k4=400.
  snap_ts2->BufferPut(k2, MakeRowValue(299), WriteIntent::UPDATE_OR_DELETE);
  snap_ts2->BufferPut(k4, MakeRowValue(400), WriteIntent::INSERT);
  snap_ts2->CommitStatement();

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
  snap_ts2->BufferPut(k3, MakeRowValue(333), WriteIntent::INSERT);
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
      other->BufferPut(k1, MakeRowValue(14), WriteIntent::UPDATE_OR_DELETE);
      other->BufferPut(k4, MakeRowValue(44), WriteIntent::INSERT);
      other->CommitStatement();
      ASSERT_TRUE(mgr.Commit(other.get()).ok());
    }

    // Before BeginStatement(), rc still sees ts=3
    EXPECT_EQ(rc->Get(k1).value().value(), MakeRowValue(12));
    // Buffer an update to k1 using ts=3 snapshot, then advance statement
    rc->BufferPut(k1, MakeRowValue(15), WriteIntent::UPDATE_OR_DELETE);
    rc->CommitStatement();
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
