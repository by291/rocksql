// Unit tests for RockSQL TxnWriteBuffer (statement staging, savepoint undo log,
// write-intent preservation, READ COMMITTED conflict-ts/watermark restoration,
// and range iteration) plus transaction/savepoint SQLSTATE codes.

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/status.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn_write_buffer.hpp"

using namespace rocksql;

TEST(TxnWriteBufferTest, SqlStateCodes) {
  EXPECT_EQ(SqlStateCode(SqlState::READ_ONLY_SQL_TRANSACTION), "25006");
  EXPECT_EQ(SqlStateCode(SqlState::NO_ACTIVE_SQL_TRANSACTION), "25P01");
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_SAVEPOINT_SPECIFICATION), "3B001");
}

TEST(TxnWriteBufferTest, StatementBufferingAndIteratorRange) {
  TxnWriteBuffer buf;
  EXPECT_TRUE(buf.Empty());
  EXPECT_EQ(buf.CommittedCount(), 0u);
  EXPECT_FALSE(buf.HasUncommittedStatementWrites());
  EXPECT_EQ(buf.MinWriteConflictTs(), std::numeric_limits<uint64_t>::max());

  // Pending statement writes are visible to duplicate-key checks within the
  // same statement, but stay completely hidden from committed reads/iterators
  // until CommitStatement().
  buf.BufferPut("b", "val_b", WriteIntent::INSERT);
  buf.BufferPut("d", "val_d", WriteIntent::INSERT);
  buf.BufferDelete("c");

  EXPECT_TRUE(buf.HasUncommittedStatementWrites());
  EXPECT_TRUE(buf.HasPendingStatementWrite("b"));
  EXPECT_TRUE(buf.HasPendingStatementWrite("c"));
  EXPECT_FALSE(buf.HasPendingStatementWrite("a"));

  EXPECT_TRUE(buf.Empty());
  EXPECT_EQ(buf.FindCommitted("b"), nullptr);
  EXPECT_EQ(buf.FindCommitted("c"), nullptr);
  EXPECT_FALSE(buf.NewCommittedIterator("", "").Valid());

  // RollbackStatement discards pending writes without touching committed state.
  buf.RollbackStatement();
  EXPECT_FALSE(buf.HasUncommittedStatementWrites());
  EXPECT_FALSE(buf.HasPendingStatementWrite("b"));
  EXPECT_TRUE(buf.Empty());

  // Stage and commit a mix of live puts and a tombstone across keys a..e.
  buf.BufferPut("a", "v_a", WriteIntent::INSERT);
  buf.BufferPut("b", "v_b", WriteIntent::INSERT);
  buf.BufferDelete("c");
  buf.BufferPut("d", "v_d", WriteIntent::UPDATE_OR_DELETE);
  buf.BufferPut("e", "v_e", WriteIntent::INSERT);
  buf.CommitStatement(/*stmt_read_ts=*/1, IsolationLevel::REPEATABLE_READ);

  EXPECT_FALSE(buf.HasUncommittedStatementWrites());
  EXPECT_FALSE(buf.Empty());
  EXPECT_EQ(buf.CommittedCount(), 5u);

  ASSERT_NE(buf.FindCommitted("b"), nullptr);
  EXPECT_EQ(buf.FindCommitted("b")->value, "v_b");
  EXPECT_FALSE(buf.FindCommitted("b")->is_delete);
  ASSERT_NE(buf.FindCommitted("c"), nullptr);
  EXPECT_TRUE(buf.FindCommitted("c")->is_delete);

  // Half-open [start, end) range scan: ["b", "d") yields "b", "c" (tombstone).
  {
    std::vector<std::pair<std::string, bool>> seen;
    for (auto it = buf.NewCommittedIterator("b", "d"); it.Valid(); it.Next()) {
      seen.emplace_back(std::string(it.Key()), it.Entry().is_delete);
    }
    ASSERT_EQ(seen.size(), 2u);
    EXPECT_EQ(seen[0].first, "b");
    EXPECT_FALSE(seen[0].second);
    EXPECT_EQ(seen[1].first, "c");
    EXPECT_TRUE(seen[1].second);
  }

  // Empty end_key denotes an unbounded upper end: ["d", "") yields "d", "e".
  {
    std::vector<std::string> seen;
    for (auto it = buf.NewCommittedIterator("d", ""); it.Valid(); it.Next()) {
      seen.emplace_back(std::string(it.Key()));
    }
    EXPECT_EQ(seen, (std::vector<std::string>{"d", "e"}));
  }

  // Empty or inverted half-open ranges yield zero entries.
  EXPECT_FALSE(buf.NewCommittedIterator("b", "b").Valid());
  EXPECT_FALSE(buf.NewCommittedIterator("d", "b").Valid());
  EXPECT_FALSE(buf.NewCommittedIterator("f", "").Valid());
  EXPECT_FALSE(buf.NewCommittedIterator("a1", "b").Valid());

  // ForEachCommittedWrite supports early termination when callback returns false.
  std::vector<std::string> visited;
  buf.ForEachCommittedWrite([&](std::string_view key, const WriteEntry&) {
    visited.emplace_back(key);
    return key != "c";
  });
  EXPECT_EQ(visited, (std::vector<std::string>{"a", "b", "c"}));
}

TEST(TxnWriteBufferTest, ZeroUndoOverheadWithoutSavepoints) {
  TxnWriteBuffer buf;
  EXPECT_EQ(buf.SavepointDepth(), 0u);
  EXPECT_EQ(buf.UndoLogSize(), 0u);

  buf.BufferPut("k1", "v1", WriteIntent::INSERT);
  buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ);

  buf.BufferPut("k1", "v2", WriteIntent::UPDATE_OR_DELETE);
  buf.BufferPut("k2", "v3", WriteIntent::INSERT);
  buf.CommitStatement(2, IsolationLevel::READ_COMMITTED);

  buf.BufferDelete("k1");
  buf.CommitStatement(3, IsolationLevel::READ_COMMITTED);

  EXPECT_EQ(buf.SavepointDepth(), 0u);
  EXPECT_EQ(buf.UndoLogSize(), 0u);
  EXPECT_EQ(buf.CommittedCount(), 2u);
}

TEST(TxnWriteBufferTest, NestedSavepointsShadowingAndWriteIntent) {
  TxnWriteBuffer buf;

  buf.BufferDelete("k");
  buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ);
  ASSERT_NE(buf.FindCommitted("k"), nullptr);
  EXPECT_TRUE(buf.FindCommitted("k")->is_delete);

  buf.Savepoint("a");
  EXPECT_EQ(buf.SavepointDepth(), 1u);
  EXPECT_EQ(buf.FindSavepointIndex("a"), 0u);

  // DELETE -> INSERT on the same key must downgrade to UPDATE_OR_DELETE so
  // commit-time checking runs MVCC conflict detection instead of tripping 23505.
  buf.BufferPut("k", "v1", WriteIntent::INSERT);
  buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ);
  ASSERT_NE(buf.FindCommitted("k"), nullptr);
  EXPECT_FALSE(buf.FindCommitted("k")->is_delete);
  EXPECT_EQ(buf.FindCommitted("k")->value, "v1");
  EXPECT_EQ(buf.FindCommitted("k")->intent, WriteIntent::UPDATE_OR_DELETE);

  // Shadow outer "a" with an inner savepoint of the same name.
  buf.Savepoint("a");
  EXPECT_EQ(buf.SavepointDepth(), 2u);
  EXPECT_EQ(buf.FindSavepointIndex("a"), 1u);

  buf.BufferPut("k", "v2", WriteIntent::UPDATE_OR_DELETE);
  buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ);
  ASSERT_NE(buf.FindCommitted("k"), nullptr);
  EXPECT_EQ(buf.FindCommitted("k")->value, "v2");

  // Rollback targets the topmost (inner) "a" and leaves it alive on the stack.
  ASSERT_TRUE(buf.RollbackToSavepoint("a").ok());
  ASSERT_NE(buf.FindCommitted("k"), nullptr);
  EXPECT_FALSE(buf.FindCommitted("k")->is_delete);
  EXPECT_EQ(buf.FindCommitted("k")->value, "v1");
  EXPECT_EQ(buf.FindCommitted("k")->intent, WriteIntent::UPDATE_OR_DELETE);
  EXPECT_EQ(buf.SavepointDepth(), 2u);

  // Prove inner "a" remains active for a second rollback.
  buf.BufferPut("k", "v3", WriteIntent::UPDATE_OR_DELETE);
  buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ);
  ASSERT_TRUE(buf.RollbackToSavepoint("a").ok());
  ASSERT_NE(buf.FindCommitted("k"), nullptr);
  EXPECT_EQ(buf.FindCommitted("k")->value, "v1");
  EXPECT_EQ(buf.FindCommitted("k")->intent, WriteIntent::UPDATE_OR_DELETE);
  EXPECT_EQ(buf.SavepointDepth(), 2u);

  // Releasing inner "a" exposes outer "a" without undoing "v1".
  ASSERT_TRUE(buf.ReleaseSavepoint("a").ok());
  EXPECT_EQ(buf.SavepointDepth(), 1u);
  EXPECT_EQ(buf.FindSavepointIndex("a"), 0u);
  EXPECT_GT(buf.UndoLogSize(), 0u);

  // Rolling back to outer "a" restores the pre-"a" deletion tombstone.
  ASSERT_TRUE(buf.RollbackToSavepoint("a").ok());
  ASSERT_NE(buf.FindCommitted("k"), nullptr);
  EXPECT_TRUE(buf.FindCommitted("k")->is_delete);

  // Releasing the outermost savepoint drops depth to 0 and reclaims undo log.
  ASSERT_TRUE(buf.ReleaseSavepoint("a").ok());
  EXPECT_EQ(buf.SavepointDepth(), 0u);
  EXPECT_EQ(buf.UndoLogSize(), 0u);
  EXPECT_EQ(buf.FindSavepointIndex("a"), std::nullopt);
}

TEST(TxnWriteBufferTest, MissingSavepointReturns3B001) {
  TxnWriteBuffer buf;

  Status rb_empty = buf.RollbackToSavepoint("missing");
  EXPECT_FALSE(rb_empty.ok());
  EXPECT_EQ(rb_empty.sql_state(), SqlState::INVALID_SAVEPOINT_SPECIFICATION);

  Status rel_empty = buf.ReleaseSavepoint("missing");
  EXPECT_FALSE(rel_empty.ok());
  EXPECT_EQ(rel_empty.sql_state(), SqlState::INVALID_SAVEPOINT_SPECIFICATION);

  // Existing savepoints and committed writes must remain intact on 3B001.
  buf.Savepoint("outer");
  buf.BufferPut("k", "v", WriteIntent::INSERT);
  buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ);

  Status rb_missing = buf.RollbackToSavepoint("missing");
  EXPECT_FALSE(rb_missing.ok());
  EXPECT_EQ(rb_missing.sql_state(), SqlState::INVALID_SAVEPOINT_SPECIFICATION);

  Status rel_missing = buf.ReleaseSavepoint("missing");
  EXPECT_FALSE(rel_missing.ok());
  EXPECT_EQ(rel_missing.sql_state(), SqlState::INVALID_SAVEPOINT_SPECIFICATION);

  EXPECT_EQ(buf.SavepointDepth(), 1u);
  ASSERT_NE(buf.FindCommitted("k"), nullptr);
  EXPECT_EQ(buf.FindCommitted("k")->value, "v");
}

TEST(TxnWriteBufferTest, ReadCommittedConflictTsAndWatermarkRestoration) {
  {
    TxnWriteBuffer buf;

    buf.BufferPut("k0", "v0", WriteIntent::UPDATE_OR_DELETE);
    buf.CommitStatement(10, IsolationLevel::READ_COMMITTED);

    buf.Savepoint("s1");

    buf.BufferPut("k1", "v1", WriteIntent::UPDATE_OR_DELETE);
    buf.CommitStatement(20, IsolationLevel::READ_COMMITTED);

    buf.BufferPut("k0", "v0_b", WriteIntent::UPDATE_OR_DELETE);
    buf.CommitStatement(25, IsolationLevel::READ_COMMITTED);

    // k0 retains its earliest conflict snapshot (10), while k1 records 20.
    EXPECT_EQ(buf.LookupWriteConflictTs("k0"), 10u);
    EXPECT_EQ(buf.LookupWriteConflictTs("k1"), 20u);
    EXPECT_EQ(buf.MinWriteConflictTs(), 10u);

    ASSERT_TRUE(buf.RollbackToSavepoint("s1").ok());

    EXPECT_EQ(buf.FindCommitted("k1"), nullptr);
    EXPECT_EQ(buf.LookupWriteConflictTs("k1"), std::nullopt);
    ASSERT_NE(buf.FindCommitted("k0"), nullptr);
    EXPECT_EQ(buf.FindCommitted("k0")->value, "v0");
    EXPECT_EQ(buf.LookupWriteConflictTs("k0"), 10u);
    EXPECT_EQ(buf.MinWriteConflictTs(), 10u);
  }

  // Rolling back all writes after a savepoint when none existed before it must
  // restore MinWriteConflictTs() back to UINT64_MAX so GC watermarks unpin.
  {
    TxnWriteBuffer buf;
    EXPECT_EQ(buf.MinWriteConflictTs(), std::numeric_limits<uint64_t>::max());

    buf.Savepoint("s0");
    buf.BufferPut("k1", "v1", WriteIntent::UPDATE_OR_DELETE);
    buf.CommitStatement(10, IsolationLevel::READ_COMMITTED);
    EXPECT_EQ(buf.MinWriteConflictTs(), 10u);

    ASSERT_TRUE(buf.RollbackToSavepoint("s0").ok());
    EXPECT_EQ(buf.MinWriteConflictTs(), std::numeric_limits<uint64_t>::max());
    EXPECT_TRUE(buf.Empty());
    EXPECT_EQ(buf.LookupWriteConflictTs("k1"), std::nullopt);
  }
}

TEST(TxnWriteBufferTest, InsertUpdateIntentAndOuterSavepointRelease) {
  TxnWriteBuffer buf;

  buf.BufferPut("k", "v1", WriteIntent::INSERT);
  buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ);
  ASSERT_NE(buf.FindCommitted("k"), nullptr);
  EXPECT_EQ(buf.FindCommitted("k")->intent, WriteIntent::INSERT);

  buf.Savepoint("s1");
  buf.BufferPut("k", "v2", WriteIntent::UPDATE_OR_DELETE);
  buf.CommitStatement(2, IsolationLevel::REPEATABLE_READ);
  // INSERT -> UPDATE_OR_DELETE preserves INSERT intent for commit uniqueness.
  EXPECT_EQ(buf.FindCommitted("k")->intent, WriteIntent::INSERT);
  EXPECT_EQ(buf.FindCommitted("k")->value, "v2");

  buf.Savepoint("s2");
  buf.BufferDelete("k");
  buf.CommitStatement(3, IsolationLevel::REPEATABLE_READ);
  EXPECT_TRUE(buf.FindCommitted("k")->is_delete);

  // Rolling back to s1 destroys inner s2 and restores ("v1", INSERT).
  ASSERT_TRUE(buf.RollbackToSavepoint("s1").ok());
  EXPECT_EQ(buf.SavepointDepth(), 1u);
  EXPECT_EQ(buf.FindSavepointIndex("s2"), std::nullopt);
  ASSERT_NE(buf.FindCommitted("k"), nullptr);
  EXPECT_FALSE(buf.FindCommitted("k")->is_delete);
  EXPECT_EQ(buf.FindCommitted("k")->value, "v1");
  EXPECT_EQ(buf.FindCommitted("k")->intent, WriteIntent::INSERT);

  // Releasing outer s1 destroys any inner savepoints created after it while
  // keeping all committed writes and clearing the undo log.
  buf.Savepoint("s3");
  buf.BufferPut("k2", "v_k2", WriteIntent::INSERT);
  buf.CommitStatement(4, IsolationLevel::REPEATABLE_READ);
  EXPECT_EQ(buf.SavepointDepth(), 2u);
  EXPECT_GT(buf.UndoLogSize(), 0u);

  ASSERT_TRUE(buf.ReleaseSavepoint("s1").ok());
  EXPECT_EQ(buf.SavepointDepth(), 0u);
  EXPECT_EQ(buf.UndoLogSize(), 0u);
  EXPECT_EQ(buf.RollbackToSavepoint("s3").sql_state(),
            SqlState::INVALID_SAVEPOINT_SPECIFICATION);
  ASSERT_NE(buf.FindCommitted("k2"), nullptr);
  EXPECT_EQ(buf.FindCommitted("k2")->value, "v_k2");

  buf.Clear();
  EXPECT_TRUE(buf.Empty());
  EXPECT_EQ(buf.CommittedCount(), 0u);
  EXPECT_EQ(buf.SavepointDepth(), 0u);
  EXPECT_EQ(buf.UndoLogSize(), 0u);
  EXPECT_EQ(buf.MinWriteConflictTs(), std::numeric_limits<uint64_t>::max());
}

TEST(TxnWriteBufferTest,
     EstimatedWriteBytesTracksCommitsOverwritesDeletesSavepointsAndClear) {
  auto expected_entry_bytes = [](std::string_view key, size_t val_size) -> size_t {
    return key.size() + val_size + sizeof(uint64_t);
  };

  const size_t tombstone_len = RowCodec::EncodeTombstone().size();

  TxnWriteBuffer buf;
  EXPECT_EQ(buf.EstimatedWriteBytes(), 0u);

  // Staged statement writes must not count toward EstimatedWriteBytes() until
  // CommitStatement().
  buf.BufferPut("k1", "alpha", WriteIntent::INSERT);
  buf.BufferDelete("k_tmp");
  EXPECT_EQ(buf.EstimatedWriteBytes(), 0u);

  buf.RollbackStatement();
  EXPECT_EQ(buf.EstimatedWriteBytes(), 0u);

  // Initial CommitStatement with two live puts.
  buf.BufferPut("k1", "alpha", WriteIntent::INSERT);      // 2 + 5 + 8 = 15
  buf.BufferPut("k2", "beta_long", WriteIntent::INSERT);  // 2 + 9 + 8 = 19
  buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ);
  const size_t after_first_commit =
      expected_entry_bytes("k1", 5) + expected_entry_bytes("k2", 9);
  EXPECT_EQ(buf.EstimatedWriteBytes(), after_first_commit);

  // Overwrite k1 with shorter value ("x") and insert k3 ("zz").
  buf.BufferPut("k1", "x", WriteIntent::UPDATE_OR_DELETE);
  buf.BufferPut("k3", "zz", WriteIntent::INSERT);
  buf.CommitStatement(2, IsolationLevel::REPEATABLE_READ);
  const size_t after_overwrite = expected_entry_bytes("k1", 1) +
                                 expected_entry_bytes("k2", 9) +
                                 expected_entry_bytes("k3", 2);
  EXPECT_EQ(buf.EstimatedWriteBytes(), after_overwrite);

  // Replace k2 with a deletion tombstone.
  buf.BufferDelete("k2");
  buf.CommitStatement(3, IsolationLevel::REPEATABLE_READ);
  const size_t at_sp1 = expected_entry_bytes("k1", 1) +
                        expected_entry_bytes("k2", tombstone_len) +
                        expected_entry_bytes("k3", 2);
  EXPECT_EQ(buf.EstimatedWriteBytes(), at_sp1);

  // Savepoint sp1 -> overwrite k1 with larger payload and insert k4.
  buf.Savepoint("sp1");
  buf.BufferPut("k1", "very_long_replacement_value",
                WriteIntent::UPDATE_OR_DELETE);  // len = 27
  buf.BufferPut("k4", "v4", WriteIntent::INSERT);
  buf.CommitStatement(4, IsolationLevel::REPEATABLE_READ);
  const size_t at_sp2 = expected_entry_bytes("k1", 27) +
                        expected_entry_bytes("k2", tombstone_len) +
                        expected_entry_bytes("k3", 2) +
                        expected_entry_bytes("k4", 2);
  EXPECT_EQ(buf.EstimatedWriteBytes(), at_sp2);

  // Inner savepoint sp2 -> delete k3 and overwrite k4.
  buf.Savepoint("sp2");
  buf.BufferDelete("k3");
  buf.BufferPut("k4", "v4_updated", WriteIntent::UPDATE_OR_DELETE);  // len = 10
  buf.CommitStatement(5, IsolationLevel::REPEATABLE_READ);
  EXPECT_EQ(buf.EstimatedWriteBytes(),
            expected_entry_bytes("k1", 27) +
                expected_entry_bytes("k2", tombstone_len) +
                expected_entry_bytes("k3", tombstone_len) +
                expected_entry_bytes("k4", 10));

  // Unwind to sp2 and verify exact byte restoration.
  ASSERT_TRUE(buf.RollbackToSavepoint("sp2").ok());
  EXPECT_EQ(buf.EstimatedWriteBytes(), at_sp2);

  // Unwind to sp1 (erases k4, restores k1 = "x").
  ASSERT_TRUE(buf.RollbackToSavepoint("sp1").ok());
  EXPECT_EQ(buf.EstimatedWriteBytes(), at_sp1);

  // ReleaseSavepoint keeps committed bytes intact.
  buf.BufferPut("k5", "tail", WriteIntent::INSERT);
  buf.CommitStatement(6, IsolationLevel::REPEATABLE_READ);
  const size_t after_sp1_release = at_sp1 + expected_entry_bytes("k5", 4);
  EXPECT_EQ(buf.EstimatedWriteBytes(), after_sp1_release);
  ASSERT_TRUE(buf.ReleaseSavepoint("sp1").ok());
  EXPECT_EQ(buf.EstimatedWriteBytes(), after_sp1_release);

  // Clear resets EstimatedWriteBytes() to 0.
  buf.Clear();
  EXPECT_EQ(buf.EstimatedWriteBytes(), 0u);
  EXPECT_TRUE(buf.Empty());

  // Savepoint on an empty buffer followed by rollback restores exactly 0.
  buf.Savepoint("sp_empty");
  buf.BufferPut("solo", "payload", WriteIntent::INSERT);
  buf.CommitStatement(7, IsolationLevel::REPEATABLE_READ);
  EXPECT_EQ(buf.EstimatedWriteBytes(), expected_entry_bytes("solo", 7));
  ASSERT_TRUE(buf.RollbackToSavepoint("sp_empty").ok());
  EXPECT_EQ(buf.EstimatedWriteBytes(), 0u);
  EXPECT_TRUE(buf.Empty());
}
