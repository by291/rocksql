// Unit tests for RockSQL TxnWriteBuffer (statement staging, savepoint undo log,
// write-intent preservation, READ COMMITTED conflict-ts/watermark restoration,
// range iteration, spill-to-disk bounds, and 53400 hard write-cap enforcement)
// plus transaction/savepoint SQLSTATE codes.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn_write_buffer.hpp"

using namespace rocksql;

namespace {

class ScopedTempDir {
 public:
  explicit ScopedTempDir(const std::string& name)
      : path(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(path);
  }
  ~ScopedTempDir() { std::filesystem::remove_all(path); }

  std::filesystem::path path;
};

size_t CountSpillFiles(const std::filesystem::path& dir) {
  if (!std::filesystem::exists(dir)) {
    return 0;
  }
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.is_regular_file() &&
        entry.path().filename().string().ends_with(".spill")) {
      ++count;
    }
  }
  return count;
}

std::string MakePaddedKey(int idx) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "k_%08d", idx);
  return std::string(buf);
}

std::string MakePaddedVal(int idx, size_t min_len, char fill = 'v') {
  std::string out = "val_" + std::to_string(idx) + "_";
  if (out.size() < min_len) {
    out.append(min_len - out.size(), fill);
  }
  return out;
}

}  // namespace

TEST(TxnWriteBufferTest, SqlStateCodes) {
  EXPECT_EQ(SqlStateCode(SqlState::READ_ONLY_SQL_TRANSACTION), "25006");
  EXPECT_EQ(SqlStateCode(SqlState::NO_ACTIVE_SQL_TRANSACTION), "25P01");
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_SAVEPOINT_SPECIFICATION), "3B001");
  EXPECT_EQ(SqlStateCode(SqlState::CONFIGURATION_LIMIT_EXCEEDED), "53400");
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
  ASSERT_TRUE(buf.BufferPut("b", "val_b", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.BufferPut("d", "val_d", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.BufferDelete("c").ok());

  EXPECT_TRUE(buf.HasUncommittedStatementWrites());
  EXPECT_TRUE(buf.HasPendingStatementWrite("b").value());
  EXPECT_TRUE(buf.HasPendingStatementWrite("c").value());
  EXPECT_FALSE(buf.HasPendingStatementWrite("a").value());

  EXPECT_TRUE(buf.Empty());
  EXPECT_FALSE(buf.FindCommitted("b").value().has_value());
  EXPECT_FALSE(buf.FindCommitted("c").value().has_value());
  EXPECT_FALSE(buf.NewCommittedIterator("", "").Valid());

  // RollbackStatement discards pending writes without touching committed state.
  buf.RollbackStatement();
  EXPECT_FALSE(buf.HasUncommittedStatementWrites());
  EXPECT_FALSE(buf.HasPendingStatementWrite("b").value());
  EXPECT_TRUE(buf.Empty());

  // Stage and commit a mix of live puts and a tombstone across keys a..e.
  ASSERT_TRUE(buf.BufferPut("a", "v_a", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.BufferPut("b", "v_b", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.BufferDelete("c").ok());
  ASSERT_TRUE(buf.BufferPut("d", "v_d", WriteIntent::UPDATE_OR_DELETE).ok());
  ASSERT_TRUE(buf.BufferPut("e", "v_e", WriteIntent::INSERT).ok());
  ASSERT_TRUE(
      buf.CommitStatement(/*stmt_read_ts=*/1, IsolationLevel::REPEATABLE_READ)
          .ok());

  EXPECT_FALSE(buf.HasUncommittedStatementWrites());
  EXPECT_FALSE(buf.Empty());
  EXPECT_EQ(buf.CommittedCount(), 5u);

  auto b_res = buf.FindCommitted("b").value();
  ASSERT_TRUE(b_res.has_value());
  EXPECT_EQ(b_res->value, "v_b");
  EXPECT_FALSE(b_res->is_delete);
  auto c_res = buf.FindCommitted("c").value();
  ASSERT_TRUE(c_res.has_value());
  EXPECT_TRUE(c_res->is_delete);

  // Half-open [start, end) range scan: ["b", "d") yields "b", "c" (tombstone).
  {
    std::vector<std::pair<std::string, bool>> seen;
    auto it = buf.NewCommittedIterator("b", "d");
    for (; it.Valid(); it.Next()) {
      seen.emplace_back(std::string(it.Key()), it.Entry().is_delete);
    }
    ASSERT_TRUE(it.status().ok());
    ASSERT_EQ(seen.size(), 2u);
    EXPECT_EQ(seen[0].first, "b");
    EXPECT_FALSE(seen[0].second);
    EXPECT_EQ(seen[1].first, "c");
    EXPECT_TRUE(seen[1].second);
  }

  // Empty end_key denotes an unbounded upper end: ["d", "") yields "d", "e".
  {
    std::vector<std::string> seen;
    auto it = buf.NewCommittedIterator("d", "");
    for (; it.Valid(); it.Next()) {
      seen.emplace_back(std::string(it.Key()));
    }
    ASSERT_TRUE(it.status().ok());
    EXPECT_EQ(seen, (std::vector<std::string>{"d", "e"}));
  }

  // Empty or inverted half-open ranges yield zero entries.
  EXPECT_FALSE(buf.NewCommittedIterator("b", "b").Valid());
  EXPECT_FALSE(buf.NewCommittedIterator("d", "b").Valid());
  EXPECT_FALSE(buf.NewCommittedIterator("f", "").Valid());
  EXPECT_FALSE(buf.NewCommittedIterator("a1", "b").Valid());

  // ForEachCommittedWrite supports early termination when callback returns
  // false.
  std::vector<std::string> visited;
  ASSERT_TRUE(
      buf.ForEachCommittedWrite([&](std::string_view key, const WriteEntry&) {
           visited.emplace_back(key);
           return key != "c";
         })
          .ok());
  EXPECT_EQ(visited, (std::vector<std::string>{"a", "b", "c"}));
}

TEST(TxnWriteBufferTest, ZeroUndoOverheadWithoutSavepoints) {
  TxnWriteBuffer buf;
  EXPECT_EQ(buf.SavepointDepth(), 0u);
  EXPECT_EQ(buf.UndoLogSize(), 0u);

  ASSERT_TRUE(buf.BufferPut("k1", "v1", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());

  ASSERT_TRUE(buf.BufferPut("k1", "v2", WriteIntent::UPDATE_OR_DELETE).ok());
  ASSERT_TRUE(buf.BufferPut("k2", "v3", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(2, IsolationLevel::READ_COMMITTED).ok());

  ASSERT_TRUE(buf.BufferDelete("k1").ok());
  ASSERT_TRUE(buf.CommitStatement(3, IsolationLevel::READ_COMMITTED).ok());

  EXPECT_EQ(buf.SavepointDepth(), 0u);
  EXPECT_EQ(buf.UndoLogSize(), 0u);
  EXPECT_EQ(buf.CommittedCount(), 2u);
}

TEST(TxnWriteBufferTest, NestedSavepointsShadowingAndWriteIntent) {
  TxnWriteBuffer buf;

  ASSERT_TRUE(buf.BufferDelete("k").ok());
  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());
  auto k_res = buf.FindCommitted("k").value();
  ASSERT_TRUE(k_res.has_value());
  EXPECT_TRUE(k_res->is_delete);

  buf.Savepoint("a");
  EXPECT_EQ(buf.SavepointDepth(), 1u);
  EXPECT_EQ(buf.FindSavepointIndex("a"), 0u);

  // DELETE -> INSERT on the same key must downgrade to UPDATE_OR_DELETE so
  // commit-time checking runs MVCC conflict detection instead of tripping 23505.
  ASSERT_TRUE(buf.BufferPut("k", "v1", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());
  k_res = buf.FindCommitted("k").value();
  ASSERT_TRUE(k_res.has_value());
  EXPECT_FALSE(k_res->is_delete);
  EXPECT_EQ(k_res->value, "v1");
  EXPECT_EQ(k_res->intent, WriteIntent::UPDATE_OR_DELETE);

  // Shadow outer "a" with an inner savepoint of the same name.
  buf.Savepoint("a");
  EXPECT_EQ(buf.SavepointDepth(), 2u);
  EXPECT_EQ(buf.FindSavepointIndex("a"), 1u);

  ASSERT_TRUE(buf.BufferPut("k", "v2", WriteIntent::UPDATE_OR_DELETE).ok());
  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());
  k_res = buf.FindCommitted("k").value();
  ASSERT_TRUE(k_res.has_value());
  EXPECT_EQ(k_res->value, "v2");

  // Rollback targets the topmost (inner) "a" and leaves it alive on the stack.
  ASSERT_TRUE(buf.RollbackToSavepoint("a").ok());
  k_res = buf.FindCommitted("k").value();
  ASSERT_TRUE(k_res.has_value());
  EXPECT_FALSE(k_res->is_delete);
  EXPECT_EQ(k_res->value, "v1");
  EXPECT_EQ(k_res->intent, WriteIntent::UPDATE_OR_DELETE);
  EXPECT_EQ(buf.SavepointDepth(), 2u);

  // Prove inner "a" remains active for a second rollback.
  ASSERT_TRUE(buf.BufferPut("k", "v3", WriteIntent::UPDATE_OR_DELETE).ok());
  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());
  ASSERT_TRUE(buf.RollbackToSavepoint("a").ok());
  k_res = buf.FindCommitted("k").value();
  ASSERT_TRUE(k_res.has_value());
  EXPECT_EQ(k_res->value, "v1");
  EXPECT_EQ(k_res->intent, WriteIntent::UPDATE_OR_DELETE);
  EXPECT_EQ(buf.SavepointDepth(), 2u);

  // Releasing inner "a" exposes outer "a" without undoing "v1".
  ASSERT_TRUE(buf.ReleaseSavepoint("a").ok());
  EXPECT_EQ(buf.SavepointDepth(), 1u);
  EXPECT_EQ(buf.FindSavepointIndex("a"), 0u);
  EXPECT_GT(buf.UndoLogSize(), 0u);

  // Rolling back to outer "a" restores the pre-"a" deletion tombstone.
  ASSERT_TRUE(buf.RollbackToSavepoint("a").ok());
  k_res = buf.FindCommitted("k").value();
  ASSERT_TRUE(k_res.has_value());
  EXPECT_TRUE(k_res->is_delete);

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
  ASSERT_TRUE(buf.BufferPut("k", "v", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());

  Status rb_missing = buf.RollbackToSavepoint("missing");
  EXPECT_FALSE(rb_missing.ok());
  EXPECT_EQ(rb_missing.sql_state(), SqlState::INVALID_SAVEPOINT_SPECIFICATION);

  Status rel_missing = buf.ReleaseSavepoint("missing");
  EXPECT_FALSE(rel_missing.ok());
  EXPECT_EQ(rel_missing.sql_state(), SqlState::INVALID_SAVEPOINT_SPECIFICATION);

  EXPECT_EQ(buf.SavepointDepth(), 1u);
  auto k_res = buf.FindCommitted("k").value();
  ASSERT_TRUE(k_res.has_value());
  EXPECT_EQ(k_res->value, "v");
}

TEST(TxnWriteBufferTest, ReadCommittedConflictTsAndWatermarkRestoration) {
  {
    TxnWriteBuffer buf;

    ASSERT_TRUE(buf.BufferPut("k0", "v0", WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(buf.CommitStatement(10, IsolationLevel::READ_COMMITTED).ok());

    buf.Savepoint("s1");

    ASSERT_TRUE(buf.BufferPut("k1", "v1", WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(buf.CommitStatement(20, IsolationLevel::READ_COMMITTED).ok());

    ASSERT_TRUE(
        buf.BufferPut("k0", "v0_b", WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(buf.CommitStatement(25, IsolationLevel::READ_COMMITTED).ok());

    // k0 retains its earliest conflict snapshot (10), while k1 records 20.
    EXPECT_EQ(buf.LookupWriteConflictTs("k0").value(), 10u);
    EXPECT_EQ(buf.LookupWriteConflictTs("k1").value(), 20u);
    EXPECT_EQ(buf.MinWriteConflictTs(), 10u);

    ASSERT_TRUE(buf.RollbackToSavepoint("s1").ok());

    EXPECT_FALSE(buf.FindCommitted("k1").value().has_value());
    EXPECT_EQ(buf.LookupWriteConflictTs("k1").value(), std::nullopt);
    auto k0_res = buf.FindCommitted("k0").value();
    ASSERT_TRUE(k0_res.has_value());
    EXPECT_EQ(k0_res->value, "v0");
    EXPECT_EQ(buf.LookupWriteConflictTs("k0").value(), 10u);
    EXPECT_EQ(buf.MinWriteConflictTs(), 10u);
  }

  // Rolling back all writes after a savepoint when none existed before it must
  // restore MinWriteConflictTs() back to UINT64_MAX so GC watermarks unpin.
  {
    TxnWriteBuffer buf;
    EXPECT_EQ(buf.MinWriteConflictTs(), std::numeric_limits<uint64_t>::max());

    buf.Savepoint("s0");
    ASSERT_TRUE(buf.BufferPut("k1", "v1", WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(buf.CommitStatement(10, IsolationLevel::READ_COMMITTED).ok());
    EXPECT_EQ(buf.MinWriteConflictTs(), 10u);

    ASSERT_TRUE(buf.RollbackToSavepoint("s0").ok());
    EXPECT_EQ(buf.MinWriteConflictTs(), std::numeric_limits<uint64_t>::max());
    EXPECT_TRUE(buf.Empty());
    EXPECT_EQ(buf.LookupWriteConflictTs("k1").value(), std::nullopt);
  }
}

TEST(TxnWriteBufferTest, InsertUpdateIntentAndOuterSavepointRelease) {
  TxnWriteBuffer buf;

  ASSERT_TRUE(buf.BufferPut("k", "v1", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());
  auto k_res = buf.FindCommitted("k").value();
  ASSERT_TRUE(k_res.has_value());
  EXPECT_EQ(k_res->intent, WriteIntent::INSERT);

  buf.Savepoint("s1");
  ASSERT_TRUE(buf.BufferPut("k", "v2", WriteIntent::UPDATE_OR_DELETE).ok());
  ASSERT_TRUE(buf.CommitStatement(2, IsolationLevel::REPEATABLE_READ).ok());
  // INSERT -> UPDATE_OR_DELETE preserves INSERT intent for commit uniqueness.
  k_res = buf.FindCommitted("k").value();
  ASSERT_TRUE(k_res.has_value());
  EXPECT_EQ(k_res->intent, WriteIntent::INSERT);
  EXPECT_EQ(k_res->value, "v2");

  buf.Savepoint("s2");
  ASSERT_TRUE(buf.BufferDelete("k").ok());
  ASSERT_TRUE(buf.CommitStatement(3, IsolationLevel::REPEATABLE_READ).ok());
  k_res = buf.FindCommitted("k").value();
  ASSERT_TRUE(k_res.has_value());
  EXPECT_TRUE(k_res->is_delete);

  // Rolling back to s1 destroys inner s2 and restores ("v1", INSERT).
  ASSERT_TRUE(buf.RollbackToSavepoint("s1").ok());
  EXPECT_EQ(buf.SavepointDepth(), 1u);
  EXPECT_EQ(buf.FindSavepointIndex("s2"), std::nullopt);
  k_res = buf.FindCommitted("k").value();
  ASSERT_TRUE(k_res.has_value());
  EXPECT_FALSE(k_res->is_delete);
  EXPECT_EQ(k_res->value, "v1");
  EXPECT_EQ(k_res->intent, WriteIntent::INSERT);

  // Releasing outer s1 destroys any inner savepoints created after it while
  // keeping all committed writes and clearing the undo log.
  buf.Savepoint("s3");
  ASSERT_TRUE(buf.BufferPut("k2", "v_k2", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(4, IsolationLevel::REPEATABLE_READ).ok());
  EXPECT_EQ(buf.SavepointDepth(), 2u);
  EXPECT_GT(buf.UndoLogSize(), 0u);

  ASSERT_TRUE(buf.ReleaseSavepoint("s1").ok());
  EXPECT_EQ(buf.SavepointDepth(), 0u);
  EXPECT_EQ(buf.UndoLogSize(), 0u);
  EXPECT_EQ(buf.RollbackToSavepoint("s3").sql_state(),
            SqlState::INVALID_SAVEPOINT_SPECIFICATION);
  auto k2_res = buf.FindCommitted("k2").value();
  ASSERT_TRUE(k2_res.has_value());
  EXPECT_EQ(k2_res->value, "v_k2");

  buf.Clear();
  EXPECT_TRUE(buf.Empty());
  EXPECT_EQ(buf.CommittedCount(), 0u);
  EXPECT_EQ(buf.SavepointDepth(), 0u);
  EXPECT_EQ(buf.UndoLogSize(), 0u);
  EXPECT_EQ(buf.MinWriteConflictTs(), std::numeric_limits<uint64_t>::max());
}

TEST(TxnWriteBufferTest,
     EstimatedWriteBytesTracksCommitsOverwritesDeletesSavepointsAndClear) {
  auto expected_entry_bytes = [](std::string_view key,
                                 size_t val_size) -> size_t {
    return key.size() + val_size + sizeof(uint64_t);
  };

  const size_t tombstone_len = 0;

  TxnWriteBuffer buf;
  EXPECT_EQ(buf.EstimatedWriteBytes(), 0u);

  // Staged statement writes must not count toward EstimatedWriteBytes() until
  // CommitStatement().
  ASSERT_TRUE(buf.BufferPut("k1", "alpha", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.BufferDelete("k_tmp").ok());
  EXPECT_EQ(buf.EstimatedWriteBytes(), 0u);

  buf.RollbackStatement();
  EXPECT_EQ(buf.EstimatedWriteBytes(), 0u);

  // Initial CommitStatement with two live puts.
  ASSERT_TRUE(buf.BufferPut("k1", "alpha", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.BufferPut("k2", "beta_long", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());
  const size_t after_first_commit =
      expected_entry_bytes("k1", 5) + expected_entry_bytes("k2", 9);
  EXPECT_EQ(buf.EstimatedWriteBytes(), after_first_commit);

  // Overwrite k1 with shorter value ("x") and insert k3 ("zz").
  ASSERT_TRUE(buf.BufferPut("k1", "x", WriteIntent::UPDATE_OR_DELETE).ok());
  ASSERT_TRUE(buf.BufferPut("k3", "zz", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(2, IsolationLevel::REPEATABLE_READ).ok());
  const size_t after_overwrite = expected_entry_bytes("k1", 1) +
                                 expected_entry_bytes("k2", 9) +
                                 expected_entry_bytes("k3", 2);
  EXPECT_EQ(buf.EstimatedWriteBytes(), after_overwrite);

  // Replace k2 with a deletion tombstone.
  ASSERT_TRUE(buf.BufferDelete("k2").ok());
  ASSERT_TRUE(buf.CommitStatement(3, IsolationLevel::REPEATABLE_READ).ok());
  const size_t at_sp1 = expected_entry_bytes("k1", 1) +
                        expected_entry_bytes("k2", tombstone_len) +
                        expected_entry_bytes("k3", 2);
  EXPECT_EQ(buf.EstimatedWriteBytes(), at_sp1);

  // Savepoint sp1 -> overwrite k1 with larger payload and insert k4.
  buf.Savepoint("sp1");
  ASSERT_TRUE(buf.BufferPut("k1", "very_long_replacement_value",
                            WriteIntent::UPDATE_OR_DELETE)
                  .ok());
  ASSERT_TRUE(buf.BufferPut("k4", "v4", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(4, IsolationLevel::REPEATABLE_READ).ok());
  const size_t at_sp2 = expected_entry_bytes("k1", 27) +
                        expected_entry_bytes("k2", tombstone_len) +
                        expected_entry_bytes("k3", 2) +
                        expected_entry_bytes("k4", 2);
  EXPECT_EQ(buf.EstimatedWriteBytes(), at_sp2);

  // Inner savepoint sp2 -> delete k3 and overwrite k4.
  buf.Savepoint("sp2");
  ASSERT_TRUE(buf.BufferDelete("k3").ok());
  ASSERT_TRUE(
      buf.BufferPut("k4", "v4_updated", WriteIntent::UPDATE_OR_DELETE).ok());
  ASSERT_TRUE(buf.CommitStatement(5, IsolationLevel::REPEATABLE_READ).ok());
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
  ASSERT_TRUE(buf.BufferPut("k5", "tail", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(6, IsolationLevel::REPEATABLE_READ).ok());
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
  ASSERT_TRUE(buf.BufferPut("solo", "payload", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(7, IsolationLevel::REPEATABLE_READ).ok());
  EXPECT_EQ(buf.EstimatedWriteBytes(), expected_entry_bytes("solo", 7));
  ASSERT_TRUE(buf.RollbackToSavepoint("sp_empty").ok());
  EXPECT_EQ(buf.EstimatedWriteBytes(), 0u);
  EXPECT_TRUE(buf.Empty());
}

TEST(TxnWriteBufferTest, SmallTxnZeroSpillFastPath) {
  ScopedTempDir tmp("rocksql_twb_small_fastpath");
  TxnBufferConfig cfg;
  cfg.spill_bytes = 64 * 1024;
  cfg.max_write_bytes = 1024 * 1024;
  cfg.spill_dir = tmp.path.string();

  TxnWriteBuffer buf(/*txn_id=*/1, cfg);
  buf.Savepoint("sp0");
  for (int i = 0; i < 20; ++i) {
    ASSERT_TRUE(buf.BufferPut(MakePaddedKey(i), MakePaddedVal(i, 32),
                              WriteIntent::INSERT)
                    .ok());
  }
  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());
  ASSERT_TRUE(buf.BufferDelete(MakePaddedKey(0)).ok());
  ASSERT_TRUE(buf.CommitStatement(2, IsolationLevel::REPEATABLE_READ).ok());
  ASSERT_TRUE(buf.RollbackToSavepoint("sp0").ok());
  ASSERT_TRUE(buf.ReleaseSavepoint("sp0").ok());

  const TxnBufferStats stats = buf.GetStats();
  EXPECT_EQ(stats.spill_count, 0u);
  EXPECT_EQ(stats.spilled_disk_bytes, 0u);
  EXPECT_FALSE(stats.has_spilled);
  EXPECT_FALSE(buf.HasSpilledData());
  EXPECT_FALSE(std::filesystem::exists(tmp.path));
}

TEST(TxnWriteBufferTest,
     SpillBoundsResidentMemoryAndPreservesRyowAndRangeScan) {
  ScopedTempDir tmp("rocksql_twb_spill_bounds");
  TxnBufferConfig cfg;
  cfg.spill_bytes = 2048;
  cfg.max_write_bytes = 0;
  cfg.spill_dir = tmp.path.string();

  TxnWriteBuffer buf(/*txn_id=*/7, cfg);
  std::map<std::string, WriteEntry> oracle;
  const std::string tombstone;

  // Write > 5x spill_bytes across 6 statements with inserts, overwrites, and
  // deletes.
  for (int stmt = 0; stmt < 6; ++stmt) {
    for (int i = 0; i < 30; ++i) {
      const int k_id = (stmt % 2 == 0) ? (stmt * 15 + i) : (i * 2);
      const std::string key = MakePaddedKey(k_id);
      if (stmt >= 3 && i % 5 == 0) {
        ASSERT_TRUE(buf.BufferDelete(key).ok());
        oracle[key] =
            WriteEntry{true, WriteIntent::UPDATE_OR_DELETE, tombstone};
      } else {
        const std::string val = MakePaddedVal(stmt * 100 + i, 128);
        const WriteIntent intent = (stmt == 0 || !oracle.contains(key))
                                       ? WriteIntent::INSERT
                                       : WriteIntent::UPDATE_OR_DELETE;
        ASSERT_TRUE(buf.BufferPut(key, val, intent).ok());
        // Mirror MergeStatementEntry rules in the oracle.
        if (!oracle.contains(key)) {
          oracle[key] = WriteEntry{false, intent, val};
        } else if (oracle[key].is_delete && intent == WriteIntent::INSERT) {
          oracle[key] = WriteEntry{false, WriteIntent::UPDATE_OR_DELETE, val};
        } else if (!oracle[key].is_delete &&
                   oracle[key].intent == WriteIntent::INSERT &&
                   intent == WriteIntent::UPDATE_OR_DELETE) {
          oracle[key] = WriteEntry{false, WriteIntent::INSERT, val};
        } else {
          oracle[key] = WriteEntry{false, intent, val};
        }
      }
    }
    ASSERT_TRUE(buf.CommitStatement(static_cast<uint64_t>(stmt + 1),
                                    IsolationLevel::REPEATABLE_READ)
                    .ok());
    EXPECT_LE(buf.GetStats().resident_mem_bytes, cfg.spill_bytes);
  }

  const TxnBufferStats stats = buf.GetStats();
  EXPECT_GE(stats.spill_count, 1u);
  EXPECT_TRUE(stats.has_spilled);
  EXPECT_TRUE(buf.HasSpilledData());
  EXPECT_GT(stats.spilled_disk_bytes, 0u);
  EXPECT_GT(CountSpillFiles(tmp.path), 0u);
  EXPECT_EQ(buf.CommittedCount(), oracle.size());

  size_t expected_bytes = 0;
  for (const auto& [k, v] : oracle) {
    expected_bytes += k.size() + v.value.size() + sizeof(uint64_t);
    auto found = buf.FindCommitted(k);
    ASSERT_TRUE(found.ok());
    ASSERT_TRUE(found.value().has_value());
    EXPECT_EQ(found.value()->is_delete, v.is_delete);
    EXPECT_EQ(found.value()->intent, v.intent);
    EXPECT_EQ(found.value()->value, v.value);
  }
  EXPECT_EQ(buf.EstimatedWriteBytes(), expected_bytes);
  EXPECT_FALSE(buf.FindCommitted("k_99999999").value().has_value());

  // Full scan via NewCommittedIterator and ForEachCommittedWrite.
  {
    std::vector<std::pair<std::string, std::string>> iter_rows;
    auto it = buf.NewCommittedIterator("", "");
    for (; it.Valid(); it.Next()) {
      iter_rows.emplace_back(std::string(it.Key()), it.Entry().value);
    }
    ASSERT_TRUE(it.status().ok());
    ASSERT_EQ(iter_rows.size(), oracle.size());
    size_t idx = 0;
    for (const auto& [k, v] : oracle) {
      EXPECT_EQ(iter_rows[idx].first, k);
      EXPECT_EQ(iter_rows[idx].second, v.value);
      ++idx;
    }
  }

  {
    std::vector<std::string> visited_keys;
    ASSERT_TRUE(
        buf.ForEachCommittedWrite([&](std::string_view k, const WriteEntry& e,
                                      std::optional<uint64_t>) -> bool {
             visited_keys.emplace_back(k);
             EXPECT_EQ(e.value, oracle.at(std::string(k)).value);
             return true;
           })
            .ok());
    EXPECT_EQ(visited_keys.size(), oracle.size());
  }

  buf.Clear();
  EXPECT_TRUE(buf.Empty());
  EXPECT_EQ(buf.EstimatedWriteBytes(), 0u);
  EXPECT_EQ(buf.GetStats().spilled_disk_bytes, 0u);
  EXPECT_EQ(CountSpillFiles(tmp.path), 0u);
}

TEST(TxnWriteBufferTest,
     ConcurrentIteratorsSurviveStatementSpillAndMultiCursorPread) {
  ScopedTempDir tmp("rocksql_twb_concurrent_iter");
  TxnBufferConfig cfg;
  cfg.spill_bytes = 1024;
  cfg.max_write_bytes = 0;
  cfg.spill_dir = tmp.path.string();

  TxnWriteBuffer buf(/*txn_id=*/8, cfg);

  // Stage 1: Populate committed_mem_ near spill_bytes (without spilling
  // committed_ yet), open two simultaneous iterators, then trigger stmt_spill_
  // via BufferPut exceeding spill_bytes. committed_mem_ must NOT flush while
  // iterators are live.
  std::vector<std::pair<std::string, std::string>> committed_mem_rows;
  for (int i = 0; i < 6; ++i) {
    std::string k = MakePaddedKey(i);
    std::string v = MakePaddedVal(i, 64);
    ASSERT_TRUE(buf.BufferPut(k, v, WriteIntent::INSERT).ok());
    committed_mem_rows.emplace_back(std::move(k), std::move(v));
  }
  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());
  EXPECT_LE(buf.GetStats().resident_mem_bytes, cfg.spill_bytes);
  const size_t spills_before = buf.GetStats().spill_count;
  EXPECT_EQ(spills_before, 0u);

  {
    auto it1 = buf.NewCommittedIterator("", "");
    auto it2 = buf.NewCommittedIterator(MakePaddedKey(2), MakePaddedKey(5));

    // Trigger stmt_spill_ while it1 and it2 are open.
    for (int i = 100; i < 140; ++i) {
      ASSERT_TRUE(buf.BufferPut(MakePaddedKey(i), MakePaddedVal(i, 128),
                                WriteIntent::INSERT)
                      .ok());
    }
    EXPECT_GT(buf.GetStats().spill_count, spills_before);

    // Both iterators still observe intact committed_mem_ entries cleanly.
    std::vector<std::string> keys1;
    std::vector<std::string> keys2;
    while (it1.Valid() || it2.Valid()) {
      if (it1.Valid()) {
        keys1.emplace_back(it1.Key());
        it1.Next();
      }
      if (it2.Valid()) {
        keys2.emplace_back(it2.Key());
        it2.Next();
      }
    }
    ASSERT_TRUE(it1.status().ok());
    ASSERT_TRUE(it2.status().ok());
    EXPECT_EQ(keys1.size(), 6u);
    EXPECT_EQ(keys2,
              (std::vector<std::string>{MakePaddedKey(2), MakePaddedKey(3),
                                        MakePaddedKey(4)}));
  }

  // Once iterators close, CommitStatement() promotes stmt_spill_ and spills
  // committed_ to disk cleanly.
  ASSERT_TRUE(buf.CommitStatement(2, IsolationLevel::REPEATABLE_READ).ok());
  EXPECT_EQ(buf.CommittedCount(), 46u);
  EXPECT_TRUE(buf.HasSpilledData());

  // Stage 2: Open two concurrent iterators over spilled committed_ runs and
  // advance them interleaved via positional pread(), while another stmt spills.
  {
    auto sp_it1 = buf.NewCommittedIterator("", "");
    auto sp_it2 =
        buf.NewCommittedIterator(MakePaddedKey(110), MakePaddedKey(130));
    ASSERT_TRUE(buf.BufferPut(MakePaddedKey(999), MakePaddedVal(999, 2048),
                              WriteIntent::INSERT)
                    .ok());

    size_t count1 = 0;
    size_t count2 = 0;
    while (sp_it1.Valid() || sp_it2.Valid()) {
      if (sp_it1.Valid()) {
        ++count1;
        sp_it1.Next();
      }
      if (sp_it2.Valid()) {
        ++count2;
        sp_it2.Next();
      }
    }
    ASSERT_TRUE(sp_it1.status().ok());
    ASSERT_TRUE(sp_it2.status().ok());
    EXPECT_EQ(count1, 46u);
    EXPECT_EQ(count2, 20u);
  }

  ASSERT_TRUE(buf.CommitStatement(3, IsolationLevel::REPEATABLE_READ).ok());
  EXPECT_EQ(buf.CommittedCount(), 47u);
  buf.Clear();
  EXPECT_EQ(CountSpillFiles(tmp.path), 0u);
}

TEST(TxnWriteBufferTest, OversizedSingleValueFlushesCleanlyWithoutLoop) {
  ScopedTempDir tmp("rocksql_twb_oversized");
  TxnBufferConfig cfg;
  cfg.spill_bytes = 512;
  cfg.max_write_bytes = 0;
  cfg.spill_dir = tmp.path.string();

  TxnWriteBuffer buf(/*txn_id=*/9, cfg);
  const std::string big_val(cfg.spill_bytes * 4, 'Z');

  ASSERT_TRUE(buf.BufferPut("big_key", big_val, WriteIntent::INSERT).ok());
  EXPECT_TRUE(buf.HasPendingStatementWrite("big_key").value());
  EXPECT_LE(buf.GetStats().resident_mem_bytes, cfg.spill_bytes);
  EXPECT_GE(buf.GetStats().spill_count, 1u);

  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());
  EXPECT_LE(buf.GetStats().resident_mem_bytes, cfg.spill_bytes);
  EXPECT_EQ(buf.CommittedCount(), 1u);

  auto found = buf.FindCommitted("big_key");
  ASSERT_TRUE(found.ok());
  ASSERT_TRUE(found.value().has_value());
  EXPECT_EQ(found.value()->value, big_val);

  {
    auto it = buf.NewCommittedIterator("", "");
    ASSERT_TRUE(it.Valid());
    EXPECT_EQ(it.Key(), "big_key");
    EXPECT_EQ(it.Entry().value, big_val);
    it.Next();
    EXPECT_FALSE(it.Valid());
    EXPECT_TRUE(it.status().ok());
  }

  buf.Clear();
  EXPECT_EQ(CountSpillFiles(tmp.path), 0u);
}

TEST(TxnWriteBufferTest,
     WriteIntentTransitionsAcrossSpilledStmtAndCommittedRuns) {
  ScopedTempDir tmp("rocksql_twb_intent_spill");
  TxnBufferConfig cfg;
  cfg.spill_bytes = 512;
  cfg.max_write_bytes = 0;
  cfg.spill_dir = tmp.path.string();

  TxnWriteBuffer buf(/*txn_id=*/10, cfg);

  // Case 1: DELETE in stmt run 0 -> INSERT in stmt run 1 => UPDATE_OR_DELETE.
  ASSERT_TRUE(buf.BufferDelete("k_del_ins").ok());
  for (int i = 0; i < 12; ++i) {
    ASSERT_TRUE(buf.BufferPut(MakePaddedKey(1000 + i), MakePaddedVal(i, 64),
                              WriteIntent::INSERT)
                    .ok());
  }
  const size_t spills_after_run0 = buf.GetStats().spill_count;
  EXPECT_GE(spills_after_run0, 1u);

  ASSERT_TRUE(
      buf.BufferPut("k_del_ins", "reinserted_v", WriteIntent::INSERT).ok());
  for (int i = 0; i < 12; ++i) {
    ASSERT_TRUE(buf.BufferPut(MakePaddedKey(2000 + i), MakePaddedVal(i, 64),
                              WriteIntent::INSERT)
                    .ok());
  }
  EXPECT_GT(buf.GetStats().spill_count, spills_after_run0);
  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());

  // Case 2: INSERT in committed run -> UPDATE_OR_DELETE in stmt run => INSERT.
  ASSERT_TRUE(buf.BufferPut("k_ins_upd", "init_v", WriteIntent::INSERT).ok());
  for (int i = 0; i < 12; ++i) {
    ASSERT_TRUE(buf.BufferPut(MakePaddedKey(3000 + i), MakePaddedVal(i, 64),
                              WriteIntent::INSERT)
                    .ok());
  }
  ASSERT_TRUE(buf.CommitStatement(2, IsolationLevel::REPEATABLE_READ).ok());

  ASSERT_TRUE(
      buf.BufferPut("k_ins_upd", "updated_v", WriteIntent::UPDATE_OR_DELETE)
          .ok());
  for (int i = 0; i < 12; ++i) {
    ASSERT_TRUE(buf.BufferPut(MakePaddedKey(4000 + i), MakePaddedVal(i, 64),
                              WriteIntent::INSERT)
                    .ok());
  }
  ASSERT_TRUE(buf.CommitStatement(3, IsolationLevel::REPEATABLE_READ).ok());

  std::optional<WriteIntent> del_ins_intent;
  std::optional<WriteIntent> ins_upd_intent;
  ASSERT_TRUE(buf.ForEachCommittedWrite([&](std::string_view key,
                                            const WriteEntry& entry,
                                            std::optional<uint64_t>) -> bool {
                   if (key == "k_del_ins") {
                     EXPECT_FALSE(entry.is_delete);
                     EXPECT_EQ(entry.value, "reinserted_v");
                     del_ins_intent = entry.intent;
                   } else if (key == "k_ins_upd") {
                     EXPECT_FALSE(entry.is_delete);
                     EXPECT_EQ(entry.value, "updated_v");
                     ins_upd_intent = entry.intent;
                   }
                   return true;
                 })
                  .ok());
  EXPECT_EQ(del_ins_intent, WriteIntent::UPDATE_OR_DELETE);
  EXPECT_EQ(ins_upd_intent, WriteIntent::INSERT);

  buf.Clear();
  EXPECT_EQ(CountSpillFiles(tmp.path), 0u);
}

TEST(TxnWriteBufferTest,
     SpilledSavepointRollbackRestoresRocksDbVisibilityAndWatermark) {
  ScopedTempDir tmp("rocksql_twb_sp_spill");
  TxnBufferConfig cfg;
  cfg.spill_bytes = 512;
  cfg.max_write_bytes = 0;
  cfg.spill_dir = tmp.path.string();

  // Part A: Savepoint on empty buffer + spilled post-savepoint writes + inner
  // shadowed savepoint -> rollback restores Empty() == true, ERASED hides
  // spilled keys, EstimatedWriteBytes() == 0, MinWriteConflictTs() == MAX.
  {
    TxnWriteBuffer buf(/*txn_id=*/11, cfg);
    buf.Savepoint("sp");
    for (int i = 0; i < 25; ++i) {
      ASSERT_TRUE(buf.BufferPut(MakePaddedKey(i), MakePaddedVal(i, 96),
                                WriteIntent::INSERT)
                      .ok());
    }
    ASSERT_TRUE(buf.CommitStatement(10, IsolationLevel::READ_COMMITTED).ok());
    EXPECT_EQ(buf.MinWriteConflictTs(), 10u);
    EXPECT_TRUE(buf.HasSpilledData());

    // Shadow "sp" with an inner savepoint of the same name and overwrite keys.
    buf.Savepoint("sp");
    for (int i = 0; i < 25; ++i) {
      ASSERT_TRUE(buf.BufferPut(MakePaddedKey(i), MakePaddedVal(i + 500, 96),
                                WriteIntent::UPDATE_OR_DELETE)
                      .ok());
    }
    ASSERT_TRUE(buf.CommitStatement(20, IsolationLevel::READ_COMMITTED).ok());

    // Roll back inner "sp": outer keys at ts=10 remain intact.
    ASSERT_TRUE(buf.RollbackToSavepoint("sp").ok());
    EXPECT_EQ(buf.CommittedCount(), 25u);
    EXPECT_EQ(buf.MinWriteConflictTs(), 10u);
    EXPECT_EQ(buf.FindCommitted(MakePaddedKey(3)).value()->value,
              MakePaddedVal(3, 96));

    // Release inner "sp", then roll back outer "sp": everything vanishes.
    ASSERT_TRUE(buf.ReleaseSavepoint("sp").ok());
    ASSERT_TRUE(buf.RollbackToSavepoint("sp").ok());
    EXPECT_TRUE(buf.Empty());
    EXPECT_EQ(buf.CommittedCount(), 0u);
    EXPECT_EQ(buf.EstimatedWriteBytes(), 0u);
    EXPECT_EQ(buf.MinWriteConflictTs(), std::numeric_limits<uint64_t>::max());
    EXPECT_FALSE(buf.FindCommitted(MakePaddedKey(3)).value().has_value());
    EXPECT_FALSE(buf.NewCommittedIterator("", "").Valid());
    size_t visited = 0;
    ASSERT_TRUE(
        buf.ForEachCommittedWrite([&](std::string_view, const WriteEntry&,
                                      std::optional<uint64_t>) -> bool {
             ++visited;
             return true;
           })
            .ok());
    EXPECT_EQ(visited, 0u);

    ASSERT_TRUE(buf.ReleaseSavepoint("sp").ok());
    EXPECT_EQ(buf.SavepointDepth(), 0u);
    EXPECT_EQ(buf.UndoLogSize(), 0u);
    EXPECT_EQ(CountSpillFiles(tmp.path), 0u);
  }

  // Part B: Pre-savepoint spilled keys + post-savepoint spilled new keys ->
  // ERASED hides post-savepoint keys from spilled committed runs while keeping
  // pre-savepoint keys intact, and ReleaseSavepoint() unlinks undo spill file.
  {
    TxnWriteBuffer buf(/*txn_id=*/12, cfg);
    for (int i = 0; i < 20; ++i) {
      ASSERT_TRUE(buf.BufferPut(MakePaddedKey(i), MakePaddedVal(i, 80),
                                WriteIntent::INSERT)
                      .ok());
    }
    ASSERT_TRUE(buf.CommitStatement(100, IsolationLevel::READ_COMMITTED).ok());
    const size_t pre_sp_bytes = buf.EstimatedWriteBytes();
    EXPECT_TRUE(buf.HasSpilledData());

    buf.Savepoint("outer");
    for (int i = 20; i < 50; ++i) {
      ASSERT_TRUE(buf.BufferPut(MakePaddedKey(i), MakePaddedVal(i, 80),
                                WriteIntent::INSERT)
                      .ok());
    }
    ASSERT_TRUE(buf.CommitStatement(200, IsolationLevel::READ_COMMITTED).ok());
    EXPECT_EQ(buf.CommittedCount(), 50u);

    ASSERT_TRUE(buf.RollbackToSavepoint("outer").ok());
    EXPECT_EQ(buf.CommittedCount(), 20u);
    EXPECT_EQ(buf.EstimatedWriteBytes(), pre_sp_bytes);
    EXPECT_EQ(buf.MinWriteConflictTs(), 100u);

    // Rolled-back keys must be invisible everywhere while pre-sp keys remain.
    for (int i = 0; i < 20; ++i) {
      auto got = buf.FindCommitted(MakePaddedKey(i)).value();
      ASSERT_TRUE(got.has_value());
      EXPECT_EQ(got->value, MakePaddedVal(i, 80));
    }
    for (int i = 20; i < 50; ++i) {
      EXPECT_FALSE(buf.FindCommitted(MakePaddedKey(i)).value().has_value());
    }
    {
      std::vector<std::string> iter_keys;
      auto it = buf.NewCommittedIterator("", "");
      for (; it.Valid(); it.Next()) {
        iter_keys.emplace_back(it.Key());
      }
      ASSERT_TRUE(it.status().ok());
      EXPECT_EQ(iter_keys.size(), 20u);
    }

    ASSERT_TRUE(buf.ReleaseSavepoint("outer").ok());
    EXPECT_EQ(buf.UndoLogSize(), 0u);
    // Only committed spill file may remain (undo spill file unlinked on
    // ReleaseSavepoint).
    EXPECT_LE(CountSpillFiles(tmp.path), 1u);
    buf.Clear();
    EXPECT_EQ(CountSpillFiles(tmp.path), 0u);
  }
}

TEST(TxnWriteBufferTest, ReadCommittedConflictTsPreservedAcrossSpill) {
  ScopedTempDir tmp("rocksql_twb_rc_ts_spill");
  TxnBufferConfig cfg;
  cfg.spill_bytes = 512;
  cfg.max_write_bytes = 0;
  cfg.spill_dir = tmp.path.string();

  TxnWriteBuffer buf(/*txn_id=*/13, cfg);

  // Stmt 1 at ts=100, with enough EPQ overrides to spill stmt_override_spill_,
  // including a high override (250) followed by a lower override (180) on the
  // same key across spill runs to verify max-merging.
  ASSERT_TRUE(buf.RecordReadCommittedConflictTs(MakePaddedKey(0), 250).ok());
  for (int i = 1; i <= 20; ++i) {
    ASSERT_TRUE(
        buf.RecordReadCommittedConflictTs(MakePaddedKey(i), 150 + i).ok());
  }
  ASSERT_TRUE(buf.RecordReadCommittedConflictTs(MakePaddedKey(0), 180).ok());

  for (int i = 0; i <= 25; ++i) {
    ASSERT_TRUE(buf.BufferPut(MakePaddedKey(i), MakePaddedVal(i, 80),
                              WriteIntent::UPDATE_OR_DELETE)
                    .ok());
  }
  ASSERT_TRUE(buf.CommitStatement(100, IsolationLevel::READ_COMMITTED).ok());
  EXPECT_TRUE(buf.HasSpilledData());

  // Stmt 2 at ts=300 updates keys 0..10 (must keep stmt 1 timestamps!) and
  // adds keys 26..35 (must record 300).
  for (int i = 0; i <= 10; ++i) {
    ASSERT_TRUE(buf.BufferPut(MakePaddedKey(i), MakePaddedVal(i + 1000, 80),
                              WriteIntent::UPDATE_OR_DELETE)
                    .ok());
  }
  for (int i = 26; i <= 35; ++i) {
    ASSERT_TRUE(buf.BufferPut(MakePaddedKey(i), MakePaddedVal(i, 80),
                              WriteIntent::UPDATE_OR_DELETE)
                    .ok());
  }
  ASSERT_TRUE(buf.CommitStatement(300, IsolationLevel::READ_COMMITTED).ok());

  EXPECT_EQ(buf.LookupWriteConflictTs(MakePaddedKey(0)).value(), 250u);
  EXPECT_EQ(buf.LookupWriteConflictTs(MakePaddedKey(5)).value(), 155u);
  EXPECT_EQ(buf.LookupWriteConflictTs(MakePaddedKey(22)).value(), 100u);
  EXPECT_EQ(buf.LookupWriteConflictTs(MakePaddedKey(30)).value(), 300u);

  std::map<std::string, std::optional<uint64_t>> seen_ts;
  ASSERT_TRUE(
      buf.ForEachCommittedWrite([&](std::string_view k, const WriteEntry&,
                                    std::optional<uint64_t> ts) -> bool {
           seen_ts.emplace(std::string(k), ts);
           return true;
         })
          .ok());
  EXPECT_EQ(seen_ts.size(), 36u);
  EXPECT_EQ(seen_ts.at(MakePaddedKey(0)), 250u);
  EXPECT_EQ(seen_ts.at(MakePaddedKey(12)), 162u);
  EXPECT_EQ(seen_ts.at(MakePaddedKey(25)), 100u);
  EXPECT_EQ(seen_ts.at(MakePaddedKey(35)), 300u);

  buf.Clear();
  EXPECT_EQ(CountSpillFiles(tmp.path), 0u);
}

TEST(TxnWriteBufferTest,
     HardWriteCap53400PreservesPriorStatementsAndSavepoints) {
  ScopedTempDir tmp("rocksql_twb_hard_cap");
  TxnBufferConfig cfg;
  cfg.spill_bytes = 512;
  cfg.max_write_bytes = 2048;
  cfg.spill_dir = tmp.path.string();

  TxnWriteBuffer buf(/*txn_id=*/14, cfg);

  // Stmt 1: ~900 bytes committed (spills committed_).
  for (int i = 0; i < 8; ++i) {
    ASSERT_TRUE(buf.BufferPut(MakePaddedKey(i), MakePaddedVal(i, 96),
                              WriteIntent::INSERT)
                    .ok());
  }
  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());
  const size_t after_s1_bytes = buf.EstimatedWriteBytes();
  EXPECT_LT(after_s1_bytes, cfg.max_write_bytes);

  buf.Savepoint("sp1");

  // Stmt 2: ~650 bytes more (total ~1550 <= 2048).
  for (int i = 8; i < 14; ++i) {
    ASSERT_TRUE(buf.BufferPut(MakePaddedKey(i), MakePaddedVal(i, 96),
                              WriteIntent::INSERT)
                    .ok());
  }
  ASSERT_TRUE(buf.CommitStatement(2, IsolationLevel::REPEATABLE_READ).ok());
  const size_t after_s2_bytes = buf.EstimatedWriteBytes();
  EXPECT_LT(after_s2_bytes, cfg.max_write_bytes);

  // Stmt 3: exceed max_write_bytes mid-statement (after spilling stmt_mem_).
  Status hit_cap = Status::Ok();
  for (int i = 100; i < 120; ++i) {
    hit_cap = buf.BufferPut(MakePaddedKey(i), MakePaddedVal(i, 128),
                            WriteIntent::INSERT);
    if (!hit_cap.ok()) {
      break;
    }
  }
  ASSERT_FALSE(hit_cap.ok());
  EXPECT_EQ(hit_cap.sql_state(), SqlState::CONFIGURATION_LIMIT_EXCEEDED);
  // BufferDelete also enforces the hard cap.
  Status del_cap = buf.BufferDelete(MakePaddedKey(9999));
  EXPECT_EQ(del_cap.sql_state(), SqlState::CONFIGURATION_LIMIT_EXCEEDED);

  buf.RollbackStatement();
  EXPECT_FALSE(buf.HasUncommittedStatementWrites());
  EXPECT_EQ(buf.CommittedCount(), 14u);
  EXPECT_EQ(buf.EstimatedWriteBytes(), after_s2_bytes);
  EXPECT_EQ(buf.SavepointDepth(), 1u);

  // Rolling back to sp1 frees budget for subsequent writes up to the cap.
  ASSERT_TRUE(buf.RollbackToSavepoint("sp1").ok());
  EXPECT_EQ(buf.CommittedCount(), 8u);
  EXPECT_EQ(buf.EstimatedWriteBytes(), after_s1_bytes);

  for (int i = 200; i < 206; ++i) {
    ASSERT_TRUE(buf.BufferPut(MakePaddedKey(i), MakePaddedVal(i, 96),
                              WriteIntent::INSERT)
                    .ok());
  }
  ASSERT_TRUE(buf.CommitStatement(3, IsolationLevel::REPEATABLE_READ).ok());
  EXPECT_EQ(buf.CommittedCount(), 14u);

  // Verify CommitStatement() atomic rollback if undo_total_bytes_ > 2 * cap.
  // Overwrite 3 existing keys per statement (`3 * 114 = 342` bytes, keeping
  // `committed_bytes_ + stmt_payload_bytes_ <= 1938 < 2048`) so BufferPut stays
  // under `max_write_bytes` while cumulative savepoint undo crosses `2 * cap`
  // inside CommitStatement().
  Status undo_cap_st = Status::Ok();
  size_t pre_fail_bytes = 0;
  size_t pre_fail_count = 0;
  std::string pre_fail_k0_val;
  for (int round = 0; round < 16; ++round) {
    pre_fail_bytes = buf.EstimatedWriteBytes();
    pre_fail_count = buf.CommittedCount();
    pre_fail_k0_val = buf.FindCommitted(MakePaddedKey(0)).value()->value;
    for (int i = 0; i < 3; ++i) {
      ASSERT_TRUE(buf.BufferPut(MakePaddedKey(i),
                                MakePaddedVal(round * 100 + i, 96),
                                WriteIntent::UPDATE_OR_DELETE)
                      .ok());
    }
    undo_cap_st = buf.CommitStatement(static_cast<uint64_t>(4 + round),
                                      IsolationLevel::REPEATABLE_READ);
    if (!undo_cap_st.ok()) {
      break;
    }
  }
  EXPECT_FALSE(undo_cap_st.ok());
  EXPECT_EQ(undo_cap_st.sql_state(), SqlState::CONFIGURATION_LIMIT_EXCEEDED);
  EXPECT_FALSE(buf.HasUncommittedStatementWrites());
  EXPECT_EQ(buf.CommittedCount(), pre_fail_count);
  EXPECT_EQ(buf.EstimatedWriteBytes(), pre_fail_bytes);
  EXPECT_EQ(buf.FindCommitted(MakePaddedKey(0)).value()->value,
            pre_fail_k0_val);

  buf.Clear();
  EXPECT_EQ(CountSpillFiles(tmp.path), 0u);
}

TEST(TxnWriteBufferTest, HasWritesInPrefixInMemorySavepointAndSpilled) {
  ScopedTempDir tmp("rocksql_twb_has_writes_in_prefix");
  TxnBufferConfig cfg;
  cfg.spill_bytes = 512;
  cfg.max_write_bytes = 64 * 1024;
  cfg.spill_dir = tmp.path.string();

  TxnWriteBuffer buf(/*txn_id=*/15, cfg);

  // Empty fast path.
  auto empty_res = buf.HasWritesInPrefix("tbl_a:");
  ASSERT_TRUE(empty_res.ok());
  EXPECT_FALSE(empty_res.value());

  ASSERT_TRUE(buf.BufferPut("tbl_b:001", "val1", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());
  EXPECT_FALSE(buf.HasWritesInPrefix("tbl_a:").value());
  EXPECT_TRUE(buf.HasWritesInPrefix("tbl_b:").value());

  // Savepoint rollback erases `tbl_a:` entries cleanly.
  buf.Savepoint("sp1");
  ASSERT_TRUE(buf.BufferPut("tbl_a:001", "va", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(2, IsolationLevel::REPEATABLE_READ).ok());
  EXPECT_TRUE(buf.HasWritesInPrefix("tbl_a:").value());

  ASSERT_TRUE(buf.RollbackToSavepoint("sp1").ok());
  EXPECT_FALSE(buf.HasWritesInPrefix("tbl_a:").value());
  EXPECT_TRUE(buf.HasWritesInPrefix("tbl_b:").value());

  // Force spill and verify prefix checks across spilled runs.
  for (int i = 0; i < 32; ++i) {
    ASSERT_TRUE(buf.BufferPut("tbl_c:" + std::to_string(i),
                              std::string(64, 'x'), WriteIntent::INSERT)
                    .ok());
  }
  ASSERT_TRUE(buf.CommitStatement(3, IsolationLevel::REPEATABLE_READ).ok());
  EXPECT_TRUE(buf.HasSpilledData());
  EXPECT_FALSE(buf.HasWritesInPrefix("tbl_a:").value());
  EXPECT_TRUE(buf.HasWritesInPrefix("tbl_b:").value());
  EXPECT_TRUE(buf.HasWritesInPrefix("tbl_c:").value());
  EXPECT_FALSE(buf.HasWritesInPrefix("tbl_d:").value());

  buf.Clear();
}

TEST(TxnWriteBufferTest, ForEachCommittedInPrefixInMemorySavepointAndSpilled) {
  ScopedTempDir tmp("rocksql_twb_foreach_committed_prefix");
  TxnBufferConfig cfg;
  cfg.spill_bytes = 512;
  cfg.max_write_bytes = 64 * 1024;
  cfg.spill_dir = tmp.path.string();

  TxnWriteBuffer buf(/*txn_id=*/16, cfg);

  // Committed writes visible; uncommitted `stmt_write_set_` strictly excluded
  // (Halloween safety).
  ASSERT_TRUE(buf.BufferPut("s1:01", "v1", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.BufferPut("s2:01", "v2", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(1, IsolationLevel::REPEATABLE_READ).ok());
  ASSERT_TRUE(buf.BufferPut("s1:99", "uncommitted", WriteIntent::INSERT).ok());

  auto collect = [&](std::string_view pfx) {
    std::vector<std::pair<std::string, std::string>> out;
    Status st = buf.ForEachCommittedInPrefix(
        pfx, [&](std::string_view k, const WriteEntry& e) -> Status {
          if (!e.is_delete) {
            out.emplace_back(std::string(k), e.value);
          }
          return Status::Ok();
        });
    EXPECT_TRUE(st.ok()) << st.message();
    return out;
  };

  auto s1_rows = collect("s1:");
  ASSERT_EQ(s1_rows.size(), 1u);
  EXPECT_EQ(s1_rows[0].first, "s1:01");
  EXPECT_EQ(s1_rows[0].second, "v1");

  buf.RollbackStatement();

  // Savepoint rollback hides rolled-back keys cleanly.
  buf.Savepoint("sp1");
  ASSERT_TRUE(buf.BufferPut("s1:02", "v1_sp", WriteIntent::INSERT).ok());
  ASSERT_TRUE(buf.CommitStatement(2, IsolationLevel::REPEATABLE_READ).ok());
  EXPECT_EQ(collect("s1:").size(), 2u);
  ASSERT_TRUE(buf.RollbackToSavepoint("sp1").ok());
  EXPECT_EQ(collect("s1:").size(), 1u);

  // Force spill and verify prefix scan across spilled runs returns all live
  // committed entries in ascending key order.
  for (int i = 0; i < 32; ++i) {
    char key_buf[16];
    std::snprintf(key_buf, sizeof(key_buf), "s3:%03d", i);
    ASSERT_TRUE(
        buf.BufferPut(key_buf, std::string(64, 'a'), WriteIntent::INSERT).ok());
  }
  ASSERT_TRUE(buf.CommitStatement(3, IsolationLevel::REPEATABLE_READ).ok());
  EXPECT_TRUE(buf.HasSpilledData());

  auto s3_rows = collect("s3:");
  ASSERT_EQ(s3_rows.size(), 32u);
  EXPECT_EQ(s3_rows.front().first, "s3:000");
  EXPECT_EQ(s3_rows.back().first, "s3:031");
  EXPECT_EQ(collect("s1:").size(), 1u);
  EXPECT_EQ(collect("s2:").size(), 1u);

  buf.Clear();
}
