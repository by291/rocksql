// =============================================================================
// tests/unit/ssi_manager_test.cpp — SsiManager Unit Tests
// =============================================================================
//
// Exercises all Serializable Snapshot Isolation (SSI) primitives:
//   1. Key table-ID decoding, point & half-open byte-range SIRead locks,
//      empty-lookup phantom detection, disjoint-key non-conflict, full-table
//      prefix escalation (`IsFullTablePrefixRange`), and threshold escalation.
//   2. Classic 2-transaction Write Skew across both commit orderings plus pure
//      `ValidateCommit` failure semantics (zero peer edge pollution).
//   3. 3-transaction serialization cycles across commit orderings (Patterns A,
//      B, and C, including active dooming, committed-committed abort, and
//      post-pruning `has_committed_rw_in_conflict` retention).
//   4. 3-transaction Fekete Read-Only Anomaly (both commit orderings) plus
//      negative non-conflict test when `T_ro.read_ts < T3.commit_ts`.
//   5. Post-commit retention while overlapping active SERIALIZABLE txns exist
//      and automatic pruning back to `TrackedTxnCount() == 0` when idle.
//   6. Zero-polling `AcquireSafeSnapshot`: blocking behind active RW txns,
//      unblocking on commit/abort/`UpdateTxnModes(READ_WRITE -> READ_ONLY)`,
//      retrying on unsafe commit (`min_committed_out_ts <= S`), and honoring
//      `RequestCancel` (`57014`), `statement_timeout` (`57014`), and
//      `RequestTerminate` (`57P01`).
//   7. Deterministic `Snapshot()` multiplicity and ordering (`tuple` vs
//      `relation`, active `pid` vs retained committed `pid == 0`).
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <future>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog_test_helpers.hpp"
#include "common/base/status.hpp"
#include "runtime/observability/session_activity.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/ssi_manager.hpp"
#include "txn/txn_manager.hpp"
#include "txn/txn_write_buffer.hpp"

namespace {

using namespace rocksql;

std::string MakeRowKey(uint32_t table_id, int32_t pk) {
  return KeyCodec::EncodeTableLogicalKey(
      table_id, std::vector<Value>{Value::MakeInt4(pk)});
}

std::string MakeIndexKey(uint32_t table_id, uint32_t index_id, int32_t col,
                         int32_t pk) {
  return KeyCodec::EncodeNonUniqueIndexKey(
      table_id, index_id, std::vector<Value>{Value::MakeInt4(col)},
      std::vector<bool>{false}, std::vector<Value>{Value::MakeInt4(pk)});
}

using WriteSetMap = std::unordered_map<uint32_t, std::vector<std::string>>;

WriteSetMap MakeWriteSet(uint32_t table_id, std::vector<std::string> keys) {
  WriteSetMap ws;
  ws.emplace(table_id, std::move(keys));
  return ws;
}

TEST(SsiManagerTest, IsolationCharacteristicsAndDecodeKeyTableId) {
  TxnCharacteristics default_chars;
  EXPECT_EQ(default_chars.isolation_level, IsolationLevel::REPEATABLE_READ);
  EXPECT_EQ(default_chars.access_mode, AccessMode::READ_WRITE);
  EXPECT_FALSE(default_chars.deferrable);

  TxnCharacteristics ser_def{IsolationLevel::SERIALIZABLE,
                             AccessMode::READ_ONLY, true};
  EXPECT_NE(default_chars, ser_def);
  EXPECT_EQ(ser_def, (TxnCharacteristics{IsolationLevel::SERIALIZABLE,
                                         AccessMode::READ_ONLY, true}));

  const std::string row_key = MakeRowKey(42, 7);
  const std::string idx_key = MakeIndexKey(99, 3, 10, 1);
  const std::string tbl_prefix = KeyCodec::EncodeTablePrefix(17);

  EXPECT_EQ(SsiManager::DecodeKeyTableId(row_key), 42u);
  EXPECT_EQ(SsiManager::DecodeKeyTableId(idx_key), 99u);
  EXPECT_EQ(SsiManager::DecodeKeyTableId(tbl_prefix), 17u);
  EXPECT_EQ(SsiManager::DecodeKeyTableId("k1"), 0u);
  EXPECT_EQ(SsiManager::DecodeKeyTableId(""), 0u);
}

TEST(SsiManagerTest, PointRangeMatchingPhantomDisjointAndEscalation) {
  // 1. Half-open range [k10, k20) catches k10 and k15 (phantom), ignores k05
  //    and k20 (exclusive upper bound), and supports unbounded upper ends.
  {
    SsiManager ssi;
    const std::string k05 = MakeRowKey(10, 5);
    const std::string k10 = MakeRowKey(10, 10);
    const std::string k15 = MakeRowKey(10, 15);
    const std::string k20 = MakeRowKey(10, 20);
    const std::string k25 = MakeRowKey(10, 25);

    ssi.RegisterTxn(1, 101, /*read_ts=*/1, /*declared_read_only=*/false,
                    false);
    ssi.RegisterTxn(2, 102, /*read_ts=*/1, /*declared_read_only=*/false,
                    false);
    ssi.RegisterTxn(3, 103, /*read_ts=*/1, /*declared_read_only=*/false,
                    false);

    // T1 reads range [k10, k20) and empty point k25 (phantom lookup).
    ASSERT_TRUE(ssi.OnReadRange(1, k10, k20).ok());
    ASSERT_TRUE(ssi.OnReadPoint(1, k25).ok());
    // T2 reads disjoint k05 and k20.
    ASSERT_TRUE(ssi.OnReadPoint(2, k05).ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, k20).ok());

    // T2 writes k20 (at T1's exclusive upper bound), which is disjoint from
    // T1's [k10, k20) and k25 locks, so T2 commits with zero conflicts.
    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 2, MakeWriteSet(10, {k20}), &prep2).ok());
    EXPECT_TRUE(prep2.new_in_conflicts.empty());
    ssi.FinalizeCommit(2, 2, MakeWriteSet(10, {k20}), prep2);

    // T3 inserts phantom k15 inside T1's range [k10, k20) -> T1 --rw--> T3.
    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 3, MakeWriteSet(10, {k15}), &prep3).ok());
    ASSERT_EQ(prep3.new_in_conflicts.size(), 1u);
    EXPECT_EQ(prep3.new_in_conflicts[0], 1u);
    ssi.FinalizeCommit(3, 3, MakeWriteSet(10, {k15}), prep3);

    // Now if T1 tries to commit writing k20 (causing T2 --rw--> T1 while T1
    // already has T1 --rw--> T3), Pattern A detects T2 --rw--> T1 --rw--> T3!
    SsiPreparedCommit prep1;
    Status st1 = ssi.ValidateCommit(1, 4, MakeWriteSet(10, {k20}), &prep1);
    EXPECT_FALSE(st1.ok());
    EXPECT_EQ(st1.sql_state(), SqlState::SERIALIZATION_FAILURE);

    // Aborting T1 lets T1 clean up, then all committed txns prune to 0!
    ssi.OnAbort(1);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 1b. Unbounded upper-end range [k10, "") catches keys >= k10 and ignores
  //     keys < k10.
  {
    SsiManager ssi;
    const std::string k05 = MakeRowKey(10, 5);
    const std::string k10 = MakeRowKey(10, 10);
    const std::string k50 = MakeRowKey(10, 50);

    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);
    ssi.RegisterTxn(3, 103, 1, false, false);

    ASSERT_TRUE(ssi.OnReadRange(1, k10, "").ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, k05).ok());

    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 2, MakeWriteSet(10, {k05}), &prep2).ok());
    EXPECT_TRUE(prep2.new_in_conflicts.empty());
    ssi.FinalizeCommit(2, 2, MakeWriteSet(10, {k05}), prep2);

    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 3, MakeWriteSet(10, {k50}), &prep3).ok());
    ASSERT_EQ(prep3.new_in_conflicts.size(), 1u);
    EXPECT_EQ(prep3.new_in_conflicts[0], 1u);
    ssi.FinalizeCommit(3, 3, MakeWriteSet(10, {k50}), prep3);

    ssi.OnAbort(1);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 2. Empty point lookup phantom detection: T1 probes missing k99, T2 inserts
  //    k99, T1 also wrote k01 which T2 read -> 40001!
  {
    SsiManager ssi;
    const std::string k01 = MakeRowKey(10, 1);
    const std::string k99 = MakeRowKey(10, 99);

    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(1, k99).ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, k01).ok());

    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 2, MakeWriteSet(10, {k99}), &prep2).ok());
    ssi.FinalizeCommit(2, 2, MakeWriteSet(10, {k99}), prep2);

    SsiPreparedCommit prep1;
    Status st1 = ssi.ValidateCommit(1, 3, MakeWriteSet(10, {k01}), &prep1);
    EXPECT_EQ(st1.sql_state(), SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(1);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 3. Full-table prefix scan fast-path and per-table threshold escalation
  //    (`max_pred_locks_per_table = 4`).
  {
    SsiManager ssi(/*max_pred_locks_per_table=*/4);
    const std::string t10_prefix = KeyCodec::EncodeTablePrefix(10);
    const std::string t10_upper = KeyCodec::PrefixUpperBound(t10_prefix);

    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);
    ssi.RegisterTxn(3, 103, 1, false, false);

    // T1 performs a full-table SeqScan on table 10 -> immediate single
    // relation lock.
    ASSERT_TRUE(ssi.OnReadRange(1, t10_prefix, t10_upper).ok());

    // T2 reads 3 distinct point keys (plus duplicates, which must NOT trigger
    // premature escalation) -> 3 tuple locks in Snapshot().
    const std::string k1 = MakeRowKey(10, 1);
    const std::string k2 = MakeRowKey(10, 2);
    const std::string k3 = MakeRowKey(10, 3);
    const std::string k4 = MakeRowKey(10, 4);
    const std::string k99 = MakeRowKey(10, 99);
    ASSERT_TRUE(ssi.OnReadPoint(2, k1).ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, k1).ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, k2).ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, k3).ok());

    auto snap_before = ssi.Snapshot();
    ASSERT_EQ(snap_before.size(), 4u);
    EXPECT_EQ(snap_before[0].txn_id, 1u);
    EXPECT_FALSE(snap_before[0].is_tuple_granularity);
    for (size_t i = 1; i < 4; ++i) {
      EXPECT_EQ(snap_before[i].txn_id, 2u);
      EXPECT_TRUE(snap_before[i].is_tuple_granularity);
    }

    // 4th distinct point key escalates T2's 4 tuple locks into 1 relation lock.
    ASSERT_TRUE(ssi.OnReadPoint(2, k4).ok());
    auto snap_after = ssi.Snapshot();
    ASSERT_EQ(snap_after.size(), 2u);
    EXPECT_EQ(snap_after[0].txn_id, 1u);
    EXPECT_FALSE(snap_after[0].is_tuple_granularity);
    EXPECT_EQ(snap_after[1].txn_id, 2u);
    EXPECT_FALSE(snap_after[1].is_tuple_granularity);

    // T3 writes unread k99 on table 10 -> conflicts with BOTH T1 (SeqScan)
    // and T2 (escalated table lock), but NOT with table 11.
    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 2, MakeWriteSet(10, {k99}), &prep3).ok());
    EXPECT_EQ(prep3.new_in_conflicts.size(), 2u);

    SsiPreparedCommit prep3_other_table;
    ASSERT_TRUE(ssi.ValidateCommit(3, 2,
                                   MakeWriteSet(11, {MakeRowKey(11, 99)}),
                                   &prep3_other_table)
                    .ok());
    EXPECT_TRUE(prep3_other_table.new_in_conflicts.empty());

    ssi.OnAbort(1);
    ssi.OnAbort(2);
    ssi.OnAbort(3);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }
}

TEST(SsiManagerTest, TwoTxnWriteSkewBothOrdersAndPureValidateCommit) {
  const std::string k1 = MakeRowKey(10, 1);
  const std::string k2 = MakeRowKey(10, 2);

  // Order A: T1 commits first, T2 fails ValidateCommit without polluting T1
  // or overlapping peers T3 / T4 (even before OnAbort(2) is called).
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);
    ssi.RegisterTxn(3, 103, 1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(1, k1).ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, k2).ok());
    // T3 reads k1, directly overlapping T2's soon-to-be-rejected write {k1}.
    ASSERT_TRUE(ssi.OnReadPoint(3, k1).ok());

    SsiPreparedCommit prep1;
    ASSERT_TRUE(ssi.ValidateCommit(1, 2, MakeWriteSet(10, {k2}), &prep1).ok());
    ssi.FinalizeCommit(1, 2, MakeWriteSet(10, {k2}), prep1);

    // T4 (READ ONLY at read_ts=2) also reads k1, overlapping T2's rejected
    // write {k1} while T2 holds min_committed_out_ts = 2.
    ssi.RegisterTxn(4, 104, 2, /*declared_read_only=*/true, false);
    ASSERT_TRUE(ssi.OnReadPoint(4, k1).ok());

    // T2's ValidateCommit fails 40001 and must NOT mutate T1's state, pollute
    // peer edges, or mark T2.committing = true.
    SsiPreparedCommit prep2;
    Status st2 = ssi.ValidateCommit(2, 3, MakeWriteSet(10, {k1}), &prep2);
    EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);

    // Before OnAbort(2) runs, both overlapping peers T4 and T3 must commit
    // cleanly without spurious conflicts or Fekete false aborts.
    ASSERT_TRUE(ssi.OnReadOnlyCommit(4, 2).ok());

    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 3, MakeWriteSet(10, {MakeRowKey(10, 4)}),
                                   &prep3)
                    .ok());
    EXPECT_TRUE(prep3.new_in_conflicts.empty());
    ssi.FinalizeCommit(3, 3, MakeWriteSet(10, {MakeRowKey(10, 4)}), prep3);

    ssi.OnAbort(2);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // Order B: T2 commits first, T1 fails ValidateCommit.
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(1, k1).ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, k2).ok());

    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 2, MakeWriteSet(10, {k1}), &prep2).ok());
    ssi.FinalizeCommit(2, 2, MakeWriteSet(10, {k1}), prep2);

    SsiPreparedCommit prep1;
    Status st1 = ssi.ValidateCommit(1, 3, MakeWriteSet(10, {k2}), &prep1);
    EXPECT_EQ(st1.sql_state(), SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(1);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // Read-after-first-commit 2-txn write skew: T2 reads k2 AFTER T1 committed
  // (at read_ts < T1.commit_ts), recording T2 --rw--> T1 on read.
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(1, k1).ok());
    SsiPreparedCommit prep1;
    ASSERT_TRUE(ssi.ValidateCommit(1, 2, MakeWriteSet(10, {k2}), &prep1).ok());
    ssi.FinalizeCommit(1, 2, MakeWriteSet(10, {k2}), prep1);

    ASSERT_TRUE(ssi.OnReadPoint(2, k2).ok());
    SsiPreparedCommit prep2;
    Status st2 = ssi.ValidateCommit(2, 3, MakeWriteSet(10, {k1}), &prep2);
    EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(2);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // Late-arriving active reader between ValidateCommit and FinalizeCommit is
  // reconciled inside FinalizeCommit so write skew is still caught.
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(1, k1).ok());

    SsiPreparedCommit prep1;
    ASSERT_TRUE(ssi.ValidateCommit(1, 2, MakeWriteSet(10, {k2}), &prep1).ok());
    EXPECT_TRUE(prep1.new_in_conflicts.empty());

    // T2 reads k2 right before T1.FinalizeCommit runs.
    ASSERT_TRUE(ssi.OnReadPoint(2, k2).ok());
    ssi.FinalizeCommit(1, 2, MakeWriteSet(10, {k2}), prep1);

    SsiPreparedCommit prep2;
    Status st2 = ssi.ValidateCommit(2, 3, MakeWriteSet(10, {k1}), &prep2);
    EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(2);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }
}

TEST(SsiManagerTest, ThreeTxnCyclesAcrossCommitOrdersPatternsABC) {
  const std::string k0 = MakeRowKey(10, 0);
  const std::string k1 = MakeRowKey(10, 1);
  const std::string k2 = MakeRowKey(10, 2);
  const std::string k3 = MakeRowKey(10, 3);

  // 1. Pattern A (pivot T2 commits last after T1 and T3):
  //    T1 reads k1 (writes k0); T2 reads k2 (writes k1); T3 reads k3 (writes k2).
  //    Commit order: T1 -> T3 -> T2 => T1 --rw--> T2 --rw--> T3 aborts T2.
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);
    ssi.RegisterTxn(3, 103, 1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(1, k1).ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, k2).ok());
    ASSERT_TRUE(ssi.OnReadPoint(3, k3).ok());

    SsiPreparedCommit prep1;
    ASSERT_TRUE(ssi.ValidateCommit(1, 2, MakeWriteSet(10, {k0}), &prep1).ok());
    ssi.FinalizeCommit(1, 2, MakeWriteSet(10, {k0}), prep1);

    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 3, MakeWriteSet(10, {k2}), &prep3).ok());
    ssi.FinalizeCommit(3, 3, MakeWriteSet(10, {k2}), prep3);

    SsiPreparedCommit prep2;
    Status st2 = ssi.ValidateCommit(2, 4, MakeWriteSet(10, {k1}), &prep2);
    EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(2);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 2. Pattern B (immediate abort on read after T2 & T3 already committed):
  //    T2 reads k2, T3 commits writing k2, T2 commits writing k1, then active
  //    T1 (read_ts = 1) reads k1 -> OnReadPoint immediately returns 40001 and
  //    dooms T1.
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);
    ssi.RegisterTxn(3, 103, 1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(2, k2).ok());

    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 2, MakeWriteSet(10, {k2}), &prep3).ok());
    ssi.FinalizeCommit(3, 2, MakeWriteSet(10, {k2}), prep3);

    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 3, MakeWriteSet(10, {k1}), &prep2).ok());
    ssi.FinalizeCommit(2, 3, MakeWriteSet(10, {k1}), prep2);

    Status read_st = ssi.OnReadPoint(1, k1);
    EXPECT_EQ(read_st.sql_state(), SqlState::SERIALIZATION_FAILURE);
    // Subsequent reads and ValidateCommit also stay doomed with 40001.
    EXPECT_EQ(ssi.OnReadPoint(1, k0).sql_state(),
              SqlState::SERIALIZATION_FAILURE);
    SsiPreparedCommit prep1;
    EXPECT_EQ(
        ssi.ValidateCommit(1, 4, MakeWriteSet(10, {k0}), &prep1).sql_state(),
        SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(1);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 3. Pattern C (pivot T2 commits first, leaving T1 ACTIVE, then T3 commits):
  //    T3 succeeds and dooms T1 (`txns_to_doom`), so T1 aborts 40001 on its
  //    next read or commit.
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);
    ssi.RegisterTxn(3, 103, 1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(1, k1).ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, k2).ok());

    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 2, MakeWriteSet(10, {k1}), &prep2).ok());
    ssi.FinalizeCommit(2, 2, MakeWriteSet(10, {k1}), prep2);

    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 3, MakeWriteSet(10, {k2}), &prep3).ok());
    ASSERT_EQ(prep3.txns_to_doom.size(), 1u);
    EXPECT_EQ(prep3.txns_to_doom[0], 1u);
    ssi.FinalizeCommit(3, 3, MakeWriteSet(10, {k2}), prep3);

    // T1 is doomed -> next read or ValidateCommit fails 40001.
    SsiPreparedCommit prep1;
    EXPECT_EQ(
        ssi.ValidateCommit(1, 4, MakeWriteSet(10, {k3}), &prep1).sql_state(),
        SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(1);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 4. Pattern C with T1 already COMMITTED before T3 commits -> T3 aborts 40001.
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);
    ssi.RegisterTxn(3, 103, 1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(1, k1).ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, k2).ok());

    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 2, MakeWriteSet(10, {k1}), &prep2).ok());
    ssi.FinalizeCommit(2, 2, MakeWriteSet(10, {k1}), prep2);

    // T1 commits writing k0 cleanly (T3 has not committed yet).
    SsiPreparedCommit prep1;
    ASSERT_TRUE(ssi.ValidateCommit(1, 3, MakeWriteSet(10, {k0}), &prep1).ok());
    ssi.FinalizeCommit(1, 3, MakeWriteSet(10, {k0}), prep1);

    // Now T3 tries to commit writing k2 -> T1 and T2 are both committed!
    SsiPreparedCommit prep3;
    Status st3 = ssi.ValidateCommit(3, 4, MakeWriteSet(10, {k2}), &prep3);
    EXPECT_EQ(st3.sql_state(), SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(3);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 5. Pattern C when committed T1 was ALREADY pruned while T2 remained retained:
  //    `T2.has_committed_rw_in_conflict` still catches T3!
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(1, k1).ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, k2).ok());

    // T1 commits first (ts = 2).
    SsiPreparedCommit prep1;
    ASSERT_TRUE(ssi.ValidateCommit(1, 2, MakeWriteSet(10, {k0}), &prep1).ok());
    ssi.FinalizeCommit(1, 2, MakeWriteSet(10, {k0}), prep1);

    // T3 starts at read_ts = 2 (after T1 finished, before T2 commits).
    ssi.RegisterTxn(3, 103, 2, false, false);

    // T2 commits (ts = 3): T1 --rw--> T2 sets `T2.has_committed_rw_in_conflict`
    // and CleanupCommittedLocked prunes T1 (finished_at = 2 <= min_active = 2),
    // retaining ONLY T2 (finished_at = 3 > 2) and active T3!
    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 3, MakeWriteSet(10, {k1}), &prep2).ok());
    ssi.FinalizeCommit(2, 3, MakeWriteSet(10, {k1}), prep2);
    EXPECT_EQ(ssi.TrackedTxnCount(), 2u);

    // T3 writes k2 -> T2 --rw--> T3 triggers Pattern C via
    // `T2.has_committed_rw_in_conflict` -> 40001!
    SsiPreparedCommit prep3;
    Status st3 = ssi.ValidateCommit(3, 4, MakeWriteSet(10, {k2}), &prep3);
    EXPECT_EQ(st3.sql_state(), SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(3);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }
}

TEST(SsiManagerTest, FeketeReadOnlyAnomalyAndNonConflictOptimization) {
  const std::string kx = MakeRowKey(10, 1);
  const std::string ky = MakeRowKey(10, 2);

  // Case 1: T_ro commits BEFORE T2 commits -> T2 aborts with 40001.
  //   T2 (read_ts=1) reads x, writes y.
  //   T3 (read_ts=1) writes x and commits at ts=2 (creating T2 --rw--> T3).
  //   T_ro (read_ts=2 >= T3.commit_ts) reads x and y, then commits via
  //   OnReadOnlyCommit.
  {
    SsiManager ssi;
    ssi.RegisterTxn(2, 102, /*read_ts=*/1, false, false);
    ssi.RegisterTxn(3, 103, /*read_ts=*/1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(2, kx).ok());

    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 2, MakeWriteSet(10, {kx}), &prep3).ok());
    ssi.FinalizeCommit(3, 2, MakeWriteSet(10, {kx}), prep3);

    // T_ro starts at read_ts = 2 (observes T3's commit).
    ssi.RegisterTxn(/*txn_id=*/10, 110, /*read_ts=*/2,
                    /*declared_read_only=*/true, false);
    ASSERT_TRUE(ssi.OnReadPoint(10, kx).ok());
    ASSERT_TRUE(ssi.OnReadPoint(10, ky).ok());
    ASSERT_TRUE(ssi.OnReadOnlyCommit(10, /*current_global_ts=*/2).ok());

    // T_ro must remain retained while T2 (read_ts = 1 < 2) is active.
    EXPECT_EQ(ssi.TrackedTxnCount(), 3u);

    // T2 attempts to commit writing y -> T_ro --rw--> T2 --rw--> T3 -> 40001!
    SsiPreparedCommit prep2;
    Status st2 = ssi.ValidateCommit(2, 3, MakeWriteSet(10, {ky}), &prep2);
    EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(2);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // Case 2: T2 commits BEFORE T_ro finishes reading y -> T_ro aborts 40001.
  {
    SsiManager ssi;
    ssi.RegisterTxn(2, 102, /*read_ts=*/1, false, false);
    ssi.RegisterTxn(3, 103, /*read_ts=*/1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(2, kx).ok());

    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 2, MakeWriteSet(10, {kx}), &prep3).ok());
    ssi.FinalizeCommit(3, 2, MakeWriteSet(10, {kx}), prep3);

    ssi.RegisterTxn(/*txn_id=*/10, 110, /*read_ts=*/2,
                    /*declared_read_only=*/true, false);
    ASSERT_TRUE(ssi.OnReadPoint(10, kx).ok());

    // T2 commits writing y (ts = 3) before T_ro reads y.
    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 3, MakeWriteSet(10, {ky}), &prep2).ok());
    ssi.FinalizeCommit(2, 3, MakeWriteSet(10, {ky}), prep2);

    // Now T_ro reads y -> Pattern B catches T_ro --rw--> T2 --rw--> T3!
    Status ro_read = ssi.OnReadPoint(10, ky);
    EXPECT_EQ(ro_read.sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(ssi.OnReadOnlyCommit(10, 3).sql_state(),
              SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // Case 3 (Negative non-conflict): T_ro has `read_ts = 1 < T3.commit_ts = 2`,
  // so T_ro cannot see T3's writes -> NO false 40001 in either commit order!
  {
    // Subcase 3a: T_ro commits first, then T2 commits.
    SsiManager ssi;
    ssi.RegisterTxn(2, 102, /*read_ts=*/1, false, false);
    ssi.RegisterTxn(3, 103, /*read_ts=*/1, false, false);
    ssi.RegisterTxn(10, 110, /*read_ts=*/1, /*declared_read_only=*/true,
                    false);

    ASSERT_TRUE(ssi.OnReadPoint(2, kx).ok());
    ASSERT_TRUE(ssi.OnReadPoint(10, kx).ok());
    ASSERT_TRUE(ssi.OnReadPoint(10, ky).ok());

    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 2, MakeWriteSet(10, {kx}), &prep3).ok());
    ssi.FinalizeCommit(3, 2, MakeWriteSet(10, {kx}), prep3);

    ASSERT_TRUE(ssi.OnReadOnlyCommit(10, 2).ok());

    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 3, MakeWriteSet(10, {ky}), &prep2).ok());
    ssi.FinalizeCommit(2, 3, MakeWriteSet(10, {ky}), prep2);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);

    // Subcase 3b: T2 commits first, then T_ro reads y and commits read-only.
    ssi.RegisterTxn(22, 122, /*read_ts=*/10, false, false);
    ssi.RegisterTxn(23, 123, /*read_ts=*/10, false, false);
    ssi.RegisterTxn(30, 130, /*read_ts=*/10, /*declared_read_only=*/true,
                    false);

    ASSERT_TRUE(ssi.OnReadPoint(22, kx).ok());

    SsiPreparedCommit prep23;
    ASSERT_TRUE(
        ssi.ValidateCommit(23, 11, MakeWriteSet(10, {kx}), &prep23).ok());
    ssi.FinalizeCommit(23, 11, MakeWriteSet(10, {kx}), prep23);

    SsiPreparedCommit prep22;
    ASSERT_TRUE(
        ssi.ValidateCommit(22, 12, MakeWriteSet(10, {ky}), &prep22).ok());
    ssi.FinalizeCommit(22, 12, MakeWriteSet(10, {ky}), prep22);

    ASSERT_TRUE(ssi.OnReadPoint(30, ky).ok());
    ASSERT_TRUE(ssi.OnReadOnlyCommit(30, 12).ok());
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }
}

TEST(SsiManagerTest, ValidateCommitFinalizeCommitReadOnlyWindow) {
  const std::string kx = MakeRowKey(10, 1);
  const std::string ky = MakeRowKey(10, 2);

  // 1. Exact Fekete window interleaving:
  //    T3 commits x at ts=2 while T2 (read_ts=1) already read x.
  //    T2 passes ValidateCommit (ts=3, writing y) and is in RocksDB WriteBatch.
  //    During that window:
  //      - R_ro (read_ts=2 >= T3.commit_ts) reads x/y and calls
  //        OnReadOnlyCommit -> MUST abort with 40001!
  //      - R_ro_early (read_ts=1 < T3.commit_ts) reads y and calls
  //        OnReadOnlyCommit -> MUST commit cleanly (cannot observe T3)!
  {
    SsiManager ssi;
    ssi.RegisterTxn(2, 102, /*read_ts=*/1, false, false);
    ssi.RegisterTxn(3, 103, /*read_ts=*/1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(2, kx).ok());

    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 2, MakeWriteSet(10, {kx}), &prep3).ok());
    ssi.FinalizeCommit(3, 2, MakeWriteSet(10, {kx}), prep3);

    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 3, MakeWriteSet(10, {ky}), &prep2).ok());

    // Concurrent R_ro observing T3 (read_ts=2) reads y & commits read-only
    // before T2.FinalizeCommit() executes -> caught by committing-window check!
    ssi.RegisterTxn(10, 110, /*read_ts=*/2, /*declared_read_only=*/true,
                    false);
    ASSERT_TRUE(ssi.OnReadPoint(10, kx).ok());
    ASSERT_TRUE(ssi.OnReadPoint(10, ky).ok());
    Status ro_st = ssi.OnReadOnlyCommit(10, /*current_global_ts=*/2);
    EXPECT_EQ(ro_st.sql_state(), SqlState::SERIALIZATION_FAILURE);

    // Concurrent R_ro_early (read_ts=1 < T2.min_committed_out_ts=2) commits
    // cleanly during the same window.
    ssi.RegisterTxn(11, 111, /*read_ts=*/1, /*declared_read_only=*/true,
                    false);
    ASSERT_TRUE(ssi.OnReadPoint(11, ky).ok());
    ASSERT_TRUE(ssi.OnReadOnlyCommit(11, /*current_global_ts=*/2).ok());

    ssi.FinalizeCommit(2, 3, MakeWriteSet(10, {ky}), prep2);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 2. Simulated WriteBatch I/O failure after ValidateCommit: OnAbort(T2)
  //    clears `committing` cleanly so a subsequent R_ro commits cleanly.
  {
    SsiManager ssi;
    ssi.RegisterTxn(2, 102, /*read_ts=*/1, false, false);
    ssi.RegisterTxn(3, 103, /*read_ts=*/1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(2, kx).ok());

    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 2, MakeWriteSet(10, {kx}), &prep3).ok());
    ssi.FinalizeCommit(3, 2, MakeWriteSet(10, {kx}), prep3);

    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 3, MakeWriteSet(10, {ky}), &prep2).ok());

    // Simulate RocksDB WriteBatch failure -> TxnManager aborts T2.
    ssi.OnAbort(2);

    ssi.RegisterTxn(10, 110, /*read_ts=*/2, /*declared_read_only=*/true,
                    false);
    ASSERT_TRUE(ssi.OnReadPoint(10, kx).ok());
    ASSERT_TRUE(ssi.OnReadPoint(10, ky).ok());
    ASSERT_TRUE(ssi.OnReadOnlyCommit(10, /*current_global_ts=*/2).ok());
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }
}

TEST(SsiManagerTest, PostCommitRetentionAndAutomaticPruning) {
  SsiManager ssi;
  const std::string k1 = MakeRowKey(20, 1);
  const std::string k2 = MakeRowKey(20, 2);

  // T1 commits at ts = 2 while active T2 (read_ts = 1) overlaps it.
  ssi.RegisterTxn(1, 201, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(2, 202, /*read_ts=*/1, false, false);
  ASSERT_TRUE(ssi.OnReadPoint(1, k1).ok());

  SsiPreparedCommit prep1;
  ASSERT_TRUE(ssi.ValidateCommit(1, 2, MakeWriteSet(20, {k2}), &prep1).ok());
  ssi.FinalizeCommit(1, 2, MakeWriteSet(20, {k2}), prep1);

  // T1 is retained with session_pid = 0; T2 remains active with pid = 202.
  EXPECT_EQ(ssi.TrackedTxnCount(), 2u);
  auto snap = ssi.Snapshot();
  ASSERT_EQ(snap.size(), 1u);
  EXPECT_EQ(snap[0].txn_id, 1u);
  EXPECT_EQ(snap[0].session_pid, 0u);
  EXPECT_EQ(snap[0].table_id, 20u);
  EXPECT_TRUE(snap[0].is_tuple_granularity);

  // T3 starts at read_ts = 2 (cannot overlap T1 which finished at 2) as a
  // default RW transaction that only reads before committing read-only, then
  // T2 aborts -> min_active_read_ts advances from 1 to 2, immediately pruning
  // T1 while keeping active T3 and its SIRead lock!
  ssi.RegisterTxn(3, 203, /*read_ts=*/2, /*declared_read_only=*/false, false);
  ASSERT_TRUE(ssi.OnReadPoint(3, k2).ok());
  EXPECT_EQ(ssi.TrackedTxnCount(), 3u);

  ssi.OnAbort(2);
  EXPECT_EQ(ssi.TrackedTxnCount(), 1u);
  snap = ssi.Snapshot();
  ASSERT_EQ(snap.size(), 1u);
  EXPECT_EQ(snap[0].txn_id, 3u);
  EXPECT_EQ(snap[0].session_pid, 203u);

  // T3 commits read-only at global_ts = 2 with zero remaining active txns ->
  // everything prunes to 0!
  ASSERT_TRUE(ssi.OnReadOnlyCommit(3, 2).ok());
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  EXPECT_TRUE(ssi.Snapshot().empty());
}

TEST(SsiManagerTest, AcquireSafeSnapshotZeroPollingWaitRetryAndInterrupts) {
  // 1. Blocks behind active RW txn until commit; marks exempt & prunes to 0.
  {
    SsiManager ssi;
    std::atomic<uint64_t> global_ts{10};
    ssi.RegisterTxnWithSnapshot(1, 301, /*declared_read_only=*/false, false,
                                [&]() { return global_ts.load(); });
    ssi.RegisterTxnWithSnapshot(2, 302, /*declared_read_only=*/true, true,
                                [&]() { return global_ts.load(); });

    std::promise<void> entered_wait;
    std::atomic<uint64_t> pinned_ts{0};
    std::atomic<bool> done{false};
    std::thread waiter([&]() {
      entered_wait.set_value();
      Status st = ssi.AcquireSafeSnapshot(2, nullptr, [&]() {
        const uint64_t s = global_ts.load();
        pinned_ts.store(s, std::memory_order_release);
        return s;
      });
      EXPECT_TRUE(st.ok()) << st.message();
      done.store(true, std::memory_order_release);
    });

    entered_wait.get_future().wait();
    // Wait deterministically until `pin_snapshot_fn` has run inside `state_->mu`.
    while (pinned_ts.load(std::memory_order_acquire) == 0) {
      std::this_thread::yield();
    }
    EXPECT_FALSE(done.load(std::memory_order_acquire));

    const std::string k1 = MakeRowKey(10, 1);
    SsiPreparedCommit prep1;
    ASSERT_TRUE(ssi.ValidateCommit(1, 11, MakeWriteSet(10, {k1}), &prep1).ok());
    global_ts.store(11, std::memory_order_release);
    ssi.FinalizeCommit(1, 11, MakeWriteSet(10, {k1}), prep1);

    waiter.join();
    EXPECT_TRUE(done.load(std::memory_order_acquire));
    EXPECT_EQ(pinned_ts.load(), 10u);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 2. Unblocks immediately on active RW txn abort.
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 301, 5, false, false);
    ssi.RegisterTxn(2, 302, 5, true, true);

    std::atomic<bool> sampled{false};
    std::thread waiter([&]() {
      Status st = ssi.AcquireSafeSnapshot(2, nullptr, [&]() {
        sampled.store(true, std::memory_order_release);
        return uint64_t{5};
      });
      EXPECT_TRUE(st.ok());
    });

    while (!sampled.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }

    const auto t0 = std::chrono::steady_clock::now();
    ssi.OnAbort(1);
    waiter.join();
    EXPECT_LT(std::chrono::steady_clock::now() - t0,
              std::chrono::milliseconds(2000));
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 3. Unblocks immediately when waited-on RW txn switches to READ_ONLY via
  //    UpdateTxnModes(READ_WRITE -> READ_ONLY).
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 301, 5, /*declared_read_only=*/false, false);
    ssi.RegisterTxn(2, 302, 5, /*declared_read_only=*/true, true);

    std::atomic<bool> sampled{false};
    std::thread waiter([&]() {
      Status st = ssi.AcquireSafeSnapshot(2, nullptr, [&]() {
        sampled.store(true, std::memory_order_release);
        return uint64_t{5};
      });
      EXPECT_TRUE(st.ok());
    });

    while (!sampled.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }

    const auto t0 = std::chrono::steady_clock::now();
    ssi.UpdateTxnModes(1, /*declared_read_only=*/true, /*deferrable=*/false);
    waiter.join();
    EXPECT_LT(std::chrono::steady_clock::now() - t0,
              std::chrono::milliseconds(2000));
    ssi.OnAbort(1);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 4. Retries with a fresh snapshot `S` when a waited-on RW txn commits with
  //    `min_committed_out_ts <= S`.
  {
    SsiManager ssi;
    const std::string k1 = MakeRowKey(10, 1);
    const std::string k2 = MakeRowKey(10, 2);
    std::atomic<uint64_t> global_ts{1};

    // T_older (ts = 2) writes k1 while T_rw (read_ts = 1) reads k1 -> T_rw
    // acquires `min_committed_out_ts = 2`.
    ssi.RegisterTxn(1, 301, 1, false, false);  // T_older
    ssi.RegisterTxn(2, 302, 1, false, false);  // T_rw
    ASSERT_TRUE(ssi.OnReadPoint(2, k1).ok());

    SsiPreparedCommit prep1;
    ASSERT_TRUE(ssi.ValidateCommit(1, 2, MakeWriteSet(10, {k1}), &prep1).ok());
    global_ts.store(2, std::memory_order_release);
    ssi.FinalizeCommit(1, 2, MakeWriteSet(10, {k1}), prep1);

    // Deferrable reader D samples S = 2 and waits on T_rw.
    ssi.RegisterTxn(3, 303, 2, true, true);
    std::atomic<int> sample_calls{0};
    std::atomic<uint64_t> final_pinned_s{0};

    std::thread waiter([&]() {
      Status st = ssi.AcquireSafeSnapshot(3, nullptr, [&]() {
        sample_calls.fetch_add(1, std::memory_order_release);
        const uint64_t s = global_ts.load(std::memory_order_acquire);
        final_pinned_s.store(s, std::memory_order_release);
        return s;
      });
      EXPECT_TRUE(st.ok()) << st.message();
    });

    while (sample_calls.load(std::memory_order_acquire) < 1) {
      std::this_thread::yield();
    }

    // Commit T_rw at ts = 3 with `min_committed_out_ts = 2 <= S (2)`.
    // Waiter must wake, detect unsafe commit, retry with S = 3, and succeed!
    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 3, MakeWriteSet(10, {k2}), &prep2).ok());
    global_ts.store(3, std::memory_order_release);
    ssi.FinalizeCommit(2, 3, MakeWriteSet(10, {k2}), prep2);

    waiter.join();
    EXPECT_GE(sample_calls.load(), 2);
    EXPECT_EQ(final_pinned_s.load(), 3u);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 5. Honors RequestCancel (57014), statement_timeout (57014), and
  //    RequestTerminate (57P01), waking immediately without polling.
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 301, 1, false, false);  // Active blocker

    // 5a. RequestCancel -> 57014
    {
      SessionActivity activity(302);
      activity.BeginStatementExecution(/*statement_timeout_ms=*/0);
      ssi.RegisterTxn(2, 302, 1, true, true);

      std::atomic<bool> sampled{false};
      Status wait_status = Status::Ok();
      std::thread waiter([&]() {
        wait_status = ssi.AcquireSafeSnapshot(2, &activity, [&]() {
          sampled.store(true, std::memory_order_release);
          return uint64_t{1};
        });
      });

      while (!sampled.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      // Yield briefly to let waiter reach cv.wait() before sending cancel.
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      const auto t0 = std::chrono::steady_clock::now();
      activity.RequestCancel();
      waiter.join();
      EXPECT_LT(std::chrono::steady_clock::now() - t0,
                std::chrono::milliseconds(2000));
      EXPECT_EQ(wait_status.sql_state(), SqlState::QUERY_CANCELED);
      activity.EndStatementExecution();
      ssi.OnAbort(2);
    }

    // 5b. statement_timeout -> 57014
    {
      SessionActivity activity(303);
      activity.BeginStatementExecution(/*statement_timeout_ms=*/40);
      ssi.RegisterTxn(3, 303, 1, true, true);

      const auto t0 = std::chrono::steady_clock::now();
      Status wait_status = ssi.AcquireSafeSnapshot(
          3, &activity, []() { return uint64_t{1}; });
      const auto elapsed = std::chrono::steady_clock::now() - t0;
      EXPECT_EQ(wait_status.sql_state(), SqlState::QUERY_CANCELED);
      EXPECT_LT(elapsed, std::chrono::milliseconds(2000));
      activity.EndStatementExecution();
      ssi.OnAbort(3);
    }

    // 5c. RequestTerminate -> 57P01
    {
      SessionActivity activity(304);
      activity.BeginStatementExecution(/*statement_timeout_ms=*/0);
      ssi.RegisterTxn(4, 304, 1, true, true);

      std::atomic<bool> sampled{false};
      Status wait_status = Status::Ok();
      std::thread waiter([&]() {
        wait_status = ssi.AcquireSafeSnapshot(4, &activity, [&]() {
          sampled.store(true, std::memory_order_release);
          return uint64_t{1};
        });
      });

      while (!sampled.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      const auto t0 = std::chrono::steady_clock::now();
      activity.RequestTerminate();
      waiter.join();
      EXPECT_LT(std::chrono::steady_clock::now() - t0,
                std::chrono::milliseconds(2000));
      EXPECT_EQ(wait_status.sql_state(), SqlState::ADMIN_SHUTDOWN);
      activity.EndStatementExecution();
      ssi.OnAbort(4);
    }

    // 5d. Precedence: 57P01 (ADMIN_SHUTDOWN) wins over 57014 (QUERY_CANCELED)
    //     when both RequestCancel / expired statement_timeout AND
    //     RequestTerminate are active.
    {
      // Cancel + Terminate
      SessionActivity cancel_term(305);
      cancel_term.BeginStatementExecution(/*statement_timeout_ms=*/0);
      ssi.RegisterTxn(5, 305, 1, true, true);
      cancel_term.RequestCancel();
      cancel_term.RequestTerminate();
      Status st1 = ssi.AcquireSafeSnapshot(5, &cancel_term,
                                           []() { return uint64_t{1}; });
      EXPECT_EQ(st1.sql_state(), SqlState::ADMIN_SHUTDOWN);
      cancel_term.EndStatementExecution();
      ssi.OnAbort(5);

      // Expired statement_timeout + Terminate
      SessionActivity timeout_term(306);
      timeout_term.BeginStatementExecution(/*statement_timeout_ms=*/5);
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      timeout_term.RequestTerminate();
      ssi.RegisterTxn(6, 306, 1, true, true);
      Status st2 = ssi.AcquireSafeSnapshot(6, &timeout_term,
                                           []() { return uint64_t{1}; });
      EXPECT_EQ(st2.sql_state(), SqlState::ADMIN_SHUTDOWN);
      timeout_term.EndStatementExecution();
      ssi.OnAbort(6);
    }

    ssi.OnAbort(1);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }
}

TEST(SsiManagerTest, SnapshotMultiplicityAndDeterministicSorting) {
  SsiManager ssi;

  // Register out of txn_id order (20, then 10) across multiple tables and
  // synthetic table_id = 0 (which must be omitted from Snapshot()).
  ssi.RegisterTxn(20, 420, 1, false, false);
  ssi.RegisterTxn(10, 410, 1, false, false);

  ASSERT_TRUE(ssi.OnReadPoint(20, "synthetic_key").ok());
  ASSERT_TRUE(ssi.OnReadPoint(20, MakeRowKey(102, 1)).ok());
  ASSERT_TRUE(ssi.OnReadRange(20, MakeRowKey(101, 5), MakeRowKey(101, 10)).ok());
  ASSERT_TRUE(ssi.OnReadPoint(20, MakeRowKey(101, 2)).ok());

  ASSERT_TRUE(ssi.OnReadPoint(10, MakeRowKey(102, 9)).ok());
  ASSERT_TRUE(
      ssi.OnReadRange(10, KeyCodec::EncodeTablePrefix(101),
                      KeyCodec::PrefixUpperBound(
                          KeyCodec::EncodeTablePrefix(101)))
          .ok());

  // Commit txn 10 read-only while txn 20 stays active -> txn 10 is retained
  // with session_pid = 0 while txn 20 keeps session_pid = 420.
  ASSERT_TRUE(ssi.OnReadOnlyCommit(10, 2).ok());

  const std::vector<SsiLockSnapshotEntry> snap = ssi.Snapshot();
  ASSERT_EQ(snap.size(), 5u);

  // Expected deterministic sort by `(txn_id, table_id, is_tuple_granularity)`:
  //   0: (10, pid=0,   table=101, tuple=false [relation SeqScan])
  //   1: (10, pid=0,   table=102, tuple=true  [point])
  //   2: (20, pid=420, table=101, tuple=false [range])
  //   3: (20, pid=420, table=101, tuple=true  [point])
  //   4: (20, pid=420, table=102, tuple=true  [point])
  EXPECT_EQ(snap[0].txn_id, 10u);
  EXPECT_EQ(snap[0].session_pid, 0u);
  EXPECT_EQ(snap[0].table_id, 101u);
  EXPECT_FALSE(snap[0].is_tuple_granularity);

  EXPECT_EQ(snap[1].txn_id, 10u);
  EXPECT_EQ(snap[1].session_pid, 0u);
  EXPECT_EQ(snap[1].table_id, 102u);
  EXPECT_TRUE(snap[1].is_tuple_granularity);

  EXPECT_EQ(snap[2].txn_id, 20u);
  EXPECT_EQ(snap[2].session_pid, 420u);
  EXPECT_EQ(snap[2].table_id, 101u);
  EXPECT_FALSE(snap[2].is_tuple_granularity);

  EXPECT_EQ(snap[3].txn_id, 20u);
  EXPECT_EQ(snap[3].session_pid, 420u);
  EXPECT_EQ(snap[3].table_id, 101u);
  EXPECT_TRUE(snap[3].is_tuple_granularity);

  EXPECT_EQ(snap[4].txn_id, 20u);
  EXPECT_EQ(snap[4].session_pid, 420u);
  EXPECT_EQ(snap[4].table_id, 102u);
  EXPECT_TRUE(snap[4].is_tuple_granularity);

  ssi.OnAbort(20);
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  EXPECT_TRUE(ssi.Snapshot().empty());
}

TEST(SsiManagerTest, DroppedTableIdsConflictAndDoomedPureDdlValidateCommit) {
  const std::string k_t10 = MakeRowKey(10, 1);
  const std::string k_t11 = MakeRowKey(11, 1);
  const std::string k_t12 = MakeRowKey(12, 1);
  const std::string t10_prefix = KeyCodec::EncodeTablePrefix(10);
  const std::string t10_upper = KeyCodec::PrefixUpperBound(t10_prefix);

  // 1. dropped_table_ids conflicts with point, range, and table SIReadLocks:
  //    T1 reads k_t10 (point), T2 reads k_t11 and drops table 10 (no cf_data
  //    writes). T2 commits cleanly, then T1 writes k_t11 -> 40001!
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(1, k_t10).ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, k_t11).ok());

    SsiPreparedCommit prep2;
    ASSERT_TRUE(
        ssi.ValidateCommit(2, 2, WriteSetMap{}, &prep2, /*dropped=*/{10})
            .ok());
    ASSERT_EQ(prep2.new_in_conflicts.size(), 1u);
    EXPECT_EQ(prep2.new_in_conflicts[0], 1u);
    ssi.FinalizeCommit(2, 2, WriteSetMap{}, prep2, /*dropped=*/{10});

    SsiPreparedCommit prep1;
    Status st1 = ssi.ValidateCommit(1, 3, MakeWriteSet(11, {k_t11}), &prep1);
    EXPECT_EQ(st1.sql_state(), SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(1);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 2. Range & table-level SIReadLocks + reverse commit order (T1 writes k_t11
  //    first; T2 dropping table 10 aborts with 40001 in ValidateCommit!).
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);

    ASSERT_TRUE(
        ssi.OnReadRange(1, MakeRowKey(10, 5), MakeRowKey(10, 99)).ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, k_t11).ok());

    SsiPreparedCommit prep1;
    ASSERT_TRUE(ssi.ValidateCommit(1, 2, MakeWriteSet(11, {k_t11}), &prep1).ok());
    ssi.FinalizeCommit(1, 2, MakeWriteSet(11, {k_t11}), prep1);

    SsiPreparedCommit prep2;
    Status st2 =
        ssi.ValidateCommit(2, 3, WriteSetMap{}, &prep2, /*dropped=*/{10});
    EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(2);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 3. Post-commit CheckReadConflictsLocked & ValidateCommit->FinalizeCommit
  //    window both detect dropped_table_ids conflicts!
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 101, 1, false, false);
    ssi.RegisterTxn(2, 102, 1, false, false);
    ssi.RegisterTxn(3, 103, 1, false, false);

    // T2 reads k_t11; T3 writes k_t11 at ts=2 -> T2.min_committed_out_ts = 2.
    ASSERT_TRUE(ssi.OnReadPoint(2, k_t11).ok());
    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 2, MakeWriteSet(11, {k_t11}), &prep3).ok());
    ssi.FinalizeCommit(3, 2, MakeWriteSet(11, {k_t11}), prep3);

    // T2 passes ValidateCommit dropping table 10 (in WriteBatch window).
    SsiPreparedCommit prep2;
    ASSERT_TRUE(
        ssi.ValidateCommit(2, 3, WriteSetMap{}, &prep2, /*dropped=*/{10})
            .ok());

    // R_ro (read_ts=2 >= 2) reads k_t10 & commits read-only during window ->
    // caught by pending_dropped_table_ids!
    ssi.RegisterTxn(10, 110, 2, /*declared_read_only=*/true, false);
    ASSERT_TRUE(ssi.OnReadPoint(10, k_t10).ok());
    EXPECT_EQ(ssi.OnReadOnlyCommit(10, 2).sql_state(),
              SqlState::SERIALIZATION_FAILURE);

    ssi.FinalizeCommit(2, 3, WriteSetMap{}, prep2, /*dropped=*/{10});

    // After T2 FinalizeCommit, active T1 (read_ts=1 < T2.commit_ts=3) performs
    // full-table scan on table 10 -> CheckReadConflictsLocked hits Pattern B
    // immediately (`T1 --rw--> T2 --rw--> T3`) -> 40001!
    EXPECT_EQ(ssi.OnReadRange(1, t10_prefix, t10_upper).sql_state(),
              SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(1);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 4. Doomed SERIALIZABLE pure-DDL transaction (zero cf_data
  //    writes) fails ValidateCommit with 40001 BEFORE writing cf_meta, and
  //    non-doomed DROP TABLE transaction fails Pattern A BEFORE DeleteRange!
  {
    auto tmp =
        std::filesystem::temp_directory_path() / "rocksql_ssi_pure_ddl_test";
    std::filesystem::remove_all(tmp);
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), false);
    auto cat = Catalog::Load(eng.get(), false).value();

    // 4a. Pattern C dooms `t_ddl` after its clean read:
    //     t_ddl (read_ts=0) reads k_t11; t2 (read_ts=0) reads k_t12 and commits
    //     writing k_t11 at ts=1; t3 (read_ts=0) commits writing k_t12 at ts=2
    //     (dooming t_ddl). `t_ddl` creates a table and calls Commit -> 40001
    //     BEFORE writing cf_meta!
    auto t_ddl = mgr.Begin(IsolationLevel::SERIALIZABLE);
    auto t2 = mgr.Begin(IsolationLevel::SERIALIZABLE);
    auto t3 = mgr.Begin(IsolationLevel::SERIALIZABLE);

    EXPECT_TRUE(t_ddl->Get(k_t11).ok());
    EXPECT_TRUE(t2->Get(k_t12).ok());

    ASSERT_TRUE(t2->BufferPut(k_t11, "v2", WriteIntent::INSERT).ok());
    ASSERT_TRUE(t2->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t2.get()).ok());

    ASSERT_TRUE(t3->BufferPut(k_t12, "v3", WriteIntent::INSERT).ok());
    ASSERT_TRUE(t3->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t3.get()).ok());

    uint32_t doomed_tid = 0;
    {
      CreateTableRequest req;
      req.table_name = "should_not_persist";
      req.columns = {{0, "id", {TypeId::INT4}, false}};
      req.pk_column_names = {"id"};
      {
        doomed_tid = cat->CreateTableInTxn(req, t_ddl.get()).value()->table_id;
      }

      Status cst = mgr.Commit(t_ddl.get(), cat.get());
      EXPECT_FALSE(cst.ok());
      EXPECT_EQ(cst.sql_state(), SqlState::SERIALIZATION_FAILURE);

      // Zero cf_meta residue!
      std::string raw_meta;
      EXPECT_FALSE(eng->GetAtTimestamp(KeyCodec::EncodeMetaTableKey(doomed_tid),
                                       std::numeric_limits<uint64_t>::max(),
                                       &raw_meta)
                       .value());
      EXPECT_FALSE(cat->GetTable("public", "should_not_persist").ok());

      mgr.Abort(t_ddl.get());
    }

    // 4b. Non-doomed SERIALIZABLE DROP TABLE (zero cf_data writes) triggers
    //     Pattern A (`t_r --rw--> t_drop --rw--> t_w`) in ValidateCommit and
    //     aborts 40001 BEFORE writing DeleteRange or deleting cf_meta!
    CreateTableRequest target_req;
    target_req.table_name = "target_tbl";
    target_req.columns = {{0, "id", {TypeId::INT4}, false}};
    target_req.pk_column_names = {"id"};
    const uint32_t target_tid =
        test_helpers::TestCreateTable(cat.get(), &mgr, target_req)
            .value()
            ->table_id;
    const std::string k_target = MakeRowKey(target_tid, 1);

    auto t_drop = mgr.Begin(IsolationLevel::SERIALIZABLE);
    auto t_r = mgr.Begin(IsolationLevel::SERIALIZABLE);
    auto t_w = mgr.Begin(IsolationLevel::SERIALIZABLE);

    EXPECT_TRUE(t_drop->Get(k_t11).ok());
    EXPECT_TRUE(t_r->Get(k_target).ok());

    ASSERT_TRUE(
        t_w->BufferPut(k_t11, "v_w", WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t_w->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t_w.get()).ok());

    {
      ASSERT_TRUE(
          cat->DropTableInTxn("public", "target_tbl", false, t_drop.get())
              .ok());
      Status drop_cst = mgr.Commit(t_drop.get(), cat.get());
      EXPECT_FALSE(drop_cst.ok());
      EXPECT_EQ(drop_cst.sql_state(), SqlState::SERIALIZATION_FAILURE);

      mgr.Abort(t_drop.get());
    }

    mgr.Abort(t_r.get());

    // Table metadata must still exist intact on disk and in Catalog.
    std::string raw_target;
    EXPECT_TRUE(eng->GetAtTimestamp(KeyCodec::EncodeMetaTableKey(target_tid),
                                    std::numeric_limits<uint64_t>::max(),
                                    &raw_target)
                    .value());
    EXPECT_TRUE(cat->GetTable("public", "target_tbl").ok());

    std::filesystem::remove_all(tmp);
  }
}

TEST(SsiManagerTest, SameBatchTwoTxnWriteSkewRejectsSecondAndPreservesFirst) {
  SsiManager ssi;
  const std::string kx = MakeRowKey(10, 1);
  const std::string ky = MakeRowKey(10, 2);
  const std::string kz = MakeRowKey(10, 3);

  ssi.RegisterTxn(1, 101, /*read_ts=*/1, /*declared_read_only=*/false, false);
  ssi.RegisterTxn(2, 102, /*read_ts=*/1, /*declared_read_only=*/false, false);

  ASSERT_TRUE(ssi.OnReadPoint(1, kx).ok());
  ASSERT_TRUE(ssi.OnReadPoint(2, ky).ok());

  // T1 validates first in the batch (ts=6, writing y).
  SsiPreparedCommit prep1;
  ASSERT_TRUE(ssi.ValidateCommit(1, 6, MakeWriteSet(10, {ky}), &prep1).ok());
  ASSERT_EQ(prep1.new_in_conflicts.size(), 1u);
  EXPECT_EQ(prep1.new_in_conflicts[0], 2u);

  // Before finalizing T1, T2 attempts to validate in the same batch (ts=7,
  // writing x) -> must fail 40001 without mutating T1 or leaking T2's writes.
  SsiPreparedCommit prep2;
  Status st2 = ssi.ValidateCommit(2, 7, MakeWriteSet(10, {kx}), &prep2);
  EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);

  // T3 at read_ts=6 reading x and writing disjoint z must still pass cleanly
  // (confirming rejected T2 did not advertise pending writes).
  ssi.RegisterTxn(3, 103, /*read_ts=*/6, /*declared_read_only=*/false, false);
  ASSERT_TRUE(ssi.OnReadPoint(3, kx).ok());
  SsiPreparedCommit prep3;
  ASSERT_TRUE(ssi.ValidateCommit(3, 8, MakeWriteSet(10, {kz}), &prep3).ok());
  ssi.OnAbort(3);

  // Finalize T1 via FinalizeCommitBatch({T1}) cleanly.
  std::vector<SsiBatchCommitItem> batch;
  batch.push_back(SsiBatchCommitItem{
      /*txn_id=*/1,
      /*commit_ts=*/6,
      MakeWriteSet(10, {ky}),
      std::move(prep1),
      /*dropped_table_ids=*/{},
  });
  ssi.FinalizeCommitBatch(std::move(batch));

  // Retrying T2 now still fails 40001 against finalized T1; aborting T2 prunes
  // T1 cleanly to 0.
  SsiPreparedCommit prep2_retry;
  EXPECT_EQ(
      ssi.ValidateCommit(2, 9, MakeWriteSet(10, {kx}), &prep2_retry).sql_state(),
      SqlState::SERIALIZATION_FAILURE);
  ssi.OnAbort(2);
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
}

TEST(SsiManagerTest, SameBatchThreeTxnCyclePatternARejectsPivot) {
  SsiManager ssi;
  const std::string kx = MakeRowKey(10, 1);
  const std::string ky = MakeRowKey(10, 2);
  const std::string kz = MakeRowKey(10, 3);

  ssi.RegisterTxn(1, 101, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(2, 102, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(3, 103, /*read_ts=*/1, false, false);

  ASSERT_TRUE(ssi.OnReadPoint(1, ky).ok());
  ASSERT_TRUE(ssi.OnReadPoint(2, kz).ok());
  ASSERT_TRUE(ssi.OnReadPoint(3, kx).ok());

  // T3 validates first (ts=6, writes z) -> records pending T2 --rw--> T3.
  SsiPreparedCommit prep3;
  ASSERT_TRUE(ssi.ValidateCommit(3, 6, MakeWriteSet(10, {kz}), &prep3).ok());
  ASSERT_EQ(prep3.new_in_conflicts.size(), 1u);
  EXPECT_EQ(prep3.new_in_conflicts[0], 2u);

  // Before finalizing T3, pivot T2 validates (ts=7, writes y) -> detects
  // T1 --rw--> T2 --rw--> T3 via T3's committing state and returns 40001.
  SsiPreparedCommit prep2;
  Status st2 = ssi.ValidateCommit(2, 7, MakeWriteSet(10, {ky}), &prep2);
  EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);

  // Abort rejected T2; T1 and T3 remain intact and finalize cleanly together.
  ssi.OnAbort(2);
  SsiPreparedCommit prep1;
  ASSERT_TRUE(ssi.ValidateCommit(1, 7, MakeWriteSet(10, {kx}), &prep1).ok());

  std::vector<SsiBatchCommitItem> batch;
  batch.push_back(SsiBatchCommitItem{3, 6, MakeWriteSet(10, {kz}),
                                     std::move(prep3), {}});
  batch.push_back(SsiBatchCommitItem{1, 7, MakeWriteSet(10, {kx}),
                                     std::move(prep1), {}});
  ssi.FinalizeCommitBatch(std::move(batch));
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
}

TEST(SsiManagerTest, SameBatchPatternCDoomsAndRejectsThirdTxnInSameBatch) {
  SsiManager ssi;
  const std::string ka = MakeRowKey(10, 1);
  const std::string kb = MakeRowKey(10, 2);
  const std::string kc = MakeRowKey(10, 3);

  constexpr uint64_t kT0 = 1;
  constexpr uint64_t kT1 = 2;
  constexpr uint64_t kT2 = 3;

  ssi.RegisterTxn(kT0, 101, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(kT1, 102, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(kT2, 103, /*read_ts=*/1, false, false);

  ASSERT_TRUE(ssi.OnReadPoint(kT0, ka).ok());
  ASSERT_TRUE(ssi.OnReadPoint(kT1, kb).ok());

  // T1 validates writing a -> T0 --rw--> T1.
  SsiPreparedCommit prep1;
  ASSERT_TRUE(ssi.ValidateCommit(kT1, 6, MakeWriteSet(10, {ka}), &prep1).ok());
  ASSERT_EQ(prep1.new_in_conflicts.size(), 1u);
  EXPECT_EQ(prep1.new_in_conflicts[0], kT0);

  // T2 validates writing b -> discovers T0 --rw--> T1 --rw--> T2 across
  // committing T1 and schedules active T0 in txns_to_doom.
  SsiPreparedCommit prep2;
  ASSERT_TRUE(ssi.ValidateCommit(kT2, 7, MakeWriteSet(10, {kb}), &prep2).ok());
  ASSERT_EQ(prep2.txns_to_doom.size(), 1u);
  EXPECT_EQ(prep2.txns_to_doom[0], kT0);

  // T0 tries to commit in the same batch (even on disjoint key c) ->
  // immediately rejected 40001 via Step 0 pending-doom check.
  SsiPreparedCommit prep0;
  Status st0 = ssi.ValidateCommit(kT0, 8, MakeWriteSet(10, {kc}), &prep0);
  EXPECT_EQ(st0.sql_state(), SqlState::SERIALIZATION_FAILURE);

  ssi.OnAbort(kT0);
  std::vector<SsiBatchCommitItem> batch;
  batch.push_back(SsiBatchCommitItem{kT1, 6, MakeWriteSet(10, {ka}),
                                     std::move(prep1), {}});
  batch.push_back(SsiBatchCommitItem{kT2, 7, MakeWriteSet(10, {kb}),
                                     std::move(prep2), {}});
  ssi.FinalizeCommitBatch(std::move(batch));
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
}

TEST(SsiManagerTest, SameBatchPatternBRejectsWhenPendingOutTargetHasOutConflict) {
  SsiManager ssi;
  const std::string k1 = MakeRowKey(10, 1);
  const std::string k2 = MakeRowKey(10, 2);
  const std::string k3 = MakeRowKey(10, 3);

  ssi.RegisterTxn(3, 103, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(2, 102, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(1, 101, /*read_ts=*/1, false, false);

  // T3 already committed at ts=5 writing k3.
  SsiPreparedCommit prep3;
  ASSERT_TRUE(ssi.ValidateCommit(3, 5, MakeWriteSet(10, {k3}), &prep3).ok());
  ssi.FinalizeCommit(3, 5, MakeWriteSet(10, {k3}), prep3);

  // T2 reads k3 -> T2 --rw--> T3 (T2.min_committed_out_ts = 5).
  ASSERT_TRUE(ssi.OnReadPoint(2, k3).ok());

  // T2 passes ValidateCommit(ts=6, writes={k2}) and becomes committing.
  SsiPreparedCommit prep2;
  ASSERT_TRUE(ssi.ValidateCommit(2, 6, MakeWriteSet(10, {k2}), &prep2).ok());

  // T1 reads k2 while T2 is committing, then calls ValidateCommit(ts=7) ->
  // must reject via Pattern B on committing T2!
  ASSERT_TRUE(ssi.OnReadPoint(1, k2).ok());
  SsiPreparedCommit prep1;
  Status st1 = ssi.ValidateCommit(1, 7, MakeWriteSet(10, {k1}), &prep1);
  EXPECT_EQ(st1.sql_state(), SqlState::SERIALIZATION_FAILURE);

  ssi.OnAbort(1);
  std::vector<SsiBatchCommitItem> batch;
  batch.push_back(SsiBatchCommitItem{2, 6, MakeWriteSet(10, {k2}),
                                     std::move(prep2), {}});
  ssi.FinalizeCommitBatch(std::move(batch));
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
}

TEST(SsiManagerTest, ReadOnlyCommitCatchesFeketeAcrossSameBatchPendingChain) {
  SsiManager ssi;
  const std::string kx = MakeRowKey(10, 1);
  const std::string ky = MakeRowKey(10, 2);

  ssi.RegisterTxn(3, 103, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(2, 102, /*read_ts=*/5, false, false);

  ASSERT_TRUE(ssi.OnReadPoint(2, kx).ok());

  // T3 committing at ts=6, T2 (T2 --rw--> T3) committing at ts=7 so T2's
  // `min_committed_out_ts` is still UINT64_MAX while
  // `T2.pending_min_committed_out_ts == 6`.
  SsiPreparedCommit prep3;
  ASSERT_TRUE(ssi.ValidateCommit(3, 6, MakeWriteSet(10, {kx}), &prep3).ok());

  SsiPreparedCommit prep2;
  ASSERT_TRUE(ssi.ValidateCommit(2, 7, MakeWriteSet(10, {ky}), &prep2).ok());

  // Active RO R at read_ts=6 SIRead-locks T2's written key ky and commits
  // read-only before FinalizeCommitBatch -> caught via
  // `min(t2.min_committed_out_ts, t2.pending_min_committed_out_ts)`!
  ssi.RegisterTxn(10, 110, /*read_ts=*/6, /*declared_read_only=*/true, false);
  ASSERT_TRUE(ssi.OnReadPoint(10, ky).ok());
  Status ro_st = ssi.OnReadOnlyCommit(10, /*current_global_ts=*/6);
  EXPECT_EQ(ro_st.sql_state(), SqlState::SERIALIZATION_FAILURE);

  // An earlier RO reader R_early (read_ts=5 < 6) cannot observe T3 at ts=6
  // and commits cleanly in the same window.
  ssi.RegisterTxn(11, 111, /*read_ts=*/5, /*declared_read_only=*/true, false);
  ASSERT_TRUE(ssi.OnReadPoint(11, ky).ok());
  ASSERT_TRUE(ssi.OnReadOnlyCommit(11, /*current_global_ts=*/6).ok());

  std::vector<SsiBatchCommitItem> batch;
  batch.push_back(SsiBatchCommitItem{3, 6, MakeWriteSet(10, {kx}),
                                     std::move(prep3), {}});
  batch.push_back(SsiBatchCommitItem{2, 7, MakeWriteSet(10, {ky}),
                                     std::move(prep2), {}});
  ssi.FinalizeCommitBatch(std::move(batch));
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
}

TEST(SsiManagerTest, FinalizeCommitBatchCommitsInOrderAndPrunesOnce) {
  const std::string kx = MakeRowKey(10, 1);
  const std::string ky = MakeRowKey(10, 2);
  const std::string kz = MakeRowKey(10, 3);
  const std::string ka = MakeRowKey(10, 4);
  const std::string kb = MakeRowKey(10, 5);

  // Part A: Validates 3 chained + disjoint txns (T1 --rw--> T2, disjoint T3),
  // finalizes out of vector order to verify ascending commit_ts execution,
  // verifies edges, min_committed_out_ts, has_committed_rw_in_conflict (across
  // pruning of T1), and final pruning to 0.
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 101, /*read_ts=*/1, false, false);
    ssi.RegisterTxn(2, 102, /*read_ts=*/1, false, false);
    ssi.RegisterTxn(3, 103, /*read_ts=*/1, false, false);
    ssi.RegisterTxn(4, 104, /*read_ts=*/1, false, false);  // T_check_out
    ssi.RegisterTxn(5, 105, /*read_ts=*/6, false, false);  // T_keep
    ssi.RegisterTxn(6, 106, /*read_ts=*/6, false, false);  // T_r3

    ASSERT_TRUE(ssi.OnReadPoint(1, ky).ok());
    ASSERT_TRUE(ssi.OnReadPoint(2, kz).ok());
    ASSERT_TRUE(ssi.OnReadPoint(3, ka).ok());

    SsiPreparedCommit prep1;
    ASSERT_TRUE(ssi.ValidateCommit(1, 6, MakeWriteSet(10, {kx}), &prep1).ok());
    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 7, MakeWriteSet(10, {ky}), &prep2).ok());
    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 8, MakeWriteSet(10, {kb}), &prep3).ok());

    // Pass items unsorted by commit_ts to verify FinalizeCommitBatch sorts in
    // ascending commit_ts order before calling FinalizeCommitLocked.
    std::vector<SsiBatchCommitItem> batch;
    batch.push_back(SsiBatchCommitItem{3, 8, MakeWriteSet(10, {kb}),
                                       std::move(prep3), {}});
    batch.push_back(SsiBatchCommitItem{1, 6, MakeWriteSet(10, {kx}),
                                       std::move(prep1), {}});
    batch.push_back(SsiBatchCommitItem{2, 7, MakeWriteSet(10, {ky}),
                                       std::move(prep2), {}});
    ssi.FinalizeCommitBatch(std::move(batch));

    // T_check_out (read_ts=1) keeps all 3 committed records retained.
    EXPECT_EQ(ssi.TrackedTxnCount(), 6u);

    // T_check_out reads T1's write kx -> immediate 40001 via Pattern B, proving
    // T1 --rw--> T2 and T1.min_committed_out_ts == 7 were persisted!
    EXPECT_EQ(ssi.OnReadPoint(4, kx).sql_state(),
              SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(4);

    // Now min_active_read_ts == 6 -> T1 (finished_at=6 <= 6) is pruned while
    // T2(7), T3(8), T_keep(6), T_r3(6) remain.
    EXPECT_EQ(ssi.TrackedTxnCount(), 4u);

    // T_keep writes kz (which T2 read) -> Pattern C triggers 40001 via
    // T2.has_committed_rw_in_conflict (preserved after T1 was pruned)!
    SsiPreparedCommit prep_keep;
    EXPECT_EQ(
        ssi.ValidateCommit(5, 9, MakeWriteSet(10, {kz}), &prep_keep).sql_state(),
        SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(5);

    // T_r3 reads T3's written key kb and writes T3's read key ka -> 40001!
    ASSERT_TRUE(ssi.OnReadPoint(6, kb).ok());
    SsiPreparedCommit prep_r3;
    EXPECT_EQ(
        ssi.ValidateCommit(6, 9, MakeWriteSet(10, {ka}), &prep_r3).sql_state(),
        SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(6);

    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // Part B: With zero active txns remaining, FinalizeCommitBatch prunes all
  // batch items in one CleanupCommittedLocked pass down to TrackedTxnCount==0.
  {
    SsiManager ssi;
    ssi.RegisterTxn(11, 201, /*read_ts=*/1, false, false);
    ssi.RegisterTxn(12, 202, /*read_ts=*/1, false, false);
    ssi.RegisterTxn(13, 203, /*read_ts=*/1, false, false);

    ASSERT_TRUE(ssi.OnReadPoint(11, kx).ok());
    ASSERT_TRUE(ssi.OnReadPoint(12, ky).ok());

    SsiPreparedCommit prep11;
    ASSERT_TRUE(
        ssi.ValidateCommit(11, 6, MakeWriteSet(10, {ky}), &prep11).ok());
    SsiPreparedCommit prep12;
    ASSERT_TRUE(
        ssi.ValidateCommit(12, 7, MakeWriteSet(10, {kz}), &prep12).ok());
    SsiPreparedCommit prep13;
    ASSERT_TRUE(
        ssi.ValidateCommit(13, 8, MakeWriteSet(10, {kb}), &prep13).ok());

    std::vector<SsiBatchCommitItem> batch;
    batch.push_back(SsiBatchCommitItem{12, 7, MakeWriteSet(10, {kz}),
                                       std::move(prep12), {}});
    batch.push_back(SsiBatchCommitItem{13, 8, MakeWriteSet(10, {kb}),
                                       std::move(prep13), {}});
    batch.push_back(SsiBatchCommitItem{11, 6, MakeWriteSet(10, {ky}),
                                       std::move(prep11), {}});
    ssi.FinalizeCommitBatch(std::move(batch));

    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }
}

TEST(SsiManagerTest, CancelPendingCommitsCleansStateAndNotifiesDeferrableWaiter) {
  SsiManager ssi;
  const std::string k0 = MakeRowKey(10, 0);
  const std::string k1 = MakeRowKey(10, 1);
  const std::string k2 = MakeRowKey(10, 2);

  ssi.RegisterTxn(10, 300, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(1, 301, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(2, 302, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(3, 303, /*read_ts=*/1, /*declared_read_only=*/true,
                  /*deferrable=*/true);

  // T1 reads k0 written by T0 (ts=2) so T0 is retained while T1 & T2 are
  // active/committing.
  ASSERT_TRUE(ssi.OnReadPoint(1, k0).ok());
  SsiPreparedCommit prep0;
  ASSERT_TRUE(ssi.ValidateCommit(10, 2, MakeWriteSet(10, {k0}), &prep0).ok());
  ssi.FinalizeCommit(10, 2, MakeWriteSet(10, {k0}), prep0);

  SsiPreparedCommit prep1;
  ASSERT_TRUE(ssi.ValidateCommit(1, 3, MakeWriteSet(10, {k1}), &prep1).ok());
  SsiPreparedCommit prep2;
  ASSERT_TRUE(ssi.ValidateCommit(2, 4, MakeWriteSet(10, {k2}), &prep2).ok());
  EXPECT_EQ(ssi.TrackedTxnCount(), 4u);

  std::atomic<bool> sampled{false};
  Status waiter_status = Status::Error(SqlState::INTERNAL_ERROR, "not run");
  std::thread waiter([&]() {
    waiter_status = ssi.AcquireSafeSnapshot(3, nullptr, [&]() {
      sampled.store(true, std::memory_order_release);
      return uint64_t{2};
    });
  });

  while (!sampled.load(std::memory_order_acquire) ||
         ssi.DeferrableWaiterCount() == 0) {
    std::this_thread::yield();
  }

  const auto t0 = std::chrono::steady_clock::now();
  ssi.CancelPendingCommits({1, 2});
  waiter.join();
  EXPECT_LT(std::chrono::steady_clock::now() - t0,
            std::chrono::milliseconds(2000));
  EXPECT_TRUE(waiter_status.ok()) << waiter_status.message();
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
}

TEST(SsiManagerTest, PerKeyWriterIndexEscalationAndCleanPruning) {
  // Use a small write-escalation threshold (4) to exercise BOTH exact per-key
  // `writers_by_key_by_table` lookup across 500 committed writers AND escalated
  // `table_lock_writers_by_table` conflict detection + 100% index pruning.
  SsiManager ssi(/*max_pred_locks_per_table=*/64,
                 /*max_write_locks_per_table=*/4);
  constexpr uint32_t kTableId = 42;

  // Long-running default-RW SERIALIZABLE reader pins `min_active_read_ts = 1`,
  // keeping all 500 subsequent OLTP writers retained in `TableSsiShard`.
  ssi.RegisterTxn(1, 100, /*read_ts=*/1, /*declared_read_only=*/false, false);

  // 1. Commit 500 distinct single-key writers (`txn 100..599` at `ts 2..501`).
  for (uint32_t i = 0; i < 500; ++i) {
    const uint64_t tid = 100 + i;
    const uint64_t cts = 2 + i;
    const std::string key = MakeRowKey(kTableId, static_cast<int32_t>(i));
    ssi.RegisterTxn(tid, 200, /*read_ts=*/1, false, false);
    SsiPreparedCommit prep;
    ASSERT_TRUE(ssi.ValidateCommit(tid, cts, MakeWriteSet(kTableId, {key}), &prep).ok());
    ssi.FinalizeCommit(tid, cts, MakeWriteSet(kTableId, {key}), prep);
  }
  EXPECT_EQ(ssi.IndexedWriterKeyCountForTest(), 500u);

  // 2. Active RW txn T2 (`read_ts = 1`) reads key 250 (written by txn 350 at
  //    ts=252) -> per-key index must establish `T2 --rw--> txn 350`. Then T3
  //    (`read_ts = 1`) reads a key written by T2 -> completing dangerous
  //    structure `T3 --rw--> T2 --rw--> txn 350` -> T2 fails with `40001`!
  const std::string k250 = MakeRowKey(kTableId, 250);
  const std::string k900 = MakeRowKey(kTableId, 900);
  ssi.RegisterTxn(2, 201, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(3, 202, /*read_ts=*/1, false, false);
  ASSERT_TRUE(ssi.OnReadPoint(2, k250).ok());
  ASSERT_TRUE(ssi.OnReadPoint(3, k900).ok());

  SsiPreparedCommit prep2;
  Status st2 = ssi.ValidateCommit(2, 502, MakeWriteSet(kTableId, {k900}), &prep2);
  EXPECT_FALSE(st2.ok());
  EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
  ssi.OnAbort(2);
  ssi.OnAbort(3);

  // 3. Escalated bulk writer (`txn 700` writing 5 keys >= threshold 4) lands in
  //    `table_lock_writers_by_table`; non-escalated point read on an unrelated
  //    key (`k999`) MUST still match `txn 700` and detect write skew (`40001`).
  std::vector<std::string> bulk_keys;
  for (int32_t k = 1000; k < 1005; ++k) {
    bulk_keys.push_back(MakeRowKey(kTableId, k));
  }
  ssi.RegisterTxn(700, 203, /*read_ts=*/1, false, false);
  SsiPreparedCommit prep700;
  ASSERT_TRUE(
      ssi.ValidateCommit(700, 503, MakeWriteSet(kTableId, bulk_keys), &prep700)
          .ok());
  ssi.FinalizeCommit(700, 503, MakeWriteSet(kTableId, bulk_keys), prep700);
  EXPECT_EQ(ssi.IndexedWriterKeyCountForTest(), 501u);

  const std::string k999 = MakeRowKey(kTableId, 999);
  const std::string k998 = MakeRowKey(kTableId, 998);
  ssi.RegisterTxn(4, 204, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(5, 205, /*read_ts=*/1, false, false);
  ASSERT_TRUE(ssi.OnReadPoint(4, k999).ok());
  ASSERT_TRUE(ssi.OnReadPoint(5, k998).ok());

  SsiPreparedCommit prep4;
  Status st4 = ssi.ValidateCommit(4, 504, MakeWriteSet(kTableId, {k998}), &prep4);
  EXPECT_FALSE(st4.ok());
  EXPECT_EQ(st4.sql_state(), SqlState::SERIALIZATION_FAILURE);
  ssi.OnAbort(4);
  ssi.OnAbort(5);

  // 4. Release the pinned OLAP reader -> lazy pruning must reclaim ALL 501
  //    retained writers and leave zero leaked entries in secondary indexes.
  ASSERT_TRUE(ssi.OnReadOnlyCommit(1, /*current_global_ts=*/600).ok());
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  EXPECT_EQ(ssi.IndexedWriterKeyCountForTest(), 0u);
}

TEST(SsiManagerTest, PreEscalatedWriteTablesEnforceWriteSkewWithZeroKeys) {
  SsiManager ssi(/*max_pred_locks_per_table=*/256,
                 /*max_write_locks_per_table=*/4);
  EXPECT_EQ(ssi.max_write_locks_per_table(), 4u);

  constexpr uint32_t kTableA = 41;
  constexpr uint32_t kTableB = 42;
  const std::string ka = MakeRowKey(kTableA, 1);
  const std::string kb = MakeRowKey(kTableB, 1);

  // Two concurrent SERIALIZABLE transactions:
  //   - T1 reads table A, writes escalated table B (zero individual keys).
  //   - T2 reads table B, writes escalated table A (zero individual keys).
  // Both pass reads; T1 commits first with `escalated_write_tables = {kTableB}`,
  // creating `T2 --rw--> T1`. T2's ValidateCommit with `escalated_write_tables
  // = {kTableA}` creates `T1 --rw--> T2` and MUST fail with 40001!
  ssi.RegisterTxn(1, 101, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(2, 102, /*read_ts=*/1, false, false);
  ASSERT_TRUE(ssi.OnReadPoint(1, ka).ok());
  ASSERT_TRUE(ssi.OnReadPoint(2, kb).ok());

  SsiPreparedCommit prep1;
  ASSERT_TRUE(ssi.ValidateCommit(1, 5, /*written_keys_by_table=*/{}, &prep1,
                                 /*dropped_table_ids=*/{},
                                 /*escalated_write_tables=*/{kTableB})
                  .ok());
  ssi.FinalizeCommit(1, 5, /*written_keys_by_table=*/{}, prep1,
                     /*dropped_table_ids=*/{},
                     /*escalated_write_tables=*/{kTableB});
  EXPECT_EQ(ssi.IndexedWriterKeyCountForTest(), 1u);

  SsiPreparedCommit prep2;
  Status st2 = ssi.ValidateCommit(2, 6, /*written_keys_by_table=*/{}, &prep2,
                                  /*dropped_table_ids=*/{},
                                  /*escalated_write_tables=*/{kTableA});
  EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
  ssi.OnAbort(2);

  // Once all active txns finish, T1's escalated writer index entry is pruned.
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  EXPECT_EQ(ssi.IndexedWriterKeyCountForTest(), 0u);

  // Also verify `FinalizeCommitBatch` propagates `escalated_write_tables` when
  // a late active reader reads table B after T3 commits via batch finalization.
  ssi.RegisterTxn(3, 103, /*read_ts=*/10, false, false);
  ssi.RegisterTxn(4, 104, /*read_ts=*/10, false, false);
  ssi.RegisterTxn(5, 105, /*read_ts=*/10, false, false);
  ASSERT_TRUE(ssi.OnReadPoint(3, ka).ok());
  ASSERT_TRUE(ssi.OnReadPoint(4, kb).ok());
  ASSERT_TRUE(ssi.OnReadPoint(5, MakeRowKey(kTableB, 999)).ok());

  SsiPreparedCommit prep3;
  ASSERT_TRUE(ssi.ValidateCommit(3, 12, {}, &prep3, {}, {kTableB}).ok());
  std::vector<SsiBatchCommitItem> batch;
  batch.push_back(SsiBatchCommitItem{3, 12, {}, std::move(prep3), {}, {kTableB}});
  ssi.FinalizeCommitBatch(std::move(batch));

  // T4 writes escalated table A while holding `T4 --rw--> T3` -> 40001!
  SsiPreparedCommit prep4;
  EXPECT_EQ(ssi.ValidateCommit(4, 13, {}, &prep4, {}, {kTableA}).sql_state(),
            SqlState::SERIALIZATION_FAILURE);
  ssi.OnAbort(4);
  ssi.OnAbort(5);
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  EXPECT_EQ(ssi.IndexedWriterKeyCountForTest(), 0u);
}

TEST(SsiManagerTest, LogicalTableIdMappingDetectsSkewAcrossStorageGenerations) {
  SsiManager ssi;

  constexpr uint32_t kLogicalT = 10;
  constexpr uint32_t kOldStorageT = 10;
  constexpr uint32_t kNewStorageT = 99;
  constexpr uint32_t kLogicalU = 20;

  // Scenario 1: Point read on old storage generation vs point write on new
  // storage generation (normalized to `kLogicalT`) detects write skew (`40001`).
  {
    const std::string t_old_k1 = MakeRowKey(kOldStorageT, 1);
    const std::string t_norm_k1 = MakeRowKey(kLogicalT, 1);
    const std::string u_k1 = MakeRowKey(kLogicalU, 1);

    ssi.RegisterTxn(1, 101, /*read_ts=*/10, false, false);
    ssi.RegisterTxn(2, 102, /*read_ts=*/11, false, false);

    // T2 reads U, writes T (post-truncate key normalized to logical `kLogicalT`),
    // and commits at ts=12.
    ASSERT_TRUE(ssi.OnReadPoint(2, u_k1).ok());
    SsiPreparedCommit prep2;
    ASSERT_TRUE(
        ssi.ValidateCommit(2, 12, MakeWriteSet(kLogicalT, {t_norm_k1}), &prep2)
            .ok());
    ssi.FinalizeCommit(2, 12, MakeWriteSet(kLogicalT, {t_norm_k1}), prep2);

    // T1 (older snapshot) reads T from `kOldStorageT` with explicit
    // `logical_table_id = kLogicalT`, then writes U -> write skew (`40001`)!
    ASSERT_TRUE(ssi.OnReadPoint(1, t_old_k1, kLogicalT).ok());
    SsiPreparedCommit prep1;
    EXPECT_EQ(ssi.ValidateCommit(1, 13, MakeWriteSet(kLogicalU, {u_k1}), &prep1)
                  .sql_state(),
              SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(1);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // Scenario 2: Batch `OnReadPoints` and `OnReadRange` with physical
  // `kNewStorageT` keys mapped to `kLogicalT` detect whole-table `TRUNCATE`
  // writes and cross-generation row writes cleanly.
  {
    const std::string t_new_k1 = MakeRowKey(kNewStorageT, 1);
    const std::string t_new_k2 = MakeRowKey(kNewStorageT, 2);
    const std::string u_k1 = MakeRowKey(kLogicalU, 1);

    ssi.RegisterTxn(10, 201, /*read_ts=*/20, false, false);
    ssi.RegisterTxn(11, 202, /*read_ts=*/20, false, false);

    // T11 reads U and truncates T (whole-table write via `dropped_table_ids`),
    // committing at ts=21.
    ASSERT_TRUE(ssi.OnReadPoint(11, u_k1).ok());
    SsiPreparedCommit prep11;
    ASSERT_TRUE(
        ssi.ValidateCommit(11, 21, {}, &prep11, /*dropped_table_ids=*/{kLogicalT})
            .ok());
    ssi.FinalizeCommit(11, 21, {}, prep11, /*dropped_table_ids=*/{kLogicalT});

    // T10 batch-reads T under `kNewStorageT` mapped to `kLogicalT` and writes U
    // -> must conflict with T11's whole-table TRUNCATE write (`40001`)!
    const std::array<std::string_view, 2> keys = {t_new_k1, t_new_k2};
    const std::array<uint32_t, 2> ltids = {kLogicalT, kLogicalT};
    ASSERT_TRUE(ssi.OnReadPoints(10, keys, ltids).ok());

    SsiPreparedCommit prep10;
    EXPECT_EQ(
        ssi.ValidateCommit(10, 22, MakeWriteSet(kLogicalU, {u_k1}), &prep10)
            .sql_state(),
        SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(10);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // Scenario 3: Full-table prefix `OnReadRange` on `kNewStorageT` mapped to
  // `kLogicalT` escalates to a table lock on `kLogicalT`.
  {
    const std::string pfx = KeyCodec::EncodeTablePrefix(kNewStorageT);
    const std::string end = KeyCodec::PrefixUpperBound(pfx);
    const std::string t_norm_k99 = MakeRowKey(kLogicalT, 99);
    const std::string u_k1 = MakeRowKey(kLogicalU, 1);

    ssi.RegisterTxn(20, 301, /*read_ts=*/30, false, false);
    ssi.RegisterTxn(21, 302, /*read_ts=*/30, false, false);

    ASSERT_TRUE(ssi.OnReadRange(20, pfx, end, kLogicalT).ok());
    ASSERT_TRUE(ssi.OnReadPoint(21, u_k1).ok());

    // Snapshot must report the SIRead lock under logical `kLogicalT` as
    // relation-level (`is_tuple_granularity == false`).
    const auto snap = ssi.Snapshot();
    bool saw_relation_lock = false;
    for (const SsiLockSnapshotEntry& e : snap) {
      if (e.txn_id == 20 && e.table_id == kLogicalT && !e.is_tuple_granularity) {
        saw_relation_lock = true;
      }
    }
    EXPECT_TRUE(saw_relation_lock);

    SsiPreparedCommit prep21;
    ASSERT_TRUE(
        ssi.ValidateCommit(21, 31, MakeWriteSet(kLogicalT, {t_norm_k99}), &prep21)
            .ok());
    ssi.FinalizeCommit(21, 31, MakeWriteSet(kLogicalT, {t_norm_k99}), prep21);

    SsiPreparedCommit prep20;
    EXPECT_EQ(
        ssi.ValidateCommit(20, 32, MakeWriteSet(kLogicalU, {u_k1}), &prep20)
            .sql_state(),
        SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(20);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }
}

TEST(SsiManagerTest, ScopedDeferrablePruningReclaimsOlderCommittedWhileSleeping) {
  SsiManager ssi;
  const std::string k1 = MakeRowKey(50, 1);
  const std::string k2 = MakeRowKey(50, 2);
  const std::string k3 = MakeRowKey(50, 3);
  const std::string k4 = MakeRowKey(50, 4);

  // Pin an early reader so C_old (commit_ts = 5) is initially retained.
  ssi.RegisterTxn(1, 101, /*read_ts=*/1, false, false);
  ssi.RegisterTxn(2, 102, /*read_ts=*/1, false, false);
  SsiPreparedCommit prep2;
  ASSERT_TRUE(ssi.ValidateCommit(2, 5, MakeWriteSet(50, {k1}), &prep2).ok());
  ssi.FinalizeCommit(2, 5, MakeWriteSet(50, {k1}), prep2);
  EXPECT_EQ(ssi.TrackedTxnCount(), 2u);

  // Active RW blocker W_block starts at read_ts = 20, and deferrable waiter D
  // starts at read_ts = 20. Release early reader 1 so min_active_read_ts = 20.
  ssi.RegisterTxn(10, 110, /*read_ts=*/20, false, false);
  ssi.RegisterTxn(11, 111, /*read_ts=*/20, /*declared_read_only=*/true,
                  /*deferrable=*/true);

  std::atomic<bool> sampled{false};
  std::thread waiter([&]() {
    Status st = ssi.AcquireSafeSnapshot(11, nullptr, [&]() {
      sampled.store(true, std::memory_order_release);
      return uint64_t{20};
    });
    EXPECT_TRUE(st.ok()) << st.message();
  });

  while (!sampled.load(std::memory_order_acquire) ||
         ssi.DeferrableWaiterCount() == 0) {
    std::this_thread::yield();
  }

  // Abort early reader 1 while deferrable waiter D is STILL sleeping at
  // candidate_s = 20: scoped pruning MUST immediately reclaim C_old (ts = 5 <=
  // prune_floor = 20) instead of globally halting pruning!
  ssi.OnAbort(1);
  EXPECT_EQ(ssi.DeferrableWaiterCount(), 1u);
  EXPECT_EQ(ssi.TrackedTxnCount(), 2u);  // Only active W_block (10) & D (11).

  // Commit an unrelated older-ts transaction (ts = 15 <= 20) while D sleeps:
  // it must also be pruned immediately!
  ssi.RegisterTxn(12, 112, /*read_ts=*/20, false, false);
  SsiPreparedCommit prep12;
  ASSERT_TRUE(ssi.ValidateCommit(12, 15, MakeWriteSet(50, {k2}), &prep12).ok());
  ssi.FinalizeCommit(12, 15, MakeWriteSet(50, {k2}), prep12);
  EXPECT_EQ(ssi.TrackedTxnCount(), 2u);

  // Commit a newer transaction (ts = 25 > 20) while D sleeps at candidate_s =
  // 20: it MUST remain retained until W_block finishes and D exits.
  ssi.RegisterTxn(13, 113, /*read_ts=*/20, false, false);
  SsiPreparedCommit prep13;
  ASSERT_TRUE(ssi.ValidateCommit(13, 25, MakeWriteSet(50, {k3}), &prep13).ok());
  ssi.FinalizeCommit(13, 25, MakeWriteSet(50, {k3}), prep13);
  EXPECT_EQ(ssi.TrackedTxnCount(), 3u);

  // Commit W_block cleanly at ts = 26 -> D wakes, succeeds, and everything
  // prunes back to 0!
  SsiPreparedCommit prep10;
  ASSERT_TRUE(ssi.ValidateCommit(10, 26, MakeWriteSet(50, {k4}), &prep10).ok());
  ssi.FinalizeCommit(10, 26, MakeWriteSet(50, {k4}), prep10);

  waiter.join();
  EXPECT_EQ(ssi.DeferrableWaiterCount(), 0u);
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
}

TEST(SsiManagerTest, DeferrableWaitSetPinningPreventsPruningOfEarlyPipelinedCommit) {
  // Simulates a pipelined commit where a waited-on RW txn `W` has `commit_ts`
  // strictly less than the deferrable waiter's `candidate_s` AND carries an
  // `out_conflict` with `min_committed_out_ts <= candidate_s`.
  // `deferrable_wait_pinned_txns` MUST keep `W` from being pruned so the
  // waiter reliably observes the conflict and retries with a newer snapshot!
  SsiManager ssi;
  const std::string k1 = MakeRowKey(51, 1);
  const std::string k2 = MakeRowKey(51, 2);

  // T_out commits k1 at ts = 10 while W (read_ts = 5) already read k1 ->
  // W.min_committed_out_ts == 10.
  ssi.RegisterTxn(1, 201, /*read_ts=*/5, false, false);  // T_out
  ssi.RegisterTxn(2, 202, /*read_ts=*/5, false, false);  // W
  ASSERT_TRUE(ssi.OnReadPoint(2, k1).ok());

  SsiPreparedCommit prep1;
  ASSERT_TRUE(ssi.ValidateCommit(1, 10, MakeWriteSet(51, {k1}), &prep1).ok());
  ssi.FinalizeCommit(1, 10, MakeWriteSet(51, {k1}), prep1);

  // Deferrable waiter D samples candidate_s = 15 (strictly greater than W's
  // upcoming commit_ts = 12!) and blocks on wait_set = {2}.
  ssi.RegisterTxn(3, 203, /*read_ts=*/15, /*declared_read_only=*/true,
                  /*deferrable=*/true);
  std::atomic<int> sample_calls{0};
  std::atomic<uint64_t> global_ts{15};
  std::atomic<uint64_t> final_s{0};

  std::thread waiter([&]() {
    Status st = ssi.AcquireSafeSnapshot(3, nullptr, [&]() {
      const int call = sample_calls.fetch_add(1, std::memory_order_acq_rel) + 1;
      const uint64_t s = (call == 1) ? uint64_t{15} : global_ts.load();
      final_s.store(s, std::memory_order_release);
      return s;
    });
    EXPECT_TRUE(st.ok()) << st.message();
  });

  while (sample_calls.load(std::memory_order_acquire) < 1 ||
         ssi.DeferrableWaiterCount() == 0) {
    std::this_thread::yield();
  }

  // Finalize W with commit_ts = 12 < candidate_s (15). Without `wait_set`
  // pinning, CleanupCommittedLocked (prune_floor = 15) would immediately erase
  // W before D woke up! With pinning, W survives long enough for D to detect
  // `W.min_committed_out_ts (10) <= 15` and retry with global_ts = 16!
  global_ts.store(16, std::memory_order_release);
  SsiPreparedCommit prep2;
  ASSERT_TRUE(ssi.ValidateCommit(2, 12, MakeWriteSet(51, {k2}), &prep2).ok());
  ssi.FinalizeCommit(2, 12, MakeWriteSet(51, {k2}), prep2);

  waiter.join();
  EXPECT_GE(sample_calls.load(std::memory_order_acquire), 2);
  EXPECT_EQ(final_s.load(std::memory_order_acquire), 16u);
  EXPECT_EQ(ssi.DeferrableWaiterCount(), 0u);
  EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
}

TEST(SsiManagerTest, ReadOnlySafeFastPathPromotionShedsLocksUnpinsAndCatchesFekete) {
  const std::string kx = MakeRowKey(60, 1);
  const std::string ky = MakeRowKey(60, 2);
  const std::string kz = MakeRowKey(60, 3);

  // 1. Immediate promotion when zero RW txns are active: skips SIRead locks,
  //    unpins active_read_ts_counts so subsequent OLTP commits prune freely!
  {
    SsiManager ssi;
    const uint64_t before = ssi.ro_safe_promotions();
    ssi.RegisterTxn(1, 301, /*read_ts=*/1, /*declared_read_only=*/true,
                    /*deferrable=*/false);
    EXPECT_TRUE(ssi.IsReadOnlySafe(1));
    EXPECT_EQ(ssi.ro_safe_promotions(), before + 1);

    // Reads produce zero SIRead predicate locks in Snapshot().
    ASSERT_TRUE(ssi.OnReadPoint(1, kx).ok());
    const std::array<std::string_view, 2> batch_keys = {kx, ky};
    ASSERT_TRUE(ssi.OnReadPoints(1, batch_keys).ok());
    ASSERT_TRUE(ssi.OnReadRange(1, KeyCodec::EncodeTablePrefix(60),
                                KeyCodec::PrefixUpperBound(
                                    KeyCodec::EncodeTablePrefix(60)))
                    .ok());
    EXPECT_TRUE(ssi.Snapshot().empty());

    // Subsequent OLTP writers commit and immediately prune to 0 retained
    // committed records even while RO_SAFE OLAP txn 1 stays open!
    for (uint64_t i = 0; i < 10; ++i) {
      const uint64_t wid = 100 + i;
      const uint64_t cts = 2 + i;
      ssi.RegisterTxn(wid, 400, /*read_ts=*/cts - 1, false, false);
      SsiPreparedCommit prep;
      ASSERT_TRUE(ssi.ValidateCommit(wid, cts, MakeWriteSet(60, {kx}), &prep)
                      .ok());
      ssi.FinalizeCommit(wid, cts, MakeWriteSet(60, {kx}), prep);
    }
    EXPECT_EQ(ssi.TrackedTxnCount(), 1u);  // Only active RO_SAFE txn 1!
    EXPECT_EQ(ssi.IndexedWriterKeyCountForTest(), 0u);

    ASSERT_TRUE(ssi.OnReadOnlyCommit(1, /*current_global_ts=*/20).ok());
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 2. Delayed promotion across harmless RW outcomes:
  //    - W1 commits with commit_ts <= R.read_ts (pipelined commit: harmless!)
  //    - W2 commits with commit_ts > R.read_ts and min_out_ts > R.read_ts
  //    - W3 aborts
  //    - W4 commits read-only via OnReadOnlyCommit
  //    Once all 4 finish, R promotes to RO_SAFE, drops all SIRead locks, and
  //    unpins active_read_ts_counts so retained commits prune!
  {
    SsiManager ssi;
    ssi.RegisterTxn(1, 301, /*read_ts=*/5, false, false);  // W1
    ssi.RegisterTxn(2, 302, /*read_ts=*/5, false, false);  // W2
    ssi.RegisterTxn(3, 303, /*read_ts=*/5, false, false);  // W3
    ssi.RegisterTxn(4, 304, /*read_ts=*/5, false, false);  // W4

    // R starts at read_ts = 10 while W1..W4 are active RW.
    ssi.RegisterTxn(50, 350, /*read_ts=*/10, /*declared_read_only=*/true,
                    /*deferrable=*/false);
    EXPECT_FALSE(ssi.IsReadOnlySafe(50));
    ASSERT_TRUE(ssi.OnReadPoint(50, kx).ok());
    ASSERT_TRUE(ssi.OnReadPoint(50, ky).ok());
    EXPECT_EQ(ssi.Snapshot().size(), 2u);

    // W1 commits with commit_ts = 9 <= R.read_ts (10) -> unconditionally
    // harmless even if W1 had an out_conflict <= 10!
    SsiPreparedCommit prep1;
    ASSERT_TRUE(ssi.ValidateCommit(1, 9, MakeWriteSet(60, {kz}), &prep1).ok());
    ssi.FinalizeCommit(1, 9, MakeWriteSet(60, {kz}), prep1);
    EXPECT_FALSE(ssi.IsReadOnlySafe(50));

    // W2 commits at ts = 12 > 10 with zero out_conflicts -> harmless.
    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 12, MakeWriteSet(60, {kz}), &prep2).ok());
    ssi.FinalizeCommit(2, 12, MakeWriteSet(60, {kz}), prep2);
    EXPECT_FALSE(ssi.IsReadOnlySafe(50));

    // W3 aborts -> harmless.
    ssi.OnAbort(3);
    EXPECT_FALSE(ssi.IsReadOnlySafe(50));
    EXPECT_EQ(ssi.Snapshot().size(), 2u);

    // W4 commits with zero writes -> last possible unsafe RW finishes!
    ASSERT_TRUE(ssi.OnReadOnlyCommit(4, /*current_global_ts=*/12).ok());
    EXPECT_TRUE(ssi.IsReadOnlySafe(50));
    // All SIRead predicate locks for R were shed immediately on promotion!
    EXPECT_TRUE(ssi.Snapshot().empty());
    // Unpinning R's read_ts allowed W1, W2, W4 to prune cleanly!
    EXPECT_EQ(ssi.TrackedTxnCount(), 1u);

    ASSERT_TRUE(ssi.OnReadOnlyCommit(50, /*current_global_ts=*/12).ok());
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 3. NO promotion when a concurrent RW commits with `out_conflict <=
  //    R.read_ts`: Fekete read-only anomaly MUST still abort with 40001!
  {
    SsiManager ssi;
    ssi.RegisterTxn(2, 302, /*read_ts=*/1, false, false);  // T2
    ssi.RegisterTxn(3, 303, /*read_ts=*/1, false, false);  // T3
    ASSERT_TRUE(ssi.OnReadPoint(2, kx).ok());

    SsiPreparedCommit prep3;
    ASSERT_TRUE(ssi.ValidateCommit(3, 2, MakeWriteSet(60, {kx}), &prep3).ok());
    ssi.FinalizeCommit(3, 2, MakeWriteSet(60, {kx}), prep3);

    // R1 starts while T2 is active, then T2 commits at ts = 3 with
    // min_committed_out_ts = 2 <= R1.read_ts (2) -> R1 MUST NOT promote!
    ssi.RegisterTxn(10, 310, /*read_ts=*/2, /*declared_read_only=*/true, false);
    EXPECT_FALSE(ssi.IsReadOnlySafe(10));

    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 3, MakeWriteSet(60, {ky}), &prep2).ok());
    ssi.FinalizeCommit(2, 3, MakeWriteSet(60, {ky}), prep2);
    EXPECT_FALSE(ssi.IsReadOnlySafe(10));

    // R2 registers AFTER T2 already committed (read_ts = 2 < T2.commit_ts = 3,
    // T2.min_committed_out_ts = 2 <= 2) -> R2 MUST ALSO NOT promote!
    ssi.RegisterTxn(11, 311, /*read_ts=*/2, /*declared_read_only=*/true, false);
    EXPECT_FALSE(ssi.IsReadOnlySafe(11));

    EXPECT_EQ(ssi.OnReadPoint(10, ky).sql_state(),
              SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(ssi.OnReadPoint(11, ky).sql_state(),
              SqlState::SERIALIZATION_FAILURE);
    ssi.OnAbort(10);
    ssi.OnAbort(11);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }
}

TEST(SsiManagerTest, UpdateTxnModesReadOnlySafeTransitionsAndPinParity) {
  SsiManager ssi;
  const std::string k1 = MakeRowKey(61, 1);

  // 1. `READ_ONLY` (promoted RO_SAFE, unpinned) -> `READ_WRITE` (with refresh):
  //    clears `ro_safe` and re-pins `active_read_ts_counts` cleanly without
  //    double-decrementing on refresh or exit.
  {
    ssi.RegisterTxn(1, 401, /*read_ts=*/5, /*declared_read_only=*/true, false);
    EXPECT_TRUE(ssi.IsReadOnlySafe(1));

    const std::function<uint64_t()> refresh_to_10 = []() { return uint64_t{10}; };
    ssi.UpdateTxnModes(1, /*declared_read_only=*/false, /*deferrable=*/false,
                       &refresh_to_10);
    EXPECT_FALSE(ssi.IsReadOnlySafe(1));

    // Commit a writer at ts = 11 (> 10): because txn 1 was re-pinned in
    // `active_read_ts_counts` at 10, writer 2 MUST be retained until txn 1 ends.
    ssi.RegisterTxn(2, 402, /*read_ts=*/10, false, false);
    SsiPreparedCommit prep2;
    ASSERT_TRUE(ssi.ValidateCommit(2, 11, MakeWriteSet(61, {k1}), &prep2).ok());
    ssi.FinalizeCommit(2, 11, MakeWriteSet(61, {k1}), prep2);
    EXPECT_EQ(ssi.TrackedTxnCount(), 2u);

    ssi.OnAbort(1);
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 2. `READ_WRITE` -> `READ_ONLY` WITHOUT refresh keeps older snapshot and
  //    MUST NOT falsely promote to RO_SAFE, while still unblocking other RO
  //    txns waiting on it!
  {
    ssi.RegisterTxn(10, 410, /*read_ts=*/1, false, false);  // RW -> RO (no refresh)
    ssi.RegisterTxn(11, 411, /*read_ts=*/5, /*declared_read_only=*/true, false);
    EXPECT_FALSE(ssi.IsReadOnlySafe(11));

    ssi.UpdateTxnModes(10, /*declared_read_only=*/true, /*deferrable=*/false,
                       /*refresh_read_ts_fn=*/nullptr);
    EXPECT_FALSE(ssi.IsReadOnlySafe(10));  // No refresh -> must NOT promote!
    EXPECT_TRUE(ssi.IsReadOnlySafe(11));   // Dependent 11 promoted cleanly!

    // Now refresh txn 10's snapshot -> eligible and promoted!
    const std::function<uint64_t()> refresh_to_6 = []() { return uint64_t{6}; };
    ssi.UpdateTxnModes(10, /*declared_read_only=*/true, /*deferrable=*/false,
                       &refresh_to_6);
    EXPECT_TRUE(ssi.IsReadOnlySafe(10));

    ASSERT_TRUE(ssi.OnReadOnlyCommit(10, 6).ok());
    ASSERT_TRUE(ssi.OnReadOnlyCommit(11, 6).ok());
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }

  // 3. `READ_WRITE` -> `READ_ONLY` WITH refresh promotes immediately when no
  //    active RW remains, and `RO_SAFE` -> refreshed `READ_ONLY` revokes
  //    `ro_safe` when a new RW txn is active at the refreshed timestamp.
  {
    ssi.RegisterTxn(20, 420, /*read_ts=*/1, false, false);
    const std::function<uint64_t()> refresh_to_10 = []() { return uint64_t{10}; };
    ssi.UpdateTxnModes(20, /*declared_read_only=*/true, /*deferrable=*/false,
                       &refresh_to_10);
    EXPECT_TRUE(ssi.IsReadOnlySafe(20));

    // A new RW txn 21 starts; refreshing txn 20's snapshot to ts = 12 must
    // revoke `ro_safe` until txn 21 finishes!
    ssi.RegisterTxn(21, 421, /*read_ts=*/10, false, false);
    const std::function<uint64_t()> refresh_to_12 = []() { return uint64_t{12}; };
    ssi.UpdateTxnModes(20, /*declared_read_only=*/true, /*deferrable=*/false,
                       &refresh_to_12);
    EXPECT_FALSE(ssi.IsReadOnlySafe(20));

    ssi.OnAbort(21);
    EXPECT_TRUE(ssi.IsReadOnlySafe(20));

    ASSERT_TRUE(ssi.OnReadOnlyCommit(20, 12).ok());
    EXPECT_EQ(ssi.TrackedTxnCount(), 0u);
  }
}

}  // namespace
