#pragma once

// =============================================================================
// txn/txn_types.hpp — Transaction Isolation Level & Access Mode Value Types
// =============================================================================
//
// Lightweight leaf header defining SQL transaction characteristics
// (`IsolationLevel`, `AccessMode`, `TxnCharacteristics`) so upstream layers
// (`parser`, `binder`, `server`) never need to include heavyweight `txn/txn.hpp`,
// `txn/txn_write_buffer.hpp`, `txn/ssi_manager.hpp`, or
// `common/io/sorted_spill_file.hpp`.
//
// Dependency Invariant:
//   Depends ONLY on C++ standard library headers.
// =============================================================================

namespace rocksql {

// Supported SQL transaction isolation levels.
//   - REPEATABLE_READ: Snapshot Isolation; `read_ts_` is pinned at Begin() and
//     held for the lifetime of the transaction.
//   - READ_COMMITTED: Statement-level snapshots; `read_ts_` may be refreshed
//     at statement boundaries via `TxnManager::BeginStatement()`.
//   - SERIALIZABLE: Serializable Snapshot Isolation (SSI); pins `read_ts_`
//     at Begin() and tracks byte-range SIRead predicate locks and
//     rw-antidependencies via `SsiManager` to prevent all serialization
//     anomalies (SQLSTATE 40001).
enum class IsolationLevel {
  REPEATABLE_READ,
  READ_COMMITTED,
  SERIALIZABLE,
};

// Supported SQL transaction access modes (SQL: READ WRITE / READ ONLY).
// Enforced across DML and write-bearing DDL operations at the Session/Transaction
// boundary (SQLSTATE 25006 on writes inside a READ_ONLY transaction).
enum class AccessMode {
  READ_WRITE,
  READ_ONLY,
};

// Bundle of transaction characteristics parsed from `BEGIN` /
// `START TRANSACTION` / `SET TRANSACTION` statements.
struct TxnCharacteristics {
  IsolationLevel isolation_level = IsolationLevel::REPEATABLE_READ;
  AccessMode access_mode = AccessMode::READ_WRITE;
  bool deferrable = false;

  bool operator==(const TxnCharacteristics&) const = default;
};

}  // namespace rocksql
