# Phase 3.2: Blocking-Aware Adaptive Worker Pool & Starvation Protection Design

**Date:** 2026-11-29
**Status:** Ready for User Approval (Builder Check Passed & Overload Boundary Confirmed)
**Scope:** Replace `PgServer`'s fixed-size `asio::thread_pool` with a blocking-aware adaptive `WorkerPool` paired with a zero-dependency `ScopedBlockingWait` hook and a high-priority/reserved active-transaction lane, eliminating thread-pool starvation deadlocks across all blocking wait sites (`LockManager`, `SharedGate`, `SsiManager::AcquireSafeSnapshot`, `pg_sleep`) for both Simple Query and Extended Query protocols.

---

## 1. Intent & Why

Today `PgServer` offloads all synchronous `Session` calls (`Execute`, `Parse`, `Bind`, `Describe`, `ExecutePortal`, `Close`) from the single-threaded Asio I/O reactor onto a fixed-size `asio::thread_pool(worker_threads)` (default `max(4, hardware_concurrency)`).

Meanwhile, four engine subsystems perform unbounded or long-lived synchronous `std::condition_variable` waits on the executing worker OS thread:
1. **Row lock waits:** `LockManager::Acquire()` ([src/txn/lock_manager.cpp](file:///Users/by291/devel/cpp/rocksql/src/txn/lock_manager.cpp))
2. **Schema/DDL lock waits:** `SharedGate` (`lock_shared`, `LockSharedInterruptible`, `lock`, `LockExclusiveInterruptible`, `UpgradeSharedToExclusiveInterruptible` in [src/common/shared_gate.hpp](file:///Users/by291/devel/cpp/rocksql/src/common/shared_gate.hpp))
3. **`SERIALIZABLE READ ONLY DEFERRABLE` safe-snapshot waits:** `SsiManager::AcquireSafeSnapshot()` ([src/txn/ssi_manager.cpp](file:///Users/by291/devel/cpp/rocksql/src/txn/ssi_manager.cpp))
4. **Explicit sleep waits:** `SessionActivity::SleepUntilInterruptible()` (`pg_sleep` in [src/common/session_activity.cpp](file:///Users/by291/devel/cpp/rocksql/src/common/session_activity.cpp))

When `W` concurrent client connections (`W = worker_threads`) block simultaneously at any combination of these four sites, the entire `asio::thread_pool` stalls permanently:
- **Lock-holder `COMMIT`/`ROLLBACK` starvation:** Connection 1 holds a row lock (or shared `schema_lock_`, or active `SERIALIZABLE` RW txn), `W` peers block waiting on Connection 1, and Connection 1's `COMMIT`/`ROLLBACK` queues behind them forever (invisible to WFG deadlock detection because Connection 1 is waiting for a worker thread, not a lock).
- **Lock-holder mid-transaction statement starvation:** Connection 1 executes `SELECT ... FOR UPDATE`, `W` peers block on that row, and Connection 1's next `UPDATE`/`SELECT` before `COMMIT` stalls forever.
- **Multi-hop lock-chain starvation:** `Conn 3..W+1 -> Conn 2 -> Conn 1` fills all `W` threads; root holder `Conn 1` cannot make progress.
- **Admin/diagnostic query starvation:** `W` connections execute `SELECT pg_sleep(60)`; an operator's `SELECT * FROM pg_stat_activity` or `SELECT pg_terminate_backend(pid)` queues forever.
- **Extended Query starvation:** `psycopg3` / `pgx` / JDBC drivers send `Parse` / `Bind` / `Execute` for both `COMMIT` and mid-transaction statements, which suffer identically.

### Goals
- **Eliminate worker-pool starvation across all 5 scenarios** (holder `COMMIT`/`ROLLBACK`, holder mid-transaction `UPDATE`/`SELECT`, multi-hop chains, admin queries under `pg_sleep` saturation, and Simple + Extended Query).
- **Zero thread overhead on uncontended workloads:** Keep strictly `core_threads` (`worker_threads`) OS threads active when no worker is blocked; lazily spawn compensation threads only when blocked workers reduce runnable capacity below `core_threads`, and automatically shrink idle compensation threads back to `core_threads` after an idle timeout.
- **Bounded OS thread usage under overload (strict ceiling `max_worker_threads + reserved_high_threads`):** Enforce `max_worker_threads` on general (`IDLE`) tasks so extreme lock-pileups queue cleanly in user space instead of spawning unbounded OS threads, while maintaining a hard total OS-thread ceiling of `max_worker_threads + reserved_high_threads` (default `max(core_threads * 8, 64) + max(2, core_threads / 2)`).
- **Guaranteed progress for active transactions under `IDLE` saturation:** Route `IN_TXN` / `FAILED_TXN` session operations as `HIGH` priority with priority dequeue AND a lazily spawned dedicated reserved lane (`reserved_high_threads`) that `IDLE` tasks can never consume. Thus any flood of blocked `IDLE` traffic hitting `max_worker_threads` can never starve active lock-holding transactions. *(Documented overload boundary: if the number of simultaneously blocked explicit `IN_TXN` waiters itself reaches `max_worker_threads + reserved_high_threads`, the configured hard OS-thread ceiling has been reached intentionally without SQL/AST peeking; operators and clients remain protected by `lock_timeout`, `statement_timeout`, and wire `CancelRequest` executed directly on `io_thread_`.)*
- **Zero layer inversion & zero overhead for embedded synchronous callers:** Expose blocking-wait hooks via a standalone header/source in `src/common/blocking_wait_scope.{hpp,cpp}` with zero dependencies on `server/` or Asio; non-pool threads execute a single predicted-not-taken `thread_local` pointer check.
- **Clean shutdown with zero detached threads:** All core, compensation, and reserved threads are explicitly joined during `WorkerPool::Stop()`.

### Non-Goals
- **No full-stack C++20 coroutine rewrite** of `Session`, `Pipeline`, `Operator`, `ExpressionExecutor`, `Catalog`, `LockManager`, or `SsiManager`.
- **No `ScopedBlockingWait` around `TxnManager::Commit` Group Commit waits:** Group Commit follower waits are bounded by a single disk `fsync` + `delay_us` and cannot form a cross-session wait cycle because the Leader is already running; wrapping them would cause unnecessary compensation thread churn during normal high-TPS OLTP.
- **No new SQL syntax or `pg_catalog` views:** Telemetry is exposed via an in-process `WorkerPoolStats` struct on `WorkerPool` and `PgServer` for logging and tests.

### Anti-Goals
- Never spawn detached `std::thread` instances that could outlive `WorkerPool::Stop()` or access destroyed `Database` state.
- Never allow `WorkerPool::mu_` to call back into `SharedGate`, `LockManager`, `SsiManager`, `SessionActivity`, `Catalog`, or user tasks (must remain a strict leaf mutex).
- Never let `IDLE` (`NORMAL`) tasks starve or occupy the reserved `HIGH`-priority lane.
- Never incur `WorkerPool::mu_` lock overhead on uncontended lock acquisitions (`SharedGate` / `LockManager` / `SsiManager` fast paths).

---

## 2. Approaches Considered

### Approach A: Blocking-Aware Adaptive `WorkerPool` (`ScopedBlockingWait` + `IN_TXN` High-Priority & Reserved Lane) *(Selected)*
- Replace `asio::thread_pool` in `PgServer` / `PgConnection` with a dedicated `WorkerPool` (`src/server/worker_pool.{hpp,cpp}`) inspired by Java `ForkJoinPool::ManagedBlocker` / Go runtime `entersyscallblock`.
- Instrument the 4 long-wait sites with RAII `ScopedBlockingWait` (`src/common/blocking_wait_scope.{hpp,cpp}`), bound per worker OS thread via `thread_local`.
- When a worker enters a blocking `cv.wait` / `cv.wait_until`, it notifies the pool (`active_running_--`, `blocked_++`); if queued work exists and `active_running_ < core_threads`, the pool wakes an idle worker or lazily spawns a compensation thread up to `max_worker_threads`. Idle compensation threads retire and are joined after `idle_shrink_timeout_ms` (default 30s).
- `PgConnection` classifies requests by `session_->txn_state()`: `IDLE` -> `Priority::NORMAL`, `IN_TXN` / `FAILED_TXN` -> `Priority::HIGH`. General workers drain `high_queue_` before `normal_queue_`, and when general workers reach `max_worker_threads` saturation, lazily spawned `reserved_high_threads` (strictly restricted to `high_queue_`) guarantee active lock-holding transactions keep progressing and releasing locks.
- **Trade-off:** Each simultaneously blocked waiter holds one sleeping OS thread stack (bounded cleanly by `max_worker_threads + reserved_high_threads`). In return, all 5 starvation scenarios are solved completely across Simple & Extended Query with zero disruption to RockSQL's synchronous execution engine and embedded C++ API.

### Approach B: Fixed Dual Pools (`query_pool` + `control_pool` for `COMMIT`/`ROLLBACK` only) *(Rejected)*
- Route only `COMMIT` / `ROLLBACK` onto a small dedicated `control_pool`.
- **Why rejected:** Fails completely on Scenario 2 (a lock-holding transaction sending its next `UPDATE` or `SELECT` before `COMMIT` still deadlocks), cannot cleanly classify Extended Query `Execute(portal)` or multi-statement `"UPDATE ...; COMMIT;"` strings without peeking into `Session` AST state, and leaves admin `pg_stat_activity` / `pg_terminate_backend` starved when `pg_sleep` fills `query_pool`.

### Approach C: Full-Stack C++20 Stackless Coroutines (`asio::awaitable` across Engine) *(Rejected)*
- Convert `LockManager`, `SharedGate`, `SsiManager`, `pg_sleep`, `ExpressionExecutor`, `Operator::Next`, `Pipeline`, `Catalog`, and `Session` to `asio::awaitable<T>`.
- **Why rejected:** Viral async function coloring across 30+ core files, breaks clean RAII lock guards across suspension points, and complicates synchronous embedded API / unit / SLT testing for minimal benefit at single-node connection counts.

---

## 3. Global Lock Hierarchy & Layering Invariants

Phase 3.2 introduces two cleanly layered components with zero lock-order cycles:

```text
Layering (strictly unidirectional):
  common/blocking_wait_scope.{hpp,cpp}   (depends ONLY on C++ standard library)
       ▲             ▲             ▲
       │             │             │
  common/shared_gate  txn/{lock,ssi}_manager  server/worker_pool.{hpp,cpp}
  common/session_activity

Global Lock Hierarchy (strict DAG):
  Catalog::schema_lock_ (SharedGate)
    -> Catalog::cache_mu_
      -> [TxnManager Active Leader Role]
        -> SsiManager::State::mu -> ActiveTxnRegistry::mu (leaf)
        -> CommitWatermarkTracker::mu_ (leaf)

  Independent wait mutexes (never nested with each other):
    SharedGate::State::mu          ──┐
    LockManager::State::mu         ──┼──► WorkerPool::mu_ (STRICT LEAF)
    SsiManager::State::mu          ──┤
    SessionActivity::mu_           ──┘
```

**Critical lock-order & lifetime rules:**
1. **`WorkerPool::mu_` is a strict leaf mutex:** While holding `WorkerPool::mu_`, `WorkerPool` NEVER invokes any user task, NEVER touches `SharedGate` / `LockManager` / `SsiManager` / `SessionActivity` / `Catalog`, and NEVER calls `std::thread::join()`.
2. **Thread spawning & joining outside `mu_`:**
   - Spawning a compensation or reserved thread reserves its slot under `mu_` (`++general_threads_` or `++reserved_threads_`), unlocks `mu_`, constructs `std::thread` (rolling back the slot counter under `mu_` if `std::system_error` is thrown), and registers the handle in `workers_` under `threads_mu_` (which is ONLY ever acquired after releasing `mu_`, never while holding `mu_`, and never while holding any engine wait mutex — wait: **CRITICAL CHECK!**).
   - **HOLD ON — CHECK `EnterBlockingWait()` THREAD SPAWNING LOCK ORDER!**
     `EnterBlockingWait()` is called while the caller holds `SharedGate::State::mu` / `LockManager::State::mu` / `SsiManager::State::mu` / `SessionActivity::mu_`!
     Therefore:
     - `WorkerPool::mu_` is acquired inside `EnterBlockingWait()`.
     - Can `EnterBlockingWait()` construct a new `std::thread`? Yes, `std::thread` creation does not acquire any RockSQL lock, and `threads_mu_` (guarding the `std::unordered_map<uint64_t, std::thread>` of live worker handles and joining retired threads) is ONLY acquired by `WorkerPool` itself (never calls user code, never acquires engine locks, and is strictly ordered AFTER `mu_` is unlocked: never hold `mu_` while locking `threads_mu_`, and never hold `threads_mu_` while locking `mu_` — or even simpler: `threads_mu_` is a separate leaf mutex strictly ordered `threads_mu_` independent of `mu_`, and `join()` is NEVER called inside `EnterBlockingWait()`!).
     - Even better: **NEVER call `std::thread::join()` inside `EnterBlockingWait()`** (so a thread holding `LockManager::State::mu` never blocks waiting for a retiring thread to exit its OS kernel cleanup!). Only reclaim/join `retired_threads_` from `Submit()` (called on `io_thread_` with zero engine locks held) and `Stop()`!
     - And inside `EnterBlockingWait()`, if a new thread needs to be spawned, reserve the slot under `mu_`, unlock `mu_`, construct `std::thread`, and emplace it under `threads_mu_` (only O(1) map insert, never `join()`!).

---

## 4. Detailed Component Design

### 4.1 Zero-Dependency Blocking Wait Hook (`src/common/blocking_wait_scope.hpp`, `.cpp`)

```cpp
namespace rocksql {

// Per-thread callback table installed by `WorkerPool` on each pool worker OS
// thread. Kept POD + raw function pointers so `thread_local` access is lock-free
// and zero-overhead for non-pool threads (where `on_enter == nullptr`).
struct BlockingWaitHooks {
  void (*on_enter)(void* ctx) noexcept = nullptr;
  void (*on_exit)(void* ctx) noexcept = nullptr;
  void* ctx = nullptr;
};

// RAII installer invoked once at the top of each `WorkerPool` thread's main
// function. Restores prior hooks on exit (supporting nested test harnesses).
class ScopedBlockingWaitHooks {
 public:
  explicit ScopedBlockingWaitHooks(BlockingWaitHooks hooks) noexcept;
  ~ScopedBlockingWaitHooks();

  ScopedBlockingWaitHooks(const ScopedBlockingWaitHooks&) = delete;
  ScopedBlockingWaitHooks& operator=(const ScopedBlockingWaitHooks&) = delete;

 private:
  BlockingWaitHooks prev_{};
};

// RAII marker placed directly around long-lived `cv.wait` / `cv.wait_until`
// calls inside `LockManager`, `SharedGate`, `SsiManager`, and `SessionActivity`.
// Re-entrant via a `thread_local uint32_t` nesting depth counter: only the
// outermost `0 -> 1` transition calls `on_enter`, and `1 -> 0` calls `on_exit`.
// Zero-cost no-op when executed on any thread outside a `WorkerPool`.
class ScopedBlockingWait {
 public:
  ScopedBlockingWait() noexcept;
  ~ScopedBlockingWait();

  ScopedBlockingWait(const ScopedBlockingWait&) = delete;
  ScopedBlockingWait& operator=(const ScopedBlockingWait&) = delete;

 private:
  bool active_ = false;
};

}  // namespace rocksql
```

**Fast-path guarantee:** On any thread not running inside `WorkerPool`, `ScopedBlockingWait()` checks one `thread_local` pointer (`== nullptr`) and returns immediately without touching any atomic or mutex.

### 4.2 Instrumenting the 4 Blocking Wait Sites

Place `ScopedBlockingWait blocking_wait;` **strictly around the actual sleeping `cv.wait` / `cv.wait_until` statements** (after fast-path checks return early), so uncontended lock acquisitions incur zero hook calls:

1. **`src/common/shared_gate.hpp`:**
   - `lock_shared()`: check `if (state_->writer_active || state_->waiting_writers > 0)` before constructing `ScopedBlockingWait` and calling `state_->cv.wait(lk, ...)`.
   - `LockSharedInterruptible()`: place `ScopedBlockingWait blocking_wait;` around lines 144–151 (`cv.wait` / `cv.wait_until`).
   - `lock()`: check `if (state_->writer_active || state_->upgrader_active || state_->active_readers != 0)` before constructing `ScopedBlockingWait` and calling `state_->cv.wait(lk, ...)`.
   - `LockExclusiveInterruptible()`: place `ScopedBlockingWait blocking_wait;` around lines 267–274.
   - `UpgradeSharedToExclusiveInterruptible()`: place `ScopedBlockingWait blocking_wait;` around lines 437–444.
2. **`src/txn/lock_manager.cpp`:**
   - `LockManager::Acquire()`: place `ScopedBlockingWait blocking_wait;` around lines 607–614 (`cv.wait` / `cv.wait_until`).
3. **`src/txn/ssi_manager.cpp`:**
   - `SsiManager::AcquireSafeSnapshot()`: place `ScopedBlockingWait blocking_wait;` around lines 1045–1052 inside `while (!wake_pred())`.
4. **`src/common/session_activity.cpp`:**
   - `SessionActivity::SleepUntilInterruptible()`: place `ScopedBlockingWait blocking_wait;` around lines 355–359 (`cancel_cv_.wait_until`).

### 4.3 Blocking-Aware Adaptive `WorkerPool` (`src/server/worker_pool.hpp`, `.cpp`)

```cpp
namespace rocksql {

struct WorkerPoolConfig {
  // Baseline active compute threads (never idle-exit until Stop()).
  // 0 auto-selects `max(4, hardware_concurrency)`.
  uint32_t core_threads = 0;

  // Hard ceiling on general worker threads (core + compensation).
  // 0 auto-selects `max(core_threads * 8, 64)`. Clamped to `>= core_threads`.
  uint32_t max_threads = 0;

  // Lazily spawned threads strictly reserved for `Priority::HIGH` tasks
  // (`IN_TXN` / `FAILED_TXN` active-transaction continuations) when general
  // workers are saturated. 0 auto-selects `max(2, core_threads / 2)`.
  uint32_t reserved_high_threads = 0;

  // Idle timeout before an extra compensation or reserved thread retires
  // cleanly back toward `core_threads`. Default 30,000 ms (30s).
  uint64_t idle_shrink_timeout_ms = 30000;
};

struct WorkerPoolStats {
  uint32_t core_threads = 0;
  uint32_t max_threads = 0;
  uint32_t reserved_high_threads = 0;
  uint32_t current_threads = 0;       // Live general + reserved threads
  uint32_t active_running_threads = 0;// Currently executing non-blocked tasks
  uint32_t blocked_threads = 0;       // Currently inside ScopedBlockingWait
  uint32_t peak_threads = 0;          // High-water mark of live threads
  uint64_t normal_dispatches = 0;     // Tasks started from normal_queue_
  uint64_t high_dispatches = 0;       // Tasks started from high_queue_
  uint64_t compensation_spawns = 0;   // Elastic general threads spawned
  uint64_t reserved_spawns = 0;       // Elastic reserved-high threads spawned
  uint64_t idle_retirements = 0;      // Extra threads retired after idle timeout
};

class WorkerPool {
 public:
  enum class Priority {
    NORMAL,  // IDLE session commands (auto-commit queries, BEGIN, admin reads)
    HIGH,    // IN_TXN / FAILED_TXN continuations (UPDATE, SELECT, COMMIT, ROLLBACK, etc.)
  };

  explicit WorkerPool(WorkerPoolConfig config = {});
  ~WorkerPool();  // Calls Stop()

  WorkerPool(const WorkerPool&) = delete;
  WorkerPool& operator=(const WorkerPool&) = delete;

  // Submits a callable for execution at the requested priority.
  // Returns false only if called after Stop() has begun draining.
  bool Submit(Priority priority, std::function<void()> task);

  // Drains all already-submitted tasks to completion and joins every worker
  // thread (core, compensation, and reserved). Idempotent.
  void Stop();

  [[nodiscard]] uint32_t core_threads() const noexcept;
  [[nodiscard]] uint32_t max_threads() const noexcept;
  [[nodiscard]] uint32_t reserved_high_threads() const noexcept;
  [[nodiscard]] WorkerPoolStats GetStats() const noexcept;
};

}  // namespace rocksql
```

#### Exact Scheduling, Admission & Retirement Algorithm
- **Two queues under `mu_`:** `std::deque<std::function<void()>> high_queue_` and `std::deque<std::function<void()>> normal_queue_`.
- **Two thread roles:**
  1. **General workers** (`is_core == true` for the initial `core_threads`, `is_core == false` for compensation threads up to `max_threads`):
     - Wait on `general_cv_` until `stopping_` OR (`general_running_ < core_threads_` AND (`!high_queue_.empty()` || `!normal_queue_.empty()`)) OR (`stopping_` with remaining queued tasks).
     - Wait: When `is_core == false` (compensation thread), wait using `general_cv_.wait_for(lk, idle_timeout, pred)`. If the timeout expires with `!pred()` and `!stopping_`, decrement `general_threads_`, increment `idle_retirements_`, append `worker_id` to `exited_worker_ids_`, and exit cleanly!
     - When waking with a task: ALWAYS pop `high_queue_` first, else `normal_queue_`. Increment `general_running_` (and `high_dispatches_` or `normal_dispatches_`), unlock `mu_`, execute `task()`, re-lock `mu_`, decrement `general_running_`.
     - **Important liveness note on `stopping_`:** Once `Stop()` sets `stopping_ = true` and notifies both `general_cv_` and `reserved_cv_`, workers ignore the `general_running_ < core_threads_` throttle and drain both queues completely before exiting so `Stop()` never hangs even if `Submit` queued tasks right before `Stop()`.
  2. **Reserved high-priority workers** (`reserved_threads_` up to `reserved_high_threads_`, ALL lazily spawned and idle-retirable):
     - Wait on `reserved_cv_.wait_for(lk, idle_timeout, pred)` where `pred` is `stopping_ || !high_queue_.empty()`.
     - ONLY pop from `high_queue_` — NEVER touch `normal_queue_`!
     - Increment `reserved_running_` (and `high_dispatches_`), unlock `mu_`, execute `task()`, re-lock `mu_`, decrement `reserved_running_`.
     - If idle timeout expires with `high_queue_.empty()` and `!stopping_`, decrement `reserved_threads_`, increment `idle_retirements_`, append `worker_id` to `exited_worker_ids_`, and exit cleanly.
- **Per-worker `BlockingWaitHooks` (`OnEnterBlocking` / `OnExitBlocking`):**
  - Each worker passes a small thread-local `WorkerContext{WorkerPool* pool; bool is_reserved;}` as `ctx`.
  - **`OnEnterBlocking(ctx)`**:
    - Lock `mu_`: increment `blocked_threads_`.
    - If `!is_reserved`: decrement `general_running_`. Check if `(!high_queue_.empty() || !normal_queue_.empty()) && general_running_ < core_threads_`:
      - If `idle_general_workers_ > 0`: unlock `mu_`, `general_cv_.notify_one()`.
      - Else if `!stopping_ && general_threads_ < max_threads_`: reserve a compensation slot (`++general_threads_`, `++compensation_spawns_`, update `peak_threads_`), unlock `mu_`, spawn compensation thread (registering handle under `threads_mu_`, rolling back slot on `std::system_error`).
      - Else if `!high_queue_.empty()` (general pool is at `max_threads_` cap and a `HIGH` task is waiting!): wake an idle reserved worker or reserve & spawn a reserved thread (`reserved_threads_ < reserved_high_threads_`).
    - If `is_reserved`: decrement `reserved_running_`. If `!high_queue_.empty()`:
      - If `idle_reserved_workers_ > 0`: unlock `mu_`, `reserved_cv_.notify_one()`.
      - Else if `!stopping_ && reserved_threads_ < reserved_high_threads_`: reserve & spawn a reserved thread.
  - **`OnExitBlocking(ctx)`**:
    - Lock `mu_`: decrement `blocked_threads_`; increment `general_running_` (or `reserved_running_`). Unlock `mu_`.
- **`Submit(priority, task)`**:
  - Reap any already-exited worker handles (`ReapExitedThreads()` — grabs `exited_worker_ids_` under `mu_`, unlocks `mu_`, joins & erases them under `threads_mu_`).
  - Lock `mu_`: if `stopping_`, return `false`. Push `task` into `high_queue_` or `normal_queue_`.
  - Wake/spawn policy:
    - If `general_running_ < core_threads_`:
      - If `idle_general_workers_ > 0`: unlock `mu_`, `general_cv_.notify_one()`.
      - Else if `general_threads_ < max_threads_`: reserve & spawn compensation thread.
      - Else if `priority == Priority::HIGH`: fall through to reserved-high wake/spawn!
    - Else if `priority == Priority::HIGH` and `reserved_running_ < reserved_high_threads_`:
      - Wait: should a `HIGH` task also use the reserved lane if all general threads are busy (not just blocked)?
      - YES! If `general_running_ >= core_threads_` (or `general_threads_ == max_threads_` and all blocked), waking/spawning a reserved high worker guarantees `IN_TXN` continuations NEVER stall behind CPU-heavy or blocked `NORMAL` queries!
- **Hard OS-thread ceiling & overload boundary (confirmed Option 1):** Total live OS threads never exceed `max_threads_ + reserved_high_threads_`. `NORMAL` (`IDLE`) traffic can only ever occupy `max_threads_`, leaving `reserved_high_threads_` strictly protected for `HIGH` (`IN_TXN` / `FAILED_TXN`) continuations. If `>= max_threads_ + reserved_high_threads_` explicit `IN_TXN` sessions simultaneously block on locks, the pool enforces its configured hard thread ceiling rather than spawning unbounded threads or peeking into SQL ASTs; `lock_timeout`, `statement_timeout`, and `io_thread_`-direct `CancelRequest` remain active.
- **Exception safety inside worker loop:** Wrap `task()` in `try { task(); } catch (...) {}` (or `PgConnection`'s `RunOnWorkerPool` already captures `std::current_exception()` into `std::exception_ptr` before returning from the task lambda) so an uncaught exception can never leak `general_running_` or terminate a worker thread.

### 4.4 `DbConfig`, CLI11, `PgServer`, and `PgConnection` Integration

1. **`src/common/config.hpp`:**
   - Add `uint32_t max_worker_threads = 0;` (`0` = auto `max(worker_threads * 8, 64)`).
2. **`src/server/cli_config.cpp`:**
   - Add `--max-worker-threads` (`ROCKSQL_MAX_WORKER_THREADS`), range `[0, 4096]`, default `0`.
   - Validate unconsumed invalid env var via `ValidateUnconsumedEnvVars` (consistent with Phase 3.1).
3. **`src/main.cpp`:**
   - Pass `config.max_worker_threads` into `PgServer(...)` and log `max_worker_threads={}` in `server_started`.
4. **`src/server/pg_server.{hpp,cpp}`:**
   - Extend constructor:
     ```cpp
     PgServer(Database* db, std::string host, uint16_t port,
              uint32_t worker_threads = 0, uint32_t max_connections = 1024,
              uint32_t max_worker_threads = 0);
     ```
   - Replace `std::unique_ptr<asio::thread_pool> worker_pool_` with `std::unique_ptr<WorkerPool> worker_pool_`.
   - Pass `WorkerPoolConfig{.core_threads = worker_threads_, .max_threads = max_worker_threads_}` (letting `WorkerPool` auto-resolve `max_threads` and `reserved_high_threads`).
   - Add accessors:
     - `[[nodiscard]] uint32_t max_worker_threads() const noexcept;`
     - `[[nodiscard]] WorkerPoolStats GetWorkerPoolStats() const noexcept;`
   - In `PgServer::Stop()`: keep exact teardown sequence — `CancelAllForShutdown()` -> `InitiateShutdownOnIoThread()` -> `io_thread_.join()` -> `worker_pool_->Stop()`.
   - In `PgServer::ServeClientFdForTest()`: use a local `WorkerPool` (`core_threads = 1, max_threads = 4, reserved_high_threads = 1`) and call `test_pool.Stop()` after `test_io.run()`.
5. **`src/server/pg_connection.{hpp,cpp}`:**
   - Replace `asio::thread_pool& worker_pool_` with `WorkerPool& worker_pool_`.
   - Implement `RunOnWorkerPool(WorkerPool& pool, WorkerPool::Priority priority, Fn fn)` via `asio::async_initiate` + `asio::post(io_exec, ...)` preserving `std::exception_ptr` propagation and non-default-constructible `Result<T>` return types via `std::optional<Ret>`.
   - Add helper `CurrentTaskPriority()` on `PgConnection`:
     ```cpp
     WorkerPool::Priority CurrentTaskPriority() const noexcept {
       return (session_ && session_->txn_state() != Session::TxnState::IDLE)
                  ? WorkerPool::Priority::HIGH
                  : WorkerPool::Priority::NORMAL;
     }
     ```
   - Use `CurrentTaskPriority()` in ALL 6 `RunOnWorkerPool` call sites (`SimpleQueryMsg`, `ParseMsg`, `BindMsg`, `DescribeMsg`, `ExecuteMsg`, `CloseMsg`).

---

## 5. Verification Strategy

1. **Unit Tests (`rocksql_unit_tests`):**
   - New `tests/unit/worker_pool_test.cpp`:
     - `CompensationThreadUnblocksHolderWhenAllCoreThreadsBlocked`: `core_threads = 2, max_threads = 6`; block both core threads via `ScopedBlockingWait` waiting on a latch released by Task 3; verify Task 3 runs immediately on a compensation thread (`compensation_spawns >= 1`, `blocked_threads` tracked accurately), releases the latch, and all tasks complete.
     - `NestedScopedBlockingWaitIsReentrantAndNoOpOutsidePool`: verify nested `ScopedBlockingWait` only increments/decrements `blocked_threads` once, and running `ScopedBlockingWait` on a non-pool thread is a clean no-op.
     - `HighPriorityReservedLaneSurvivesFullNormalSaturation`: `core_threads = 2, max_threads = 2, reserved_high_threads = 2`; saturate ALL 2 general threads with blocked `NORMAL` tasks + queue 4 more `NORMAL` tasks; submit a `HIGH` task that releases the blocked `NORMAL` tasks; verify `HIGH` executes immediately on the reserved lane (`reserved_spawns >= 1`, `high_dispatches >= 1`) and drains all 6 `NORMAL` tasks cleanly without deadlock.
     - `IdleCompensationAndReservedThreadsShrinkBackToCore`: configure `idle_shrink_timeout_ms = 50`; spike compensation + reserved threads, let them finish, wait for shrink (`current_threads == core_threads`, `idle_retirements >= 2`), then submit new work and verify pool still executes cleanly.
     - `StopDrainsQueuedWorkAndJoinsAllThreads`: submit a burst of mixed `NORMAL`/`HIGH` tasks and immediately call `Stop()`; verify every accepted task executes before `Stop()` returns and post-`Stop()` `Submit()` returns `false`.
   - Extend `tests/unit/logging_cli_test.cpp`: add `ROCKSQL_MAX_WORKER_THREADS` to `ScopedClearRocksqlEnv` and test defaults (`0`), CLI flag, env var fallback, and out-of-range rejection (`> 4096`).
   - Extend `tests/unit/asio_server_test.cpp`: test `PgServer` `max_worker_threads()` defaults/custom values and `GetWorkerPoolStats()`.
2. **Live TCP E2E Starvation Tests (`tests/e2e/test_worker_starvation.py`):**
   - Spawn `rocksql-server` with **`--worker-threads 2 --max-worker-threads 6`** (small deterministic pool so starvation would 100% deadlock without Phase 3.2!):
   - `test_row_lock_starvation_holder_update_and_commit_succeed`: Conn 1 runs `BEGIN; SELECT ... FOR UPDATE;` on `id = 1`; 4 other connections (`> worker_threads = 2`) block on `UPDATE t SET v = v + 1 WHERE id = 1` (verified via `pg_locks` / `pg_stat_activity`!); Conn 1 executes a mid-transaction `UPDATE` AND `COMMIT` (testing BOTH Simple Query and Extended Query via `psycopg`!); verify Conn 1 completes promptly and all 4 waiters subsequently commit with exact final value.
   - `test_max_worker_threads_saturated_holder_progresses_via_reserved_lane`: Spawn `rocksql-server` with **`--worker-threads 2 --max-worker-threads 2`** (general pool capped at 2!); Conn 1 holds `FOR UPDATE` lock; 4 `IDLE` connections pile onto `UPDATE` (saturating `max_worker_threads = 2` completely + queueing 2 more!); Conn 1 executes mid-transaction `UPDATE` + `COMMIT` via the reserved `HIGH` lane and unblocks all 4 connections cleanly!
   - `test_pg_sleep_and_schema_lock_and_deferrable_starvation_protection`:
     - Block all 2 core threads with `SELECT pg_sleep(10)` -> verify a 3rd connection runs `SELECT * FROM pg_stat_activity` and `SELECT pg_terminate_backend(pid)` immediately without hanging!
     - Block 2 connections on `DROP TABLE` / `DEFERRABLE` safe snapshot -> verify the holder commits and unblocks them cleanly!

---

## 6. Left to the Builder

- Internal `WorkerPool` data structures for tracking worker thread handles (`std::unordered_map<uint64_t, std::thread>` vs `std::vector`) and exact `ReapExitedThreads()` batching.
- Exact wording of `pg_server_listening` and `server_started` log fields for `max_worker_threads`.
- Whether `WorkerPool::Stop()` waits for `Submit` calls racing with `Stop()` using a single `mu_` check.
