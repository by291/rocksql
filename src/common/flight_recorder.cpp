// =============================================================================
// common/flight_recorder.cpp — Lock-Free Sharded Flight Recorder Implementation
// =============================================================================

#include "common/flight_recorder.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <ctime>
#include <memory>
#include <mutex>
#include <thread>

#if defined(__APPLE__)
#include <pthread.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace rocksql {
namespace {

constexpr size_t kNumShards = 16;
constexpr size_t kSlotsPerShard = 2048;
constexpr size_t kSlotMask = kSlotsPerShard - 1;
constexpr size_t kMaxDumpEvents = 4096;

// Exactly one 64-byte CPU cache line. Every field is a 64-bit atomic word so
// concurrent lock-free seqlock snapshots remain formally race-free under C++20
// and ThreadSanitizer (TSan).
struct alignas(64) FlightSlot {
  // 0 = empty; odd `(local_seq << 1) | 1` = write in progress;
  // even `local_seq << 1` = committed record.
  std::atomic<uint64_t> seq{0};
  std::atomic<uint64_t> ts_ns{0};
  // High 32 bits: conn_id; Low 32 bits: OS tid (low 32 bits).
  std::atomic<uint64_t> conn_tid{0};
  // Bits [16..63]: 48-bit txn_id; Bits [8..15]: LogComp; Bits [0..7]: event.
  std::atomic<uint64_t> txn_comp_ev{0};
  std::atomic<uint64_t> query_id{0};
  std::atomic<uint64_t> arg0{0};
  std::atomic<uint64_t> arg1{0};
  std::atomic<uint64_t> arg2{0};
};

static_assert(sizeof(FlightSlot) == 64,
              "FlightSlot must occupy exactly one 64-byte cache line");
static_assert(alignof(FlightSlot) == 64,
              "FlightSlot must be 64-byte cache-line aligned");

struct alignas(64) FlightShard {
  alignas(64) std::atomic<uint64_t> write_seq{0};
  std::array<FlightSlot, kSlotsPerShard> slots{};
};

struct FlightRingStorage {
  std::array<FlightShard, kNumShards> shards{};
};

// Lazily allocated process-wide 2 MiB ring storage (`16 * 2048 * 64B = 2 MiB`).
// Once allocated it lives for process duration (immortal singleton) so late
// shutdown logs or `CRITICAL` dumps during static teardown can never race
// destruction of the ring buffer.
std::once_flag g_ring_init_once;
FlightRingStorage* g_ring_storage = nullptr;

FlightRingStorage* EnsureRingStorage() noexcept {
  try {
    std::call_once(g_ring_init_once, []() {
      g_ring_storage = new (std::nothrow) FlightRingStorage();
    });
  } catch (...) {}
  return g_ring_storage;
}

uint32_t CurrentOsTid32() noexcept {
#if defined(__APPLE__)
  uint64_t tid = 0;
  (void)pthread_threadid_np(nullptr, &tid);
  return static_cast<uint32_t>(tid);
#elif defined(__linux__)
  return static_cast<uint32_t>(::syscall(SYS_gettid));
#else
  return static_cast<uint32_t>(
      std::hash<std::thread::id>{}(std::this_thread::get_id()));
#endif
}

uint64_t CurrentUtcEpochNs() noexcept {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now);
  return ns.count() > 0 ? static_cast<uint64_t>(ns.count()) : 0u;
}

size_t ShardForTid(uint32_t tid) noexcept {
  // Fibonacci hash spreads sequential OS thread IDs uniformly across 16 shards.
  const uint64_t mixed = static_cast<uint64_t>(tid) * 11400714819323198485ULL;
  return static_cast<size_t>(mixed >> 60) & (kNumShards - 1);
}

std::string FormatUtcNs(uint64_t ts_ns) {
  const std::time_t secs = static_cast<std::time_t>(ts_ns / 1'000'000'000ULL);
  const uint32_t ms =
      static_cast<uint32_t>((ts_ns % 1'000'000'000ULL) / 1'000'000ULL);
  std::tm utc_tm{};
  ::gmtime_r(&secs, &utc_tm);
  return fmt::format("{:04d}-{:02d}-{:02d}T{:02d}:{:02d}:{:02d}.{:03d}Z",
                     utc_tm.tm_year + 1900, utc_tm.tm_mon + 1, utc_tm.tm_mday,
                     utc_tm.tm_hour, utc_tm.tm_min, utc_tm.tm_sec, ms);
}

}  // namespace

const char* FlightEventName(FlightEvent event) noexcept {
  switch (event) {
    case FlightEvent::NONE:
      return "none";
    case FlightEvent::DB_OPEN:
      return "db_open";
    case FlightEvent::DB_CLOSE:
      return "db_close";
    case FlightEvent::LOG_REOPEN:
      return "log_reopen";
    case FlightEvent::WAL_SYNC_POISONED:
      return "wal_sync_poisoned";
    case FlightEvent::WAL_SYNC_SLOW:
      return "wal_sync_slow";
    case FlightEvent::DEADLOCK_DETECTED:
      return "deadlock_detected";
    case FlightEvent::LOCK_TIMEOUT:
      return "lock_timeout";
    case FlightEvent::LOCK_ESCALATED:
      return "lock_escalated";
    case FlightEvent::SSI_ABORT:
      return "ssi_abort";
    case FlightEvent::CHANGE_STREAM_RESYNC:
      return "change_stream_resync";
    case FlightEvent::ROCKSDB_STALL:
      return "rocksdb_stall";
    case FlightEvent::ROCKSDB_BG_ERROR:
      return "rocksdb_bg_error";
    case FlightEvent::SPILL_QUOTA_EXCEEDED:
      return "spill_quota_exceeded";
    case FlightEvent::MEM_POOL_EXHAUSTED:
      return "mem_pool_exhausted";
    case FlightEvent::ELASTIC_CACHE_RESIZED:
      return "elastic_cache_resized";
    case FlightEvent::SCHED_QUEUE_FULL:
      return "sched_queue_full";
    case FlightEvent::COL_REPLICA_ACTIVATED:
      return "col_replica_activated";
    case FlightEvent::COL_RESYNC_REBUILD:
      return "col_resync_rebuild";
    case FlightEvent::COL_COMPACT_COMPLETE:
      return "col_compact_complete";
    case FlightEvent::COL_SCAN_FALLBACK:
      return "col_scan_fallback";
    case FlightEvent::AQE_EMPTY_BUILD_SKIP:
      return "aqe_empty_build_skip";
    case FlightEvent::AQE_INLJ_TO_HJ:
      return "aqe_inlj_to_hj";
    case FlightEvent::AQE_DOP_ADJUST:
      return "aqe_dop_adjust";
    case FlightEvent::PARALLEL_GATHER_FALLBACK:
      return "parallel_gather_fallback";
    case FlightEvent::OP_SPILL_START:
      return "op_spill_start";
    case FlightEvent::HJ_SKEW_SLICE:
      return "hj_skew_slice";
    case FlightEvent::SORT_MULTIPASS_COMPACT:
      return "sort_multipass_compact";
    case FlightEvent::DAG_CYCLE_DETECTED:
      return "dag_cycle_detected";
    case FlightEvent::DPHYP_BUDGET_EXCEEDED:
      return "dphyp_budget_exceeded";
    case FlightEvent::JOIN_GOO_FALLBACK:
      return "join_goo_fallback";
    case FlightEvent::JOIN_AST_FALLBACK:
      return "join_ast_fallback";
    case FlightEvent::OPT_NON_CONVERGE:
      return "opt_non_converge";
    case FlightEvent::PSP_VARIANT_EVICT:
      return "psp_variant_evict";
    case FlightEvent::PLAN_CACHE_INVALIDATE:
      return "plan_cache_invalidate";
  }

  return "unknown";
}

void RecordFlightEvent(LogComp comp, FlightEvent event, int64_t arg0,
                       int64_t arg1, int64_t arg2) noexcept {
  FlightRingStorage* ring = EnsureRingStorage();
  if (ring == nullptr) {
    return;
  }

  const uint32_t tid = CurrentOsTid32();
  const size_t shard_idx = ShardForTid(tid);
  FlightShard& shard = ring->shards[shard_idx];

  const uint64_t local_seq =
      shard.write_seq.fetch_add(1, std::memory_order_relaxed) + 1;
  FlightSlot& slot = shard.slots[(local_seq - 1) & kSlotMask];

  const LogContext ctx = CurrentLogContext();
  const uint64_t ts_ns = CurrentUtcEpochNs();
  const uint64_t conn_tid =
      (static_cast<uint64_t>(ctx.conn_id) << 32) | static_cast<uint64_t>(tid);
  const uint64_t txn48 = ctx.txn_id & 0x0000FFFFFFFFFFFFULL;
  const uint64_t txn_comp_ev = (txn48 << 16) |
                               ((static_cast<uint64_t>(comp) & 0xFFULL) << 8) |
                               (static_cast<uint64_t>(event) & 0xFFULL);

  // Publish odd "write-in-progress" marker, write all 7 atomic payload words
  // relaxed, then publish even committed sequence with release semantics.
  slot.seq.store((local_seq << 1) | 1ULL, std::memory_order_release);
  slot.ts_ns.store(ts_ns, std::memory_order_relaxed);
  slot.conn_tid.store(conn_tid, std::memory_order_relaxed);
  slot.txn_comp_ev.store(txn_comp_ev, std::memory_order_relaxed);
  slot.query_id.store(ctx.query_id, std::memory_order_relaxed);
  slot.arg0.store(static_cast<uint64_t>(arg0), std::memory_order_relaxed);
  slot.arg1.store(static_cast<uint64_t>(arg1), std::memory_order_relaxed);
  slot.arg2.store(static_cast<uint64_t>(arg2), std::memory_order_relaxed);
  slot.seq.store(local_seq << 1, std::memory_order_release);
}

std::vector<FlightRecord> SnapshotFlightRecorder(size_t max_events) {
  std::vector<FlightRecord> out;
  if (max_events == 0) {
    return out;
  }

  FlightRingStorage* ring = EnsureRingStorage();
  if (ring == nullptr) {
    return out;
  }

  out.reserve(std::min<size_t>(max_events * 2, kNumShards * kSlotsPerShard));

  for (size_t s = 0; s < kNumShards; ++s) {
    const FlightShard& shard = ring->shards[s];
    if (shard.write_seq.load(std::memory_order_relaxed) == 0) {
      continue;
    }

    for (size_t i = 0; i < kSlotsPerShard; ++i) {
      const FlightSlot& slot = shard.slots[i];

      // Retry briefly if we observe an in-flight odd sequence marker.
      for (int attempt = 0; attempt < 3; ++attempt) {
        const uint64_t s1 = slot.seq.load(std::memory_order_acquire);
        if (s1 == 0) {
          break;
        }
        if ((s1 & 1ULL) != 0) {
          continue;
        }

        const uint64_t ts_ns = slot.ts_ns.load(std::memory_order_relaxed);
        const uint64_t conn_tid = slot.conn_tid.load(std::memory_order_relaxed);
        const uint64_t txn_comp_ev =
            slot.txn_comp_ev.load(std::memory_order_relaxed);
        const uint64_t query_id = slot.query_id.load(std::memory_order_relaxed);
        const uint64_t arg0 = slot.arg0.load(std::memory_order_relaxed);
        const uint64_t arg1 = slot.arg1.load(std::memory_order_relaxed);
        const uint64_t arg2 = slot.arg2.load(std::memory_order_relaxed);

        const uint64_t s2 = slot.seq.load(std::memory_order_acquire);
        if (s1 != s2) {
          continue;
        }

        const uint8_t raw_comp =
            static_cast<uint8_t>((txn_comp_ev >> 8) & 0xFF);
        FlightRecord rec;
        rec.seq = s1 >> 1;
        rec.ts_ns = ts_ns;
        rec.tid = static_cast<uint32_t>(conn_tid & 0xFFFFFFFFULL);
        rec.conn_id = static_cast<uint32_t>(conn_tid >> 32);
        rec.txn_id = txn_comp_ev >> 16;
        rec.query_id = query_id;
        rec.comp = (raw_comp < kLogCompCount) ? static_cast<LogComp>(raw_comp)
                                              : LogComp::OPS;
        rec.event = static_cast<FlightEvent>(txn_comp_ev & 0xFF);
        rec.shard_id = static_cast<uint8_t>(s);
        rec.arg0 = static_cast<int64_t>(arg0);
        rec.arg1 = static_cast<int64_t>(arg1);
        rec.arg2 = static_cast<int64_t>(arg2);
        out.push_back(rec);
        break;
      }
    }
  }

  // Order newest-first deterministically across shards.
  std::sort(out.begin(), out.end(),
            [](const FlightRecord& a, const FlightRecord& b) {
              if (a.ts_ns != b.ts_ns) {
                return a.ts_ns > b.ts_ns;
              }
              if (a.shard_id != b.shard_id) {
                return a.shard_id > b.shard_id;
              }
              return a.seq > b.seq;
            });

  if (out.size() > max_events) {
    out.resize(max_events);
  }
  return out;
}

std::string FormatDiagnosticsDump(size_t max_events) {
  const size_t clamped = std::clamp<size_t>(max_events, 1u, kMaxDumpEvents);
  const LogStatsSnapshot log_stats = GetLogStats();
  const std::string comp_levels = FormatComponentLogLevels();
  const std::vector<FlightRecord> records = SnapshotFlightRecorder(clamped);

  fmt::memory_buffer buf;
  fmt::format_to(
      std::back_inserter(buf),
      "=== RockSQL Diagnostics Dump ===\n"
      "log_level={} log_format={} log_components=\"{}\" async_mode={} "
      "async_queue={} dropped_logs={} emitted=[trace:{} debug:{} info:{} "
      "warn:{} error:{} critical:{}]\n"
      "flight_recorder_events={} (newest first)\n",
      LogLevelName(GetGlobalLogLevel()), LogFormatName(GetLogFormat()),
      comp_levels, log_stats.async_mode, log_stats.async_queue_size,
      log_stats.dropped_async_messages,
      log_stats.emitted_by_level[static_cast<size_t>(LogLevel::TRACE)],
      log_stats.emitted_by_level[static_cast<size_t>(LogLevel::DEBUG)],
      log_stats.emitted_by_level[static_cast<size_t>(LogLevel::INFO)],
      log_stats.emitted_by_level[static_cast<size_t>(LogLevel::WARN)],
      log_stats.emitted_by_level[static_cast<size_t>(LogLevel::ERROR)],
      log_stats.emitted_by_level[static_cast<size_t>(LogLevel::CRITICAL)],
      records.size());

  for (const FlightRecord& r : records) {
    fmt::format_to(
        std::back_inserter(buf),
        "{} shard={} seq={} tid={} [{}] {} conn_id={} txn_id={} qid={} "
        "arg0={} arg1={} arg2={}\n",
        FormatUtcNs(r.ts_ns), r.shard_id, r.seq, r.tid, LogCompName(r.comp),
        FlightEventName(r.event), r.conn_id, r.txn_id, r.query_id, r.arg0,
        r.arg1, r.arg2);
  }

  return std::string(buf.data(), buf.size());
}

void ClearFlightRecorderForTest() noexcept {
  FlightRingStorage* ring = EnsureRingStorage();
  if (ring == nullptr) {
    return;
  }

  for (FlightShard& shard : ring->shards) {
    shard.write_seq.store(0, std::memory_order_release);
    for (FlightSlot& slot : shard.slots) {
      slot.seq.store(0, std::memory_order_release);
    }
  }
}

}  // namespace rocksql
