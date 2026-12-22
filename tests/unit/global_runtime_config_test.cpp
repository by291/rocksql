// =============================================================================
// tests/unit/global_runtime_config_test.cpp — GlobalRuntimeConfig Unit Tests
// =============================================================================
//
// Validates process-global `GLOBAL_ADMIN` live runtime knob management in
// `src/server/global_runtime_config.hpp`:
//   - Default initialization and `DbConfig` seeding across all 8 knobs.
//   - `cagg_refresh_interval_ms` clamping to `[0, kMaxCaggRefreshIntervalMs]`
//     in both constructor and setter (including observer argument clamping).
//   - Observer delivery strictly outside `observer_mu_` (verified via
//     re-entrant observer mutation inside the callback without deadlock).
//   - `ClearObservers()` stops future callback invocations while preserving
//     atomic knob updates.
//   - Smoke test exercising shared `tests/common/test_db_fixture.hpp` helpers.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "server/global_runtime_config.hpp"
#include "tests/common/test_db_fixture.hpp"

namespace rocksql {
namespace {

TEST(GlobalRuntimeConfigTest, DefaultAndDbConfigInitialization) {
  GlobalRuntimeConfig defaults;
  EXPECT_EQ(defaults.tiered_patch_compact_rows(),
            kDefaultTieredPatchCompactRows);
  EXPECT_EQ(defaults.tiered_patch_compact_bytes(),
            kDefaultTieredPatchCompactBytes);
  EXPECT_EQ(defaults.pax_staging_flush_rows(), kDefaultPaxStagingFlushRows);
  EXPECT_EQ(defaults.pax_staging_flush_bytes(), kDefaultPaxStagingFlushBytes);
  EXPECT_EQ(defaults.pax_staging_flush_interval_ms(),
            kDefaultPaxStagingFlushIntervalMs);
  EXPECT_EQ(defaults.pax_compaction_min_segments(),
            kDefaultPaxCompactionMinSegments);
  EXPECT_EQ(defaults.pax_enable_ts_codecs(), kDefaultPaxEnableTsCodecs);
  EXPECT_EQ(defaults.cagg_refresh_interval_ms(), 0);

  // Verify non-observer setters update their respective atomic slots.
  defaults.SetTieredPatchCompactRows(1234);
  defaults.SetTieredPatchCompactBytes(56789);
  defaults.SetPaxStagingFlushRows(42);
  defaults.SetPaxStagingFlushBytes(8192);
  defaults.SetPaxStagingFlushIntervalMs(250);
  defaults.SetPaxCompactionMinSegments(12);
  EXPECT_EQ(defaults.tiered_patch_compact_rows(), 1234u);
  EXPECT_EQ(defaults.tiered_patch_compact_bytes(), 56789u);
  EXPECT_EQ(defaults.pax_staging_flush_rows(), 42u);
  EXPECT_EQ(defaults.pax_staging_flush_bytes(), 8192u);
  EXPECT_EQ(defaults.pax_staging_flush_interval_ms(), 250u);
  EXPECT_EQ(defaults.pax_compaction_min_segments(), 12u);

  // Verify `DbConfig` constructor seeds every field explicitly.
  DbConfig cfg;
  cfg.tiered_patch_compact_rows = 2048;
  cfg.tiered_patch_compact_bytes = 1048576;
  cfg.pax_staging_flush_rows = 512;
  cfg.pax_staging_flush_bytes = 262144;
  cfg.pax_staging_flush_interval_ms = 1500;
  cfg.pax_compaction_min_segments = 6;
  cfg.pax_enable_ts_codecs = false;
  cfg.cagg_refresh_interval_ms = 750;

  GlobalRuntimeConfig seeded(cfg);
  EXPECT_EQ(seeded.tiered_patch_compact_rows(), 2048u);
  EXPECT_EQ(seeded.tiered_patch_compact_bytes(), 1048576u);
  EXPECT_EQ(seeded.pax_staging_flush_rows(), 512u);
  EXPECT_EQ(seeded.pax_staging_flush_bytes(), 262144u);
  EXPECT_EQ(seeded.pax_staging_flush_interval_ms(), 1500u);
  EXPECT_EQ(seeded.pax_compaction_min_segments(), 6u);
  EXPECT_FALSE(seeded.pax_enable_ts_codecs());
  EXPECT_EQ(seeded.cagg_refresh_interval_ms(), 750);
}

TEST(GlobalRuntimeConfigTest, CaggRefreshIntervalClampsInCtorAndSetter) {
  // Constructor clamping below 0 and above `kMaxCaggRefreshIntervalMs`.
  {
    DbConfig neg_cfg;
    neg_cfg.cagg_refresh_interval_ms = -1;
    GlobalRuntimeConfig neg(neg_cfg);
    EXPECT_EQ(neg.cagg_refresh_interval_ms(), 0);

    DbConfig min_cfg;
    min_cfg.cagg_refresh_interval_ms = std::numeric_limits<int64_t>::min();
    GlobalRuntimeConfig min_val(min_cfg);
    EXPECT_EQ(min_val.cagg_refresh_interval_ms(), 0);

    DbConfig high_cfg;
    high_cfg.cagg_refresh_interval_ms = kMaxCaggRefreshIntervalMs + 1;
    GlobalRuntimeConfig high(high_cfg);
    EXPECT_EQ(high.cagg_refresh_interval_ms(), kMaxCaggRefreshIntervalMs);

    DbConfig max_cfg;
    max_cfg.cagg_refresh_interval_ms = std::numeric_limits<int64_t>::max();
    GlobalRuntimeConfig max_val(max_cfg);
    EXPECT_EQ(max_val.cagg_refresh_interval_ms(), kMaxCaggRefreshIntervalMs);

    DbConfig exact_cfg;
    exact_cfg.cagg_refresh_interval_ms = kMaxCaggRefreshIntervalMs;
    GlobalRuntimeConfig exact(exact_cfg);
    EXPECT_EQ(exact.cagg_refresh_interval_ms(), kMaxCaggRefreshIntervalMs);
  }

  // Setter clamping must also forward the clamped value to the observer.
  GlobalRuntimeConfig cfg;
  std::vector<uint64_t> observed;
  cfg.SetCaggRefreshIntervalObserver(
      [&observed](uint64_t ms) { observed.push_back(ms); });

  cfg.SetCaggRefreshIntervalMs(-500);
  EXPECT_EQ(cfg.cagg_refresh_interval_ms(), 0);

  cfg.SetCaggRefreshIntervalMs(kMaxCaggRefreshIntervalMs + 999);
  EXPECT_EQ(cfg.cagg_refresh_interval_ms(), kMaxCaggRefreshIntervalMs);

  cfg.SetCaggRefreshIntervalMs(1250);
  EXPECT_EQ(cfg.cagg_refresh_interval_ms(), 1250);

  EXPECT_EQ(observed,
            (std::vector<uint64_t>{
                0u, static_cast<uint64_t>(kMaxCaggRefreshIntervalMs), 1250u}));
}

TEST(GlobalRuntimeConfigTest, ObserversFireOutsideLockAndClearStopsDelivery) {
  GlobalRuntimeConfig cfg;
  std::vector<bool> pax_events;
  std::vector<uint64_t> cagg_events;

  cfg.SetPaxEnableTsCodecsObserver([&](bool enabled) {
    pax_events.push_back(enabled);
    // Re-entering `ClearObservers()` inside the callback succeeds only if
    // `observer_mu_` is released prior to observer invocation.
    if (!enabled) {
      cfg.ClearObservers();
    }
  });
  cfg.SetCaggRefreshIntervalObserver(
      [&](uint64_t interval_ms) { cagg_events.push_back(interval_ms); });

  cfg.SetCaggRefreshIntervalMs(2500);
  cfg.SetPaxEnableTsCodecs(true);
  EXPECT_EQ(cagg_events, (std::vector<uint64_t>{2500u}));
  EXPECT_EQ(pax_events, (std::vector<bool>{true}));

  // Trigger callback that calls `ClearObservers()`, proving lock-free callback
  // execution and verifying subsequent mutations emit zero notifications.
  cfg.SetPaxEnableTsCodecs(false);
  EXPECT_FALSE(cfg.pax_enable_ts_codecs());
  EXPECT_EQ(pax_events, (std::vector<bool>{true, false}));

  cfg.SetPaxEnableTsCodecs(true);
  cfg.SetCaggRefreshIntervalMs(900);
  EXPECT_TRUE(cfg.pax_enable_ts_codecs());
  EXPECT_EQ(cfg.cagg_refresh_interval_ms(), 900);
  EXPECT_EQ(pax_events, (std::vector<bool>{true, false}));
  EXPECT_EQ(cagg_events, (std::vector<uint64_t>{2500u}));
}

TEST(GlobalRuntimeConfigTest, TestDbFixtureSmoke) {
  std::filesystem::path created_path;
  {
    test::ScopedTempDir dir("rocksql/fixture smoke");
    created_path = dir.path();

    // Verify prefix sanitization flattened `/` and space into `_`.
    EXPECT_EQ(created_path.filename().string().find('/'), std::string::npos);
    EXPECT_EQ(created_path.filename().string().find(' '), std::string::npos);
    EXPECT_TRUE(dir.CreateDir());
    EXPECT_TRUE(std::filesystem::is_directory(created_path));

    auto db = test::OpenTestDbWith(
        dir, [](DbConfig& cfg) { cfg.gc_interval_ms = 0; });
    ASSERT_NE(db, nullptr);
    EXPECT_TRUE(std::filesystem::exists(created_path));

    auto sess = db->CreateSession();
    ASSERT_NE(sess, nullptr);

    test::ExecOk(*sess, "CREATE TABLE smoke (id INT PRIMARY KEY, v TEXT)");
    const QueryResult ins =
        test::MustExecOne(*sess, "INSERT INTO smoke VALUES (1, 'ok')");
    EXPECT_EQ(ins.rows_affected, 1u);

    const QueryResult sel =
        test::MustExec(*sess, "SELECT id, v FROM smoke WHERE id = 1");
    ASSERT_EQ(sel.rows.size(), 1u);
    EXPECT_EQ(sel.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(sel.rows[0][1].GetText(), "ok");

    EXPECT_EQ(test::ScalarText(*sess, "SELECT v FROM smoke WHERE id = 1"),
              "ok");
    EXPECT_EQ(test::QueryInt8Scalar(*sess, "SELECT id FROM smoke WHERE id = 1"),
              1);
    EXPECT_EQ(test::QueryInt8Scalar(*sess, "SELECT COUNT(*) FROM smoke"), 1);

    EXPECT_EQ(test::ExecStatus(*sess, "SELECT 1").sql_state(), SqlState::OK);
    const auto bad = test::ExecSql(*sess, "SELECT * FROM no_such_smoke_tbl");
    ASSERT_FALSE(bad.ok());
    EXPECT_EQ(bad.status().sql_state(), SqlState::UNDEFINED_TABLE);
    EXPECT_EQ(
        test::ExecErr(*sess, "SELECT * FROM no_such_smoke_tbl").sql_state(),
        SqlState::UNDEFINED_TABLE);

    const std::string plan =
        test::ExplainSql(*sess, "SELECT id, v FROM smoke WHERE id = 1");
    EXPECT_FALSE(plan.empty());
    EXPECT_EQ(test::ExplainText(*sess, "SELECT id, v FROM smoke WHERE id = 1"),
              plan);
  }

  // `ScopedTempDir` cleans up its directory non-throwingly on scope exit.
  std::error_code ec;
  EXPECT_FALSE(std::filesystem::exists(created_path, ec));
  EXPECT_FALSE(ec);
}

class EmbeddedDbFixtureSmokeTest : public test::EmbeddedDbTest {
 protected:
  EmbeddedDbFixtureSmokeTest() : EmbeddedDbTest("rocksql_embedded_smoke") {}
};

TEST_F(EmbeddedDbFixtureSmokeTest, MemberForwardsWork) {
  ExecOk("CREATE TABLE items (id INT PRIMARY KEY, label TEXT)");
  ExecOk("INSERT INTO items VALUES (7, 'seven')");
  EXPECT_EQ(QueryInt8Scalar("SELECT id FROM items WHERE id = 7"), 7);
  EXPECT_EQ(ScalarText("SELECT label FROM items WHERE id = 7"), "seven");
  EXPECT_EQ(ExecErr("SELECT * FROM missing_items").sql_state(),
            SqlState::UNDEFINED_TABLE);
  EXPECT_FALSE(ExplainText("SELECT id FROM items").empty());
}

}  // namespace
}  // namespace rocksql
