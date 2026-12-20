// =============================================================================
// tests/unit/partition_parser_test.cpp — Declarative Partitioning Parser Tests
// =============================================================================

#include <gtest/gtest.h>

#include "parser/ast.hpp"
#include "parser/parser.hpp"

namespace rocksql {
namespace {

Result<std::unique_ptr<ast::Statement>> ParseSingle(std::string_view sql) {
  auto res = Parser::Parse(sql);
  if (!res.ok()) {
    return res.status();
  }
  if (res.value().size() != 1u || res.value()[0] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR, "expected 1 statement");
  }
  return std::move(res.value()[0]);
}

TEST(PartitionParserTest, ParsesRangeListHashParentsAndUsingClause) {
  {
    auto res = ParseSingle(
        "CREATE TABLE metrics (dev INT, ts TIMESTAMPTZ, val DOUBLE PRECISION) "
        "PARTITION BY RANGE (ts, dev) USING pax "
        "WITH (columnar_mode = 'tiered', partition_interval = '1 day')");
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value()->kind, ast::StmtKind::CREATE_TABLE);
    const auto& ct = static_cast<const ast::CreateTableStmt&>(*res.value());
    EXPECT_EQ(ct.access_method, "pax");
    ASSERT_TRUE(ct.partition_spec.has_value());
    EXPECT_EQ(ct.partition_spec->strategy, PartitionStrategy::RANGE);
    ASSERT_EQ(ct.partition_spec->key_columns.size(), 2u);
    EXPECT_EQ(ct.partition_spec->key_columns[0], "ts");
    EXPECT_EQ(ct.partition_spec->key_columns[1], "dev");
    EXPECT_EQ(ct.storage_options.size(), 2u);
  }

  {
    auto res = ParseSingle(
        "CREATE TABLE reg (region TEXT, id INT) PARTITION BY LIST (region)");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const ast::CreateTableStmt&>(*res.value());
    ASSERT_TRUE(ct.partition_spec.has_value());
    EXPECT_EQ(ct.partition_spec->strategy, PartitionStrategy::LIST);
  }

  {
    auto res = ParseSingle(
        "CREATE TABLE sess (uid BIGINT) PARTITION BY HASH (uid)");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const ast::CreateTableStmt&>(*res.value());
    ASSERT_TRUE(ct.partition_spec.has_value());
    EXPECT_EQ(ct.partition_spec->strategy, PartitionStrategy::HASH);
  }
}

TEST(PartitionParserTest, ParsesPartitionOfBoundsAndColumnOptions) {
  // RANGE with MINVALUE / MAXVALUE and child column options.
  {
    auto res = ParseSingle(
        "CREATE TABLE p1 PARTITION OF metrics (val WITH OPTIONS NOT NULL) "
        "FOR VALUES FROM (MINVALUE, 0) TO ('2026-12-31', MAXVALUE)");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const ast::CreateTableStmt&>(*res.value());
    ASSERT_TRUE(ct.partition_of_parent.has_value());
    EXPECT_EQ(ct.partition_of_parent->table_name, "metrics");
    ASSERT_EQ(ct.columns.size(), 1u);
    EXPECT_EQ(ct.columns[0].name, "val");
    EXPECT_FALSE(ct.columns[0].nullable);
    ASSERT_TRUE(ct.partition_bound.has_value());
    EXPECT_EQ(ct.partition_bound->strategy, PartitionStrategy::RANGE);
    ASSERT_EQ(ct.partition_bound->range_lower.size(), 2u);
    EXPECT_EQ(ct.partition_bound->range_lower[0].kind,
              PartitionBoundKind::MINVALUE);
    EXPECT_EQ(ct.partition_bound->range_upper[1].kind,
              PartitionBoundKind::MAXVALUE);
  }

  // LIST with NULL.
  {
    auto res = ParseSingle(
        "CREATE TABLE reg_us PARTITION OF reg FOR VALUES IN ('us', NULL)");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const ast::CreateTableStmt&>(*res.value());
    ASSERT_TRUE(ct.partition_bound.has_value());
    EXPECT_EQ(ct.partition_bound->strategy, PartitionStrategy::LIST);
    EXPECT_EQ(ct.partition_bound->list_values.size(), 2u);
  }

  // HASH.
  {
    auto res = ParseSingle(
        "CREATE TABLE sess_0 PARTITION OF sess "
        "FOR VALUES WITH (MODULUS 4, REMAINDER 0)");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const ast::CreateTableStmt&>(*res.value());
    ASSERT_TRUE(ct.partition_bound.has_value());
    EXPECT_EQ(ct.partition_bound->strategy, PartitionStrategy::HASH);
    EXPECT_EQ(ct.partition_bound->hash_modulus, 4);
    EXPECT_EQ(ct.partition_bound->hash_remainder, 0);
  }

  // DEFAULT.
  {
    auto res = ParseSingle("CREATE TABLE reg_def PARTITION OF reg DEFAULT");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& ct = static_cast<const ast::CreateTableStmt&>(*res.value());
    ASSERT_TRUE(ct.partition_bound.has_value());
    EXPECT_TRUE(ct.partition_bound->is_default);
  }
}

TEST(PartitionParserTest, ParsesAttachAndDetachAndRejectsUnsupportedForms) {
  {
    auto res = ParseSingle(
        "ALTER TABLE reg ATTACH PARTITION reg_eu FOR VALUES IN ('eu')");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& at = static_cast<const ast::AlterTableStmt&>(*res.value());
    ASSERT_EQ(at.actions.size(), 1u);
    EXPECT_EQ(at.actions[0].kind, ast::AlterTableActionKind::ATTACH_PARTITION);
    EXPECT_EQ(at.actions[0].partition_target.table_name, "reg_eu");
    ASSERT_TRUE(at.actions[0].partition_bound.has_value());
    EXPECT_EQ(at.actions[0].partition_bound->strategy, PartitionStrategy::LIST);
  }

  {
    auto res = ParseSingle("ALTER TABLE reg DETACH PARTITION reg_eu");
    ASSERT_TRUE(res.ok()) << res.status().message();
    const auto& at = static_cast<const ast::AlterTableStmt&>(*res.value());
    ASSERT_EQ(at.actions.size(), 1u);
    EXPECT_EQ(at.actions[0].kind, ast::AlterTableActionKind::DETACH_PARTITION);
    EXPECT_EQ(at.actions[0].partition_target.table_name, "reg_eu");
  }

  // Unsupported forms return 0A000 cleanly.
  EXPECT_EQ(ParseSingle(
                "CREATE TABLE c PARTITION OF p FOR VALUES IN ('a') "
                "PARTITION BY HASH (id)")
                .status()
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(ParseSingle("CREATE TABLE p (x INT) PARTITION BY RANGE (abs(x))")
                .status()
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(ParseSingle("ALTER TABLE p DETACH PARTITION c CONCURRENTLY")
                .status()
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(ParseSingle("CREATE TABLE c (x INT) INHERITS (p)")
                .status()
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
}

}  // namespace
}  // namespace rocksql
