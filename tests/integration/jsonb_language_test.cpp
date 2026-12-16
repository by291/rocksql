// =============================================================================
// tests/integration/jsonb_language_test.cpp — End-to-End JSONB Language Tests
// =============================================================================
//
// Integration tests covering RockSQL's JSONB language foundation:
//   - Zero-DOM mutating functions (`jsonb_set_lax`, `jsonb_insert`,
//     `jsonb_object`, `jsonb_concat`, `jsonb_delete`, `jsonb_delete_path`,
//     `jsonb - text[]`).
//   - Generic `WITH ORDINALITY` (on `generate_series`, `unnest`, and JSONB TVFs)
//     and `coldeflist` (`AS alias(c1 t1, ...)`).
//   - JSONB expansion & record functions (`jsonb_array_elements(_text)`,
//     `jsonb_each(_text)`, `jsonb_object_keys`, `jsonb_to_record(set)`,
//     `jsonb_populate_record(set)` both scalar and TVF) with `LATERAL`,
//     `LEFT JOIN`, `WITH ORDINALITY`, and `ColumnPruning`.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class JsonbLanguageTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_jsonb_lang_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);

    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(db_dir_, ec);
  }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecErr(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected SQL failure: " << sql;
    return res.ok() ? Status::Ok() : res.status();
  }

  std::string ScalarText(Session& sess, std::string_view sql) {
    QueryResult qr = ExecOk(sess, sql);
    EXPECT_EQ(qr.rows.size(), 1u) << sql;
    EXPECT_GE(qr.rows[0].size(), 1u) << sql;
    if (qr.rows.empty() || qr.rows[0].empty()) {
      return "";
    }
    return qr.rows[0][0].IsNull()
               ? "<NULL>"
               : qr.rows[0][0].ToPgText(sess.effective_timezone().get());
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(JsonbLanguageTest, MutatingFunctionsAndDeleteTextArrayOperator) {
  Session sess(db_.get());

  // `jsonb_set_lax` across all 4 null_value_treatment modes.
  EXPECT_EQ(ScalarText(sess,
                       "SELECT jsonb_set_lax('{\"a\":1,\"b\":2}'::jsonb, "
                       "'{a}', NULL)"),
            R"({"a": null, "b": 2})");
  EXPECT_EQ(ScalarText(sess,
                       "SELECT jsonb_set_lax('{\"a\":1,\"b\":2}'::jsonb, "
                       "'{a}', NULL, true, 'return_target')"),
            R"({"a": 1, "b": 2})");
  EXPECT_EQ(ScalarText(sess,
                       "SELECT jsonb_set_lax('{\"a\":1,\"b\":2}'::jsonb, "
                       "'{a}', NULL, true, 'delete_key')"),
            R"({"b": 2})");
  EXPECT_EQ(ExecErr(sess,
                    "SELECT jsonb_set_lax('{\"a\":1}'::jsonb, '{a}', NULL, "
                    "true, 'raise_exception')")
                .sql_state(),
            SqlState::NULL_VALUE_NOT_ALLOWED);
  EXPECT_EQ(ExecErr(sess,
                    "SELECT jsonb_set_lax('{\"a\":1}'::jsonb, '{a}', NULL, "
                    "true, 'bogus')")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // `jsonb_insert` on objects and arrays.
  EXPECT_EQ(ScalarText(sess,
                       "SELECT jsonb_insert('{\"a\":[0,1,2]}'::jsonb, "
                       "'{a, 1}', '\"new\"')"),
            R"({"a": [0, "new", 1, 2]})");
  EXPECT_EQ(ScalarText(sess,
                       "SELECT jsonb_insert('{\"a\":[0,1,2]}'::jsonb, "
                       "'{a, 1}', '\"new\"', true)"),
            R"({"a": [0, 1, "new", 2]})");
  EXPECT_EQ(ScalarText(sess,
                       "SELECT jsonb_insert('{\"a\":1}'::jsonb, '{a}', '9')"),
            R"({"a": 1})");
  EXPECT_EQ(ScalarText(sess,
                       "SELECT jsonb_insert('{\"a\":1}'::jsonb, '{b}', '9')"),
            R"({"a": 1, "b": 9})");

  // `jsonb - text[]`, `jsonb_delete`, `jsonb_delete_path`, `jsonb_concat`.
  EXPECT_EQ(ScalarText(sess,
                       "SELECT '{\"a\":1,\"b\":2,\"c\":3}'::jsonb - "
                       "ARRAY['a', 'c']"),
            R"({"b": 2})");
  EXPECT_EQ(ScalarText(sess,
                       "SELECT '[\"x\",\"y\",\"z\",\"x\"]'::jsonb - "
                       "ARRAY['x', 'z']"),
            R"(["y"])");
  EXPECT_EQ(ScalarText(sess,
                       "SELECT jsonb_delete('{\"a\":1,\"b\":2}'::jsonb, 'a')"),
            R"({"b": 2})");
  EXPECT_EQ(ScalarText(sess,
                       "SELECT jsonb_delete_path('{\"a\":{\"b\":1,\"c\":2}}'"
                       "::jsonb, ARRAY['a','b'])"),
            R"({"a": {"c": 2}})");
  EXPECT_EQ(ScalarText(sess,
                       "SELECT jsonb_concat('{\"a\":1}'::jsonb, "
                       "'{\"b\":2}'::jsonb)"),
            R"({"a": 1, "b": 2})");

  // `jsonb_object` 1-arg and 2-arg forms.
  EXPECT_EQ(ScalarText(sess,
                       "SELECT jsonb_object(ARRAY['k1','v1','k2','v2'])"),
            R"({"k1": "v1", "k2": "v2"})");
  EXPECT_EQ(ScalarText(sess,
                       "SELECT jsonb_object(ARRAY['k1','k2'], "
                       "ARRAY['v1', NULL])"),
            R"({"k1": "v1", "k2": null})");
  EXPECT_EQ(ExecErr(sess, "SELECT jsonb_object(ARRAY['k1'])").sql_state(),
            SqlState::ARRAY_SUBSCRIPT_ERROR);
  EXPECT_EQ(ExecErr(sess, "SELECT jsonb_object(ARRAY['k1','k2'], ARRAY['v1'])")
                .sql_state(),
            SqlState::ARRAY_SUBSCRIPT_ERROR);
}

TEST_F(JsonbLanguageTest, GenericWithOrdinalityAndJsonbExpansionTvfs) {
  Session sess(db_.get());

  // 1. Generic `WITH ORDINALITY` works on existing `generate_series` & `unnest`.
  {
    QueryResult qr = ExecOk(
        sess,
        "SELECT x, ord FROM generate_series(10, 12) WITH ORDINALITY AS t(x, ord)");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 10);
    EXPECT_EQ(qr.rows[0][1].GetInt8(), 1);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 12);
    EXPECT_EQ(qr.rows[2][1].GetInt8(), 3);
  }

  // `EXPLAIN` renders `WITH ORDINALITY`.
  {
    QueryResult qr = ExecOk(
        sess,
        "EXPLAIN SELECT * FROM unnest(ARRAY['a','b']) WITH ORDINALITY");
    bool saw_ord = false;
    for (const auto& row : qr.rows) {
      if (row[0].GetText().find("WITH ORDINALITY") != std::string::npos) {
        saw_ord = true;
      }
    }
    EXPECT_TRUE(saw_ord);
  }

  // Non-record TVF rejects `coldeflist` with `42601`.
  EXPECT_EQ(ExecErr(sess,
                    "SELECT * FROM unnest(ARRAY[1,2]) AS t(a INT)")
                .sql_state(),
            SqlState::SYNTAX_ERROR);

  // 2. `jsonb_array_elements(_text)` + `LATERAL` + `LEFT JOIN` + `WITH ORDINALITY`
  //    + column pruning (selecting only `ordinality`).
  ExecOk(sess, "CREATE TABLE docs (id INT PRIMARY KEY, doc JSONB)");
  ExecOk(sess, R"(
    INSERT INTO docs VALUES
      (1, '{"items": ["alpha", "beta"], "meta": {"k": 10, "m": null}}'),
      (2, '{"items": [], "meta": {"z": "hi"}}'),
      (3, '{"items": null}')
  )");

  // JSON `null` (distinct from SQL NULL) in `items` raises `22023`.
  EXPECT_EQ(ExecErr(sess, R"(
      SELECT d.id, e.val
      FROM docs d,
           LATERAL jsonb_array_elements_text(d.doc -> 'items') AS e(val)
    )")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Replace id=3 with `'{}'` so `d.doc -> 'items'` evaluates to SQL NULL.
  ExecOk(sess, "UPDATE docs SET doc = '{}' WHERE id = 3");
  {
    QueryResult qr = ExecOk(sess, R"(
      SELECT d.id, e.val, e.ord
      FROM docs d
      LEFT JOIN LATERAL jsonb_array_elements_text(d.doc -> 'items')
        WITH ORDINALITY AS e(val, ord) ON TRUE
      ORDER BY d.id, e.ord
    )");
    ASSERT_EQ(qr.rows.size(), 4u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[0][1].GetText(), "alpha");
    EXPECT_EQ(qr.rows[0][2].GetInt8(), 1);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[1][1].GetText(), "beta");
    EXPECT_EQ(qr.rows[1][2].GetInt8(), 2);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 2);
    EXPECT_TRUE(qr.rows[2][1].IsNull());
    EXPECT_TRUE(qr.rows[2][2].IsNull());
    EXPECT_EQ(qr.rows[3][0].GetInt4(), 3);
    EXPECT_TRUE(qr.rows[3][1].IsNull());
    EXPECT_TRUE(qr.rows[3][2].IsNull());
  }

  // Verify `LATERAL` ordinality resets to 1 for each outer row and works when
  // column pruning projects ONLY `ordinality`.
  ExecOk(sess, R"(
    UPDATE docs SET doc = '{"items": ["x", "y", "z"]}' WHERE id = 2
  )");
  {
    QueryResult qr = ExecOk(sess, R"(
      SELECT d.id, e.ord
      FROM docs d,
           LATERAL jsonb_array_elements(d.doc -> 'items')
             WITH ORDINALITY AS e(val, ord)
      ORDER BY d.id, e.ord
    )");
    ASSERT_EQ(qr.rows.size(), 5u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[0][1].GetInt8(), 1);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[1][1].GetInt8(), 2);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 2);
    EXPECT_EQ(qr.rows[2][1].GetInt8(), 1);
    EXPECT_EQ(qr.rows[4][0].GetInt4(), 2);
    EXPECT_EQ(qr.rows[4][1].GetInt8(), 3);
  }

  // 3. `jsonb_each`, `jsonb_each_text`, `jsonb_object_keys`.
  {
    QueryResult qr = ExecOk(sess, R"(
      SELECT key, value
      FROM jsonb_each_text('{"b": 2, "a": "hi", "n": null}'::jsonb)
      ORDER BY key
    )");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetText(), "a");
    EXPECT_EQ(qr.rows[0][1].GetText(), "hi");
    EXPECT_EQ(qr.rows[1][0].GetText(), "b");
    EXPECT_EQ(qr.rows[1][1].GetText(), "2");
    EXPECT_EQ(qr.rows[2][0].GetText(), "n");
    EXPECT_TRUE(qr.rows[2][1].IsNull());
  }

  {
    QueryResult qr = ExecOk(sess, R"(
      SELECT k, ord
      FROM jsonb_object_keys('{"zz": 1, "a": 2, "b": 3}'::jsonb)
        WITH ORDINALITY AS t(k, ord)
    )");
    // Canonical PG JSONB key order: shorter keys first ("a", "b", "zz").
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetText(), "a");
    EXPECT_EQ(qr.rows[0][1].GetInt8(), 1);
    EXPECT_EQ(qr.rows[1][0].GetText(), "b");
    EXPECT_EQ(qr.rows[1][1].GetInt8(), 2);
    EXPECT_EQ(qr.rows[2][0].GetText(), "zz");
    EXPECT_EQ(qr.rows[2][1].GetInt8(), 3);
  }

  // Error SQLSTATEs on wrong container kind.
  EXPECT_EQ(
      ExecErr(sess, "SELECT * FROM jsonb_array_elements('{\"a\":1}'::jsonb)")
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecErr(sess, "SELECT * FROM jsonb_each('[1,2]'::jsonb)")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
}

TEST_F(JsonbLanguageTest, JsonbToRecordAndPopulateRecordBothScalarAndTvf) {
  Session sess(db_.get());

  // 1. `jsonb_to_record` requires `coldeflist`.
  EXPECT_EQ(ExecErr(sess, "SELECT * FROM jsonb_to_record('{\"a\":1}'::jsonb)")
                .sql_state(),
            SqlState::SYNTAX_ERROR);

  {
    QueryResult qr = ExecOk(sess, R"(
      SELECT id, name, tags, amount, missing
      FROM jsonb_to_record(
        '{"id": 7, "name": "alice", "tags": ["a", "b"], "amount": 12.50}'::jsonb
      ) AS t(id INT, name TEXT, tags TEXT[], amount NUMERIC(10, 2), missing INT)
    )");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 7);
    EXPECT_EQ(qr.rows[0][1].GetText(), "alice");
    ASSERT_EQ(qr.rows[0][2].GetArray().size(), 2u);
    EXPECT_EQ(qr.rows[0][2].GetArray()[0].GetText(), "a");
    EXPECT_EQ(qr.rows[0][3].ToPgText(), "12.50");
    EXPECT_TRUE(qr.rows[0][4].IsNull());
  }

  // 2. `jsonb_to_recordset` with `WITH ORDINALITY`.
  {
    QueryResult qr = ExecOk(sess, R"(
      SELECT x, y, ordinality
      FROM jsonb_to_recordset(
        '[{"x": 1, "y": "one"}, {"x": 2}, null]'::jsonb
      ) WITH ORDINALITY AS t(x INT, y TEXT)
    )");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[0][1].GetText(), "one");
    EXPECT_EQ(qr.rows[0][2].GetInt8(), 1);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 2);
    EXPECT_TRUE(qr.rows[1][1].IsNull());
    EXPECT_EQ(qr.rows[1][2].GetInt8(), 2);
    EXPECT_TRUE(qr.rows[2][0].IsNull());
    EXPECT_TRUE(qr.rows[2][1].IsNull());
    EXPECT_EQ(qr.rows[2][2].GetInt8(), 3);
  }

  // 3. `jsonb_populate_record` (both FROM TVF and SELECT scalar) &
  //    `jsonb_populate_recordset` over a catalog composite type.
  ExecOk(sess, "CREATE TYPE item_rec AS (id INT, label TEXT, qty INT)");

  {
    QueryResult qr = ExecOk(sess, R"(
      SELECT id, label, qty
      FROM jsonb_populate_record(
        ROW(0, 'default', 1)::item_rec,
        '{"id": 10, "qty": 5}'::jsonb
      )
    )");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 10);
    EXPECT_EQ(qr.rows[0][1].GetText(), "default");
    EXPECT_EQ(qr.rows[0][2].GetInt4(), 5);
  }

  {
    EXPECT_EQ(ScalarText(sess, R"(
      SELECT (jsonb_populate_record(
        NULL::item_rec,
        '{"id": 99, "label": "scalar_ok"}'::jsonb
      )).label
    )"),
              "scalar_ok");
  }

  {
    QueryResult qr = ExecOk(sess, R"(
      SELECT id, label, qty
      FROM jsonb_populate_recordset(
        ROW(0, 'fallback', 1)::item_rec,
        '[{"id": 1, "label": "a"}, {"id": 2, "qty": 9}]'::jsonb
      )
      ORDER BY id
    )");
    ASSERT_EQ(qr.rows.size(), 2u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[0][1].GetText(), "a");
    EXPECT_EQ(qr.rows[0][2].GetInt4(), 1);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(qr.rows[1][1].GetText(), "fallback");
    EXPECT_EQ(qr.rows[1][2].GetInt4(), 9);
  }
}

TEST_F(JsonbLanguageTest, SubscriptReadAndBatchedDmlPathAssignment) {
  Session sess(db_.get());

  // 1. Chained subscript reads (`doc['a'][0]['b']`, negative index, stringified
  //    int key on object, text-int key on array, slice rejection).
  EXPECT_EQ(ScalarText(sess,
                       R"(SELECT ('{"a": [{"b": 42}, {"b": 99}]}'::jsonb)['a'][1]['b'])"),
            "99");
  EXPECT_EQ(ScalarText(sess,
                       R"(SELECT ('{"a": [10, 20, 30]}'::jsonb)['a'][-1])"),
            "30");
  EXPECT_EQ(ScalarText(sess,
                       R"(SELECT ('{"0": "zero"}'::jsonb)[0])"),
            "\"zero\"");
  EXPECT_EQ(ScalarText(sess,
                       R"(SELECT ('[10, 20]'::jsonb)['0'])"),
            "10");
  EXPECT_EQ(ScalarText(sess,
                       R"(SELECT ('{"a": 1}'::jsonb)['missing'])"),
            "<NULL>");
  EXPECT_EQ(ExecErr(sess, R"(SELECT ('[1,2,3]'::jsonb)[1:2])").sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(ExecErr(sess, R"(SELECT ('{"a":1}'::jsonb)[true])").sql_state(),
            SqlState::DATATYPE_MISMATCH);

  // 2. `UPDATE` single-path, batched multi-path, overlapping paths, NULL base,
  //    NULL RHS, NULL subscript, `RETURNING`, `CHECK`, and `PointExecutor`.
  ExecOk(sess, R"(
    CREATE TABLE profiles (
      id INT PRIMARY KEY,
      doc JSONB CHECK (doc IS NULL OR jsonb_typeof(doc) = 'object'),
      tags TEXT[]
    )
  )");
  ExecOk(sess, R"(
    INSERT INTO profiles VALUES
      (1, '{"user": {"name": "alice", "views": 10}, "flags": [true, false]}', ARRAY['x']),
      (2, NULL, ARRAY['y'])
  )");

  // Multi-path batched update + overlapping descent + NULL RHS -> JSON `null`.
  {
    QueryResult qr = ExecOk(sess, R"(
      UPDATE profiles
      SET doc['user']['name'] = '"bob"',
          doc['user']['views'] = to_jsonb((doc['user']['views'])::int + 5),
          doc['meta'] = '{"tier": "pro"}',
          doc['meta']['active'] = 'true',
          doc['removed'] = NULL
      WHERE id = 1
      RETURNING doc['user']['name'], doc['user']['views'], doc['meta']['active'], doc['removed']
    )");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].ToPgText(), "\"bob\"");
    EXPECT_EQ(qr.rows[0][1].ToPgText(), "15");
    EXPECT_EQ(qr.rows[0][2].ToPgText(), "true");
    EXPECT_EQ(qr.rows[0][3].ToPgText(), "null");
  }

  // Later ancestor overwrite discards earlier child edit; NULL subscript is no-op.
  ExecOk(sess, R"(
    UPDATE profiles
    SET doc['meta']['tier'] = '"free"',
        doc['meta'] = '"reset"',
        doc[NULL] = '"ignored"'
    WHERE id = 1
  )");
  EXPECT_EQ(ScalarText(sess, "SELECT doc['meta'] FROM profiles WHERE id = 1"),
            "\"reset\"");

  // SQL NULL base initializes `{}` for text key and auto-creates nested `[]`
  // for integer key with `null`-padding.
  ExecOk(sess, R"(
    UPDATE profiles
    SET doc['scores'][2] = '100'
    WHERE id = 2
  )");
  EXPECT_EQ(ScalarText(sess, "SELECT doc FROM profiles WHERE id = 2"),
            R"({"scores": [null, null, 100]})");

  // `CHECK` constraint enforced on post-update JSONB value.
  ExecOk(sess, "INSERT INTO profiles VALUES (3, NULL, ARRAY['z'])");
  EXPECT_EQ(
      ExecErr(sess, "UPDATE profiles SET doc[0] = '1' WHERE id = 3").sql_state(),
      SqlState::CHECK_VIOLATION);

  // Mixing plain + subscript on the same column rejected with `42601`.
  EXPECT_EQ(
      ExecErr(sess, "UPDATE profiles SET doc = '{}', doc['a'] = '1' WHERE id = 1")
          .sql_state(),
      SqlState::SYNTAX_ERROR);

  // Subscript target on non-JSONB (`TEXT[]`) column rejected with `0A000`.
  EXPECT_EQ(
      ExecErr(sess, "UPDATE profiles SET tags[1] = 'z' WHERE id = 1").sql_state(),
      SqlState::FEATURE_NOT_SUPPORTED);

  // Verify PK `UPDATE` with JSONB subscript assignment lowers cleanly to
  // `jsonb_subscript_assign` over a PRIMARY point scan (zero intrusion into
  // `PhysicalUpdate` / `PointExecutor`).
  {
    QueryResult qr = ExecOk(
        sess,
        "EXPLAIN UPDATE profiles SET doc['user']['views'] = '20' WHERE id = 1");
    bool saw_assign = false;
    bool saw_pk_point = false;
    for (const auto& row : qr.rows) {
      const std::string& line = row[0].GetText();
      if (line.find("jsonb_subscript_assign") != std::string::npos) {
        saw_assign = true;
      }
      if (line.find("using PRIMARY (point") != std::string::npos) {
        saw_pk_point = true;
      }
    }
    EXPECT_TRUE(saw_assign);
    EXPECT_TRUE(saw_pk_point);
  }

  // 3. `INSERT ... ON CONFLICT DO UPDATE` referencing both target `profiles.doc`
  //    and `EXCLUDED.doc` with batched subscript assignment.
  ExecOk(sess, R"(
    INSERT INTO profiles VALUES (1, '{"incoming": 77}', ARRAY['w'])
    ON CONFLICT (id) DO UPDATE
    SET doc['last_incoming'] = EXCLUDED.doc['incoming'],
        doc['upsert_count'] = '1'
  )");
  EXPECT_EQ(
      ScalarText(sess, "SELECT doc['last_incoming'] FROM profiles WHERE id = 1"),
      "77");
  EXPECT_EQ(
      ScalarText(sess, "SELECT doc['upsert_count'] FROM profiles WHERE id = 1"),
      "1");
  // Existing sibling field preserved.
  EXPECT_EQ(
      ScalarText(sess, "SELECT doc['user']['name'] FROM profiles WHERE id = 1"),
      "\"bob\"");
}

}  // namespace
}  // namespace rocksql
