// =============================================================================
// tests/unit/agg_table_registry_test.cpp — Agg & Table Func Registry
// =============================================================================
//
// Verifies
//   - Unified `FunctionRegistry` contract validation, atomicity, and
//     cross-category `Scalar` <-> `Aggregate` name/alias collision rejection
//   - Built-in `AggregateFunction` registry (`count`, `sum`, `avg`, `min`,
//     `max`, `string_agg`, `bool_and`/`every`, `bool_or`), associative
//     `Combine` verification, and over-aligned RAII `HashAgg` state teardown
//   - Built-in `TableFunction` registry (`generate_series`), multi-column
//     extensibility, parser/binder error codes, and generic `PhysicalTableFuncSource`
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/operator.hpp"
#include "execution/operators/analytics_operators.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/pipeline.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "function/table_function.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

// Minimal dummy callbacks used to test `FunctionRegistry` validation invariants
// on isolated registry instances without touching process-wide built-ins.
Result<FunctionBindResult> DummyScalarResolve(
    const ScalarFunction& /*self*/, const FunctionBindInput& /*input*/) {
  return FunctionBindResult{.return_type = LogicalType{TypeId::INT4}};
}

Status DummyScalarEval(const LogicalType& /*return_type*/,
                       const std::vector<Vector>& /*arg_vecs*/,
                       bool /*all_const*/, size_t /*count*/, Vector* /*out*/,
                       const FunctionContext* /*ctx*/) {
  return Status::Ok();
}

Result<FunctionBindResult> DummyAggResolve(const AggregateFunction& /*self*/,
                                           const FunctionBindInput& /*input*/) {
  return FunctionBindResult{.return_type = LogicalType{TypeId::INT8}};
}

void DummyAggInit(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  *reinterpret_cast<int64_t*>(state) = 0;
}

Status DummyAggUpdate(const AggregateExecSpec& /*spec*/,
                      const std::vector<const Vector*>& /*arg_vecs*/,
                      size_t /*row_idx*/, uint8_t* state) {
  ++(*reinterpret_cast<int64_t*>(state));
  return Status::Ok();
}

Status DummyAggCombine(const AggregateExecSpec& /*spec*/,
                       const uint8_t* src_state, uint8_t* dst_state) {
  *reinterpret_cast<int64_t*>(dst_state) +=
      *reinterpret_cast<const int64_t*>(src_state);
  return Status::Ok();
}

Result<Value> DummyAggFinalize(const AggregateExecSpec& /*spec*/,
                               const uint8_t* state) {
  return Value::MakeInt8(*reinterpret_cast<const int64_t*>(state));
}

Result<TableFuncResolveResult> DummyTableResolve(
    const TableFunction& /*self*/, const FunctionBindInput& /*input*/) {
  TableFuncResolveResult res;
  res.columns.push_back(TableFuncColumn{"v", LogicalType{TypeId::INT4}});
  return res;
}

Result<std::unique_ptr<TableFuncState>> DummyTableInit(
    const TableFunction& /*self*/, const std::vector<Value>& /*evaluated_args*/,
    const TableFuncBindData* /*bind_data*/,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* /*ctx*/) {
  return std::make_unique<TableFuncState>();
}

Result<bool> DummyTableScan(TableFuncState* /*state*/, DataChunk* /*chunk*/) {
  return false;
}

ScalarFunction MakeValidScalar(std::string_view name,
                               std::vector<std::string_view> aliases = {}) {
  return ScalarFunction{
      .name = name,
      .explain_name = name,
      .aliases = std::move(aliases),
      .min_args = 0,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .resolve = &DummyScalarResolve,
      .eval = &DummyScalarEval,
  };
}

AggregateFunction MakeValidAgg(std::string_view name,
                               std::vector<std::string_view> aliases = {}) {
  return AggregateFunction{
      .name = name,
      .explain_name = name,
      .aliases = std::move(aliases),
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(int64_t),
      .state_align = alignof(int64_t),
      .resolve = &DummyAggResolve,
      .init = &DummyAggInit,
      .update = &DummyAggUpdate,
      .combine = &DummyAggCombine,
      .finalize = &DummyAggFinalize,
      .destroy = nullptr,
  };
}

TableFunction MakeValidTable(std::string_view name,
                             std::vector<std::string_view> aliases = {}) {
  return TableFunction{
      .name = name,
      .aliases = std::move(aliases),
      .min_args = 0,
      .max_args = 2,
      .resolve = &DummyTableResolve,
      .init = &DummyTableInit,
      .scan = &DummyTableScan,
  };
}

TEST(AggTableRegistryTest, AggregateAndTableRegistryValidationAndAtomicity) {
  FunctionRegistry reg;

  // 1. Seed one valid scalar, aggregate, and table function.
  ASSERT_TRUE(
      reg.TryRegisterScalar(MakeValidScalar("my_scalar", {"sc_alias"})).ok());
  ASSERT_TRUE(
      reg.TryRegisterAggregate(MakeValidAgg("my_agg", {"agg_alias"})).ok());
  ASSERT_TRUE(
      reg.TryRegisterTable(MakeValidTable("my_tvf", {"tvf_alias"})).ok());

  // 2. Reject invalid AggregateFunction descriptors atomically.
  {
    auto bad = MakeValidAgg("");
    EXPECT_FALSE(reg.TryRegisterAggregate(std::move(bad)).ok());
  }
  {
    auto bad = MakeValidAgg("bad_explain");
    bad.explain_name = "";
    EXPECT_FALSE(reg.TryRegisterAggregate(std::move(bad)).ok());
  }
  {
    auto bad = MakeValidAgg("bad_arity");
    bad.min_args = 2;
    bad.max_args = 1;
    EXPECT_FALSE(reg.TryRegisterAggregate(std::move(bad)).ok());
  }
  {
    auto bad = MakeValidAgg("zero_state");
    bad.state_size = 0;
    EXPECT_FALSE(reg.TryRegisterAggregate(std::move(bad)).ok());
  }
  {
    auto bad = MakeValidAgg("bad_align");
    bad.state_align = 3;  // Not a power of two.
    EXPECT_FALSE(reg.TryRegisterAggregate(std::move(bad)).ok());
  }
  {
    auto bad = MakeValidAgg("null_combine");
    bad.combine = nullptr;
    EXPECT_FALSE(reg.TryRegisterAggregate(std::move(bad)).ok());
  }

  // 3. Cross-category Scalar <-> Aggregate collisions MUST fail atomically,
  //    leaving neither the canonical name nor earlier aliases registered.
  EXPECT_FALSE(
      reg.TryRegisterAggregate(MakeValidAgg("my_scalar", {"fresh_agg_a"}))
          .ok());
  EXPECT_EQ(reg.LookupAggregate("fresh_agg_a"), nullptr);

  EXPECT_FALSE(
      reg.TryRegisterAggregate(MakeValidAgg("fresh_agg_b", {"sc_alias"})).ok());
  EXPECT_EQ(reg.LookupAggregate("fresh_agg_b"), nullptr);

  EXPECT_FALSE(
      reg.TryRegisterScalar(MakeValidScalar("my_agg", {"fresh_sc_a"})).ok());
  EXPECT_EQ(reg.LookupScalar("fresh_sc_a"), nullptr);

  EXPECT_FALSE(
      reg.TryRegisterScalar(MakeValidScalar("fresh_sc_b", {"agg_alias"})).ok());
  EXPECT_EQ(reg.LookupScalar("fresh_sc_b"), nullptr);

  // 4. Reject invalid TableFunction descriptors and duplicate names/aliases.
  {
    auto bad = MakeValidTable("");
    EXPECT_FALSE(reg.TryRegisterTable(std::move(bad)).ok());
  }
  {
    auto bad = MakeValidTable("bad_tvf_arity");
    bad.min_args = 3;
    bad.max_args = 1;
    EXPECT_FALSE(reg.TryRegisterTable(std::move(bad)).ok());
  }
  {
    auto bad = MakeValidTable("null_scan");
    bad.scan = nullptr;
    EXPECT_FALSE(reg.TryRegisterTable(std::move(bad)).ok());
  }
  EXPECT_FALSE(
      reg.TryRegisterTable(MakeValidTable("fresh_tvf", {"tvf_alias"})).ok());
  EXPECT_EQ(reg.LookupTable("fresh_tvf"), nullptr);

  // Registry contents remain strictly unchanged (1 of each).
  EXPECT_EQ(reg.AllScalars().size(), 1u);
  EXPECT_EQ(reg.AllAggregates().size(), 1u);
  EXPECT_EQ(reg.AllTables().size(), 1u);
}

TEST(AggTableRegistryTest, CustomMockAggregateAndTableRegistration) {
  FunctionRegistry reg;

  ASSERT_TRUE(reg.TryRegisterAggregate(
                     MakeValidAgg("custom_agg", {"c_agg_1", "c_agg_2"}))
                  .ok());
  ASSERT_TRUE(
      reg.TryRegisterTable(MakeValidTable("custom_tvf", {"c_tvf_1"})).ok());

  const AggregateFunction* agg = reg.LookupAggregate("custom_agg");
  ASSERT_NE(agg, nullptr);
  EXPECT_EQ(reg.LookupAggregate("c_agg_1"), agg);
  EXPECT_EQ(reg.LookupAggregate("c_agg_2"), agg);
  EXPECT_EQ(reg.LookupAggregate("nonexistent"), nullptr);

  const TableFunction* tvf = reg.LookupTable("custom_tvf");
  ASSERT_NE(tvf, nullptr);
  EXPECT_EQ(reg.LookupTable("c_tvf_1"), tvf);
  EXPECT_EQ(reg.LookupTable("nonexistent"), nullptr);
}

struct P13TestDb {
  std::filesystem::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit P13TestDb(const std::string& name)
      : dir(std::filesystem::temp_directory_path() /
            ("rocksql_p1_3_test_" + name)) {
    std::filesystem::remove_all(dir);
    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.gc_interval_ms = 0;
    db = Database::Open(cfg).value();
    session = db->CreateSession();
  }

  ~P13TestDb() {
    session.reset();
    db.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

// RAII over-aligned single-aggregate state wrapper for driving `Init ->
// Update -> Combine -> Finalize -> Destroy` directly in unit tests.
struct ScopedAggState {
  AggregateExecSpec spec;
  uint8_t* mem = nullptr;
  size_t align = 1;

  ScopedAggState(const AggregateFunction* fn, bool is_star,
                 std::vector<LogicalType> arg_types, LogicalType ret_type)
      : spec{fn, is_star, std::move(arg_types), ret_type, 0},
        align(fn ? fn->state_align : 1) {
    mem = static_cast<uint8_t*>(
        ::operator new(fn->state_size, std::align_val_t{align}));
    fn->init(spec, mem);
  }

  ~ScopedAggState() {
    if (mem != nullptr) {
      if (spec.func != nullptr && spec.func->destroy != nullptr) {
        spec.func->destroy(spec, mem);
      }
      ::operator delete(mem, std::align_val_t{align});
    }
  }

  ScopedAggState(const ScopedAggState&) = delete;
  ScopedAggState& operator=(const ScopedAggState&) = delete;
};

Vector MakeVectorFromValues(LogicalType type, const std::vector<Value>& vals) {
  Vector v(type, vals.size());
  for (size_t i = 0; i < vals.size(); ++i) {
    v.SetValue(i, vals[i]);
  }
  return v;
}

TEST(AggTableRegistryTest, AllBuiltinAggregatesRegisteredAndValid) {
  const FunctionRegistry& reg = FunctionRegistry::Instance();
  const auto& all = reg.AllAggregates();

  // All 20 built-in aggregates: count, sum, avg, min, max, string_agg,
  // bool_and (alias every), bool_or, array_agg, any_value, jsonb_agg,
  // jsonb_object_agg, __sql_json_arrayagg, __sql_json_objectagg, st_extent,
  // first (alias arg_min), last (alias arg_max), counter_delta, rate, lttb.
  ASSERT_EQ(all.size(), 20u);

  std::unordered_set<std::string_view> seen;
  for (const auto& fn : all) {
    ASSERT_NE(fn, nullptr);
    EXPECT_FALSE(fn->name.empty());
    EXPECT_FALSE(fn->explain_name.empty());
    EXPECT_LE(fn->min_args, fn->max_args);
    EXPECT_GT(fn->state_size, 0u);
    EXPECT_EQ(fn->state_align & (fn->state_align - 1), 0u) << fn->name;
    EXPECT_NE(fn->resolve, nullptr) << fn->name;
    EXPECT_NE(fn->init, nullptr) << fn->name;
    EXPECT_NE(fn->update, nullptr) << fn->name;
    EXPECT_NE(fn->combine, nullptr) << fn->name;
    EXPECT_NE(fn->finalize, nullptr) << fn->name;

    EXPECT_TRUE(seen.insert(fn->name).second) << fn->name;
    EXPECT_EQ(reg.LookupAggregate(fn->name), fn.get()) << fn->name;
    for (std::string_view alias : fn->aliases) {
      EXPECT_TRUE(seen.insert(alias).second) << alias;
      EXPECT_EQ(reg.LookupAggregate(alias), fn.get()) << alias;
    }
  }

  // `every` is a PostgreSQL standard alias for `bool_and` (same descriptor).
  const AggregateFunction* bool_and = reg.LookupAggregate("bool_and");
  const AggregateFunction* every = reg.LookupAggregate("every");
  ASSERT_NE(bool_and, nullptr);
  EXPECT_EQ(every, bool_and);
  EXPECT_EQ(bool_and->explain_name, "BOOL_AND");

  const AggregateFunction* count_fn = reg.LookupAggregate("count");
  ASSERT_NE(count_fn, nullptr);
  EXPECT_TRUE(count_fn->allow_star);

  const AggregateFunction* any_value_fn = reg.LookupAggregate("any_value");
  ASSERT_NE(any_value_fn, nullptr);
  EXPECT_EQ(any_value_fn->explain_name, "ANY_VALUE");
}

TEST(AggTableRegistryTest, BuiltinAggregateCombineAssociativity) {
  const FunctionRegistry& reg = FunctionRegistry::Instance();

  auto check_split_combine =
      [&](std::string_view name, bool is_star,
          const std::vector<LogicalType>& arg_types, LogicalType ret_type,
          const std::vector<std::vector<Value>>& left_cols,
          const std::vector<std::vector<Value>>& right_cols,
          const Value& expected) {
        const AggregateFunction* fn = reg.LookupAggregate(name);
        ASSERT_NE(fn, nullptr) << name;

        ScopedAggState left(fn, is_star, arg_types, ret_type);
        ScopedAggState right(fn, is_star, arg_types, ret_type);
        ScopedAggState empty(fn, is_star, arg_types, ret_type);

        auto feed = [&](ScopedAggState& target,
                        const std::vector<std::vector<Value>>& cols) {
          std::vector<Vector> vecs;
          std::vector<const Vector*> ptrs;
          size_t nrows = 0;
          if (!cols.empty()) {
            nrows = cols[0].size();
            vecs.reserve(cols.size());
            ptrs.reserve(cols.size());
            for (size_t c = 0; c < cols.size(); ++c) {
              vecs.push_back(MakeVectorFromValues(arg_types[c], cols[c]));
            }
            for (const Vector& v : vecs) {
              ptrs.push_back(&v);
            }
          }
          for (size_t r = 0; r < nrows; ++r) {
            Status st = fn->update(target.spec, ptrs, r, target.mem);
            ASSERT_TRUE(st.ok()) << name << ": " << st.message();
          }
        };

        feed(left, left_cols);
        feed(right, right_cols);

        // Combining empty into left and right into left must match `expected`.
        ASSERT_TRUE(fn->combine(left.spec, empty.mem, left.mem).ok()) << name;
        ASSERT_TRUE(fn->combine(left.spec, right.mem, left.mem).ok()) << name;

        auto res = fn->finalize(left.spec, left.mem);
        ASSERT_TRUE(res.ok()) << name << ": " << res.status().message();
        if (expected.IsNull()) {
          EXPECT_TRUE(res.value().IsNull()) << name;
        } else if (expected.Type().id == TypeId::FLOAT8 &&
                   std::isnan(expected.GetFloat8())) {
          EXPECT_TRUE(std::isnan(res.value().GetFloat8())) << name;
        } else {
          EXPECT_EQ(res.value(), expected) << name;
        }
      };

  // 1. COUNT(*)
  {
    const AggregateFunction* count_fn = reg.LookupAggregate("count");
    ASSERT_NE(count_fn, nullptr);
    ScopedAggState a(count_fn, /*is_star=*/true, {}, LogicalType{TypeId::INT8});
    ScopedAggState b(count_fn, /*is_star=*/true, {}, LogicalType{TypeId::INT8});
    for (int i = 0; i < 3; ++i) {
      ASSERT_TRUE(count_fn->update(a.spec, {}, 0, a.mem).ok());
    }
    for (int i = 0; i < 4; ++i) {
      ASSERT_TRUE(count_fn->update(b.spec, {}, 0, b.mem).ok());
    }
    ASSERT_TRUE(count_fn->combine(a.spec, b.mem, a.mem).ok());
    EXPECT_EQ(count_fn->finalize(a.spec, a.mem).value(), Value::MakeInt8(7));
  }

  // 2. COUNT(x)
  check_split_combine(
      "count", false, {LogicalType{TypeId::INT4}}, LogicalType{TypeId::INT8},
      {{Value::MakeInt4(1), Value::Null(TypeId::INT4), Value::MakeInt4(2)}},
      {{Value::Null(TypeId::INT4), Value::MakeInt4(3)}}, Value::MakeInt8(3));

  // 3. SUM(INT4 / FLOAT8 / NUMERIC)
  check_split_combine(
      "sum", false, {LogicalType{TypeId::INT4}}, LogicalType{TypeId::INT8},
      {{Value::MakeInt4(10), Value::Null(TypeId::INT4)}},
      {{Value::MakeInt4(25), Value::MakeInt4(-5)}}, Value::MakeInt8(30));

  check_split_combine(
      "sum", false, {LogicalType::Numeric(10, 2)},
      LogicalType::Numeric(LogicalType::kMaxNumericPrecision, 2),
      {{Value::MakeNumeric(125, 10, 2)}}, {{Value::MakeNumeric(275, 10, 2)}},
      Value::MakeNumeric(400, LogicalType::kMaxNumericPrecision, 2));

  // SUM INT8 overflow during Combine must return 22003.
  {
    const AggregateFunction* sum_fn = reg.LookupAggregate("sum");
    ASSERT_NE(sum_fn, nullptr);
    ScopedAggState a(sum_fn, false, {LogicalType{TypeId::INT8}},
                     LogicalType{TypeId::INT8});
    ScopedAggState b(sum_fn, false, {LogicalType{TypeId::INT8}},
                     LogicalType{TypeId::INT8});
    Vector va = MakeVectorFromValues(
        LogicalType{TypeId::INT8},
        {Value::MakeInt8(std::numeric_limits<int64_t>::max())});
    Vector vb =
        MakeVectorFromValues(LogicalType{TypeId::INT8}, {Value::MakeInt8(1)});
    ASSERT_TRUE(sum_fn->update(a.spec, {&va}, 0, a.mem).ok());
    ASSERT_TRUE(sum_fn->update(b.spec, {&vb}, 0, b.mem).ok());
    Status ovf = sum_fn->combine(a.spec, b.mem, a.mem);
    EXPECT_FALSE(ovf.ok());
    EXPECT_EQ(ovf.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
  }

  // 4. AVG(INT8 / NUMERIC)
  check_split_combine("avg", false, {LogicalType{TypeId::INT8}},
                      LogicalType{TypeId::FLOAT8},
                      {{Value::MakeInt8(10), Value::MakeInt8(20)}},
                      {{Value::MakeInt8(30), Value::Null(TypeId::INT8)}},
                      Value::MakeFloat8(20.0));

  check_split_combine(
      "avg", false, {LogicalType::Numeric(10, 2)},
      LogicalType::Numeric(LogicalType::kMaxNumericPrecision, 6),
      {{Value::MakeNumeric(100, 10, 2)}}, {{Value::MakeNumeric(200, 10, 2)}},
      Value::MakeNumeric(1500000, LogicalType::kMaxNumericPrecision, 6));

  // 5. MIN / MAX (including FLOAT8 NaN PG ordering: finite < +Inf < NaN)
  check_split_combine(
      "min", false, {LogicalType{TypeId::FLOAT8}}, LogicalType{TypeId::FLOAT8},
      {{Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN()),
        Value::MakeFloat8(5.0)}},
      {{Value::MakeFloat8(-2.5), Value::Null(TypeId::FLOAT8)}},
      Value::MakeFloat8(-2.5));

  check_split_combine(
      "max", false, {LogicalType{TypeId::FLOAT8}}, LogicalType{TypeId::FLOAT8},
      {{Value::MakeFloat8(5.0)}},
      {{Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN())}},
      Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN()));

  // 6. STRING_AGG associative join preserving per-row delimiter
  check_split_combine("string_agg", false,
                      {LogicalType{TypeId::TEXT}, LogicalType{TypeId::TEXT}},
                      LogicalType{TypeId::TEXT},
                      {{Value::MakeText("a"), Value::MakeText("b")},
                       {Value::MakeText(","), Value::MakeText("-")}},
                      {{Value::MakeText("c"), Value::Null(TypeId::TEXT)},
                       {Value::MakeText(";"), Value::MakeText(":")}},
                      Value::MakeText("a-b;c"));

  // 7. BOOL_AND / BOOL_OR (including empty/all-NULL -> NULL)
  check_split_combine("bool_and", false, {LogicalType{TypeId::BOOLEAN}},
                      LogicalType{TypeId::BOOLEAN},
                      {{Value::MakeBool(true), Value::Null(TypeId::BOOLEAN)}},
                      {{Value::MakeBool(true)}}, Value::MakeBool(true));

  check_split_combine("bool_and", false, {LogicalType{TypeId::BOOLEAN}},
                      LogicalType{TypeId::BOOLEAN}, {{Value::MakeBool(true)}},
                      {{Value::MakeBool(false)}}, Value::MakeBool(false));

  check_split_combine("bool_or", false, {LogicalType{TypeId::BOOLEAN}},
                      LogicalType{TypeId::BOOLEAN},
                      {{Value::MakeBool(false), Value::Null(TypeId::BOOLEAN)}},
                      {{Value::MakeBool(true)}}, Value::MakeBool(true));

  check_split_combine(
      "bool_or", false, {LogicalType{TypeId::BOOLEAN}},
      LogicalType{TypeId::BOOLEAN}, {{Value::Null(TypeId::BOOLEAN)}},
      {{Value::Null(TypeId::BOOLEAN)}}, Value::Null(TypeId::BOOLEAN));
}

TEST(AggTableRegistryTest, BoolAndEveryBoolOrEndToEndSql) {
  P13TestDb env("bool_agg_sql");

  ASSERT_TRUE(
      env.session
          ->Execute(
              "CREATE TABLE flags (id INT PRIMARY KEY, grp INT, b BOOLEAN)")
          .ok());
  ASSERT_TRUE(env.session
                  ->Execute("INSERT INTO flags VALUES "
                            "(1, 1, true), (2, 1, true), (3, 1, NULL), "
                            "(4, 2, true), (5, 2, false), "
                            "(6, 3, false), (7, 3, NULL), "
                            "(8, 4, NULL)")
                  .ok());

  // Grouped BOOL_AND, EVERY (alias), and BOOL_OR.
  auto res = env.session->Execute(
      "SELECT grp, bool_and(b), every(b), bool_or(b) "
      "FROM flags GROUP BY grp ORDER BY grp");
  ASSERT_TRUE(res.ok()) << res.status().message();
  const auto& rows = res.value()[0].rows;
  ASSERT_EQ(rows.size(), 4u);

  // grp 1: true, true, NULL -> (true, true, true)
  EXPECT_EQ(rows[0][0].GetInt4(), 1);
  EXPECT_TRUE(rows[0][1].GetBool());
  EXPECT_TRUE(rows[0][2].GetBool());
  EXPECT_TRUE(rows[0][3].GetBool());

  // grp 2: true, false -> (false, false, true)
  EXPECT_EQ(rows[1][0].GetInt4(), 2);
  EXPECT_FALSE(rows[1][1].GetBool());
  EXPECT_FALSE(rows[1][2].GetBool());
  EXPECT_TRUE(rows[1][3].GetBool());

  // grp 3: false, NULL -> (false, false, false)
  EXPECT_EQ(rows[2][0].GetInt4(), 3);
  EXPECT_FALSE(rows[2][1].GetBool());
  EXPECT_FALSE(rows[2][2].GetBool());
  EXPECT_FALSE(rows[2][3].GetBool());

  // grp 4: NULL -> (NULL, NULL, NULL)
  EXPECT_EQ(rows[3][0].GetInt4(), 4);
  EXPECT_TRUE(rows[3][1].IsNull());
  EXPECT_TRUE(rows[3][2].IsNull());
  EXPECT_TRUE(rows[3][3].IsNull());

  // Empty table global ungrouped aggregate returns 1 row of NULLs.
  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE empty_flags (b BOOLEAN)").ok());
  auto empty_res = env.session->Execute(
      "SELECT bool_and(b), every(b), bool_or(b) FROM empty_flags");
  ASSERT_TRUE(empty_res.ok()) << empty_res.status().message();
  ASSERT_EQ(empty_res.value()[0].rows.size(), 1u);
  EXPECT_TRUE(empty_res.value()[0].rows[0][0].IsNull());
  EXPECT_TRUE(empty_res.value()[0].rows[0][1].IsNull());
  EXPECT_TRUE(empty_res.value()[0].rows[0][2].IsNull());

  // EXPLAIN renders canonical `BOOL_AND(b)` (even for `every`) & `BOOL_OR(b)`.
  auto exp_res =
      env.session->Execute("EXPLAIN SELECT every(b), bool_or(b) FROM flags");
  ASSERT_TRUE(exp_res.ok()) << exp_res.status().message();
  std::string exp_text;
  for (const auto& r : exp_res.value()[0].rows) {
    exp_text += r[0].GetText() + "\n";
  }
  EXPECT_NE(exp_text.find("BOOL_AND(b)"), std::string::npos) << exp_text;
  EXPECT_NE(exp_text.find("BOOL_OR(b)"), std::string::npos) << exp_text;

  // Non-boolean argument fails with 42883 (`UNDEFINED_FUNCTION`).
  auto bad_type = env.session->Execute("SELECT bool_and(id) FROM flags");
  EXPECT_FALSE(bad_type.ok());
  EXPECT_EQ(bad_type.status().sql_state(), SqlState::UNDEFINED_FUNCTION);
}

TEST(AggTableRegistryTest, HashAggOverflowDestroysNonTrivialStatesCleanly) {
  P13TestDb env("agg_overflow_raii");

  ASSERT_TRUE(
      env.session
          ->Execute("CREATE TABLE big_nums (id INT PRIMARY KEY, grp INT, "
                    "n BIGINT, s TEXT)")
          .ok());
  ASSERT_TRUE(env.session
                  ->Execute("INSERT INTO big_nums VALUES "
                            "(1, 1, 9223372036854775807, "
                            "'first_heap_allocated_string_value'), "
                            "(2, 1, 1, 'second_heap_allocated_string_value')")
                  .ok());

  // Mixing non-trivial states (`STRING_AGG`, `MIN(TEXT)`) with an overflowing
  // `SUM(BIGINT)` must propagate `22003` while RAII-destroying every
  // initialized aggregate state cleanly without leaking memory.
  auto res = env.session->Execute(
      "SELECT grp, string_agg(s, ','), min(s), sum(n) "
      "FROM big_nums GROUP BY grp");
  EXPECT_FALSE(res.ok());
  EXPECT_EQ(res.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
}

TEST(AggTableRegistryTest,
     GenerateSeriesRegisteredAndUnknownTableFuncRejectedAtBind) {
  const FunctionRegistry& reg = FunctionRegistry::Instance();
  const TableFunction* gs = reg.LookupTable("generate_series");
  ASSERT_NE(gs, nullptr);
  EXPECT_EQ(gs->name, "generate_series");
  EXPECT_EQ(gs->min_args, 2u);
  EXPECT_EQ(gs->max_args, 3u);

  P13TestDb env("tvf_bind_errors");

  // 1. Parser must accept arbitrary table-valued functions and multi-column
  //    aliases (`AS t(a, b)`), deferring registry resolution to Binder.
  auto parsed_unknown =
      Parser::Parse("SELECT * FROM unknown_tvf(1, 2) AS t(a, b)");
  ASSERT_TRUE(parsed_unknown.ok()) << parsed_unknown.status().message();
  auto bound_unknown =
      Binder::Bind(*parsed_unknown.value()[0], env.db->catalog()->View());
  EXPECT_FALSE(bound_unknown.ok());
  EXPECT_EQ(bound_unknown.status().sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  // 2. Excess column aliases on `generate_series` (1 output column, 2 aliases)
  //    must fail at bind time with SQLSTATE `42601` (`SYNTAX_ERROR`).
  auto parsed_excess =
      Parser::Parse("SELECT * FROM generate_series(1, 3) AS g(a, b)");
  ASSERT_TRUE(parsed_excess.ok()) << parsed_excess.status().message();
  auto bound_excess =
      Binder::Bind(*parsed_excess.value()[0], env.db->catalog()->View());
  EXPECT_FALSE(bound_excess.ok());
  EXPECT_EQ(bound_excess.status().sql_state(), SqlState::SYNTAX_ERROR);

  // 3. Standard `generate_series` with table alias & column alias still works,
  //    formats `FunctionScan on generate_series` in EXPLAIN, and handles
  //    arities, NULL args, `step == 0`, and INT4/INT8 extreme bounds cleanly.
  auto ok_res = env.session->Execute(
      "SELECT x FROM generate_series(2, 6, 2) AS g(x) ORDER BY x");
  ASSERT_TRUE(ok_res.ok()) << ok_res.status().message();
  ASSERT_EQ(ok_res.value()[0].rows.size(), 3u);
  EXPECT_EQ(ok_res.value()[0].rows[0][0].GetInt4(), 2);
  EXPECT_EQ(ok_res.value()[0].rows[1][0].GetInt4(), 4);
  EXPECT_EQ(ok_res.value()[0].rows[2][0].GetInt4(), 6);

  auto explain_res = env.session->Execute(
      "EXPLAIN SELECT x FROM generate_series(1, 5) AS g(x)");
  ASSERT_TRUE(explain_res.ok()) << explain_res.status().message();
  std::string explain_text;
  for (const auto& row : explain_res.value()[0].rows) {
    explain_text += row[0].GetText();
    explain_text.push_back('\n');
  }
  EXPECT_NE(explain_text.find("FunctionScan on generate_series"),
            std::string::npos)
      << explain_text;

  // Wrong arity rejected centrally by `BindTableFuncExpr` (`42883`).
  auto bad_arity = env.session->Execute("SELECT * FROM generate_series(1)");
  EXPECT_FALSE(bad_arity.ok());
  EXPECT_EQ(bad_arity.status().sql_state(), SqlState::UNDEFINED_FUNCTION);

  // `step == 0` fails with `22003`; NULL arg returns 0 rows.
  auto zero_step =
      env.session->Execute("SELECT * FROM generate_series(1, 5, 0)");
  EXPECT_FALSE(zero_step.ok());
  EXPECT_EQ(zero_step.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  auto null_arg =
      env.session->Execute("SELECT * FROM generate_series(1, NULL)");
  ASSERT_TRUE(null_arg.ok()) << null_arg.status().message();
  EXPECT_TRUE(null_arg.value()[0].rows.empty());

  // Extreme INT4 & INT8 bounds terminate cleanly without signed overflow UB.
  auto int4_max_res = env.session->Execute(
      "SELECT * FROM generate_series(2147483646, 2147483647)");
  ASSERT_TRUE(int4_max_res.ok()) << int4_max_res.status().message();
  ASSERT_EQ(int4_max_res.value()[0].rows.size(), 2u);
  EXPECT_EQ(int4_max_res.value()[0].rows[0][0].GetInt4(), 2147483646);
  EXPECT_EQ(int4_max_res.value()[0].rows[1][0].GetInt4(), 2147483647);

  auto int8_max_res = env.session->Execute(
      "SELECT * FROM generate_series(9223372036854775806, "
      "9223372036854775807)");
  ASSERT_TRUE(int8_max_res.ok()) << int8_max_res.status().message();
  ASSERT_EQ(int8_max_res.value()[0].rows.size(), 2u);
  EXPECT_EQ(int8_max_res.value()[0].rows[0][0].GetInt8(),
            std::numeric_limits<int64_t>::max() - 1);
  EXPECT_EQ(int8_max_res.value()[0].rows[1][0].GetInt8(),
            std::numeric_limits<int64_t>::max());

  // Parser leaves `alias` empty for unaliased TVFs so 1-column TVFs keep their
  // bind-defined column name unless an explicit `AS alias` is written.
  auto parsed_unaliased = Parser::Parse("SELECT * FROM custom_tvf(1)");
  ASSERT_TRUE(parsed_unaliased.ok()) << parsed_unaliased.status().message();
  const auto& sel_unaliased =
      static_cast<const ast::SelectStmt&>(*parsed_unaliased.value()[0]);
  ASSERT_NE(sel_unaliased.from_expr, nullptr);
  ASSERT_EQ(sel_unaliased.from_expr->kind, ast::TableExprKind::TABLE_FUNC);
  const auto& tf_unaliased =
      static_cast<const ast::TableFuncExpr&>(*sel_unaliased.from_expr);
  EXPECT_TRUE(tf_unaliased.alias.empty());
  EXPECT_TRUE(tf_unaliased.col_aliases.empty());
}

TEST(AggTableRegistryTest,
     CustomMultiColumnTableFunctionExecutesViaPhysicalSource) {
  // Define a custom 2-column table function `(idx INT4, label TEXT)` emitting
  // `n` rows (`n` passed as runtime argument) to verify zero-core-edit
  // extensibility through `PhysicalTableFuncSource`.
  struct PairState : TableFuncState {
    int32_t next = 1;
    int32_t limit = 0;
  };

  auto init_fn = [](const TableFunction& /*self*/,
                    const std::vector<Value>& evaluated_args,
                    const TableFuncBindData* /*bind_data*/,
                    const std::vector<LogicalType>& /*output_types*/,
                    const FunctionContext* /*ctx*/)
      -> Result<std::unique_ptr<TableFuncState>> {
    auto st = std::make_unique<PairState>();
    st->limit = (evaluated_args.empty() || evaluated_args[0].IsNull())
                    ? 0
                    : evaluated_args[0].GetInt4();
    return st;
  };

  auto scan_fn = [](TableFuncState* base_state,
                    DataChunk* chunk) -> Result<bool> {
    auto* st = static_cast<PairState*>(base_state);
    if (st->next > st->limit) {
      return false;
    }

    size_t count = 0;
    while (count < kStandardVectorSize && st->next <= st->limit) {
      chunk->data(0).SetInt4(count, st->next);
      chunk->data(1).SetValue(count,
                              Value::MakeText("v" + std::to_string(st->next)));
      ++st->next;
      ++count;
    }
    chunk->SetCardinality(count);
    return count > 0;
  };

  TableFunction custom_tvf{
      .name = "pair_series",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .resolve = &DummyTableResolve,
      .init = init_fn,
      .scan = scan_fn,
  };

  std::vector<std::unique_ptr<PhysicalExpr>> args;
  args.push_back(std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1500)));

  const std::vector<LogicalType> out_types{
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::TEXT},
  };
  PhysicalTableFuncSource src(&custom_tvf, std::move(args), nullptr, out_types,
                              nullptr);
  DataChunk chunk;
  chunk.Initialize(out_types);

  int32_t total = 0;
  std::string first_label;
  std::string last_label;
  while (true) {
    auto step = src.GetData(&chunk);
    ASSERT_TRUE(step.ok()) << step.status().message();
    if (step.value() == SourceResult::FINISHED) {
      break;
    }
    for (size_t r = 0; r < chunk.size(); ++r) {
      ++total;
      EXPECT_EQ(chunk.data(0).GetInt4(r), total);
      const std::string lbl = chunk.data(1).GetValue(r).GetText();
      if (total == 1) {
        first_label = lbl;
      }
      last_label = lbl;
    }
  }

  EXPECT_EQ(total, 1500);
  EXPECT_EQ(first_label, "v1");
  EXPECT_EQ(last_label, "v1500");

  // Also exercise the full Planner -> Optimizer (ConstantFolding +
  // ColumnPruning) -> PhysicalPlanner -> Explain -> PipelineBuilder path on
  // this 2-column TableFunction when selecting only column 1 (`label`).
  P13TestDb env("tvf_multi_col_plan");
  const uint64_t tbl_idx = AllocateTableIndex();
  auto bound_sel = std::make_unique<BoundSelect>();

  std::vector<std::unique_ptr<BoundExpr>> tf_args;
  tf_args.push_back(std::make_unique<BoundBinaryExpr>(
      BinaryOp::ADD, LogicalType{TypeId::INT4},
      std::make_unique<BoundConstantExpr>(Value::MakeInt4(1)),
      std::make_unique<BoundConstantExpr>(Value::MakeInt4(2))));
  std::vector<TableFuncColumn> tf_cols{
      TableFuncColumn{"idx", LogicalType{TypeId::INT4}},
      TableFuncColumn{"label", LogicalType{TypeId::TEXT}},
  };
  bound_sel->from_ref = std::make_unique<BoundTableFuncRef>(
      &custom_tvf, std::move(tf_args), nullptr, "ps", std::move(tf_cols),
      tbl_idx);
  bound_sel->select_list.push_back(BoundSelectItem{
      "label",
      std::make_unique<BoundColumnRefExpr>(ColumnBinding{tbl_idx, 1},
                                           LogicalType{TypeId::TEXT}, "label"),
  });

  auto log_res = Planner::CreateLogicalPlan(*bound_sel);
  ASSERT_TRUE(log_res.ok()) << log_res.status().message();
  auto opt_plan = Planner::OptimizeLogicalPlan(std::move(log_res.value()),
                                               env.db->catalog()->View());
  ASSERT_NE(opt_plan, nullptr);
  auto phys_res =
      Planner::CreatePhysicalPlan(*opt_plan, env.db->catalog()->View());
  ASSERT_TRUE(phys_res.ok()) << phys_res.status().message();

  const std::string plan_text = Planner::FormatExplain(*phys_res.value());
  EXPECT_NE(plan_text.find("FunctionScan on pair_series"), std::string::npos)
      << plan_text;

  auto exec_res = PipelineBuilder::BuildExecutor(*phys_res.value(), nullptr,
                                                 env.db->catalog());
  ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
  ASSERT_TRUE(exec_res.value()->Execute().ok());
  const auto rows = exec_res.value()->TakeResultRows();
  ASSERT_EQ(rows.size(), 3u);
  EXPECT_EQ(rows[0][0].GetText(), "v1");
  EXPECT_EQ(rows[1][0].GetText(), "v2");
  EXPECT_EQ(rows[2][0].GetText(), "v3");
}

TEST(AggTableRegistryTest,
     PhysicalTableFuncSourceLatchesInitAndEvalErrorsWithoutCallingScan) {
  static int scan_calls = 0;
  scan_calls = 0;

  auto fail_init = [](const TableFunction& /*self*/,
                      const std::vector<Value>& /*evaluated_args*/,
                      const TableFuncBindData* /*bind_data*/,
                      const std::vector<LogicalType>& /*output_types*/,
                      const FunctionContext* /*ctx*/)
      -> Result<std::unique_ptr<TableFuncState>> {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE, "bad init");
  };
  auto null_init = [](const TableFunction& /*self*/,
                      const std::vector<Value>& /*evaluated_args*/,
                      const TableFuncBindData* /*bind_data*/,
                      const std::vector<LogicalType>& /*output_types*/,
                      const FunctionContext* /*ctx*/)
      -> Result<std::unique_ptr<TableFuncState>> {
    return std::unique_ptr<TableFuncState>{nullptr};
  };
  auto counting_scan = [](TableFuncState* /*state*/,
                          DataChunk* /*chunk*/) -> Result<bool> {
    ++scan_calls;
    return false;
  };

  const std::vector<LogicalType> out_types{LogicalType{TypeId::INT4}};
  DataChunk chunk;
  chunk.Initialize(out_types);

  // 1. Failing `init` latches error across repeated `GetData` calls and never
  //    invokes `scan`.
  TableFunction fail_tvf{
      .name = "fail_tvf",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .resolve = &DummyTableResolve,
      .init = fail_init,
      .scan = counting_scan,
  };
  PhysicalTableFuncSource fail_src(&fail_tvf, {}, nullptr, out_types, nullptr);
  auto r1 = fail_src.GetData(&chunk);
  auto r2 = fail_src.GetData(&chunk);
  EXPECT_FALSE(r1.ok());
  EXPECT_EQ(r1.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
  EXPECT_FALSE(r2.ok());
  EXPECT_EQ(r2.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
  EXPECT_EQ(scan_calls, 0);

  // 2. `init` returning `Ok(nullptr)` is rejected as `INTERNAL_ERROR` and
  //    never invokes `scan`.
  TableFunction null_tvf{
      .name = "null_tvf",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .resolve = &DummyTableResolve,
      .init = null_init,
      .scan = counting_scan,
  };
  PhysicalTableFuncSource null_src(&null_tvf, {}, nullptr, out_types, nullptr);
  auto n1 = null_src.GetData(&chunk);
  auto n2 = null_src.GetData(&chunk);
  EXPECT_FALSE(n1.ok());
  EXPECT_EQ(n1.status().sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_FALSE(n2.ok());
  EXPECT_EQ(n2.status().sql_state(), SqlState::INTERNAL_ERROR);
  EXPECT_EQ(scan_calls, 0);

  // 3. Argument evaluation failure (`1 / 0`) latches `DIVISION_BY_ZERO` across
  //    repeated `GetData` calls without ever calling `scan`.
  std::vector<std::unique_ptr<PhysicalExpr>> div0_args;
  div0_args.push_back(std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::DIV, LogicalType{TypeId::INT4},
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)),
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0))));
  PhysicalTableFuncSource eval_src(&fail_tvf, std::move(div0_args), nullptr,
                                   out_types, nullptr);
  auto e1 = eval_src.GetData(&chunk);
  auto e2 = eval_src.GetData(&chunk);
  EXPECT_FALSE(e1.ok());
  EXPECT_EQ(e1.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  EXPECT_FALSE(e2.ok());
  EXPECT_EQ(e2.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  EXPECT_EQ(scan_calls, 0);
}

TEST(AggTableRegistryTest,
     UnresolvedParamNestedAggregatesAndNullAggregateEdgeCases) {
  P13TestDb env("nested_param_aggs");
  ASSERT_TRUE(env.session->Execute("CREATE TABLE t (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(env.session->Execute("INSERT INTO t VALUES (1), (2)").ok());

  // 1. Nested unary `$1` inside `SUM(-$1)`, `AVG(-$1)`, `MIN(-$1)` defers pass
  //    1 and converges cleanly once `$1 + 1` infers `$1` as `INT4`.
  auto parsed_num = Parser::Parse(
      "SELECT SUM($1), AVG($1), SUM(-$1), AVG(-$1), MIN(-$1), MAX($1 + 1) "
      "FROM t");
  ASSERT_TRUE(parsed_num.ok()) << parsed_num.status().message();
  std::vector<LogicalType> num_param_types;
  auto bound_num = Binder::BindWithParams(
      *parsed_num.value()[0], env.db->catalog()->View(), {}, &num_param_types);
  ASSERT_TRUE(bound_num.ok()) << bound_num.status().message();
  ASSERT_EQ(num_param_types.size(), 1u);
  EXPECT_EQ(num_param_types[0].id, TypeId::INT4);

  // 2. Nested `BOOL_AND(NOT $1)` converges cleanly once `$1 AND true` infers
  //    `$1` as `BOOLEAN`.
  auto parsed_bool =
      Parser::Parse("SELECT BOOL_AND(NOT $1), BOOL_OR($1 AND true) FROM t");
  ASSERT_TRUE(parsed_bool.ok()) << parsed_bool.status().message();
  std::vector<LogicalType> bool_param_types;
  auto bound_bool =
      Binder::BindWithParams(*parsed_bool.value()[0], env.db->catalog()->View(),
                             {}, &bool_param_types);
  ASSERT_TRUE(bound_bool.ok()) << bound_bool.status().message();
  ASSERT_EQ(bool_param_types.size(), 1u);
  EXPECT_EQ(bool_param_types[0].id, TypeId::BOOLEAN);

  // 3. Concrete `MIN(NULL)` and `MAX(NULL)` execute cleanly (never dropped from
  //    `collected_aggs`), while literal `SUM(NULL)` still raises `42883`.
  auto min_max_null =
      env.session->Execute("SELECT MIN(NULL), MAX(NULL) FROM t");
  ASSERT_TRUE(min_max_null.ok()) << min_max_null.status().message();
  ASSERT_EQ(min_max_null.value()[0].rows.size(), 1u);
  EXPECT_TRUE(min_max_null.value()[0].rows[0][0].IsNull());
  EXPECT_TRUE(min_max_null.value()[0].rows[0][1].IsNull());

  auto sum_null = env.session->Execute("SELECT SUM(NULL) FROM t");
  EXPECT_FALSE(sum_null.ok());
  EXPECT_EQ(sum_null.status().sql_state(), SqlState::UNDEFINED_FUNCTION);
}

TEST(AggTableRegistryTest,
     AggregateCombineEdgeCasesAndInvalidHashAggLayoutRejected) {
  const FunctionRegistry& reg = FunctionRegistry::Instance();

  // 1. `CombineCountState` overflow (`INT64_MAX + 1` -> `22003`).
  {
    const AggregateFunction* fn = reg.LookupAggregate("count");
    ASSERT_NE(fn, nullptr);

    ScopedAggState a(fn, true, {}, LogicalType{TypeId::INT8});
    ScopedAggState b(fn, true, {}, LogicalType{TypeId::INT8});
    *reinterpret_cast<int64_t*>(a.mem) = std::numeric_limits<int64_t>::max();
    *reinterpret_cast<int64_t*>(b.mem) = 1;
    Status st = fn->combine(a.spec, b.mem, a.mem);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
  }

  // 2. `CombineSumState` FLOAT8 overflow (`DBL_MAX + DBL_MAX` -> `22003`).
  {
    const AggregateFunction* fn = reg.LookupAggregate("sum");
    ASSERT_NE(fn, nullptr);

    ScopedAggState a(fn, false, {LogicalType{TypeId::FLOAT8}},
                     LogicalType{TypeId::FLOAT8});
    ScopedAggState b(fn, false, {LogicalType{TypeId::FLOAT8}},
                     LogicalType{TypeId::FLOAT8});
    Vector va(LogicalType{TypeId::FLOAT8}, 1);
    va.SetFloat8(0, std::numeric_limits<double>::max());
    ASSERT_TRUE(fn->update(a.spec, {&va}, 0, a.mem).ok());
    ASSERT_TRUE(fn->update(b.spec, {&va}, 0, b.mem).ok());
    Status st = fn->combine(a.spec, b.mem, a.mem);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
  }

  // 3. `CombineAvgState` & `FinalizeAvgState` reject missing `arg_types` cleanly.
  {
    const AggregateFunction* fn = reg.LookupAggregate("avg");
    ASSERT_NE(fn, nullptr);

    ScopedAggState a(fn, false, {LogicalType{TypeId::INT4}},
                     LogicalType{TypeId::FLOAT8});
    ScopedAggState b(fn, false, {LogicalType{TypeId::INT4}},
                     LogicalType{TypeId::FLOAT8});
    Vector vi(LogicalType{TypeId::INT4}, 1);
    vi.SetInt4(0, 7);
    ASSERT_TRUE(fn->update(a.spec, {&vi}, 0, a.mem).ok());
    ASSERT_TRUE(fn->update(b.spec, {&vi}, 0, b.mem).ok());

    AggregateExecSpec missing_arg_spec = a.spec;
    missing_arg_spec.arg_types.clear();
    EXPECT_EQ(fn->combine(missing_arg_spec, b.mem, a.mem).sql_state(),
              SqlState::INTERNAL_ERROR);
    auto fin = fn->finalize(missing_arg_spec, a.mem);
    EXPECT_FALSE(fin.ok());
    EXPECT_EQ(fin.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // 4. `STRING_AGG` empty-string (`""`) vs NULL vs empty-delimiter (`""`)
  //    associative combine matches serial update identically.
  {
    const AggregateFunction* fn = reg.LookupAggregate("string_agg");
    ASSERT_NE(fn, nullptr);

    Vector vals(LogicalType{TypeId::TEXT}, 5);
    Vector delims(LogicalType{TypeId::TEXT}, 5);
    vals.SetValue(0, Value::MakeText(""));
    delims.SetValue(0, Value::MakeText(","));
    vals.SetNull(1);
    delims.SetValue(1, Value::MakeText(":"));
    vals.SetValue(2, Value::MakeText("b"));
    delims.SetValue(2, Value::MakeText(""));
    vals.SetValue(3, Value::MakeText(""));
    delims.SetNull(3);
    vals.SetValue(4, Value::MakeText("c"));
    delims.SetValue(4, Value::MakeText("-"));

    ScopedAggState serial(
        fn, false, {LogicalType{TypeId::TEXT}, LogicalType{TypeId::TEXT}},
        LogicalType{TypeId::TEXT});
    ScopedAggState left(fn, false,
                        {LogicalType{TypeId::TEXT}, LogicalType{TypeId::TEXT}},
                        LogicalType{TypeId::TEXT});
    ScopedAggState right(fn, false,
                         {LogicalType{TypeId::TEXT}, LogicalType{TypeId::TEXT}},
                         LogicalType{TypeId::TEXT});
    for (size_t r = 0; r < 5; ++r) {
      ASSERT_TRUE(
          fn->update(serial.spec, {&vals, &delims}, r, serial.mem).ok());
      ScopedAggState& target = (r < 2) ? left : right;
      ASSERT_TRUE(
          fn->update(target.spec, {&vals, &delims}, r, target.mem).ok());
    }
    ASSERT_TRUE(fn->combine(left.spec, right.mem, left.mem).ok());
    auto s_res = fn->finalize(serial.spec, serial.mem);
    auto c_res = fn->finalize(left.spec, left.mem);
    ASSERT_TRUE(s_res.ok());
    ASSERT_TRUE(c_res.ok());
    EXPECT_EQ(s_res.value().GetText(), "b-c");
    EXPECT_EQ(c_res.value().GetText(), s_res.value().GetText());
  }

  // 5. `HashAggSink` rejects invalid non-power-of-two `state_align` cleanly.
  {
    AggregateFunction bad_agg{
        .name = "bad_align",
        .explain_name = "BAD_ALIGN",
        .aliases = {},
        .min_args = 0,
        .max_args = 0,
        .allow_star = true,
        .state_size = 8,
        .state_align = 3,
        .resolve = &DummyAggResolve,
        .init = &DummyAggInit,
        .update = &DummyAggUpdate,
        .combine = &DummyAggCombine,
        .finalize = &DummyAggFinalize,
        .destroy = nullptr,
    };

    auto hash_state = std::make_shared<HashAggState>();
    hash_state->output_types = {LogicalType{TypeId::INT8}};
    std::vector<PhysicalAggSpec> aggs;
    PhysicalAggSpec spec;
    spec.func = &bad_agg;
    spec.return_type = LogicalType{TypeId::INT8};
    spec.is_star = true;
    aggs.push_back(std::move(spec));
    HashAggSink sink(hash_state, {}, std::move(aggs));

    DataChunk empty_chunk;
    empty_chunk.Initialize(std::vector<LogicalType>{}, 1);
    empty_chunk.SetCardinality(1);
    auto consume_res = sink.Consume(empty_chunk);
    EXPECT_FALSE(consume_res.ok());
    EXPECT_EQ(consume_res.status().sql_state(), SqlState::INTERNAL_ERROR);
    Status fin_st = sink.Finalize();
    EXPECT_FALSE(fin_st.ok());
    EXPECT_EQ(fin_st.sql_state(), SqlState::INTERNAL_ERROR);
  }
}

}  // namespace
}  // namespace rocksql
