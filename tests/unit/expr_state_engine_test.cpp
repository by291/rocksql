// =============================================================================
// tests/unit/expr_state_engine_test.cpp — Expression Engine Tests
// =============================================================================
//
// Verifies stateful expression engine components in isolation:
//   - Task 1: `UnifiedVectorFormat`, `Vector::ToUnifiedFormat()`, and
//     `Vector::ReleaseSharedRef()` (preventing cross-chunk CoW buffer pinning).
//   - Task 2: `CompiledLikePattern` (6 fast-path kinds + UTF-8/escape parity)
//     and Google `RE2`-backed `CompiledPosixRegex` (POSIX ERE semantics,
//     `ExtractSubstring`, `Replace`, and linear-time ReDoS safety).
//   - Task 3: Stateful `ExpressionExecutor` & `ExpressionState` tree (buffer
//     reuse, RAII shared-ref cleanup, lazy NULL-safe pattern caching, and
//     `SUBQUERY` `test_expr` state).
//   - Task 4: Parallel worker-local `ExpressionExecutor` isolation across
//     cloned streaming operators.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operators/hash_agg_distinct_operators.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/operators/sort_topn_operators.hpp"
#include "execution/operators/stream_agg_distinct_operators.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "plan/physical_expr.hpp"
#include "runtime/memory_pool.hpp"

namespace rocksql {
namespace {

// =============================================================================
// Task 1: `UnifiedVectorFormat`, `ToUnifiedFormat()` & `ReleaseSharedRef()`
// =============================================================================

TEST(ExprStateEngineTest,
     UnifiedVectorFormatAllLayoutsOversizedAndReleaseSharedRef) {
  // 1. `FLAT` vector (all-valid and with NULLs).
  {
    Vector flat(LogicalType{TypeId::INT4}, 8);
    for (int32_t i = 0; i < 6; ++i) {
      flat.SetInt4(static_cast<size_t>(i), i * 10);
    }

    UnifiedVectorFormat fmt;
    flat.ToUnifiedFormat(6, &fmt);
    EXPECT_EQ(fmt.vector_type, VectorType::FLAT);
    EXPECT_EQ(fmt.type.id, TypeId::INT4);
    EXPECT_TRUE(fmt.all_valid);
    EXPECT_TRUE(fmt.owned_sel.empty());  // <= 1024 uses static kIdentitySel
    ASSERT_NE(fmt.data, nullptr);
    const int32_t* vals = fmt.GetData<int32_t>();
    for (size_t i = 0; i < 6; ++i) {
      const uint32_t idx = fmt.get_index(i);
      EXPECT_EQ(idx, static_cast<uint32_t>(i));
      EXPECT_TRUE(fmt.IsValid(idx));
      EXPECT_EQ(vals[idx], static_cast<int32_t>(i * 10));
    }

    flat.SetNull(2);
    flat.ToUnifiedFormat(6, &fmt);
    EXPECT_FALSE(fmt.all_valid);
    EXPECT_TRUE(fmt.IsValid(fmt.get_index(1)));
    EXPECT_FALSE(fmt.IsValid(fmt.get_index(2)));
    EXPECT_TRUE(fmt.IsValid(fmt.get_index(3)));
  }

  // 2. `CONSTANT` vector (non-NULL and NULL) + `SQL_NULL` + `STRUCT`/`ARRAY`.
  {
    Vector c_live(Value::MakeText("hello"));
    UnifiedVectorFormat fmt;
    c_live.ToUnifiedFormat(10, &fmt);
    EXPECT_EQ(fmt.vector_type, VectorType::CONSTANT);
    EXPECT_TRUE(fmt.all_valid);
    EXPECT_TRUE(fmt.owned_sel.empty());
    const auto* svs = fmt.GetData<std::string_view>();
    for (size_t i = 0; i < 10; ++i) {
      EXPECT_EQ(fmt.get_index(i), 0u);
      EXPECT_TRUE(fmt.IsValid(fmt.get_index(i)));
      EXPECT_EQ(svs[fmt.get_index(i)], "hello");
    }

    Vector c_null(Value::Null(TypeId::INT4));
    c_null.ToUnifiedFormat(5, &fmt);
    EXPECT_EQ(fmt.vector_type, VectorType::CONSTANT);
    EXPECT_FALSE(fmt.all_valid);
    EXPECT_FALSE(fmt.IsValid(fmt.get_index(3)));

    Vector sql_null(LogicalType{TypeId::SQL_NULL}, 4);
    sql_null.ToUnifiedFormat(4, &fmt);
    EXPECT_FALSE(fmt.all_valid);
    EXPECT_EQ(fmt.data, nullptr);
    EXPECT_FALSE(fmt.IsValid(fmt.get_index(0)));

    const LogicalType struct_t =
        LogicalType::Struct({{"a", LogicalType{TypeId::INT4}}});
    Vector svec(struct_t, 2);
    svec.SetValue(0, Value::MakeStruct(struct_t, {Value::MakeInt4(7)}));
    svec.ToUnifiedFormat(1, &fmt);
    EXPECT_EQ(fmt.data, nullptr);
    EXPECT_TRUE(fmt.IsValid(fmt.get_index(0)));

    const LogicalType arr_t = LogicalType::Array(LogicalType{TypeId::INT4});
    Vector avec(arr_t, 2);
    avec.SetValue(0, Value::MakeArray(arr_t, {Value::MakeInt4(1)}));
    avec.ToUnifiedFormat(1, &fmt);
    ASSERT_NE(fmt.data, nullptr);
    EXPECT_EQ(fmt.GetData<ListEntry>()[fmt.get_index(0)].length, 1u);
  }

  // 3. `DICTIONARY` (non-empty slice and 0-row empty slice).
  {
    Vector base(LogicalType{TypeId::INT8}, 5);
    for (int64_t i = 0; i < 5; ++i) {
      base.SetInt8(static_cast<size_t>(i), i + 100);
    }

    Vector dict(LogicalType{TypeId::INT8}, 0);
    SelectionVector sel{{4, 1, 4}};
    dict.ReferenceAndSlice(base, sel, 3);

    UnifiedVectorFormat fmt;
    dict.ToUnifiedFormat(3, &fmt);
    EXPECT_EQ(fmt.vector_type, VectorType::DICTIONARY);
    EXPECT_TRUE(fmt.owned_sel.empty());
    const int64_t* vals = fmt.GetData<int64_t>();
    EXPECT_EQ(vals[fmt.get_index(0)], 104);
    EXPECT_EQ(vals[fmt.get_index(1)], 101);
    EXPECT_EQ(vals[fmt.get_index(2)], 104);

    // 0-row empty `DICTIONARY` slice succeeds cleanly without reading data.
    Vector empty_dict(LogicalType{TypeId::INT8}, 0);
    SelectionVector empty_sel;
    empty_dict.ReferenceAndSlice(base, empty_sel, 0);
    empty_dict.ToUnifiedFormat(0, &fmt);
    EXPECT_EQ(fmt.vector_type, VectorType::DICTIONARY);
  }

  // 4. Oversized chunk (`count = 1500 > kStandardVectorSize`): alternating
  //    `CONSTANT` -> `FLAT` into the SAME `UnifiedVectorFormat` MUST overwrite
  //    `owned_sel` cleanly with `0..1499` (never stale zeros!).
  {
    constexpr size_t kBigCount = kStandardVectorSize + 476;
    Vector c_vec(Value::MakeInt4(99));
    Vector f_vec(LogicalType{TypeId::INT4}, kBigCount);
    for (size_t i = 0; i < kBigCount; ++i) {
      f_vec.SetInt4(i, static_cast<int32_t>(i));
    }

    UnifiedVectorFormat reused_fmt;
    c_vec.ToUnifiedFormat(kBigCount, &reused_fmt);
    ASSERT_EQ(reused_fmt.owned_sel.size(), kBigCount);
    EXPECT_EQ(reused_fmt.get_index(0), 0u);
    EXPECT_EQ(reused_fmt.get_index(kBigCount - 1), 0u);

    f_vec.ToUnifiedFormat(kBigCount, &reused_fmt);
    ASSERT_EQ(reused_fmt.owned_sel.size(), kBigCount);
    EXPECT_EQ(reused_fmt.get_index(0), 0u);
    EXPECT_EQ(reused_fmt.get_index(1234), 1234u);
    EXPECT_EQ(reused_fmt.get_index(kBigCount - 1),
              static_cast<uint32_t>(kBigCount - 1));
    EXPECT_EQ(reused_fmt.GetData<int32_t>()[reused_fmt.get_index(1234)], 1234);
  }

  // 5. `Vector::ReleaseSharedRef()` prevents upstream CoW reallocation while
  //    keeping privately owned buffers intact, and detached (`buffer_ == null`)
  //    vectors stay safe under `capacity()`, `Reset()`, and `ToUnifiedFormat()`.
  {
    Vector upstream(LogicalType{TypeId::INT4}, kStandardVectorSize);
    upstream.SetInt4(0, 42);
    const int32_t* orig_ptr = upstream.GetData<int32_t>();

    // Privately owned vector: `ReleaseSharedRef()` is a no-op.
    Vector owned_scratch(LogicalType{TypeId::INT4}, kStandardVectorSize);
    const int32_t* scratch_ptr = owned_scratch.GetData<int32_t>();
    owned_scratch.ReleaseSharedRef();
    EXPECT_EQ(owned_scratch.GetData<int32_t>(), scratch_ptr);

    // Shared `Reference()` alias: `ReleaseSharedRef()` drops the shared ref so
    // `upstream.Reset()` reuses `orig_ptr` in place with ZERO CoW allocation!
    Vector alias(LogicalType{TypeId::INT4}, 0);
    alias.Reference(upstream);
    EXPECT_TRUE(upstream.HasSharedBuffer());
    alias.ReleaseSharedRef();
    EXPECT_FALSE(upstream.HasSharedBuffer());
    EXPECT_EQ(alias.capacity(), 0u);

    UnifiedVectorFormat detached_fmt;
    alias.ToUnifiedFormat(0, &detached_fmt);
    EXPECT_EQ(detached_fmt.data, nullptr);
    EXPECT_FALSE(detached_fmt.IsValid(0));

    upstream.Reset();
    EXPECT_EQ(upstream.GetData<int32_t>(), orig_ptr);

    // Detached vector re-allocates cleanly on `Reset(size)` or `SetConstant`.
    alias.Reset(4);
    alias.SetInt4(0, 77);
    EXPECT_EQ(alias.GetInt4(0), 77);
  }
}

// =============================================================================
// Task 2: `CompiledLikePattern` & Google `RE2`-Backed `CompiledPosixRegex`
// =============================================================================

TEST(ExprStateEngineTest,
     CompiledLikePatternAllKindsUtf8EscapesMalformedAndBinaryNull) {
  using Kind = text_utils::CompiledLikePattern::Kind;

  // Verify classification of all 6 dispatch kinds.
  EXPECT_EQ(text_utils::CompiledLikePattern::Compile("%", false).kind(),
            Kind::MATCH_ALL);
  EXPECT_EQ(text_utils::CompiledLikePattern::Compile("%%%", true).kind(),
            Kind::MATCH_ALL);
  EXPECT_EQ(text_utils::CompiledLikePattern::Compile("", false).kind(),
            Kind::EXACT);
  EXPECT_EQ(text_utils::CompiledLikePattern::Compile("hello", false).kind(),
            Kind::EXACT);
  EXPECT_EQ(text_utils::CompiledLikePattern::Compile("abc\\", false).kind(),
            Kind::EXACT);
  EXPECT_EQ(text_utils::CompiledLikePattern::Compile("foo%%", false).kind(),
            Kind::PREFIX);
  EXPECT_EQ(text_utils::CompiledLikePattern::Compile("%bar", true).kind(),
            Kind::SUFFIX);
  EXPECT_EQ(text_utils::CompiledLikePattern::Compile("%\\", false).kind(),
            Kind::SUFFIX);
  EXPECT_EQ(text_utils::CompiledLikePattern::Compile("%mid%", false).kind(),
            Kind::SUBSTRING);
  EXPECT_EQ(text_utils::CompiledLikePattern::Compile("%%Mid%%", true).kind(),
            Kind::SUBSTRING);
  EXPECT_EQ(text_utils::CompiledLikePattern::Compile("a%b", false).kind(),
            Kind::GENERAL);
  EXPECT_EQ(text_utils::CompiledLikePattern::Compile("a_b", false).kind(),
            Kind::GENERAL);
  // Malformed / backslash-split UTF-8 MUST fall back to `GENERAL` so parity
  // with `MatchLike` is 100% preserved!
  EXPECT_EQ(
      text_utils::CompiledLikePattern::Compile("\xC3\\\xA9%", false).kind(),
      Kind::GENERAL);

  // Exhaustive parity gauntlet against `text_utils::MatchLike` including
  // escapes, trailing `\`, UTF-8 multi-byte code points, malformed UTF-8, and
  // embedded `\0` bytes.
  const std::vector<std::string> patterns = {
      "",
      "%",
      "%%%",
      "hello",
      "Hello",
      "hello%",
      "%world",
      "%lo wo%",
      "a_c",
      "a\\%b",
      "a\\_b",
      "a\\\\b",
      "abc\\",
      "%\\",
      "\\%",
      "caf\xC3\xA9%",
      "%\xC3\xA9",
      "%\xC3\xA9%",
      "\xC3\\\xA9%",
      "a%b%c",
      "%a_b%",
      std::string("a\0b%", 4),
      std::string("%\0z", 3),
  };

  const std::vector<std::string> texts = {
      "",
      "hello",
      "HELLO",
      "hello world",
      "HELLO WORLD",
      "world",
      "abc",
      "a%b",
      "a_b",
      "a\\b",
      "abc\\",
      "\\",
      "%",
      "caf\xC3\xA9!",
      "CAF\xC3\xA9!",
      "caf\xC3\xA9",
      "a\xC3\xA9"
      "c",
      "aXXbYYc",
      std::string("a\0b123", 6),
      std::string("xx\0z", 4),
  };

  for (bool icase : {false, true}) {
    for (const std::string& pat : patterns) {
      const auto compiled =
          text_utils::CompiledLikePattern::Compile(pat, icase);
      for (const std::string& txt : texts) {
        EXPECT_EQ(compiled.Match(txt), text_utils::MatchLike(txt, pat, icase))
            << "mismatch icase=" << icase << " pat_len=" << pat.size()
            << " txt_len=" << txt.size();
      }
    }
  }
}

TEST(ExprStateEngineTest,
     CompiledPosixRegexRe2SemanticsSubstringReplaceAndReDoS) {
  // 1. Single-line anchors (`^`/`$`), dot matching `\n`, and case folding.
  {
    auto rx_anchor = text_utils::CompiledPosixRegex::Compile("^b", false);
    ASSERT_TRUE(rx_anchor.ok()) << rx_anchor.status().message();
    EXPECT_FALSE(rx_anchor.value().PartialMatch("a\nb"));
    EXPECT_TRUE(rx_anchor.value().PartialMatch("b\na"));

    auto rx_dot = text_utils::CompiledPosixRegex::Compile("a.b", false);
    ASSERT_TRUE(rx_dot.ok()) << rx_dot.status().message();
    EXPECT_TRUE(rx_dot.value().PartialMatch("a\nb"));

    auto rx_icase = text_utils::CompiledPosixRegex::Compile("^alpha$", true);
    ASSERT_TRUE(rx_icase.ok()) << rx_icase.status().message();
    EXPECT_TRUE(rx_icase.value().PartialMatch("ALPHA"));
    EXPECT_FALSE(rx_icase.value().PartialMatch("alpha\nbeta"));
  }

  // 2. Invalid regex returns SQLSTATE `2201B` (`INVALID_REGULAR_EXPRESSION`).
  {
    auto bad1 = text_utils::CompiledPosixRegex::Compile("[", false);
    EXPECT_FALSE(bad1.ok());
    EXPECT_EQ(bad1.status().sql_state(), SqlState::INVALID_REGULAR_EXPRESSION);

    auto bad2 = text_utils::CompiledPosixRegex::Compile("(unclosed", true);
    EXPECT_FALSE(bad2.ok());
    EXPECT_EQ(bad2.status().sql_state(), SqlState::INVALID_REGULAR_EXPRESSION);
  }

  // 3. `ExtractSubstring`: POSIX leftmost-longest, capturing group 1 vs whole
  //    match, unmatched optional group -> nullopt, empty match -> `""`.
  {
    auto rx_longest = text_utils::CompiledPosixRegex::Compile("a|ab", false);
    ASSERT_TRUE(rx_longest.ok());
    auto sub = rx_longest.value().ExtractSubstring("ab");
    ASSERT_TRUE(sub.has_value());
    EXPECT_EQ(*sub, "ab");

    auto rx_grp =
        text_utils::CompiledPosixRegex::Compile("foo([0-9]+)bar", false);
    ASSERT_TRUE(rx_grp.ok());
    auto sub_g = rx_grp.value().ExtractSubstring("xxfoo123barzz");
    ASSERT_TRUE(sub_g.has_value());
    EXPECT_EQ(*sub_g, "123");

    // Unmatched optional capturing group returns `std::nullopt` (SQL NULL).
    auto rx_opt = text_utils::CompiledPosixRegex::Compile("(a)|b", false);
    ASSERT_TRUE(rx_opt.ok());
    EXPECT_FALSE(rx_opt.value().ExtractSubstring("b").has_value());

    // Empty-subject matches (including default-constructed `std::string_view{}`
    // with `data() == nullptr`) MUST return empty `""` (not `std::nullopt`),
    // while non-participating capturing groups on `""` MUST still return
    // `std::nullopt`.
    auto rx_empty_pat = text_utils::CompiledPosixRegex::Compile("", false);
    ASSERT_TRUE(rx_empty_pat.ok());
    auto sub_empty_1 = rx_empty_pat.value().ExtractSubstring("");
    ASSERT_TRUE(sub_empty_1.has_value());
    EXPECT_EQ(*sub_empty_1, "");
    auto sub_empty_nullsv =
        rx_empty_pat.value().ExtractSubstring(std::string_view{});
    ASSERT_TRUE(sub_empty_nullsv.has_value());
    EXPECT_EQ(*sub_empty_nullsv, "");

    auto rx_star = text_utils::CompiledPosixRegex::Compile("a*", false);
    ASSERT_TRUE(rx_star.ok());
    auto sub_star = rx_star.value().ExtractSubstring("");
    ASSERT_TRUE(sub_star.has_value());
    EXPECT_EQ(*sub_star, "");

    auto rx_anchors = text_utils::CompiledPosixRegex::Compile("^$", false);
    ASSERT_TRUE(rx_anchors.ok());
    auto sub_anchors = rx_anchors.value().ExtractSubstring("");
    ASSERT_TRUE(sub_anchors.has_value());
    EXPECT_EQ(*sub_anchors, "");

    auto rx_cap_star = text_utils::CompiledPosixRegex::Compile("(a*)", false);
    ASSERT_TRUE(rx_cap_star.ok());
    auto sub_cap_star = rx_cap_star.value().ExtractSubstring("");
    ASSERT_TRUE(sub_cap_star.has_value());
    EXPECT_EQ(*sub_cap_star, "");

    auto rx_unmatched_on_empty =
        text_utils::CompiledPosixRegex::Compile("(a)|", false);
    ASSERT_TRUE(rx_unmatched_on_empty.ok());
    EXPECT_FALSE(
        rx_unmatched_on_empty.value().ExtractSubstring("").has_value());
    EXPECT_EQ(rx_empty_pat.value().Replace(std::string_view{}, "X", true), "X");

    // Valid empty match returns empty `string_view` (NOT `std::nullopt`).
    auto rx_empty = text_utils::CompiledPosixRegex::Compile("b*", false);
    ASSERT_TRUE(rx_empty.ok());
    auto sub_empty = rx_empty.value().ExtractSubstring("abc");
    ASSERT_TRUE(sub_empty.has_value());
    EXPECT_EQ(*sub_empty, "");
  }

  // 4. `Replace`: single & global, `\&`, `\1..\9`, `\0` -> `'0'`, out-of-range
  //    `\5` -> `""`, `\\`, and trailing lone `\`.
  {
    auto rx_num = text_utils::CompiledPosixRegex::Compile("([0-9]+)", false);
    ASSERT_TRUE(rx_num.ok());
    EXPECT_EQ(rx_num.value().Replace("foo12bar34", "[\\1]", /*global=*/true),
              "foo[12]bar[34]");
    EXPECT_EQ(rx_num.value().Replace("foo12bar34", "[\\1]", /*global=*/false),
              "foo[12]bar34");
    EXPECT_EQ(rx_num.value().Replace("a12b", "<\\&:\\0:\\5:\\\\>", true),
              "a<12:0::\\>b");
    EXPECT_EQ(rx_num.value().Replace("a12b", "X\\", false), "aX\\b");
  }

  // 5. Embedded `\0` byte safety.
  {
    const std::string pat("a\0b", 3);
    const std::string subj("xxa\0byy", 7);
    auto rx_nul = text_utils::CompiledPosixRegex::Compile(pat, false);
    ASSERT_TRUE(rx_nul.ok()) << rx_nul.status().message();
    EXPECT_TRUE(rx_nul.value().PartialMatch(subj));
    EXPECT_FALSE(rx_nul.value().PartialMatch("xxa"));
  }

  // 6. Linear-time ReDoS safety: `(a+)+b` against 100 `'a'`s finishes in
  //    microseconds (would hang for centuries under backtracking `std::regex`).
  {
    auto rx_redos = text_utils::CompiledPosixRegex::Compile("(a+)+b", false);
    ASSERT_TRUE(rx_redos.ok()) << rx_redos.status().message();
    const std::string evil(100, 'a');
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT_FALSE(rx_redos.value().PartialMatch(evil));
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0)
            .count();
    EXPECT_LT(elapsed_ms, 50);
  }
}

// =============================================================================
// Task 3: Stateful `ExpressionExecutor` & `ExpressionState` Tree
// =============================================================================

TEST(ExprStateEngineTest,
     StatefulExpressionExecutorReusePatternCacheNullSafetyAndNoPinning) {
  // Input schema: (id INT4, flag BOOLEAN, name TEXT)
  const std::vector<LogicalType> schema = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::BOOLEAN},
      LogicalType{TypeId::TEXT},
  };

  auto make_chunk = [&](const std::vector<
                        std::tuple<std::optional<int32_t>, std::optional<bool>,
                                   std::optional<std::string>>>& rows) {
    DataChunk chunk;
    chunk.Initialize(schema, kStandardVectorSize);
    for (size_t i = 0; i < rows.size(); ++i) {
      if (std::get<0>(rows[i]).has_value()) {
        chunk.data(0).SetInt4(i, *std::get<0>(rows[i]));
      } else {
        chunk.data(0).SetNull(i);
      }
      if (std::get<1>(rows[i]).has_value()) {
        chunk.data(1).SetBool(i, *std::get<1>(rows[i]));
      } else {
        chunk.data(1).SetNull(i);
      }
      if (std::get<2>(rows[i]).has_value()) {
        chunk.data(2).SetText(i, *std::get<2>(rows[i]));
      } else {
        chunk.data(2).SetNull(i);
      }
    }
    chunk.SetCardinality(rows.size());
    return chunk;
  };

  // 1. Multi-chunk reuse across `BOOL` short-circuit (`id != 0 AND 100 / id > 5`),
  //    `CASE` short-circuit (`CASE WHEN id = 0 THEN -1 ELSE 100 / id END`),
  //    `COALESCE`, `CAST`, and `Select()`, verifying ZERO upstream buffer
  //    pinning (`HasSharedBuffer() == false`) after every call!
  {
    // `id != 0 AND (100 / id) > 5`
    std::vector<std::unique_ptr<PhysicalExpr>> and_args;
    and_args.push_back(std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::NEQ, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0))));
    and_args.push_back(std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalBinaryExpr>(
            BinaryOp::DIV, LogicalType{TypeId::INT4},
            std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(100)),
            std::make_unique<PhysicalColumnRefExpr>(0u,
                                                    LogicalType{TypeId::INT4})),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(5))));
    PhysicalBoolExpr and_pred(BoolOp::AND, std::move(and_args));

    // `CASE WHEN id = 0 THEN -1 ELSE 100 / id END`
    std::vector<PhysicalCaseWhen> whens;
    whens.push_back(PhysicalCaseWhen{
        std::make_unique<PhysicalBinaryExpr>(
            BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
            std::make_unique<PhysicalColumnRefExpr>(0u,
                                                    LogicalType{TypeId::INT4}),
            std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0))),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(-1)),
    });
    auto else_expr = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::DIV, LogicalType{TypeId::INT4},
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(100)),
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));
    PhysicalCaseExpr case_expr(LogicalType{TypeId::INT4}, std::move(whens),
                               std::move(else_expr));

    // Direct `COLUMN_REF` boolean predicate `WHERE flag` (tests `select_pred_vec`
    // `ReleaseSharedRef()`).
    PhysicalColumnRefExpr flag_ref(1u, LogicalType{TypeId::BOOLEAN});

    ExpressionExecutor sel_exec(and_pred);
    ExpressionExecutor case_exec(case_expr);
    ExpressionExecutor flag_exec(flag_ref);

    SelectionVector sel;
    Vector case_out(LogicalType{TypeId::INT4}, kStandardVectorSize);

    for (int iter = 0; iter < 3; ++iter) {
      DataChunk chunk = make_chunk({
          {0, true, "zero"},
          {10, false, "ten"},
          {std::nullopt, true, "null_id"},
          {50, std::nullopt, "fifty"},
      });

      auto matched = sel_exec.Select(chunk, &sel);
      ASSERT_TRUE(matched.ok()) << matched.status().message();
      ASSERT_EQ(matched.value(), 1u);
      EXPECT_EQ(sel.indices[0], 1u);  // id=10 -> 100/10=10 > 5; id=0 safe!
      EXPECT_FALSE(chunk.data(0).HasSharedBuffer());
      EXPECT_FALSE(chunk.data(1).HasSharedBuffer());
      EXPECT_FALSE(chunk.data(2).HasSharedBuffer());

      ASSERT_TRUE(case_exec.EvaluateExpression(chunk, &case_out).ok());
      EXPECT_EQ(case_out.GetInt4(0), -1);
      EXPECT_EQ(case_out.GetInt4(1), 10);
      EXPECT_TRUE(case_out.IsNull(2));
      EXPECT_EQ(case_out.GetInt4(3), 2);
      EXPECT_FALSE(chunk.data(0).HasSharedBuffer());

      auto flag_matched = flag_exec.Select(chunk, &sel);
      ASSERT_TRUE(flag_matched.ok()) << flag_matched.status().message();
      ASSERT_EQ(flag_matched.value(), 2u);
      EXPECT_FALSE(chunk.data(1).HasSharedBuffer());
    }
  }

  // 2. Pattern caching across constant & dynamic `$1` patterns + NULL-safe
  //    lazy regex compilation (`NULL ~ '[bad'` -> NULL without error, followed
  //    by non-NULL row -> `2201B`, followed by valid `$1` -> works cleanly!).
  {
    PhysicalBinaryExpr rx_param_expr(
        BinaryOp::REGEX_MATCH, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(2u, LogicalType{TypeId::TEXT}),
        std::make_unique<PhysicalParamExpr>(1u, LogicalType{TypeId::TEXT}));

    PhysicalBinaryExpr like_param_expr(
        BinaryOp::ILIKE, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(2u, LogicalType{TypeId::TEXT}),
        std::make_unique<PhysicalParamExpr>(1u, LogicalType{TypeId::TEXT}));

    ExpressionExecutor rx_exec(rx_param_expr);
    ExpressionExecutor like_exec(like_param_expr);

    // 2a. All-NULL subject chunk with invalid `$1 = '['` MUST NOT error!
    {
      std::vector<Value> params{Value::MakeText("[")};
      ExecContext ctx;
      ctx.config.params = &params;
      rx_exec.SetContext(&ctx);

      DataChunk all_null = make_chunk({
          {1, true, std::nullopt},
          {2, false, std::nullopt},
      });
      Vector out(LogicalType{TypeId::BOOLEAN}, 4);
      ASSERT_TRUE(rx_exec.EvaluateExpression(all_null, &out).ok());
      EXPECT_TRUE(out.IsNull(0));
      EXPECT_TRUE(out.IsNull(1));

      // Non-NULL subject with invalid `$1 = '['` MUST return `2201B` without
      // poisoning the executor cache.
      DataChunk live = make_chunk({{1, true, "alpha"}});
      Status err = rx_exec.EvaluateExpression(live, &out);
      EXPECT_FALSE(err.ok());
      EXPECT_EQ(err.sql_state(), SqlState::INVALID_REGULAR_EXPRESSION);
    }

    // 2b. Rebind `$1` from `^alpha` to `beta$` on the SAME `ExpressionExecutor`
    //     and verify cache updates seamlessly across executions!
    {
      DataChunk chunk = make_chunk({
          {1, true, "alpha_one"},
          {2, true, "two_beta"},
          {3, true, std::nullopt},
      });
      Vector out(LogicalType{TypeId::BOOLEAN}, 4);

      std::vector<Value> p1{Value::MakeText("^alpha")};
      ExecContext ctx1;
      ctx1.config.params = &p1;
      rx_exec.SetContext(&ctx1);
      ASSERT_TRUE(rx_exec.EvaluateExpression(chunk, &out).ok());
      EXPECT_TRUE(out.GetBool(0));
      EXPECT_FALSE(out.GetBool(1));
      EXPECT_TRUE(out.IsNull(2));

      std::vector<Value> p2{Value::MakeText("beta$")};
      ExecContext ctx2;
      ctx2.config.params = &p2;
      rx_exec.SetContext(&ctx2);
      ASSERT_TRUE(rx_exec.EvaluateExpression(chunk, &out).ok());
      EXPECT_FALSE(out.GetBool(0));
      EXPECT_TRUE(out.GetBool(1));
      EXPECT_TRUE(out.IsNull(2));

      // Same dynamic `$1` cache check for `ILIKE`.
      std::vector<Value> lp1{Value::MakeText("%ALPHA%")};
      ctx1.config.params = &lp1;
      like_exec.SetContext(&ctx1);
      ASSERT_TRUE(like_exec.EvaluateExpression(chunk, &out).ok());
      EXPECT_TRUE(out.GetBool(0));
      EXPECT_FALSE(out.GetBool(1));
      EXPECT_TRUE(out.IsNull(2));

      std::vector<Value> lp2{Value::MakeText("%BETA")};
      ctx2.config.params = &lp2;
      like_exec.SetContext(&ctx2);
      ASSERT_TRUE(like_exec.EvaluateExpression(chunk, &out).ok());
      EXPECT_FALSE(out.GetBool(0));
      EXPECT_TRUE(out.GetBool(1));
      EXPECT_TRUE(out.IsNull(2));
    }
  }

  // 3. Precondition checks (`Select` requires 1 expr, `EvaluateExpression`
  //    bounds-checks `expr_idx`, null child in `PhysicalExpr` returns error).
  {
    ExpressionExecutor empty_exec;
    DataChunk chunk = make_chunk({{1, true, "a"}});
    SelectionVector sel;
    auto sel_res = empty_exec.Select(chunk, &sel);
    EXPECT_FALSE(sel_res.ok());
    EXPECT_EQ(sel_res.status().sql_state(), SqlState::INTERNAL_ERROR);

    Vector out(LogicalType{TypeId::INT4}, 4);
    Status oob = empty_exec.EvaluateExpression(0, chunk, &out);
    EXPECT_FALSE(oob.ok());
    EXPECT_EQ(oob.sql_state(), SqlState::INTERNAL_ERROR);

    PhysicalUnaryExpr broken_unary(UnaryOp::MINUS, LogicalType{TypeId::INT4},
                                   nullptr);
    ExpressionExecutor broken_exec(broken_unary);
    Status bad_st = broken_exec.EvaluateExpression(chunk, &out);
    EXPECT_FALSE(bad_st.ok());
    EXPECT_EQ(bad_st.sql_state(), SqlState::INTERNAL_ERROR);
  }
}

TEST(ExprStateEngineTest,
     ParallelWorkersIsolatedStatefulExecutorsAndNoPinning) {
  const std::vector<LogicalType> schema = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::TEXT},
  };

  // Build a combined `LIKE` + `RE2` predicate:
  //   `(c1 LIKE 'user_%') AND (c1 ~* '^[a-z]+_[0-9]+$')`
  auto make_pred = [&]() -> std::unique_ptr<PhysicalExpr> {
    auto p1 = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::LIKE, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::TEXT},
                                                "s"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeText("user_%")));
    auto p2 = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::REGEX_IMATCH, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::TEXT},
                                                "s"),
        std::make_unique<PhysicalConstantExpr>(
            Value::MakeText("^[a-z]+_[0-9]+$")));
    std::vector<std::unique_ptr<PhysicalExpr>> args;
    args.push_back(std::move(p1));
    args.push_back(std::move(p2));
    return std::make_unique<PhysicalBoolExpr>(BoolOp::AND, std::move(args));
  };

  auto make_proj_exprs = [&]() -> std::vector<std::unique_ptr<PhysicalExpr>> {
    std::vector<std::unique_ptr<PhysicalExpr>> exprs;
    exprs.push_back(std::make_unique<PhysicalColumnRefExpr>(
        0, LogicalType{TypeId::INT4}, "k"));
    exprs.push_back(std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::REGEX_MATCH, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::TEXT},
                                                "s"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeText("_[02468]$"))));
    return exprs;
  };

  const std::vector<LogicalType> proj_types = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::BOOLEAN},
  };

  PhysicalFilter master_filter(make_pred(), schema, nullptr);
  PhysicalProjection master_proj(make_proj_exprs(), proj_types, nullptr);

  auto make_input_chunk = [&](int batch_id) -> DataChunk {
    DataChunk chunk;
    chunk.Initialize(schema, 64);
    for (int i = 0; i < 64; ++i) {
      const int id = batch_id * 64 + i;
      chunk.data(0).SetInt4(static_cast<size_t>(i), id);
      if (i % 7 == 0) {
        chunk.data(1).SetNull(static_cast<size_t>(i));
      } else if (i % 3 == 0) {
        chunk.data(1).SetText(static_cast<size_t>(i),
                              "user_" + std::to_string(id));
      } else if (i % 3 == 1) {
        chunk.data(1).SetText(static_cast<size_t>(i),
                              "user_bad_" + std::to_string(id));
      } else {
        chunk.data(1).SetText(static_cast<size_t>(i),
                              "other_" + std::to_string(id));
      }
    }
    chunk.SetCardinality(64);
    return chunk;
  };

  // Compute sequential golden counts across 12 batches.
  size_t expected_filtered_rows = 0;
  size_t expected_even_regex_rows = 0;
  {
    DataChunk filt_out;
    filt_out.Initialize(schema, 64);
    DataChunk proj_out;
    proj_out.Initialize(proj_types, 64);

    for (int b = 0; b < 12; ++b) {
      DataChunk in = make_input_chunk(b);
      auto fres = master_filter.Execute(in, &filt_out);
      ASSERT_TRUE(fres.ok());
      expected_filtered_rows += filt_out.size();
      if (filt_out.size() > 0) {
        auto pres = master_proj.Execute(filt_out, &proj_out);
        ASSERT_TRUE(pres.ok());
        for (size_t r = 0; r < proj_out.size(); ++r) {
          if (!proj_out.data(1).IsNull(r) && proj_out.data(1).GetBool(r)) {
            ++expected_even_regex_rows;
          }
        }
      }
    }
  }
  ASSERT_GT(expected_filtered_rows, 0u);
  ASSERT_GT(expected_even_regex_rows, 0u);

  // 1. Run 4 worker clones concurrently; each worker owns independent
  //    `ExpressionExecutor` + `ExpressionState` pattern caches and processes
  //    all 12 chunks with zero shared mutable state.
  constexpr int kNumWorkers = 4;
  std::vector<std::thread> threads;
  std::vector<size_t> worker_filtered(kNumWorkers, 0);
  std::vector<size_t> worker_even(kNumWorkers, 0);
  std::atomic<bool> any_error{false};

  for (int w = 0; w < kNumWorkers; ++w) {
    threads.emplace_back([&, w]() {
      auto wf = master_filter.CloneForWorker();
      auto wp = master_proj.CloneForWorker();
      DataChunk filt_out;
      filt_out.Initialize(schema, 64);
      DataChunk proj_out;
      proj_out.Initialize(proj_types, 64);

      for (int b = 0; b < 12; ++b) {
        DataChunk in = make_input_chunk(b);
        auto fres = wf->Execute(in, &filt_out);
        if (!fres.ok()) {
          any_error.store(true);
          return;
        }
        worker_filtered[w] += filt_out.size();
        if (filt_out.size() > 0) {
          auto pres = wp->Execute(filt_out, &proj_out);
          if (!pres.ok()) {
            any_error.store(true);
            return;
          }
          for (size_t r = 0; r < proj_out.size(); ++r) {
            if (!proj_out.data(1).IsNull(r) && proj_out.data(1).GetBool(r)) {
              ++worker_even[w];
            }
          }
        }
      }
    });
  }
  for (auto& t : threads) {
    t.join();
  }

  ASSERT_FALSE(any_error.load());
  for (int w = 0; w < kNumWorkers; ++w) {
    EXPECT_EQ(worker_filtered[w], expected_filtered_rows);
    EXPECT_EQ(worker_even[w], expected_even_regex_rows);
  }

  // 2. Verify zero cross-chunk upstream buffer pinning on blocking sinks
  //    (`SortSink` and `TopNSink`) whose `ORDER BY` keys are `COLUMN_REF`s.
  {
    DataChunk src = make_input_chunk(0);
    ASSERT_FALSE(src.data(0).HasSharedBuffer());
    ASSERT_FALSE(src.data(1).HasSharedBuffer());

    auto sort_state = std::make_shared<SortState>(nullptr, nullptr, nullptr);
    std::vector<PhysicalOrderByItem> sort_ob;
    sort_ob.push_back(
        PhysicalOrderByItem{std::make_unique<PhysicalColumnRefExpr>(
                                1, LogicalType{TypeId::TEXT}, "s"),
                            /*is_desc=*/false, /*nulls_first=*/false});
    SortSink sort_sink(sort_state, std::move(sort_ob), schema, nullptr);

    ASSERT_TRUE(sort_sink.Consume(src).ok());
    EXPECT_FALSE(src.data(0).HasSharedBuffer());
    EXPECT_FALSE(src.data(1).HasSharedBuffer());

    auto topn_state =
        std::make_shared<TopNState>(10, 0, nullptr, nullptr, nullptr);
    std::vector<PhysicalOrderByItem> topn_ob;
    topn_ob.push_back(
        PhysicalOrderByItem{std::make_unique<PhysicalColumnRefExpr>(
                                0, LogicalType{TypeId::INT4}, "k"),
                            /*is_desc=*/true, /*nulls_first=*/false});
    TopNSink topn_sink(topn_state, std::move(topn_ob), schema, nullptr);

    ASSERT_TRUE(topn_sink.Consume(src).ok());
    EXPECT_FALSE(src.data(0).HasSharedBuffer());
    EXPECT_FALSE(src.data(1).HasSharedBuffer());
  }
}

// =============================================================================
// Task 3 (E3): ExpressionExecutor Multi-Output DAG CSE & Operator Wiring
// =============================================================================

// Instrumented pure (`IMMUTABLE`) and `VOLATILE` scalar functions used to count
// exact per-chunk kernel invocations across DAG CSE tests.
std::atomic<uint64_t> g_pure_f_calls{0};
std::atomic<uint64_t> g_pure_g_calls{0};
std::atomic<uint64_t> g_volatile_calls{0};

Status EvalPureF(const LogicalType& /*return_type*/,
                 const std::vector<Vector>& arg_vecs, bool all_const,
                 size_t count, Vector* out, const FunctionContext* /*ctx*/) {
  g_pure_f_calls.fetch_add(1, std::memory_order_relaxed);
  if (all_const) {
    if (arg_vecs[0].IsNull(0)) {
      out->SetConstant(Value::Null(TypeId::INT8));
    } else {
      out->SetConstant(Value::MakeInt8(arg_vecs[0].GetInt8(0) * 3 + 7));
    }
    return Status::Ok();
  }
  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    if (arg_vecs[0].IsNull(i)) {
      out->SetNull(i);
    } else {
      out->SetInt8(i, arg_vecs[0].GetInt8(i) * 3 + 7);
    }
  }
  return Status::Ok();
}

Status EvalPureG(const LogicalType& /*return_type*/,
                 const std::vector<Vector>& arg_vecs, bool all_const,
                 size_t count, Vector* out, const FunctionContext* /*ctx*/) {
  g_pure_g_calls.fetch_add(1, std::memory_order_relaxed);
  if (all_const) {
    if (arg_vecs[0].IsNull(0)) {
      out->SetConstant(Value::Null(TypeId::INT8));
    } else {
      out->SetConstant(Value::MakeInt8(arg_vecs[0].GetInt8(0) * 5 - 1));
    }
    return Status::Ok();
  }
  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    if (arg_vecs[0].IsNull(i)) {
      out->SetNull(i);
    } else {
      out->SetInt8(i, arg_vecs[0].GetInt8(i) * 5 - 1);
    }
  }
  return Status::Ok();
}

Status EvalVolatileV(const LogicalType& /*return_type*/,
                     const std::vector<Vector>& arg_vecs, bool /*all_const*/,
                     size_t count, Vector* out,
                     const FunctionContext* /*ctx*/) {
  const uint64_t call_id =
      g_volatile_calls.fetch_add(1, std::memory_order_relaxed) + 1;
  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    if (arg_vecs[0].IsNull(i)) {
      out->SetNull(i);
    } else {
      out->SetInt8(
          i, arg_vecs[0].GetInt8(i) + static_cast<int64_t>(call_id * 100));
    }
  }
  return Status::Ok();
}

const ScalarFunction kTestPureF{
    .name = "test_pure_f",
    .explain_name = "TEST_PURE_F",
    .aliases = {},
    .min_args = 1,
    .max_args = 1,
    .volatility = FunctionVolatility::IMMUTABLE,
    .eval = &EvalPureF,
    .is_internal = false,
    .is_strict = true,
};

const ScalarFunction kTestPureG{
    .name = "test_pure_g",
    .explain_name = "TEST_PURE_G",
    .aliases = {},
    .min_args = 1,
    .max_args = 1,
    .volatility = FunctionVolatility::IMMUTABLE,
    .eval = &EvalPureG,
    .is_internal = false,
    .is_strict = true,
};

const ScalarFunction kTestVolatileV{
    .name = "test_volatile_v",
    .explain_name = "TEST_VOLATILE_V",
    .aliases = {},
    .min_args = 1,
    .max_args = 1,
    .volatility = FunctionVolatility::VOLATILE,
    .eval = &EvalVolatileV,
    .is_internal = false,
    .is_strict = false,
};

std::unique_ptr<PhysicalExpr> MakeColI8(size_t idx) {
  return std::make_unique<PhysicalColumnRefExpr>(idx,
                                                 LogicalType{TypeId::INT8});
}

std::unique_ptr<PhysicalExpr> MakeConstI8(int64_t v) {
  return std::make_unique<PhysicalConstantExpr>(Value::MakeInt8(v));
}

std::unique_ptr<PhysicalExpr> MakeBinI8(BinaryOp op,
                                        std::unique_ptr<PhysicalExpr> l,
                                        std::unique_ptr<PhysicalExpr> r) {
  return std::make_unique<PhysicalBinaryExpr>(op, LogicalType{TypeId::INT8},
                                              std::move(l), std::move(r));
}

std::unique_ptr<PhysicalExpr> MakeUnaryFunc(const ScalarFunction* fn,
                                            std::unique_ptr<PhysicalExpr> arg) {
  std::vector<std::unique_ptr<PhysicalExpr>> args;
  args.push_back(std::move(arg));
  return std::make_unique<PhysicalScalarFuncExpr>(fn, LogicalType{TypeId::INT8},
                                                  std::move(args));
}

TEST(ExpressionExecutorTest, MultiOutputCseQ01NumericAndInstrumentedCallCount) {
  // 1. Q01-style multi-output NUMERIC expressions sharing `a * (1 - b)`:
  //    Expr0 = a * (1 - CAST(b AS NUMERIC(12, 2)))
  //    Expr1 = a * (1 - CAST(b AS NUMERIC(12, 2))) * (1 + CAST(c AS NUMERIC(12, 2)))
  const LogicalType num12_2 = LogicalType::Numeric(12, 2);
  const LogicalType num4_2 = LogicalType::Numeric(4, 2);
  const LogicalType num24_4 = LogicalType::Numeric(24, 4);
  const LogicalType num36_6 = LogicalType::Numeric(36, 6);

  auto make_disc_price = [&]() -> std::unique_ptr<PhysicalExpr> {
    auto cast_b = std::make_unique<PhysicalCastExpr>(
        std::make_unique<PhysicalColumnRefExpr>(1, num4_2), num12_2);
    auto one_minus_b = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::SUB, num12_2,
        std::make_unique<PhysicalConstantExpr>(
            Value::MakeNumeric(Int128{100}, 12, 2)),
        std::move(cast_b));
    return std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::MUL, num24_4,
        std::make_unique<PhysicalColumnRefExpr>(0, num12_2),
        std::move(one_minus_b));
  };

  auto expr0 = make_disc_price();
  auto cast_c = std::make_unique<PhysicalCastExpr>(
      std::make_unique<PhysicalColumnRefExpr>(2, num4_2), num12_2);
  auto one_plus_c = std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::ADD, num12_2,
      std::make_unique<PhysicalConstantExpr>(
          Value::MakeNumeric(Int128{100}, 12, 2)),
      std::move(cast_c));
  auto expr1 = std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::MUL, num36_6, make_disc_price(), std::move(one_plus_c));

  ExpressionExecutor exec;
  exec.AddExpression(*expr0);
  exec.AddExpression(*expr1);

  DataChunk input;
  input.Initialize(std::vector<LogicalType>{num12_2, num4_2, num4_2}, 4);
  // Row 0: 100.00, 0.05, 0.08 -> disc = 95.0000, charge = 102.600000
  // Row 1: 250.50, 0.10, 0.04 -> disc = 225.4500, charge = 234.468000
  // Row 2: NULL,   0.05, 0.02 -> NULL, NULL
  input.data(0).SetNumeric(0, Int128{10000});
  input.data(1).SetNumeric(0, Int128{5});
  input.data(2).SetNumeric(0, Int128{8});
  input.data(0).SetNumeric(1, Int128{25050});
  input.data(1).SetNumeric(1, Int128{10});
  input.data(2).SetNumeric(1, Int128{4});
  input.data(0).SetNull(2);
  input.data(1).SetNumeric(2, Int128{5});
  input.data(2).SetNumeric(2, Int128{2});
  input.SetCardinality(3);

  DataChunk result;
  result.Initialize(std::vector<LogicalType>{num24_4, num36_6}, 4);
  ASSERT_TRUE(exec.Evaluate(input, &result).ok());
  EXPECT_EQ(exec.cse_slot_count(), 1u);
  ASSERT_EQ(result.size(), 3u);
  EXPECT_EQ(result.data(0).GetNumeric(0), Int128{950000});
  EXPECT_EQ(result.data(1).GetNumeric(0), Int128{102600000});
  EXPECT_EQ(result.data(0).GetNumeric(1), Int128{2254500});
  EXPECT_EQ(result.data(1).GetNumeric(1), Int128{234468000});
  EXPECT_TRUE(result.data(0).IsNull(2));
  EXPECT_TRUE(result.data(1).IsNull(2));

  // Second chunk with different values verifies epoch advances cleanly.
  input.data(0).SetNumeric(0, Int128{20000});
  input.data(1).SetNumeric(0, Int128{25});
  input.data(2).SetNumeric(0, Int128{10});
  input.SetCardinality(1);
  ASSERT_TRUE(exec.Evaluate(input, &result).ok());
  ASSERT_EQ(result.size(), 1u);
  EXPECT_EQ(result.data(0).GetNumeric(0), Int128{1500000});
  EXPECT_EQ(result.data(1).GetNumeric(0), Int128{165000000});

  // 2. Instrumented pure `ScalarFunction` shared across two outputs:
  //    `f(x) + 1` and `f(x) * 2` must invoke `f` ONCE per chunk, not twice!
  g_pure_f_calls.store(0, std::memory_order_relaxed);
  auto f_plus_1 = MakeBinI8(
      BinaryOp::ADD, MakeUnaryFunc(&kTestPureF, MakeColI8(0)), MakeConstI8(1));
  auto f_times_2 = MakeBinI8(
      BinaryOp::MUL, MakeUnaryFunc(&kTestPureF, MakeColI8(0)), MakeConstI8(2));

  ExpressionExecutor f_exec;
  f_exec.AddExpression(*f_plus_1);
  f_exec.AddExpression(*f_times_2);

  DataChunk i_chunk;
  i_chunk.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8}}, 4);
  i_chunk.data(0).SetInt8(0, 10);
  i_chunk.data(0).SetInt8(1, -4);
  i_chunk.data(0).SetNull(2);
  i_chunk.SetCardinality(3);

  DataChunk f_res;
  f_res.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8},
                                            LogicalType{TypeId::INT8}},
                   4);
  ASSERT_TRUE(f_exec.Evaluate(i_chunk, &f_res).ok());
  EXPECT_EQ(f_exec.cse_slot_count(), 1u);
  EXPECT_EQ(g_pure_f_calls.load(std::memory_order_relaxed), 1u);
  // f(10) = 37 -> (38, 74); f(-4) = -5 -> (-4, -10)
  EXPECT_EQ(f_res.data(0).GetInt8(0), 38);
  EXPECT_EQ(f_res.data(1).GetInt8(0), 74);
  EXPECT_EQ(f_res.data(0).GetInt8(1), -4);
  EXPECT_EQ(f_res.data(1).GetInt8(1), -10);
  EXPECT_TRUE(f_res.data(0).IsNull(2));
  EXPECT_TRUE(f_res.data(1).IsNull(2));
}

TEST(ExpressionExecutorTest, NestedCseAndIntraExpressionCse) {
  // 1. Nested CSE ladder:
  //    Expr0 = f(x)
  //    Expr1 = f(x) + 1
  //    Expr2 = g(f(x) + 1)
  //    Expr3 = g(f(x) + 1) + 3
  //    BOTH `f(x)` AND `g(f(x) + 1)` (plus `f(x) + 1`) must evaluate ONCE!
  g_pure_f_calls.store(0, std::memory_order_relaxed);
  g_pure_g_calls.store(0, std::memory_order_relaxed);

  auto e0 = MakeUnaryFunc(&kTestPureF, MakeColI8(0));
  auto e1 = MakeBinI8(BinaryOp::ADD, MakeUnaryFunc(&kTestPureF, MakeColI8(0)),
                      MakeConstI8(1));
  auto e2 = MakeUnaryFunc(
      &kTestPureG,
      MakeBinI8(BinaryOp::ADD, MakeUnaryFunc(&kTestPureF, MakeColI8(0)),
                MakeConstI8(1)));
  auto e3 = MakeBinI8(
      BinaryOp::ADD,
      MakeUnaryFunc(
          &kTestPureG,
          MakeBinI8(BinaryOp::ADD, MakeUnaryFunc(&kTestPureF, MakeColI8(0)),
                    MakeConstI8(1))),
      MakeConstI8(3));

  ExpressionExecutor exec;
  exec.AddExpression(*e0);
  exec.AddExpression(*e1);
  exec.AddExpression(*e2);
  exec.AddExpression(*e3);

  DataChunk chunk;
  chunk.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8}}, 4);
  chunk.data(0).SetInt8(0, 2);
  chunk.data(0).SetInt8(1, 5);
  chunk.SetCardinality(2);

  DataChunk out;
  out.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8},
                                          LogicalType{TypeId::INT8},
                                          LogicalType{TypeId::INT8},
                                          LogicalType{TypeId::INT8}},
                 4);
  ASSERT_TRUE(exec.Evaluate(chunk, &out).ok());
  EXPECT_EQ(exec.cse_slot_count(), 3u);
  EXPECT_EQ(g_pure_f_calls.load(std::memory_order_relaxed), 1u);
  EXPECT_EQ(g_pure_g_calls.load(std::memory_order_relaxed), 1u);
  // x = 2: f = 13, f+1 = 14, g(14) = 69, g(14)+3 = 72
  EXPECT_EQ(out.data(0).GetInt8(0), 13);
  EXPECT_EQ(out.data(1).GetInt8(0), 14);
  EXPECT_EQ(out.data(2).GetInt8(0), 69);
  EXPECT_EQ(out.data(3).GetInt8(0), 72);
  // x = 5: f = 22, f+1 = 23, g(23) = 114, g(23)+3 = 117
  EXPECT_EQ(out.data(0).GetInt8(1), 22);
  EXPECT_EQ(out.data(1).GetInt8(1), 23);
  EXPECT_EQ(out.data(2).GetInt8(1), 114);
  EXPECT_EQ(out.data(3).GetInt8(1), 117);

  // 2. Intra-expression nested CSE: `(f(x) + f(x)) * (f(x) + f(x))` ->
  //    `f(x)` evaluated ONCE and `f(x) + f(x)` evaluated ONCE (2 CSE slots).
  g_pure_f_calls.store(0, std::memory_order_relaxed);
  auto make_f_plus_f = [&]() {
    return MakeBinI8(BinaryOp::ADD, MakeUnaryFunc(&kTestPureF, MakeColI8(0)),
                     MakeUnaryFunc(&kTestPureF, MakeColI8(0)));
  };
  auto intra = MakeBinI8(BinaryOp::MUL, make_f_plus_f(), make_f_plus_f());
  ExpressionExecutor intra_exec(*intra);
  Vector intra_out(LogicalType{TypeId::INT8}, 4);
  ASSERT_TRUE(intra_exec.EvaluateExpression(chunk, &intra_out).ok());
  EXPECT_EQ(intra_exec.cse_slot_count(), 2u);
  EXPECT_EQ(g_pure_f_calls.load(std::memory_order_relaxed), 1u);
  // x = 2: f = 13 -> (26 * 26) = 676; x = 5: f = 22 -> (44 * 44) = 1936
  EXPECT_EQ(intra_out.GetInt8(0), 676);
  EXPECT_EQ(intra_out.GetInt8(1), 1936);

  // 3. `Select()` with intra-expression CSE: `f(x) + 1 > f(x)`.
  g_pure_f_calls.store(0, std::memory_order_relaxed);
  auto sel_pred = std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
      MakeBinI8(BinaryOp::ADD, MakeUnaryFunc(&kTestPureF, MakeColI8(0)),
                MakeConstI8(1)),
      MakeUnaryFunc(&kTestPureF, MakeColI8(0)));
  ExpressionExecutor sel_exec(*sel_pred);
  SelectionVector sel;
  auto sel_res = sel_exec.Select(chunk, &sel);
  ASSERT_TRUE(sel_res.ok());
  EXPECT_EQ(sel_res.value(), 2u);
  EXPECT_EQ(sel_exec.cse_slot_count(), 1u);
  EXPECT_EQ(g_pure_f_calls.load(std::memory_order_relaxed), 1u);
}

TEST(ExpressionExecutorTest,
     IncrementalAddExpressionOutOfOrderEvalAndBatchScope) {
  g_pure_f_calls.store(0, std::memory_order_relaxed);

  auto e0 = MakeBinI8(BinaryOp::ADD, MakeUnaryFunc(&kTestPureF, MakeColI8(0)),
                      MakeConstI8(1));
  auto e1 = MakeBinI8(BinaryOp::ADD, MakeUnaryFunc(&kTestPureF, MakeColI8(0)),
                      MakeConstI8(2));
  auto e2 = MakeBinI8(
      BinaryOp::ADD,
      MakeBinI8(BinaryOp::ADD, MakeUnaryFunc(&kTestPureF, MakeColI8(0)),
                MakeConstI8(1)),
      MakeConstI8(10));

  ExpressionExecutor exec;
  exec.AddExpression(*e0);
  exec.AddExpression(*e1);

  DataChunk chunk;
  chunk.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8}}, 4);
  chunk.data(0).SetInt8(0, 4);  // f(4) = 19
  chunk.SetCardinality(1);

  // Out-of-order single evaluation of index 1 lazily populates the CSE slot.
  Vector out1(LogicalType{TypeId::INT8}, 4);
  ASSERT_TRUE(exec.EvaluateExpression(1, chunk, &out1).ok());
  EXPECT_EQ(exec.cse_slot_count(), 1u);
  EXPECT_EQ(g_pure_f_calls.load(std::memory_order_relaxed), 1u);
  EXPECT_EQ(out1.GetInt8(0), 21);

  // Explicit `BeginBatch()` with move-construct / move-assign sharing epoch
  // across reverse-order `EvaluateExpression(1)` then `EvaluateExpression(0)`.
  g_pure_f_calls.store(0, std::memory_order_relaxed);
  {
    auto scope1 = exec.BeginBatch();
    ExpressionExecutor::BatchScope scope2 = std::move(scope1);
    ExpressionExecutor::BatchScope scope3;
    scope3 = std::move(scope2);

    Vector out_b(LogicalType{TypeId::INT8}, 4);
    Vector out_a(LogicalType{TypeId::INT8}, 4);
    ASSERT_TRUE(exec.EvaluateExpression(1, chunk, &out_b).ok());
    ASSERT_TRUE(exec.EvaluateExpression(0, chunk, &out_a).ok());
    EXPECT_EQ(g_pure_f_calls.load(std::memory_order_relaxed), 1u);
    EXPECT_EQ(out_b.GetInt8(0), 21);
    EXPECT_EQ(out_a.GetInt8(0), 20);

    // Passing a different `DataChunk` inside the same `BatchScope` returns
    // `INTERNAL_ERROR`.
    DataChunk other_chunk;
    other_chunk.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8}},
                           4);
    other_chunk.data(0).SetInt8(0, 9);
    other_chunk.SetCardinality(1);
    Status mismatch = exec.EvaluateExpression(0, other_chunk, &out_a);
    EXPECT_FALSE(mismatch.ok());
    EXPECT_EQ(mismatch.sql_state(), SqlState::INTERNAL_ERROR);
  }

  // Incremental `AddExpression()` after an earlier CSE build pruned duplicate
  // subtrees must cleanly reset and rebuild all CSEs (`f(x)` + `f(x)+1`).
  g_pure_f_calls.store(0, std::memory_order_relaxed);
  exec.AddExpression(*e2);

  DataChunk out_all;
  out_all.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8},
                                              LogicalType{TypeId::INT8},
                                              LogicalType{TypeId::INT8}},
                     4);
  ASSERT_TRUE(exec.Evaluate(chunk, &out_all).ok());
  EXPECT_EQ(exec.cse_slot_count(), 2u);
  EXPECT_EQ(g_pure_f_calls.load(std::memory_order_relaxed), 1u);
  EXPECT_EQ(out_all.data(0).GetInt8(0), 20);
  EXPECT_EQ(out_all.data(1).GetInt8(0), 21);
  EXPECT_EQ(out_all.data(2).GetInt8(0), 30);

  exec.ClearExpressions();
  EXPECT_EQ(exec.cse_slot_count(), 0u);
  EXPECT_EQ(exec.expression_count(), 0u);
}

TEST(ExpressionExecutorTest, VolatileNeverDeduplicatedAndHardBarriersSafe) {
  DataChunk chunk;
  chunk.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8},
                                            LogicalType{TypeId::INT8}},
                   4);
  // Row 0: x = 0, a = 42  (1 / x would fault if hoisted!)
  // Row 1: x = 2, a = NULL
  chunk.data(0).SetInt8(0, 0);
  chunk.data(1).SetInt8(0, 42);
  chunk.data(0).SetInt8(1, 2);
  chunk.data(1).SetNull(1);
  chunk.SetCardinality(2);

  // 1. `VOLATILE` scalar function is NEVER deduplicated across outputs or
  //    within a single expression.
  {
    g_volatile_calls.store(0, std::memory_order_relaxed);
    auto v0 =
        MakeBinI8(BinaryOp::ADD, MakeUnaryFunc(&kTestVolatileV, MakeColI8(0)),
                  MakeConstI8(1));
    auto v1 =
        MakeBinI8(BinaryOp::ADD, MakeUnaryFunc(&kTestVolatileV, MakeColI8(0)),
                  MakeConstI8(2));
    ExpressionExecutor exec;
    exec.AddExpression(*v0);
    exec.AddExpression(*v1);

    DataChunk out;
    out.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8},
                                            LogicalType{TypeId::INT8}},
                   4);
    ASSERT_TRUE(exec.Evaluate(chunk, &out).ok());
    EXPECT_EQ(exec.cse_slot_count(), 0u);
    EXPECT_EQ(g_volatile_calls.load(std::memory_order_relaxed), 2u);
    // Call 1 adds 100 (+1 = 101); Call 2 adds 200 (+2 = 202) -> distinct!
    EXPECT_EQ(out.data(0).GetInt8(0), 101);
    EXPECT_EQ(out.data(1).GetInt8(0), 202);
  }

  // 2. Hard barrier `CASE WHEN x <> 0 THEN 10 / x ELSE 0 END` repeated twice
  //    must NEVER hoist or fault on `x = 0`.
  {
    auto make_safe_case = [&]() -> std::unique_ptr<PhysicalExpr> {
      std::vector<PhysicalCaseWhen> whens;
      whens.push_back(PhysicalCaseWhen{
          std::make_unique<PhysicalBinaryExpr>(BinaryOp::NEQ,
                                               LogicalType{TypeId::BOOLEAN},
                                               MakeColI8(0), MakeConstI8(0)),
          MakeBinI8(BinaryOp::DIV, MakeConstI8(10), MakeColI8(0))});
      return std::make_unique<PhysicalCaseExpr>(
          LogicalType{TypeId::INT8}, std::move(whens), MakeConstI8(0));
    };
    auto c0 = make_safe_case();
    auto c1 = make_safe_case();
    ExpressionExecutor exec;
    exec.AddExpression(*c0);
    exec.AddExpression(*c1);

    DataChunk out;
    out.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8},
                                            LogicalType{TypeId::INT8}},
                   4);
    ASSERT_TRUE(exec.Evaluate(chunk, &out).ok());
    EXPECT_EQ(exec.cse_slot_count(), 0u);
    EXPECT_EQ(out.data(0).GetInt8(0), 0);
    EXPECT_EQ(out.data(0).GetInt8(1), 5);
    EXPECT_EQ(out.data(1).GetInt8(0), 0);
    EXPECT_EQ(out.data(1).GetInt8(1), 5);
  }

  // 3. Hard barrier `COALESCE(a, 10 / x)` repeated twice must NEVER hoist or
  //    fault on row 0 where `a = 42` and `x = 0`.
  {
    auto make_safe_coalesce = [&]() -> std::unique_ptr<PhysicalExpr> {
      std::vector<std::unique_ptr<PhysicalExpr>> args;
      args.push_back(MakeColI8(1));
      args.push_back(MakeBinI8(BinaryOp::DIV, MakeConstI8(10), MakeColI8(0)));
      return std::make_unique<PhysicalCoalesceExpr>(LogicalType{TypeId::INT8},
                                                    std::move(args));
    };
    auto co0 = make_safe_coalesce();
    auto co1 = make_safe_coalesce();
    ExpressionExecutor exec;
    exec.AddExpression(*co0);
    exec.AddExpression(*co1);

    DataChunk out;
    out.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8},
                                            LogicalType{TypeId::INT8}},
                   4);
    ASSERT_TRUE(exec.Evaluate(chunk, &out).ok());
    EXPECT_EQ(exec.cse_slot_count(), 0u);
    EXPECT_EQ(out.data(0).GetInt8(0), 42);
    EXPECT_EQ(out.data(0).GetInt8(1), 5);
    EXPECT_EQ(out.data(1).GetInt8(0), 42);
    EXPECT_EQ(out.data(1).GetInt8(1), 5);
  }

  // 4. Hard barrier `BOOL` (`x <> 0 AND (10 / x) > 0` and
  //    `x = 0 OR (10 / x) > 0`) must NEVER hoist or fault in `Evaluate()` or
  //    `Select()`.
  {
    auto make_safe_and = [&]() -> std::unique_ptr<PhysicalExpr> {
      std::vector<std::unique_ptr<PhysicalExpr>> args;
      args.push_back(std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::NEQ, LogicalType{TypeId::BOOLEAN}, MakeColI8(0),
          MakeConstI8(0)));
      args.push_back(std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
          MakeBinI8(BinaryOp::DIV, MakeConstI8(10), MakeColI8(0)),
          MakeConstI8(0)));
      return std::make_unique<PhysicalBoolExpr>(BoolOp::AND, std::move(args));
    };
    auto make_safe_or = [&]() -> std::unique_ptr<PhysicalExpr> {
      std::vector<std::unique_ptr<PhysicalExpr>> args;
      args.push_back(std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::EQ, LogicalType{TypeId::BOOLEAN}, MakeColI8(0),
          MakeConstI8(0)));
      args.push_back(std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
          MakeBinI8(BinaryOp::DIV, MakeConstI8(10), MakeColI8(0)),
          MakeConstI8(0)));
      return std::make_unique<PhysicalBoolExpr>(BoolOp::OR, std::move(args));
    };

    auto b_and = make_safe_and();
    auto b_or = make_safe_or();
    ExpressionExecutor eval_exec;
    eval_exec.AddExpression(*b_and);
    eval_exec.AddExpression(*b_or);

    DataChunk out;
    out.Initialize(std::vector<LogicalType>{LogicalType{TypeId::BOOLEAN},
                                            LogicalType{TypeId::BOOLEAN}},
                   4);
    ASSERT_TRUE(eval_exec.Evaluate(chunk, &out).ok());
    EXPECT_EQ(eval_exec.cse_slot_count(), 0u);
    EXPECT_FALSE(out.data(0).GetBool(0));
    EXPECT_TRUE(out.data(0).GetBool(1));
    EXPECT_TRUE(out.data(1).GetBool(0));
    EXPECT_TRUE(out.data(1).GetBool(1));

    ExpressionExecutor sel_exec(*b_and);
    SelectionVector sel;
    auto sel_res = sel_exec.Select(chunk, &sel);
    ASSERT_TRUE(sel_res.ok());
    EXPECT_EQ(sel_res.value(), 1u);
    EXPECT_EQ(sel.get_index(0), 1u);
  }
}

TEST(ExpressionExecutorTest, MultiOutputCowSafetyAndZeroUpstreamBufferPinning) {
  // 1. Multi-output `SELECT a + b, a + b` CoW safety (`DetachForWrite` &
  //    `Slice`) plus zero upstream buffer pinning.
  {
    auto e0 = MakeBinI8(BinaryOp::ADD, MakeColI8(0), MakeColI8(1));
    auto e1 = MakeBinI8(BinaryOp::ADD, MakeColI8(0), MakeColI8(1));
    ExpressionExecutor exec;
    exec.AddExpression(*e0);
    exec.AddExpression(*e1);

    DataChunk input;
    input.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8},
                                              LogicalType{TypeId::INT8}},
                     4);
    input.data(0).SetInt8(0, 10);
    input.data(1).SetInt8(0, 20);
    input.data(0).SetInt8(1, 30);
    input.data(1).SetInt8(1, 40);
    input.SetCardinality(2);

    DataChunk result;
    result.Initialize(std::vector<LogicalType>{LogicalType{TypeId::INT8},
                                               LogicalType{TypeId::INT8}},
                      4);
    ASSERT_TRUE(exec.Evaluate(input, &result).ok());
    EXPECT_EQ(exec.cse_slot_count(), 1u);
    EXPECT_FALSE(input.data(0).HasSharedBuffer());
    EXPECT_FALSE(input.data(1).HasSharedBuffer());
    EXPECT_EQ(result.data(0).GetInt8(0), 30);
    EXPECT_EQ(result.data(1).GetInt8(0), 30);

    // Mutate `result.data(0)` via `SetInt8` (triggers `DetachForWrite`) and
    // slice `result.data(1)`: neither may corrupt the other or the CSE slot.
    result.data(0).SetInt8(0, 999);
    EXPECT_EQ(result.data(0).GetInt8(0), 999);
    EXPECT_EQ(result.data(1).GetInt8(0), 30);

    SelectionVector rev_sel{{1, 0}};
    result.data(1).Slice(rev_sel, 2);
    EXPECT_EQ(result.data(1).GetInt8(0), 70);
    EXPECT_EQ(result.data(1).GetInt8(1), 30);

    // Next chunk evaluation reuses cleanly with exact fresh values.
    input.data(0).SetInt8(0, 1);
    input.data(1).SetInt8(0, 2);
    input.SetCardinality(1);
    ASSERT_TRUE(exec.Evaluate(input, &result).ok());
    EXPECT_FALSE(input.data(0).HasSharedBuffer());
    EXPECT_FALSE(input.data(1).HasSharedBuffer());
    EXPECT_EQ(result.data(0).GetInt8(0), 3);
    EXPECT_EQ(result.data(1).GetInt8(0), 3);
  }

  // 2. Zero-copy widening `CAST(d AS NUMERIC(12, 2))` cached in a `CseSlot`:
  //    `borrowed_from_input` MUST release the borrowed input buffer ref on
  //    `BatchScope` exit so `!input.data(0).HasSharedBuffer()` holds!
  {
    const LogicalType num4_2 = LogicalType::Numeric(4, 2);
    const LogicalType num12_2 = LogicalType::Numeric(12, 2);

    auto make_cast = [&]() {
      return std::make_unique<PhysicalCastExpr>(
          std::make_unique<PhysicalColumnRefExpr>(0, num4_2), num12_2);
    };
    auto e0 = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::SUB, num12_2,
        std::make_unique<PhysicalConstantExpr>(
            Value::MakeNumeric(Int128{100}, 12, 2)),
        make_cast());
    auto e1 = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::ADD, num12_2,
        std::make_unique<PhysicalConstantExpr>(
            Value::MakeNumeric(Int128{100}, 12, 2)),
        make_cast());

    ExpressionExecutor exec;
    exec.AddExpression(*e0);
    exec.AddExpression(*e1);

    DataChunk input;
    input.Initialize(std::vector<LogicalType>{num4_2}, 4);
    input.data(0).SetNumeric(0, Int128{5});
    input.data(0).SetNumeric(1, Int128{12});
    input.SetCardinality(2);
    ASSERT_FALSE(input.data(0).HasSharedBuffer());

    DataChunk result;
    result.Initialize(std::vector<LogicalType>{num12_2, num12_2}, 4);
    ASSERT_TRUE(exec.Evaluate(input, &result).ok());
    EXPECT_EQ(exec.cse_slot_count(), 1u);
    EXPECT_FALSE(input.data(0).HasSharedBuffer())
        << "Zero-copy widening CAST CSE slot pinned upstream input buffer!";
    EXPECT_EQ(result.data(0).GetNumeric(0), Int128{95});
    EXPECT_EQ(result.data(1).GetNumeric(0), Int128{105});
    EXPECT_EQ(result.data(0).GetNumeric(1), Int128{88});
    EXPECT_EQ(result.data(1).GetNumeric(1), Int128{112});
  }
}

TEST(ExpressionExecutorTest, HashAggAndStreamAggShareUnfilteredArgsWithFilter) {
  execution::EnsureConstEvalRegistered();
  const AggregateFunction* sum_fn =
      FunctionRegistry::Instance().LookupAggregate("sum");
  ASSERT_NE(sum_fn, nullptr);

  // Input schema: `(grp INT8, x INT8, d INT8)`
  // Aggregates:
  //   0: `SUM(f(x))`                                (unfiltered, shares `f(x)`)
  //   1: `SUM(f(x) + 1)`                            (unfiltered, shares `f(x)`)
  //   2: `SUM(100 / d) FILTER (WHERE d <> 0)`       (filtered, MUST NOT fault!)
  const std::vector<LogicalType> in_types = {LogicalType{TypeId::INT8},
                                             LogicalType{TypeId::INT8},
                                             LogicalType{TypeId::INT8}};
  const std::vector<LogicalType> out_types = {
      LogicalType{TypeId::INT8}, LogicalType{TypeId::INT8},
      LogicalType{TypeId::INT8}, LogicalType{TypeId::INT8}};

  auto make_aggs = [&]() -> std::vector<PhysicalAggSpec> {
    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = LogicalType{TypeId::INT8};
      s.args.push_back(MakeUnaryFunc(&kTestPureF, MakeColI8(1)));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = LogicalType{TypeId::INT8};
      s.args.push_back(MakeBinI8(BinaryOp::ADD,
                                 MakeUnaryFunc(&kTestPureF, MakeColI8(1)),
                                 MakeConstI8(1)));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = LogicalType{TypeId::INT8};
      s.args.push_back(
          MakeBinI8(BinaryOp::DIV, MakeConstI8(100), MakeColI8(2)));
      s.filter_expr = std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::NEQ, LogicalType{TypeId::BOOLEAN}, MakeColI8(2),
          MakeConstI8(0));
      aggs.push_back(std::move(s));
    }
    return aggs;
  };

  auto make_chunk = [&](int64_t grp,
                        const std::vector<std::pair<int64_t, int64_t>>& rows) {
    DataChunk c;
    c.Initialize(in_types, rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
      c.data(0).SetInt8(i, grp);
      c.data(1).SetInt8(i, rows[i].first);
      c.data(2).SetInt8(i, rows[i].second);
    }
    c.SetCardinality(rows.size());
    return c;
  };

  // Chunk 1 (grp=1): (x=1, d=0), (x=2, d=5) -> f={10,13}, sum_f=23, sum_f1=25, sum_filt=20
  // Chunk 2 (grp=2): (x=3, d=4), (x=4, d=0) -> f={16,19}, sum_f=35, sum_f1=37, sum_filt=25
  DataChunk c1 = make_chunk(1, {{1, 0}, {2, 5}});
  DataChunk c2 = make_chunk(2, {{3, 4}, {4, 0}});

  // 1. `HashAggSink` + `HashAggSource`
  {
    g_pure_f_calls.store(0, std::memory_order_relaxed);
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;

    auto state = std::make_shared<HashAggState>(&ctx);
    state->output_types = out_types;
    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(MakeColI8(0));

    HashAggSink sink(state, std::move(gb), make_aggs(), &ctx);
    ASSERT_TRUE(sink.Consume(c1).ok());
    EXPECT_EQ(g_pure_f_calls.load(std::memory_order_relaxed), 1u);
    EXPECT_FALSE(c1.data(0).HasSharedBuffer());
    EXPECT_FALSE(c1.data(1).HasSharedBuffer());
    EXPECT_FALSE(c1.data(2).HasSharedBuffer());

    ASSERT_TRUE(sink.Consume(c2).ok());
    EXPECT_EQ(g_pure_f_calls.load(std::memory_order_relaxed), 2u);
    EXPECT_FALSE(c2.data(0).HasSharedBuffer());
    EXPECT_FALSE(c2.data(1).HasSharedBuffer());
    EXPECT_FALSE(c2.data(2).HasSharedBuffer());

    ASSERT_TRUE(sink.Finalize().ok());
    HashAggSource src(state, out_types);
    DataChunk out;
    out.Initialize(out_types, 8);
    ASSERT_TRUE(src.GetData(&out).ok());
    ASSERT_EQ(out.size(), 2u);

    for (size_t r = 0; r < out.size(); ++r) {
      const int64_t g = out.data(0).GetInt8(r);
      if (g == 1) {
        EXPECT_EQ(out.data(1).GetInt8(r), 23);
        EXPECT_EQ(out.data(2).GetInt8(r), 25);
        EXPECT_EQ(out.data(3).GetInt8(r), 20);
      } else {
        EXPECT_EQ(g, 2);
        EXPECT_EQ(out.data(1).GetInt8(r), 35);
        EXPECT_EQ(out.data(2).GetInt8(r), 37);
        EXPECT_EQ(out.data(3).GetInt8(r), 25);
      }
    }
  }

  // 2. `PhysicalStreamAgg`
  {
    g_pure_f_calls.store(0, std::memory_order_relaxed);
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;

    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(MakeColI8(0));
    PhysicalStreamAgg stream_agg(std::move(gb), make_aggs(), out_types, &ctx);

    DataChunk out;
    out.Initialize(out_types, 8);
    auto r1 = stream_agg.Execute(c1, &out);
    ASSERT_TRUE(r1.ok()) << r1.status().message();
    EXPECT_EQ(g_pure_f_calls.load(std::memory_order_relaxed), 1u);
    EXPECT_FALSE(c1.data(0).HasSharedBuffer());
    EXPECT_FALSE(c1.data(1).HasSharedBuffer());
    EXPECT_FALSE(c1.data(2).HasSharedBuffer());

    auto r2 = stream_agg.Execute(c2, &out);
    ASSERT_TRUE(r2.ok()) << r2.status().message();
    EXPECT_EQ(g_pure_f_calls.load(std::memory_order_relaxed), 2u);
    EXPECT_FALSE(c2.data(0).HasSharedBuffer());
    EXPECT_FALSE(c2.data(1).HasSharedBuffer());
    EXPECT_FALSE(c2.data(2).HasSharedBuffer());
    // Group 1 emitted when Group 2 started:
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out.data(0).GetInt8(0), 1);
    EXPECT_EQ(out.data(1).GetInt8(0), 23);
    EXPECT_EQ(out.data(2).GetInt8(0), 25);
    EXPECT_EQ(out.data(3).GetInt8(0), 20);

    // Drain emits Group 2:
    auto r3 = stream_agg.Drain(&out);
    ASSERT_TRUE(r3.ok()) << r3.status().message();
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out.data(0).GetInt8(0), 2);
    EXPECT_EQ(out.data(1).GetInt8(0), 35);
    EXPECT_EQ(out.data(2).GetInt8(0), 37);
    EXPECT_EQ(out.data(3).GetInt8(0), 25);
  }
}

}  // namespace
}  // namespace rocksql
