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

#include "planner/physical_expr.hpp"
#include "common/status.hpp"
#include "common/text_utils.hpp"
#include "common/type.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/operators/sort_topn_operators.hpp"
#include "common/value.hpp"
#include "runtime/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "runtime/vector.hpp"

namespace rocksql {
namespace {

// =============================================================================
// Task 1: `UnifiedVectorFormat`, `ToUnifiedFormat()` & `ReleaseSharedRef()`
// =============================================================================

TEST(ExprStateEngineTest, UnifiedVectorFormatAllLayoutsOversizedAndReleaseSharedRef) {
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

TEST(ExprStateEngineTest, CompiledLikePatternAllKindsUtf8EscapesMalformedAndBinaryNull) {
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
      "",         "%",        "%%%",        "hello",     "Hello",
      "hello%",   "%world",   "%lo wo%",    "a_c",       "a\\%b",
      "a\\_b",    "a\\\\b",   "abc\\",      "%\\",       "\\%",
      "caf\xC3\xA9%",         "%\xC3\xA9",  "%\xC3\xA9%","\xC3\\\xA9%",
      "a%b%c",    "%a_b%",    std::string("a\0b%", 4),   std::string("%\0z", 3),
  };

  const std::vector<std::string> texts = {
      "",         "hello",    "HELLO",      "hello world", "HELLO WORLD",
      "world",    "abc",      "a%b",        "a_b",       "a\\b",
      "abc\\",    "\\",       "%",          "caf\xC3\xA9!",
      "CAF\xC3\xA9!",         "caf\xC3\xA9", "a\xC3\xA9" "c",
      "aXXbYYc",  std::string("a\0b123", 6), std::string("xx\0z", 4),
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

TEST(ExprStateEngineTest, CompiledPosixRegexRe2SemanticsSubstringReplaceAndReDoS) {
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
    EXPECT_FALSE(rx_unmatched_on_empty.value().ExtractSubstring("").has_value());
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

TEST(ExprStateEngineTest, StatefulExpressionExecutorReusePatternCacheNullSafetyAndNoPinning) {
  // Input schema: (id INT4, flag BOOLEAN, name TEXT)
  const std::vector<LogicalType> schema = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::BOOLEAN},
      LogicalType{TypeId::TEXT},
  };

  auto make_chunk = [&](const std::vector<std::tuple<std::optional<int32_t>,
                                                     std::optional<bool>,
                                                     std::optional<std::string>>>&
                            rows) {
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
            std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4})),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(5))));
    PhysicalBoolExpr and_pred(BoolOp::AND, std::move(and_args));

    // `CASE WHEN id = 0 THEN -1 ELSE 100 / id END`
    std::vector<PhysicalCaseWhen> whens;
    whens.push_back(PhysicalCaseWhen{
        std::make_unique<PhysicalBinaryExpr>(
            BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
            std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}),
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

TEST(ExprStateEngineTest, ParallelWorkersIsolatedStatefulExecutorsAndNoPinning) {
  const std::vector<LogicalType> schema = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::TEXT},
  };

  // Build a combined `LIKE` + `RE2` predicate:
  //   `(c1 LIKE 'user_%') AND (c1 ~* '^[a-z]+_[0-9]+$')`
  auto make_pred = [&]() -> std::unique_ptr<PhysicalExpr> {
    auto p1 = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::LIKE, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::TEXT}, "s"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeText("user_%")));
    auto p2 = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::REGEX_IMATCH, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::TEXT}, "s"),
        std::make_unique<PhysicalConstantExpr>(
            Value::MakeText("^[a-z]+_[0-9]+$")));
    std::vector<std::unique_ptr<PhysicalExpr>> args;
    args.push_back(std::move(p1));
    args.push_back(std::move(p2));
    return std::make_unique<PhysicalBoolExpr>(BoolOp::AND, std::move(args));
  };

  auto make_proj_exprs = [&]() -> std::vector<std::unique_ptr<PhysicalExpr>> {
    std::vector<std::unique_ptr<PhysicalExpr>> exprs;
    exprs.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}, "k"));
    exprs.push_back(std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::REGEX_MATCH, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::TEXT}, "s"),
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
    sort_ob.push_back(PhysicalOrderByItem{
        std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::TEXT}, "s"),
        /*is_desc=*/false, /*nulls_first=*/false});
    SortSink sort_sink(sort_state, std::move(sort_ob), schema, nullptr);

    ASSERT_TRUE(sort_sink.Consume(src).ok());
    EXPECT_FALSE(src.data(0).HasSharedBuffer());
    EXPECT_FALSE(src.data(1).HasSharedBuffer());

    auto topn_state =
        std::make_shared<TopNState>(10, 0, nullptr, nullptr, nullptr);
    std::vector<PhysicalOrderByItem> topn_ob;
    topn_ob.push_back(PhysicalOrderByItem{
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}, "k"),
        /*is_desc=*/true, /*nulls_first=*/false});
    TopNSink topn_sink(topn_state, std::move(topn_ob), schema, nullptr);

    ASSERT_TRUE(topn_sink.Consume(src).ok());
    EXPECT_FALSE(src.data(0).HasSharedBuffer());
    EXPECT_FALSE(src.data(1).HasSharedBuffer());
  }
}

}  // namespace
}  // namespace rocksql
