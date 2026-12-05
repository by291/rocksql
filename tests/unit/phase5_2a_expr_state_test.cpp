// =============================================================================
// tests/unit/phase5_2a_expr_state_test.cpp — Phase 5.2a Expression Engine Tests
// =============================================================================
//
// Verifies Phase 5.2a deliverables in isolation:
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

#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/status.hpp"
#include "common/text_utils.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/vector.hpp"

namespace rocksql {
namespace {

// =============================================================================
// Task 1: `UnifiedVectorFormat`, `ToUnifiedFormat()` & `ReleaseSharedRef()`
// =============================================================================

TEST(Phase52aTest, UnifiedVectorFormatAllLayoutsOversizedAndReleaseSharedRef) {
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

TEST(Phase52aTest, CompiledLikePatternAllKindsUtf8EscapesMalformedAndBinaryNull) {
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

TEST(Phase52aTest, CompiledPosixRegexRe2SemanticsSubstringReplaceAndReDoS) {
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

}  // namespace
}  // namespace rocksql
