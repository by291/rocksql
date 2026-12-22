// =============================================================================
// tests/unit/copy_codecs_test.cpp — Unit Tests for COPY Options, Sandbox & Codecs
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/types/vector_codec.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "server/copy/copy_jsonl.hpp"
#include "server/copy/copy_options.hpp"
#include "server/copy/copy_text_csv.hpp"
#include "server/copy/copy_xlsx.hpp"
#include "tests/common/test_temp_dir.hpp"

namespace rocksql::copy {
namespace {

namespace fs = std::filesystem;

struct ScopedTempDir {
  test::ScopedTempDir dir;

  explicit ScopedTempDir(const std::string& suffix)
      : dir("rocksql_copy_codec_test_" + suffix) {
    EXPECT_TRUE(dir.CreateDir());
  }

  [[nodiscard]] const fs::path& path() const noexcept { return dir.path(); }
};

Result<CopyOptions> ParseSqlCopyOptions(std::string_view sql) {
  auto stmts = Parser::Parse(sql);
  if (!stmts.ok()) {
    return stmts.status();
  }
  if (stmts.value().size() != 1u ||
      stmts.value()[0]->kind != ast::StmtKind::COPY) {
    return Status::Error(SqlState::INTERNAL_ERROR, "expected COPY statement");
  }
  return ParseCopyOptions(static_cast<const ast::CopyStmt&>(*stmts.value()[0]));
}

TEST(CopyCodecsTest, OptionsParsingFormatInferenceAndSecurityRejections) {
  // 1. Default format on STDIN is TEXT (`\t`, `\N`, HEADER=NONE).
  auto def_res = ParseSqlCopyOptions("COPY t FROM STDIN");
  ASSERT_TRUE(def_res.ok()) << def_res.status().message();
  EXPECT_EQ(def_res.value().format, CopyFormat::TEXT);
  EXPECT_EQ(def_res.value().delimiter, '\t');
  EXPECT_EQ(def_res.value().null_str, "\\N");
  EXPECT_EQ(def_res.value().header, CopyHeaderMode::NONE);
  EXPECT_FALSE(def_res.value().IsBinaryWireFormat());

  // 2. Auto-infer format from file extension when FORMAT is omitted.
  auto csv_inf = ParseSqlCopyOptions("COPY t FROM 'orders.CSV'");
  ASSERT_TRUE(csv_inf.ok());
  EXPECT_EQ(csv_inf.value().format, CopyFormat::CSV);
  EXPECT_EQ(csv_inf.value().delimiter, ',');
  EXPECT_EQ(csv_inf.value().null_str, "");

  auto jsonl_inf = ParseSqlCopyOptions("COPY t TO 'events.ndjson'");
  ASSERT_TRUE(jsonl_inf.ok());
  EXPECT_EQ(jsonl_inf.value().format, CopyFormat::JSONL);

  auto xlsx_inf = ParseSqlCopyOptions("COPY t FROM 'report.xlsx'");
  ASSERT_TRUE(xlsx_inf.ok());
  EXPECT_EQ(xlsx_inf.value().format, CopyFormat::XLSX);
  EXPECT_EQ(xlsx_inf.value().header, CopyHeaderMode::TRUE);
  EXPECT_TRUE(xlsx_inf.value().IsBinaryWireFormat());

  // 3. Explicit FORMAT overrides file extension; SHEET, HEADER, ON_ERROR work.
  auto xlsx_opts = ParseSqlCopyOptions(
      "COPY t FROM 'data.bin' WITH (FORMAT xlsx, SHEET 'Orders', "
      "HEADER 'match', ON_ERROR 'ignore')");
  ASSERT_TRUE(xlsx_opts.ok()) << xlsx_opts.status().message();
  EXPECT_EQ(xlsx_opts.value().format, CopyFormat::XLSX);
  EXPECT_EQ(xlsx_opts.value().sheet_name, std::optional<std::string>("Orders"));
  EXPECT_EQ(xlsx_opts.value().header, CopyHeaderMode::MATCH);
  EXPECT_EQ(xlsx_opts.value().on_error, CopyOnError::IGNORE);

  // 4. Legacy pre-9.0 CSV HEADER + bare WITH (HEADER) + SHEET index.
  auto legacy = ParseSqlCopyOptions("COPY t FROM STDIN CSV HEADER");
  ASSERT_TRUE(legacy.ok()) << legacy.status().message();
  EXPECT_EQ(legacy.value().format, CopyFormat::CSV);
  EXPECT_EQ(legacy.value().header, CopyHeaderMode::TRUE);

  auto sheet_idx = ParseSqlCopyOptions(
      "COPY t FROM STDIN WITH (FORMAT xlsx, SHEET 2, HEADER false)");
  ASSERT_TRUE(sheet_idx.ok()) << sheet_idx.status().message();
  EXPECT_EQ(sheet_idx.value().sheet_index, std::optional<int64_t>(2));
  EXPECT_EQ(sheet_idx.value().header, CopyHeaderMode::NONE);

  // 5. COPY ... PROGRAM is unconditionally rejected with 0A000.
  auto prog = ParseSqlCopyOptions("COPY t FROM PROGRAM 'cat /etc/passwd'");
  EXPECT_FALSE(prog.ok());
  EXPECT_EQ(prog.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

  // 6. Invalid Excel sheet names rejected (`22023`).
  auto bad_sheet =
      ParseSqlCopyOptions("COPY t TO STDOUT WITH (FORMAT xlsx, SHEET 'A/B')");
  EXPECT_FALSE(bad_sheet.ok());
  EXPECT_EQ(bad_sheet.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
}

TEST(CopyCodecsTest, PathSandboxConfinementAndSymlinkEscapePrevention) {
  ScopedTempDir tmp("sandbox");
  const fs::path allowed = tmp.dir.path() / "allowed";
  const fs::path sibling_evil = tmp.dir.path() / "allowed_evil";
  fs::create_directories(allowed / "sub");
  fs::create_directories(sibling_evil);

  const fs::path good_file = allowed / "sub" / "data.csv";
  const fs::path evil_file = sibling_evil / "secret.csv";
  {
    std::ofstream(good_file) << "1,a\n";
    std::ofstream(evil_file) << "secret\n";
  }

  // 1. Disabled by default (`allowed_dir == ""`) -> 42501.
  auto disabled = ResolveAndValidateCopyPath("", good_file.string(), true);
  EXPECT_FALSE(disabled.ok());
  EXPECT_EQ(disabled.status().sql_state(), SqlState::INSUFFICIENT_PRIVILEGE);

  // 2. Valid relative and absolute paths inside `allowed` succeed.
  auto rel_ok = ResolveAndValidateCopyPath(allowed.string(), "sub/data.csv",
                                           /*is_from=*/true);
  ASSERT_TRUE(rel_ok.ok()) << rel_ok.status().message();
  EXPECT_EQ(rel_ok.value(), fs::canonical(good_file));

  auto out_ok = ResolveAndValidateCopyPath(allowed.string(), "sub/export.xlsx",
                                           /*is_from=*/false);
  ASSERT_TRUE(out_ok.ok()) << out_ok.status().message();

  // 3. `../` traversal and `/allowed_evil` prefix trick are rejected (`42501`).
  auto trav = ResolveAndValidateCopyPath(
      allowed.string(), "../allowed_evil/secret.csv", /*is_from=*/true);
  EXPECT_FALSE(trav.ok());
  EXPECT_EQ(trav.status().sql_state(), SqlState::INSUFFICIENT_PRIVILEGE);

  auto prefix_trick = ResolveAndValidateCopyPath(
      allowed.string(), evil_file.string(), /*is_from=*/true);
  EXPECT_FALSE(prefix_trick.ok());
  EXPECT_EQ(prefix_trick.status().sql_state(),
            SqlState::INSUFFICIENT_PRIVILEGE);

  // 4. Symlink inside `allowed` pointing outside `allowed` is rejected.
  const fs::path escape_link = allowed / "escape.csv";
  fs::create_symlink(evil_file, escape_link);
  auto sym_in = ResolveAndValidateCopyPath(allowed.string(), "escape.csv",
                                           /*is_from=*/true);
  EXPECT_FALSE(sym_in.ok());
  EXPECT_EQ(sym_in.status().sql_state(), SqlState::INSUFFICIENT_PRIVILEGE);

  auto sym_out = ResolveAndValidateCopyPath(allowed.string(), "escape.csv",
                                            /*is_from=*/false);
  EXPECT_FALSE(sym_out.ok());
  EXPECT_EQ(sym_out.status().sql_state(), SqlState::INSUFFICIENT_PRIVILEGE);
}

TEST(CopyCodecsTest, TextAndCsvStreamingRoundTripChunkSplitsAndOnError) {
  const auto tz = UtcTimeZone();
  const std::vector<CopyColumnSpec> cols = {
      {"id", LogicalType{TypeId::INT4}, false},
      {"note", LogicalType{TypeId::TEXT}, false},
      {"flag", LogicalType{TypeId::BOOLEAN}, false},
  };

  // --- TEXT codec: escapes, `\N` vs `\\N`, `\.`, 1-byte Feed splits ---
  {
    CopyOptions opts;
    opts.format = CopyFormat::TEXT;
    opts.delimiter = '\t';
    opts.null_str = "\\N";

    auto writer = CreateTextOrCsvWriter(cols, opts, tz.get());
    std::string encoded;
    ASSERT_TRUE(writer->WriteHeader(&encoded).ok());
    const std::vector<Value> r1 = {Value::MakeInt4(1),
                                   Value::MakeText("line1\nline2\t\\N"),
                                   Value::MakeBool(true)};
    const std::vector<Value> r2 = {Value::MakeInt4(2),
                                   Value::Null(LogicalType{TypeId::TEXT}),
                                   Value::MakeBool(false)};
    ASSERT_TRUE(writer->WriteRow(r1, &encoded).ok());
    ASSERT_TRUE(writer->WriteRow(r2, &encoded).ok());
    ASSERT_TRUE(writer->Finish(&encoded).ok());
    encoded.append("\\.\n99\tignored_after_eof\ttrue\n");

    auto reader = CreateTextOrCsvReader(cols, opts, tz.get());
    std::vector<ParsedCopyRow> rows;
    const CopyRowCallback cb = [&](ParsedCopyRow&& r) {
      rows.push_back(std::move(r));
      return Status::Ok();
    };
    // Feed 1 byte at a time with a leading UTF-8 BOM to stress chunk splits.
    const std::string with_bom = "\xEF\xBB\xBF" + encoded;
    for (size_t i = 0; i < with_bom.size(); ++i) {
      ASSERT_TRUE(reader->Feed(std::string_view(&with_bom[i], 1), cb).ok());
    }
    ASSERT_TRUE(reader->Finish(cb).ok());
    EXPECT_TRUE(reader->saw_end_marker());
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(rows[0].values[0].GetInt4(), 1);
    EXPECT_EQ(rows[0].values[1].GetText(), "line1\nline2\t\\N");
    EXPECT_TRUE(rows[0].values[2].GetBool());
    EXPECT_EQ(rows[1].values[0].GetInt4(), 2);
    EXPECT_TRUE(rows[1].values[1].IsNull());
    EXPECT_FALSE(rows[1].values[2].GetBool());
  }

  // --- CSV codec: multiline quotes, HEADER MATCH, FORCE_QUOTE, ON_ERROR ---
  {
    CopyOptions wopts;
    wopts.format = CopyFormat::CSV;
    wopts.delimiter = ',';
    wopts.quote = '"';
    wopts.escape = '"';
    wopts.null_str = "";
    wopts.header = CopyHeaderMode::TRUE;
    wopts.force_quote_cols = {"note"};

    auto writer = CreateTextOrCsvWriter(cols, wopts, tz.get());
    std::string csv_data;
    ASSERT_TRUE(writer->WriteHeader(&csv_data).ok());
    const std::vector<Value> r1 = {Value::MakeInt4(10),
                                   Value::MakeText("hello, \"world\"\nline2"),
                                   Value::MakeBool(true)};
    const std::vector<Value> r2 = {Value::MakeInt4(20), Value::MakeText(""),
                                   Value::Null(LogicalType{TypeId::BOOLEAN})};
    ASSERT_TRUE(writer->WriteRow(r1, &csv_data).ok());
    ASSERT_TRUE(writer->WriteRow(r2, &csv_data).ok());
    ASSERT_TRUE(writer->Finish(&csv_data).ok());
    // Inject one bad row to verify `ON_ERROR 'ignore'`.
    csv_data.append("not_an_int,bad,true\r\n30,,false\r\n");

    CopyOptions ropts;
    ropts.format = CopyFormat::CSV;
    ropts.delimiter = ',';
    ropts.quote = '"';
    ropts.escape = '"';
    ropts.null_str = "";
    ropts.header = CopyHeaderMode::MATCH;
    ropts.on_error = CopyOnError::IGNORE;

    auto reader = CreateTextOrCsvReader(cols, ropts, tz.get());
    std::vector<ParsedCopyRow> rows;
    const CopyRowCallback cb = [&](ParsedCopyRow&& r) {
      rows.push_back(std::move(r));
      return Status::Ok();
    };
    const std::string with_bom = "\xEF\xBB\xBF" + csv_data;
    for (size_t i = 0; i < with_bom.size(); ++i) {
      ASSERT_TRUE(reader->Feed(std::string_view(&with_bom[i], 1), cb).ok());
    }
    ASSERT_TRUE(reader->Finish(cb).ok());
    EXPECT_EQ(reader->rows_skipped(), 1u);
    ASSERT_EQ(rows.size(), 3u);
    EXPECT_EQ(rows[0].values[0].GetInt4(), 10);
    EXPECT_EQ(rows[0].values[1].GetText(), "hello, \"world\"\nline2");
    EXPECT_EQ(rows[1].values[0].GetInt4(), 20);
    // Quoted empty string `""` stays empty string (not NULL).
    ASSERT_FALSE(rows[1].values[1].IsNull());
    EXPECT_EQ(rows[1].values[1].GetText(), "");
    EXPECT_TRUE(rows[1].values[2].IsNull());
    // Unquoted empty field `,,` decodes as NULL.
    EXPECT_EQ(rows[2].values[0].GetInt4(), 30);
    EXPECT_TRUE(rows[2].values[1].IsNull());
  }
}

TEST(CopyCodecsTest, JsonlRoundTripComplexTypesDefaultsAndOnError) {
  const auto tz = UtcTimeZone();
  const LogicalType vec3 = LogicalType::Vector(3);
  const LogicalType int_arr = LogicalType::Array(LogicalType{TypeId::INT4});
  const std::vector<CopyColumnSpec> cols = {
      {"id", LogicalType{TypeId::INT4}, false},
      {"price", LogicalType::Numeric(12, 4), false},
      {"emb", vec3, false},
      {"tags", int_arr, false},
      {"opt_note", LogicalType{TypeId::TEXT}, true},
  };

  CopyOptions opts;
  opts.format = CopyFormat::JSONL;
  opts.on_error = CopyOnError::IGNORE;

  auto writer = CreateJsonlWriter(cols, opts, tz.get());
  std::string out;
  const std::vector<float> vf = {0.25f, -0.5f, 1.0f};
  auto num_res = Value::ParseFromText(LogicalType::Numeric(12, 4),
                                      "123456.7891", tz.get());
  ASSERT_TRUE(num_res.ok());
  const std::vector<Value> row1 = {
      Value::MakeInt4(7),
      num_res.value(),
      Value::MakeVector(vector_codec::EncodeFloats(vf).value(), 3),
      Value::MakeArray(int_arr, {Value::MakeInt4(1), Value::MakeInt4(2)}),
      Value::MakeText("hello\njson"),
  };
  ASSERT_TRUE(writer->WriteRow(row1, &out).ok());
  // Add a sparse row omitting `opt_note` (should mark `use_default[4] = true`)
  // and one malformed line (should be skipped under `ON_ERROR 'ignore'`).
  out.append("{\"id\":8,\"price\":99.5000,\"emb\":[1,0,0],\"tags\":[3]}\n");
  out.append("not-valid-json\n");
  out.append("[1,2,3]\n");  // Non-object JSON -> skipped under IGNORE.

  auto reader = CreateJsonlReader(cols, opts, tz.get());
  std::vector<ParsedCopyRow> parsed;
  const CopyRowCallback cb = [&](ParsedCopyRow&& r) {
    parsed.push_back(std::move(r));
    return Status::Ok();
  };
  ASSERT_TRUE(reader->Feed(out, cb).ok());
  ASSERT_TRUE(reader->Finish(cb).ok());

  EXPECT_EQ(reader->rows_skipped(), 2u);
  ASSERT_EQ(parsed.size(), 2u);
  EXPECT_EQ(parsed[0].values[0].GetInt4(), 7);
  EXPECT_EQ(parsed[0].values[1].ToPgText(), "123456.7891");
  EXPECT_EQ(parsed[0].values[2].ToPgText(), "[0.25,-0.5,1]");
  EXPECT_EQ(parsed[0].values[3].GetArray().size(), 2u);
  EXPECT_EQ(parsed[0].values[4].GetText(), "hello\njson");
  EXPECT_FALSE(parsed[0].use_default[4]);

  EXPECT_EQ(parsed[1].values[0].GetInt4(), 8);
  EXPECT_EQ(parsed[1].values[1].ToPgText(), "99.5000");
  EXPECT_TRUE(parsed[1].use_default[4]);
}

TEST(CopyCodecsTest, XlsxWriteAndReadRoundTripTypesDatesAndStreamingStdin) {
  ScopedTempDir tmp("xlsx_roundtrip");
  const auto tz = UtcTimeZone();
  const std::vector<CopyColumnSpec> cols = {
      {"id", LogicalType{TypeId::INT4}, false},
      {"title", LogicalType{TypeId::TEXT}, false},
      {"amount", LogicalType::Numeric(10, 2), false},
      {"active", LogicalType{TypeId::BOOLEAN}, false},
      {"order_date", LogicalType{TypeId::DATE}, false},
      {"created_at", LogicalType{TypeId::TIMESTAMP}, false},
  };

  CopyOptions wopts;
  wopts.format = CopyFormat::XLSX;
  wopts.header = CopyHeaderMode::TRUE;
  wopts.sheet_name = "SalesReport";

  const fs::path xlsx_path = tmp.dir.path() / "sales.xlsx";
  const fs::path sheet_tmp = tmp.dir.path() / "sheet.xml.tmp";

  auto d1 =
      Value::ParseFromText(LogicalType{TypeId::DATE}, "2026-12-14", tz.get());
  auto ts1 = Value::ParseFromText(LogicalType{TypeId::TIMESTAMP},
                                  "2026-12-14 08:30:45", tz.get());
  auto amt1 =
      Value::ParseFromText(LogicalType::Numeric(10, 2), "429.95", tz.get());
  ASSERT_TRUE(d1.ok() && ts1.ok() && amt1.ok());

  {
    auto writer = CreateXlsxWriter(xlsx_path, sheet_tmp, cols, wopts, tz.get());
    std::string unused;
    ASSERT_TRUE(writer->WriteHeader(&unused).ok());
    const std::vector<Value> r1 = {
        Value::MakeInt4(101), Value::MakeText("  RockSQL & <Excel> \"Pro\"  "),
        amt1.value(),         Value::MakeBool(true),
        d1.value(),           ts1.value(),
    };
    const std::vector<Value> r2 = {
        Value::MakeInt4(102),
        Value::Null(LogicalType{TypeId::TEXT}),
        Value::Null(LogicalType::Numeric(10, 2)),
        Value::MakeBool(false),
        Value::Null(LogicalType{TypeId::DATE}),
        Value::Null(LogicalType{TypeId::TIMESTAMP}),
    };
    ASSERT_TRUE(writer->WriteRow(r1, &unused).ok());
    ASSERT_TRUE(writer->WriteRow(r2, &unused).ok());
    ASSERT_TRUE(writer->Finish(&unused).ok());
  }
  EXPECT_TRUE(fs::exists(xlsx_path));
  EXPECT_FALSE(fs::exists(sheet_tmp));

  // 1. Read back directly from file selecting sheet by exact name + HEADER
  //    'match'.
  CopyOptions ropts;
  ropts.format = CopyFormat::XLSX;
  ropts.header = CopyHeaderMode::MATCH;
  ropts.sheet_name = "SalesReport";

  std::vector<ParsedCopyRow> file_rows;
  {
    auto reader = CreateXlsxReaderFromFile(xlsx_path, cols, ropts, tz.get(),
                                           64ULL * 1024ULL * 1024ULL);
    const CopyRowCallback cb = [&](ParsedCopyRow&& r) {
      file_rows.push_back(std::move(r));
      return Status::Ok();
    };
    ASSERT_TRUE(reader->Finish(cb).ok());
  }

  ASSERT_EQ(file_rows.size(), 2u);
  EXPECT_EQ(file_rows[0].values[0].GetInt4(), 101);
  EXPECT_EQ(file_rows[0].values[1].GetText(), "  RockSQL & <Excel> \"Pro\"  ");
  EXPECT_EQ(file_rows[0].values[2].ToPgText(), "429.95");
  EXPECT_TRUE(file_rows[0].values[3].GetBool());
  EXPECT_EQ(file_rows[0].values[4].ToPgText(), "2026-12-14");
  EXPECT_EQ(file_rows[0].values[5].ToPgText(), "2026-12-14 08:30:45");

  EXPECT_EQ(file_rows[1].values[0].GetInt4(), 102);
  EXPECT_TRUE(file_rows[1].values[1].IsNull());
  EXPECT_TRUE(file_rows[1].values[2].IsNull());
  EXPECT_FALSE(file_rows[1].values[3].GetBool());
  EXPECT_TRUE(file_rows[1].values[4].IsNull());
  EXPECT_TRUE(file_rows[1].values[5].IsNull());

  // 2. Stream the raw `.xlsx` bytes through `CreateXlsxReaderForStream`
  //    (verifies STDIN staging, 256-byte chunking, and RAII temp cleanup).
  std::ifstream ifs(xlsx_path, std::ios::binary);
  const std::string raw_xlsx((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
  const fs::path stage_path = tmp.dir.path() / "stdin_stage.xlsx";
  std::vector<ParsedCopyRow> stream_rows;
  {
    CopyOptions sopts;
    sopts.format = CopyFormat::XLSX;
    sopts.header = CopyHeaderMode::TRUE;
    sopts.sheet_index = 1;
    auto reader = CreateXlsxReaderForStream(stage_path, cols, sopts, tz.get(),
                                            64ULL * 1024ULL * 1024ULL);
    const CopyRowCallback cb = [&](ParsedCopyRow&& r) {
      stream_rows.push_back(std::move(r));
      return Status::Ok();
    };
    for (size_t off = 0; off < raw_xlsx.size(); off += 256u) {
      const size_t len = std::min<size_t>(256u, raw_xlsx.size() - off);
      ASSERT_TRUE(
          reader->Feed(std::string_view(raw_xlsx).substr(off, len), cb).ok());
    }
    ASSERT_TRUE(reader->Finish(cb).ok());
  }
  EXPECT_FALSE(fs::exists(stage_path));
  ASSERT_EQ(stream_rows.size(), 2u);
  EXPECT_EQ(stream_rows[0].values[0].GetInt4(), 101);

  // 3. Enforce `max_xlsx_bytes` ceiling (zip-bomb / oversized STDIN defense).
  {
    CopyOptions cap_opts;
    cap_opts.format = CopyFormat::XLSX;
    auto reader = CreateXlsxReaderForStream(stage_path, cols, cap_opts,
                                            tz.get(), /*max_xlsx_bytes=*/64u);
    const CopyRowCallback cb = [](ParsedCopyRow&&) {
      return Status::Ok();
    };
    Status st = reader->Feed(raw_xlsx, cb);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::OUT_OF_MEMORY);
  }
  EXPECT_FALSE(fs::exists(stage_path));
}

// Pure-C++ minimal uncompressed (STORE) ZIP archive writer so unit tests can
// craft arbitrary OOXML `.xlsx` payloads without including `<zip.h>`.
std::string BuildStoreZip(
    const std::vector<std::pair<std::string, std::string>>& entries) {
  auto crc32 = [](std::string_view data) -> uint32_t {
    uint32_t crc = 0xFFFFFFFFu;
    for (unsigned char b : data) {
      crc ^= b;
      for (int i = 0; i < 8; ++i) {
        crc = (crc >> 1u) ^ (0xEDB88320u & (0u - (crc & 1u)));
      }
    }
    return ~crc;
  };
  auto push_u16 = [](std::string* out, uint16_t v) {
    out->push_back(static_cast<char>(v & 0xFFu));
    out->push_back(static_cast<char>((v >> 8u) & 0xFFu));
  };
  auto push_u32 = [](std::string* out, uint32_t v) {
    out->push_back(static_cast<char>(v & 0xFFu));
    out->push_back(static_cast<char>((v >> 8u) & 0xFFu));
    out->push_back(static_cast<char>((v >> 16u) & 0xFFu));
    out->push_back(static_cast<char>((v >> 24u) & 0xFFu));
  };

  std::string out;
  std::string cd;
  for (const auto& [name, content] : entries) {
    const uint32_t off = static_cast<uint32_t>(out.size());
    const uint32_t crc = crc32(content);
    const uint32_t sz = static_cast<uint32_t>(content.size());
    const uint16_t nlen = static_cast<uint16_t>(name.size());

    // Local file header
    push_u32(&out, 0x04034B50u);
    push_u16(&out, 20u);
    push_u16(&out, 0u);
    push_u16(&out, 0u);  // STORE
    push_u16(&out, 0u);
    push_u16(&out, 0u);
    push_u32(&out, crc);
    push_u32(&out, sz);
    push_u32(&out, sz);
    push_u16(&out, nlen);
    push_u16(&out, 0u);
    out.append(name);
    out.append(content);

    // Central directory header
    push_u32(&cd, 0x02014B50u);
    push_u16(&cd, 20u);
    push_u16(&cd, 20u);
    push_u16(&cd, 0u);
    push_u16(&cd, 0u);
    push_u16(&cd, 0u);
    push_u16(&cd, 0u);
    push_u32(&cd, crc);
    push_u32(&cd, sz);
    push_u32(&cd, sz);
    push_u16(&cd, nlen);
    push_u16(&cd, 0u);
    push_u16(&cd, 0u);
    push_u16(&cd, 0u);
    push_u16(&cd, 0u);
    push_u32(&cd, 0u);
    push_u32(&cd, off);
    cd.append(name);
  }

  const uint32_t cd_off = static_cast<uint32_t>(out.size());
  const uint32_t cd_sz = static_cast<uint32_t>(cd.size());
  out.append(cd);

  // End of central directory record
  push_u32(&out, 0x06054B50u);
  push_u16(&out, 0u);
  push_u16(&out, 0u);
  push_u16(&out, static_cast<uint16_t>(entries.size()));
  push_u16(&out, static_cast<uint16_t>(entries.size()));
  push_u32(&out, cd_sz);
  push_u32(&out, cd_off);
  push_u16(&out, 0u);
  return out;
}

TEST(CopyCodecsTest, AdversarialCsvTextSandboxAndXlsxEdgeCases) {
  const auto tz = UtcTimeZone();

  // 1. C1: Malformed quoted CSV at EOF without trailing `\n` under
  //    `ON_ERROR 'ignore'` must skip cleanly without emitting a corrupted row.
  {
    const std::vector<CopyColumnSpec> cols = {
        {"id", LogicalType{TypeId::INT4}, false},
        {"txt", LogicalType{TypeId::TEXT}, false},
    };
    CopyOptions opts;
    opts.format = CopyFormat::CSV;
    opts.delimiter = ',';
    opts.on_error = CopyOnError::IGNORE;
    auto reader = CreateTextOrCsvReader(cols, opts, tz.get());
    std::vector<ParsedCopyRow> rows;
    const CopyRowCallback cb = [&](ParsedCopyRow&& r) {
      rows.push_back(std::move(r));
      return Status::Ok();
    };
    ASSERT_TRUE(reader->Feed("1,\"ok\"\n2,\"bad\"trailing_no_nl", cb).ok());
    ASSERT_TRUE(reader->Finish(cb).ok());
    ASSERT_EQ(rows.size(), 1u);
    EXPECT_EQ(rows[0].values[0].GetInt4(), 1);
    EXPECT_EQ(reader->rows_skipped(), 1u);
  }

  // 2. I2: Custom backslash-containing `NULL '\NULL'` TEXT round-trip and
  //    rejection of `DELIMITER '\'` in TEXT mode.
  {
    ast::CopyStmt bad_delim;
    bad_delim.is_from = true;
    bad_delim.options.push_back(ast::CopyOption{
        .name = "delimiter",
        .kind = ast::CopyOption::ValueKind::STRING,
        .str_val = "\\",
    });
    auto opts_res = ParseCopyOptions(bad_delim);
    EXPECT_FALSE(opts_res.ok());
    EXPECT_EQ(opts_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    const std::vector<CopyColumnSpec> cols = {
        {"id", LogicalType{TypeId::INT4}, false},
        {"note", LogicalType{TypeId::TEXT}, false},
    };
    CopyOptions opts;
    opts.format = CopyFormat::TEXT;
    opts.null_str = "\\NULL";
    auto writer = CreateTextOrCsvWriter(cols, opts, tz.get());
    std::string wire;
    const std::vector<Value> r1 = {Value::MakeInt4(1),
                                   Value::Null(LogicalType{TypeId::TEXT})};
    const std::vector<Value> r2 = {Value::MakeInt4(2), Value::MakeText("ok")};
    ASSERT_TRUE(writer->WriteRow(r1, &wire).ok());
    ASSERT_TRUE(writer->WriteRow(r2, &wire).ok());

    auto reader = CreateTextOrCsvReader(cols, opts, tz.get());
    std::vector<ParsedCopyRow> out;
    const CopyRowCallback cb = [&](ParsedCopyRow&& r) {
      out.push_back(std::move(r));
      return Status::Ok();
    };
    ASSERT_TRUE(reader->Feed(wire, cb).ok());
    ASSERT_TRUE(reader->Finish(cb).ok());
    ASSERT_EQ(out.size(), 2u);
    EXPECT_TRUE(out[0].values[1].IsNull());
    EXPECT_EQ(out[1].values[1].GetText(), "ok");
  }

  // 3. I9: `COPY TO` dangling symlink escape blocked (`42501`).
  {
    ScopedTempDir tmp("copy_dangling_symlink");
    const fs::path sandbox = tmp.dir.path() / "box";
    fs::create_directories(sandbox);
    const fs::path outside_target = tmp.dir.path() / "nonexistent_outside.csv";
    const fs::path dangling_link = sandbox / "dangling.csv";
    std::error_code ec;
    fs::create_symlink(outside_target, dangling_link, ec);
    if (!ec) {
      auto res =
          ResolveAndValidateCopyPath(sandbox.string(), dangling_link.string(),
                                     /*is_from=*/false);
      EXPECT_FALSE(res.ok());
      EXPECT_EQ(res.status().sql_state(), SqlState::INSUFFICIENT_PRIVILEGE);
    }
  }

  // 4. XLSX sharedStrings + rich text `<r><t>` + `<rPh>` skipping +
  //    `date1904="1"` + `t="d"` ISO date + sparse cells (`A1`, `C1`).
  {
    ScopedTempDir tmp("xlsx_shared_1904");
    const fs::path zpath = tmp.dir.path() / "shared1904.xlsx";
    const std::string zip_bytes = BuildStoreZip({
        {"xl/workbook.xml",
         "<?xml version=\"1.0\"?><workbook>"
         "<workbookPr date1904=\"1\"/>"
         "<sheets><sheet name=\"S1\" sheetId=\"1\" r:id=\"rId1\"/></sheets>"
         "</workbook>"},
        {"xl/_rels/workbook.xml.rels",
         "<?xml version=\"1.0\"?><Relationships>"
         "<Relationship Id=\"rId1\" Target=\"worksheets/sheet1.xml\"/>"
         "</Relationships>"},
        {"xl/styles.xml",
         "<?xml version=\"1.0\"?><styleSheet>"
         "<cellXfs count=\"2\"><xf numFmtId=\"0\"/><xf "
         "numFmtId=\"14\"/></cellXfs>"
         "</styleSheet>"},
        {"xl/sharedStrings.xml",
         "<?xml version=\"1.0\"?><sst>"
         "<si><r><t>Hel</t></r><r><t>lo</t></r><rPh><t>IGNORED</t></rPh></si>"
         "</sst>"},
        {"xl/worksheets/sheet1.xml",
         "<?xml version=\"1.0\"?><worksheet><sheetData>"
         "<row r=\"1\">"
         "<c r=\"A1\" t=\"s\"><v>0</v></c>"
         "<c r=\"C1\" s=\"1\" t=\"n\"><v>35064</v></c>"
         "<c r=\"D1\" t=\"d\"><v>2026-07-04</v></c>"
         "</row>"
         "</sheetData></worksheet>"},
    });
    {
      std::ofstream ofs(zpath, std::ios::binary);
      ofs.write(zip_bytes.data(),
                static_cast<std::streamsize>(zip_bytes.size()));
    }

    const std::vector<CopyColumnSpec> cols = {
        {"s", LogicalType{TypeId::TEXT}, false},
        {"skipped_b", LogicalType{TypeId::TEXT}, false},
        {"d1904", LogicalType{TypeId::DATE}, false},
        {"iso_d", LogicalType{TypeId::DATE}, false},
    };
    CopyOptions opts;
    opts.format = CopyFormat::XLSX;
    opts.header = CopyHeaderMode::NONE;
    auto reader = CreateXlsxReaderFromFile(zpath, cols, opts, tz.get(),
                                           64ULL * 1024ULL * 1024ULL);
    std::vector<ParsedCopyRow> rows;
    const CopyRowCallback cb = [&](ParsedCopyRow&& r) {
      rows.push_back(std::move(r));
      return Status::Ok();
    };
    ASSERT_TRUE(reader->Finish(cb).ok());
    ASSERT_EQ(rows.size(), 1u);
    EXPECT_EQ(rows[0].values[0].GetText(), "Hello");
    EXPECT_TRUE(rows[0].values[1].IsNull());
    EXPECT_EQ(rows[0].values[2].ToPgText(), "2000-01-01");
    EXPECT_EQ(rows[0].values[3].ToPgText(), "2026-07-04");
  }

  // 5. C2, C5, I3: XLSX defenses — extreme serial date (`1e30`), `r="ZZZZ1"`
  //    overflow without large alloc, `<!ENTITY>` DTD injection, zip-slip `../`,
  //    and malformed `styles.xml` error propagation.
  {
    ScopedTempDir tmp("xlsx_defenses");
    const std::vector<CopyColumnSpec> cols = {
        {"d", LogicalType{TypeId::DATE}, false},
    };
    CopyOptions opts;
    opts.format = CopyFormat::XLSX;
    opts.header = CopyHeaderMode::NONE;
    const CopyRowCallback noop_cb = [](ParsedCopyRow&&) {
      return Status::Ok();
    };

    auto run_zip =
        [&](const std::string& name,
            const std::vector<std::pair<std::string, std::string>>& entries)
        -> Status {
      const fs::path p = tmp.dir.path() / name;
      const std::string zb = BuildStoreZip(entries);
      std::ofstream ofs(p, std::ios::binary);
      ofs.write(zb.data(), static_cast<std::streamsize>(zb.size()));
      ofs.close();
      auto reader =
          CreateXlsxReaderFromFile(p, cols, opts, tz.get(), 1024ULL * 1024ULL);
      return reader->Finish(noop_cb);
    };

    const std::string std_wb =
        "<?xml version=\"1.0\"?><workbook><sheets>"
        "<sheet name=\"S1\" sheetId=\"1\" r:id=\"rId1\"/></sheets></workbook>";
    const std::string std_rels =
        "<?xml version=\"1.0\"?><Relationships>"
        "<Relationship Id=\"rId1\" Target=\"worksheets/sheet1.xml\"/>"
        "</Relationships>";
    const std::string date_styles =
        "<?xml version=\"1.0\"?><styleSheet>"
        "<cellXfs count=\"2\"><xf numFmtId=\"0\"/><xf "
        "numFmtId=\"14\"/></cellXfs>"
        "</styleSheet>";

    // C2: 1e30 serial date rejected cleanly without UB.
    Status st = run_zip(
        "huge_date.xlsx",
        {{"xl/workbook.xml", std_wb},
         {"xl/_rels/workbook.xml.rels", std_rels},
         {"xl/styles.xml", date_styles},
         {"xl/worksheets/sheet1.xml",
          "<?xml version=\"1.0\"?><worksheet><sheetData>"
          "<row r=\"1\"><c r=\"A1\" s=\"1\" t=\"n\"><v>1e30</v></c></row>"
          "</sheetData></worksheet>"}});
    EXPECT_EQ(st.sql_state(), SqlState::DATETIME_FIELD_OVERFLOW);

    // C5a: `r="ZZZZ1"` rejected in O(1) RAM.
    st = run_zip("zzzz.xlsx",
                 {{"xl/workbook.xml", std_wb},
                  {"xl/_rels/workbook.xml.rels", std_rels},
                  {"xl/worksheets/sheet1.xml",
                   "<?xml version=\"1.0\"?><worksheet><sheetData>"
                   "<row r=\"1\"><c r=\"ZZZZ1\" t=\"n\"><v>1</v></c></row>"
                   "</sheetData></worksheet>"}});
    EXPECT_EQ(st.sql_state(), SqlState::BAD_COPY_FILE_FORMAT);

    // C5b: `<!ENTITY>` DTD declaration rejected immediately.
    st = run_zip(
        "dtd.xlsx",
        {{"xl/workbook.xml",
          "<?xml version=\"1.0\"?><!DOCTYPE x [<!ENTITY lol \"aaaa\">]>"
          "<workbook><sheets><sheet name=\"S1\" sheetId=\"1\" r:id=\"rId1\"/>"
          "</sheets></workbook>"},
         {"xl/_rels/workbook.xml.rels", std_rels},
         {"xl/worksheets/sheet1.xml",
          "<?xml version=\"1.0\"?><worksheet><sheetData/></worksheet>"}});
    EXPECT_EQ(st.sql_state(), SqlState::BAD_COPY_FILE_FORMAT);

    // Zip-slip `../` relationship target rejected.
    st = run_zip("zipslip.xlsx",
                 {{"xl/workbook.xml", std_wb},
                  {"xl/_rels/workbook.xml.rels",
                   "<?xml version=\"1.0\"?><Relationships>"
                   "<Relationship Id=\"rId1\" Target=\"../../etc/passwd\"/>"
                   "</Relationships>"}});
    EXPECT_EQ(st.sql_state(), SqlState::BAD_COPY_FILE_FORMAT);

    // I3: Malformed `xl/styles.xml` propagates error instead of being swallowed.
    st = run_zip(
        "bad_styles.xlsx",
        {{"xl/workbook.xml", std_wb},
         {"xl/_rels/workbook.xml.rels", std_rels},
         {"xl/styles.xml", "<styleSheet><broken"},
         {"xl/worksheets/sheet1.xml",
          "<?xml version=\"1.0\"?><worksheet><sheetData/></worksheet>"}});
    EXPECT_EQ(st.sql_state(), SqlState::BAD_COPY_FILE_FORMAT);
  }
}

}  // namespace
}  // namespace rocksql::copy
