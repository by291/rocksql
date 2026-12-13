// =============================================================================
// server/copy/copy_xlsx.cpp — Native Excel OOXML (.xlsx) Streaming COPY Codec
// =============================================================================
//
// Strictly confines `<zip.h>`, `<expat.h>`, and `<zlib.h>` to this translation
// unit per Rule 2ab of `scripts/check_layer_deps.py`.
// =============================================================================

#include "server/copy/copy_xlsx.hpp"

#include <expat.h>
#include <fmt/format.h>
#include <zip.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocksql::copy {
namespace {

namespace fs = std::filesystem;

constexpr size_t kXmlReadChunkBytes = 64u * 1024u;
constexpr int64_t kUsecsPerDay = 86'400'000'000LL;
// Days from Excel 1900 epoch (`1899-12-30` after Lotus 1-2-3 `1900-02-29`
// phantom leap day) to PostgreSQL epoch `2000-01-01`: `25569 + 10957 = 36526`.
constexpr int64_t kExcel1900ToPgEpochDays = 36526LL;
// Days from Excel 1904 epoch (`1904-01-01`, no Lotus bug) to `2000-01-01`.
constexpr int64_t kExcel1904ToPgEpochDays = 35064LL;

struct ZipCloser {
  void operator()(zip_t* za) const noexcept {
    if (za != nullptr) {
      zip_discard(za);
    }
  }
};
using UniqueZip = std::unique_ptr<zip_t, ZipCloser>;

struct ZipFileCloser {
  void operator()(zip_file_t* zf) const noexcept {
    if (zf != nullptr) {
      (void)zip_fclose(zf);
    }
  }
};
using UniqueZipFile = std::unique_ptr<zip_file_t, ZipFileCloser>;

struct XmlParserDeleter {
  void operator()(XML_Parser p) const noexcept {
    if (p != nullptr) {
      XML_ParserFree(p);
    }
  }
};
using UniqueXmlParser = std::unique_ptr<XML_ParserStruct, XmlParserDeleter>;

// Strips any XML namespace prefix (`r:id` -> `id`, `x:sheet` -> `sheet`).
std::string_view LocalXmlName(std::string_view full) noexcept {
  const size_t colon = full.rfind(':');
  return (colon == std::string_view::npos) ? full : full.substr(colon + 1);
}

// Looks up an attribute by local name (matching either bare `name` or
// namespace-prefixed `*:name`).
std::optional<std::string_view> FindXmlAttr(const XML_Char** atts,
                                            std::string_view local_name) {
  if (atts == nullptr) {
    return std::nullopt;
  }
  for (size_t i = 0; atts[i] != nullptr && atts[i + 1] != nullptr; i += 2) {
    if (LocalXmlName(atts[i]) == local_name) {
      return std::string_view(atts[i + 1]);
    }
  }
  return std::nullopt;
}

// Normalizes an OOXML relationship `Target` relative to `xl/` and rejects any
// zip-slip (`..`) or absolute filesystem path.
Result<std::string> NormalizeWorkbookTargetPath(std::string_view raw_target) {
  std::string norm;
  norm.reserve(raw_target.size() + 4u);
  for (char ch : raw_target) {
    norm.push_back(ch == '\\' ? '/' : ch);
  }
  while (!norm.empty() && norm.front() == '/') {
    norm.erase(norm.begin());
  }
  if (norm.empty()) {
    return Status::Error(SqlState::BAD_COPY_FILE_FORMAT,
                         "XLSX workbook relationship has empty target path");
  }
  if (norm.find("..") != std::string::npos) {
    return Status::Errorf(SqlState::BAD_COPY_FILE_FORMAT,
                          "XLSX archive contains unsafe relative path '{}'",
                          raw_target);
  }
  if (!norm.starts_with("xl/")) {
    norm = "xl/" + norm;
  }
  return norm;
}

// Parses Excel column letters from a cell coordinate (`"A1"` -> 0, `"Z12"` ->
// 25, `"AA5"` -> 26, capped at Excel's `XFD` = 16,383). Returns `std::nullopt`
// if `ref` does not start with valid ASCII letters or exceeds Excel's limit.
constexpr size_t kMaxExcelColumnIndex = 16383u;  // XFD (16,384 columns)

std::optional<size_t> ParseExcelColumnIndex(std::string_view ref) noexcept {
  size_t col = 0;
  size_t digits = 0;
  for (char ch : ref) {
    if (ch >= 'A' && ch <= 'Z') {
      col = col * 26u + static_cast<size_t>(ch - 'A' + 1);
      ++digits;
    } else if (ch >= 'a' && ch <= 'z') {
      col = col * 26u + static_cast<size_t>(ch - 'a' + 1);
      ++digits;
    } else {
      break;
    }
    if (digits > 3u) {
      return std::nullopt;
    }
  }
  if (digits == 0 || col == 0 || (col - 1u) > kMaxExcelColumnIndex) {
    return std::nullopt;
  }
  return col - 1u;
}

// Converts a 0-based column index into uppercase Excel column letters
// (`0 -> "A"`, `25 -> "Z"`, `26 -> "AA"`).
std::string FormatExcelColumnLetters(size_t col_idx) {
  std::string out;
  size_t n = col_idx + 1u;
  while (n > 0) {
    const size_t rem = (n - 1u) % 26u;
    out.push_back(static_cast<char>('A' + rem));
    n = (n - 1u) / 26u;
  }
  std::reverse(out.begin(), out.end());
  return out;
}

// Appends XML 1.0 escaped text (`&`, `<`, `>`, `"`, `'`) while stripping
// illegal XML 1.0 control characters (`< 0x20` except `\t`, `\n`, `\r`).
void AppendXmlEscaped(std::string_view sv, std::string* out) {
  for (unsigned char ch : sv) {
    switch (ch) {
      case '&':
        out->append("&amp;");
        break;
      case '<':
        out->append("&lt;");
        break;
      case '>':
        out->append("&gt;");
        break;
      case '"':
        out->append("&quot;");
        break;
      case '\'':
        out->append("&apos;");
        break;
      default:
        if (ch < 0x20u && ch != '\t' && ch != '\n' && ch != '\r') {
          // XML 1.0 forbids NUL and low control chars; replace safely.
          out->push_back(' ');
        } else {
          out->push_back(static_cast<char>(ch));
        }
        break;
    }
  }
}

// Detects whether an Excel custom number format code represents a date/time
// value by scanning outside `"..."` literals, `[...]` locale/color tags, and
// backslash escapes for unquoted `y`, `m`, `d`, `h`, or `s` tokens.
bool IsExcelDateTimeFormatCode(std::string_view fmt_code) noexcept {
  bool in_quotes = false;
  bool in_brackets = false;
  for (size_t i = 0; i < fmt_code.size(); ++i) {
    const char ch = fmt_code[i];
    if (ch == '\\' && !in_quotes && !in_brackets) {
      ++i;
      continue;
    }
    if (ch == '"' && !in_brackets) {
      in_quotes = !in_quotes;
      continue;
    }
    if (in_quotes) {
      continue;
    }
    if (ch == '[') {
      in_brackets = true;
      continue;
    }
    if (ch == ']') {
      in_brackets = false;
      continue;
    }
    if (in_brackets) {
      continue;
    }
    const char low =
        static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (low == 'y' || low == 'm' || low == 'd' || low == 'h' || low == 's') {
      return true;
    }
  }
  return false;
}

bool IsBuiltInExcelDateNumFmtId(int num_fmt_id) noexcept {
  return (num_fmt_id >= 14 && num_fmt_id <= 22) ||
         (num_fmt_id >= 45 && num_fmt_id <= 47);
}

// Converts an Excel serial number into PostgreSQL epoch (`2000-01-01`) days
// and microseconds since midnight.
bool ExcelSerialToPgDateTime(double serial, bool date1904, int32_t* out_pg_days,
                             int64_t* out_pg_usec) noexcept {
  if (!std::isfinite(serial)) {
    return false;
  }
  const double day_floor = std::floor(serial);
  // Guard strictly BEFORE `static_cast<int64_t>(day_floor)` and `pg_days *
  // kUsecsPerDay` to prevent both float-to-int and signed `int64_t` overflow UB
  // (`100'000'000 * 86'400'000'000 = 8.64e18 < INT64_MAX = 9.22e18`).
  constexpr double kMaxSafeSerialDays = 100'000'000.0;
  if (day_floor < -kMaxSafeSerialDays || day_floor > kMaxSafeSerialDays) {
    return false;
  }
  const double frac = serial - day_floor;
  int64_t day = static_cast<int64_t>(day_floor);
  int64_t usec_in_day = static_cast<int64_t>(
      std::llround(frac * static_cast<double>(kUsecsPerDay)));
  if (usec_in_day >= kUsecsPerDay) {
    usec_in_day -= kUsecsPerDay;
    ++day;
  } else if (usec_in_day < 0) {
    usec_in_day += kUsecsPerDay;
    --day;
  }

  int64_t pg_days = 0;
  if (date1904) {
    pg_days = day - kExcel1904ToPgEpochDays;
  } else {
    // Adjust for Excel's Lotus 1-2-3 leap-year bug (phantom 1900-02-29 = 60).
    pg_days = (day < 60) ? (day - (kExcel1900ToPgEpochDays - 1LL))
                         : (day - kExcel1900ToPgEpochDays);
  }

  if (pg_days < std::numeric_limits<int32_t>::min() ||
      pg_days > std::numeric_limits<int32_t>::max()) {
    return false;
  }

  if (out_pg_days != nullptr) {
    *out_pg_days = static_cast<int32_t>(pg_days);
  }
  if (out_pg_usec != nullptr) {
    constexpr int64_t kMaxUsecDays =
        (std::numeric_limits<int64_t>::max() / kUsecsPerDay) - 1LL;
    if (pg_days < -kMaxUsecDays || pg_days > kMaxUsecDays) {
      return false;
    }
    *out_pg_usec = pg_days * kUsecsPerDay + usec_in_day;
  }
  return true;
}

double PgDateToExcelSerial(int32_t pg_days) noexcept {
  const int64_t serial =
      static_cast<int64_t>(pg_days) + kExcel1900ToPgEpochDays;
  return static_cast<double>(serial < 61 ? (serial - 1LL) : serial);
}

double PgTimestampToExcelSerial(int64_t pg_usec) noexcept {
  int64_t days = pg_usec / kUsecsPerDay;
  int64_t rem = pg_usec % kUsecsPerDay;
  if (rem < 0) {
    rem += kUsecsPerDay;
    --days;
  }
  const double base = PgDateToExcelSerial(static_cast<int32_t>(days));
  return base + (static_cast<double>(rem) / static_cast<double>(kUsecsPerDay));
}

// Streams an entry from `za` through `expat` in bounded `64 KiB` chunks while
// enforcing the cumulative decompressed byte cap `budget_remaining` (protects
// against zip-bomb OOM).
Status ParseZipXmlEntry(zip_t* za, const std::string& entry_name,
                        XML_Parser parser, uint64_t* budget_remaining,
                        const Status* abort_status) {
  UniqueZipFile zf(zip_fopen(za, entry_name.c_str(), 0));
  if (!zf) {
    return Status::Errorf(SqlState::BAD_COPY_FILE_FORMAT,
                          "XLSX archive missing required entry '{}'",
                          entry_name);
  }

  std::array<char, kXmlReadChunkBytes> buf{};
  for (;;) {
    const zip_int64_t n = zip_fread(zf.get(), buf.data(), buf.size());
    if (n < 0) {
      return Status::Errorf(SqlState::BAD_COPY_FILE_FORMAT,
                            "XLSX failed reading archive entry '{}'",
                            entry_name);
    }
    if (n == 0) {
      break;
    }

    const uint64_t u_n = static_cast<uint64_t>(n);
    if (budget_remaining != nullptr) {
      if (u_n > *budget_remaining) {
        return Status::Error(
            SqlState::OUT_OF_MEMORY,
            "XLSX decompressed XML exceeds --copy-max-xlsx-bytes limit");
      }
      *budget_remaining -= u_n;
    }

    if (XML_Parse(parser, buf.data(), static_cast<int>(n), /*isFinal=*/0) ==
        XML_STATUS_ERROR) {
      if (abort_status != nullptr && !abort_status->ok()) {
        return *abort_status;
      }
      return Status::Errorf(SqlState::BAD_COPY_FILE_FORMAT,
                            "XLSX malformed XML in '{}': {}", entry_name,
                            XML_ErrorString(XML_GetErrorCode(parser)));
    }
    if (abort_status != nullptr && !abort_status->ok()) {
      return *abort_status;
    }
  }

  if (XML_Parse(parser, "", 0, /*isFinal=*/1) == XML_STATUS_ERROR) {
    if (abort_status != nullptr && !abort_status->ok()) {
      return *abort_status;
    }
    return Status::Errorf(SqlState::BAD_COPY_FILE_FORMAT,
                          "XLSX malformed XML EOF in '{}': {}", entry_name,
                          XML_ErrorString(XML_GetErrorCode(parser)));
  }
  if (abort_status != nullptr && !abort_status->ok()) {
    return *abort_status;
  }
  return Status::Ok();
}

// Registers an `expat` entity-declaration callback that immediately aborts
// parsing on any XML `<!ENTITY>` / DTD declaration, preventing billion-laughs
// entity expansion amplification inside crafted `.xlsx` XML entries.
template <typename StateT>
void InstallAntiEntityGuard(XML_Parser parser) noexcept {
  XML_SetEntityDeclHandler(
      parser, [](void* ud, const XML_Char* /*entity_name*/, int /*is_param*/,
                 const XML_Char* /*value*/, int /*value_len*/,
                 const XML_Char* /*base*/, const XML_Char* /*sys_id*/,
                 const XML_Char* /*pub_id*/, const XML_Char* /*notation*/) {
        auto* st = static_cast<StateT*>(ud);
        if (st->error.ok()) {
          st->error = Status::Error(
              SqlState::BAD_COPY_FILE_FORMAT,
              "XML DTD entity declarations are not permitted in XLSX input");
        }
        XML_StopParser(st->parser, XML_FALSE);
      });
}

// -----------------------------------------------------------------------------
// Workbook, Relationships, Styles & SharedStrings SAX Parsers
// -----------------------------------------------------------------------------

struct WorkbookSheetInfo {
  std::string name;
  std::string rel_id;
};

struct WorkbookMeta {
  bool date1904 = false;
  std::vector<WorkbookSheetInfo> sheets;
};

Result<WorkbookMeta> ParseWorkbookXml(zip_t* za, uint64_t* budget) {
  struct WorkbookState {
    WorkbookMeta meta;
    XML_Parser parser = nullptr;
    Status error = Status::Ok();
  } state;

  UniqueXmlParser parser(XML_ParserCreate(nullptr));
  state.parser = parser.get();
  XML_SetUserData(parser.get(), &state);
  InstallAntiEntityGuard<WorkbookState>(parser.get());
  XML_SetStartElementHandler(
      parser.get(), [](void* ud, const XML_Char* name, const XML_Char** atts) {
        auto* st = static_cast<WorkbookState*>(ud);
        const std::string_view local = LocalXmlName(name);
        if (local == "workbookPr") {
          if (auto d1904 = FindXmlAttr(atts, "date1904");
              d1904.has_value() &&
              (*d1904 == "1" || AsciiEqualsIgnoreCase(*d1904, "true"))) {
            st->meta.date1904 = true;
          }
        } else if (local == "sheet") {
          WorkbookSheetInfo info;
          if (auto sname = FindXmlAttr(atts, "name"); sname.has_value()) {
            info.name = std::string(*sname);
          }
          if (auto rid = FindXmlAttr(atts, "id"); rid.has_value()) {
            info.rel_id = std::string(*rid);
          }
          if (!info.rel_id.empty()) {
            st->meta.sheets.push_back(std::move(info));
          }
        }
      });

  if (Status st = ParseZipXmlEntry(za, "xl/workbook.xml", parser.get(), budget,
                                   &state.error);
      !st.ok()) {
    return st;
  }
  return state.meta;
}

Result<std::unordered_map<std::string, std::string>> ParseWorkbookRelsXml(
    zip_t* za, uint64_t* budget) {
  struct RelsState {
    std::unordered_map<std::string, std::string> rels;
    XML_Parser parser = nullptr;
    Status error = Status::Ok();
  } state;

  UniqueXmlParser parser(XML_ParserCreate(nullptr));
  state.parser = parser.get();
  XML_SetUserData(parser.get(), &state);
  InstallAntiEntityGuard<RelsState>(parser.get());
  XML_SetStartElementHandler(
      parser.get(), [](void* ud, const XML_Char* name, const XML_Char** atts) {
        auto* st = static_cast<RelsState*>(ud);
        if (LocalXmlName(name) == "Relationship") {
          auto id = FindXmlAttr(atts, "Id");
          auto target = FindXmlAttr(atts, "Target");
          if (id.has_value() && target.has_value()) {
            st->rels.emplace(std::string(*id), std::string(*target));
          }
        }
      });

  if (Status st = ParseZipXmlEntry(za, "xl/_rels/workbook.xml.rels",
                                   parser.get(), budget, &state.error);
      !st.ok()) {
    return st;
  }
  return state.rels;
}

Result<std::vector<bool>> ParseStylesDateTable(zip_t* za, uint64_t* budget) {
  if (zip_name_locate(za, "xl/styles.xml", 0) < 0) {
    return std::vector<bool>{};
  }

  struct StyleState {
    std::unordered_map<int, bool> custom_numfmt_is_date;
    bool in_cell_xfs = false;
    std::vector<bool> xf_is_date;
    XML_Parser parser = nullptr;
    Status error = Status::Ok();
  } state;

  UniqueXmlParser parser(XML_ParserCreate(nullptr));
  state.parser = parser.get();
  XML_SetUserData(parser.get(), &state);
  InstallAntiEntityGuard<StyleState>(parser.get());
  XML_SetStartElementHandler(parser.get(), [](void* ud, const XML_Char* name,
                                              const XML_Char** atts) {
    auto* st = static_cast<StyleState*>(ud);
    const std::string_view local = LocalXmlName(name);
    if (local == "numFmt") {
      auto id_sv = FindXmlAttr(atts, "numFmtId");
      auto code_sv = FindXmlAttr(atts, "formatCode");
      if (id_sv.has_value() && code_sv.has_value()) {
        int id = 0;
        auto [ptr, ec] =
            std::from_chars(id_sv->data(), id_sv->data() + id_sv->size(), id);
        if (ec == std::errc{} && ptr == id_sv->data() + id_sv->size()) {
          st->custom_numfmt_is_date[id] = IsExcelDateTimeFormatCode(*code_sv);
        }
      }
    } else if (local == "cellXfs") {
      st->in_cell_xfs = true;
    } else if (local == "xf" && st->in_cell_xfs) {
      bool is_date = false;
      if (auto id_sv = FindXmlAttr(atts, "numFmtId"); id_sv.has_value()) {
        int id = 0;
        auto [ptr, ec] =
            std::from_chars(id_sv->data(), id_sv->data() + id_sv->size(), id);
        if (ec == std::errc{} && ptr == id_sv->data() + id_sv->size()) {
          if (IsBuiltInExcelDateNumFmtId(id)) {
            is_date = true;
          } else if (auto it = st->custom_numfmt_is_date.find(id);
                     it != st->custom_numfmt_is_date.end()) {
            is_date = it->second;
          }
        }
      }
      st->xf_is_date.push_back(is_date);
    }
  });
  XML_SetEndElementHandler(parser.get(), [](void* ud, const XML_Char* name) {
    auto* st = static_cast<StyleState*>(ud);
    if (LocalXmlName(name) == "cellXfs") {
      st->in_cell_xfs = false;
    }
  });

  if (Status st = ParseZipXmlEntry(za, "xl/styles.xml", parser.get(), budget,
                                   &state.error);
      !st.ok()) {
    return st;
  }
  return state.xf_is_date;
}

Result<std::vector<std::string>> ParseSharedStringsXml(zip_t* za,
                                                       uint64_t* budget,
                                                       uint64_t max_bytes) {
  std::vector<std::string> out;
  if (zip_name_locate(za, "xl/sharedStrings.xml", 0) < 0) {
    return out;
  }

  struct SharedState {
    std::vector<std::string>* strings = nullptr;
    bool in_si = false;
    bool in_t = false;
    bool in_rph = false;  // Skip phonetic runs (`<rPh>`).
    std::string current;
    uint64_t total_bytes = 0;
    uint64_t max_bytes = 0;
    Status error = Status::Ok();
    XML_Parser parser = nullptr;
  } state;
  state.strings = &out;
  state.max_bytes = max_bytes;

  UniqueXmlParser parser(XML_ParserCreate(nullptr));
  state.parser = parser.get();
  XML_SetUserData(parser.get(), &state);
  InstallAntiEntityGuard<SharedState>(parser.get());
  XML_SetStartElementHandler(
      parser.get(), [](void* ud, const XML_Char* name, const XML_Char** /*a*/) {
        auto* st = static_cast<SharedState*>(ud);
        const std::string_view local = LocalXmlName(name);
        if (local == "si") {
          st->in_si = true;
          st->current.clear();
        } else if (local == "rPh") {
          st->in_rph = true;
        } else if (local == "t" && st->in_si && !st->in_rph) {
          st->in_t = true;
        }
      });
  XML_SetCharacterDataHandler(
      parser.get(), [](void* ud, const XML_Char* data, int len) {
        auto* st = static_cast<SharedState*>(ud);
        if (!st->in_t || len <= 0 || !st->error.ok()) {
          return;
        }
        st->total_bytes += static_cast<uint64_t>(len);
        if (st->total_bytes > st->max_bytes) {
          st->error = Status::Error(
              SqlState::OUT_OF_MEMORY,
              "XLSX sharedStrings.xml exceeds --copy-max-xlsx-bytes limit");
          XML_StopParser(st->parser, XML_FALSE);
          return;
        }
        st->current.append(data, static_cast<size_t>(len));
      });
  XML_SetEndElementHandler(parser.get(), [](void* ud, const XML_Char* name) {
    auto* st = static_cast<SharedState*>(ud);
    const std::string_view local = LocalXmlName(name);
    if (local == "t") {
      st->in_t = false;
    } else if (local == "rPh") {
      st->in_rph = false;
    } else if (local == "si" && st->in_si) {
      st->in_si = false;
      st->strings->push_back(std::move(st->current));
      st->current.clear();
    }
  });

  if (Status st = ParseZipXmlEntry(za, "xl/sharedStrings.xml", parser.get(),
                                   budget, &state.error);
      !st.ok()) {
    return st;
  }
  return out;
}

// -----------------------------------------------------------------------------
// Excel Cell -> Typed RockSQL Value Conversion
// -----------------------------------------------------------------------------

enum class XlsxCellKind : uint8_t {
  EMPTY,
  NUMBER,
  STRING,
  BOOL,
  ERROR,
};

struct RawXlsxCell {
  XlsxCellKind kind = XlsxCellKind::EMPTY;
  std::string text;
  bool is_date_style = false;
};

Result<Value> ConvertXlsxCellToValue(const RawXlsxCell& cell,
                                     const LogicalType& target_type,
                                     bool date1904, const TimeZoneSpec* tz) {
  if (cell.kind == XlsxCellKind::EMPTY) {
    return Value::Null(target_type);
  }

  if (cell.kind == XlsxCellKind::ERROR) {
    return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                          "Excel cell contains error value '{}'", cell.text);
  }

  if (cell.kind == XlsxCellKind::BOOL) {
    const bool b =
        (cell.text == "1" || AsciiEqualsIgnoreCase(cell.text, "true"));
    if (target_type.id == TypeId::BOOLEAN) {
      return Value::MakeBool(b);
    }
    if (target_type.id == TypeId::TEXT) {
      return Value::MakeText(b ? "true" : "false");
    }
    return Value::ParseFromText(target_type, b ? "true" : "false", tz);
  }

  if (cell.kind == XlsxCellKind::NUMBER) {
    if (cell.text.empty()) {
      return Value::Null(target_type);
    }

    // Handle Excel serial date / timestamp values when target is temporal OR
    // when cell style explicitly designates a date/time format into TEXT.
    if (target_type.id == TypeId::DATE || target_type.id == TypeId::TIMESTAMP ||
        target_type.id == TypeId::TIMESTAMPTZ ||
        (target_type.id == TypeId::TEXT && cell.is_date_style)) {
      auto d_res =
          Value::ParseFromText(LogicalType{TypeId::FLOAT8}, cell.text, tz);
      if (!d_res.ok()) {
        return d_res.status();
      }
      int32_t pg_days = 0;
      int64_t pg_usec = 0;
      if (!ExcelSerialToPgDateTime(d_res.value().GetFloat8(), date1904,
                                   &pg_days, &pg_usec)) {
        return Status::Errorf(SqlState::DATETIME_FIELD_OVERFLOW,
                              "Excel serial '{}' out of date/timestamp range",
                              cell.text);
      }
      if (target_type.id == TypeId::DATE) {
        return Value::MakeDate(pg_days);
      }
      if (target_type.id == TypeId::TIMESTAMP) {
        return Value::MakeTimestamp(pg_usec);
      }
      if (target_type.id == TypeId::TIMESTAMPTZ) {
        return Value::MakeTimestamp(pg_usec).CastTo(target_type, tz);
      }
      // `TEXT` target with Excel date style: emit ISO date or timestamp text.
      const double serial = d_res.value().GetFloat8();
      const bool has_time = (std::abs(serial - std::floor(serial)) > 1e-9);
      return Value::MakeText(has_time
                                 ? Value::MakeTimestamp(pg_usec).ToPgText(tz)
                                 : Value::MakeDate(pg_days).ToPgText(tz));
    }

    if (target_type.id == TypeId::INT4 || target_type.id == TypeId::INT8) {
      // Fast path for exact integer literals; fallback to finite integral
      // double (e.g. Excel writing `"42.0"` or `"1e3"`).
      auto direct = Value::ParseFromText(target_type, cell.text, tz);
      if (direct.ok()) {
        return direct;
      }
      auto f_res =
          Value::ParseFromText(LogicalType{TypeId::FLOAT8}, cell.text, tz);
      if (!f_res.ok()) {
        return direct.status();
      }
      const double d = f_res.value().GetFloat8();
      if (!std::isfinite(d) || std::floor(d) != d) {
        return direct.status();
      }
      if (target_type.id == TypeId::INT4) {
        if (d < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
            d > static_cast<double>(std::numeric_limits<int32_t>::max())) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "Excel numeric value out of range for INT4");
        }
        return Value::MakeInt4(static_cast<int32_t>(d));
      }
      if (d < -9007199254740992.0 || d > 9007199254740992.0) {
        return direct.status();
      }
      return Value::MakeInt8(static_cast<int64_t>(d));
    }

    if (target_type.id == TypeId::BOOLEAN) {
      auto f_res =
          Value::ParseFromText(LogicalType{TypeId::FLOAT8}, cell.text, tz);
      if (f_res.ok()) {
        const double d = f_res.value().GetFloat8();
        if (d == 0.0) {
          return Value::MakeBool(false);
        }
        if (d == 1.0) {
          return Value::MakeBool(true);
        }
      }
    }

    return Value::ParseFromText(target_type, cell.text, tz);
  }

  // `XlsxCellKind::STRING`: parse text directly into target column type.
  if (target_type.id != TypeId::TEXT && cell.text.empty()) {
    return Value::Null(target_type);
  }
  return Value::ParseFromText(target_type, cell.text, tz);
}

// =============================================================================
// CopyXlsxReader
// =============================================================================

class CopyXlsxReader final : public CopyRowReader {
 public:
  CopyXlsxReader(fs::path path, bool own_staging_file,
                 std::vector<CopyColumnSpec> columns, CopyOptions options,
                 const TimeZoneSpec* tz, uint64_t max_xlsx_bytes)
      : path_(std::move(path)),
        own_staging_file_(own_staging_file),
        columns_(std::move(columns)),
        options_(std::move(options)),
        tz_(tz),
        max_xlsx_bytes_(max_xlsx_bytes) {}

  ~CopyXlsxReader() noexcept override {
    if (staging_out_.is_open()) {
      staging_out_.close();
    }
    if (own_staging_file_ && !path_.empty()) {
      std::error_code ec;
      fs::remove(path_, ec);
    }
  }

  Status Feed(std::string_view bytes,
              const CopyRowCallback& /*on_row*/) override {
    if (!own_staging_file_ || bytes.empty()) {
      return Status::Ok();
    }
    if (bytes.size() > max_xlsx_bytes_ - staged_bytes_) {
      return Status::Errorf(
          SqlState::OUT_OF_MEMORY,
          "XLSX COPY input exceeds --copy-max-xlsx-bytes limit ({} bytes)",
          max_xlsx_bytes_);
    }
    if (!staging_out_.is_open()) {
      staging_out_.open(path_, std::ios::binary | std::ios::trunc);
      if (!staging_out_.is_open()) {
        return Status::Errorf(SqlState::IO_ERROR,
                              "failed to open temporary XLSX staging file '{}'",
                              path_.string());
      }
    }
    staging_out_.write(bytes.data(),
                       static_cast<std::streamsize>(bytes.size()));
    if (!staging_out_) {
      return Status::Error(SqlState::IO_ERROR,
                           "failed writing to temporary XLSX staging file");
    }
    staged_bytes_ += bytes.size();
    return Status::Ok();
  }

  Status Finish(const CopyRowCallback& on_row) override {
    if (own_staging_file_) {
      if (staging_out_.is_open()) {
        staging_out_.flush();
        const bool flush_ok = staging_out_.good();
        staging_out_.close();
        if (!flush_ok) {
          return Status::Error(SqlState::IO_ERROR,
                               "failed flushing temporary XLSX staging file");
        }
      }
      if (staged_bytes_ == 0) {
        return Status::Error(SqlState::BAD_COPY_FILE_FORMAT,
                             "XLSX COPY input is empty");
      }
    }

    int zip_err = 0;
    UniqueZip za(zip_open(path_.c_str(), ZIP_RDONLY, &zip_err));
    if (!za) {
      zip_error_t ze;
      zip_error_init_with_code(&ze, zip_err);
      const std::string err_str = zip_error_strerror(&ze);
      zip_error_fini(&ze);
      return Status::Errorf(SqlState::BAD_COPY_FILE_FORMAT,
                            "invalid XLSX archive: {}", err_str);
    }

    // Allow generous but strictly bounded cumulative XML decompression
    // (4x `max_xlsx_bytes_`, preventing multi-GB zip bombs).
    uint64_t xml_budget =
        (max_xlsx_bytes_ <= std::numeric_limits<uint64_t>::max() / 4u)
            ? (max_xlsx_bytes_ * 4u)
            : std::numeric_limits<uint64_t>::max();

    auto wb_res = ParseWorkbookXml(za.get(), &xml_budget);
    if (!wb_res.ok()) {
      return wb_res.status();
    }
    const WorkbookMeta& wb = wb_res.value();
    if (wb.sheets.empty()) {
      return Status::Error(SqlState::BAD_COPY_FILE_FORMAT,
                           "XLSX workbook contains no worksheets");
    }

    auto rels_res = ParseWorkbookRelsXml(za.get(), &xml_budget);
    if (!rels_res.ok()) {
      return rels_res.status();
    }
    const auto& rels = rels_res.value();

    // Select worksheet by `SHEET` name or 1-based index (default: sheet 1).
    const WorkbookSheetInfo* selected = nullptr;
    if (options_.sheet_name.has_value()) {
      for (const WorkbookSheetInfo& s : wb.sheets) {
        if (s.name == *options_.sheet_name) {
          selected = &s;
          break;
        }
      }
      if (selected == nullptr) {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "XLSX worksheet '{}' not found in workbook",
                              *options_.sheet_name);
      }
    } else if (options_.sheet_index.has_value()) {
      const size_t idx = static_cast<size_t>(*options_.sheet_index - 1);
      if (idx >= wb.sheets.size()) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "XLSX worksheet index {} out of range (workbook has {} sheets)",
            *options_.sheet_index, wb.sheets.size());
      }
      selected = &wb.sheets[idx];
    } else {
      selected = &wb.sheets[0];
    }

    auto rel_it = rels.find(selected->rel_id);
    if (rel_it == rels.end()) {
      return Status::Errorf(SqlState::BAD_COPY_FILE_FORMAT,
                            "XLSX missing relationship '{}' for worksheet '{}'",
                            selected->rel_id, selected->name);
    }
    auto target_res = NormalizeWorkbookTargetPath(rel_it->second);
    if (!target_res.ok()) {
      return target_res.status();
    }

    auto styles_res = ParseStylesDateTable(za.get(), &xml_budget);
    if (!styles_res.ok()) {
      return styles_res.status();
    }
    const std::vector<bool> xf_is_date = std::move(styles_res).value();
    auto ss_res = ParseSharedStringsXml(za.get(), &xml_budget, max_xlsx_bytes_);
    if (!ss_res.ok()) {
      return ss_res.status();
    }
    const std::vector<std::string>& shared_strings = ss_res.value();

    // Stream the selected worksheet XML row-by-row via `expat`.
    struct SheetStreamState {
      CopyXlsxReader* owner = nullptr;
      const CopyRowCallback* on_row = nullptr;
      const std::vector<std::string>* shared_strings = nullptr;
      const std::vector<bool>* xf_is_date = nullptr;
      bool date1904 = false;
      XML_Parser parser = nullptr;

      bool in_row = false;
      bool in_cell = false;
      bool in_v = false;
      bool in_is = false;
      bool in_t = false;
      bool in_rph = false;
      size_t next_col_idx = 0;
      size_t cur_col_idx = 0;
      bool cur_col_overflow = false;
      size_t max_col_count_seen = 0;
      std::string cur_cell_type;
      bool cur_cell_is_date = false;
      std::string cur_text;
      std::vector<RawXlsxCell> row_cells;
      bool header_consumed = false;
      uint64_t row_no = 0;
      Status error = Status::Ok();
    } st;
    st.owner = this;
    st.on_row = &on_row;
    st.shared_strings = &shared_strings;
    st.xf_is_date = &xf_is_date;
    st.date1904 = wb.date1904;

    UniqueXmlParser parser(XML_ParserCreate(nullptr));
    st.parser = parser.get();
    XML_SetUserData(parser.get(), &st);
    InstallAntiEntityGuard<SheetStreamState>(parser.get());

    XML_SetStartElementHandler(parser.get(), [](void* ud, const XML_Char* name,
                                                const XML_Char** atts) {
      auto* s = static_cast<SheetStreamState*>(ud);
      if (!s->error.ok()) {
        return;
      }
      const std::string_view local = LocalXmlName(name);
      if (local == "row") {
        s->in_row = true;
        s->next_col_idx = 0;
        s->max_col_count_seen = 0;
        s->row_cells.clear();
      } else if (local == "c" && s->in_row) {
        s->in_cell = true;
        s->cur_col_overflow = false;
        s->cur_text.clear();
        if (auto r = FindXmlAttr(atts, "r"); r.has_value()) {
          if (auto parsed_col = ParseExcelColumnIndex(*r);
              parsed_col.has_value()) {
            s->cur_col_idx = *parsed_col;
          } else {
            s->cur_col_overflow = true;
            s->cur_col_idx = kMaxExcelColumnIndex + 1u;
          }
        } else {
          s->cur_col_idx = s->next_col_idx;
        }
        s->next_col_idx = s->cur_col_idx + 1u;

        if (auto t = FindXmlAttr(atts, "t"); t.has_value()) {
          s->cur_cell_type = std::string(*t);
        } else {
          s->cur_cell_type.clear();
        }

        s->cur_cell_is_date = false;
        if (auto style_sv = FindXmlAttr(atts, "s"); style_sv.has_value()) {
          size_t style_idx = 0;
          auto [ptr, ec] = std::from_chars(
              style_sv->data(), style_sv->data() + style_sv->size(), style_idx);
          if (ec == std::errc{} && ptr == style_sv->data() + style_sv->size() &&
              style_idx < s->xf_is_date->size()) {
            s->cur_cell_is_date = (*s->xf_is_date)[style_idx];
          }
        }
      } else if (local == "v" && s->in_cell) {
        s->in_v = true;
        s->cur_text.clear();
      } else if (local == "is" && s->in_cell) {
        s->in_is = true;
        s->in_rph = false;
        s->cur_text.clear();
      } else if (local == "rPh" && s->in_is) {
        s->in_rph = true;
      } else if (local == "t" && s->in_is && !s->in_rph) {
        s->in_t = true;
      }
    });

    XML_SetCharacterDataHandler(
        parser.get(), [](void* ud, const XML_Char* data, int len) {
          auto* s = static_cast<SheetStreamState*>(ud);
          if ((s->in_v || s->in_t) && len > 0 && s->error.ok()) {
            const size_t add = static_cast<size_t>(len);
            if (add > s->owner->max_xlsx_bytes_ ||
                s->cur_text.size() > s->owner->max_xlsx_bytes_ - add) {
              s->error = Status::Error(
                  SqlState::OUT_OF_MEMORY,
                  "XLSX cell text exceeds --copy-max-xlsx-bytes limit");
              XML_StopParser(s->parser, XML_FALSE);
              return;
            }
            s->cur_text.append(data, add);
          }
        });

    XML_SetEndElementHandler(parser.get(), [](void* ud, const XML_Char* name) {
      auto* s = static_cast<SheetStreamState*>(ud);
      if (!s->error.ok()) {
        return;
      }
      const std::string_view local = LocalXmlName(name);
      if (local == "v") {
        s->in_v = false;
      } else if (local == "t") {
        s->in_t = false;
      } else if (local == "rPh") {
        s->in_rph = false;
      } else if (local == "is") {
        s->in_is = false;
        s->in_rph = false;
      } else if (local == "c" && s->in_cell) {
        s->in_cell = false;
        RawXlsxCell cell;
        cell.is_date_style = s->cur_cell_is_date;
        if (s->cur_cell_type == "s") {
          size_t idx = 0;
          auto [ptr, ec] = std::from_chars(
              s->cur_text.data(), s->cur_text.data() + s->cur_text.size(), idx);
          if (ec == std::errc{} &&
              ptr == s->cur_text.data() + s->cur_text.size() &&
              idx < s->shared_strings->size()) {
            cell.kind = XlsxCellKind::STRING;
            cell.text = (*s->shared_strings)[idx];
          } else {
            cell.kind = XlsxCellKind::ERROR;
            cell.text = "invalid shared string index";
          }
        } else if (s->cur_cell_type == "inlineStr" ||
                   s->cur_cell_type == "str" || s->cur_cell_type == "d") {
          cell.kind = XlsxCellKind::STRING;
          cell.text = std::move(s->cur_text);
        } else if (s->cur_cell_type == "b") {
          cell.kind = XlsxCellKind::BOOL;
          cell.text = std::move(s->cur_text);
        } else if (s->cur_cell_type == "e") {
          cell.kind = XlsxCellKind::ERROR;
          cell.text = std::move(s->cur_text);
        } else {
          if (!s->cur_text.empty()) {
            cell.kind = XlsxCellKind::NUMBER;
            cell.text = std::move(s->cur_text);
          }
        }

        if (cell.kind != XlsxCellKind::EMPTY) {
          const size_t expected_cols = s->owner->columns_.size();
          if (s->cur_col_overflow || s->cur_col_idx >= expected_cols) {
            // Track column overflow in O(1) RAM without resizing `row_cells`
            // past `expected_cols` (prevents `r="ZZZZ1"` vector amplification).
            s->max_col_count_seen =
                std::max(s->max_col_count_seen,
                         s->cur_col_overflow ? (kMaxExcelColumnIndex + 2u)
                                             : (s->cur_col_idx + 1u));
          } else {
            if (s->cur_col_idx >= s->row_cells.size()) {
              s->row_cells.resize(s->cur_col_idx + 1u);
            }
            s->row_cells[s->cur_col_idx] = std::move(cell);
            s->max_col_count_seen =
                std::max(s->max_col_count_seen, s->cur_col_idx + 1u);
          }
        }
      } else if (local == "row" && s->in_row) {
        s->in_row = false;
        // Trim trailing empty cells; skip completely blank worksheet rows.
        while (!s->row_cells.empty() &&
               s->row_cells.back().kind == XlsxCellKind::EMPTY) {
          s->row_cells.pop_back();
        }
        const size_t effective_col_count =
            std::max(s->row_cells.size(), s->max_col_count_seen);
        if (effective_col_count == 0) {
          return;
        }

        ++s->row_no;
        if (s->owner->options_.header != CopyHeaderMode::NONE &&
            !s->header_consumed) {
          s->header_consumed = true;
          if (s->owner->options_.header == CopyHeaderMode::MATCH) {
            if (effective_col_count != s->owner->columns_.size()) {
              s->error = Status::Errorf(SqlState::BAD_COPY_FILE_FORMAT,
                                        "COPY HEADER MATCH failed: header has "
                                        "{} columns, expected {}",
                                        effective_col_count,
                                        s->owner->columns_.size());
              XML_StopParser(s->parser, XML_FALSE);
              return;
            }
            std::vector<std::string> hdrs;
            hdrs.reserve(s->row_cells.size());
            for (const RawXlsxCell& c : s->row_cells) {
              hdrs.push_back(c.text);
            }
            if (Status hst = ValidateMatchedHeader(s->owner->columns_, hdrs);
                !hst.ok()) {
              s->error = std::move(hst);
              XML_StopParser(s->parser, XML_FALSE);
            }
          }
          return;
        }

        const size_t ncols = s->owner->columns_.size();
        if (effective_col_count > ncols) {
          if (s->owner->options_.on_error == CopyOnError::IGNORE) {
            ++s->owner->rows_skipped_;
            return;
          }
          s->error = Status::Errorf(
              SqlState::BAD_COPY_FILE_FORMAT,
              "COPY XLSX row {}: has {} columns, expected at most {}",
              s->row_no, effective_col_count, ncols);
          XML_StopParser(s->parser, XML_FALSE);
          return;
        }

        ParsedCopyRow row;
        row.values.reserve(ncols);
        row.use_default.assign(ncols, false);

        for (size_t c = 0; c < ncols; ++c) {
          if (c >= s->row_cells.size() ||
              s->row_cells[c].kind == XlsxCellKind::EMPTY) {
            row.values.push_back(Value::Null(s->owner->columns_[c].type));
            continue;
          }
          auto val_res = ConvertXlsxCellToValue(s->row_cells[c],
                                                s->owner->columns_[c].type,
                                                s->date1904, s->owner->tz_);
          if (!val_res.ok()) {
            if (s->owner->options_.on_error == CopyOnError::IGNORE) {
              ++s->owner->rows_skipped_;
              return;
            }
            s->error = Status::Errorf(val_res.status().sql_state(),
                                      "COPY XLSX row {}, column '{}': {}",
                                      s->row_no, s->owner->columns_[c].name,
                                      val_res.status().message());
            XML_StopParser(s->parser, XML_FALSE);
            return;
          }
          row.values.push_back(std::move(val_res).value());
        }

        if (Status cb_st = (*s->on_row)(std::move(row)); !cb_st.ok()) {
          s->error = std::move(cb_st);
          XML_StopParser(s->parser, XML_FALSE);
        }
      }
    });

    return ParseZipXmlEntry(za.get(), target_res.value(), parser.get(),
                            &xml_budget, &st.error);
  }

  uint64_t rows_skipped() const noexcept override { return rows_skipped_; }

 private:
  fs::path path_;
  bool own_staging_file_ = false;
  std::ofstream staging_out_;
  uint64_t staged_bytes_ = 0;

  std::vector<CopyColumnSpec> columns_;
  CopyOptions options_;
  const TimeZoneSpec* tz_ = nullptr;
  uint64_t max_xlsx_bytes_ = 0;
  uint64_t rows_skipped_ = 0;
};

// =============================================================================
// CopyXlsxWriter — Streaming O(1)-RAM OOXML `.xlsx` Exporter
// =============================================================================

Status AddStaticZipEntry(zip_t* za, const char* entry_name,
                         std::string_view content) {
  // Allocate a `malloc` copy owned by `libzip` (`freep = 1`) so the source
  // buffer outlives `AddStaticZipEntry` until `zip_close()` seals the archive.
  void* copy = std::malloc(content.size());
  if (copy == nullptr && !content.empty()) {
    return Status::Error(SqlState::OUT_OF_MEMORY,
                         "failed allocating XLSX archive entry buffer");
  }
  if (!content.empty()) {
    std::memcpy(copy, content.data(), content.size());
  }
  zip_source_t* src =
      zip_source_buffer(za, copy, static_cast<zip_uint64_t>(content.size()),
                        /*freep=*/1);
  if (src == nullptr) {
    std::free(copy);
    return Status::Errorf(SqlState::IO_ERROR,
                          "failed creating XLSX zip source for '{}'",
                          entry_name);
  }
  if (zip_file_add(za, entry_name, src, ZIP_FL_OVERWRITE | ZIP_FL_ENC_UTF_8) <
      0) {
    zip_source_free(src);
    return Status::Errorf(SqlState::IO_ERROR,
                          "failed adding XLSX entry '{}': {}", entry_name,
                          zip_strerror(za));
  }
  return Status::Ok();
}

class CopyXlsxWriter final : public CopyRowWriter {
 public:
  CopyXlsxWriter(fs::path output_xlsx_path, fs::path worksheet_temp_path,
                 std::vector<CopyColumnSpec> columns, CopyOptions options,
                 const TimeZoneSpec* tz)
      : output_xlsx_path_(std::move(output_xlsx_path)),
        worksheet_temp_path_(std::move(worksheet_temp_path)),
        columns_(std::move(columns)),
        options_(std::move(options)),
        tz_(tz) {
    col_letters_.reserve(columns_.size());
    for (size_t i = 0; i < columns_.size(); ++i) {
      col_letters_.push_back(FormatExcelColumnLetters(i));
    }
  }

  ~CopyXlsxWriter() noexcept override {
    if (sheet_out_.is_open()) {
      sheet_out_.close();
    }
    if (!worksheet_temp_path_.empty()) {
      std::error_code ec;
      fs::remove(worksheet_temp_path_, ec);
    }
  }

  Status WriteHeader(std::string* /*out*/) override {
    if (Status st = EnsureSheetOpened(); !st.ok()) {
      return st;
    }
    if (options_.header == CopyHeaderMode::NONE) {
      return Status::Ok();
    }

    ++excel_row_no_;
    row_buf_.clear();
    row_buf_.append("<row r=\"");
    row_buf_.append(std::to_string(excel_row_no_));
    row_buf_.append("\">");
    for (size_t c = 0; c < columns_.size(); ++c) {
      row_buf_.append("<c r=\"");
      row_buf_.append(col_letters_[c]);
      row_buf_.append(std::to_string(excel_row_no_));
      row_buf_.append("\" s=\"1\" t=\"inlineStr\"><is><t>");
      AppendXmlEscaped(columns_[c].name, &row_buf_);
      row_buf_.append("</t></is></c>");
    }
    row_buf_.append("</row>\n");
    return FlushRowBuffer();
  }

  Status WriteRow(std::span<const Value> row, std::string* /*out*/) override {
    if (row.size() != columns_.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "COPY XLSX writer column count mismatch");
    }
    if (Status st = EnsureSheetOpened(); !st.ok()) {
      return st;
    }

    ++excel_row_no_;
    row_buf_.clear();
    row_buf_.append("<row r=\"");
    row_buf_.append(std::to_string(excel_row_no_));
    row_buf_.append("\">");
    const std::string row_str = std::to_string(excel_row_no_);

    for (size_t c = 0; c < row.size(); ++c) {
      const Value& val = row[c];
      if (val.IsNull()) {
        continue;
      }

      const std::string coord = col_letters_[c] + row_str;
      switch (val.Type().id) {
        case TypeId::INT4:
        case TypeId::INT8:
        case TypeId::NUMERIC:
          row_buf_.append("<c r=\"");
          row_buf_.append(coord);
          row_buf_.append("\" t=\"n\"><v>");
          row_buf_.append(val.ToPgText());
          row_buf_.append("</v></c>");
          break;

        case TypeId::FLOAT8: {
          const double d = val.GetFloat8();
          if (std::isfinite(d)) {
            row_buf_.append("<c r=\"");
            row_buf_.append(coord);
            row_buf_.append("\" t=\"n\"><v>");
            row_buf_.append(val.ToPgText());
            row_buf_.append("</v></c>");
          } else {
            AppendInlineStringCell(coord, val.ToPgText());
          }
          break;
        }

        case TypeId::BOOLEAN:
          row_buf_.append("<c r=\"");
          row_buf_.append(coord);
          row_buf_.append("\" t=\"b\"><v>");
          row_buf_.push_back(val.GetBool() ? '1' : '0');
          row_buf_.append("</v></c>");
          break;

        case TypeId::DATE: {
          const double serial = PgDateToExcelSerial(val.GetDate());
          row_buf_.append("<c r=\"");
          row_buf_.append(coord);
          row_buf_.append("\" s=\"2\" t=\"n\"><v>");
          row_buf_.append(fmt::format("{:.0f}", serial));
          row_buf_.append("</v></c>");
          break;
        }

        case TypeId::TIMESTAMP: {
          const double serial = PgTimestampToExcelSerial(val.GetTimestamp());
          row_buf_.append("<c r=\"");
          row_buf_.append(coord);
          row_buf_.append("\" s=\"3\" t=\"n\"><v>");
          row_buf_.append(fmt::format("{:.12f}", serial));
          row_buf_.append("</v></c>");
          break;
        }

        case TypeId::TIMESTAMPTZ: {
          auto local_ts = val.CastTo(LogicalType{TypeId::TIMESTAMP}, tz_);
          if (local_ts.ok() && !local_ts.value().IsNull()) {
            const double serial =
                PgTimestampToExcelSerial(local_ts.value().GetTimestamp());
            row_buf_.append("<c r=\"");
            row_buf_.append(coord);
            row_buf_.append("\" s=\"3\" t=\"n\"><v>");
            row_buf_.append(fmt::format("{:.12f}", serial));
            row_buf_.append("</v></c>");
          } else {
            AppendInlineStringCell(coord, val.ToPgText(tz_));
          }
          break;
        }

        default:
          AppendInlineStringCell(coord, val.ToPgText(tz_));
          break;
      }
    }

    row_buf_.append("</row>\n");
    return FlushRowBuffer();
  }

  Status Finish(std::string* /*out*/) override {
    if (Status st = EnsureSheetOpened(); !st.ok()) {
      return st;
    }

    sheet_out_ << "</sheetData></worksheet>\n";
    sheet_out_.flush();
    if (!sheet_out_) {
      return Status::Error(SqlState::IO_ERROR,
                           "failed finalizing temporary XLSX worksheet XML");
    }
    sheet_out_.close();

    // Create final OOXML `.xlsx` ZIP archive at `output_xlsx_path_`.
    int zip_err = 0;
    zip_t* raw_za = zip_open(output_xlsx_path_.c_str(),
                             ZIP_CREATE | ZIP_TRUNCATE, &zip_err);
    if (raw_za == nullptr) {
      zip_error_t ze;
      zip_error_init_with_code(&ze, zip_err);
      const std::string err_str = zip_error_strerror(&ze);
      zip_error_fini(&ze);
      return Status::Errorf(SqlState::IO_ERROR,
                            "failed creating XLSX archive '{}': {}",
                            output_xlsx_path_.string(), err_str);
    }
    UniqueZip za(raw_za);

    static constexpr std::string_view kContentTypesXml =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<Types "
        "xmlns=\"http://schemas.openxmlformats.org/package/2006/"
        "content-types\">"
        "<Default Extension=\"rels\" "
        "ContentType=\"application/vnd.openxmlformats-package."
        "relationships+xml\"/>"
        "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
        "<Override PartName=\"/xl/workbook.xml\" "
        "ContentType=\"application/vnd.openxmlformats-officedocument."
        "spreadsheetml.sheet.main+xml\"/>"
        "<Override PartName=\"/xl/worksheets/sheet1.xml\" "
        "ContentType=\"application/vnd.openxmlformats-officedocument."
        "spreadsheetml.worksheet+xml\"/>"
        "<Override PartName=\"/xl/styles.xml\" "
        "ContentType=\"application/vnd.openxmlformats-officedocument."
        "spreadsheetml.styles+xml\"/>"
        "</Types>\n";

    static constexpr std::string_view kRootRelsXml =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<Relationships "
        "xmlns=\"http://schemas.openxmlformats.org/package/2006/"
        "relationships\">"
        "<Relationship Id=\"rId1\" "
        "Type=\"http://schemas.openxmlformats.org/officeDocument/2006/"
        "relationships/officeDocument\" Target=\"xl/workbook.xml\"/>"
        "</Relationships>\n";

    static constexpr std::string_view kWorkbookRelsXml =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<Relationships "
        "xmlns=\"http://schemas.openxmlformats.org/package/2006/"
        "relationships\">"
        "<Relationship Id=\"rId1\" "
        "Type=\"http://schemas.openxmlformats.org/officeDocument/2006/"
        "relationships/worksheet\" Target=\"worksheets/sheet1.xml\"/>"
        "<Relationship Id=\"rId2\" "
        "Type=\"http://schemas.openxmlformats.org/officeDocument/2006/"
        "relationships/styles\" Target=\"styles.xml\"/>"
        "</Relationships>\n";

    // Minimal valid styles defining:
    //   xf 0: General
    //   xf 1: Bold header
    //   xf 2: ISO Date (`yyyy-mm-dd`, numFmtId=164)
    //   xf 3: ISO Timestamp (`yyyy-mm-dd hh:mm:ss`, numFmtId=165)
    static constexpr std::string_view kStylesXml =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<styleSheet "
        "xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">"
        "<numFmts count=\"2\">"
        "<numFmt numFmtId=\"164\" formatCode=\"yyyy-mm-dd\"/>"
        "<numFmt numFmtId=\"165\" formatCode=\"yyyy-mm-dd hh:mm:ss\"/>"
        "</numFmts>"
        "<fonts count=\"2\">"
        "<font><sz val=\"11\"/><name val=\"Calibri\"/></font>"
        "<font><b/><sz val=\"11\"/><name val=\"Calibri\"/></font>"
        "</fonts>"
        "<fills count=\"2\">"
        "<fill><patternFill patternType=\"none\"/></fill>"
        "<fill><patternFill patternType=\"gray125\"/></fill>"
        "</fills>"
        "<borders count=\"1\"><border/></borders>"
        "<cellStyleXfs count=\"1\">"
        "<xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\"/>"
        "</cellStyleXfs>"
        "<cellXfs count=\"4\">"
        "<xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\" "
        "xfId=\"0\"/>"
        "<xf numFmtId=\"0\" fontId=\"1\" fillId=\"0\" borderId=\"0\" "
        "xfId=\"0\" applyFont=\"1\"/>"
        "<xf numFmtId=\"164\" fontId=\"0\" fillId=\"0\" borderId=\"0\" "
        "xfId=\"0\" applyNumberFormat=\"1\"/>"
        "<xf numFmtId=\"165\" fontId=\"0\" fillId=\"0\" borderId=\"0\" "
        "xfId=\"0\" applyNumberFormat=\"1\"/>"
        "</cellXfs>"
        "</styleSheet>\n";

    std::string escaped_sheet_name;
    AppendXmlEscaped(options_.sheet_name.value_or("Sheet1"),
                     &escaped_sheet_name);
    const std::string workbook_xml = fmt::format(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<workbook "
        "xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" "
        "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/"
        "relationships\">"
        "<sheets><sheet name=\"{}\" sheetId=\"1\" r:id=\"rId1\"/></sheets>"
        "</workbook>\n",
        escaped_sheet_name);

    if (Status st = AddStaticZipEntry(za.get(), "[Content_Types].xml",
                                      kContentTypesXml);
        !st.ok()) {
      return st;
    }
    if (Status st = AddStaticZipEntry(za.get(), "_rels/.rels", kRootRelsXml);
        !st.ok()) {
      return st;
    }
    if (Status st =
            AddStaticZipEntry(za.get(), "xl/workbook.xml", workbook_xml);
        !st.ok()) {
      return st;
    }
    if (Status st = AddStaticZipEntry(za.get(), "xl/_rels/workbook.xml.rels",
                                      kWorkbookRelsXml);
        !st.ok()) {
      return st;
    }
    if (Status st = AddStaticZipEntry(za.get(), "xl/styles.xml", kStylesXml);
        !st.ok()) {
      return st;
    }

    // Stream the worksheet XML directly from disk into the ZIP archive so
    // exporting large result sets stays strictly `O(1)` in memory.
    zip_source_t* sheet_src =
        zip_source_file(za.get(), worksheet_temp_path_.c_str(), 0, -1);
    if (sheet_src == nullptr) {
      return Status::Errorf(SqlState::IO_ERROR,
                            "failed opening temporary worksheet XML for XLSX: "
                            "{}",
                            zip_strerror(za.get()));
    }
    if (zip_file_add(za.get(), "xl/worksheets/sheet1.xml", sheet_src,
                     ZIP_FL_OVERWRITE | ZIP_FL_ENC_UTF_8) < 0) {
      zip_source_free(sheet_src);
      return Status::Errorf(SqlState::IO_ERROR,
                            "failed adding worksheet XML to XLSX archive: {}",
                            zip_strerror(za.get()));
    }

    // Commit and close the ZIP archive (`zip_close` frees `za` on success;
    // release our RAII guard only on success so failures still `zip_discard`).
    if (zip_close(za.get()) != 0) {
      return Status::Errorf(SqlState::IO_ERROR,
                            "failed sealing XLSX archive '{}': {}",
                            output_xlsx_path_.string(), zip_strerror(za.get()));
    }
    (void)za.release();

    std::error_code ec;
    fs::remove(worksheet_temp_path_, ec);
    return Status::Ok();
  }

 private:
  Status EnsureSheetOpened() {
    if (sheet_opened_) {
      return Status::Ok();
    }
    sheet_out_.open(worksheet_temp_path_, std::ios::binary | std::ios::trunc);
    if (!sheet_out_.is_open()) {
      return Status::Errorf(
          SqlState::IO_ERROR,
          "failed opening temporary XLSX worksheet XML file '{}'",
          worksheet_temp_path_.string());
    }
    sheet_out_
        << "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
           "<worksheet "
           "xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/"
           "main\"><sheetData>\n";
    if (!sheet_out_) {
      return Status::Error(SqlState::IO_ERROR,
                           "failed writing XLSX worksheet header");
    }
    sheet_opened_ = true;
    return Status::Ok();
  }

  void AppendInlineStringCell(std::string_view coord, std::string_view text) {
    row_buf_.append("<c r=\"");
    row_buf_.append(coord);
    row_buf_.append("\" t=\"inlineStr\"><is><t");
    if (!text.empty() &&
        (std::isspace(static_cast<unsigned char>(text.front())) ||
         std::isspace(static_cast<unsigned char>(text.back())))) {
      row_buf_.append(" xml:space=\"preserve\"");
    }
    row_buf_.push_back('>');
    AppendXmlEscaped(text, &row_buf_);
    row_buf_.append("</t></is></c>");
  }

  Status FlushRowBuffer() {
    sheet_out_.write(row_buf_.data(),
                     static_cast<std::streamsize>(row_buf_.size()));
    if (!sheet_out_) {
      return Status::Error(SqlState::IO_ERROR,
                           "failed writing XLSX worksheet row");
    }
    return Status::Ok();
  }

  fs::path output_xlsx_path_;
  fs::path worksheet_temp_path_;
  std::ofstream sheet_out_;
  bool sheet_opened_ = false;
  std::vector<CopyColumnSpec> columns_;
  std::vector<std::string> col_letters_;
  CopyOptions options_;
  const TimeZoneSpec* tz_ = nullptr;
  uint64_t excel_row_no_ = 0;
  std::string row_buf_;
};

}  // namespace

std::unique_ptr<CopyRowReader> CreateXlsxReaderFromFile(
    fs::path xlsx_path, std::vector<CopyColumnSpec> columns,
    CopyOptions options, const TimeZoneSpec* tz, uint64_t max_xlsx_bytes) {
  return std::make_unique<CopyXlsxReader>(
      std::move(xlsx_path), /*own_staging_file=*/false, std::move(columns),
      std::move(options), tz, max_xlsx_bytes);
}

std::unique_ptr<CopyRowReader> CreateXlsxReaderForStream(
    fs::path staging_path, std::vector<CopyColumnSpec> columns,
    CopyOptions options, const TimeZoneSpec* tz, uint64_t max_xlsx_bytes) {
  return std::make_unique<CopyXlsxReader>(
      std::move(staging_path), /*own_staging_file=*/true, std::move(columns),
      std::move(options), tz, max_xlsx_bytes);
}

std::unique_ptr<CopyRowWriter> CreateXlsxWriter(
    fs::path output_xlsx_path, fs::path worksheet_temp_path,
    std::vector<CopyColumnSpec> columns, CopyOptions options,
    const TimeZoneSpec* tz) {
  return std::make_unique<CopyXlsxWriter>(
      std::move(output_xlsx_path), std::move(worksheet_temp_path),
      std::move(columns), std::move(options), tz);
}

}  // namespace rocksql::copy
