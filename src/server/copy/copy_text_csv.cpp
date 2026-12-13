// =============================================================================
// server/copy/copy_text_csv.cpp — Streaming PostgreSQL TEXT & RFC 4180 CSV Codecs
// =============================================================================

#include "server/copy/copy_text_csv.hpp"

#include <fmt/format.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocksql::copy {
namespace {

std::vector<bool> BuildColumnMask(std::span<const CopyColumnSpec> columns,
                                  bool all_flag,
                                  const std::vector<std::string>& col_names) {
  std::vector<bool> mask(columns.size(), all_flag);
  if (all_flag) {
    return mask;
  }
  for (const std::string& name : col_names) {
    for (size_t i = 0; i < columns.size(); ++i) {
      if (AsciiEqualsIgnoreCase(columns[i].name, name)) {
        mask[i] = true;
      }
    }
  }
  return mask;
}

int HexDigitValue(char ch) noexcept {
  if (ch >= '0' && ch <= '9') {
    return ch - '0';
  }
  if (ch >= 'a' && ch <= 'f') {
    return 10 + (ch - 'a');
  }
  if (ch >= 'A' && ch <= 'F') {
    return 10 + (ch - 'A');
  }
  return -1;
}

// Reusable helper stripping a leading 3-byte UTF-8 BOM across arbitrary 1-byte
// `Feed()` splits for `TEXT` and `CSV` streams.
class Utf8BomFilter {
 public:
  // Buffers up to the first 3 bytes; returns the view of bytes ready to feed
  // (plus any flushed non-BOM prefix in `*out_prefix`).
  std::string_view Filter(std::string_view input, std::string* out_prefix) {
    out_prefix->clear();
    if (done_ || input.empty()) {
      return input;
    }

    const size_t need = 3u - buf_.size();
    const size_t take = std::min(need, input.size());
    buf_.append(input.data(), take);
    input.remove_prefix(take);

    if (buf_.size() < 3u) {
      return {};
    }

    done_ = true;
    if (static_cast<unsigned char>(buf_[0]) == 0xEF &&
        static_cast<unsigned char>(buf_[1]) == 0xBB &&
        static_cast<unsigned char>(buf_[2]) == 0xBF) {
      buf_.clear();
      return input;
    }

    *out_prefix = std::move(buf_);
    buf_.clear();
    return input;
  }

  std::string FlushRemaining() {
    done_ = true;
    std::string rem = std::move(buf_);
    buf_.clear();
    return rem;
  }

 private:
  std::string buf_;
  bool done_ = false;
};

// =============================================================================
// PostgreSQL TEXT Streaming Reader
// =============================================================================

class CopyTextReader final : public CopyRowReader {
 public:
  CopyTextReader(std::vector<CopyColumnSpec> columns, CopyOptions options,
                 const TimeZoneSpec* tz)
      : columns_(std::move(columns)), options_(std::move(options)), tz_(tz) {}

  Status Feed(std::string_view bytes, const CopyRowCallback& on_row) override {
    if (saw_end_marker_ || bytes.empty()) {
      return Status::Ok();
    }
    std::string prefix;
    const std::string_view rest = bom_.Filter(bytes, &prefix);
    if (!prefix.empty()) {
      if (Status st = FeedChars(prefix, on_row); !st.ok()) {
        return st;
      }
    }
    if (!rest.empty()) {
      return FeedChars(rest, on_row);
    }
    return Status::Ok();
  }

  Status Finish(const CopyRowCallback& on_row) override {
    const std::string rem = bom_.FlushRemaining();
    if (!rem.empty()) {
      if (Status st = FeedChars(rem, on_row); !st.ok()) {
        return st;
      }
    }
    if (saw_end_marker_) {
      return Status::Ok();
    }
    if (!line_buf_.empty()) {
      if (line_buf_.back() == '\r') {
        line_buf_.pop_back();
      }
      std::string line = std::move(line_buf_);
      line_buf_.clear();
      return ProcessLine(line, on_row);
    }
    return Status::Ok();
  }

  uint64_t rows_skipped() const noexcept override { return rows_skipped_; }
  bool saw_end_marker() const noexcept override { return saw_end_marker_; }

 private:
  Status FeedChars(std::string_view bytes, const CopyRowCallback& on_row) {
    for (char ch : bytes) {
      if (saw_end_marker_) {
        return Status::Ok();
      }
      if (ch == '\n') {
        if (!line_buf_.empty() && line_buf_.back() == '\r') {
          line_buf_.pop_back();
        }
        std::string line = std::move(line_buf_);
        line_buf_.clear();
        if (Status st = ProcessLine(line, on_row); !st.ok()) {
          return st;
        }
      } else {
        line_buf_.push_back(ch);
      }
    }
    return Status::Ok();
  }

  Status ProcessLine(std::string_view line, const CopyRowCallback& on_row) {
    ++line_no_;
    if (line == "\\.") {
      saw_end_marker_ = true;
      return Status::Ok();
    }

    if (options_.header != CopyHeaderMode::NONE && !header_consumed_) {
      header_consumed_ = true;
      return Status::Ok();
    }

    std::vector<std::string> fields;
    std::vector<bool> is_null_field;
    fields.reserve(columns_.size());
    is_null_field.reserve(columns_.size());

    std::string cur;
    size_t field_start = 0;
    for (size_t i = 0; i < line.size(); ++i) {
      const char ch = line[i];
      if (ch == options_.delimiter) {
        const std::string_view raw_span =
            line.substr(field_start, i - field_start);
        const bool is_null = (raw_span == options_.null_str);
        fields.push_back(std::move(cur));
        is_null_field.push_back(is_null);
        cur.clear();
        field_start = i + 1u;
        continue;
      }
      if (ch == '\\' && i + 1 < line.size()) {
        const char next = line[i + 1];
        ++i;
        switch (next) {
          case 'b':
            cur.push_back('\b');
            break;
          case 'f':
            cur.push_back('\f');
            break;
          case 'n':
            cur.push_back('\n');
            break;
          case 'r':
            cur.push_back('\r');
            break;
          case 't':
            cur.push_back('\t');
            break;
          case 'v':
            cur.push_back('\v');
            break;
          case 'x': {
            int val = 0;
            int digits = 0;
            while (digits < 2 && i + 1 < line.size()) {
              const int hv = HexDigitValue(line[i + 1]);
              if (hv < 0) {
                break;
              }
              val = (val << 4) | hv;
              ++i;
              ++digits;
            }
            cur.push_back(digits > 0 ? static_cast<char>(val) : 'x');
            break;
          }
          default:
            if (next >= '0' && next <= '7') {
              int val = next - '0';
              for (int d = 1; d < 3 && i + 1 < line.size(); ++d) {
                const char oct = line[i + 1];
                if (oct < '0' || oct > '7') {
                  break;
                }
                val = (val << 3) | (oct - '0');
                ++i;
              }
              cur.push_back(static_cast<char>(val & 0xFF));
            } else {
              cur.push_back(next);
            }
            break;
        }
      } else {
        cur.push_back(ch);
      }
    }
    const std::string_view last_raw =
        line.substr(field_start, line.size() - field_start);
    fields.push_back(std::move(cur));
    is_null_field.push_back(last_raw == options_.null_str);

    if (fields.size() != columns_.size()) {
      if (options_.on_error == CopyOnError::IGNORE) {
        ++rows_skipped_;
        return Status::Ok();
      }
      return Status::Errorf(SqlState::BAD_COPY_FILE_FORMAT,
                            "COPY TEXT line {}: expected {} columns, got {}",
                            line_no_, columns_.size(), fields.size());
    }

    ParsedCopyRow row;
    row.values.reserve(columns_.size());
    row.use_default.assign(columns_.size(), false);

    for (size_t c = 0; c < columns_.size(); ++c) {
      if (is_null_field[c]) {
        row.values.push_back(Value::Null(columns_[c].type));
        continue;
      }
      auto parsed = Value::ParseFromText(columns_[c].type, fields[c], tz_);
      if (!parsed.ok()) {
        if (options_.on_error == CopyOnError::IGNORE) {
          ++rows_skipped_;
          return Status::Ok();
        }
        return Status::Errorf(parsed.status().sql_state(),
                              "COPY TEXT line {}, column '{}': {}", line_no_,
                              columns_[c].name, parsed.status().message());
      }
      row.values.push_back(std::move(parsed).value());
    }

    return on_row(std::move(row));
  }

  std::vector<CopyColumnSpec> columns_;
  CopyOptions options_;
  const TimeZoneSpec* tz_ = nullptr;
  Utf8BomFilter bom_;
  std::string line_buf_;
  bool header_consumed_ = false;
  bool saw_end_marker_ = false;
  uint64_t line_no_ = 0;
  uint64_t rows_skipped_ = 0;
};

// =============================================================================
// RFC 4180 + PostgreSQL CSV Streaming Reader
// =============================================================================

class CopyCsvReader final : public CopyRowReader {
 public:
  CopyCsvReader(std::vector<CopyColumnSpec> columns, CopyOptions options,
                const TimeZoneSpec* tz)
      : columns_(std::move(columns)),
        options_(std::move(options)),
        tz_(tz),
        force_not_null_(BuildColumnMask(columns_, options_.force_not_null_all,
                                        options_.force_not_null_cols)),
        force_null_(BuildColumnMask(columns_, options_.force_null_all,
                                    options_.force_null_cols)) {}

  Status Feed(std::string_view bytes, const CopyRowCallback& on_row) override {
    if (bytes.empty()) {
      return Status::Ok();
    }
    std::string prefix;
    const std::string_view rest = bom_.Filter(bytes, &prefix);
    if (!prefix.empty()) {
      if (Status st = FeedChars(prefix, on_row); !st.ok()) {
        return st;
      }
    }
    if (!rest.empty()) {
      return FeedChars(rest, on_row);
    }
    return Status::Ok();
  }

  Status Finish(const CopyRowCallback& on_row) override {
    const std::string rem = bom_.FlushRemaining();
    if (!rem.empty()) {
      if (Status st = FeedChars(rem, on_row); !st.ok()) {
        return st;
      }
    }

    if (state_ == State::IN_QUOTED || state_ == State::QUOTED_ESCAPE) {
      if (options_.on_error == CopyOnError::IGNORE) {
        ++rows_skipped_;
        ResetRowState();
        return Status::Ok();
      }
      return Status::Errorf(SqlState::BAD_COPY_FILE_FORMAT,
                            "COPY CSV row {}: unterminated CSV quoted field",
                            row_no_ + 1);
    }

    if (state_ == State::ERROR_SKIP_TO_EOL) {
      ResetRowState();
      return Status::Ok();
    }

    if (state_ == State::AFTER_CR) {
      state_ = State::START_ROW;
      return EmitCurrentRow(on_row);
    }

    if (state_ == State::START_ROW) {
      return Status::Ok();
    }

    // Flush trailing row lacking a final newline.
    CommitCurrentField();
    state_ = State::START_ROW;
    return EmitCurrentRow(on_row);
  }

  uint64_t rows_skipped() const noexcept override { return rows_skipped_; }

 private:
  enum class State : uint8_t {
    START_ROW,
    START_FIELD,
    IN_UNQUOTED,
    IN_QUOTED,
    QUOTED_AFTER_QUOTE,
    QUOTED_ESCAPE,
    AFTER_CR,
    ERROR_SKIP_TO_EOL,
  };

  void CommitCurrentField() {
    fields_.push_back(std::move(cur_field_));
    field_quoted_.push_back(cur_quoted_);
    cur_field_.clear();
    cur_quoted_ = false;
  }

  void ResetRowState() {
    fields_.clear();
    field_quoted_.clear();
    cur_field_.clear();
    cur_quoted_ = false;
    state_ = State::START_ROW;
  }

  Status FeedChars(std::string_view bytes, const CopyRowCallback& on_row) {
    const char delim = options_.delimiter;
    const char quote = options_.quote;
    const char esc = options_.escape;
    const bool same_quote_escape = (quote == esc);

    for (char ch : bytes) {
      if (state_ == State::ERROR_SKIP_TO_EOL) {
        if (ch == '\n') {
          ResetRowState();
        }
        continue;
      }

      if (state_ == State::ERROR_SKIP_TO_EOL) {
        ResetRowState();
        return Status::Ok();
      }

      if (state_ == State::AFTER_CR) {
        if (ch == '\n') {
          state_ = State::START_ROW;
          if (Status st = EmitCurrentRow(on_row); !st.ok()) {
            return st;
          }
          continue;
        }
        // Bare `\r` acts as row terminator; reprocess `ch` for the next row.
        state_ = State::START_ROW;
        if (Status st = EmitCurrentRow(on_row); !st.ok()) {
          return st;
        }
      }

      switch (state_) {
        case State::START_ROW:
          if (ch == '\r') {
            // Empty line: emit 1 empty unquoted field if single-column or check.
            CommitCurrentField();
            state_ = State::AFTER_CR;
          } else if (ch == '\n') {
            CommitCurrentField();
            if (Status st = EmitCurrentRow(on_row); !st.ok()) {
              return st;
            }
          } else if (ch == quote) {
            cur_quoted_ = true;
            state_ = State::IN_QUOTED;
          } else if (ch == delim) {
            CommitCurrentField();
            state_ = State::START_FIELD;
          } else {
            cur_field_.push_back(ch);
            state_ = State::IN_UNQUOTED;
          }
          break;

        case State::START_FIELD:
          if (ch == quote) {
            cur_quoted_ = true;
            state_ = State::IN_QUOTED;
          } else if (ch == delim) {
            CommitCurrentField();
            state_ = State::START_FIELD;
          } else if (ch == '\r') {
            CommitCurrentField();
            state_ = State::AFTER_CR;
          } else if (ch == '\n') {
            CommitCurrentField();
            state_ = State::START_ROW;
            if (Status st = EmitCurrentRow(on_row); !st.ok()) {
              return st;
            }
          } else {
            cur_field_.push_back(ch);
            state_ = State::IN_UNQUOTED;
          }
          break;

        case State::IN_UNQUOTED:
          if (ch == delim) {
            CommitCurrentField();
            state_ = State::START_FIELD;
          } else if (ch == '\r') {
            CommitCurrentField();
            state_ = State::AFTER_CR;
          } else if (ch == '\n') {
            CommitCurrentField();
            state_ = State::START_ROW;
            if (Status st = EmitCurrentRow(on_row); !st.ok()) {
              return st;
            }
          } else {
            cur_field_.push_back(ch);
          }
          break;

        case State::IN_QUOTED:
          if (same_quote_escape) {
            if (ch == quote) {
              state_ = State::QUOTED_AFTER_QUOTE;
            } else {
              cur_field_.push_back(ch);
            }
          } else {
            if (ch == esc) {
              state_ = State::QUOTED_ESCAPE;
            } else if (ch == quote) {
              state_ = State::QUOTED_AFTER_QUOTE;
            } else {
              cur_field_.push_back(ch);
            }
          }
          break;

        case State::QUOTED_ESCAPE:
          // Custom `ESCAPE != QUOTE`: literal next byte (typically quote/esc).
          cur_field_.push_back(ch);
          state_ = State::IN_QUOTED;
          break;

        case State::QUOTED_AFTER_QUOTE:
          if (same_quote_escape && ch == quote) {
            // Doubled quote (`""`) inside quoted field emits one literal quote.
            cur_field_.push_back(quote);
            state_ = State::IN_QUOTED;
          } else if (ch == delim) {
            CommitCurrentField();
            state_ = State::START_FIELD;
          } else if (ch == '\r') {
            CommitCurrentField();
            state_ = State::AFTER_CR;
          } else if (ch == '\n') {
            CommitCurrentField();
            state_ = State::START_ROW;
            if (Status st = EmitCurrentRow(on_row); !st.ok()) {
              return st;
            }
          } else {
            if (options_.on_error == CopyOnError::IGNORE) {
              ++rows_skipped_;
              state_ = State::ERROR_SKIP_TO_EOL;
              break;
            }
            return Status::Errorf(
                SqlState::BAD_COPY_FILE_FORMAT,
                "COPY CSV row {}: unexpected character '{}' after closing "
                "quote",
                row_no_ + 1, ch);
          }
          break;

        case State::AFTER_CR:
        case State::ERROR_SKIP_TO_EOL:
          break;
      }
    }
    return Status::Ok();
  }

  Status EmitCurrentRow(const CopyRowCallback& on_row) {
    ++row_no_;

    // PostgreSQL treats `\.` on an unquoted 1-field line as end-of-data only
    // in TEXT mode; in CSV mode every row is parsed normally.
    if (options_.header != CopyHeaderMode::NONE && !header_consumed_) {
      header_consumed_ = true;
      Status hst = Status::Ok();
      if (options_.header == CopyHeaderMode::MATCH) {
        hst = ValidateMatchedHeader(columns_, fields_);
      }
      fields_.clear();
      field_quoted_.clear();
      return hst;
    }

    if (fields_.size() != columns_.size()) {
      const size_t got = fields_.size();
      fields_.clear();
      field_quoted_.clear();
      if (options_.on_error == CopyOnError::IGNORE) {
        ++rows_skipped_;
        return Status::Ok();
      }
      return Status::Errorf(SqlState::BAD_COPY_FILE_FORMAT,
                            "COPY CSV row {}: expected {} columns, got {}",
                            row_no_, columns_.size(), got);
    }

    ParsedCopyRow row;
    row.values.reserve(columns_.size());
    row.use_default.assign(columns_.size(), false);

    for (size_t c = 0; c < columns_.size(); ++c) {
      const bool matches_null = (fields_[c] == options_.null_str);
      bool is_null = false;
      if (matches_null) {
        if (!field_quoted_[c]) {
          is_null = !force_not_null_[c];
        } else {
          is_null = force_null_[c];
        }
      }

      if (is_null) {
        row.values.push_back(Value::Null(columns_[c].type));
        continue;
      }

      auto parsed = Value::ParseFromText(columns_[c].type, fields_[c], tz_);
      if (!parsed.ok()) {
        const Status& err = parsed.status();
        fields_.clear();
        field_quoted_.clear();
        if (options_.on_error == CopyOnError::IGNORE) {
          ++rows_skipped_;
          return Status::Ok();
        }
        return Status::Errorf(err.sql_state(),
                              "COPY CSV row {}, column '{}': {}", row_no_,
                              columns_[c].name, err.message());
      }
      row.values.push_back(std::move(parsed).value());
    }

    fields_.clear();
    field_quoted_.clear();
    return on_row(std::move(row));
  }

  std::vector<CopyColumnSpec> columns_;
  CopyOptions options_;
  const TimeZoneSpec* tz_ = nullptr;
  std::vector<bool> force_not_null_;
  std::vector<bool> force_null_;
  Utf8BomFilter bom_;

  State state_ = State::START_ROW;
  std::string cur_field_;
  bool cur_quoted_ = false;
  std::vector<std::string> fields_;
  std::vector<bool> field_quoted_;
  bool header_consumed_ = false;
  uint64_t row_no_ = 0;
  uint64_t rows_skipped_ = 0;
};

// =============================================================================
// PostgreSQL TEXT Streaming Writer
// =============================================================================

class CopyTextWriter final : public CopyRowWriter {
 public:
  CopyTextWriter(std::vector<CopyColumnSpec> columns, CopyOptions options,
                 const TimeZoneSpec* tz)
      : columns_(std::move(columns)), options_(std::move(options)), tz_(tz) {}

  Status WriteHeader(std::string* out) override {
    if (options_.header == CopyHeaderMode::NONE) {
      return Status::Ok();
    }
    for (size_t i = 0; i < columns_.size(); ++i) {
      if (i > 0) {
        out->push_back(options_.delimiter);
      }
      AppendEscapedTextField(columns_[i].name, out);
    }
    out->push_back('\n');
    return Status::Ok();
  }

  Status WriteRow(std::span<const Value> row, std::string* out) override {
    if (row.size() != columns_.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "COPY TEXT writer column count mismatch");
    }
    for (size_t i = 0; i < row.size(); ++i) {
      if (i > 0) {
        out->push_back(options_.delimiter);
      }
      if (row[i].IsNull()) {
        out->append(options_.null_str);
      } else {
        AppendEscapedTextField(row[i].ToPgText(tz_), out);
      }
    }
    out->push_back('\n');
    return Status::Ok();
  }

  Status Finish(std::string* /*out*/) override { return Status::Ok(); }

 private:
  void AppendEscapedTextField(std::string_view sv, std::string* out) const {
    for (char ch : sv) {
      switch (ch) {
        case '\\':
          out->append("\\\\");
          break;
        case '\b':
          out->append("\\b");
          break;
        case '\f':
          out->append("\\f");
          break;
        case '\n':
          out->append("\\n");
          break;
        case '\r':
          out->append("\\r");
          break;
        case '\t':
          out->append("\\t");
          break;
        case '\v':
          out->append("\\v");
          break;
        default:
          if (ch == options_.delimiter) {
            out->push_back('\\');
          }
          out->push_back(ch);
          break;
      }
    }
  }

  std::vector<CopyColumnSpec> columns_;
  CopyOptions options_;
  const TimeZoneSpec* tz_ = nullptr;
};

// =============================================================================
// RFC 4180 + PostgreSQL CSV Streaming Writer
// =============================================================================

class CopyCsvWriter final : public CopyRowWriter {
 public:
  CopyCsvWriter(std::vector<CopyColumnSpec> columns, CopyOptions options,
                const TimeZoneSpec* tz)
      : columns_(std::move(columns)),
        options_(std::move(options)),
        tz_(tz),
        force_quote_(BuildColumnMask(columns_, options_.force_quote_all,
                                     options_.force_quote_cols)) {}

  Status WriteHeader(std::string* out) override {
    if (options_.header == CopyHeaderMode::NONE) {
      return Status::Ok();
    }
    for (size_t i = 0; i < columns_.size(); ++i) {
      if (i > 0) {
        out->push_back(options_.delimiter);
      }
      AppendCsvField(columns_[i].name, /*force_quote=*/false, out);
    }
    out->push_back('\n');
    return Status::Ok();
  }

  Status WriteRow(std::span<const Value> row, std::string* out) override {
    if (row.size() != columns_.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "COPY CSV writer column count mismatch");
    }
    for (size_t i = 0; i < row.size(); ++i) {
      if (i > 0) {
        out->push_back(options_.delimiter);
      }
      if (row[i].IsNull()) {
        out->append(options_.null_str);
      } else {
        AppendCsvField(row[i].ToPgText(tz_), force_quote_[i], out);
      }
    }
    out->push_back('\n');
    return Status::Ok();
  }

  Status Finish(std::string* /*out*/) override { return Status::Ok(); }

 private:
  void AppendCsvField(std::string_view sv, bool force_quote,
                      std::string* out) const {
    bool needs_quote = force_quote || (sv == options_.null_str);
    if (!needs_quote) {
      for (char ch : sv) {
        if (ch == options_.delimiter || ch == options_.quote || ch == '\r' ||
            ch == '\n') {
          needs_quote = true;
          break;
        }
      }
    }

    if (!needs_quote) {
      out->append(sv.data(), sv.size());
      return;
    }

    out->push_back(options_.quote);
    for (char ch : sv) {
      if (ch == options_.quote || ch == options_.escape) {
        out->push_back(options_.escape);
      }
      out->push_back(ch);
    }
    out->push_back(options_.quote);
  }

  std::vector<CopyColumnSpec> columns_;
  CopyOptions options_;
  const TimeZoneSpec* tz_ = nullptr;
  std::vector<bool> force_quote_;
};

}  // namespace

std::unique_ptr<CopyRowReader> CreateTextOrCsvReader(
    std::vector<CopyColumnSpec> columns, CopyOptions options,
    const TimeZoneSpec* tz) {
  if (options.format == CopyFormat::CSV) {
    return std::make_unique<CopyCsvReader>(std::move(columns),
                                           std::move(options), tz);
  }
  return std::make_unique<CopyTextReader>(std::move(columns),
                                          std::move(options), tz);
}

std::unique_ptr<CopyRowWriter> CreateTextOrCsvWriter(
    std::vector<CopyColumnSpec> columns, CopyOptions options,
    const TimeZoneSpec* tz) {
  if (options.format == CopyFormat::CSV) {
    return std::make_unique<CopyCsvWriter>(std::move(columns),
                                           std::move(options), tz);
  }
  return std::make_unique<CopyTextWriter>(std::move(columns),
                                          std::move(options), tz);
}

}  // namespace rocksql::copy
