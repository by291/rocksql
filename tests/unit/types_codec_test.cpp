// Unit tests for Extended Types (NUMERIC(p,s), DATE, TIMESTAMP)
// across Status, LogicalType, Value, KeyCodec, RowCodec, Catalog, Vector, and PgWire.

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <rocksdb/write_batch.h>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/expression_executor.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/planner.hpp"
#include "server/wire/pg_wire.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "wire_test_utils.hpp"

using namespace rocksql;

namespace {

std::filesystem::path FreshTestDir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  return dir;
}

void ReadRaw(int fd, void* dst, size_t len) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::read(fd, p + off, len - off);
    ASSERT_GT(n, 0);
    off += static_cast<size_t>(n);
  }
}

uint32_t ReadBeU32(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, 4);
  return ntohl(v);
}

int16_t ReadBeI16(const uint8_t* p) {
  uint16_t v = 0;
  std::memcpy(&v, p, 2);
  return static_cast<int16_t>(ntohs(v));
}

std::string ReadCString(const std::vector<uint8_t>& buf, size_t* pos) {
  const size_t start = *pos;
  while (*pos < buf.size() && buf[*pos] != 0) {
    ++(*pos);
  }
  EXPECT_LT(*pos, buf.size());
  std::string out(reinterpret_cast<const char*>(buf.data() + start),
                  *pos - start);
  if (*pos < buf.size()) {
    ++(*pos);
  }
  return out;
}

}  // namespace

TEST(TypesCodecTest, SqlStatesAndLogicalTypeLattice) {
  EXPECT_EQ(SqlStateCode(SqlState::AMBIGUOUS_COLUMN), "42702");
  EXPECT_EQ(SqlStateCode(SqlState::GROUPING_ERROR), "42803");
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_DATETIME_FORMAT), "22007");

  // Backward-compatible aggregate initialization + new type metadata
  LogicalType i4{TypeId::INT4};
  EXPECT_EQ(i4.precision, 0);
  EXPECT_EQ(i4.scale, 0);

  auto num_def = LogicalType::Numeric();
  EXPECT_EQ(num_def.id, TypeId::NUMERIC);
  EXPECT_EQ(num_def.precision, 18);
  EXPECT_EQ(num_def.scale, 6);
  EXPECT_EQ(num_def.PgOid(), 1700u);
  EXPECT_EQ(num_def.Name(), "NUMERIC(18,6)");
  EXPECT_TRUE(num_def.IsNumeric());

  LogicalType bare_num{TypeId::NUMERIC};
  EXPECT_EQ(bare_num.Name(), "NUMERIC");

  LogicalType dt{TypeId::DATE};
  EXPECT_EQ(dt.PgOid(), 1082u);
  EXPECT_EQ(dt.Name(), "DATE");
  EXPECT_FALSE(dt.IsNumeric());

  LogicalType ts{TypeId::TIMESTAMP};
  EXPECT_EQ(ts.PgOid(), 1114u);
  EXPECT_EQ(ts.Name(), "TIMESTAMP");
  EXPECT_FALSE(ts.IsNumeric());

  // CommonSuperType lattice: INT4 -> INT8 -> NUMERIC -> FLOAT8; DATE -> TIMESTAMP
  auto n_10_2 = LogicalType::Numeric(10, 2);
  auto n_8_4 = LogicalType::Numeric(8, 4);
  EXPECT_EQ(CommonSuperType(n_10_2, n_8_4), LogicalType::Numeric(12, 4));
  EXPECT_EQ(CommonSuperType(LogicalType{TypeId::INT4}, n_10_2),
            LogicalType::Numeric(12, 2));
  EXPECT_EQ(CommonSuperType(LogicalType{TypeId::INT8}, n_10_2),
            LogicalType::Numeric(21, 2));
  EXPECT_EQ(
      CommonSuperType(LogicalType::Numeric(35, 2), LogicalType::Numeric(35, 8)),
      LogicalType::Numeric(38, 8));
  EXPECT_EQ(CommonSuperType(n_10_2, LogicalType{TypeId::FLOAT8}),
            LogicalType{TypeId::FLOAT8});
  EXPECT_EQ(CommonSuperType(dt, ts), ts);
  EXPECT_EQ(CommonSuperType(ts, dt), ts);
  EXPECT_EQ(CommonSuperType(dt, LogicalType{TypeId::INT4}),
            LogicalType{TypeId::INVALID});
}

TEST(TypesCodecTest, NumericParsingFormattingCastsAndMemComparableOrder) {
  auto t = LogicalType::Numeric(10, 2);
  EXPECT_EQ(t.PgOid(), 1700u);

  auto a = Value::ParseFromText(t, "-100.50");
  auto b = Value::ParseFromText(t, "0.00");
  auto c = Value::ParseFromText(t, "0.30");
  auto d = Value::ParseFromText(t, "99999999.99");
  ASSERT_TRUE(a.ok() && b.ok() && c.ok() && d.ok());
  EXPECT_EQ(a.value().ToPgText(), "-100.50");
  EXPECT_EQ(c.value().ToPgText(), "0.30");

  // Extra input forms, half-away-from-zero rounding, and TypeId::NUMERIC default (18,6)
  EXPECT_EQ(Value::ParseFromText(t, "+123").value().ToPgText(), "123.00");
  EXPECT_EQ(Value::ParseFromText(t, ".5").value().ToPgText(), "0.50");
  EXPECT_EQ(Value::ParseFromText(t, "10.").value().ToPgText(), "10.00");
  EXPECT_EQ(Value::ParseFromText(t, "1.235").value().ToPgText(), "1.24");
  EXPECT_EQ(Value::ParseFromText(t, "-1.235").value().ToPgText(), "-1.24");
  EXPECT_EQ(Value::ParseFromText(t, "-0.004").value().ToPgText(), "0.00");
  EXPECT_EQ(Value::ParseFromText(TypeId::NUMERIC, "42.5").value().ToPgText(),
            "42.500000");

  // Precision overflow -> 22003, syntax error -> 22P02
  auto ov = Value::ParseFromText(LogicalType::Numeric(4, 2), "100.00");
  EXPECT_FALSE(ov.ok());
  EXPECT_EQ(ov.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  auto ov_round = Value::ParseFromText(LogicalType::Numeric(4, 2), "99.995");
  EXPECT_FALSE(ov_round.ok());
  EXPECT_EQ(ov_round.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  EXPECT_EQ(Value::ParseFromText(t, ".").status().sql_state(),
            SqlState::INVALID_TEXT_REPRESENTATION);
  EXPECT_EQ(Value::ParseFromText(t, "12.34.56").status().sql_state(),
            SqlState::INVALID_TEXT_REPRESENTATION);
  EXPECT_EQ(
      Value::ParseFromText(t, "999999999999999999999999999999999999999abc")
          .status()
          .sql_state(),
      SqlState::INVALID_TEXT_REPRESENTATION);

  // Max precision NUMERIC(38,0)
  auto n38 = Value::ParseFromText(LogicalType::Numeric(38, 0),
                                  "99999999999999999999999999999999999999");
  ASSERT_TRUE(n38.ok()) << n38.status().message();
  EXPECT_EQ(n38.value().ToPgText(), "99999999999999999999999999999999999999");

  // Casts involving NUMERIC
  auto from_i4 = Value::MakeInt4(-42).CastTo(t);
  ASSERT_TRUE(from_i4.ok());
  EXPECT_EQ(from_i4.value().ToPgText(), "-42.00");

  auto rescale_up = c.value().CastTo(LogicalType::Numeric(12, 4));
  ASSERT_TRUE(rescale_up.ok());
  EXPECT_EQ(rescale_up.value().ToPgText(), "0.3000");

  auto rescale_down =
      Value::ParseFromText(LogicalType::Numeric(10, 3), "-1.235")
          .value()
          .CastTo(t);
  ASSERT_TRUE(rescale_down.ok());
  EXPECT_EQ(rescale_down.value().ToPgText(), "-1.24");

  auto to_i4 = Value::ParseFromText(t, "12.60").value().CastTo({TypeId::INT4});
  ASSERT_TRUE(to_i4.ok());
  EXPECT_EQ(to_i4.value().GetInt4(), 13);

  auto to_f8 = c.value().CastTo({TypeId::FLOAT8});
  ASSERT_TRUE(to_f8.ok());
  EXPECT_DOUBLE_EQ(to_f8.value().GetFloat8(), 0.30);

  auto from_f8 = Value::MakeFloat8(12.34).CastTo(t);
  ASSERT_TRUE(from_f8.ok());
  EXPECT_EQ(from_f8.value().ToPgText(), "12.34");

  EXPECT_EQ(Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN())
                .CastTo(t)
                .status()
                .sql_state(),
            SqlState::NUMERIC_OUT_OF_RANGE);

  // MemComparable ASC ordering: -100.50 < 0.00 < 0.30 < 99999999.99 < NULL
  std::vector<Value> vals = {a.value(), b.value(), c.value(), d.value(),
                             Value::Null(t)};
  std::vector<std::string> enc;
  for (const auto& v : vals) {
    std::string s;
    KeyCodec::EncodeValueAsc(v, &s);
    enc.push_back(s);
    std::string_view cur = s;
    auto dec = KeyCodec::DecodeValueAsc(t, &cur);
    ASSERT_TRUE(dec.ok()) << dec.status().message();
    EXPECT_TRUE(cur.empty());
    EXPECT_EQ(dec.value(), v);
  }
  for (size_t i = 0; i + 1 < enc.size(); ++i) {
    EXPECT_LT(enc[i], enc[i + 1]);
  }

  // MemComparable DESC ordering: NULL < 99999999.99 < 0.30 < 0.00 < -100.50
  std::vector<Value> desc_vals = {Value::Null(t), d.value(), c.value(),
                                  b.value(), a.value()};
  std::vector<std::string> desc_enc;
  for (const auto& v : desc_vals) {
    std::string s;
    KeyCodec::EncodeValueDesc(v, &s);
    desc_enc.push_back(s);
    std::string_view cur = s;
    auto dec = KeyCodec::DecodeValueDesc(t, &cur);
    ASSERT_TRUE(dec.ok()) << dec.status().message();
    EXPECT_TRUE(cur.empty());
    EXPECT_EQ(dec.value(), v);
  }
  for (size_t i = 0; i + 1 < desc_enc.size(); ++i) {
    EXPECT_LT(desc_enc[i], desc_enc[i + 1]);
  }

  // DecodeIndexEntry with LogicalType span preserves NUMERIC(p,s)
  std::vector<LogicalType> idx_types{t};
  std::vector<bool> is_desc{true};
  std::vector<LogicalType> pk_types{LogicalType::Numeric(6, 1)};
  auto pk_val = Value::ParseFromText(pk_types[0], "123.4").value();
  bool has_null = false;
  auto idx_key = KeyCodec::EncodeUniqueIndexKey(
      1, 2, std::vector<Value>{a.value()}, is_desc, std::vector<Value>{pk_val},
      &has_null);
  auto idx_val = KeyCodec::EncodeIndexValue(true, std::vector<Value>{pk_val});
  auto dec_idx = KeyCodec::DecodeIndexEntry(idx_key, idx_val, true, idx_types,
                                            is_desc, pk_types);
  ASSERT_TRUE(dec_idx.ok()) << dec_idx.status().message();
  EXPECT_EQ(dec_idx.value().idx_vals[0].Type(), t);
  EXPECT_EQ(dec_idx.value().idx_vals[0].ToPgText(), "-100.50");
  EXPECT_EQ(dec_idx.value().pk_vals[0].Type(), pk_types[0]);
  EXPECT_EQ(dec_idx.value().pk_vals[0].ToPgText(), "123.4");

  // DecodeTablePkValues with LogicalType span preserves NUMERIC(p,s)
  auto tbl_key = KeyCodec::EncodeTableLogicalKey(1, std::vector<Value>{pk_val});
  auto dec_pk = KeyCodec::DecodeTablePkValues(tbl_key, pk_types);
  ASSERT_TRUE(dec_pk.ok()) << dec_pk.status().message();
  EXPECT_EQ(dec_pk.value()[0].Type(), pk_types[0]);
  EXPECT_EQ(dec_pk.value()[0].ToPgText(), "123.4");

  // Truncated KeyCodec payloads fail cleanly
  std::string short_num = "\x00\x01\x02";
  std::string_view short_cur = short_num;
  EXPECT_FALSE(KeyCodec::DecodeValueAsc(t, &short_cur).ok());
  std::string short_desc = "\xFF\x01\x02";
  short_cur = short_desc;
  EXPECT_FALSE(KeyCodec::DecodeValueDesc(t, &short_cur).ok());
}

TEST(TypesCodecTest, DateAndTimestampCalendarValidationAndRowVectorRoundTrip) {
  // PG epoch 2000-01-01 == 0
  auto d_epoch = Value::ParseFromText(LogicalType{TypeId::DATE}, "2000-01-01");
  ASSERT_TRUE(d_epoch.ok());
  EXPECT_EQ(d_epoch.value().GetDate(), 0);
  EXPECT_EQ(d_epoch.value().ToPgText(), "2000-01-01");

  auto d_leap = Value::ParseFromText(LogicalType{TypeId::DATE}, "2000-02-29");
  ASSERT_TRUE(d_leap.ok());
  EXPECT_EQ(d_leap.value().ToPgText(), "2000-02-29");

  auto d_pre = Value::ParseFromText(LogicalType{TypeId::DATE}, "1999-12-31");
  ASSERT_TRUE(d_pre.ok());
  EXPECT_EQ(d_pre.value().GetDate(), -1);
  EXPECT_EQ(d_pre.value().ToPgText(), "1999-12-31");

  // Leap year validation: 1900 not leap, 2024 leap, 2023-02-29 invalid -> 22007
  EXPECT_EQ(Value::ParseFromText(LogicalType{TypeId::DATE}, "1900-02-29")
                .status()
                .sql_state(),
            SqlState::INVALID_DATETIME_FORMAT);
  EXPECT_TRUE(
      Value::ParseFromText(LogicalType{TypeId::DATE}, "2024-02-29").ok());

  auto d_bad = Value::ParseFromText(LogicalType{TypeId::DATE}, "2023-02-29");
  EXPECT_FALSE(d_bad.ok());
  EXPECT_EQ(d_bad.status().sql_state(), SqlState::INVALID_DATETIME_FORMAT);
  EXPECT_EQ(Value::ParseFromText(LogicalType{TypeId::DATE}, "2023-04-31")
                .status()
                .sql_state(),
            SqlState::INVALID_DATETIME_FORMAT);
  EXPECT_EQ(Value::ParseFromText(LogicalType{TypeId::DATE}, "0000-01-01")
                .status()
                .sql_state(),
            SqlState::INVALID_DATETIME_FORMAT);

  // TIMESTAMP parsing & PG text formatting (including pre-2000 and trimmed zeros)
  auto ts = Value::ParseFromText(LogicalType{TypeId::TIMESTAMP},
                                 "2026-11-27 19:03:19.123456");
  ASSERT_TRUE(ts.ok());
  EXPECT_EQ(ts.value().ToPgText(), "2026-11-27 19:03:19.123456");

  auto ts_t = Value::ParseFromText(LogicalType{TypeId::TIMESTAMP},
                                   "2026-11-27T08:00:00.500000");
  ASSERT_TRUE(ts_t.ok());
  EXPECT_EQ(ts_t.value().ToPgText(), "2026-11-27 08:00:00.5");

  auto ts_pre = Value::ParseFromText(LogicalType{TypeId::TIMESTAMP},
                                     "1999-12-31 23:59:59.25");
  ASSERT_TRUE(ts_pre.ok());
  EXPECT_LT(ts_pre.value().GetTimestamp(), 0);
  EXPECT_EQ(ts_pre.value().ToPgText(), "1999-12-31 23:59:59.25");

  auto ts_date_only =
      Value::ParseFromText(LogicalType{TypeId::TIMESTAMP}, "2026-11-27");
  ASSERT_TRUE(ts_date_only.ok());
  EXPECT_EQ(ts_date_only.value().ToPgText(), "2026-11-27 00:00:00");

  EXPECT_EQ(Value::ParseFromText(LogicalType{TypeId::TIMESTAMP},
                                 "2026-11-27 24:00:00")
                .status()
                .sql_state(),
            SqlState::INVALID_DATETIME_FORMAT);

  // DATE <-> TIMESTAMP casts (time truncation uses floor for pre-epoch dates)
  auto d_to_ts = d_pre.value().CastTo({TypeId::TIMESTAMP});
  ASSERT_TRUE(d_to_ts.ok());
  EXPECT_EQ(d_to_ts.value().ToPgText(), "1999-12-31 00:00:00");

  auto ts_to_d = ts_pre.value().CastTo({TypeId::DATE});
  ASSERT_TRUE(ts_to_d.ok());
  EXPECT_EQ(ts_to_d.value().ToPgText(), "1999-12-31");

  // DATE & TIMESTAMP KeyCodec ASC/DESC ordering
  {
    std::string k1, k2, k3;
    KeyCodec::EncodeValueAsc(d_pre.value(), &k1);
    KeyCodec::EncodeValueAsc(d_epoch.value(), &k2);
    KeyCodec::EncodeValueAsc(d_leap.value(), &k3);
    EXPECT_LT(k1, k2);
    EXPECT_LT(k2, k3);

    std::string tk1, tk2;
    KeyCodec::EncodeValueAsc(ts_pre.value(), &tk1);
    KeyCodec::EncodeValueAsc(ts.value(), &tk2);
    EXPECT_LT(tk1, tk2);
  }

  // RowCodec + Vector round-trip across all 3 new types
  std::vector<LogicalType> schema = {
      LogicalType::Numeric(10, 2), {TypeId::DATE}, {TypeId::TIMESTAMP}};
  auto num = Value::ParseFromText(schema[0], "12.34").value();
  std::vector<Value> row = {num, d_leap.value(), ts.value()};
  auto encoded = RowCodec::EncodeLiveRow(1, row);
  auto decoded =
      RowCodec::DecodeRow(encoded, schema, std::vector<uint32_t>{0, 1, 2});
  ASSERT_TRUE(decoded.ok());
  EXPECT_EQ(decoded.value()[0].ToPgText(), "12.34");
  EXPECT_EQ(decoded.value()[1].ToPgText(), "2000-02-29");
  EXPECT_EQ(decoded.value()[2].ToPgText(), "2026-11-27 19:03:19.123456");

  // Vector FLAT, CONSTANT, DICTIONARY slice + Flatten + CoW
  Vector v_num(schema[0], 4);
  v_num.SetValue(0, num);
  v_num.SetValue(1, Value::Null(schema[0]));
  v_num.SetNumeric(2, -55);
  EXPECT_EQ(v_num.GetValue(0).ToPgText(), "12.34");
  EXPECT_TRUE(v_num.GetValue(1).IsNull());
  EXPECT_EQ(v_num.GetValue(2).ToPgText(), "-0.55");

  Vector v_slice = v_num;
  SelectionVector sel{{2, 0}};
  v_slice.Slice(sel, 2);
  v_num.Reset();
  EXPECT_EQ(v_slice.GetValue(0).ToPgText(), "-0.55");
  EXPECT_EQ(v_slice.GetValue(1).ToPgText(), "12.34");
  v_slice.Flatten(2);
  EXPECT_EQ(v_slice.GetValue(0).ToPgText(), "-0.55");

  Vector v_date({TypeId::DATE}, 2);
  v_date.SetDate(0, d_leap.value().GetDate());
  EXPECT_EQ(v_date.GetValue(0).ToPgText(), "2000-02-29");

  Vector v_ts({TypeId::TIMESTAMP}, 2);
  v_ts.SetTimestamp(0, ts.value().GetTimestamp());
  EXPECT_EQ(v_ts.GetValue(0).ToPgText(), "2026-11-27 19:03:19.123456");

  // CONSTANT Vector for NUMERIC preserves precision/scale across rows
  Vector v_const_num(num);
  EXPECT_EQ(v_const_num.vector_type(), VectorType::CONSTANT);
  EXPECT_EQ(v_const_num.GetValue(0).ToPgText(), "12.34");
  EXPECT_EQ(v_const_num.GetValue(99).ToPgText(), "12.34");
  v_const_num.Flatten(3);
  EXPECT_EQ(v_const_num.vector_type(), VectorType::FLAT);
  EXPECT_EQ(v_const_num.GetValue(2).ToPgText(), "12.34");
}

TEST(TypesCodecTest, CatalogJsonPersistenceAndPgWireTypeMetadata) {
  auto tmp = FreshTestDir("rocksql_m3_cat_types_test");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), true).value();

    // Invalid NUMERIC precision rejected cleanly
    CreateTableRequest bad_req;
    bad_req.table_name = "bad_num";
    bad_req.columns = {{0, "n", LogicalType{TypeId::NUMERIC}, true}};
    EXPECT_EQ(test_helpers::TestCreateTable(cat.get(), eng.get(), bad_req)
                  .status()
                  .sql_state(),
              SqlState::SYNTAX_ERROR);

    CreateTableRequest req;
    req.table_name = "ledger";
    req.columns = {
        {0, "id", {TypeId::INT4}, false},
        {1, "amt", LogicalType::Numeric(12, 4), false},
        {2, "dt", {TypeId::DATE}, true},
        {3, "ts", {TypeId::TIMESTAMP}, true},
    };
    req.pk_column_names = {"id"};
    auto created = test_helpers::TestCreateTable(cat.get(), eng.get(), req);
    ASSERT_TRUE(created.ok()) << created.status().message();
  }

  // Reload from disk and verify precision/scale + types survive
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), true).value();
    auto tbl = cat->GetTable("public", "ledger");
    ASSERT_TRUE(tbl.ok()) << tbl.status().message();
    EXPECT_EQ(tbl.value()->columns[1].type, LogicalType::Numeric(12, 4));
    EXPECT_EQ(tbl.value()->columns[2].type, LogicalType{TypeId::DATE});
    EXPECT_EQ(tbl.value()->columns[3].type, LogicalType{TypeId::TIMESTAMP});
  }

  // Corrupt Protobuf metadata (invalid NUMERIC precision=0) must return
  // INTERNAL_ERROR on Catalog::Load.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TableCatalogEntry bad_num;
    bad_num.table_id = 100;
    bad_num.storage_id = 100;
    bad_num.schema_name = "public";
    bad_num.table_name = "bad_num";
    bad_num.pk_constraint_name = "bad_num_pkey";
    bad_num.schema_version = 1;
    bad_num.columns = {
        ColumnDef{0, "n", LogicalType{TypeId::NUMERIC, 0, 0}, false}};
    bad_num.pk_col_indices = {0};

    StorageWriteBatch batch = eng->NewWriteBatch();
    batch.PutUdt(KeyCodec::EncodeMetaTableKey(100), /*ts=*/1,
                 catalog_detail::SerializeTableProto(bad_num).value());
    ASSERT_TRUE(eng->WriteBatch(&batch, false).ok());

    auto cat = Catalog::Load(eng.get(), false);
    EXPECT_FALSE(cat.ok());
    EXPECT_EQ(cat.status().sql_state(), SqlState::INTERNAL_ERROR);
  }
  std::filesystem::remove_all(tmp);

  // PgWire OID & typlen check for NUMERIC(1700 -> -1), DATE(1082 -> 4), TIMESTAMP(1114 -> 8)
  int fds[2]{-1, -1};
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);
  QueryResult qr;
  qr.command_tag = "SELECT 1";
  qr.columns = {
      ColumnSchema{"n", LogicalType::Numeric(10, 2)},
      ColumnSchema{"d", LogicalType{TypeId::DATE}},
      ColumnSchema{"t", LogicalType{TypeId::TIMESTAMP}},
  };
  DataChunk chunk;
  chunk.Initialize(
      std::vector<LogicalType>{
          LogicalType::Numeric(10, 2),
          LogicalType{TypeId::DATE},
          LogicalType{TypeId::TIMESTAMP},
      },
      /*capacity=*/1);
  chunk.data(0).SetValue(
      0, Value::ParseFromText(LogicalType::Numeric(10, 2), "1.50").value());
  chunk.data(1).SetValue(
      0, Value::ParseFromText(LogicalType{TypeId::DATE}, "2026-11-27").value());
  chunk.data(2).SetValue(0, Value::ParseFromText(LogicalType{TypeId::TIMESTAMP},
                                                 "2026-11-27 10:00:00")
                                .value());
  chunk.SetCardinality(1);
  qr.chunks.push_back(std::move(chunk));
  ASSERT_TRUE(
      wire_test::RunOnFd(fds[1], [&](wire_async::BufferedAsyncStream& s) {
        return wire_async::SendQueryResult(s, qr);
      }).ok());

  char msg_type = 0;
  uint32_t net_len = 0;
  ReadRaw(fds[0], &msg_type, 1);
  ASSERT_EQ(msg_type, 'T');
  ReadRaw(fds[0], &net_len, 4);
  std::vector<uint8_t> body(ntohl(net_len) - 4u);
  ReadRaw(fds[0], body.data(), body.size());
  size_t pos = 2;  // skip col_count
  const uint32_t expected_oids[3] = {1700u, 1082u, 1114u};
  const int16_t expected_sizes[3] = {-1, 4, 8};
  for (int i = 0; i < 3; ++i) {
    (void)ReadCString(body, &pos);
    pos += 6;  // table_oid + col_attr
    EXPECT_EQ(ReadBeU32(body.data() + pos), expected_oids[i]);
    pos += 4;
    EXPECT_EQ(ReadBeI16(body.data() + pos), expected_sizes[i]);
    pos += 8;  // typlen + typmod + format
  }
  ::close(fds[0]);
  ::close(fds[1]);
}

TEST(TypesCodecTest, NumericUnaryPlusAndMinusExecutionAndFolding) {
  const LogicalType num_type = LogicalType::Numeric(10, 2);

  // 1. Flat DataChunk evaluation across positive, negative, zero, and NULL rows.
  DataChunk chunk;
  chunk.Initialize(std::vector<LogicalType>{num_type}, 4);
  chunk.data(0).SetValue(0, Value::ParseFromText(num_type, "12.34").value());
  chunk.data(0).SetValue(1, Value::ParseFromText(num_type, "-5.50").value());
  chunk.data(0).SetValue(2, Value::ParseFromText(num_type, "0.00").value());
  chunk.data(0).SetValue(3, Value::Null(num_type));
  chunk.SetCardinality(4);

  PhysicalUnaryExpr unary_plus(
      UnaryOp::PLUS, num_type,
      std::make_unique<PhysicalColumnRefExpr>(0, num_type));
  Vector out_plus(num_type, 4);
  Status st_plus = ExpressionExecutor::Evaluate(unary_plus, chunk, &out_plus);
  ASSERT_TRUE(st_plus.ok()) << st_plus.message();
  EXPECT_EQ(out_plus.GetValue(0).ToPgText(), "12.34");
  EXPECT_EQ(out_plus.GetValue(1).ToPgText(), "-5.50");
  EXPECT_EQ(out_plus.GetValue(2).ToPgText(), "0.00");
  EXPECT_TRUE(out_plus.GetValue(3).IsNull());
  EXPECT_EQ(out_plus.GetValue(3).Type(), num_type);

  PhysicalUnaryExpr unary_minus(
      UnaryOp::MINUS, num_type,
      std::make_unique<PhysicalColumnRefExpr>(0, num_type));
  Vector out_minus(num_type, 4);
  Status st_minus =
      ExpressionExecutor::Evaluate(unary_minus, chunk, &out_minus);
  ASSERT_TRUE(st_minus.ok()) << st_minus.message();
  EXPECT_EQ(out_minus.GetValue(0).ToPgText(), "-12.34");
  EXPECT_EQ(out_minus.GetValue(1).ToPgText(), "5.50");
  EXPECT_EQ(out_minus.GetValue(2).ToPgText(), "0.00");
  EXPECT_TRUE(out_minus.GetValue(3).IsNull());
  EXPECT_EQ(out_minus.GetValue(3).Type(), num_type);

  // 2. Constant vector evaluation for unary +/- on NUMERIC (including NULL).
  PhysicalUnaryExpr const_minus(
      UnaryOp::MINUS, num_type,
      std::make_unique<PhysicalConstantExpr>(
          Value::ParseFromText(num_type, "99.95").value()));
  Vector out_const(num_type, 4);
  ASSERT_TRUE(
      ExpressionExecutor::Evaluate(const_minus, chunk, &out_const).ok());
  EXPECT_EQ(out_const.vector_type(), VectorType::CONSTANT);
  EXPECT_EQ(out_const.GetValue(0).ToPgText(), "-99.95");

  PhysicalUnaryExpr const_null_minus(
      UnaryOp::MINUS, num_type,
      std::make_unique<PhysicalConstantExpr>(Value::Null(num_type)));
  ASSERT_TRUE(
      ExpressionExecutor::Evaluate(const_null_minus, chunk, &out_const).ok());
  EXPECT_EQ(out_const.vector_type(), VectorType::CONSTANT);
  EXPECT_TRUE(out_const.GetValue(0).IsNull());
  EXPECT_EQ(out_const.GetValue(0).Type(), num_type);

  // 3. Planner constant folding for unary + and - on NUMERIC(10, 2).
  BoundSelect sel;
  sel.select_list.push_back(BoundSelectItem{
      "pos", std::make_unique<BoundUnaryExpr>(
                 UnaryOp::PLUS, num_type,
                 std::make_unique<BoundConstantExpr>(
                     Value::ParseFromText(num_type, "4.25").value()))});
  sel.select_list.push_back(BoundSelectItem{
      "neg", std::make_unique<BoundUnaryExpr>(
                 UnaryOp::MINUS, num_type,
                 std::make_unique<BoundConstantExpr>(
                     Value::ParseFromText(num_type, "4.25").value()))});

  auto lplan = Planner::CreateLogicalPlan(sel);
  ASSERT_TRUE(lplan.ok()) << lplan.status().message();
  auto opt = Planner::OptimizeLogicalPlan(std::move(lplan).value(),
                                          OptimizerContext{});
  ASSERT_EQ(opt->kind, LogicalPlanKind::PROJECTION);
  const auto& proj = static_cast<const LogicalProjection&>(*opt);
  ASSERT_EQ(proj.expressions.size(), 2u);
  ASSERT_EQ(proj.expressions[0]->kind, BoundExprKind::CONSTANT);
  ASSERT_EQ(proj.expressions[1]->kind, BoundExprKind::CONSTANT);
  EXPECT_EQ(static_cast<const BoundConstantExpr&>(*proj.expressions[0])
                .value.ToPgText(),
            "4.25");
  EXPECT_EQ(static_cast<const BoundConstantExpr&>(*proj.expressions[1])
                .value.ToPgText(),
            "-4.25");
}

TEST(TypesCodecTest, DateToTimestampOverflowReturnsNumericOutOfRange) {
  // Max days whose product with kUsecsPerDay (86,400,000,000) fits in int64_t
  // is +-106,751,991. One day beyond must fail cleanly with SQLSTATE 22003
  // rather than signed integer overflow UB.
  constexpr int32_t kMaxSafeDays = 106'751'991;

  auto pos_ok = Value::MakeDate(kMaxSafeDays).CastTo({TypeId::TIMESTAMP});
  ASSERT_TRUE(pos_ok.ok()) << pos_ok.status().message();
  EXPECT_EQ(pos_ok.value().GetTimestamp(),
            static_cast<int64_t>(kMaxSafeDays) * 86'400'000'000LL);

  auto neg_ok = Value::MakeDate(-kMaxSafeDays).CastTo({TypeId::TIMESTAMP});
  ASSERT_TRUE(neg_ok.ok()) << neg_ok.status().message();
  EXPECT_EQ(neg_ok.value().GetTimestamp(),
            static_cast<int64_t>(-kMaxSafeDays) * 86'400'000'000LL);

  auto pos_ov = Value::MakeDate(kMaxSafeDays + 1).CastTo({TypeId::TIMESTAMP});
  EXPECT_FALSE(pos_ov.ok());
  EXPECT_EQ(pos_ov.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  auto neg_ov =
      Value::MakeDate(-(kMaxSafeDays + 1)).CastTo({TypeId::TIMESTAMP});
  EXPECT_FALSE(neg_ov.ok());
  EXPECT_EQ(neg_ov.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  auto extreme_pos = Value::MakeDate(2'000'000'000).CastTo({TypeId::TIMESTAMP});
  EXPECT_FALSE(extreme_pos.ok());
  EXPECT_EQ(extreme_pos.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  auto extreme_neg =
      Value::MakeDate(-2'000'000'000).CastTo({TypeId::TIMESTAMP});
  EXPECT_FALSE(extreme_neg.ok());
  EXPECT_EQ(extreme_neg.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
}
