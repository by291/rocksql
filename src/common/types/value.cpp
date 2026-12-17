// =============================================================================
// common/types/value.cpp — Core `Value` Dispatch (`ToPgText`, `ParseFromText`, `CastTo`)
// =============================================================================
//
// Houses `Value` composite constructors/accessors plus top-level dispatch for
// `ToPgText`, `ParseFromText`, and `CastTo`. Domain-specific formatting,
// parsing, and checked casting live in the sibling translation units:
//   - `common/types/value_datetime.cpp`     (civil calendar, temporal & interval)
//   - `common/types/value_numeric_cast.cpp` (numeric/int/float8/uuid/bytea casts)
//   - `common/types/value_composite.cpp`    (`ARRAY` & `STRUCT` recursive text I/O)
// =============================================================================

#include "common/types/value.hpp"
#include "common/types/value_internal.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/types/geometry_codec.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/timezone.hpp"
#include "common/types/vector_codec.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// Composite `Value` Construction & Access
// -----------------------------------------------------------------------------

bool Value::CompositeValues::operator==(
    const CompositeValues& other) const noexcept {
  if (elements == other.elements) {
    return true;
  }
  if (elements == nullptr || other.elements == nullptr) {
    return false;
  }
  return *elements == *other.elements;
}

Value Value::MakeArray(LogicalType array_type, std::vector<Value> elems) {
  assert(array_type.id == TypeId::ARRAY &&
         "Value::MakeArray requires TypeId::ARRAY");

  const LogicalType& elem_type = array_type.ArrayElemType();
  for (Value& e : elems) {
    if (e.IsNull() && !(e.Type() == elem_type)) {
      e = Value::Null(elem_type);
    }
  }

  auto ptr = std::make_shared<std::vector<Value>>(std::move(elems));
  return Value(std::move(array_type), CompositeValues{std::move(ptr)});
}

Value Value::MakeStruct(LogicalType struct_type, std::vector<Value> fields) {
  assert(struct_type.id == TypeId::STRUCT &&
         "Value::MakeStruct requires TypeId::STRUCT");

  const auto& defs = struct_type.StructFields();
  assert(fields.size() == defs.size() &&
         "Value::MakeStruct field count mismatch");

  for (size_t i = 0; i < fields.size(); ++i) {
    if (fields[i].IsNull() && !(fields[i].Type() == defs[i].type)) {
      fields[i] = Value::Null(defs[i].type);
    }
  }

  auto ptr = std::make_shared<std::vector<Value>>(std::move(fields));
  return Value(std::move(struct_type), CompositeValues{std::move(ptr)});
}

const std::vector<Value>& Value::GetArray() const {
  static const std::vector<Value> kEmpty;
  const CompositeValues& cv = Expect<CompositeValues>(TypeId::ARRAY);
  return (cv.elements != nullptr) ? *cv.elements : kEmpty;
}

const std::vector<Value>& Value::GetStruct() const {
  static const std::vector<Value> kEmpty;
  const CompositeValues& cv = Expect<CompositeValues>(TypeId::STRUCT);
  return (cv.elements != nullptr) ? *cv.elements : kEmpty;
}

// -----------------------------------------------------------------------------
// PostgreSQL Wire-Text Formatting (`Value::ToPgText`)
// -----------------------------------------------------------------------------

std::string Value::ToPgText(const TimeZoneSpec* tz) const {
  if (IsNull()) {
    return "NULL";
  }

  switch (type_.id) {
    case TypeId::BOOLEAN:
      // PostgreSQL wire text format encodes booleans as "t" and "f".
      return GetBool() ? "t" : "f";

    case TypeId::INT4: {
      char buf[16];
      return std::string(scalar_cast::FormatInt4ToBuf(GetInt4(), buf));
    }

    case TypeId::INT8: {
      char buf[32];
      return std::string(scalar_cast::FormatInt8ToBuf(GetInt8(), buf));
    }

    case TypeId::FLOAT8:
      return scalar_cast::FormatFloat8Raw(GetFloat8());

    case TypeId::TEXT:
      return GetText();

    case TypeId::NUMERIC:
      return scalar_cast::FormatNumericRaw(GetNumeric(), type_.scale);

    case TypeId::DATE:
      return value_detail::FormatIsoDate(static_cast<int64_t>(GetDate()));

    case TypeId::TIMESTAMP:
      return scalar_cast::FormatTimestampRaw(GetTimestamp());

    case TypeId::TIMESTAMPTZ:
      return scalar_cast::FormatTimestampTzRaw(GetTimestampTz(), tz);

    case TypeId::INTERVAL:
      return value_detail::FormatPgInterval(GetInterval());

    case TypeId::UUID:
      return value_detail::FormatPgUuid(GetUuid());

    case TypeId::BYTEA:
      return value_detail::FormatPgBytea(GetBytea());

    case TypeId::JSONB:
      return jsonb::FormatBinaryToText(GetJsonb());

    case TypeId::JSONPATH:
      return GetJsonpath();

    case TypeId::VECTOR:
      return vector_codec::FormatVectorText(GetVectorBytes());

    case TypeId::GEOMETRY: {
      auto hex = geometry_codec::FormatEwkbHex(GetGeometryBytes());
      return hex.ok() ? std::move(hex).value() : std::string{};
    }

    case TypeId::ARRAY:
      return value_detail::FormatArrayPgText(GetArray(), tz);

    case TypeId::STRUCT:
      return value_detail::FormatStructPgText(GetStruct(), tz);

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return "NULL";
  }

  return "NULL";
}

// -----------------------------------------------------------------------------
// PostgreSQL Text Parsing (`Value::ParseFromText`)
// -----------------------------------------------------------------------------

Result<Value> Value::ParseFromText(const LogicalType& type,
                                   std::string_view text,
                                   const TimeZoneSpec* tz) {
  switch (type.id) {
    case TypeId::BOOLEAN: {
      auto parsed = scalar_cast::ParseBoolRaw(text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeBool(parsed.value());
    }

    case TypeId::INT4: {
      auto parsed = scalar_cast::ParseInt4Raw(text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeInt4(parsed.value());
    }

    case TypeId::INT8: {
      auto parsed = scalar_cast::ParseInt8Raw(text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeInt8(parsed.value());
    }

    case TypeId::FLOAT8: {
      auto parsed = scalar_cast::ParseFloat8Raw(text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeFloat8(parsed.value());
    }

    case TypeId::TEXT:
      // TEXT accepts arbitrary bytes verbatim without trimming whitespace.
      return Value::MakeText(std::string(text));

    case TypeId::NUMERIC: {
      const LogicalType norm = value_detail::NormalizeNumericType(type);
      auto parsed = scalar_cast::ParseNumericRaw(norm, text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeNumeric(parsed.value(), norm.precision, norm.scale);
    }

    case TypeId::DATE: {
      auto parsed = scalar_cast::ParseDateRaw(text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeDate(parsed.value());
    }

    case TypeId::TIMESTAMP: {
      auto parsed = scalar_cast::ParseTimestampRaw(text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeTimestamp(parsed.value());
    }

    case TypeId::TIMESTAMPTZ: {
      auto parsed = scalar_cast::ParseTimestampTzRaw(text, tz);
      if (!parsed.ok()) {
        return parsed.status();
      }
      return Value::MakeTimestampTz(parsed.value());
    }

    case TypeId::INTERVAL:
      return value_detail::ParseIntervalText(text);

    case TypeId::UUID:
      return value_detail::ParseUuidText(text);

    case TypeId::BYTEA:
      return value_detail::ParseByteaText(text);

    case TypeId::JSONB: {
      auto bin = jsonb::ParseTextToBinary(text);
      if (!bin.ok()) {
        return bin.status();
      }
      return Value::MakeJsonb(std::move(bin).value());
    }

    case TypeId::JSONPATH: {
      auto canonical = jsonpath::ParseAndCanonicalizeJsonPath(text);
      if (!canonical.ok()) {
        return canonical.status();
      }
      return Value::MakeJsonpath(std::move(canonical).value());
    }

    case TypeId::VECTOR: {
      auto packed = vector_codec::ParseVectorText(text, type.vector_dim);
      if (!packed.ok()) {
        return packed.status();
      }
      return Value::MakeVector(std::move(packed).value(), type.vector_dim);
    }

    case TypeId::GEOMETRY: {
      auto rsg1 = geometry_codec::ParseText(text);
      if (!rsg1.ok()) {
        return rsg1.status();
      }
      if (Status st = geometry_codec::ValidateTypmod(
              rsg1.value(), type.GeomSubtype(), type.GeomSrid());
          !st.ok()) {
        return st;
      }
      return Value::MakeGeometry(std::move(rsg1).value(), type.GeomSubtype(),
                                 type.GeomSrid());
    }

    case TypeId::ARRAY:
      return value_detail::ParseArrayTextRec(type, text, /*depth=*/0, tz);

    case TypeId::STRUCT:
      return value_detail::ParseStructTextRec(type, text, /*depth=*/0, tz);

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "cannot parse text literal into " + type.Name());
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Unknown TypeId in ParseFromText");
}

// -----------------------------------------------------------------------------
// Checked Type Conversion (`Value::CastTo`)
// -----------------------------------------------------------------------------

Result<Value> Value::CastTo(LogicalType target, const TimeZoneSpec* tz) const {
  const TimeZoneSpec* active_tz = (tz != nullptr) ? tz : UtcTimeZone().get();
  if (target.id == TypeId::INVALID) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Cannot cast to INVALID type");
  }

  if (target.id == TypeId::NUMERIC) {
    target = value_detail::NormalizeNumericType(target);
  }

  if (IsNull()) {
    return Value::Null(target);
  }

  if (target.id == TypeId::SQL_NULL) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "Cannot cast non-null value to untyped NULL");
  }

  if (type_ == target) {
    return *this;
  }

  if (type_.id == TypeId::NUMERIC && target.id == TypeId::NUMERIC) {
    auto rescaled =
        scalar_cast::RescaleNumericRaw(GetNumeric(), type_.scale, target);
    if (!rescaled.ok()) {
      return rescaled.status();
    }
    return Value::MakeNumeric(rescaled.value(), target.precision, target.scale);
  }

  if (type_.id == TypeId::VECTOR && target.id == TypeId::VECTOR) {
    const std::string& raw = GetVectorBytes();
    if (Status st = vector_codec::ValidateVectorBytes(raw, target.vector_dim);
        !st.ok()) {
      return st;
    }
    return Value::MakeVector(raw, target.vector_dim);
  }

  if (type_.id == TypeId::GEOMETRY && target.id == TypeId::GEOMETRY) {
    const std::string& raw = GetGeometryBytes();
    if (Status st = geometry_codec::ValidateTypmod(raw, target.GeomSubtype(),
                                                   target.GeomSrid());
        !st.ok()) {
      return st;
    }
    return Value::MakeGeometry(raw, target.GeomSubtype(), target.GeomSrid());
  }

  if (target.id == TypeId::TEXT) {
    return Value::MakeText(ToPgText(active_tz));
  }

  if (type_.id == TypeId::TEXT) {
    return ParseFromText(target, GetText(), active_tz);
  }

  switch (type_.id) {
    case TypeId::BOOLEAN: {
      const bool b = GetBool();
      if (target.id == TypeId::INT4) {
        return Value::MakeInt4(b ? 1 : 0);
      }
      if (target.id == TypeId::INT8) {
        return Value::MakeInt8(b ? 1 : 0);
      }
      break;
    }

    case TypeId::INT4: {
      const int32_t v = GetInt4();
      if (target.id == TypeId::INT8) {
        return Value::MakeInt8(static_cast<int64_t>(v));
      }
      if (target.id == TypeId::FLOAT8) {
        return Value::MakeFloat8(static_cast<double>(v));
      }
      if (target.id == TypeId::BOOLEAN) {
        return Value::MakeBool(v != 0);
      }
      if (target.id == TypeId::NUMERIC) {
        auto rescaled = scalar_cast::RescaleNumericRaw(static_cast<Int128>(v),
                                                       /*src_scale=*/0, target);
        if (!rescaled.ok()) {
          return rescaled.status();
        }
        return Value::MakeNumeric(rescaled.value(), target.precision,
                                  target.scale);
      }
      break;
    }

    case TypeId::INT8: {
      const int64_t v = GetInt8();
      if (target.id == TypeId::INT4) {
        if (v < std::numeric_limits<int32_t>::min() ||
            v > std::numeric_limits<int32_t>::max()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        return Value::MakeInt4(static_cast<int32_t>(v));
      }
      if (target.id == TypeId::FLOAT8) {
        return Value::MakeFloat8(static_cast<double>(v));
      }
      if (target.id == TypeId::BOOLEAN) {
        return Value::MakeBool(v != 0);
      }
      if (target.id == TypeId::NUMERIC) {
        auto rescaled = scalar_cast::RescaleNumericRaw(static_cast<Int128>(v),
                                                       /*src_scale=*/0, target);
        if (!rescaled.ok()) {
          return rescaled.status();
        }
        return Value::MakeNumeric(rescaled.value(), target.precision,
                                  target.scale);
      }
      break;
    }

    case TypeId::FLOAT8: {
      const double d = GetFloat8();
      if (target.id == TypeId::INT4) {
        auto res = scalar_cast::Float8ToInt4(d);
        if (!res.ok()) {
          return res.status();
        }
        return Value::MakeInt4(res.value());
      }
      if (target.id == TypeId::INT8) {
        auto res = scalar_cast::Float8ToInt8(d);
        if (!res.ok()) {
          return res.status();
        }
        return Value::MakeInt8(res.value());
      }
      if (target.id == TypeId::NUMERIC) {
        auto res = scalar_cast::Float8ToNumericRaw(d, target);
        if (!res.ok()) {
          return res.status();
        }
        return Value::MakeNumeric(res.value(), target.precision, target.scale);
      }
      break;
    }

    case TypeId::NUMERIC: {
      const Int128 raw = GetNumeric();
      if (target.id == TypeId::INT4) {
        auto res = scalar_cast::NumericToInt4(raw, type_.scale);
        if (!res.ok()) {
          return res.status();
        }
        return Value::MakeInt4(res.value());
      }
      if (target.id == TypeId::INT8) {
        auto res = scalar_cast::NumericToInt8(raw, type_.scale);
        if (!res.ok()) {
          return res.status();
        }
        return Value::MakeInt8(res.value());
      }
      if (target.id == TypeId::FLOAT8) {
        auto res = scalar_cast::NumericToFloat8(raw, type_.scale);
        if (!res.ok()) {
          return res.status();
        }
        return Value::MakeFloat8(res.value());
      }
      break;
    }

    case TypeId::DATE: {
      if (target.id == TypeId::TIMESTAMP) {
        int64_t usecs = 0;
        if (__builtin_mul_overflow(static_cast<int64_t>(GetDate()),
                                   kUsecsPerDay, &usecs)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "timestamp out of range");
        }
        return Value::MakeTimestamp(usecs);
      }
      if (target.id == TypeId::TIMESTAMPTZ) {
        int64_t local_usecs = 0;
        if (__builtin_mul_overflow(static_cast<int64_t>(GetDate()),
                                   kUsecsPerDay, &local_usecs)) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "timestamp out of range");
        }
        return Value::MakeTimestampTz(active_tz->LocalToUtc(local_usecs));
      }
      break;
    }

    case TypeId::TIMESTAMP: {
      if (target.id == TypeId::DATE) {
        const auto [pg_days, rem_usecs] =
            value_detail::FloorDivTimestamp(GetTimestamp());
        (void)rem_usecs;
        if (pg_days < std::numeric_limits<int32_t>::min() ||
            pg_days > std::numeric_limits<int32_t>::max()) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "date out of range");
        }
        return Value::MakeDate(static_cast<int32_t>(pg_days));
      }
      if (target.id == TypeId::TIMESTAMPTZ) {
        return Value::MakeTimestampTz(active_tz->LocalToUtc(GetTimestamp()));
      }
      break;
    }

    case TypeId::TIMESTAMPTZ: {
      if (target.id == TypeId::TIMESTAMP) {
        const LocalTimeInfo local = active_tz->UtcToLocal(GetTimestampTz());
        return Value::MakeTimestamp(local.local_pg_usecs);
      }
      if (target.id == TypeId::DATE) {
        const LocalTimeInfo local = active_tz->UtcToLocal(GetTimestampTz());
        const auto [pg_days, rem_usecs] =
            value_detail::FloorDivTimestamp(local.local_pg_usecs);
        (void)rem_usecs;
        if (pg_days < std::numeric_limits<int32_t>::min() ||
            pg_days > std::numeric_limits<int32_t>::max()) {
          return Status::Error(SqlState::INVALID_DATETIME_FORMAT,
                               "date out of range");
        }
        return Value::MakeDate(static_cast<int32_t>(pg_days));
      }
      break;
    }

    case TypeId::JSONB: {
      // PostgreSQL supports casting scalar JSONB booleans and numbers directly
      // to `BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, and `NUMERIC`. Read scalar
      // binary payloads directly with zero DOM allocation.
      const std::string_view bin = GetJsonb();
      if (target.id == TypeId::BOOLEAN) {
        const auto b = jsonb::BinaryReadScalarBool(bin);
        if (!b.has_value()) {
          return Status::Error(SqlState::DATATYPE_MISMATCH,
                               "cannot cast jsonb value to type boolean");
        }
        return Value::MakeBool(*b);
      }
      if (target.IsNumeric()) {
        const auto raw_num = jsonb::BinaryReadScalarNumberRaw(bin);
        if (!raw_num.has_value()) {
          return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                                "cannot cast jsonb value to type {}",
                                target.Name());
        }
        return ParseFromText(target, *raw_num);
      }
      break;
    }

    case TypeId::ARRAY: {
      if (target.id == TypeId::ARRAY) {
        const LogicalType& dst_elem = target.ArrayElemType();
        const auto& src_elems = GetArray();
        std::vector<Value> out_elems;
        out_elems.reserve(src_elems.size());
        for (const Value& e : src_elems) {
          auto casted = e.CastTo(dst_elem, active_tz);
          if (!casted.ok()) {
            return casted.status();
          }
          out_elems.push_back(std::move(casted).value());
        }
        return Value::MakeArray(target, std::move(out_elems));
      }
      if (target.id == TypeId::JSONB) {
        auto node = jsonb::ValueToJsonbNode(*this, active_tz);
        if (!node.ok()) {
          return node.status();
        }
        return Value::MakeJsonb(jsonb::EncodeNodeToBinary(node.value()));
      }
      if (target.id == TypeId::VECTOR) {
        const auto& src_elems = GetArray();
        std::vector<float> floats;
        floats.reserve(src_elems.size());
        for (const Value& e : src_elems) {
          if (e.IsNull()) {
            return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                                 "array must not contain nulls");
          }
          auto f8 = e.CastTo(LogicalType{TypeId::FLOAT8}, active_tz);
          if (!f8.ok()) {
            return f8.status();
          }
          const double d = f8.value().GetFloat8();
          if (std::isnan(d)) {
            return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                                 "NaN not allowed in vector");
          }
          if (!std::isfinite(d) || !std::isfinite(static_cast<float>(d))) {
            return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                                 "infinite value not allowed in vector");
          }
          floats.push_back(static_cast<float>(d));
        }
        auto packed = vector_codec::EncodeFloats(floats, target.vector_dim);
        if (!packed.ok()) {
          return packed.status();
        }
        return Value::MakeVector(std::move(packed).value(), target.vector_dim);
      }
      break;
    }

    case TypeId::VECTOR: {
      if (target.id == TypeId::ARRAY && target.ArrayElemType().IsNumeric()) {
        const std::string& raw = GetVectorBytes();
        const size_t dim = vector_codec::VectorDim(raw);
        const LogicalType& dst_elem = target.ArrayElemType();
        std::vector<Value> out_elems;
        out_elems.reserve(dim);
        for (size_t i = 0; i < dim; ++i) {
          Value fval = Value::MakeFloat8(
              static_cast<double>(vector_codec::ReadFloatAt(raw, i)));
          auto casted = fval.CastTo(dst_elem, active_tz);
          if (!casted.ok()) {
            return casted.status();
          }
          out_elems.push_back(std::move(casted).value());
        }
        return Value::MakeArray(target, std::move(out_elems));
      }
      break;
    }

    case TypeId::GEOMETRY: {
      if (target.id == TypeId::BYTEA) {
        auto wkb = geometry_codec::FormatWkb(GetGeometryBytes());
        if (!wkb.ok()) {
          return wkb.status();
        }
        return Value::MakeBytea(std::move(wkb).value());
      }
      break;
    }

    case TypeId::BYTEA: {
      if (target.id == TypeId::GEOMETRY) {
        auto rsg1 = geometry_codec::EncodeFromWkb(GetBytea());
        if (!rsg1.ok()) {
          return rsg1.status();
        }
        if (Status st = geometry_codec::ValidateTypmod(
                rsg1.value(), target.GeomSubtype(), target.GeomSrid());
            !st.ok()) {
          return st;
        }
        return Value::MakeGeometry(std::move(rsg1).value(),
                                   target.GeomSubtype(), target.GeomSrid());
      }
      break;
    }

    case TypeId::STRUCT: {
      if (target.id == TypeId::STRUCT) {
        const auto& src_fields = GetStruct();
        const auto& dst_defs = target.StructFields();
        if (src_fields.size() != dst_defs.size()) {
          return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                                "cannot cast type {} to {}", type_.Name(),
                                target.Name());
        }
        std::vector<Value> out_fields;
        out_fields.reserve(dst_defs.size());
        for (size_t i = 0; i < dst_defs.size(); ++i) {
          auto casted = src_fields[i].CastTo(dst_defs[i].type, active_tz);
          if (!casted.ok()) {
            return casted.status();
          }
          out_fields.push_back(std::move(casted).value());
        }
        return Value::MakeStruct(target, std::move(out_fields));
      }
      if (target.id == TypeId::JSONB) {
        auto node = jsonb::ValueToJsonbNode(*this, active_tz);
        if (!node.ok()) {
          return node.status();
        }
        return Value::MakeJsonb(jsonb::EncodeNodeToBinary(node.value()));
      }
      break;
    }

    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::JSONPATH:
    case TypeId::TEXT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      break;
  }

  return Status::Error(
      SqlState::FEATURE_NOT_SUPPORTED,
      "cannot cast type " + type_.Name() + " to " + target.Name());
}

}  // namespace rocksql
