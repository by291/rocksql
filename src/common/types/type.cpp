// =============================================================================
// common/types/type.cpp — Recursive LogicalType, ExtraTypeInfo & CommonSuperType
// =============================================================================
//
// Implements non-trivial recursive operations on `LogicalType`:
//   - Factory constructors (`Array`, `Struct`) and safe metadata accessors
//   - Deep structural `operator==`, `NestingDepth`, and `TypeContains`
//   - PostgreSQL OID bidirectional mapping (`PgOid` / `FromPgOid`)
//   - Human-readable `Name()` formatting for diagnostics and `EXPLAIN`
//   - Strictly commutative `CommonSuperType` across scalar, array, and struct
//     lattices.
// =============================================================================

#include "common/types/type.hpp"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace rocksql {

bool ArrayTypeInfo::Equals(const ExtraTypeInfo& other) const noexcept {
  if (other.kind != ExtraTypeInfoKind::ARRAY) {
    return false;
  }
  const auto& rhs = static_cast<const ArrayTypeInfo&>(other);
  return elem_type == rhs.elem_type;
}

bool StructTypeInfo::Equals(const ExtraTypeInfo& other) const noexcept {
  if (other.kind != ExtraTypeInfoKind::STRUCT) {
    return false;
  }
  const auto& rhs = static_cast<const StructTypeInfo&>(other);
  return type_oid == rhs.type_oid && fields == rhs.fields;
}

bool GeometryTypeInfo::Equals(const ExtraTypeInfo& other) const noexcept {
  if (other.kind != ExtraTypeInfoKind::GEOMETRY) {
    return false;
  }
  const auto& rhs = static_cast<const GeometryTypeInfo&>(other);
  return subtype == rhs.subtype && srid == rhs.srid;
}

LogicalType LogicalType::Geometry(GeometrySubtype subtype, int32_t srid) {
  if (subtype == GeometrySubtype::ANY && srid == 0) {
    return LogicalType{TypeId::GEOMETRY};
  }
  auto info = std::make_shared<GeometryTypeInfo>(subtype, srid);
  return LogicalType{TypeId::GEOMETRY, 0, 0, 0, std::move(info)};
}

LogicalType LogicalType::Array(LogicalType elem_type) {
  auto info = std::make_shared<ArrayTypeInfo>(std::move(elem_type));
  return LogicalType{TypeId::ARRAY, 0, 0, 0, std::move(info)};
}

LogicalType LogicalType::Struct(std::vector<StructField> fields,
                                std::string type_name, uint32_t type_oid) {
  auto info = std::make_shared<StructTypeInfo>(std::move(fields),
                                               std::move(type_name), type_oid);
  return LogicalType{TypeId::STRUCT, 0, 0, 0, std::move(info)};
}

const LogicalType& LogicalType::ArrayElemType() const {
  static const LogicalType kInvalid{TypeId::INVALID};
  if (id != TypeId::ARRAY || extra_info == nullptr ||
      extra_info->kind != ExtraTypeInfoKind::ARRAY) {
    assert(false && "LogicalType::ArrayElemType called on non-ARRAY type");
    return kInvalid;
  }
  return static_cast<const ArrayTypeInfo&>(*extra_info).elem_type;
}

const std::vector<StructField>& LogicalType::StructFields() const {
  static const std::vector<StructField> kEmpty;
  if (id != TypeId::STRUCT || extra_info == nullptr ||
      extra_info->kind != ExtraTypeInfoKind::STRUCT) {
    assert(false && "LogicalType::StructFields called on non-STRUCT type");
    return kEmpty;
  }
  return static_cast<const StructTypeInfo&>(*extra_info).fields;
}

const StructTypeInfo* LogicalType::GetStructInfo() const noexcept {
  if (id != TypeId::STRUCT || extra_info == nullptr ||
      extra_info->kind != ExtraTypeInfoKind::STRUCT) {
    return nullptr;
  }
  return static_cast<const StructTypeInfo*>(extra_info.get());
}

GeometrySubtype LogicalType::GeomSubtype() const noexcept {
  if (id != TypeId::GEOMETRY || extra_info == nullptr ||
      extra_info->kind != ExtraTypeInfoKind::GEOMETRY) {
    return GeometrySubtype::ANY;
  }
  return static_cast<const GeometryTypeInfo*>(extra_info.get())->subtype;
}

int32_t LogicalType::GeomSrid() const noexcept {
  if (id != TypeId::GEOMETRY || extra_info == nullptr ||
      extra_info->kind != ExtraTypeInfoKind::GEOMETRY) {
    return 0;
  }
  return static_cast<const GeometryTypeInfo*>(extra_info.get())->srid;
}

uint8_t LogicalType::NestingDepth() const noexcept {
  if (id == TypeId::ARRAY && extra_info != nullptr &&
      extra_info->kind == ExtraTypeInfoKind::ARRAY) {
    const uint8_t child =
        static_cast<const ArrayTypeInfo&>(*extra_info).elem_type.NestingDepth();
    return static_cast<uint8_t>(
        std::min<int>(255, static_cast<int>(child) + 1));
  }
  if (id == TypeId::STRUCT && extra_info != nullptr &&
      extra_info->kind == ExtraTypeInfoKind::STRUCT) {
    uint8_t max_child = 0;
    for (const StructField& f :
         static_cast<const StructTypeInfo&>(*extra_info).fields) {
      max_child = std::max(max_child, f.type.NestingDepth());
    }
    return static_cast<uint8_t>(
        std::min<int>(255, static_cast<int>(max_child) + 1));
  }
  return 0;
}

uint32_t LogicalType::PgOid() const noexcept {
  switch (id) {
    case TypeId::BOOLEAN:
      return 16;
    case TypeId::BYTEA:
      return 17;
    case TypeId::INT8:
      return 20;
    case TypeId::INT4:
      return 23;
    case TypeId::TEXT:
      return 25;
    case TypeId::FLOAT8:
      return 701;
    case TypeId::SQL_NULL:
      return 705;  // PG UNKNOWNOID for untyped NULL/unknown constants
    case TypeId::DATE:
      return 1082;
    case TypeId::TIMESTAMP:
      return 1114;
    case TypeId::TIMESTAMPTZ:
      return 1184;
    case TypeId::INTERVAL:
      return 1186;
    case TypeId::NUMERIC:
      return 1700;
    case TypeId::UUID:
      return 2950;
    case TypeId::JSONB:
      return 3802;
    case TypeId::JSONPATH:
      return kJsonPathPgOid;
    case TypeId::VECTOR:
      return kVectorPgOid;
    case TypeId::GEOMETRY:
      return kGeometryPgOid;
    case TypeId::ARRAY: {
      if (extra_info == nullptr ||
          extra_info->kind != ExtraTypeInfoKind::ARRAY) {
        return 2277;  // PG anyarray
      }
      // PostgreSQL uses the innermost element's array OID for multi-dimensional
      // arrays (`int[][]` -> `_int4` = 1007) so `psycopg`/`libpq` decode
      // nested `{{1,2},{3,4}}` directly into nested lists.
      const LogicalType* elem =
          &static_cast<const ArrayTypeInfo&>(*extra_info).elem_type;
      while (elem->id == TypeId::ARRAY && elem->extra_info != nullptr &&
             elem->extra_info->kind == ExtraTypeInfoKind::ARRAY) {
        elem = &static_cast<const ArrayTypeInfo&>(*elem->extra_info).elem_type;
      }
      switch (elem->id) {
        case TypeId::BOOLEAN:
          return 1000;  // _bool
        case TypeId::BYTEA:
          return 1001;  // _bytea
        case TypeId::INT4:
          return 1007;  // _int4
        case TypeId::TEXT:
          return 1009;  // _text
        case TypeId::INT8:
          return 1016;  // _int8
        case TypeId::FLOAT8:
          return 1022;  // _float8
        case TypeId::TIMESTAMP:
          return 1115;  // _timestamp
        case TypeId::DATE:
          return 1182;  // _date
        case TypeId::TIMESTAMPTZ:
          return 1185;  // _timestamptz
        case TypeId::INTERVAL:
          return 1187;  // _interval
        case TypeId::NUMERIC:
          return 1231;  // _numeric
        case TypeId::UUID:
          return 2951;  // _uuid
        case TypeId::JSONB:
          return 3807;  // _jsonb
        case TypeId::JSONPATH:
          return kJsonPathArrayPgOid;  // _jsonpath
        case TypeId::VECTOR:
          return kVectorArrayPgOid;  // _vector
        case TypeId::GEOMETRY:
          return kGeometryArrayPgOid;  // _geometry
        case TypeId::STRUCT:
          return 2287;  // _record
        case TypeId::SQL_NULL:
        case TypeId::INVALID:
        case TypeId::ARRAY:
          return 2277;  // anyarray
      }
      return 2277;
    }
    case TypeId::STRUCT: {
      if (const StructTypeInfo* si = GetStructInfo();
          si != nullptr && si->type_oid != 0) {
        return si->type_oid;
      }
      return 2249;  // PG RECORDOID
    }
    case TypeId::INVALID:
      return 0;  // PG InvalidOid
  }
  return 0;
}

LogicalType LogicalType::FromPgOid(uint32_t oid) {
  switch (oid) {
    case 0:
      return LogicalType{TypeId::SQL_NULL};
    case 16:
      return LogicalType{TypeId::BOOLEAN};
    case 17:
      return LogicalType{TypeId::BYTEA};
    case 20:
    case 26:
      return LogicalType{TypeId::INT8};
    case 21:
    case 23:
      return LogicalType{TypeId::INT4};
    case 18:
    case 19:
    case 25:
    case 1042:
    case 1043:
      return LogicalType{TypeId::TEXT};
    case 114:
    case 3802:
      return LogicalType{TypeId::JSONB};
    case kJsonPathPgOid:
      return LogicalType{TypeId::JSONPATH};
    case 700:
    case 701:
      return LogicalType{TypeId::FLOAT8};
    case 1082:
      return LogicalType{TypeId::DATE};
    case 1114:
      return LogicalType{TypeId::TIMESTAMP};
    case 1184:
      return LogicalType{TypeId::TIMESTAMPTZ};
    case 1186:
      return LogicalType{TypeId::INTERVAL};
    case 1700:
      return Numeric();
    case 2950:
      return LogicalType{TypeId::UUID};
    case kVectorPgOid:
      return LogicalType::Vector();
    case kGeometryPgOid:
      return LogicalType::Geometry();

    // Standard PostgreSQL built-in array OIDs.
    case 1000:
      return Array(LogicalType{TypeId::BOOLEAN});
    case 1001:
      return Array(LogicalType{TypeId::BYTEA});
    case 1005:  // _int2
    case 1007:  // _int4
      return Array(LogicalType{TypeId::INT4});
    case 1002:  // _char
    case 1003:  // _name
    case 1009:  // _text
    case 1014:  // _bpchar
    case 1015:  // _varchar
      return Array(LogicalType{TypeId::TEXT});
    case 1016:  // _int8
    case 1028:  // _oid
      return Array(LogicalType{TypeId::INT8});
    case 1021:  // _float4
    case 1022:  // _float8
      return Array(LogicalType{TypeId::FLOAT8});
    case 1115:  // _timestamp
      return Array(LogicalType{TypeId::TIMESTAMP});
    case 1182:  // _date
      return Array(LogicalType{TypeId::DATE});
    case 1185:  // _timestamptz
      return Array(LogicalType{TypeId::TIMESTAMPTZ});
    case 1187:  // _interval
      return Array(LogicalType{TypeId::INTERVAL});
    case 1231:  // _numeric
      return Array(Numeric());
    case 2951:  // _uuid
      return Array(LogicalType{TypeId::UUID});
    case 199:   // _json
    case 3807:  // _jsonb
      return Array(LogicalType{TypeId::JSONB});
    case kJsonPathArrayPgOid:
      return Array(LogicalType{TypeId::JSONPATH});
    case kVectorArrayPgOid:
      return Array(LogicalType::Vector());
    case kGeometryArrayPgOid:
      return Array(LogicalType::Geometry());
    default:
      return LogicalType{TypeId::INVALID};
  }
}

std::string LogicalType::Name() const {
  switch (id) {
    case TypeId::INVALID:
      return "INVALID";
    case TypeId::SQL_NULL:
      return "NULL";
    case TypeId::BOOLEAN:
      return "BOOLEAN";
    case TypeId::INT4:
      return "INT4";
    case TypeId::INT8:
      return "INT8";
    case TypeId::FLOAT8:
      return "FLOAT8";
    case TypeId::TEXT:
      return "TEXT";
    case TypeId::NUMERIC:
      if (precision == 0) {
        return "NUMERIC";
      }
      return "NUMERIC(" + std::to_string(precision) + "," +
             std::to_string(scale) + ")";
    case TypeId::DATE:
      return "DATE";
    case TypeId::TIMESTAMP:
      return "TIMESTAMP";
    case TypeId::TIMESTAMPTZ:
      return "TIMESTAMPTZ";
    case TypeId::INTERVAL:
      return "INTERVAL";
    case TypeId::UUID:
      return "UUID";
    case TypeId::BYTEA:
      return "BYTEA";
    case TypeId::JSONB:
      return "JSONB";
    case TypeId::JSONPATH:
      return "JSONPATH";
    case TypeId::VECTOR:
      if (vector_dim == 0) {
        return "VECTOR";
      }
      return "VECTOR(" + std::to_string(vector_dim) + ")";
    case TypeId::GEOMETRY: {
      const GeometrySubtype sub = GeomSubtype();
      const int32_t srid = GeomSrid();
      if (sub == GeometrySubtype::ANY && srid == 0) {
        return "GEOMETRY";
      }
      if (srid == 0) {
        return "GEOMETRY(" + std::string(GeometrySubtypeName(sub)) + ")";
      }
      return "GEOMETRY(" + std::string(GeometrySubtypeName(sub)) + "," +
             std::to_string(srid) + ")";
    }
    case TypeId::ARRAY: {
      if (extra_info == nullptr ||
          extra_info->kind != ExtraTypeInfoKind::ARRAY) {
        return "ARRAY";
      }
      return static_cast<const ArrayTypeInfo&>(*extra_info).elem_type.Name() +
             "[]";
    }
    case TypeId::STRUCT: {
      const StructTypeInfo* si = GetStructInfo();
      if (si == nullptr) {
        return "RECORD";
      }
      if (!si->type_name.empty()) {
        return si->type_name;
      }
      std::string out = "STRUCT(";
      for (size_t i = 0; i < si->fields.size(); ++i) {
        if (i > 0) {
          out += ", ";
        }
        if (!si->fields[i].name.empty()) {
          out += si->fields[i].name;
          out.push_back(' ');
        }
        out += si->fields[i].type.Name();
      }
      out.push_back(')');
      return out;
    }
  }
  return "INVALID";
}

bool LogicalType::IsOrderable() const noexcept {
  if (id == TypeId::INVALID || id == TypeId::JSONPATH) {
    return false;
  }
  if (id == TypeId::ARRAY) {
    if (extra_info == nullptr ||
        extra_info->kind != ExtraTypeInfoKind::ARRAY) {
      return false;
    }
    return static_cast<const ArrayTypeInfo&>(*extra_info)
        .elem_type.IsOrderable();
  }
  if (id == TypeId::STRUCT) {
    const StructTypeInfo* si = GetStructInfo();
    if (si == nullptr) {
      return false;
    }
    for (const StructField& f : si->fields) {
      if (!f.type.IsOrderable()) {
        return false;
      }
    }
    return true;
  }
  return true;
}

bool LogicalType::IsHashable() const noexcept {
  if (id == TypeId::INVALID || id == TypeId::JSONPATH) {
    return false;
  }
  if (id == TypeId::ARRAY) {
    if (extra_info == nullptr ||
        extra_info->kind != ExtraTypeInfoKind::ARRAY) {
      return false;
    }
    return static_cast<const ArrayTypeInfo&>(*extra_info)
        .elem_type.IsHashable();
  }
  if (id == TypeId::STRUCT) {
    const StructTypeInfo* si = GetStructInfo();
    if (si == nullptr) {
      return false;
    }
    for (const StructField& f : si->fields) {
      if (!f.type.IsHashable()) {
        return false;
      }
    }
    return true;
  }
  return true;
}

bool LogicalType::TypeContains(TypeId target) const noexcept {
  if (id == target) {
    return true;
  }
  if (id == TypeId::ARRAY && extra_info != nullptr &&
      extra_info->kind == ExtraTypeInfoKind::ARRAY) {
    return static_cast<const ArrayTypeInfo&>(*extra_info)
        .elem_type.TypeContains(target);
  }
  if (id == TypeId::STRUCT && extra_info != nullptr &&
      extra_info->kind == ExtraTypeInfoKind::STRUCT) {
    for (const StructField& f :
         static_cast<const StructTypeInfo&>(*extra_info).fields) {
      if (f.type.TypeContains(target)) {
        return true;
      }
    }
  }
  return false;
}

bool LogicalType::operator==(const LogicalType& other) const noexcept {
  if (id != other.id || precision != other.precision || scale != other.scale ||
      vector_dim != other.vector_dim) {
    return false;
  }
  if (id == TypeId::GEOMETRY) {
    return GeomSubtype() == other.GeomSubtype() &&
           GeomSrid() == other.GeomSrid();
  }
  if (!IsComposite()) {
    return true;
  }
  if (extra_info == other.extra_info) {
    return true;
  }
  if (extra_info == nullptr || other.extra_info == nullptr) {
    return false;
  }
  return extra_info->Equals(*other.extra_info);
}

LogicalType CommonSuperType(LogicalType a, LogicalType b) {
  if (a.id == TypeId::INVALID || b.id == TypeId::INVALID) {
    return LogicalType{TypeId::INVALID};
  }

  if (a.id == TypeId::SQL_NULL) {
    return b;
  }
  if (b.id == TypeId::SQL_NULL) {
    return a;
  }

  if (a == b) {
    return a;
  }

  // VECTOR unification: distinct or unconstrained vector dimensions widen to
  // unconstrained `VECTOR` (matching PostgreSQL typmod stripping in `CASE`/
  // `UNION`).
  if (a.id == TypeId::VECTOR && b.id == TypeId::VECTOR) {
    return LogicalType::Vector(0);
  }

  // GEOMETRY unification: keep matching subtype and/or SRID constraints,
  // widening differing constraints to ANY / 0.
  if (a.id == TypeId::GEOMETRY && b.id == TypeId::GEOMETRY) {
    const GeometrySubtype sub = (a.GeomSubtype() == b.GeomSubtype())
                                    ? a.GeomSubtype()
                                    : GeometrySubtype::ANY;
    const int32_t srid = (a.GeomSrid() == b.GeomSrid()) ? a.GeomSrid() : 0;
    return LogicalType::Geometry(sub, srid);
  }

  // Recursive ARRAY unification: `ARRAY<A> + ARRAY<B> -> ARRAY<Common(A, B)>`.
  if (a.id == TypeId::ARRAY && b.id == TypeId::ARRAY) {
    LogicalType elem = CommonSuperType(a.ArrayElemType(), b.ArrayElemType());
    if (elem.id == TypeId::INVALID) {
      return LogicalType{TypeId::INVALID};
    }
    return LogicalType::Array(std::move(elem));
  }

  // Strictly commutative STRUCT unification:
  //   - Distinct non-zero catalog OIDs are incompatible (explicit cast needed).
  //   - Identical non-zero OID already returned above via `a == b`.
  //   - One named + one anonymous of equal arity adopts the named type iff
  //     every field unifies into the named field's exact type; otherwise emits
  //     an anonymous widened STRUCT with canonical `"f1".."fk"` names.
  //   - Two anonymous STRUCTs of equal arity preserve identical field names,
  //     or fall back to canonical `"f1".."fk"` names when names differ.
  if (a.id == TypeId::STRUCT && b.id == TypeId::STRUCT) {
    const StructTypeInfo* sa = a.GetStructInfo();
    const StructTypeInfo* sb = b.GetStructInfo();
    if (sa == nullptr || sb == nullptr ||
        sa->fields.size() != sb->fields.size()) {
      return LogicalType{TypeId::INVALID};
    }

    const size_t n = sa->fields.size();
    if (sa->type_oid != 0 && sb->type_oid != 0 &&
        sa->type_oid != sb->type_oid) {
      return LogicalType{TypeId::INVALID};
    }

    std::vector<LogicalType> unified_types;
    unified_types.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      LogicalType u = CommonSuperType(sa->fields[i].type, sb->fields[i].type);
      if (u.id == TypeId::INVALID) {
        return LogicalType{TypeId::INVALID};
      }
      unified_types.push_back(std::move(u));
    }

    // One named, one anonymous: symmetric check regardless of operand order.
    if ((sa->type_oid != 0) != (sb->type_oid != 0)) {
      const LogicalType& named = (sa->type_oid != 0) ? a : b;
      const StructTypeInfo& nsi = (sa->type_oid != 0) ? *sa : *sb;
      bool fits_named = true;
      for (size_t i = 0; i < n; ++i) {
        if (!(unified_types[i] == nsi.fields[i].type)) {
          fits_named = false;
          break;
        }
      }
      if (fits_named) {
        return named;
      }
      std::vector<StructField> widened;
      widened.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        widened.push_back(StructField{"f" + std::to_string(i + 1),
                                      std::move(unified_types[i])});
      }
      return LogicalType::Struct(std::move(widened));
    }

    // Both anonymous: keep shared field names if all match identically;
    // otherwise use canonical `"f1".."fk"` for strict commutativity.
    bool same_names = true;
    for (size_t i = 0; i < n; ++i) {
      if (sa->fields[i].name != sb->fields[i].name) {
        same_names = false;
        break;
      }
    }
    std::vector<StructField> out_fields;
    out_fields.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      std::string fname =
          same_names ? sa->fields[i].name : ("f" + std::to_string(i + 1));
      out_fields.push_back(
          StructField{std::move(fname), std::move(unified_types[i])});
    }
    return LogicalType::Struct(std::move(out_fields));
  }

  // Temporal promotion lattice: DATE -> TIMESTAMP -> TIMESTAMPTZ.
  if ((a.id == TypeId::TIMESTAMPTZ &&
       (b.id == TypeId::DATE || b.id == TypeId::TIMESTAMP)) ||
      (b.id == TypeId::TIMESTAMPTZ &&
       (a.id == TypeId::DATE || a.id == TypeId::TIMESTAMP))) {
    return LogicalType{TypeId::TIMESTAMPTZ};
  }
  if ((a.id == TypeId::DATE && b.id == TypeId::TIMESTAMP) ||
      (a.id == TypeId::TIMESTAMP && b.id == TypeId::DATE)) {
    return LogicalType{TypeId::TIMESTAMP};
  }

  // Widening numeric promotion lattice: INT4 -> INT8 -> NUMERIC -> FLOAT8.
  if (a.IsNumeric() && b.IsNumeric()) {
    if (a.id == TypeId::FLOAT8 || b.id == TypeId::FLOAT8) {
      return LogicalType{TypeId::FLOAT8};
    }

    if (a.id == TypeId::NUMERIC || b.id == TypeId::NUMERIC) {
      auto effective_ps =
          [](const LogicalType& t) noexcept -> std::pair<uint8_t, uint8_t> {
        if (t.id == TypeId::INT4) {
          return {10, 0};
        }
        if (t.id == TypeId::INT8) {
          return {19, 0};
        }
        if (t.precision == 0) {
          return {LogicalType::kDefaultNumericPrecision,
                  LogicalType::kDefaultNumericScale};
        }
        return {t.precision, t.scale};
      };

      const auto [p1, s1] = effective_ps(a);
      const auto [p2, s2] = effective_ps(b);
      const uint8_t int1 = (p1 >= s1) ? static_cast<uint8_t>(p1 - s1) : 0;
      const uint8_t int2 = (p2 >= s2) ? static_cast<uint8_t>(p2 - s2) : 0;
      const uint8_t out_s = std::max(s1, s2);
      const int raw_p = static_cast<int>(std::max(int1, int2)) + out_s;
      const uint8_t out_p = static_cast<uint8_t>(
          std::min<int>(raw_p, LogicalType::kMaxNumericPrecision));
      return LogicalType::Numeric(out_p, out_s);
    }

    if (a.id == TypeId::INT8 || b.id == TypeId::INT8) {
      return LogicalType{TypeId::INT8};
    }
    return LogicalType{TypeId::INT4};
  }

  return LogicalType{TypeId::INVALID};
}

bool IsAssignmentCoercible(const LogicalType& src,
                           const LogicalType& dst) noexcept {
  if (src == dst || src.id == TypeId::SQL_NULL) {
    return true;
  }

  if (src.IsNumeric() && dst.IsNumeric()) {
    return true;
  }

  auto is_dt_point = [](TypeId t) noexcept {
    return t == TypeId::DATE || t == TypeId::TIMESTAMP ||
           t == TypeId::TIMESTAMPTZ;
  };
  if (is_dt_point(src.id) && is_dt_point(dst.id)) {
    return true;
  }

  if (dst.id == TypeId::TEXT) {
    return true;
  }

  if (src.id == TypeId::VECTOR && dst.id == TypeId::VECTOR) {
    return true;
  }

  if (src.id == TypeId::GEOMETRY && dst.id == TypeId::GEOMETRY) {
    return true;
  }

  if (src.id == TypeId::ARRAY && dst.id == TypeId::ARRAY) {
    return IsAssignmentCoercible(src.ArrayElemType(), dst.ArrayElemType());
  }

  if (src.id == TypeId::STRUCT && dst.id == TypeId::STRUCT) {
    const auto* si = src.GetStructInfo();
    const auto* di = dst.GetStructInfo();
    if (si == nullptr || di == nullptr ||
        si->fields.size() != di->fields.size()) {
      return false;
    }

    // Two distinct named composite types require an explicit cast (`42804`).
    if (si->type_oid != 0 && di->type_oid != 0 &&
        si->type_oid != di->type_oid) {
      return false;
    }

    for (size_t i = 0; i < si->fields.size(); ++i) {
      if (!IsAssignmentCoercible(si->fields[i].type, di->fields[i].type)) {
        return false;
      }
    }
    return true;
  }

  return false;
}

}  // namespace rocksql
