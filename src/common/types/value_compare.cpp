// =============================================================================
// common/types/value_compare.cpp — PostgreSQL Total Ordering for `Value`
// =============================================================================
//
// Implements `CompareNonNullPgValues` and `CompareSortValues` so optimizer
// passes, execution operators, and aggregates share identical PostgreSQL
// ordering semantics without duplicating comparison switches.
// =============================================================================

#include "common/types/value_compare.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>

#include "common/types/geometry_codec.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/vector_codec.hpp"

namespace rocksql {

int CompareNonNullPgValues(const Value& a, const Value& b) noexcept {
  assert(!a.IsNull() && !b.IsNull() && a.Type().id == b.Type().id);

  switch (a.Type().id) {
    case TypeId::BOOLEAN: {
      const int ba = a.GetBool() ? 1 : 0;
      const int bb = b.GetBool() ? 1 : 0;
      return (ba < bb) ? -1 : ((ba > bb) ? 1 : 0);
    }

    case TypeId::INT4: {
      const int32_t ia = a.GetInt4();
      const int32_t ib = b.GetInt4();
      return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
    }

    case TypeId::INT8: {
      const int64_t ia = a.GetInt8();
      const int64_t ib = b.GetInt8();
      return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
    }

    case TypeId::FLOAT8:
      return CompareFloat8Pg(a.GetFloat8(), b.GetFloat8());

    case TypeId::TEXT: {
      const std::string& sa = a.GetText();
      const std::string& sb = b.GetText();
      return (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
    }

    case TypeId::NUMERIC: {
      assert(a.Type().scale == b.Type().scale);
      const Int128 na = a.GetNumeric();
      const Int128 nb = b.GetNumeric();
      return (na < nb) ? -1 : ((na > nb) ? 1 : 0);
    }

    case TypeId::DATE: {
      const int32_t da = a.GetDate();
      const int32_t db = b.GetDate();
      return (da < db) ? -1 : ((da > db) ? 1 : 0);
    }

    case TypeId::TIMESTAMP: {
      const int64_t ta = a.GetTimestamp();
      const int64_t tb = b.GetTimestamp();
      return (ta < tb) ? -1 : ((ta > tb) ? 1 : 0);
    }

    case TypeId::TIMESTAMPTZ: {
      const int64_t ta = a.GetTimestampTz();
      const int64_t tb = b.GetTimestampTz();
      return (ta < tb) ? -1 : ((ta > tb) ? 1 : 0);
    }

    case TypeId::INTERVAL:
      return ComparePgInterval(a.GetInterval(), b.GetInterval());

    case TypeId::UUID:
      return ComparePgUuid(a.GetUuid(), b.GetUuid());

    case TypeId::BYTEA: {
      const std::string& ba = a.GetBytea();
      const std::string& bb = b.GetBytea();
      return (ba < bb) ? -1 : ((ba > bb) ? 1 : 0);
    }

    case TypeId::JSONB:
      return jsonb::CompareBinary(a.GetJsonb(), b.GetJsonb());

    case TypeId::VECTOR:
      return vector_codec::CompareVectorBytes(a.GetVectorBytes(),
                                              b.GetVectorBytes());

    case TypeId::GEOMETRY:
      return geometry_codec::CompareGeometryBytes(a.GetGeometryBytes(),
                                                  b.GetGeometryBytes());

    case TypeId::JSONPATH:
      // `JSONPATH` has no ordering operator class in PostgreSQL and is guarded
      // in Binder/DDL/Aggregates before reaching runtime value comparisons.
      assert(false &&
             "CompareNonNullPgValues called on non-orderable JSONPATH");
      return 0;

    case TypeId::ARRAY: {
      const auto& la = a.GetArray();
      const auto& lb = b.GetArray();
      const size_t n = std::min(la.size(), lb.size());

      for (size_t i = 0; i < n; ++i) {
        if (la[i].IsNull() && lb[i].IsNull()) {
          continue;
        }

        // PostgreSQL `array_cmp` orders NULL elements greater than non-NULL
        // elements regardless of element type.
        if (la[i].IsNull()) {
          return 1;
        }
        if (lb[i].IsNull()) {
          return -1;
        }

        const int cmp = CompareNonNullPgValues(la[i], lb[i]);
        if (cmp != 0) {
          return cmp;
        }
      }

      return (la.size() < lb.size()) ? -1 : ((la.size() > lb.size()) ? 1 : 0);
    }

    case TypeId::STRUCT: {
      const auto& fa = a.GetStruct();
      const auto& fb = b.GetStruct();
      const size_t n = std::min(fa.size(), fb.size());

      for (size_t i = 0; i < n; ++i) {
        if (fa[i].IsNull() && fb[i].IsNull()) {
          continue;
        }

        // PostgreSQL `record_cmp` orders NULL fields greater than non-NULL
        // fields regardless of field type.
        if (fa[i].IsNull()) {
          return 1;
        }
        if (fb[i].IsNull()) {
          return -1;
        }

        const int cmp = CompareNonNullPgValues(fa[i], fb[i]);
        if (cmp != 0) {
          return cmp;
        }
      }

      return (fa.size() < fb.size()) ? -1 : ((fa.size() > fb.size()) ? 1 : 0);
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 0;
  }

  return 0;
}

int CompareSortValues(const Value& a, const Value& b, bool is_desc,
                      bool nulls_first) noexcept {
  const bool a_null = a.IsNull();
  const bool b_null = b.IsNull();

  if (a_null && b_null) {
    return 0;
  }

  if (a_null != b_null) {
    // NULL placement obeys `nulls_first` strictly and is NOT flipped by
    // `is_desc` (`ASC NULLS LAST` -> NULL after; `DESC NULLS FIRST` -> before).
    if (nulls_first) {
      return a_null ? -1 : 1;
    }
    return a_null ? 1 : -1;
  }

  const int cmp = CompareNonNullPgValues(a, b);
  return is_desc ? -cmp : cmp;
}

}  // namespace rocksql
