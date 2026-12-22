// =============================================================================
// catalog/pg_catalog/pg_formatters.cpp — PostgreSQL Type & Index Formatters
// =============================================================================
//
// Implements PostgreSQL metadata formatting and lookup utilities consumed by
// `pg_catalog` built-in scalar functions and `regtype` casts:
//   - `FormatPgTypeName`        (`format_type(oid, typmod)`)
//   - `LookupPgTypeOidByName`   (`'int4'::regtype`, `'pg_catalog.text'::regtype`)
//   - `FormatPgIndexDef`        (`pg_get_indexdef(indexrelid, colno, ...)`)
//   - `FormatPgPartKeyDef`      (`pg_get_partkeydef(rel_oid)`)
//   - `FormatPgPartitionConstraintDef` (`pg_get_partition_constraintdef(oid)`)
//   - `IsPgRelationPublishable` (`pg_relation_is_publishable(rel_oid)`)
// =============================================================================

#include "catalog/pg_catalog_virtual.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/index_am.hpp"
#include "catalog/partition_directory.hpp"
#include "common/base/text_utils.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// Type OID <-> SQL Type Name Conversions
// -----------------------------------------------------------------------------

std::string FormatPgTypeName(int64_t type_oid, int32_t typmod,
                             const CatalogView& catalog) {
  switch (type_oid) {
    case 16:
      return "boolean";
    case 17:
      return "bytea";
    case 18:
      return "\"char\"";
    case 19:
      return "name";
    case 20:
      return "bigint";
    case 23:
      return "integer";
    case 25:
      return "text";
    case 26:
      return "oid";
    case 701:
      return "double precision";
    case 1082:
      return "date";
    case 1114:
      return "timestamp without time zone";
    case 1184:
      return "timestamp with time zone";
    case 1186:
      return "interval";
    case 1700: {
      if (typmod >= 4) {
        const int32_t packed = typmod - 4;
        const int32_t precision = (packed >> 16) & 0xFFFF;
        const int32_t scale = packed & 0xFFFF;
        return fmt::format("numeric({},{})", precision, scale);
      }
      return "numeric";
    }
    case 2950:
      return "uuid";
    case 3802:
      return "jsonb";
    case LogicalType::kJsonPathPgOid:
      return "jsonpath";
    case LogicalType::kVectorPgOid:
      if (typmod > 0) {
        return fmt::format("vector({})", typmod);
      }
      return "vector";
    case LogicalType::kGeometryPgOid: {
      const auto [sub, srid] = DecodeGeometryTypmod(typmod);
      if (sub == GeometrySubtype::ANY && srid == 0) {
        return "geometry";
      }
      if (srid == 0) {
        return fmt::format("geometry({})", GeometrySubtypeName(sub));
      }
      return fmt::format("geometry({},{})", GeometrySubtypeName(sub), srid);
    }
    case 1000:
      return "boolean[]";
    case 1001:
      return "bytea[]";
    case 1007:
      return "integer[]";
    case 1009:
      return "text[]";
    case 1016:
      return "bigint[]";
    case 1022:
      return "double precision[]";
    case 1115:
      return "timestamp without time zone[]";
    case 1182:
      return "date[]";
    case 1185:
      return "timestamp with time zone[]";
    case 1187:
      return "interval[]";
    case 1231:
      return "numeric[]";
    case 2951:
      return "uuid[]";
    case 3807:
      return "jsonb[]";
    case LogicalType::kJsonPathArrayPgOid:
      return "jsonpath[]";
    case LogicalType::kVectorArrayPgOid:
      return "vector[]";
    case LogicalType::kGeometryArrayPgOid:
      return "geometry[]";
    case 2249:
      return "record";
    case 2287:
      return "record[]";
    default:
      if (catalog && type_oid >= Catalog::kFirstUserTypeId &&
          type_oid <= std::numeric_limits<uint32_t>::max()) {
        auto res =
            catalog.GetCompositeTypeByOid(static_cast<uint32_t>(type_oid));
        if (res.ok() && res.value() != nullptr) {
          return res.value()->type_name;
        }
      }
      return "???";
  }
}

std::optional<int64_t> LookupPgTypeOidByName(std::string_view raw_name,
                                             const CatalogView& catalog) {
  std::string lower;
  lower.reserve(raw_name.size());
  for (char ch : raw_name) {
    lower.push_back(text_utils::ToLowerAscii(ch));
  }

  constexpr std::string_view kPgCatalogPrefix = "pg_catalog.";
  if (lower.starts_with(kPgCatalogPrefix)) {
    lower.erase(0, kPgCatalogPrefix.size());
  }

  bool is_array = false;
  while (lower.ends_with("[]")) {
    lower.resize(lower.size() - 2);
    is_array = true;
  }

  auto finish = [&](int64_t base_oid,
                    int64_t arr_oid) -> std::optional<int64_t> {
    if (is_array) {
      return (arr_oid != 0) ? std::optional<int64_t>{arr_oid} : std::nullopt;
    }
    return base_oid;
  };

  if (lower == "bool" || lower == "boolean")
    return finish(16, 1000);
  if (lower == "bytea")
    return finish(17, 1001);
  if (lower == "char" || lower == "\"char\"")
    return finish(18, 0);
  if (lower == "name")
    return finish(19, 0);
  if (lower == "int8" || lower == "bigint")
    return finish(20, 1016);
  if (lower == "int4" || lower == "int" || lower == "integer" ||
      lower == "int2" || lower == "smallint") {
    return finish(23, 1007);
  }
  if (lower == "text" || lower == "varchar" || lower == "character varying" ||
      lower == "bpchar" || lower == "character") {
    return finish(25, 1009);
  }
  if (lower == "oid" || lower == "regclass" || lower == "regtype") {
    return finish(26, 0);
  }
  if (lower == "float8" || lower == "float" || lower == "double precision" ||
      lower == "float4" || lower == "real") {
    return finish(701, 1022);
  }
  if (lower == "date")
    return finish(1082, 1182);
  if (lower == "timestamp" || lower == "timestamp without time zone") {
    return finish(1114, 1115);
  }
  if (lower == "timestamptz" || lower == "timestamp with time zone") {
    return finish(1184, 1185);
  }
  if (lower == "interval")
    return finish(1186, 1187);
  if (lower == "numeric" || lower == "decimal")
    return finish(1700, 1231);
  if (lower == "uuid")
    return finish(2950, 2951);
  if (lower == "jsonb")
    return finish(3802, 3807);
  if (lower == "jsonpath")
    return finish(LogicalType::kJsonPathPgOid,
                  LogicalType::kJsonPathArrayPgOid);
  if (lower == "vector")
    return finish(LogicalType::kVectorPgOid, LogicalType::kVectorArrayPgOid);
  if (lower == "geometry")
    return finish(LogicalType::kGeometryPgOid,
                  LogicalType::kGeometryArrayPgOid);
  if (lower == "record")
    return finish(2249, 2287);

  if (catalog) {
    std::string_view sch;
    std::string_view tname = lower;
    if (const size_t dot = lower.find('.'); dot != std::string::npos) {
      sch = std::string_view(lower).substr(0, dot);
      tname = std::string_view(lower).substr(dot + 1);
    }
    auto ct = catalog.ResolveCompositeType(sch, tname);
    if (ct.ok() && ct.value() != nullptr) {
      return is_array ? int64_t{2287}
                      : static_cast<int64_t>(ct.value()->type_id);
    }
  }
  return std::nullopt;
}

// -----------------------------------------------------------------------------
// Live Index & Constraint DDL + Publishability Inspection
// -----------------------------------------------------------------------------

namespace {

// Double-quotes a SQL identifier when it contains uppercase characters, spaces,
// punctuation, or starts with a digit so formatted DDL stays valid PG SQL.
std::string QuotePgIdentIfNeeded(std::string_view ident) {
  bool simple = !ident.empty();
  if (simple) {
    const unsigned char c0 = static_cast<unsigned char>(ident[0]);
    if ((c0 < 'a' || c0 > 'z') && c0 != '_') {
      simple = false;
    }
  }
  for (size_t i = 1; simple && i < ident.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(ident[i]);
    if ((ch < 'a' || ch > 'z') && (ch < '0' || ch > '9') && ch != '_') {
      simple = false;
    }
  }
  if (simple) {
    return std::string(ident);
  }
  std::string out;
  out.reserve(ident.size() + 2);
  out.push_back('"');
  for (char ch : ident) {
    if (ch == '"') {
      out.push_back('"');
    }
    out.push_back(ch);
  }
  out.push_back('"');
  return out;
}

std::string FormatPartitionBoundDatumSql(const PartitionBoundDatum& d) {
  if (d.kind == PartitionBoundKind::MINVALUE) {
    return "MINVALUE";
  }
  if (d.kind == PartitionBoundKind::MAXVALUE) {
    return "MAXVALUE";
  }
  if (!d.typed_value.has_value() || d.typed_value->IsNull()) {
    return "NULL";
  }

  auto txt_res = d.typed_value->CastTo(LogicalType{TypeId::TEXT});
  const std::string rendered =
      txt_res.ok() ? txt_res.value().GetText() : std::string("?");
  const TypeId tid = d.typed_value->Type().id;
  if (tid == TypeId::TEXT || tid == TypeId::DATE || tid == TypeId::TIMESTAMP ||
      tid == TypeId::TIMESTAMPTZ || tid == TypeId::INTERVAL ||
      tid == TypeId::UUID || tid == TypeId::BYTEA) {
    std::string quoted;
    quoted.reserve(rendered.size() + 2);
    quoted.push_back('\'');
    for (char ch : rendered) {
      if (ch == '\'') {
        quoted.push_back('\'');
      }
      quoted.push_back(ch);
    }
    quoted.push_back('\'');
    switch (tid) {
      case TypeId::DATE:
        return quoted + "::date";
      case TypeId::TIMESTAMP:
        return quoted + "::timestamp without time zone";
      case TypeId::TIMESTAMPTZ:
        return quoted + "::timestamp with time zone";
      case TypeId::INTERVAL:
        return quoted + "::interval";
      case TypeId::UUID:
        return quoted + "::uuid";
      case TypeId::BYTEA:
        return quoted + "::bytea";
      default:
        return quoted;
    }
  }
  return rendered;
}

// Formats one lexicographic `RANGE` lower (`>=`) or upper (`<`) bound clause.
// Stops at the first `MINVALUE`/`MAXVALUE` component so mixed finite/unbounded
// tuples (e.g., `(10, MINVALUE) TO (20, MAXVALUE)`) emit valid PG16 SQL
// (`(a >= 10)` and `(a <= 20)`) instead of embedding `MINVALUE`/`MAXVALUE`.
std::optional<std::string> FormatRangeBoundClause(
    const std::vector<std::string>& key_cols,
    const std::vector<PartitionBoundDatum>& bound_tuple, bool is_lower) {
  size_t finite_prefix = 0;
  while (finite_prefix < key_cols.size() &&
         bound_tuple[finite_prefix].kind == PartitionBoundKind::VALUE) {
    ++finite_prefix;
  }

  std::string_view op;
  if (finite_prefix == key_cols.size()) {
    op = is_lower ? ">=" : "<";
  } else {
    const PartitionBoundKind stop_kind = bound_tuple[finite_prefix].kind;
    if (finite_prefix == 0u) {
      if ((is_lower && stop_kind == PartitionBoundKind::MINVALUE) ||
          (!is_lower && stop_kind == PartitionBoundKind::MAXVALUE)) {
        return std::nullopt;  // Unbounded side imposes no restriction.
      }
      return std::string("(false)");
    }
    if (is_lower) {
      op = (stop_kind == PartitionBoundKind::MINVALUE) ? ">=" : ">";
    } else {
      op = (stop_kind == PartitionBoundKind::MAXVALUE) ? "<=" : "<";
    }
  }

  if (finite_prefix == 1u) {
    return fmt::format("({} {} {})", key_cols[0], op,
                       FormatPartitionBoundDatumSql(bound_tuple[0]));
  }

  std::vector<std::string> cols;
  std::vector<std::string> vals;
  cols.reserve(finite_prefix);
  vals.reserve(finite_prefix);
  for (size_t i = 0; i < finite_prefix; ++i) {
    cols.push_back(key_cols[i]);
    vals.push_back(FormatPartitionBoundDatumSql(bound_tuple[i]));
  }
  return fmt::format("(({}) {} ({}))", fmt::join(cols, ", "), op,
                     fmt::join(vals, ", "));
}

std::optional<std::string> FormatPartitionBoundPredicate(
    PartitionStrategy strategy, int64_t parent_oid,
    const std::vector<std::string>& key_cols, const PartitionBoundSpec& bound) {
  if (key_cols.empty() || bound.is_default) {
    return std::nullopt;
  }

  if (strategy == PartitionStrategy::RANGE) {
    if (bound.range_lower.size() != key_cols.size() ||
        bound.range_upper.size() != key_cols.size()) {
      return std::nullopt;
    }

    std::vector<std::string> clauses;
    clauses.reserve(key_cols.size() + 2u);
    for (const std::string& col : key_cols) {
      clauses.push_back(fmt::format("({} IS NOT NULL)", col));
    }

    if (auto lo = FormatRangeBoundClause(key_cols, bound.range_lower,
                                         /*is_lower=*/true);
        lo.has_value()) {
      clauses.push_back(std::move(*lo));
    }
    if (auto hi = FormatRangeBoundClause(key_cols, bound.range_upper,
                                         /*is_lower=*/false);
        hi.has_value()) {
      clauses.push_back(std::move(*hi));
    }

    return fmt::format("({})", fmt::join(clauses, " AND "));
  }

  if (strategy == PartitionStrategy::LIST) {
    if (key_cols.size() != 1u) {
      return std::nullopt;
    }
    const std::string& col = key_cols[0];
    std::vector<std::string> vals;
    vals.reserve(bound.list_values.size());
    for (const PartitionBoundDatum& d : bound.list_values) {
      vals.push_back(FormatPartitionBoundDatumSql(d));
    }

    if (!vals.empty() && bound.list_has_null) {
      return fmt::format(
          "(({} IS NOT NULL) AND ({} = ANY (ARRAY[{}])) OR ({} IS NULL))", col,
          col, fmt::join(vals, ", "), col);
    }
    if (!vals.empty()) {
      return fmt::format("(({} IS NOT NULL) AND ({} = ANY (ARRAY[{}])))", col,
                         col, fmt::join(vals, ", "));
    }
    if (bound.list_has_null) {
      return fmt::format("({} IS NULL)", col);
    }
    return std::nullopt;
  }

  if (strategy == PartitionStrategy::HASH) {
    return fmt::format("satisfies_hash_partition({}::oid, {}, {}, {})",
                       parent_oid, bound.hash_modulus, bound.hash_remainder,
                       fmt::join(key_cols, ", "));
  }

  return std::nullopt;
}

std::optional<std::vector<std::string>> CollectPartitionKeyCols(
    const TableCatalogEntry& table, const PartitionSpec& spec) {
  if (spec.key_col_ids.empty()) {
    return std::nullopt;
  }
  std::vector<std::string> cols;
  cols.reserve(spec.key_col_ids.size());
  for (uint32_t col_id : spec.key_col_ids) {
    const auto col_idx = table.FindColumnIndexById(col_id);
    if (!col_idx.has_value() || *col_idx >= table.columns.size()) {
      return std::nullopt;
    }
    cols.push_back(QuotePgIdentIfNeeded(table.columns[*col_idx].name));
  }
  return cols;
}

}  // namespace

std::optional<std::string> FormatPgIndexDef(const CatalogView& catalog,
                                            int64_t indexrelid, int32_t colno) {
  if (colno < 0) {
    return std::nullopt;
  }

  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr) {
      continue;
    }

    const std::string schema = QuotePgIdentIfNeeded(tbl->schema_name);
    const std::string q_tbl = QuotePgIdentIfNeeded(tbl->table_name);

    // Case 1: Explicit PRIMARY KEY index (`<table>_pkey`).
    if (HasExplicitPrimaryKey(*tbl) &&
        indexrelid == PgPkIndexOid(tbl->table_id)) {
      if (colno > 0) {
        const size_t pos = static_cast<size_t>(colno - 1);
        if (pos >= tbl->pk_col_indices.size()) {
          return std::nullopt;
        }
        const uint32_t col_idx = tbl->pk_col_indices[pos];
        if (col_idx >= tbl->columns.size()) {
          return std::nullopt;
        }
        return QuotePgIdentIfNeeded(tbl->columns[col_idx].name);
      }

      std::vector<std::string> pk_cols;
      pk_cols.reserve(tbl->pk_col_indices.size());
      for (uint32_t col_idx : tbl->pk_col_indices) {
        pk_cols.push_back((col_idx < tbl->columns.size())
                              ? QuotePgIdentIfNeeded(tbl->columns[col_idx].name)
                              : std::string("?"));
      }
      return fmt::format("CREATE UNIQUE INDEX {} ON {}.{} USING btree ({})",
                         QuotePgIdentIfNeeded(tbl->EffectivePkName()), schema,
                         q_tbl, fmt::join(pk_cols, ", "));
    }

    // Case 2: Secondary indexes declared via `CREATE [UNIQUE] INDEX`.
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (indexrelid != PgIndexOid(idx.index_id)) {
        continue;
      }

      if (colno > 0) {
        const size_t pos = static_cast<size_t>(colno - 1);
        if (pos >= idx.key_columns.size()) {
          return std::nullopt;
        }
        const IndexColumnDef& kc = idx.key_columns[pos];
        if (kc.is_expression) {
          return kc.expr_sql;
        }
        if (kc.col_idx >= tbl->columns.size()) {
          return std::nullopt;
        }
        return QuotePgIdentIfNeeded(tbl->columns[kc.col_idx].name);
      }

      // Render `CREATE [UNIQUE ]INDEX ... USING <am> (<cols>) [WITH (...)]
      // [WHERE (<pred>)]` generically via the AM's descriptor so future access
      // methods require zero branching in `pg_formatters.cpp`.
      const IndexAmDescriptor& am = GetIndexAmDescriptor(idx.access_method);
      std::vector<std::string> key_parts;
      key_parts.reserve(idx.key_columns.size());
      for (size_t pos = 0; pos < idx.key_columns.size(); ++pos) {
        const IndexColumnDef& kc = idx.key_columns[pos];
        std::string key_text;
        if (kc.is_expression) {
          key_text = fmt::format("({})", kc.expr_sql);
        } else {
          key_text = (kc.col_idx < tbl->columns.size())
                         ? QuotePgIdentIfNeeded(tbl->columns[kc.col_idx].name)
                         : std::string("?");
        }
        const std::string suffix = (am.format_key_column_suffix != nullptr)
                                       ? am.format_key_column_suffix(idx, pos)
                                       : std::string{};
        key_parts.push_back(
            suffix.empty() ? key_text : fmt::format("{} {}", key_text, suffix));
      }

      const std::string with_clause = (am.format_with_clause != nullptr)
                                          ? am.format_with_clause(idx)
                                          : std::string{};
      std::string def =
          with_clause.empty()
              ? fmt::format("{} {} ON {}.{} USING {} ({})",
                            idx.is_unique ? "CREATE UNIQUE INDEX"
                                          : "CREATE INDEX",
                            QuotePgIdentIfNeeded(idx.index_name), schema, q_tbl,
                            am.sql_name, fmt::join(key_parts, ", "))
              : fmt::format("{} {} ON {}.{} USING {} ({}) WITH ({})",
                            idx.is_unique ? "CREATE UNIQUE INDEX"
                                          : "CREATE INDEX",
                            QuotePgIdentIfNeeded(idx.index_name), schema, q_tbl,
                            am.sql_name, fmt::join(key_parts, ", "),
                            with_clause);

      if (idx.predicate_sql.has_value()) {
        def += fmt::format(" WHERE ({})", *idx.predicate_sql);
      }
      return def;
    }
  }

  return std::nullopt;
}

std::optional<std::string> FormatPgConstraintDef(const CatalogView& catalog,
                                                 int64_t con_oid) {
  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr) {
      continue;
    }

    // 1. Primary key constraint (`'p'`).
    if (HasExplicitPrimaryKey(*tbl) &&
        con_oid == PgPkConstraintOid(tbl->table_id)) {
      std::vector<std::string> pk_cols;
      pk_cols.reserve(tbl->pk_col_indices.size());
      for (uint32_t col_idx : tbl->pk_col_indices) {
        pk_cols.push_back((col_idx < tbl->columns.size())
                              ? QuotePgIdentIfNeeded(tbl->columns[col_idx].name)
                              : std::string("?"));
      }
      return fmt::format("PRIMARY KEY ({})", fmt::join(pk_cols, ", "));
    }

    // 2. Constraint-backed UNIQUE indexes (`'u'`, `is_constraint == true`).
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (!idx.is_unique || !idx.is_constraint) {
        continue;
      }
      if (con_oid == PgUniqueConstraintOid(idx.index_id)) {
        std::vector<std::string> uq_cols;
        uq_cols.reserve(idx.key_columns.size());
        for (const IndexColumnDef& kc : idx.key_columns) {
          uq_cols.push_back(
              (kc.col_idx < tbl->columns.size())
                  ? QuotePgIdentIfNeeded(tbl->columns[kc.col_idx].name)
                  : std::string("?"));
        }
        return fmt::format("UNIQUE ({})", fmt::join(uq_cols, ", "));
      }
    }

    // 3. Table / column CHECK constraints (`'c'`).
    for (size_t ci = 0; ci < tbl->check_constraints.size(); ++ci) {
      if (con_oid ==
          PgCheckConstraintOid(tbl->table_id, static_cast<uint32_t>(ci))) {
        return fmt::format("CHECK ({})", tbl->check_constraints[ci].expr_sql);
      }
    }

    // 4. Foreign key constraints (`'f'`).
    for (const ForeignKeyConstraintDef& fk : tbl->foreign_keys) {
      if (con_oid != PgFkConstraintOid(tbl->table_id, fk.fk_id)) {
        continue;
      }

      std::vector<std::string> child_cols;
      child_cols.reserve(fk.col_ids.size());
      for (uint32_t cid : fk.col_ids) {
        const auto cidx = tbl->FindColumnIndexById(cid);
        child_cols.push_back(
            (cidx.has_value() && *cidx < tbl->columns.size())
                ? QuotePgIdentIfNeeded(tbl->columns[*cidx].name)
                : std::string("?"));
      }

      std::string parent_qual = "?";
      std::vector<std::string> parent_cols;
      auto parent_res = catalog.GetTableById(fk.ref_table_id);
      if (parent_res.ok() && parent_res.value() != nullptr) {
        const TableCatalogEntry& parent = *parent_res.value();
        parent_qual =
            fmt::format("{}.{}", QuotePgIdentIfNeeded(parent.schema_name),
                        QuotePgIdentIfNeeded(parent.table_name));
        parent_cols.reserve(fk.ref_col_ids.size());
        for (uint32_t rcid : fk.ref_col_ids) {
          const auto pidx = parent.FindColumnIndexById(rcid);
          parent_cols.push_back(
              (pidx.has_value() && *pidx < parent.columns.size())
                  ? QuotePgIdentIfNeeded(parent.columns[*pidx].name)
                  : std::string("?"));
        }
      }

      auto format_action = [](ForeignKeyAction act) -> std::string_view {
        switch (act) {
          case ForeignKeyAction::NO_ACTION:
            return "";
          case ForeignKeyAction::RESTRICT:
            return "RESTRICT";
          case ForeignKeyAction::CASCADE:
            return "CASCADE";
          case ForeignKeyAction::SET_NULL:
            return "SET NULL";
          case ForeignKeyAction::SET_DEFAULT:
            return "SET DEFAULT";
        }
        return "";
      };

      std::string out = fmt::format("FOREIGN KEY ({}) REFERENCES {}({})",
                                    fmt::join(child_cols, ", "), parent_qual,
                                    fmt::join(parent_cols, ", "));
      if (const std::string_view upd = format_action(fk.on_update);
          !upd.empty()) {
        out += fmt::format(" ON UPDATE {}", upd);
      }
      if (const std::string_view del = format_action(fk.on_delete);
          !del.empty()) {
        out += fmt::format(" ON DELETE {}", del);
      }
      return out;
    }
  }

  return std::nullopt;
}

std::optional<std::string> FormatPgViewDef(const CatalogView& catalog,
                                           int64_t view_oid) {
  const auto vid_opt = DecodePgViewOid(view_oid);
  if (!vid_opt.has_value()) {
    return std::nullopt;
  }
  auto view_res = catalog.GetViewById(*vid_opt);
  if (!view_res.ok() || view_res.value() == nullptr) {
    return std::nullopt;
  }
  std::string sql = view_res.value()->query_sql;
  if (!sql.empty() && sql.back() != ';') {
    sql.push_back(';');
  }
  return sql;
}

std::optional<std::string> FormatPgPartKeyDef(const CatalogView& catalog,
                                              int64_t rel_oid) {
  const auto tid_opt = DecodePgTableOid(rel_oid);
  if (!tid_opt.has_value()) {
    return std::nullopt;
  }
  auto tbl_res = catalog.GetTableById(*tid_opt);
  if (!tbl_res.ok() || tbl_res.value() == nullptr) {
    return std::nullopt;
  }
  const TableCatalogEntry& tbl = *tbl_res.value();
  if (!tbl.IsPartitionedParent() || !tbl.partition_spec.has_value()) {
    return std::nullopt;
  }

  const PartitionSpec& spec = *tbl.partition_spec;
  std::string_view strategy;
  switch (spec.strategy) {
    case PartitionStrategy::RANGE:
      strategy = "RANGE";
      break;
    case PartitionStrategy::LIST:
      strategy = "LIST";
      break;
    case PartitionStrategy::HASH:
      strategy = "HASH";
      break;
    case PartitionStrategy::NONE:
      return std::nullopt;
  }

  const auto key_cols = CollectPartitionKeyCols(tbl, spec);
  if (!key_cols.has_value()) {
    return std::nullopt;
  }
  return fmt::format("{} ({})", strategy, fmt::join(*key_cols, ", "));
}

std::optional<std::string> FormatPgPartitionConstraintDef(
    const CatalogView& catalog, int64_t rel_oid) {
  const auto tid_opt = DecodePgTableOid(rel_oid);
  if (!tid_opt.has_value()) {
    return std::nullopt;
  }
  auto tbl_res = catalog.GetTableById(*tid_opt);
  if (!tbl_res.ok() || tbl_res.value() == nullptr) {
    return std::nullopt;
  }
  const TableCatalogEntry& tbl = *tbl_res.value();
  if (!tbl.IsPartitionChild() || !tbl.partition_bound.has_value()) {
    return std::nullopt;
  }

  auto parent_res = catalog.GetTableById(tbl.parent_table_id);
  if (!parent_res.ok() || parent_res.value() == nullptr ||
      !parent_res.value()->partition_spec.has_value()) {
    return std::nullopt;
  }
  const TableCatalogEntry& parent = *parent_res.value();
  const PartitionSpec& spec = *parent.partition_spec;
  const auto key_cols = CollectPartitionKeyCols(parent, spec);
  if (!key_cols.has_value()) {
    return std::nullopt;
  }

  const int64_t parent_oid = PgTableOid(parent.table_id);
  const PartitionBoundSpec& bound = *tbl.partition_bound;
  if (!bound.is_default) {
    return FormatPartitionBoundPredicate(spec.strategy, parent_oid, *key_cols,
                                         bound);
  }

  // For a `DEFAULT` partition, PG16 formats the negation of all non-default
  // sibling partition predicates (or `NULL` when no non-default siblings exist).
  const auto dir = catalog.GetPartitionDirectory(parent.table_id);
  if (dir == nullptr) {
    return std::nullopt;
  }
  std::vector<std::string> sibling_preds;
  for (uint32_t sib_id : dir->all_child_ids()) {
    if (sib_id == tbl.table_id) {
      continue;
    }
    auto sib_res = catalog.GetTableById(sib_id);
    if (!sib_res.ok() || sib_res.value() == nullptr ||
        !sib_res.value()->partition_bound.has_value() ||
        sib_res.value()->partition_bound->is_default) {
      continue;
    }
    if (auto pred = FormatPartitionBoundPredicate(
            spec.strategy, parent_oid, *key_cols,
            *sib_res.value()->partition_bound);
        pred.has_value()) {
      sibling_preds.push_back(std::move(*pred));
    }
  }
  if (sibling_preds.empty()) {
    return std::nullopt;
  }
  return fmt::format("NOT ({})", fmt::join(sibling_preds, " OR "));
}

bool IsPgRelationVisible(const CatalogView& catalog, int64_t rel_oid) {
  std::string target_schema;
  std::string target_name;
  bool is_index = false;

  // 1. Locate `rel_oid` across views, sequences, tables, PK indexes, and
  //    secondary indexes.
  if (const auto vid = DecodePgViewOid(rel_oid); vid.has_value()) {
    if (auto v_res = catalog.GetViewById(*vid);
        v_res.ok() && v_res.value() != nullptr) {
      target_schema = v_res.value()->schema_name;
      target_name = v_res.value()->view_name;
    }
  } else if (const auto sid = DecodePgSequenceOid(rel_oid); sid.has_value()) {
    if (auto s_res = catalog.GetSequenceById(*sid); s_res.ok()) {
      target_schema = s_res.value().schema_name;
      target_name = s_res.value().seq_name;
    }
  } else {
    for (const auto& tbl : catalog.ListTables()) {
      if (tbl == nullptr) {
        continue;
      }
      if (PgTableOid(tbl->table_id) == rel_oid) {
        target_schema = tbl->schema_name;
        target_name = tbl->table_name;
        break;
      }
      if (HasExplicitPrimaryKey(*tbl) &&
          PgPkIndexOid(tbl->table_id) == rel_oid) {
        target_schema = tbl->schema_name;
        target_name = tbl->EffectivePkName();
        is_index = true;
        break;
      }
      for (const IndexCatalogEntry& idx : tbl->indexes) {
        if (PgIndexOid(idx.index_id) == rel_oid) {
          target_schema = idx.schema_name;
          target_name = idx.index_name;
          is_index = true;
          break;
        }
      }
      if (!target_name.empty()) {
        break;
      }
    }
  }

  if (target_name.empty()) {
    return false;
  }

  // 2. Walk the explicit effective search path (matching `Catalog::ResolveRelation`
  //    order where user schemas precede implicit `pg_catalog`, while an explicit
  //    `pg_catalog` entry in `search_path` shadows user schemas after it).
  //    Shadowing checks stay strictly within the matching namespace:
  //    table/view/sequence vs index.
  const std::vector<std::string> path = catalog.ResolveEffectiveSearchPath(
      /*prepend_implicit_pg_catalog=*/false);
  for (const std::string& sch : path) {
    if (sch == target_schema) {
      return true;
    }
    if (sch == Catalog::kPgCatalogSchema) {
      if (!is_index && LookupVirtualCatalogTable(target_name) != nullptr) {
        return false;
      }
      continue;
    }
    if (is_index) {
      if (catalog.GetIndex(sch, target_name).ok()) {
        return false;
      }
      for (const auto& t : catalog.ListTablesInSchema(sch)) {
        if (t != nullptr && HasExplicitPrimaryKey(*t) &&
            t->EffectivePkName() == target_name) {
          return false;
        }
      }
    } else {
      if (catalog.GetTable(sch, target_name).ok() ||
          catalog.GetView(sch, target_name).ok() ||
          catalog.GetSequence(sch, target_name).ok()) {
        return false;
      }
    }
  }
  return false;
}

bool IsPgRelationPublishable(const CatalogView& catalog, int64_t rel_oid) {
  for (const auto& tbl : catalog.ListTables()) {
    if (tbl != nullptr && PgTableOid(tbl->table_id) == rel_oid) {
      return tbl->schema_name != "pg_catalog";
    }
  }
  return false;
}

}  // namespace rocksql
