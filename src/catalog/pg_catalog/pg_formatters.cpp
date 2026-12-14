// =============================================================================
// catalog/pg_catalog/pg_formatters.cpp — PostgreSQL Type & Index Formatters
// =============================================================================
//
// Implements PostgreSQL metadata formatting and lookup utilities consumed by
// `pg_catalog` built-in scalar functions and `regtype` casts:
//   - `FormatPgTypeName`        (`format_type(oid, typmod)`)
//   - `LookupPgTypeOidByName`   (`'int4'::regtype`, `'pg_catalog.text'::regtype`)
//   - `FormatPgIndexDef`        (`pg_get_indexdef(indexrelid, colno, ...)`)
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
    case LogicalType::kVectorPgOid:
      if (typmod > 0) {
        return fmt::format("vector({})", typmod);
      }
      return "vector";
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
    case LogicalType::kVectorArrayPgOid:
      return "vector[]";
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
  if (lower == "vector")
    return finish(LogicalType::kVectorPgOid, LogicalType::kVectorArrayPgOid);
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
        const uint32_t col_idx = idx.key_columns[pos].col_idx;
        if (col_idx >= tbl->columns.size()) {
          return std::nullopt;
        }
        return QuotePgIdentIfNeeded(tbl->columns[col_idx].name);
      }

      if (const HnswIndexSpec* hnsw_spec = idx.SpecAs<HnswIndexSpec>();
          hnsw_spec != nullptr) {
        std::string_view opclass = "vector_l2_ops";
        switch (hnsw_spec->metric) {
          case VectorDistanceMetric::L2:
            opclass = "vector_l2_ops";
            break;
          case VectorDistanceMetric::COSINE:
            opclass = "vector_cosine_ops";
            break;
          case VectorDistanceMetric::IP:
            opclass = "vector_ip_ops";
            break;
        }
        const std::string col_name =
            (!idx.key_columns.empty() &&
             idx.key_columns[0].col_idx < tbl->columns.size())
                ? QuotePgIdentIfNeeded(
                      tbl->columns[idx.key_columns[0].col_idx].name)
                : std::string("?");
        if (hnsw_spec->quantization != VectorQuantization::NONE) {
          return fmt::format(
              "CREATE INDEX {} ON {}.{} USING hnsw ({} {}) "
              "WITH (m={}, ef_construction={}, quantization='{}')",
              QuotePgIdentIfNeeded(idx.index_name), schema, q_tbl, col_name,
              opclass, hnsw_spec->m, hnsw_spec->ef_construction,
              VectorQuantizationName(hnsw_spec->quantization));
        }
        return fmt::format(
            "CREATE INDEX {} ON {}.{} USING hnsw ({} {}) "
            "WITH (m={}, ef_construction={})",
            QuotePgIdentIfNeeded(idx.index_name), schema, q_tbl, col_name,
            opclass, hnsw_spec->m, hnsw_spec->ef_construction);
      }

      if (const Bm25IndexSpec* bm25_spec = idx.SpecAs<Bm25IndexSpec>();
          bm25_spec != nullptr) {
        std::vector<std::string> col_parts;
        col_parts.reserve(idx.key_columns.size());
        for (const IndexColumnDef& kc : idx.key_columns) {
          col_parts.push_back(
              (kc.col_idx < tbl->columns.size())
                  ? QuotePgIdentIfNeeded(tbl->columns[kc.col_idx].name)
                  : std::string("?"));
        }
        std::vector<std::string> weight_parts;
        weight_parts.reserve(bm25_spec->field_weights.size());
        for (float w : bm25_spec->field_weights) {
          weight_parts.push_back(fmt::format("{:g}", w));
        }
        return fmt::format(
            "CREATE INDEX {} ON {}.{} USING bm25 ({}) "
            "WITH (tokenizer='{}', k1={:g}, b={:g}, weights='{}')",
            QuotePgIdentIfNeeded(idx.index_name), schema, q_tbl,
            fmt::join(col_parts, ", "), TextTokenizerName(bm25_spec->tokenizer),
            bm25_spec->k1, bm25_spec->b, fmt::join(weight_parts, ","));
      }

      if (const TrigramIndexSpec* trigram_spec = idx.SpecAs<TrigramIndexSpec>();
          trigram_spec != nullptr) {
        const std::string col_name =
            (!idx.key_columns.empty() &&
             idx.key_columns[0].col_idx < tbl->columns.size())
                ? QuotePgIdentIfNeeded(
                      tbl->columns[idx.key_columns[0].col_idx].name)
                : std::string("?");
        return fmt::format(
            "CREATE INDEX {} ON {}.{} USING trigram ({}) "
            "WITH (gram_size={}, cjk_bigram={})",
            QuotePgIdentIfNeeded(idx.index_name), schema, q_tbl, col_name,
            trigram_spec->gram_size,
            trigram_spec->cjk_bigram ? "true" : "false");
      }

      std::vector<std::string> key_parts;
      key_parts.reserve(idx.key_columns.size());
      for (const IndexColumnDef& kc : idx.key_columns) {
        const std::string col_name =
            (kc.col_idx < tbl->columns.size())
                ? QuotePgIdentIfNeeded(tbl->columns[kc.col_idx].name)
                : std::string("?");
        key_parts.push_back(kc.is_desc ? fmt::format("{} DESC", col_name)
                                       : col_name);
      }
      return fmt::format("{} {} ON {}.{} USING btree ({})",
                         idx.is_unique ? "CREATE UNIQUE INDEX" : "CREATE INDEX",
                         QuotePgIdentIfNeeded(idx.index_name), schema, q_tbl,
                         fmt::join(key_parts, ", "));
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
