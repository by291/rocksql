// =============================================================================
// binder/bind_ddl_index.cpp — CREATE / DROP INDEX DDL Binder
// =============================================================================
//
// Binds `CREATE [UNIQUE] INDEX` and `DROP INDEX` across all four access methods
// (`B-Tree`, `HNSW`, `BM25`, `Trigram`), dispatching AM capability checks and
// option validation through `catalog/index_am.hpp` (`IndexAmDescriptor`).
// =============================================================================

#include "binder/binder_internal.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/expr_immutability.hpp"
#include "catalog/index_am.hpp"
#include "parser/ast_visitor.hpp"

namespace rocksql::binder_detail {

// -----------------------------------------------------------------------------
// Index DDL Statement Binders (`CREATE INDEX`, `DROP INDEX`)
// -----------------------------------------------------------------------------

// Binds `CREATE [UNIQUE] INDEX` against `catalog`:
//   - Resolves target table (`42P01` if absent).
//   - Resolves every index column name to a 0-based user column index,
//     rejecting unknown columns and hidden `_rowid` (`42703`).
//   - Rejects duplicate column names within a single index definition (`42601`).
Result<std::unique_ptr<BoundStatement>> BindCreateIndex(
    const ast::CreateIndexStmt& stmt, const CatalogView& catalog) {
  if (stmt.index_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "index name cannot be empty");
  }
  if (stmt.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
  }
  if (stmt.columns.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "index \"" + stmt.index_name + "\" must specify at least one column");
  }

  if (Status st = RejectVirtualCatalogWrite(catalog, stmt.schema_name,
                                            stmt.table_name, "create index on");
      !st.ok()) {
    return st;
  }

  auto table_res = catalog.ResolveTable(stmt.schema_name, stmt.table_name);
  if (!table_res.ok()) {
    return table_res.status();
  }
  const std::shared_ptr<const TableCatalogEntry>& table = table_res.value();
  if (table->EffectiveColumnarMode() == ColumnarStorageMode::TIERED) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "secondary indexes and non-PRIMARY KEY UNIQUE constraints are not "
        "supported on columnar_mode = 'tiered' tables");
  }
  if (table->EffectiveColumnarMode() == ColumnarStorageMode::APPEND_ONLY) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "indexes are not supported on append_only (USING pax) tables");
  }
  const uint32_t user_col_count = UserColumnCount(*table);

  const std::optional<IndexAccessMethod> parsed_am =
      ParseIndexAccessMethod(stmt.access_method);
  if (!parsed_am.has_value()) {
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "access method \"{}\" is not supported",
                          stmt.access_method);
  }
  const IndexAmDescriptor& am = GetIndexAmDescriptor(*parsed_am);

  bool has_expr_col = false;
  for (const ast::IndexColumnSpec& col : stmt.columns) {
    if (col.expr != nullptr) {
      has_expr_col = true;
      break;
    }
  }
  const bool has_predicate = (stmt.where_clause != nullptr);

  if ((has_expr_col || has_predicate) &&
      am.method != IndexAccessMethod::BTREE &&
      am.method != IndexAccessMethod::GIN) {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "{} indexes do not support expression keys or partial WHERE "
        "predicates (use a GENERATED ALWAYS AS (...) STORED column for "
        "computed keys)",
        am.display_name);
  }

  CreateIndexRequest req;
  req.schema_name = table->schema_name;
  req.index_name = stmt.index_name;
  req.table_name = table->table_name;
  req.is_unique = stmt.is_unique;
  req.if_not_exists = stmt.if_not_exists;
  req.access_method = am.method;
  req.key_columns.reserve(stmt.columns.size());

  std::unordered_set<uint32_t> seen_cols;
  seen_cols.reserve(stmt.columns.size());

  for (const ast::IndexColumnSpec& col : stmt.columns) {
    if (col.expr != nullptr) {
      std::vector<uint32_t> ref_col_ids;
      auto bound_res = Binder::BindTableIndexExpr(
          *table, ColumnBinding::kInvalidTableIndex, *col.expr, catalog,
          /*require_boolean=*/false, &ref_col_ids);
      if (!bound_res.ok()) {
        return bound_res.status();
      }
      const LogicalType key_type = bound_res.value()->return_type;
      if (key_type.id == TypeId::INVALID || key_type.id == TypeId::SQL_NULL ||
          key_type.id == TypeId::VECTOR ||
          (am.method == IndexAccessMethod::BTREE && !key_type.IsOrderable())) {
        return Status::Errorf(
            (am.method == IndexAccessMethod::BTREE && !key_type.IsOrderable())
                ? SqlState::UNDEFINED_OBJECT
                : SqlState::DATATYPE_MISMATCH,
            "data type {} has no default operator class for access method "
            "\"{}\"",
            key_type.Name(), am.sql_name);
      }

      IndexColumnDef kc;
      kc.col_idx = 0;
      kc.is_desc = col.is_desc;
      kc.is_expression = true;
      kc.expr_sql = ast::FormatExpr(*col.expr);
      kc.expr_type = key_type;
      kc.referenced_col_ids = std::move(ref_col_ids);
      req.key_columns.push_back(std::move(kc));
      continue;
    }

    const std::optional<uint32_t> col_idx =
        table->FindColumnIndex(col.col_name);
    if (!col_idx.has_value() || *col_idx >= user_col_count) {
      return Status::Error(SqlState::UNDEFINED_COLUMN,
                           "column \"" + col.col_name + "\" does not exist");
    }
    if (!seen_cols.insert(*col_idx).second) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "index \"" + stmt.index_name +
                               "\" contains duplicate column \"" +
                               col.col_name + "\"");
    }
    req.key_columns.push_back(IndexColumnDef{*col_idx, col.is_desc});
  }

  if (stmt.where_clause != nullptr) {
    std::vector<uint32_t> pred_ref_col_ids;
    auto pred_res = Binder::BindTableIndexExpr(
        *table, ColumnBinding::kInvalidTableIndex, *stmt.where_clause, catalog,
        /*require_boolean=*/true, &pred_ref_col_ids);
    if (!pred_res.ok()) {
      return pred_res.status();
    }
    req.predicate_sql = ast::FormatExpr(*stmt.where_clause);
    req.predicate_ref_col_ids = std::move(pred_ref_col_ids);
  }

  // Uniform capability validation driven by `IndexAmDescriptor` before
  // per-AM column-type checks and `WITH`-option parsing.
  if (stmt.is_unique && !am.supports_unique) {
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "{} indexes do not support UNIQUE", am.display_name);
  }

  // PostgreSQL invariant: any UNIQUE index on a partitioned parent MUST
  // include every partitioning key column as a plain key column.
  if (stmt.is_unique && table->IsPartitionedParent() &&
      table->partition_spec.has_value()) {
    std::unordered_set<uint32_t> plain_key_col_ids;
    plain_key_col_ids.reserve(req.key_columns.size());
    for (const IndexColumnDef& kc : req.key_columns) {
      if (!kc.is_expression && kc.col_idx < table->columns.size()) {
        plain_key_col_ids.insert(table->columns[kc.col_idx].col_id);
      }
    }
    for (uint32_t part_col_id : table->partition_spec->key_col_ids) {
      if (!plain_key_col_ids.contains(part_col_id)) {
        const auto pidx = table->FindColumnIndexById(part_col_id);
        const std::string_view key_name =
            pidx.has_value() ? std::string_view(table->columns[*pidx].name)
                             : std::string_view("?");
        return Status::Errorf(
            SqlState::FEATURE_NOT_SUPPORTED,
            "unique index on partitioned table \"{}\" must include all "
            "partitioning columns (missing \"{}\")",
            table->table_name, key_name);
      }
    }
  }
  if (stmt.columns.size() < am.min_key_columns ||
      stmt.columns.size() > am.max_key_columns) {
    if (am.min_key_columns == am.max_key_columns) {
      return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                            "{} indexes support exactly {} column{}",
                            am.display_name, am.max_key_columns,
                            am.max_key_columns == 1u ? "" : "s");
    }
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "{} indexes support between {} and {} columns",
                          am.display_name, am.min_key_columns,
                          am.max_key_columns);
  }
  for (const ast::IndexColumnSpec& col : stmt.columns) {
    if (col.is_desc && !am.supports_ordering) {
      return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                            "{} indexes do not support DESC column order",
                            am.display_name);
    }
    if (!col.opclass.empty() && !am.supports_opclass) {
      return Status::Errorf(
          SqlState::UNDEFINED_OBJECT,
          "operator class \"{}\" does not exist for access method \"{}\"",
          col.opclass, am.sql_name);
    }
  }
  if (!stmt.with_options.empty() && !am.supports_with_options) {
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "WITH options are not supported for {} indexes",
                          am.display_name);
  }

  switch (am.method) {
    case IndexAccessMethod::BTREE: {
      for (const IndexColumnDef& kc : req.key_columns) {
        const LogicalType kt =
            kc.is_expression ? kc.expr_type : table->columns[kc.col_idx].type;
        if (!kt.IsOrderable()) {
          return Status::Errorf(
              SqlState::UNDEFINED_OBJECT,
              "data type {} has no default operator class for access method "
              "\"btree\"",
              kt.Name());
        }
      }
      break;
    }

    case IndexAccessMethod::HNSW: {
      const ColumnDef& target_col = table->columns[req.key_columns[0].col_idx];
      if (target_col.type.id != TypeId::VECTOR ||
          target_col.type.vector_dim == 0) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "HNSW index requires a fixed-dimension VECTOR(dim) column (column "
            "\"{}\" has type {})",
            target_col.name, target_col.type.Name());
      }

      HnswIndexSpec spec;
      std::string opclass = stmt.columns[0].opclass;
      std::transform(
          opclass.begin(), opclass.end(), opclass.begin(),
          [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      constexpr std::string_view kPgCatalogPrefix = "pg_catalog.";
      if (opclass.starts_with(kPgCatalogPrefix)) {
        opclass.erase(0, kPgCatalogPrefix.size());
      }
      if (opclass.empty() || opclass == "vector_l2_ops") {
        spec.metric = VectorDistanceMetric::L2;
      } else if (opclass == "vector_cosine_ops") {
        spec.metric = VectorDistanceMetric::COSINE;
      } else if (opclass == "vector_ip_ops") {
        spec.metric = VectorDistanceMetric::IP;
      } else {
        return Status::Errorf(
            SqlState::UNDEFINED_OBJECT,
            "operator class \"{}\" does not exist for access method \"hnsw\"",
            stmt.columns[0].opclass);
      }

      for (const auto& [opt_key_raw, opt_val] : stmt.with_options) {
        std::string k = opt_key_raw;
        std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) {
          return static_cast<char>(std::tolower(c));
        });

        // Handle string-valued HNSW options before integer parsing.
        if (k == "quantization") {
          std::string v = opt_val;
          std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
          });
          if (v == "none" || v == "f32" || v == "float32") {
            spec.quantization = VectorQuantization::NONE;
          } else if (v == "fp16" || v == "f16") {
            spec.quantization = VectorQuantization::FP16;
          } else if (v == "sq8" || v == "int8") {
            spec.quantization = VectorQuantization::SQ8;
          } else if (v == "bq" || v == "binary") {
            spec.quantization = VectorQuantization::BQ;
          } else {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "invalid value \"{}\" for HNSW option \"quantization\" "
                "(expected none, fp16, sq8, or bq)",
                opt_val);
          }
          continue;
        }

        if (k != "m" && k != "ef_construction") {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "unrecognized HNSW index option \"{}\"",
                                opt_key_raw);
        }

        int64_t parsed = 0;
        const auto [ptr, ec] = std::from_chars(
            opt_val.data(), opt_val.data() + opt_val.size(), parsed);
        if (ec != std::errc{} || ptr != opt_val.data() + opt_val.size()) {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "invalid integer value \"{}\" for HNSW option "
                                "\"{}\"",
                                opt_val, opt_key_raw);
        }
        if (k == "m") {
          if (parsed < 2 || parsed > 100) {
            return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                  "HNSW option \"m\" must be between 2 and 100 "
                                  "(got {})",
                                  parsed);
          }
          spec.m = static_cast<uint16_t>(parsed);
        } else {
          if (parsed < 4 || parsed > 1000) {
            return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                  "HNSW option \"ef_construction\" must be "
                                  "between 4 and 1000 (got {})",
                                  parsed);
          }
          spec.ef_construction = static_cast<uint16_t>(parsed);
        }
      }

      req.am_spec = std::make_shared<HnswIndexSpec>(spec);
      break;
    }

    case IndexAccessMethod::BM25: {
      for (size_t i = 0; i < stmt.columns.size(); ++i) {
        const ColumnDef& target_col =
            table->columns[req.key_columns[i].col_idx];
        if (target_col.type.id != TypeId::TEXT) {
          return Status::Errorf(
              SqlState::DATATYPE_MISMATCH,
              "BM25 index requires TEXT or VARCHAR columns (column \"{}\" has "
              "type {})",
              target_col.name, target_col.type.Name());
        }
      }

      Bm25IndexSpec spec;
      spec.field_weights.assign(stmt.columns.size(), 1.0f);

      for (const auto& [opt_key_raw, opt_val] : stmt.with_options) {
        std::string k = opt_key_raw;
        std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) {
          return static_cast<char>(std::tolower(c));
        });

        if (k == "tokenizer") {
          if (!ParseTextTokenizerKind(opt_val, &spec.tokenizer)) {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "invalid value \"{}\" for BM25 option \"tokenizer\" "
                "(expected standard, english, simple, or jieba)",
                opt_val);
          }
          continue;
        }

        if (k == "k1" || k == "b") {
          double parsed = 0.0;
          const auto [ptr, ec] = std::from_chars(
              opt_val.data(), opt_val.data() + opt_val.size(), parsed);
          if (ec != std::errc{} || ptr != opt_val.data() + opt_val.size() ||
              !std::isfinite(parsed)) {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "invalid floating-point value \"{}\" for BM25 option \"{}\"",
                opt_val, opt_key_raw);
          }
          if (k == "k1") {
            if (parsed < 0.0 || parsed > 10.0) {
              return Status::Errorf(
                  SqlState::INVALID_PARAMETER_VALUE,
                  "BM25 option \"k1\" must be between 0.0 and 10.0 (got {})",
                  opt_val);
            }
            spec.k1 = static_cast<float>(parsed);
          } else {
            if (parsed < 0.0 || parsed > 1.0) {
              return Status::Errorf(
                  SqlState::INVALID_PARAMETER_VALUE,
                  "BM25 option \"b\" must be between 0.0 and 1.0 (got {})",
                  opt_val);
            }
            spec.b = static_cast<float>(parsed);
          }
          continue;
        }

        if (k == "weights") {
          std::vector<float> parsed_weights;
          size_t pos = 0;
          while (pos <= opt_val.size()) {
            const size_t comma = opt_val.find(',', pos);
            std::string_view token =
                (comma == std::string::npos)
                    ? std::string_view(opt_val).substr(pos)
                    : std::string_view(opt_val).substr(pos, comma - pos);
            while (!token.empty() && std::isspace(static_cast<unsigned char>(
                                         token.front())) != 0) {
              token.remove_prefix(1);
            }
            while (!token.empty() && std::isspace(static_cast<unsigned char>(
                                         token.back())) != 0) {
              token.remove_suffix(1);
            }
            double w = 0.0;
            const auto [ptr, ec] =
                std::from_chars(token.data(), token.data() + token.size(), w);
            const float wf = static_cast<float>(w);
            if (token.empty() || ec != std::errc{} ||
                ptr != token.data() + token.size() || !std::isfinite(w) ||
                w <= 0.0 || w > 100.0 || !std::isfinite(wf) || !(wf > 0.0f) ||
                wf > 100.0f) {
              return Status::Errorf(
                  SqlState::INVALID_PARAMETER_VALUE,
                  "invalid weight \"{}\" in BM25 option \"weights\" "
                  "(must be in (0.0, 100.0])",
                  token);
            }
            parsed_weights.push_back(wf);
            if (comma == std::string::npos) {
              break;
            }
            pos = comma + 1;
          }
          if (parsed_weights.size() != stmt.columns.size()) {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "BM25 option \"weights\" count ({}) must match indexed column "
                "count ({})",
                parsed_weights.size(), stmt.columns.size());
          }
          spec.field_weights = std::move(parsed_weights);
          continue;
        }

        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "unrecognized BM25 index option \"{}\"",
                              opt_key_raw);
      }

      // Tokenizer plan invariance: forbid two BM25 indexes on the exact same
      // ordered column list with conflicting tokenizers so non-BM25 fallback
      // plans (`SeqScan`, `B-Tree + Filter`) always agree identically with
      // `Bm25IndexScan`.
      for (const IndexCatalogEntry& existing : table->indexes) {
        const Bm25IndexSpec* existing_spec = existing.SpecAs<Bm25IndexSpec>();
        if (existing_spec == nullptr ||
            existing.key_columns != req.key_columns) {
          continue;
        }
        if (existing_spec->tokenizer != spec.tokenizer) {
          return Status::Errorf(
              SqlState::FEATURE_NOT_SUPPORTED,
              "cannot create BM25 index \"{}\" with tokenizer '{}' because "
              "existing BM25 index \"{}\" on the same column list uses "
              "tokenizer '{}'",
              stmt.index_name, TextTokenizerName(spec.tokenizer),
              existing.index_name, TextTokenizerName(existing_spec->tokenizer));
        }
      }

      req.am_spec = std::make_shared<Bm25IndexSpec>(std::move(spec));
      break;
    }

    case IndexAccessMethod::TRIGRAM: {
      const ColumnDef& target_col = table->columns[req.key_columns[0].col_idx];
      if (target_col.type.id != TypeId::TEXT) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "trigram index requires a TEXT or VARCHAR column (column \"{}\" "
            "has type {})",
            target_col.name, target_col.type.Name());
      }

      TrigramIndexSpec spec;
      bool cjk_bigram_specified = false;
      bool cjk_bigram_val = true;

      for (const auto& [opt_key_raw, opt_val] : stmt.with_options) {
        std::string k = opt_key_raw;
        std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) {
          return static_cast<char>(std::tolower(c));
        });

        if (k == "gram_size") {
          int64_t parsed = 0;
          const auto [ptr, ec] = std::from_chars(
              opt_val.data(), opt_val.data() + opt_val.size(), parsed);
          if (ec != std::errc{} || ptr != opt_val.data() + opt_val.size() ||
              (parsed != 2 && parsed != 3)) {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "trigram option \"gram_size\" must be 2 or 3 (got \"{}\")",
                opt_val);
          }
          spec.gram_size = static_cast<uint8_t>(parsed);
          continue;
        }

        if (k == "cjk_bigram") {
          std::string v = opt_val;
          std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
          });
          if (v == "true" || v == "on" || v == "1" || v == "t" || v == "yes") {
            cjk_bigram_val = true;
          } else if (v == "false" || v == "off" || v == "0" || v == "f" ||
                     v == "no") {
            cjk_bigram_val = false;
          } else {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "invalid boolean value \"{}\" for trigram option "
                "\"cjk_bigram\"",
                opt_val);
          }
          cjk_bigram_specified = true;
          continue;
        }

        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "unrecognized trigram index option \"{}\"",
                              opt_key_raw);
      }

      if (spec.gram_size == 2u) {
        if (cjk_bigram_specified && cjk_bigram_val) {
          return Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              "trigram option \"cjk_bigram\" is redundant when gram_size = 2");
        }
        spec.cjk_bigram = false;
      } else {
        spec.cjk_bigram = cjk_bigram_specified ? cjk_bigram_val : true;
      }

      req.am_spec = std::make_shared<TrigramIndexSpec>(spec);
      break;
    }

    case IndexAccessMethod::GRAPH: {
      const ColumnDef& src_col = table->columns[req.key_columns[0].col_idx];
      const ColumnDef& dst_col = table->columns[req.key_columns[1].col_idx];

      auto is_int_key = [](TypeId id) noexcept {
        return id == TypeId::INT4 || id == TypeId::INT8;
      };
      auto is_numeric_weight = [](TypeId id) noexcept {
        return id == TypeId::INT4 || id == TypeId::INT8 ||
               id == TypeId::FLOAT8 || id == TypeId::NUMERIC;
      };

      GraphIndexSpec spec;
      if (is_int_key(src_col.type.id) && is_int_key(dst_col.type.id)) {
        spec.key_kind = GraphNodeKeyKind::INT64;
      } else if (src_col.type.id == TypeId::UUID &&
                 dst_col.type.id == TypeId::UUID) {
        spec.key_kind = GraphNodeKeyKind::UUID;
      } else if (src_col.type.id == TypeId::TEXT &&
                 dst_col.type.id == TypeId::TEXT) {
        spec.key_kind = GraphNodeKeyKind::TEXT;
      } else {
        return Status::Errorf(
            SqlState::FEATURE_NOT_SUPPORTED,
            "graph index endpoint columns (\"{}\": {}, \"{}\": {}) must share "
            "a supported key family (INT4/INT8, UUID, or TEXT)",
            src_col.name, src_col.type.Name(), dst_col.name,
            dst_col.type.Name());
      }

      for (const auto& [opt_key_raw, opt_val] : stmt.with_options) {
        std::string k = opt_key_raw;
        std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) {
          return static_cast<char>(std::tolower(c));
        });

        if (k == "directed") {
          std::string v = opt_val;
          std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
          });
          if (v == "true" || v == "on" || v == "1" || v == "t" || v == "yes") {
            spec.directed = true;
          } else if (v == "false" || v == "off" || v == "0" || v == "f" ||
                     v == "no") {
            spec.directed = false;
          } else {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "invalid boolean value \"{}\" for graph option \"directed\"",
                opt_val);
          }
          continue;
        }

        if (k == "weight_col") {
          const std::optional<uint32_t> w_idx = table->FindColumnIndex(opt_val);
          if (!w_idx.has_value() || *w_idx >= user_col_count) {
            return Status::Errorf(
                SqlState::UNDEFINED_COLUMN,
                "graph option \"weight_col\" references unknown column \"{}\"",
                opt_val);
          }
          const ColumnDef& w_col = table->columns[*w_idx];
          if (!is_numeric_weight(w_col.type.id)) {
            return Status::Errorf(
                SqlState::DATATYPE_MISMATCH,
                "graph option \"weight_col\" requires a numeric column "
                "(INT4, INT8, FLOAT8, or NUMERIC; column \"{}\" has type {})",
                w_col.name, w_col.type.Name());
          }
          spec.weight_col_id = w_col.col_id;
          spec.weight_col_name = w_col.name;
          continue;
        }

        if (k == "label_col") {
          const std::optional<uint32_t> l_idx = table->FindColumnIndex(opt_val);
          if (!l_idx.has_value() || *l_idx >= user_col_count) {
            return Status::Errorf(
                SqlState::UNDEFINED_COLUMN,
                "graph option \"label_col\" references unknown column \"{}\"",
                opt_val);
          }
          const ColumnDef& l_col = table->columns[*l_idx];
          if (l_col.type.id != TypeId::TEXT) {
            return Status::Errorf(
                SqlState::DATATYPE_MISMATCH,
                "graph option \"label_col\" requires a TEXT or VARCHAR column "
                "(column \"{}\" has type {})",
                l_col.name, l_col.type.Name());
          }
          spec.label_col_id = l_col.col_id;
          spec.label_col_name = l_col.name;
          continue;
        }

        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "unrecognized graph index option \"{}\"",
                              opt_key_raw);
      }

      req.am_spec = std::make_shared<GraphIndexSpec>(std::move(spec));
      break;
    }

    case IndexAccessMethod::GIN: {
      const IndexColumnDef& kc = req.key_columns[0];
      const LogicalType key_type =
          kc.is_expression ? kc.expr_type : table->columns[kc.col_idx].type;
      if (key_type.id != TypeId::JSONB) {
        return Status::Errorf(
            SqlState::UNDEFINED_OBJECT,
            "data type {} has no default operator class for access method "
            "\"gin\"",
            key_type.Name());
      }

      std::string opclass = stmt.columns[0].opclass;
      std::transform(
          opclass.begin(), opclass.end(), opclass.begin(),
          [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      constexpr std::string_view kPgCatalogPrefix = "pg_catalog.";
      if (opclass.starts_with(kPgCatalogPrefix)) {
        opclass.erase(0, kPgCatalogPrefix.size());
      }

      GinOpClassKind opclass_kind = GinOpClassKind::JSONB_OPS;
      if (opclass.empty() || opclass == "jsonb_ops") {
        opclass_kind = GinOpClassKind::JSONB_OPS;
      } else if (opclass == "jsonb_path_ops") {
        opclass_kind = GinOpClassKind::JSONB_PATH_OPS;
      } else {
        return Status::Errorf(
            SqlState::UNDEFINED_OBJECT,
            "operator class \"{}\" does not exist for access method \"gin\"",
            stmt.columns[0].opclass);
      }

      req.am_spec = std::make_shared<GinIndexSpec>(opclass_kind);
      break;
    }

    case IndexAccessMethod::GIST: {
      const ColumnDef& target_col = table->columns[req.key_columns[0].col_idx];
      if (target_col.type.id != TypeId::GEOMETRY) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "GiST index requires a GEOMETRY column (column \"{}\" has type {})",
            target_col.name, target_col.type.Name());
      }

      SpatialIndexSpec spec;
      std::string opclass = stmt.columns[0].opclass;
      std::transform(
          opclass.begin(), opclass.end(), opclass.begin(),
          [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      constexpr std::string_view kPgCatalogPrefix = "pg_catalog.";
      if (opclass.starts_with(kPgCatalogPrefix)) {
        opclass.erase(0, kPgCatalogPrefix.size());
      }
      if (opclass.empty() || opclass == "gist_geometry_ops_2d") {
        spec.opclass = SpatialOpClassKind::GIST_GEOMETRY_OPS_2D;
      } else {
        return Status::Errorf(
            SqlState::UNDEFINED_OBJECT,
            "operator class \"{}\" does not exist for access method \"gist\"",
            stmt.columns[0].opclass);
      }

      for (const auto& [opt_key_raw, opt_val] : stmt.with_options) {
        std::string k = opt_key_raw;
        std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) {
          return static_cast<char>(std::tolower(c));
        });

        if (k != "node_capacity") {
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "unrecognized GiST index option \"{}\"",
                                opt_key_raw);
        }

        int64_t parsed = 0;
        const auto [ptr, ec] = std::from_chars(
            opt_val.data(), opt_val.data() + opt_val.size(), parsed);
        if (ec != std::errc{} || ptr != opt_val.data() + opt_val.size()) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "invalid integer value \"{}\" for GiST option \"node_capacity\"",
              opt_val);
        }
        if (parsed < kMinSpatialNodeCapacity ||
            parsed > kMaxSpatialNodeCapacity) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "GiST option \"node_capacity\" must be between {} and {} "
              "(got {})",
              kMinSpatialNodeCapacity, kMaxSpatialNodeCapacity, parsed);
        }
        spec.node_capacity = static_cast<uint16_t>(parsed);
      }

      req.am_spec = std::make_shared<SpatialIndexSpec>(spec);
      break;
    }
  }

  return std::make_unique<BoundCreateIndex>(std::move(req));
}

Result<std::unique_ptr<BoundStatement>> BindDropIndex(
    const ast::DropIndexStmt& stmt, const CatalogView& catalog) {
  if (stmt.index_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "index name cannot be empty");
  }
  if (stmt.schema_name == "pg_catalog") {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot drop system catalog index \"pg_catalog." +
                             stmt.index_name + "\"");
  }

  std::string schema = stmt.schema_name;
  auto idx_res = catalog.ResolveIndex(schema, stmt.index_name);
  if (idx_res.ok()) {
    if (idx_res.value().parent_index_id != 0) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop index \"{}\" because partition parent index requires it",
          stmt.index_name);
    }
    if (schema.empty()) {
      schema = idx_res.value().schema_name;
    }
  } else if (schema.empty()) {
    schema = std::string(Catalog::kDefaultSchema);
  }
  return std::make_unique<BoundDropIndex>(std::move(schema), stmt.index_name,
                                          stmt.if_exists, stmt.cascade);
}

}  // namespace rocksql::binder_detail
