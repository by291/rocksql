// =============================================================================
// catalog/pg_catalog/empty_views.cpp — Empty PostgreSQL Compatibility Views
// =============================================================================
//
// Registers the 12 schema-only `pg_catalog` relations queried by `psql`
// meta-commands (`\d`, `\dt`, `\di`) for PostgreSQL features not present in
// RockSQL (column defaults, constraints, inheritance, tablespaces, extended
// stats, publications, RLS policies, rewrite rules, triggers).
//
// Each relation has `estimate_rows = nullptr` (0.0 rows) and
// `materialize = nullptr` (empty row set), keeping every view to a single
// self-contained schema declaration and registration call.
// =============================================================================

#include "catalog/pg_catalog_virtual.hpp"

namespace rocksql::pg_catalog_detail {
namespace {

constexpr VirtualColumnDef kPgAttrdefCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"adrelid", LogicalType{TypeId::INT8}},
    {"adnum", LogicalType{TypeId::INT4}},
    {"adbin", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kPgConstraintCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"conname", LogicalType{TypeId::TEXT}},
    {"connamespace", LogicalType{TypeId::INT8}},
    {"contype", LogicalType{TypeId::TEXT}},
    {"condeferrable", LogicalType{TypeId::BOOLEAN}},
    {"condeferred", LogicalType{TypeId::BOOLEAN}},
    {"convalidated", LogicalType{TypeId::BOOLEAN}},
    {"conrelid", LogicalType{TypeId::INT8}},
    {"contypid", LogicalType{TypeId::INT8}},
    {"conindid", LogicalType{TypeId::INT8}},
    {"conparentid", LogicalType{TypeId::INT8}},
    {"confrelid", LogicalType{TypeId::INT8}},
    {"confupdtype", LogicalType{TypeId::TEXT}},
    {"confdeltype", LogicalType{TypeId::TEXT}},
    {"confmatchtype", LogicalType{TypeId::TEXT}},
    {"conislocal", LogicalType{TypeId::BOOLEAN}},
    {"coninhcount", LogicalType{TypeId::INT4}},
    {"connoinherit", LogicalType{TypeId::BOOLEAN}},
    {"conperiod", LogicalType{TypeId::BOOLEAN}},
    {"conkey", LogicalType{TypeId::TEXT}},
    {"confkey", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kPgInheritsCols[] = {
    {"inhrelid", LogicalType{TypeId::INT8}},
    {"inhparent", LogicalType{TypeId::INT8}},
    {"inhseqno", LogicalType{TypeId::INT4}},
    {"inhdetachpending", LogicalType{TypeId::BOOLEAN}},
};

constexpr VirtualColumnDef kPgTablespaceCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"spcname", LogicalType{TypeId::TEXT}},
    {"spcowner", LogicalType{TypeId::INT8}},
};

constexpr VirtualColumnDef kPgStatisticExtCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"stxrelid", LogicalType{TypeId::INT8}},
    {"stxname", LogicalType{TypeId::TEXT}},
    {"stxnamespace", LogicalType{TypeId::INT8}},
    {"stxowner", LogicalType{TypeId::INT8}},
    {"stxstattarget", LogicalType{TypeId::INT4}},
    {"stxkind", LogicalType{TypeId::TEXT}},
    {"stxkeys", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kPgPublicationCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"pubname", LogicalType{TypeId::TEXT}},
    {"pubowner", LogicalType{TypeId::INT8}},
    {"puballtables", LogicalType{TypeId::BOOLEAN}},
    {"pubinsert", LogicalType{TypeId::BOOLEAN}},
    {"pubupdate", LogicalType{TypeId::BOOLEAN}},
    {"pubdelete", LogicalType{TypeId::BOOLEAN}},
    {"pubtruncate", LogicalType{TypeId::BOOLEAN}},
    {"pubviaroot", LogicalType{TypeId::BOOLEAN}},
};

constexpr VirtualColumnDef kPgPublicationNamespaceCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"pnpubid", LogicalType{TypeId::INT8}},
    {"pnnspid", LogicalType{TypeId::INT8}},
};

constexpr VirtualColumnDef kPgPublicationRelCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"prpubid", LogicalType{TypeId::INT8}},
    {"prrelid", LogicalType{TypeId::INT8}},
    {"prqual", LogicalType{TypeId::TEXT}},
    {"prattrs", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kPgPolicyCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"polname", LogicalType{TypeId::TEXT}},
    {"polrelid", LogicalType{TypeId::INT8}},
    {"polcmd", LogicalType{TypeId::TEXT}},
    {"polpermissive", LogicalType{TypeId::BOOLEAN}},
    {"polroles", LogicalType{TypeId::TEXT}},
    {"polqual", LogicalType{TypeId::TEXT}},
    {"polwithcheck", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kPgRewriteCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"rulename", LogicalType{TypeId::TEXT}},
    {"ev_class", LogicalType{TypeId::INT8}},
    {"ev_type", LogicalType{TypeId::TEXT}},
    {"ev_enabled", LogicalType{TypeId::TEXT}},
    {"is_instead", LogicalType{TypeId::BOOLEAN}},
    {"ev_qual", LogicalType{TypeId::TEXT}},
    {"ev_action", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kPgTriggerCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"tgrelid", LogicalType{TypeId::INT8}},
    {"tgparentid", LogicalType{TypeId::INT8}},
    {"tgname", LogicalType{TypeId::TEXT}},
    {"tgfoid", LogicalType{TypeId::INT8}},
    {"tgtype", LogicalType{TypeId::INT4}},
    {"tgenabled", LogicalType{TypeId::TEXT}},
    {"tgisinternal", LogicalType{TypeId::BOOLEAN}},
};

constexpr VirtualColumnDef kPgRulesCols[] = {
    {"schemaname", LogicalType{TypeId::TEXT}},
    {"tablename", LogicalType{TypeId::TEXT}},
    {"rulename", LogicalType{TypeId::TEXT}},
    {"definition", LogicalType{TypeId::TEXT}},
};

}  // namespace

// -----------------------------------------------------------------------------
// Category Registration
// -----------------------------------------------------------------------------

void RegisterEmptyPgCatalogViews(VirtualCatalogRegistry& registry) {
  registry.RegisterTable(VirtualTable{"pg_attrdef", kPgAttrdefCols});
  registry.RegisterTable(VirtualTable{"pg_constraint", kPgConstraintCols});
  registry.RegisterTable(VirtualTable{"pg_inherits", kPgInheritsCols});
  registry.RegisterTable(VirtualTable{"pg_tablespace", kPgTablespaceCols});
  registry.RegisterTable(VirtualTable{"pg_statistic_ext", kPgStatisticExtCols});
  registry.RegisterTable(VirtualTable{"pg_publication", kPgPublicationCols});
  registry.RegisterTable(
      VirtualTable{"pg_publication_namespace", kPgPublicationNamespaceCols});
  registry.RegisterTable(
      VirtualTable{"pg_publication_rel", kPgPublicationRelCols});
  registry.RegisterTable(VirtualTable{"pg_policy", kPgPolicyCols});
  registry.RegisterTable(VirtualTable{"pg_rewrite", kPgRewriteCols});
  registry.RegisterTable(VirtualTable{"pg_trigger", kPgTriggerCols});
  registry.RegisterTable(VirtualTable{"pg_rules", kPgRulesCols});
}

}  // namespace rocksql::pg_catalog_detail
