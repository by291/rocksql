// =============================================================================
// tests/unit/partition_pruning_test.cpp — Static Pruning & PointPlanner Tests
// =============================================================================
//
// Verifies Stage 1B static partition pruning (`RANGE`, `LIST`, `HASH`,
// `DEFAULT`, multi-column lexicographic bounds, gap-free `DEFAULT` pruning,
// bounded `OR` disjunctions, `$1` dynamic predicate extraction), post-pruning
// `LogicalPropertyDeriver` cardinality, and `PointPlanner` partition routing.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "catalog/partition_directory.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/planner.hpp"
#include "optimizer/point_planner.hpp"
#include "optimizer/rewrites/partition_pruning.hpp"
#include "plan/physical_plan.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

PartitionBoundDatum MakeIntBound(int32_t v) {
  PartitionBoundDatum d;
  d.kind = PartitionBoundKind::VALUE;
  d.typed_value = Value::MakeInt4(v);
  KeyCodec::EncodeValueAsc(*d.typed_value, &d.encoded_asc_key);
  return d;
}

PartitionBoundDatum MakeTextBound(std::string s) {
  PartitionBoundDatum d;
  d.kind = PartitionBoundKind::VALUE;
  d.typed_value = Value::MakeText(std::move(s));
  KeyCodec::EncodeValueAsc(*d.typed_value, &d.encoded_asc_key);
  return d;
}

PartitionBoundDatum MakeMinBound() {
  PartitionBoundDatum d;
  d.kind = PartitionBoundKind::MINVALUE;
  return d;
}

PartitionBoundDatum MakeMaxBound() {
  PartitionBoundDatum d;
  d.kind = PartitionBoundKind::MAXVALUE;
  return d;
}

std::unique_ptr<BoundExpr> ColRef(uint64_t tidx, uint32_t cidx, TypeId t) {
  return std::make_unique<BoundColumnRefExpr>(ColumnBinding{tidx, cidx},
                                              LogicalType{t});
}

std::unique_ptr<BoundExpr> IntLit(int32_t v) {
  return std::make_unique<BoundConstantExpr>(Value::MakeInt4(v));
}

std::unique_ptr<BoundExpr> TextLit(std::string s) {
  return std::make_unique<BoundConstantExpr>(Value::MakeText(std::move(s)));
}

std::unique_ptr<BoundExpr> Cmp(BinaryOp op, std::unique_ptr<BoundExpr> l,
                               std::unique_ptr<BoundExpr> r) {
  return std::make_unique<BoundBinaryExpr>(op, LogicalType{TypeId::BOOLEAN},
                                           std::move(l), std::move(r));
}

std::unique_ptr<BoundExpr> And(std::unique_ptr<BoundExpr> a,
                               std::unique_ptr<BoundExpr> b) {
  return std::make_unique<BoundBoolExpr>(BoolOp::AND, std::move(a),
                                         std::move(b));
}

std::unique_ptr<BoundExpr> Or(std::unique_ptr<BoundExpr> a,
                              std::unique_ptr<BoundExpr> b) {
  return std::make_unique<BoundBoolExpr>(BoolOp::OR, std::move(a),
                                         std::move(b));
}

class PartitionPruningTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    dir_ = std::filesystem::temp_directory_path() /
           ("rocksql_part_prune_test_" + std::to_string(ts));
    std::filesystem::create_directories(dir_);
    auto eng_res = RocksEngine::Open(dir_.string());
    ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
    engine_ = std::move(eng_res).value();
    auto cat_res = Catalog::Load(engine_.get(), /*sync_wal=*/false);
    ASSERT_TRUE(cat_res.ok()) << cat_res.status().message();
    catalog_ = std::move(cat_res).value();
    txn_mgr_ = std::make_unique<TxnManager>(engine_.get(), /*sync_wal=*/false);
  }

  void TearDown() override {
    txn_mgr_.reset();
    catalog_.reset();
    engine_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  std::shared_ptr<const TableCatalogEntry> CreateParent(
      std::string name, std::vector<ColumnDef> cols,
      std::vector<std::string> pk, PartitionStrategy strategy,
      std::vector<uint32_t> key_col_ids) {
    CreateTableRequest req;
    req.table_name = std::move(name);
    req.columns = std::move(cols);
    req.pk_column_names = std::move(pk);
    req.is_partitioned = true;
    req.partition_spec = PartitionSpec{strategy, std::move(key_col_ids)};
    auto txn = txn_mgr_->Begin(IsolationLevel::READ_COMMITTED);
    auto r = catalog_->CreateTableInTxn(req, txn.get());
    EXPECT_TRUE(r.ok()) << r.status().message();
    EXPECT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
    return catalog_->GetTable("public", req.table_name).value();
  }

  std::shared_ptr<const TableCatalogEntry> CreateChild(
      const TableCatalogEntry& parent, std::string name,
      PartitionBoundSpec bound) {
    CreateTableRequest req;
    req.table_name = std::move(name);
    req.columns = parent.columns;
    for (uint32_t pk_idx : parent.pk_col_indices) {
      req.pk_column_names.push_back(parent.columns[pk_idx].name);
    }
    req.parent_table_id = parent.table_id;
    req.partition_bound = std::move(bound);
    req.preserve_column_ids = true;
    req.initial_next_col_id = parent.next_col_id;
    auto txn = txn_mgr_->Begin(IsolationLevel::READ_COMMITTED);
    auto r = catalog_->CreateTableInTxn(req, txn.get());
    EXPECT_TRUE(r.ok()) << r.status().message();
    EXPECT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
    return catalog_->GetTable("public", req.table_name).value();
  }

  std::filesystem::path dir_;
  std::unique_ptr<RocksEngine> engine_;
  std::unique_ptr<Catalog> catalog_;
  std::unique_ptr<TxnManager> txn_mgr_;
};

TEST_F(PartitionPruningTest, RangeSingleAndMultiColumnGapFreeDefaultAndOr) {
  // Single-column RANGE `[0, 100)`, `[100, 200)`, `[300, 400)` + `DEFAULT`.
  auto parent =
      CreateParent("events",
                   {ColumnDef(0, "ts", LogicalType{TypeId::INT4}, false),
                    ColumnDef(1, "id", LogicalType{TypeId::INT4}, false)},
                   {"ts", "id"}, PartitionStrategy::RANGE, {0});

  PartitionBoundSpec b1;
  b1.range_lower = {MakeIntBound(0)};
  b1.range_upper = {MakeIntBound(100)};
  auto p1 = CreateChild(*parent, "events_p1", b1);

  PartitionBoundSpec b2;
  b2.range_lower = {MakeIntBound(100)};
  b2.range_upper = {MakeIntBound(200)};
  auto p2 = CreateChild(*parent, "events_p2", b2);

  PartitionBoundSpec b3;
  b3.range_lower = {MakeIntBound(300)};
  b3.range_upper = {MakeIntBound(400)};
  auto p3 = CreateChild(*parent, "events_p3", b3);

  PartitionBoundSpec bdef;
  bdef.is_default = true;
  auto pdef = CreateChild(*parent, "events_def", bdef);

  const CatalogView cat = catalog_->View();
  constexpr uint64_t kTidx = 1;

  // 1. Exact equality `ts = 150` -> strictly `{p2}` (`DEFAULT` pruned!).
  {
    auto pred = Cmp(BinaryOp::EQ, ColRef(kTidx, 0, TypeId::INT4), IntLit(150));
    const BoundExpr* conjs[] = {pred.get()};
    auto info =
        EvaluatePartitionPruningForPredicates(*parent, kTidx, conjs, cat);
    EXPECT_TRUE(info.static_pruning_applied);
    EXPECT_EQ(info.total_partition_count, 4u);
    EXPECT_EQ(info.surviving_child_ids, std::vector<uint32_t>{p2->table_id});
  }

  // 2. Contiguous covered range `ts >= 50 AND ts < 180` -> `{p1, p2}` (`DEFAULT`
  //    pruned because `[0, 100)` + `[100, 200)` covers `[50, 180)` with 0 gaps!).
  {
    auto pred =
        And(Cmp(BinaryOp::GTE, ColRef(kTidx, 0, TypeId::INT4), IntLit(50)),
            Cmp(BinaryOp::LT, ColRef(kTidx, 0, TypeId::INT4), IntLit(180)));
    const BoundExpr* conjs[] = {pred.get()};
    auto info =
        EvaluatePartitionPruningForPredicates(*parent, kTidx, conjs, cat);
    EXPECT_EQ(info.surviving_child_ids,
              (std::vector<uint32_t>{p1->table_id, p2->table_id}));
  }

  // 3. Gap-spanning range `ts >= 150 AND ts < 350` -> `{p2, p3, pdef}`
  //    (`DEFAULT` kept because `[200, 300)` is uncovered!).
  {
    auto pred =
        And(Cmp(BinaryOp::GTE, ColRef(kTidx, 0, TypeId::INT4), IntLit(150)),
            Cmp(BinaryOp::LT, ColRef(kTidx, 0, TypeId::INT4), IntLit(350)));
    const BoundExpr* conjs[] = {pred.get()};
    auto info =
        EvaluatePartitionPruningForPredicates(*parent, kTidx, conjs, cat);
    EXPECT_EQ(
        info.surviving_child_ids,
        (std::vector<uint32_t>{p2->table_id, p3->table_id, pdef->table_id}));
  }

  // 4. `ts IS NULL` -> `RANGE` routes NULL strictly to `{pdef}`.
  {
    auto pred = std::make_unique<BoundNullTestExpr>(
        NullTestOp::IS_NULL, ColRef(kTidx, 0, TypeId::INT4));
    const BoundExpr* conjs[] = {pred.get()};
    auto info =
        EvaluatePartitionPruningForPredicates(*parent, kTidx, conjs, cat);
    EXPECT_EQ(info.surviving_child_ids, std::vector<uint32_t>{pdef->table_id});
  }

  // 5. `OR` disjunction `(ts >= 10 AND ts < 20) OR (ts = 350)` -> `{p1, p3}`.
  {
    auto pred =
        Or(And(Cmp(BinaryOp::GTE, ColRef(kTidx, 0, TypeId::INT4), IntLit(10)),
               Cmp(BinaryOp::LT, ColRef(kTidx, 0, TypeId::INT4), IntLit(20))),
           Cmp(BinaryOp::EQ, ColRef(kTidx, 0, TypeId::INT4), IntLit(350)));
    const BoundExpr* conjs[] = {pred.get()};
    auto info =
        EvaluatePartitionPruningForPredicates(*parent, kTidx, conjs, cat);
    EXPECT_EQ(info.surviving_child_ids,
              (std::vector<uint32_t>{p1->table_id, p3->table_id}));
  }

  // 6. Contradiction `ts > 100 AND ts < 50` -> 0 surviving children!
  {
    auto pred =
        And(Cmp(BinaryOp::GT, ColRef(kTidx, 0, TypeId::INT4), IntLit(100)),
            Cmp(BinaryOp::LT, ColRef(kTidx, 0, TypeId::INT4), IntLit(50)));
    const BoundExpr* conjs[] = {pred.get()};
    auto info =
        EvaluatePartitionPruningForPredicates(*parent, kTidx, conjs, cat);
    EXPECT_TRUE(info.all_children_pruned());
  }

  // 7. Parameterized `$1` predicate extracted for init-time dynamic pruning.
  {
    auto pred =
        Cmp(BinaryOp::EQ, ColRef(kTidx, 0, TypeId::INT4),
            std::make_unique<BoundParamExpr>(1u, LogicalType{TypeId::INT4}));
    const BoundExpr* conjs[] = {pred.get()};
    auto info =
        EvaluatePartitionPruningForPredicates(*parent, kTidx, conjs, cat);
    EXPECT_EQ(info.surviving_child_ids.size(), 4u);
    EXPECT_EQ(info.dynamic_prune_predicates.size(), 1u);
  }

  // 8. Unbounded `MINVALUE` / `MAXVALUE` range bounds.
  {
    auto ub_parent = CreateParent(
        "unbounded_rng", {ColumnDef(0, "k", LogicalType{TypeId::INT4}, false)},
        {"k"}, PartitionStrategy::RANGE, {0});

    PartitionBoundSpec lo_spec;
    lo_spec.range_lower = {MakeMinBound()};
    lo_spec.range_upper = {MakeIntBound(0)};
    auto lo_child = CreateChild(*ub_parent, "ub_lo", lo_spec);

    PartitionBoundSpec hi_spec;
    hi_spec.range_lower = {MakeIntBound(0)};
    hi_spec.range_upper = {MakeMaxBound()};
    auto hi_child = CreateChild(*ub_parent, "ub_hi", hi_spec);

    auto p_neg = Cmp(BinaryOp::LT, ColRef(5u, 0, TypeId::INT4), IntLit(-100));
    const BoundExpr* conjs_neg[] = {p_neg.get()};
    auto info_neg = EvaluatePartitionPruningForPredicates(
        *ub_parent, 5u, conjs_neg, catalog_->View());
    EXPECT_EQ(info_neg.surviving_child_ids,
              std::vector<uint32_t>{lo_child->table_id});

    auto p_pos = Cmp(BinaryOp::GTE, ColRef(5u, 0, TypeId::INT4), IntLit(0));
    const BoundExpr* conjs_pos[] = {p_pos.get()};
    auto info_pos = EvaluatePartitionPruningForPredicates(
        *ub_parent, 5u, conjs_pos, catalog_->View());
    EXPECT_EQ(info_pos.surviving_child_ids,
              std::vector<uint32_t>{hi_child->table_id});
  }

  // 9. Multi-column `RANGE (region, ts)` lexicographic prefix pruning.
  {
    auto mc_parent =
        CreateParent("mc_rng",
                     {ColumnDef(0, "region", LogicalType{TypeId::INT4}, false),
                      ColumnDef(1, "ts", LogicalType{TypeId::INT4}, false)},
                     {"region", "ts"}, PartitionStrategy::RANGE, {0, 1});

    PartitionBoundSpec mc1;
    mc1.range_lower = {MakeIntBound(1), MakeIntBound(0)};
    mc1.range_upper = {MakeIntBound(1), MakeIntBound(100)};
    auto mc_c1 = CreateChild(*mc_parent, "mc_c1", mc1);

    PartitionBoundSpec mc2;
    mc2.range_lower = {MakeIntBound(1), MakeIntBound(100)};
    mc2.range_upper = {MakeIntBound(1), MakeIntBound(200)};
    auto mc_c2 = CreateChild(*mc_parent, "mc_c2", mc2);

    PartitionBoundSpec mc3;
    mc3.range_lower = {MakeIntBound(2), MakeIntBound(0)};
    mc3.range_upper = {MakeIntBound(2), MakeIntBound(100)};
    auto mc_c3 = CreateChild(*mc_parent, "mc_c3", mc3);

    // Pinned leading key `region = 1` + `ts >= 120` -> strictly `{mc_c2}`.
    auto pred =
        And(Cmp(BinaryOp::EQ, ColRef(6u, 0, TypeId::INT4), IntLit(1)),
            Cmp(BinaryOp::GTE, ColRef(6u, 1, TypeId::INT4), IntLit(120)));
    const BoundExpr* conjs[] = {pred.get()};
    auto info = EvaluatePartitionPruningForPredicates(*mc_parent, 6u, conjs,
                                                      catalog_->View());
    EXPECT_EQ(info.surviving_child_ids, std::vector<uint32_t>{mc_c2->table_id});

    // Leading key `region = 2` alone -> `{mc_c3}`.
    auto pred2 = Cmp(BinaryOp::EQ, ColRef(6u, 0, TypeId::INT4), IntLit(2));
    const BoundExpr* conjs2[] = {pred2.get()};
    auto info2 = EvaluatePartitionPruningForPredicates(*mc_parent, 6u, conjs2,
                                                       catalog_->View());
    EXPECT_EQ(info2.surviving_child_ids,
              std::vector<uint32_t>{mc_c3->table_id});
    (void)mc_c1;
  }
}

TEST_F(PartitionPruningTest, ListHashPruningPostPruningStatsAndPointPlanner) {
  // 1. LIST partitioning with explicit NULL bucket + `DEFAULT`.
  auto reg =
      CreateParent("reg",
                   {ColumnDef(0, "region", LogicalType{TypeId::TEXT}, true),
                    ColumnDef(1, "id", LogicalType{TypeId::INT4}, false)},
                   {"id"}, PartitionStrategy::LIST, {0});

  PartitionBoundSpec lus;
  lus.list_values = {MakeTextBound("us"), MakeTextBound("ca")};
  auto reg_us = CreateChild(*reg, "reg_us", lus);

  PartitionBoundSpec leu;
  leu.list_values = {MakeTextBound("eu")};
  leu.list_has_null = true;
  auto reg_eu = CreateChild(*reg, "reg_eu", leu);

  PartitionBoundSpec ldef;
  ldef.is_default = true;
  auto reg_def = CreateChild(*reg, "reg_def", ldef);

  // 2. HASH partitioning (modulus 2: rem 0, rem 1).
  auto sess =
      CreateParent("sess",
                   {ColumnDef(0, "sid", LogicalType{TypeId::INT4}, false),
                    ColumnDef(1, "val", LogicalType{TypeId::INT4}, true)},
                   {"sid"}, PartitionStrategy::HASH, {0});
  PartitionBoundSpec h0;
  h0.hash_modulus = 2;
  h0.hash_remainder = 0;
  auto sess_0 = CreateChild(*sess, "sess_0", h0);
  PartitionBoundSpec h1;
  h1.hash_modulus = 2;
  h1.hash_remainder = 1;
  auto sess_1 = CreateChild(*sess, "sess_1", h1);

  const CatalogView cat = catalog_->View();

  // LIST equality `'us'` -> `{reg_us}`, `IS NULL` -> `{reg_eu}`, `'jp'` ->
  // `{reg_def}`.
  {
    auto p_us = Cmp(BinaryOp::EQ, ColRef(1, 0, TypeId::TEXT), TextLit("us"));
    const BoundExpr* c1[] = {p_us.get()};
    EXPECT_EQ(EvaluatePartitionPruningForPredicates(*reg, 1, c1, cat)
                  .surviving_child_ids,
              std::vector<uint32_t>{reg_us->table_id});

    auto p_null = std::make_unique<BoundNullTestExpr>(
        NullTestOp::IS_NULL, ColRef(1, 0, TypeId::TEXT));
    const BoundExpr* c2[] = {p_null.get()};
    EXPECT_EQ(EvaluatePartitionPruningForPredicates(*reg, 1, c2, cat)
                  .surviving_child_ids,
              std::vector<uint32_t>{reg_eu->table_id});

    auto p_jp = Cmp(BinaryOp::EQ, ColRef(1, 0, TypeId::TEXT), TextLit("jp"));
    const BoundExpr* c3[] = {p_jp.get()};
    EXPECT_EQ(EvaluatePartitionPruningForPredicates(*reg, 1, c3, cat)
                  .surviving_child_ids,
              std::vector<uint32_t>{reg_def->table_id});
  }

  // HASH equality `sid = 42` prunes to exactly 1 partition; inequality `sid > 0`
  // retains both!
  {
    auto p_eq = Cmp(BinaryOp::EQ, ColRef(2, 0, TypeId::INT4), IntLit(42));
    const BoundExpr* c1[] = {p_eq.get()};
    auto info_eq = EvaluatePartitionPruningForPredicates(*sess, 2, c1, cat);
    EXPECT_EQ(info_eq.surviving_child_ids.size(), 1u);

    auto p_gt = Cmp(BinaryOp::GT, ColRef(2, 0, TypeId::INT4), IntLit(0));
    const BoundExpr* c2[] = {p_gt.get()};
    auto info_gt = EvaluatePartitionPruningForPredicates(*sess, 2, c2, cat);
    EXPECT_EQ(info_gt.surviving_child_ids.size(), 2u);
  }

  // Post-pruning `LogicalPropertyDeriver` sums ONLY surviving child stats!
  {
    TableStats s0;
    s0.table_id = sess_0->table_id;
    s0.row_count = 1000;
    TableStats s1;
    s1.table_id = sess_1->table_id;
    s1.row_count = 9000;
    TableStats sp;
    sp.table_id = sess->table_id;
    sp.row_count = 10000;
    ASSERT_TRUE(catalog_->UpdateTableStats(s0).ok());
    ASSERT_TRUE(catalog_->UpdateTableStats(s1).ok());
    ASSERT_TRUE(catalog_->UpdateTableStats(sp).ok());

    auto get = std::make_unique<LogicalGet>(
        sess, std::vector<uint32_t>{0, 1},
        std::vector<ColumnSchema>{{"sid", LogicalType{TypeId::INT4}},
                                  {"val", LogicalType{TypeId::INT4}}},
        2u);
    LogicalPartitionPruningInfo pi;
    pi.static_pruning_applied = true;
    pi.total_partition_count = 2;
    pi.surviving_child_ids = {sess_0->table_id};
    get->partition_pruning = std::move(pi);

    LogicalPropertyDeriver deriver(catalog_->View(), 0);
    const LogicalProperties& props = deriver.Derive(*get);
    EXPECT_DOUBLE_EQ(props.estimated_rows, 1000.0);
  }

  // `PointPlanner::TryBuildPointSelectPlan` routes literal `sid = 42` directly
  // to the unique matching child `PointPlan`, while parameterized `sid = $1`
  // returns `nullptr` so generic cache never pins one child!
  {
    OptimizerContext opt_ctx;
    opt_ctx.catalog = catalog_->View();

    auto make_select = [&](std::unique_ptr<BoundExpr> rhs) {
      auto sel = std::make_unique<BoundSelect>();
      auto bref = std::make_unique<BoundBaseTableRef>(sess, "sess", 10u);
      sel->table = sess;
      sel->from_ref = std::move(bref);
      sel->where_expr =
          Cmp(BinaryOp::EQ, ColRef(10u, 0, TypeId::INT4), std::move(rhs));
      sel->select_list.push_back(
          BoundSelectItem{"val", ColRef(10u, 1, TypeId::INT4)});
      return sel;
    };

    auto sel_const = make_select(IntLit(42));
    auto pt_const = PointPlanner::TryBuildPointSelectPlan(*sel_const, opt_ctx);
    ASSERT_TRUE(pt_const.ok());
    ASSERT_NE(pt_const.value(), nullptr);
    EXPECT_TRUE(pt_const.value()->table->IsPartitionChild());
    EXPECT_EQ(pt_const.value()->table->parent_table_id, sess->table_id);

    auto sel_param = make_select(
        std::make_unique<BoundParamExpr>(1u, LogicalType{TypeId::INT4}));
    auto pt_param = PointPlanner::TryBuildPointSelectPlan(*sel_param, opt_ctx);
    ASSERT_TRUE(pt_param.ok());
    EXPECT_EQ(pt_param.value(), nullptr);
  }
}

TEST_F(PartitionPruningTest,
       PhysicalLoweringDegenerationOrderedRangeAndDeduplicatedRfPushdown) {
  // Parent `events(ts INT4, id INT4, payload TEXT)` with PK `(ts, id)` and 3
  // disjoint RANGE partitions `[0,100)`, `[100,200)`, `[200,300)`.
  auto parent =
      CreateParent("phys_events",
                   {ColumnDef(0, "ts", LogicalType{TypeId::INT4}, false),
                    ColumnDef(1, "id", LogicalType{TypeId::INT4}, false),
                    ColumnDef(2, "payload", LogicalType{TypeId::TEXT}, true)},
                   {"ts", "id"}, PartitionStrategy::RANGE, {0});

  PartitionBoundSpec b1;
  b1.range_lower = {MakeIntBound(0)};
  b1.range_upper = {MakeIntBound(100)};
  auto p1 = CreateChild(*parent, "phys_events_p1", b1);

  PartitionBoundSpec b2;
  b2.range_lower = {MakeIntBound(100)};
  b2.range_upper = {MakeIntBound(200)};
  auto p2 = CreateChild(*parent, "phys_events_p2", b2);

  PartitionBoundSpec b3;
  b3.range_lower = {MakeIntBound(200)};
  b3.range_upper = {MakeIntBound(300)};
  auto p3 = CreateChild(*parent, "phys_events_p3", b3);

  // Give each child 500 rows so `PARTITION_APPEND` exceeds `kMinRfProbeRows`.
  for (const auto& ch : {p1, p2, p3}) {
    TableStats st;
    st.table_id = ch->table_id;
    st.row_count = 500;
    ASSERT_TRUE(catalog_->UpdateTableStats(st).ok());
  }
  TableStats pstats;
  pstats.table_id = parent->table_id;
  pstats.row_count = 1500;
  ASSERT_TRUE(catalog_->UpdateTableStats(pstats).ok());

  OptimizerContext opt_ctx;
  opt_ctx.catalog = catalog_->View();

  auto plan_select =
      [&](const BoundSelect& sel) -> Result<std::unique_ptr<PhysicalPlanNode>> {
    auto log_res = Planner::CreateLogicalPlan(sel);
    if (!log_res.ok()) {
      return log_res.status();
    }
    auto opt = Optimizer::Optimize(std::move(log_res).value(), opt_ctx);
    return Planner::CreatePhysicalPlan(*opt, opt_ctx);
  };

  // 1. 0 surviving children (`ts > 500`) -> empty `PhysicalValuesNode`.
  {
    BoundSelect sel;
    sel.table = parent;
    sel.from_ref = std::make_unique<BoundBaseTableRef>(parent, "e", 1u);
    sel.where_expr =
        Cmp(BinaryOp::GT, ColRef(1u, 0, TypeId::INT4), IntLit(500));
    sel.select_list.push_back(
        BoundSelectItem{"id", ColRef(1u, 1, TypeId::INT4)});
    auto phys_res = plan_select(sel);
    ASSERT_TRUE(phys_res.ok()) << phys_res.status().message();
    const PhysicalPlanNode* leaf = phys_res.value().get();
    while (leaf != nullptr && leaf->kind == PhysicalPlanKind::PROJECTION &&
           !leaf->children.empty()) {
      leaf = leaf->children[0].get();
    }
    ASSERT_NE(leaf, nullptr);
    EXPECT_EQ(leaf->kind, PhysicalPlanKind::VALUES);
  }

  // 2. 1 surviving child (`ts = 150`) -> direct child scan, NO `PARTITION_APPEND`.
  {
    BoundSelect sel;
    sel.table = parent;
    sel.from_ref = std::make_unique<BoundBaseTableRef>(parent, "e", 2u);
    sel.where_expr =
        Cmp(BinaryOp::EQ, ColRef(2u, 0, TypeId::INT4), IntLit(150));
    sel.select_list.push_back(
        BoundSelectItem{"id", ColRef(2u, 1, TypeId::INT4)});
    auto phys_res = plan_select(sel);
    ASSERT_TRUE(phys_res.ok()) << phys_res.status().message();
    bool saw_append = false;
    bool saw_p2 = false;
    std::function<void(const PhysicalPlanNode*)> walk =
        [&](const PhysicalPlanNode* n) {
          if (n == nullptr) {
            return;
          }
          if (n->kind == PhysicalPlanKind::PARTITION_APPEND) {
            saw_append = true;
          }
          if (n->kind == PhysicalPlanKind::SEQ_SCAN &&
              static_cast<const PhysicalSeqScanNode&>(*n).table->table_id ==
                  p2->table_id) {
            saw_p2 = true;
          }
          if (n->kind == PhysicalPlanKind::INDEX_SCAN &&
              static_cast<const PhysicalIndexScanNode&>(*n).table->table_id ==
                  p2->table_id) {
            saw_p2 = true;
          }
          for (const auto& ch : n->children) {
            walk(ch.get());
          }
        };
    walk(phys_res.value().get());
    EXPECT_FALSE(saw_append);
    EXPECT_TRUE(saw_p2);
  }

  // 3. K >= 2 children with `$1` dynamic predicate + `ORDER BY ts ASC LIMIT 10`
  //    -> ordered `PhysicalPartitionAppendNode` with `preserve_order = true`,
  //    `dynamic_prune_clauses.size() == 1`, `row_limit_hint == 10`, and ZERO
  //    `PhysicalSortNode` / `PhysicalTopNNode`!
  {
    BoundSelect sel;
    sel.table = parent;
    sel.from_ref = std::make_unique<BoundBaseTableRef>(parent, "e", 3u);
    sel.where_expr =
        Cmp(BinaryOp::GTE, ColRef(3u, 0, TypeId::INT4),
            std::make_unique<BoundParamExpr>(1u, LogicalType{TypeId::INT4}));
    sel.select_list.push_back(
        BoundSelectItem{"ts", ColRef(3u, 0, TypeId::INT4)});
    sel.select_list.push_back(
        BoundSelectItem{"id", ColRef(3u, 1, TypeId::INT4)});
    sel.order_by.push_back(BoundOrderByItem{ColRef(3u, 0, TypeId::INT4),
                                            /*is_desc=*/false,
                                            /*nulls_first=*/false});
    sel.limit = std::make_unique<BoundConstantExpr>(Value::MakeInt8(10));

    auto phys_res = plan_select(sel);
    ASSERT_TRUE(phys_res.ok()) << phys_res.status().message();

    const PhysicalPartitionAppendNode* append_node = nullptr;
    bool saw_sort_or_topn = false;
    std::function<void(const PhysicalPlanNode*)> walk =
        [&](const PhysicalPlanNode* n) {
          if (n == nullptr) {
            return;
          }
          if (n->kind == PhysicalPlanKind::SORT ||
              n->kind == PhysicalPlanKind::TOP_N) {
            saw_sort_or_topn = true;
          }
          if (n->kind == PhysicalPlanKind::PARTITION_APPEND) {
            append_node = static_cast<const PhysicalPartitionAppendNode*>(n);
          }
          for (const auto& ch : n->children) {
            walk(ch.get());
          }
        };
    walk(phys_res.value().get());
    EXPECT_FALSE(saw_sort_or_topn);
    ASSERT_NE(append_node, nullptr);
    EXPECT_EQ(append_node->children.size(), 3u);
    EXPECT_EQ(
        append_node->child_table_ids,
        (std::vector<uint32_t>{p1->table_id, p2->table_id, p3->table_id}));
    EXPECT_TRUE(append_node->preserve_order);
    EXPECT_EQ(append_node->dynamic_prune_clauses.size(), 1u);
    EXPECT_EQ(append_node->row_limit_hint, 10u);
  }

  // 4. `HashJoin` over 3-child `PhysicalPartitionAppendNode` on composite keys
  //    `(ts, id)` -> `append->rf_probes` gets the `ts` key RF, and `hj.rf_builds`
  //    emits EXACTLY ONE composite RF shared across all 3 child scans!
  {
    CreateTableRequest dreq;
    dreq.table_name = "small_dim";
    dreq.columns = {ColumnDef(0, "ts", LogicalType{TypeId::INT4}, false),
                    ColumnDef(1, "id", LogicalType{TypeId::INT4}, false)};
    dreq.pk_column_names = {"ts", "id"};
    auto dtxn = txn_mgr_->Begin(IsolationLevel::READ_COMMITTED);
    ASSERT_TRUE(catalog_->CreateTableInTxn(dreq, dtxn.get()).ok());
    ASSERT_TRUE(txn_mgr_->Commit(dtxn.get(), catalog_.get()).ok());
    auto dim = catalog_->GetTable("public", "small_dim").value();
    TableStats dstats;
    dstats.table_id = dim->table_id;
    dstats.row_count = 10;
    ASSERT_TRUE(catalog_->UpdateTableStats(dstats).ok());

    BoundSelect sel;
    auto join_ref = std::make_unique<BoundJoinRef>(
        ast::JoinType::INNER,
        std::make_unique<BoundBaseTableRef>(dim, "d", 10u),
        std::make_unique<BoundBaseTableRef>(parent, "e", 11u),
        And(Cmp(BinaryOp::EQ, ColRef(10u, 0, TypeId::INT4),
                ColRef(11u, 0, TypeId::INT4)),
            Cmp(BinaryOp::EQ, ColRef(10u, 1, TypeId::INT4),
                ColRef(11u, 1, TypeId::INT4))));
    sel.from_ref = std::move(join_ref);
    sel.select_list.push_back(
        BoundSelectItem{"payload", ColRef(11u, 2, TypeId::TEXT)});

    auto phys_res = plan_select(sel);
    ASSERT_TRUE(phys_res.ok()) << phys_res.status().message();

    const PhysicalHashJoinNode* hj = nullptr;
    const PhysicalPartitionAppendNode* append_node = nullptr;
    std::function<void(const PhysicalPlanNode*)> walk =
        [&](const PhysicalPlanNode* n) {
          if (n == nullptr) {
            return;
          }
          if (n->kind == PhysicalPlanKind::HASH_JOIN) {
            hj = static_cast<const PhysicalHashJoinNode*>(n);
          }
          if (n->kind == PhysicalPlanKind::PARTITION_APPEND) {
            append_node = static_cast<const PhysicalPartitionAppendNode*>(n);
          }
          for (const auto& ch : n->children) {
            walk(ch.get());
          }
        };
    walk(phys_res.value().get());
    ASSERT_NE(hj, nullptr);
    ASSERT_NE(append_node, nullptr);

    // `append->rf_probes` should carry ONLY the single-column partition key `ts`
    // (ordinal 0), while `hj->rf_builds` must contain AT MOST ONE composite RF!
    EXPECT_EQ(append_node->rf_probes.size(), 1u);
    EXPECT_EQ(append_node->rf_probe_part_key_ordinals,
              std::vector<uint32_t>{0u});
    size_t composite_builds = 0;
    for (const auto& rb : hj->rf_builds) {
      if (rb.IsComposite()) {
        ++composite_builds;
      }
    }
    EXPECT_EQ(composite_builds, 1u);
  }

  // 5. Partitioned `DELETE` emits `kPartitionTableIdColIdx` and resolves
  //    `PhysicalDeleteNode::partition_id_col_slot` cleanly.
  {
    BoundDelete del;
    del.table = parent;
    del.table_index = 20u;
    del.where_expr =
        Cmp(BinaryOp::GTE, ColRef(20u, 0, TypeId::INT4), IntLit(50));
    auto log_res = Planner::CreateLogicalPlan(del);
    ASSERT_TRUE(log_res.ok()) << log_res.status().message();
    auto opt = Optimizer::Optimize(std::move(log_res).value(), opt_ctx);
    auto phys_res = Planner::CreatePhysicalPlan(*opt, opt_ctx);
    ASSERT_TRUE(phys_res.ok()) << phys_res.status().message();
    ASSERT_EQ(phys_res.value()->kind, PhysicalPlanKind::DELETE);
    const auto& pdel =
        static_cast<const PhysicalDeleteNode&>(*phys_res.value());
    EXPECT_EQ(pdel.partition_id_col_slot, 3u);
  }
}

}  // namespace
}  // namespace rocksql
