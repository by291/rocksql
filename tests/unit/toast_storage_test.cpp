// =============================================================================
// tests/unit/toast_storage_test.cpp — Stage 5 TOAST & cf_blob Storage Unit Tests
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#include <rocksdb/comparator.h>
#include <rocksdb/db.h>
#include <rocksdb/options.h>

#include "common/base/binary_codec.hpp"
#include "common/types/value.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"
#include "storage/row_codec.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_ddl_journal.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

class TempDir {
 public:
  explicit TempDir(std::string_view prefix) {
    static std::atomic<uint64_t> seq{0};
    path_ = fs::temp_directory_path() /
            (std::string(prefix) + "_" +
             std::to_string(seq.fetch_add(1, std::memory_order_relaxed)) + "_" +
             std::to_string(std::random_device{}()));
    fs::create_directories(path_);
  }

  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }

  [[nodiscard]] const std::string& str() const { return path_str_; }
  [[nodiscard]] const fs::path& path() const { return path_; }

 private:
  fs::path path_;
  std::string path_str_{path_.string()};
};

std::string MakeTempDirPath(std::string_view prefix) {
  static std::atomic<uint64_t> seq{0};
  const fs::path p =
      fs::temp_directory_path() /
      (std::string(prefix) + "_" +
       std::to_string(seq.fetch_add(1, std::memory_order_relaxed)) + "_" +
       std::to_string(std::random_device{}()));
  fs::create_directories(p);
  return p.string();
}

struct ScopedDir {
  std::string dir;
  explicit ScopedDir(std::string_view prefix) : dir(MakeTempDirPath(prefix)) {}
  ~ScopedDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

std::string MakeIncompressibleBytes(size_t len, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::string out(len, '\0');
  for (size_t i = 0; i < len; ++i) {
    out[i] = static_cast<char>(rng() & 0xFFu);
  }
  return out;
}

std::string MakeCompressibleText(size_t len) {
  static constexpr std::string_view kPattern =
      "{\"event\":\"order_created\",\"region\":\"us-east-1\",\"payload\":\"";
  std::string out;
  out.reserve(len);
  while (out.size() < len) {
    const size_t take = std::min(kPattern.size(), len - out.size());
    out.append(kPattern.data(), take);
  }
  return out;
}

size_t CountBlobFiles(const std::string& data_dir) {
  size_t count = 0;
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator(data_dir, ec)) {
    if (entry.path().extension() == ".blob") {
      ++count;
    }
  }
  return count;
}

// =============================================================================
// 1. KeyCodec `cf_blob` Key Format & Prefix Ordering
// =============================================================================

TEST(ToastStorageTest, KeyCodecBlobKeysAndPrefixes) {
  const std::string tbl_pref = KeyCodec::EncodeBlobTablePrefix(42);
  const std::string col_pref = KeyCodec::EncodeBlobColumnPrefix(42, 7);
  const std::string k1 = KeyCodec::EncodeBlobKey(42, 7, 100);
  const std::string k2 = KeyCodec::EncodeBlobKey(42, 7, 101);
  const std::string k_other_col = KeyCodec::EncodeBlobKey(42, 8, 1);
  const std::string k_other_tbl = KeyCodec::EncodeBlobKey(43, 1, 1);

  EXPECT_EQ(tbl_pref.size(), KeyCodec::kBlobTablePrefixBytes);
  EXPECT_EQ(col_pref.size(), KeyCodec::kBlobColumnPrefixBytes);
  EXPECT_EQ(k1.size(), KeyCodec::kBlobKeyBytes);

  EXPECT_TRUE(KeyCodec::IsBlobKey(tbl_pref));
  EXPECT_TRUE(KeyCodec::IsBlobKey(col_pref));
  EXPECT_TRUE(KeyCodec::IsBlobKey(k1));
  EXPECT_FALSE(KeyCodec::IsBlobKey(KeyCodec::EncodeTablePrefix(42)));
  EXPECT_FALSE(KeyCodec::IsBlobKey(KeyCodec::EncodeIndexPrefix(42, 1)));
  EXPECT_FALSE(KeyCodec::IsBlobKey(KeyCodec::EncodeMetaTableKey(42)));
  EXPECT_FALSE(KeyCodec::IsBlobKey(""));

  // Lexicographical containment and monotonic ordering.
  EXPECT_TRUE(k1.starts_with(col_pref));
  EXPECT_TRUE(col_pref.starts_with(tbl_pref));
  EXPECT_LT(k1, k2);
  EXPECT_LT(k2, KeyCodec::PrefixUpperBound(col_pref));
  EXPECT_GE(k_other_col, KeyCodec::PrefixUpperBound(col_pref));
  EXPECT_LT(k_other_col, KeyCodec::PrefixUpperBound(tbl_pref));
  EXPECT_GE(k_other_tbl, KeyCodec::PrefixUpperBound(tbl_pref));
}

// =============================================================================
// 2. ExternalToastPointer & ToastCodec Compression / Decision Policy
// =============================================================================

TEST(ToastStorageTest, ExternalToastPointerWireRoundTripAndValidation) {
  ExternalToastPointer ptr;
  ptr.codec = ToastCompression::ZSTD;
  ptr.raw_size = 65536;
  ptr.stored_size = 4096;
  ptr.storage_id = 123;
  ptr.col_id = 9;
  ptr.blob_id = 0x0102030405060708ULL;

  const std::string wire = ptr.Encode();
  ASSERT_EQ(wire.size(), ExternalToastPointer::kEncodedBytes);

  auto decoded = ExternalToastPointer::Decode(wire);
  ASSERT_TRUE(decoded.ok()) << decoded.status().message();
  EXPECT_EQ(decoded.value(), ptr);
  EXPECT_EQ(decoded.value().BlobKey(),
            KeyCodec::EncodeBlobKey(123, 9, 0x0102030405060708ULL));

  // Reject wrong length, bad tag, bad codec, non-zero reserved, and raw!=stored.
  EXPECT_FALSE(ExternalToastPointer::Decode(wire.substr(0, 27)).ok());
  std::string bad_tag = wire;
  bad_tag[0] = static_cast<char>(ToastCellTag::INLINE_COMPRESSED);
  EXPECT_FALSE(ExternalToastPointer::Decode(bad_tag).ok());

  std::string bad_codec = wire;
  bad_codec[1] = 99;
  EXPECT_FALSE(ExternalToastPointer::Decode(bad_codec).ok());

  std::string bad_reserved = wire;
  bad_reserved[2] = 1;
  EXPECT_FALSE(ExternalToastPointer::Decode(bad_reserved).ok());

  std::string bad_uncomp = wire;
  bad_uncomp[1] = static_cast<char>(ToastCompression::NONE);
  EXPECT_FALSE(ExternalToastPointer::Decode(bad_uncomp).ok());
}

TEST(ToastStorageTest, ToastCodecDecisionTreeAndCompressionRoundTrip) {
  uint64_t next_id = 10;
  auto alloc = [&]() -> Result<uint64_t> { return next_id++; };

  ToastStorageOptions opts;
  opts.toast_threshold = 4096;
  opts.inline_compress_min = 1024;
  opts.compression = ToastCompression::LZ4;

  // 1. Small value (< 1024) -> inline raw, 0 blob IDs allocated.
  {
    const std::string small_val(512, 'a');
    auto res = ToastCodec::EncodeCell(small_val, 1, 2, opts, alloc);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_FALSE(res.value().is_toasted);
    EXPECT_EQ(res.value().cell_bytes, small_val);
    EXPECT_FALSE(res.value().external_blob.has_value());
    EXPECT_EQ(next_id, 10u);
  }

  // 2. Medium compressible value (2048 bytes) -> INLINE_COMPRESSED (LZ4).
  {
    const std::string med = MakeCompressibleText(2048);
    auto res = ToastCodec::EncodeCell(med, 1, 2, opts, alloc);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(res.value().is_toasted);
    EXPECT_FALSE(res.value().external_blob.has_value());
    EXPECT_EQ(static_cast<uint8_t>(res.value().cell_bytes[0]),
              static_cast<uint8_t>(ToastCellTag::INLINE_COMPRESSED));
    EXPECT_LT(res.value().cell_bytes.size(), med.size());

    // Inline compressed resolves cleanly even with nullptr ToastResolver.
    auto dec = ToastCodec::ResolveCellBytes(res.value().cell_bytes, nullptr);
    ASSERT_TRUE(dec.ok()) << dec.status().message();
    EXPECT_EQ(dec.value(), med);
  }

  // 3. Medium incompressible value (2048 random bytes) -> stays inline raw.
  {
    const std::string rand_med = MakeIncompressibleBytes(2048, 101);
    auto res = ToastCodec::EncodeCell(rand_med, 1, 2, opts, alloc);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_FALSE(res.value().is_toasted);
    EXPECT_EQ(res.value().cell_bytes, rand_med);
    EXPECT_FALSE(res.value().external_blob.has_value());
  }

  // 4. Large highly-compressible value (8192 bytes) that compresses below 4096
  //    stays INLINE_COMPRESSED instead of spilling to cf_blob.
  {
    const std::string comp_large = MakeCompressibleText(8192);
    auto res = ToastCodec::EncodeCell(comp_large, 1, 2, opts, alloc);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(res.value().is_toasted);
    EXPECT_FALSE(res.value().external_blob.has_value());
    EXPECT_EQ(static_cast<uint8_t>(res.value().cell_bytes[0]),
              static_cast<uint8_t>(ToastCellTag::INLINE_COMPRESSED));
    auto dec = ToastCodec::ResolveCellBytes(res.value().cell_bytes, nullptr);
    ASSERT_TRUE(dec.ok()) << dec.status().message();
    EXPECT_EQ(dec.value(), comp_large);
  }

  // 5. Large incompressible value (16 KiB random) -> EXTERNAL_POINTER (NONE).
  {
    const std::string rand_large = MakeIncompressibleBytes(16384, 202);
    auto res = ToastCodec::EncodeCell(rand_large, 7, 3, opts, alloc);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(res.value().is_toasted);
    ASSERT_TRUE(res.value().external_blob.has_value());
    EXPECT_EQ(res.value().cell_bytes.size(),
              ExternalToastPointer::kEncodedBytes);

    auto ptr_res = ExternalToastPointer::Decode(res.value().cell_bytes);
    ASSERT_TRUE(ptr_res.ok());
    EXPECT_EQ(ptr_res.value().codec, ToastCompression::NONE);
    EXPECT_EQ(ptr_res.value().raw_size, 16384u);
    EXPECT_EQ(ptr_res.value().stored_size, 16384u);
    EXPECT_EQ(ptr_res.value().storage_id, 7u);
    EXPECT_EQ(ptr_res.value().col_id, 3u);
    EXPECT_EQ(ptr_res.value().blob_id, 10u);
    EXPECT_EQ(res.value().external_blob->first, ptr_res.value().BlobKey());
    EXPECT_EQ(res.value().external_blob->second, rand_large);

    // Validating length mismatch on ResolveExternalBlob fails cleanly.
    EXPECT_FALSE(ToastCodec::ResolveExternalBlob(ptr_res.value(), "short").ok());
    auto ok_dec = ToastCodec::ResolveExternalBlob(
        ptr_res.value(), res.value().external_blob->second);
    ASSERT_TRUE(ok_dec.ok());
    EXPECT_EQ(ok_dec.value(), rand_large);
  }

  // 6. Large semi-compressible value with ZSTD whose compressed output is still
  //    >= toast_threshold -> EXTERNAL_POINTER (ZSTD).
  {
    ToastStorageOptions zstd_opts = opts;
    zstd_opts.compression = ToastCompression::ZSTD;
    zstd_opts.toast_threshold = 4096;

    // 12 KiB random + 12 KiB zeros => ~12 KiB compressed (>= 4096, saves ~50%).
    std::string semi = MakeIncompressibleBytes(12288, 303);
    semi.append(12288, 'Z');

    auto res = ToastCodec::EncodeCell(semi, 7, 4, zstd_opts, alloc);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(res.value().is_toasted);
    ASSERT_TRUE(res.value().external_blob.has_value());

    auto ptr_res = ExternalToastPointer::Decode(res.value().cell_bytes);
    ASSERT_TRUE(ptr_res.ok());
    EXPECT_EQ(ptr_res.value().codec, ToastCompression::ZSTD);
    EXPECT_EQ(ptr_res.value().raw_size, semi.size());
    EXPECT_LT(ptr_res.value().stored_size, semi.size());
    EXPECT_EQ(ptr_res.value().stored_size,
              res.value().external_blob->second.size());

    auto dec = ToastCodec::ResolveExternalBlob(
        ptr_res.value(), res.value().external_blob->second);
    ASSERT_TRUE(dec.ok()) << dec.status().message();
    EXPECT_EQ(dec.value(), semi);
  }

  // 7. `toast_threshold == 0` disables externalization completely.
  {
    ToastStorageOptions no_ext = opts;
    no_ext.toast_threshold = 0;
    const std::string rand_large = MakeIncompressibleBytes(16384, 404);
    auto res = ToastCodec::EncodeCell(rand_large, 7, 5, no_ext, alloc);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_FALSE(res.value().is_toasted);
    EXPECT_FALSE(res.value().external_blob.has_value());
    EXPECT_EQ(res.value().cell_bytes, rand_large);
  }
}

// =============================================================================
// 3. RowCodec v2 Auto-Compact, Toast Bitmap, Evolution & Pointer Passthrough
// =============================================================================

TEST(ToastStorageTest, RowCodecToastBitmapAutoCompactAndEvolution) {
  const std::vector<LogicalType> schema = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::TEXT},
      LogicalType{TypeId::TEXT},
  };

  // Pre-reserving toast_bitmap when zero cells are toasted compacts to exact v2.
  const std::vector<Value> small_vals = {
      Value::MakeInt4(7),
      Value::MakeText("hello"),
      Value::Null(TypeId::TEXT),
  };
  const std::string expected_v2 = RowCodec::EncodeLiveRow(3, small_vals);
  std::string built;
  RowCodec::LiveRowBuilder builder;
  builder.Begin(3, 3, &built, /*reserve_toast_meta=*/true);
  builder.AppendInt4(7);
  builder.AppendRawBytes("hello");
  builder.AppendNull();
  builder.Finish();

  EXPECT_FALSE(RowCodec::HasToastMeta(built));
  EXPECT_EQ(built, expected_v2);

  // Build a row with column 1 toasted (EXTERNAL_POINTER) and column 2 inline.
  ExternalToastPointer ptr;
  ptr.codec = ToastCompression::LZ4;
  ptr.raw_size = 10000;
  ptr.stored_size = 5000;
  ptr.storage_id = 11;
  ptr.col_id = 2;
  ptr.blob_id = 999;

  std::string toasted_row;
  builder.Begin(5, 3, &toasted_row, /*reserve_toast_meta=*/true);
  builder.AppendInt4(42);
  builder.AppendToastedCell(ptr.Encode());
  builder.AppendRawBytes("plain");
  builder.Finish();

  EXPECT_TRUE(RowCodec::HasToastMeta(toasted_row));
  auto ver_res = RowCodec::ReadSchemaVersion(toasted_row);
  ASSERT_TRUE(ver_res.ok());
  EXPECT_EQ(ver_res.value(), 5u);

  // Legacy 4-arg visitor must fail loudly if projecting a toasted column, while
  // succeeding if only non-toasted columns are projected!
  const uint32_t non_toast_proj[] = {0, 2};
  EXPECT_TRUE(RowCodec::DecodeRow(toasted_row, schema, non_toast_proj).ok());

  const uint32_t all_proj[] = {0, 1, 2};
  EXPECT_FALSE(RowCodec::DecodeRow(toasted_row, schema, all_proj).ok());

  // Extended visitor sees exact `is_toasted` flags.
  std::vector<bool> toasted_flags;
  ASSERT_TRUE(RowCodec::ForEachProjectedCellEx(
                  toasted_row, schema, all_proj,
                  [&](size_t /*out_c*/, const LogicalType& /*t*/, bool /*null*/,
                      std::string_view /*cell*/, bool is_toasted) -> Status {
                    toasted_flags.push_back(is_toasted);
                    return Status::Ok();
                  })
                  .ok());
  EXPECT_EQ(toasted_flags, (std::vector<bool>{false, true, false}));

  // `ExtractExternalToastPointers` recovers the pointer without catalog schema.
  std::vector<ExternalToastPointer> extracted;
  ASSERT_TRUE(
      ToastCodec::ExtractExternalToastPointers(toasted_row, &extracted).ok());
  ASSERT_EQ(extracted.size(), 1u);
  EXPECT_EQ(extracted[0], ptr);

  // Schema evolution (v5 -> v6 with added column 3 defaulting to "def") preserves
  // toast flags and handles `kAbsentSlot` via `ReadRawCellWithEvolution`.
  const std::vector<LogicalType> evolved_schema = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::TEXT},
      LogicalType{TypeId::TEXT},
      LogicalType{TypeId::TEXT},
  };
  RowVersionLayout v5_layout;
  v5_layout.schema_version = 5;
  v5_layout.physical_col_count = 3;
  v5_layout.logical_to_physical = {
      {0, LogicalType{TypeId::INT4}, Value::Null(TypeId::INT4)},
      {1, LogicalType{TypeId::TEXT}, Value::Null(TypeId::TEXT)},
      {2, LogicalType{TypeId::TEXT}, Value::Null(TypeId::TEXT)},
      {EvolvedColumnBinding::kAbsentSlot, LogicalType{TypeId::TEXT},
       Value::MakeText("def")},
  };
  auto lookup = [&](uint16_t v) -> const RowVersionLayout* {
    return (v == 5) ? &v5_layout : nullptr;
  };

  auto raw_col1 = RowCodec::ReadRawCellWithEvolution(
      toasted_row, 6, evolved_schema, lookup, 1);
  ASSERT_TRUE(raw_col1.ok());
  EXPECT_FALSE(raw_col1.value().is_absent);
  EXPECT_FALSE(raw_col1.value().is_null);
  EXPECT_TRUE(raw_col1.value().is_toasted);
  EXPECT_EQ(raw_col1.value().cell_bytes, ptr.Encode());

  auto raw_col3 = RowCodec::ReadRawCellWithEvolution(
      toasted_row, 6, evolved_schema, lookup, 3);
  ASSERT_TRUE(raw_col3.ok());
  EXPECT_TRUE(raw_col3.value().is_absent);

  // `EncodeRowWithToast` with `PreservedToastCell` preserves column 1 verbatim
  // with zero `StorageAccess*` calls.
  const uint32_t col_ids[] = {1, 2, 3, 4};
  const std::vector<Value> new_vals = {
      Value::MakeInt4(99),
      Value::Null(TypeId::TEXT),  // ignored because preserved[1].use_raw = true
      Value::MakeText("updated"),
      Value::MakeText("def"),
  };
  const std::vector<PreservedToastCell> preserved = {
      {},
      PreservedToastCell{/*use_raw=*/true, /*is_null=*/false,
                         /*is_toasted=*/true, raw_col1.value().cell_bytes},
      {},
      {},
  };
  auto reencoded = ToastCodec::EncodeRowWithToast(
      6, 11, col_ids, new_vals, ToastStorageOptions{}, /*storage=*/nullptr,
      preserved);
  ASSERT_TRUE(reencoded.ok()) << reencoded.status().message();
  EXPECT_TRUE(reencoded.value().new_blobs.empty());
  EXPECT_TRUE(RowCodec::HasToastMeta(reencoded.value().encoded_row));

  std::vector<ExternalToastPointer> reextracted;
  ASSERT_TRUE(ToastCodec::ExtractExternalToastPointers(
                  reencoded.value().encoded_row, &reextracted)
                  .ok());
  ASSERT_EQ(reextracted.size(), 1u);
  EXPECT_EQ(reextracted[0], ptr);
}

// =============================================================================
// 4. RocksEngine `cf_blob` UDT, AppendFrom, BlobId Lease, Pre-Stage-5 & GC
// =============================================================================

TEST(ToastStorageTest, RocksEngineCfBlobUdtMultiGetAndAppendFrom) {
  ScopedDir tmp("rocksql_toast_cfblob");
  RocksEngineOptions opts;
  opts.sync_wal = false;
  auto engine_res = RocksEngine::Open(tmp.dir, opts);
  ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
  auto engine = std::move(engine_res).value();

  ASSERT_NE(RocksEngineTestAccess::CfBlob(engine.get()), nullptr);

  const std::string k1 = KeyCodec::EncodeBlobKey(1, 2, 10);
  const std::string k2 = KeyCodec::EncodeBlobKey(1, 2, 20);
  const std::string k3 = KeyCodec::EncodeBlobKey(1, 3, 30);
  const std::string payload1 = MakeIncompressibleBytes(8192, 1);
  const std::string payload2 = MakeIncompressibleBytes(8192, 2);
  const std::string payload3 = MakeIncompressibleBytes(8192, 3);

  // Verify `StorageWriteBatch::AppendFrom` preserves UDT timestamps on cf_blob.
  StorageWriteBatch src_batch = engine->NewWriteBatch();
  src_batch.PutUdt(k1, 100, payload1);
  src_batch.PutUdt(k2, 100, payload2);

  StorageWriteBatch dst_batch = engine->NewWriteBatch();
  dst_batch.PutUdt(k3, 100, payload3);
  ASSERT_TRUE(dst_batch.AppendFrom(src_batch).ok());
  ASSERT_TRUE(engine->WriteBatch(&dst_batch, /*sync_wal=*/false).ok());

  // Delete k2 at ts=200.
  StorageWriteBatch del_batch = engine->NewWriteBatch();
  del_batch.DeleteUdt(k2, 200);
  ASSERT_TRUE(engine->WriteBatch(&del_batch, /*sync_wal=*/false).ok());

  // Snapshot at ts=150 sees all three blobs.
  auto g1 = engine->GetBlobAtTimestamp(k1, 150);
  ASSERT_TRUE(g1.ok());
  ASSERT_TRUE(g1.value().has_value());
  EXPECT_EQ(*g1.value(), payload1);

  auto g2_old = engine->GetBlobAtTimestamp(k2, 150);
  ASSERT_TRUE(g2_old.ok());
  ASSERT_TRUE(g2_old.value().has_value());
  EXPECT_EQ(*g2_old.value(), payload2);

  // While `safe_gc_ts == 150 < 200`, MVCC-deferred GC keeps `k2` intact for
  // older snapshots; advancing `safe_gc_ts` to 200 physically deletes `k2`.
  EXPECT_FALSE(engine->HasReclaimableRetiredBlobs(150));
  auto r_none = engine->ReclaimRetiredBlobs(150);
  ASSERT_TRUE(r_none.ok());
  EXPECT_EQ(r_none.value(), 0u);
  auto g2_still = engine->GetBlobAtTimestamp(k2, 150);
  ASSERT_TRUE(g2_still.ok());
  ASSERT_TRUE(g2_still.value().has_value());
  EXPECT_EQ(*g2_still.value(), payload2);

  EXPECT_TRUE(engine->HasReclaimableRetiredBlobs(200));
  auto r_one = engine->ReclaimRetiredBlobs(200);
  ASSERT_TRUE(r_one.ok());
  EXPECT_EQ(r_one.value(), 1u);

  // After MVCC reclamation at ts=200, k2 is physically gone while k1 and k3
  // remain visible. Verify unsorted + duplicate MultiGet preserves 1:1 order.
  const std::vector<std::string_view> query_keys = {k3, k1, k2, k1};
  auto mg_res = engine->MultiGetBlobsAtTimestamp(query_keys, 250);
  ASSERT_TRUE(mg_res.ok()) << mg_res.status().message();
  ASSERT_EQ(mg_res.value().size(), 4u);
  ASSERT_TRUE(mg_res.value()[0].has_value());
  EXPECT_EQ(*mg_res.value()[0], payload3);
  ASSERT_TRUE(mg_res.value()[1].has_value());
  EXPECT_EQ(*mg_res.value()[1], payload1);
  EXPECT_FALSE(mg_res.value()[2].has_value());
  ASSERT_TRUE(mg_res.value()[3].has_value());
  EXPECT_EQ(*mg_res.value()[3], payload1);

  // `SnapshotToastResolver` delegates cleanly.
  SnapshotToastResolver resolver(engine.get(), 250);
  auto snap_g1 = resolver.GetBlob(k1);
  ASSERT_TRUE(snap_g1.ok());
  ASSERT_TRUE(snap_g1.value().has_value());
  EXPECT_EQ(*snap_g1.value(), payload1);
}

TEST(ToastStorageTest, AllocateBlobIdConcurrentAndCrashRestartMonotonic) {
  ScopedDir tmp("rocksql_toast_lease");
  RocksEngineOptions opts;
  opts.sync_wal = false;

  uint64_t max_before_restart = 0;
  {
    auto engine_res = RocksEngine::Open(tmp.dir, opts);
    ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
    auto engine = std::move(engine_res).value();

    // 4 threads x 20,000 IDs = 80,000 IDs (> 65,536 stride, exercising slow
    // lease refill concurrently with fast-path CAS!).
    constexpr size_t kThreads = 4;
    constexpr size_t kPerThread = 20000;
    std::vector<std::vector<uint64_t>> thread_ids(kThreads);
    std::vector<std::thread> workers;
    workers.reserve(kThreads);

    for (size_t t = 0; t < kThreads; ++t) {
      workers.emplace_back([&, t]() {
        thread_ids[t].reserve(kPerThread);
        for (size_t i = 0; i < kPerThread; ++i) {
          auto id_res = engine->AllocateBlobId();
          ASSERT_TRUE(id_res.ok()) << id_res.status().message();
          thread_ids[t].push_back(id_res.value());
        }
      });
    }
    for (auto& w : workers) {
      w.join();
    }

    std::unordered_set<uint64_t> unique_ids;
    unique_ids.reserve(kThreads * kPerThread);
    for (const auto& ids : thread_ids) {
      for (uint64_t id : ids) {
        EXPECT_TRUE(unique_ids.insert(id).second)
            << "Duplicate blob_id allocated: " << id;
        max_before_restart = std::max(max_before_restart, id);
      }
    }
    EXPECT_EQ(unique_ids.size(), kThreads * kPerThread);
  }

  // Reopen simulating crash recovery: new IDs MUST be strictly greater than
  // every pre-restart ID (jumping to the persisted lease ceiling).
  {
    auto engine_res = RocksEngine::Open(tmp.dir, opts);
    ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
    auto engine = std::move(engine_res).value();

    auto id_res = engine->AllocateBlobId();
    ASSERT_TRUE(id_res.ok());
    EXPECT_GT(id_res.value(), max_before_restart);
  }
}

TEST(ToastStorageTest, PreStage5DatabaseAutoCreatesCfBlobAndHarmonizesTsLow) {
  ScopedDir tmp("rocksql_toast_prestage5");

  // Create a pre-Stage-5 DB containing ONLY default, cf_meta, cf_data,
  // cf_index, cf_sys and advance `full_history_ts_low` to 500 on the 3 old UDT
  // CFs before closing.
  {
    rocksdb::DBOptions db_opts;
    db_opts.create_if_missing = true;
    db_opts.create_missing_column_families = true;

    rocksdb::ColumnFamilyOptions udt_opts;
    udt_opts.comparator = rocksdb::BytewiseComparatorWithU64Ts();
    udt_opts.persist_user_defined_timestamps = true;

    rocksdb::ColumnFamilyOptions plain_opts;
    const std::vector<rocksdb::ColumnFamilyDescriptor> old_cfs = {
        {rocksdb::kDefaultColumnFamilyName, plain_opts},
        {RocksEngine::kCfMetaName, udt_opts},
        {RocksEngine::kCfDataName, udt_opts},
        {RocksEngine::kCfIndexName, udt_opts},
        {RocksEngine::kCfSysName, plain_opts},
    };

    std::vector<rocksdb::ColumnFamilyHandle*> handles;
    std::unique_ptr<rocksdb::DB> db;
    ASSERT_TRUE(
        rocksdb::DB::Open(db_opts, tmp.dir, old_cfs, &handles, &db).ok());

    std::string ts_buf;
    rocksdb::EncodeU64Ts(500u, &ts_buf);
    ASSERT_TRUE(db->IncreaseFullHistoryTsLow(handles[1], ts_buf).ok());
    ASSERT_TRUE(db->IncreaseFullHistoryTsLow(handles[2], ts_buf).ok());
    ASSERT_TRUE(db->IncreaseFullHistoryTsLow(handles[3], ts_buf).ok());

    for (auto* h : handles) {
      db->DestroyColumnFamilyHandle(h);
    }
    ASSERT_TRUE(db->Close().ok());
  }

  // Reopen with Stage 5 `RocksEngine::Open` -> auto-creates non-UDT `cf_blob`
  // while preserving `full_history_ts_low == 500` across the 3 UDT CFs.
  RocksEngineOptions opts;
  opts.sync_wal = false;
  auto engine_res = RocksEngine::Open(tmp.dir, opts);
  ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
  auto engine = std::move(engine_res).value();

  EXPECT_EQ(engine->FullHistoryTsLow(), 500u);
  ASSERT_NE(RocksEngineTestAccess::CfBlob(engine.get()), nullptr);

  // Verify the newly auto-created `cf_blob` accepts reads & writes immediately.
  const std::string bk = KeyCodec::EncodeBlobKey(1, 2, 1);
  const std::string payload = MakeIncompressibleBytes(8192, 42);
  StorageWriteBatch wb = engine->NewWriteBatch();
  wb.PutUdt(bk, 501, payload);
  ASSERT_TRUE(engine->WriteBatch(&wb, /*sync_wal=*/false).ok());
  auto got = engine->GetBlobAtTimestamp(bk, 501);
  ASSERT_TRUE(got.ok());
  ASSERT_TRUE(got.value().has_value());
  EXPECT_EQ(*got.value(), payload);
}

TEST(ToastStorageTest, ForcedBlobDbGcReclaimsDeletedBlobsOnCompact) {
  ScopedDir tmp("rocksql_toast_blob_gc");
  RocksEngineOptions opts;
  opts.sync_wal = false;
  opts.blob_file_size_bytes = 256u * 1024u;  // 256 KiB blob files for test GC

  auto engine_res = RocksEngine::Open(tmp.dir, opts);
  ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
  auto engine = std::move(engine_res).value();

  // Write 1.5 MiB of incompressible blobs across 30 keys (15 in col 2 to be
  // deleted, 15 in col 3 that MUST survive compaction bit-for-bit!).
  std::vector<std::string> dead_keys;
  std::vector<std::string> live_keys;
  std::vector<std::string> live_payloads;
  dead_keys.reserve(15);
  live_keys.reserve(15);
  live_payloads.reserve(15);
  {
    StorageWriteBatch batch = engine->NewWriteBatch();
    for (uint64_t i = 1; i <= 15; ++i) {
      std::string dk = KeyCodec::EncodeBlobKey(9, 2, i);
      batch.PutUdt(dk, 10, MakeIncompressibleBytes(50u * 1024u, 1000 + i));
      dead_keys.push_back(std::move(dk));

      std::string lk = KeyCodec::EncodeBlobKey(9, 3, 100 + i);
      std::string lp = MakeIncompressibleBytes(50u * 1024u, 2000 + i);
      batch.PutUdt(lk, 10, lp);
      live_keys.push_back(std::move(lk));
      live_payloads.push_back(std::move(lp));
    }
    ASSERT_TRUE(engine->WriteBatch(&batch, /*sync_wal=*/false).ok());
  }

  // Flush `cf_blob` so Integrated BlobDB writes `.blob` files to disk.
  ASSERT_TRUE(RocksEngineTestAccess::Db(engine.get())
                  ->Flush(rocksdb::FlushOptions(),
                          RocksEngineTestAccess::CfBlob(engine.get()))
                  .ok());
  const size_t blob_files_before = CountBlobFiles(tmp.dir);
  EXPECT_GT(blob_files_before, 0u);

  // Tombstone col 2 blobs via DeleteRangeUdt at ts=20, advance ts_low to 30,
  // and run `CompactData` (which forces BlobDB GC).
  {
    const std::string col_pref = KeyCodec::EncodeBlobColumnPrefix(9, 2);
    const std::string col_end = KeyCodec::PrefixUpperBound(col_pref);
    StorageWriteBatch del_batch = engine->NewWriteBatch();
    del_batch.DeleteRangeUdt(col_pref, col_end, 20);
    ASSERT_TRUE(engine->WriteBatch(&del_batch, /*sync_wal=*/false).ok());
  }

  ASSERT_TRUE(engine->AdvanceFullHistoryTsLow(30).ok());
  ASSERT_TRUE(engine->CompactData().ok());

  // Confirm deleted col 2 blobs are physically gone while EVERY surviving col 3
  // blob reads back cleanly bit-for-bit after `AdvanceFullHistoryTsLow` +
  // forced BlobDB compaction (regression guard against UDT+BlobDB key mismatch).
  auto dead_check = engine->GetBlobAtTimestamp(dead_keys[0], 30);
  ASSERT_TRUE(dead_check.ok());
  EXPECT_FALSE(dead_check.value().has_value());

  std::vector<std::string_view> live_views(live_keys.begin(), live_keys.end());
  auto live_mg = engine->MultiGetBlobsAtTimestamp(live_views, 30);
  ASSERT_TRUE(live_mg.ok()) << live_mg.status().message();
  ASSERT_EQ(live_mg.value().size(), live_keys.size());
  for (size_t i = 0; i < live_keys.size(); ++i) {
    ASSERT_TRUE(live_mg.value()[i].has_value()) << "Missing live blob #" << i;
    EXPECT_EQ(*live_mg.value()[i], live_payloads[i]);
  }

  // Now delete the surviving col 3 blobs via point `DeleteUdt` (MVCC deferred),
  // reclaim via `ReclaimRetiredBlobs(40)`, compact, and verify 0 `.blob` files.
  {
    StorageWriteBatch del_live = engine->NewWriteBatch();
    for (const std::string& lk : live_keys) {
      del_live.DeleteUdt(lk, 35);
    }
    ASSERT_TRUE(engine->WriteBatch(&del_live, /*sync_wal=*/false).ok());
  }
  auto reclaimed = engine->ReclaimRetiredBlobs(40);
  ASSERT_TRUE(reclaimed.ok());
  EXPECT_EQ(reclaimed.value(), live_keys.size());
  ASSERT_TRUE(engine->CompactData().ok());
  EXPECT_EQ(CountBlobFiles(tmp.dir), 0u);
}

// =============================================================================
// 5. Transaction Layer: RYOW, Savepoints, MVCC, TxnDdlJournal, Chunked & SSI
// =============================================================================

TEST(ToastStorageTest, TxnBlobRyowStatementVisibilitySavepointAndMvcc) {
  ScopedDir tmp("rocksql_toast_txn_ryow");
  RocksEngineOptions opts;
  opts.sync_wal = false;
  auto engine = RocksEngine::Open(tmp.dir, opts).value();

  TxnManager txn_mgr(engine.get(), /*sync_wal=*/false);

  const std::string blob_k1 = KeyCodec::EncodeBlobKey(10, 2, 1001);
  const std::string blob_k2 = KeyCodec::EncodeBlobKey(10, 2, 1002);
  const Value pk1[] = {Value::MakeInt4(1)};
  const std::string row_k1 = KeyCodec::EncodeTableLogicalKey(10, pk1);
  const std::string val1 = MakeIncompressibleBytes(6000, 11);
  const std::string val2 = MakeIncompressibleBytes(6000, 22);

  // Txn 1: buffer blob_k1 in statement tier; verify include_statement=false
  // hides it while include_statement=true sees it; after CommitStatement both
  // see it; test SAVEPOINT rollback of speculative delete + new put.
  {
    auto t1 = txn_mgr.Begin();
    ASSERT_TRUE(t1->BufferPut(blob_k1, val1, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t1->BufferPut(row_k1, "r1", WriteIntent::INSERT).ok());

    TxnToastResolver committed_resolver(t1.get(), /*include_statement=*/false);
    TxnToastResolver stmt_resolver(t1.get(), /*include_statement=*/true);

    auto r_hide = committed_resolver.GetBlob(blob_k1);
    ASSERT_TRUE(r_hide.ok());
    EXPECT_FALSE(r_hide.value().has_value());

    auto r_show = stmt_resolver.GetBlob(blob_k1);
    ASSERT_TRUE(r_show.ok());
    ASSERT_TRUE(r_show.value().has_value());
    EXPECT_EQ(*r_show.value(), val1);

    ASSERT_TRUE(t1->CommitStatement().ok());

    auto r_after = committed_resolver.GetBlob(blob_k1);
    ASSERT_TRUE(r_after.ok());
    ASSERT_TRUE(r_after.value().has_value());
    EXPECT_EQ(*r_after.value(), val1);

    // Savepoint -> delete blob_k1, put blob_k2 -> rollback to savepoint.
    t1->Savepoint("sp1");
    ASSERT_TRUE(t1->BufferDelete(blob_k1).ok());
    ASSERT_TRUE(t1->BufferPut(blob_k2, val2, WriteIntent::INSERT).ok());
    ASSERT_TRUE(t1->CommitStatement().ok());

    const std::vector<std::string_view> both_keys = {blob_k1, blob_k2};
    auto mg_mid = committed_resolver.MultiGetBlobs(both_keys);
    ASSERT_TRUE(mg_mid.ok());
    EXPECT_FALSE(mg_mid.value()[0].has_value());
    ASSERT_TRUE(mg_mid.value()[1].has_value());
    EXPECT_EQ(*mg_mid.value()[1], val2);

    ASSERT_TRUE(t1->RollbackToSavepoint("sp1").ok());

    auto mg_restored = committed_resolver.MultiGetBlobs(both_keys);
    ASSERT_TRUE(mg_restored.ok());
    ASSERT_TRUE(mg_restored.value()[0].has_value());
    EXPECT_EQ(*mg_restored.value()[0], val1);
    EXPECT_FALSE(mg_restored.value()[1].has_value());

    ASSERT_TRUE(txn_mgr.Commit(t1.get()).ok());
  }

  // Open MVCC reader BEFORE txn 2 deletes blob_k1.
  auto reader_old = txn_mgr.Begin(IsolationLevel::REPEATABLE_READ);

  {
    auto t2 = txn_mgr.Begin();
    ASSERT_TRUE(t2->BufferDelete(blob_k1).ok());
    ASSERT_TRUE(t2->BufferPut(blob_k2, val2, WriteIntent::INSERT).ok());
    ASSERT_TRUE(
        t2->BufferPut(row_k1, "r2", WriteIntent::UPDATE_OR_DELETE).ok());
    ASSERT_TRUE(t2->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(t2.get()).ok());
  }

  auto reader_new = txn_mgr.Begin(IsolationLevel::REPEATABLE_READ);

  // While `reader_old` pins `OldestActiveReadTs()`, MVCC-deferred GC MUST keep
  // `blob_k1` intact so `reader_old` still reads `row_k1 == "r1"` + `val1`.
  auto gc_pinned = engine->ReclaimRetiredBlobs(txn_mgr.OldestActiveReadTs());
  ASSERT_TRUE(gc_pinned.ok());
  EXPECT_EQ(gc_pinned.value(), 0u);

  auto old_row_res = reader_old->Get(row_k1);
  ASSERT_TRUE(old_row_res.ok() && old_row_res.value().has_value());
  EXPECT_EQ(*old_row_res.value(), "r1");

  TxnToastResolver old_res(reader_old.get());
  auto old_b1 = old_res.GetBlob(blob_k1);
  ASSERT_TRUE(old_b1.ok() && old_b1.value().has_value());
  EXPECT_EQ(*old_b1.value(), val1);

  // New snapshot sees `row_k1 == "r2"` and resolves `blob_k2` cleanly.
  auto new_row_res = reader_new->Get(row_k1);
  ASSERT_TRUE(new_row_res.ok() && new_row_res.value().has_value());
  EXPECT_EQ(*new_row_res.value(), "r2");

  TxnToastResolver new_res(reader_new.get());
  auto new_b2 = new_res.GetBlob(blob_k2);
  ASSERT_TRUE(new_b2.ok() && new_b2.value().has_value());
  EXPECT_EQ(*new_b2.value(), val2);

  // Once `reader_old` finishes, `ReclaimRetiredBlobs(OldestActiveReadTs())`
  // physically deletes `blob_k1` while keeping `blob_k2` live.
  ASSERT_TRUE(txn_mgr.Commit(reader_old.get()).ok());
  auto gc_after = engine->ReclaimRetiredBlobs(txn_mgr.OldestActiveReadTs());
  ASSERT_TRUE(gc_after.ok());
  EXPECT_EQ(gc_after.value(), 1u);

  const std::vector<std::string_view> both_keys = {blob_k1, blob_k2};
  auto after_mg = new_res.MultiGetBlobs(both_keys);
  ASSERT_TRUE(after_mg.ok());
  EXPECT_FALSE(after_mg.value()[0].has_value());
  ASSERT_TRUE(after_mg.value()[1].has_value());
  EXPECT_EQ(*after_mg.value()[1], val2);
  ASSERT_TRUE(txn_mgr.Commit(reader_new.get()).ok());
}

TEST(ToastStorageTest, TxnDdlJournalDropsBlobTableAndColumnWithSavepoints) {
  TxnDdlJournal journal;
  const std::string k_t1_c2 = KeyCodec::EncodeBlobKey(1, 2, 100);
  const std::string k_t1_c3 = KeyCodec::EncodeBlobKey(1, 3, 101);
  const std::string k_t2_c2 = KeyCodec::EncodeBlobKey(2, 2, 102);

  EXPECT_FALSE(journal.IsKeyDropped(k_t1_c2));
  EXPECT_FALSE(journal.IsKeyDropped(k_t1_c3));
  EXPECT_FALSE(journal.IsKeyDropped(k_t2_c2));

  // Column-level blob drop matches only (storage_id=1, col_id=2).
  journal.PushSavepoint();
  journal.RecordDroppedBlobColumnPrefix(1, 2);
  EXPECT_TRUE(journal.IsKeyDropped(k_t1_c2));
  EXPECT_FALSE(journal.IsKeyDropped(k_t1_c3));
  EXPECT_FALSE(journal.IsKeyDropped(k_t2_c2));

  // Savepoint rollback restores column prefix visibility.
  journal.RollbackToSavepoint(0);
  EXPECT_FALSE(journal.IsKeyDropped(k_t1_c2));

  // Table-level drop matches all columns of storage_id=1 across 0x01/0x02/0x04.
  journal.RecordDroppedTableDataPrefix(1);
  EXPECT_TRUE(journal.IsKeyDropped(k_t1_c2));
  EXPECT_TRUE(journal.IsKeyDropped(k_t1_c3));
  EXPECT_FALSE(journal.IsKeyDropped(k_t2_c2));
}

TEST(ToastStorageTest, SerializableDisjointBlobTxnsDoNotFalseConflictAndChunkCommitWorks) {
  ScopedDir tmp("rocksql_toast_txn_ssi_chunk");
  RocksEngineOptions opts;
  opts.sync_wal = false;
  auto engine = RocksEngine::Open(tmp.dir, opts).value();

  TxnBufferConfig buf_cfg;
  buf_cfg.spill_bytes = 64u * 1024u;
  buf_cfg.commit_chunk_bytes = 64u * 1024u;
  TxnManager txn_mgr(engine.get(), /*sync_wal=*/false, GroupCommitConfig{},
                     buf_cfg);

  // Two concurrent SERIALIZABLE transactions reading and writing disjoint rows
  // with large `0x04` blobs MUST both commit cleanly (no false SSI conflict on
  // `table_id == 0`).
  const Value pk1[] = {Value::MakeInt4(1)};
  const Value pk2[] = {Value::MakeInt4(2)};
  const std::string r1 = KeyCodec::EncodeTableLogicalKey(20, pk1);
  const std::string r2 = KeyCodec::EncodeTableLogicalKey(20, pk2);
  const std::string b1 = KeyCodec::EncodeBlobKey(20, 2, 1);
  const std::string b2 = KeyCodec::EncodeBlobKey(20, 2, 2);
  const std::string p1 = MakeIncompressibleBytes(50000, 1);
  const std::string p2 = MakeIncompressibleBytes(50000, 2);

  auto t1 = txn_mgr.Begin(IsolationLevel::SERIALIZABLE);
  auto t2 = txn_mgr.Begin(IsolationLevel::SERIALIZABLE);

  // Both read their own row + probe a missing blob key (must not register SSI
  // lock on table 0).
  ASSERT_TRUE(t1->Get(r1).ok());
  ASSERT_TRUE(t1->GetBlob(b2).ok());
  ASSERT_TRUE(t2->Get(r2).ok());
  ASSERT_TRUE(t2->GetBlob(b1).ok());

  ASSERT_TRUE(t1->BufferPut(r1, "row1", WriteIntent::INSERT).ok());
  ASSERT_TRUE(t1->BufferPut(b1, p1, WriteIntent::INSERT).ok());
  // Add enough extra blobs in t1 to exceed 64 KiB and exercise chunked commit!
  const std::string b1_extra = KeyCodec::EncodeBlobKey(20, 2, 3);
  const std::string p1_extra = MakeIncompressibleBytes(50000, 3);
  ASSERT_TRUE(t1->BufferPut(b1_extra, p1_extra, WriteIntent::INSERT).ok());
  ASSERT_TRUE(t1->CommitStatement().ok());

  ASSERT_TRUE(t2->BufferPut(r2, "row2", WriteIntent::INSERT).ok());
  ASSERT_TRUE(t2->BufferPut(b2, p2, WriteIntent::INSERT).ok());
  ASSERT_TRUE(t2->CommitStatement().ok());

  ASSERT_TRUE(txn_mgr.Commit(t1.get()).ok());
  ASSERT_TRUE(txn_mgr.Commit(t2.get()).ok());

  auto verify = txn_mgr.Begin();
  TxnToastResolver res(verify.get());
  const std::vector<std::string_view> verify_keys = {b1, b1_extra, b2};
  auto mg = res.MultiGetBlobs(verify_keys);
  ASSERT_TRUE(mg.ok());
  ASSERT_TRUE(mg.value()[0].has_value());
  EXPECT_EQ(*mg.value()[0], p1);
  ASSERT_TRUE(mg.value()[1].has_value());
  EXPECT_EQ(*mg.value()[1], p1_extra);
  ASSERT_TRUE(mg.value()[2].has_value());
  EXPECT_EQ(*mg.value()[2], p2);
}

TEST(ToastStorageTest, LargeTxnDoubleCrashRollbackPreservesLiveBlobsAndCleansOrphans) {
  ScopedDir tmp("rocksql_toast_double_crash");
  RocksEngineOptions opts;
  opts.sync_wal = false;
  auto engine_res = RocksEngine::Open(tmp.dir, opts);
  ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
  auto engine = std::move(engine_res).value();

  TxnBufferConfig buf_cfg;
  buf_cfg.spill_bytes = 16u * 1024u;
  buf_cfg.commit_chunk_bytes = 16u * 1024u;
  TxnManager txn_mgr(engine.get(), /*sync_wal=*/false, GroupCommitConfig{},
                     buf_cfg);

  // 1. Commit 8 live rows with 8 live external blobs (`old_blobs`).
  constexpr int kLiveCount = 8;
  std::vector<std::string> row_keys;
  std::vector<std::string> old_blobs;
  std::vector<std::string> old_payloads;
  {
    auto seed = txn_mgr.Begin();
    for (int i = 1; i <= kLiveCount; ++i) {
      const Value pk[] = {Value::MakeInt4(i)};
      row_keys.push_back(KeyCodec::EncodeTableLogicalKey(30, pk));
      old_blobs.push_back(KeyCodec::EncodeBlobKey(30, 2, static_cast<uint64_t>(i)));
      old_payloads.push_back(MakeIncompressibleBytes(8192, static_cast<uint64_t>(i)));
      ASSERT_TRUE(seed->BufferPut(row_keys.back(), "v1_" + std::to_string(i),
                                  WriteIntent::INSERT)
                      .ok());
      ASSERT_TRUE(
          seed->BufferPut(old_blobs.back(), old_payloads.back(), WriteIntent::INSERT)
              .ok());
    }
    ASSERT_TRUE(seed->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(seed.get()).ok());
  }

  // 2. Start a spilled large txn that BOTH retires all 8 `old_blobs` AND stages
  //    8 brand-new `new_blobs` (> 16 KiB -> multi-chunk pre-write). Inject a
  //    mid-commit failure on chunk 2 AND a mid-recovery failure on recovery
  //    chunk 1 to simulate double crash during `RollbackPendingLargeTxn`!
  std::vector<std::string> new_blobs;
  {
    auto big = txn_mgr.Begin();
    for (int i = 0; i < kLiveCount; ++i) {
      ASSERT_TRUE(big->BufferPut(row_keys[i], "v2_" + std::to_string(i),
                                 WriteIntent::UPDATE_OR_DELETE)
                      .ok());
      ASSERT_TRUE(big->BufferDelete(old_blobs[i]).ok());
      new_blobs.push_back(
          KeyCodec::EncodeBlobKey(30, 2, static_cast<uint64_t>(100 + i)));
      ASSERT_TRUE(big->BufferPut(
                         new_blobs.back(),
                         MakeIncompressibleBytes(8192, static_cast<uint64_t>(100 + i)),
                         WriteIntent::INSERT)
                      .ok());
    }
    ASSERT_TRUE(big->CommitStatement().ok());

    // Fail chunk 2 during pre-write AND fail recovery chunk 1 during inline
    // rollback so `pending_large_txn:*` manifests remain on disk after an
    // intermediate restore batch has already been flushed!
    txn_mgr.SetLargeTxnChunkHook([](size_t chunk_idx) -> Status {
      if (chunk_idx >= 2u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "injected commit crash at chunk 2");
      }
      return Status::Ok();
    });
    txn_mgr.SetRecoveryChunkHook([](size_t rec_idx) -> Status {
      if (rec_idx >= 1u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "injected double-crash during recovery chunk 1");
      }
      return Status::Ok();
    });
    Status fail_st = txn_mgr.Commit(big.get());
    EXPECT_FALSE(fail_st.ok());
    txn_mgr.SetLargeTxnChunkHook(nullptr);
    txn_mgr.SetRecoveryChunkHook(nullptr);
  }

  // 3. Reconstruct `TxnManager` (simulating restart after double crash) so
  //    `RecoverPendingLargeTxns` runs a SECOND time over the intact manifests.
  {
    TxnManager recovered_mgr(engine.get(), /*sync_wal=*/false,
                             GroupCommitConfig{}, buf_cfg);
    // Run `ReclaimRetiredBlobs` up to `CurrentTimestamp()` to prove NO stale
    // `blob_gc` marker from the aborted txn survived to delete live blobs!
    auto gc_res = engine->ReclaimRetiredBlobs(recovered_mgr.CurrentTimestamp());
    ASSERT_TRUE(gc_res.ok());
    EXPECT_EQ(gc_res.value(), 0u);

    auto reader = recovered_mgr.Begin();
    for (int i = 0; i < kLiveCount; ++i) {
      auto r_res = reader->Get(row_keys[i]);
      ASSERT_TRUE(r_res.ok() && r_res.value().has_value());
      EXPECT_EQ(*r_res.value(), "v1_" + std::to_string(i + 1));

      auto b_old = reader->GetBlob(old_blobs[i]);
      ASSERT_TRUE(b_old.ok() && b_old.value().has_value())
          << "Double-crash rollback destroyed live committed blob #" << i;
      EXPECT_EQ(*b_old.value(), old_payloads[i]);

      auto b_new = reader->GetBlob(new_blobs[i]);
      ASSERT_TRUE(b_new.ok());
      EXPECT_FALSE(b_new.value().has_value())
          << "Double-crash rollback leaked uncommitted orphan blob #" << i;
    }
  }
}

}  // namespace
}  // namespace rocksql
