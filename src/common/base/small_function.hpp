#pragma once

// =============================================================================
// common/base/small_function.hpp — Move-Only Inline-Buffered Type-Erased Fn
// =============================================================================
//
// Lightweight, move-only, RTTI-free replacement for `std::function<R(Args...)>`
// on latency-sensitive dispatch paths (such as `CooperativeScheduler::TrySubmit`).
//
// Storage & Allocation Invariant:
//   - Callables satisfying `sizeof(F) <= InlineBytes`,
//     `alignof(F) <= alignof(std::max_align_t)`, and
//     `std::is_nothrow_move_constructible_v<F>` are constructed directly inside
//     the inline `storage_` buffer with ZERO heap allocation.
//   - Larger, over-aligned, or potentially-throwing-move callables transparently
//     spill to a single heap allocation while keeping `SmallFunction`'s own
//     move constructor and move assignment unconditionally `noexcept`.
//
// Dependency Invariant:
//   Depends ONLY on C++ standard library headers.
// =============================================================================

#include <cassert>
#include <cstddef>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace rocksql {

template <typename Signature, size_t InlineBytes = 64>
class SmallFunction;

template <typename R, typename... Args, size_t InlineBytes>
class SmallFunction<R(Args...), InlineBytes> {
  static_assert(InlineBytes >= sizeof(void*),
                "InlineBytes must be at least sizeof(void*)");

  template <typename T>
  struct IsNullableCallable : std::false_type {};

  template <typename T>
  struct IsNullableCallable<T*> : std::bool_constant<std::is_function_v<T>> {};

  template <typename Sig>
  struct IsNullableCallable<std::function<Sig>> : std::true_type {};

 public:
  SmallFunction() noexcept = default;
  SmallFunction(std::nullptr_t) noexcept {}

  template <
      typename F, typename Decayed = std::decay_t<F>,
      typename = std::enable_if_t<!std::is_same_v<Decayed, SmallFunction> &&
                                  !std::is_same_v<Decayed, std::nullptr_t> &&
                                  std::is_invocable_r_v<R, Decayed&, Args...>>>
  SmallFunction(F&& fn) {
    if constexpr (IsNullableCallable<Decayed>::value) {
      if (!fn) {
        return;
      }
    }

    if constexpr (FitsInline<Decayed>()) {
      ::new (storage_) Decayed(std::forward<F>(fn));
      ops_ = &kInlineOps<Decayed>;
    } else {
      Decayed* heap_obj = new Decayed(std::forward<F>(fn));
      std::memcpy(storage_, &heap_obj, sizeof(heap_obj));
      ops_ = &kHeapOps<Decayed>;
    }
  }

  SmallFunction(SmallFunction&& other) noexcept {
    if (other.ops_ != nullptr) {
      other.ops_->move_construct(storage_, other.storage_);
      ops_ = other.ops_;
      other.ops_ = nullptr;
    }
  }

  SmallFunction& operator=(SmallFunction&& other) noexcept {
    if (this == &other) {
      return *this;
    }
    Reset();
    if (other.ops_ != nullptr) {
      other.ops_->move_construct(storage_, other.storage_);
      ops_ = other.ops_;
      other.ops_ = nullptr;
    }
    return *this;
  }

  SmallFunction& operator=(std::nullptr_t) noexcept {
    Reset();
    return *this;
  }

  SmallFunction(const SmallFunction&) = delete;
  SmallFunction& operator=(const SmallFunction&) = delete;

  ~SmallFunction() noexcept { Reset(); }

  void Reset() noexcept {
    if (ops_ != nullptr) {
      ops_->destroy(storage_);
      ops_ = nullptr;
    }
  }

  [[nodiscard]] explicit operator bool() const noexcept {
    return ops_ != nullptr;
  }

  R operator()(Args... args) {
    assert(ops_ != nullptr);
    return ops_->invoke(storage_, std::forward<Args>(args)...);
  }

 private:
  struct Ops {
    R (*invoke)(std::byte* storage, Args&&... args);
    void (*move_construct)(std::byte* dst, std::byte* src) noexcept;
    void (*destroy)(std::byte* storage) noexcept;
  };

  template <typename Decayed>
  static constexpr bool FitsInline() noexcept {
    return sizeof(Decayed) <= InlineBytes &&
           alignof(Decayed) <= alignof(std::max_align_t) &&
           std::is_nothrow_move_constructible_v<Decayed>;
  }

  template <typename Decayed>
  static R InvokeInline(std::byte* storage, Args&&... args) {
    Decayed* obj = std::launder(reinterpret_cast<Decayed*>(storage));
    if constexpr (std::is_void_v<R>) {
      (*obj)(std::forward<Args>(args)...);
    } else {
      return (*obj)(std::forward<Args>(args)...);
    }
  }

  template <typename Decayed>
  static void MoveConstructInline(std::byte* dst, std::byte* src) noexcept {
    Decayed* src_obj = std::launder(reinterpret_cast<Decayed*>(src));
    ::new (dst) Decayed(std::move(*src_obj));
    // Destroy the moved-from inline object immediately so callers only track
    // liveness via `ops_ != nullptr`.
    src_obj->~Decayed();
  }

  template <typename Decayed>
  static void DestroyInline(std::byte* storage) noexcept {
    std::launder(reinterpret_cast<Decayed*>(storage))->~Decayed();
  }

  template <typename Decayed>
  static Decayed* LoadHeapPtr(std::byte* storage) noexcept {
    Decayed* ptr = nullptr;
    std::memcpy(&ptr, storage, sizeof(ptr));
    return ptr;
  }

  template <typename Decayed>
  static R InvokeHeap(std::byte* storage, Args&&... args) {
    Decayed* obj = LoadHeapPtr<Decayed>(storage);
    if constexpr (std::is_void_v<R>) {
      (*obj)(std::forward<Args>(args)...);
    } else {
      return (*obj)(std::forward<Args>(args)...);
    }
  }

  template <typename Decayed>
  static void MoveConstructHeap(std::byte* dst, std::byte* src) noexcept {
    std::memcpy(dst, src, sizeof(Decayed*));
    Decayed* null_ptr = nullptr;
    std::memcpy(src, &null_ptr, sizeof(null_ptr));
  }

  template <typename Decayed>
  static void DestroyHeap(std::byte* storage) noexcept {
    delete LoadHeapPtr<Decayed>(storage);
  }

  template <typename Decayed>
  static constexpr Ops kInlineOps{
      &InvokeInline<Decayed>,
      &MoveConstructInline<Decayed>,
      &DestroyInline<Decayed>,
  };

  template <typename Decayed>
  static constexpr Ops kHeapOps{
      &InvokeHeap<Decayed>,
      &MoveConstructHeap<Decayed>,
      &DestroyHeap<Decayed>,
  };

  alignas(std::max_align_t) std::byte storage_[InlineBytes]{};
  const Ops* ops_ = nullptr;
};

}  // namespace rocksql
