#pragma once

// =============================================================================
// text/trigram_dnf.hpp — Lightweight Trigram DNF Prefilter Plan PODs
// =============================================================================
//
// Defines the minimal Disjunctive Normal Form (OR-of-ANDs) trigram prefilter
// value types carried inside `plan/physical_plan.hpp`
// (`PhysicalTrigramIndexScanNode`) so the physical plan IR never pulls in
// `trigram_query.hpp`, `text_query.hpp`, or `text_tokenizer.hpp` transitively.
//
// Layer Boundary Invariant:
//   Standalone foundation module (`src/text/`): depends ONLY on C++ standard
//   library headers.
// =============================================================================

#include <cstddef>
#include <string>
#include <vector>

namespace rocksql::trigram_query {

// Safety caps preventing combinatorial DNF blowup on complex `OR` / regex
// alternations while always preserving lossless recall (sound superset).
inline constexpr size_t kMaxTrigramDnfBranches = 16;
inline constexpr size_t kMaxGramsPerBranch = 64;

// One conjunctive (logical AND) branch of required tagged grams.
struct TrigramBranch {
  std::vector<std::string> required_grams;
};

// Disjunctive Normal Form (OR of ANDs) trigram prefilter query.
struct TrigramDnfQuery {
  // True iff no lossless prefilter can be extracted (e.g., `LIKE '%'`,
  // `LIKE '%a%'` on a 3-gram index, malformed regex, or an OR arm yielding
  // `match_all`). Callers must fall back to an exact scan.
  bool match_all = true;

  // Logical OR of non-empty AND branches (`1..kMaxTrigramDnfBranches`).
  // Empty with `match_all == false` represents a statically unsatisfiable
  // predicate (0 matching rows).
  std::vector<TrigramBranch> branches;
};

}  // namespace rocksql::trigram_query
