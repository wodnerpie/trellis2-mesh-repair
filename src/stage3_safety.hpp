#pragma once
#include "clean_core.hpp"

namespace tc {

// Spatial and topology safety checker for conservative Stage-3 patch additions.
// Every candidate triangle is checked against:
//   * the static baseline mesh (faces [0, base_faces)),
//   * all previously accepted Stage-3 patches (dynamic LBVH),
//   * triangles accepted earlier in the current pass (pass spatial grid),
//   * other triangles in the current candidate batch.
// Pairs sharing vertices/edges are handled topologically (adjacent contact allowed;
// coplanar overlap / proper crossing rejected). Duplicate vertex-position triangles are rejected.
struct Stage3Safety {
    struct Impl;
    Impl* impl = nullptr;
    Stage3Safety();
    ~Stage3Safety();
    Stage3Safety(const Stage3Safety&) = delete;
    Stage3Safety& operator=(const Stage3Safety&) = delete;

    void init(const Mesh& m, double scale, size_t base_faces, bool fast);
    void sync_ids(const Mesh& m);
    void reindex_vertices(const Mesh& m);
    // Fast path for a pure vertex-ID relabeling (new_id -> old_id) with unchanged positions.
    void permute_vertices(const Mesh& m, const std::vector<u32>& new_to_old);
    bool position_exists(const float* p3) const;
    void register_position(const float* p3);
    void rebuild_dynamic(const Mesh& m, size_t base_faces, size_t end_faces);
    void begin_pass();
    // tri_pts: 9 doubles per triangle (3 vertices x xyz, raw float32 coordinates).
    // Accepts all triangles atomically if every triangle passes all gates; inserts them into the pass grid.
    bool check_and_accept(const double* tri_pts, size_t count);
    // Thread-safe static-baseline-only check (no statistics mutation, no pass/dynamic state).
    bool static_clear(const double* tri_pts) const;
    // Dynamic-baseline + current-pass + batch check (used when the static baseline was prefiltered).
    bool check_and_accept_no_static(const double* tri_pts, size_t count);
    bool accept_flags(const double* tri_pts, size_t count, int flags);
    // Thread-safe static+dynamic precheck (no state/statistics mutation; local test counts returned).
    int precheck_static_dynamic(const double* tri_pts, long long* stat_tests_out, long long* dyn_tests_out) const;
    void add_precheck_tests(long long stat_tests, long long dyn_tests);
    void note_rejected(int reason);
    // Checks only the current pass spatial grid and inserts the accepted triangle.
    bool accept_pass_only(const double* tri_pts);
    long long rejected_degenerate = 0, rejected_duplicate = 0, rejected_intersection = 0, accepted_triangles = 0;
    long long tri_tests_static = 0, tri_tests_dynamic = 0, tri_tests_pass = 0, tri_tests_batch = 0;
    size_t static_triangles = 0, dynamic_triangles = 0, pass_triangles = 0;
    double seconds_init = 0.0, seconds_dynamic_build = 0.0;
};

} // namespace tc
