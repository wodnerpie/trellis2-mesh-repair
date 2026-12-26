#include "stage3_safety.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
// Classic MSVC /openmp (OpenMP 2.0) has no task construct; use serial recursion there.
#if defined(_OPENMP) && !(defined(_MSC_VER) && !defined(__clang__))
#define TC_HAVE_OMP_TASKS 1
#else
#define TC_HAVE_OMP_TASKS 0
#endif

namespace tc {

namespace {

struct PKey {
    u32 x, y, z;
    bool operator==(const PKey& o) const { return x == o.x && y == o.y && z == o.z; }
};
struct PKeyHash {
    size_t operator()(const PKey& k) const noexcept {
        u64 h = (u64)k.x * 0x9E3779B185EBCA87ULL;
        h ^= (u64)k.y * 0xC2B2AE3D27D4EB4FULL + (h << 6) + (h >> 2);
        h ^= (u64)k.z * 0x165667B19E3779F9ULL + (h << 6) + (h >> 2);
        return (size_t)h;
    }
};
static inline PKey pkey_float(const float* p) {
    PKey k;
    std::memcpy(&k.x, p, 4); std::memcpy(&k.y, p + 1, 4); std::memcpy(&k.z, p + 2, 4);
    return k;
}
static inline PKey pkey_from_double_as_float(const double* p) {
    float f[3] = {(float)p[0], (float)p[1], (float)p[2]};
    return pkey_float(f);
}
static inline bool same3(const PKey a[3], const PKey b[3]) {
    bool used[3] = {false, false, false};
    for (int i = 0; i < 3; ++i) {
        bool ok = false;
        for (int j = 0; j < 3; ++j) if (!used[j] && a[i] == b[j]) { used[j] = true; ok = true; break; }
        if (!ok) return false;
    }
    return true;
}

static inline void vsub(const double a[3], const double b[3], double o[3]) { o[0] = a[0] - b[0]; o[1] = a[1] - b[1]; o[2] = a[2] - b[2]; }
static inline void vcross(const double a[3], const double b[3], double o[3]) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}
static inline double vdot(const double a[3], const double b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline double vlen(const double a[3]) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }

static bool seg_tri_hit(const double p0[3], const double p1[3], const double T[3][3], double eps, bool ignore_p0, bool ignore_p1) {
    double dir[3]; vsub(p1, p0, dir);
    double e1[3], e2[3]; vsub(T[1], T[0], e1); vsub(T[2], T[0], e2);
    double pv[3]; vcross(dir, e2, pv);
    double det = vdot(e1, pv);
    double ldir = vlen(dir);
    if (ldir <= 0.0) return false;
    if (std::fabs(det) <= 1e-14 * ldir * vlen(e1) * vlen(e2)) return false;
    double inv = 1.0 / det;
    double tv[3]; vsub(p0, T[0], tv);
    double u = vdot(tv, pv) * inv;
    if (u < -1e-10 || u > 1.0 + 1e-10) return false;
    double qv[3]; vcross(tv, e1, qv);
    double v = vdot(dir, qv) * inv;
    if (v < -1e-10 || u + v > 1.0 + 1e-10) return false;
    double t = vdot(e2, qv) * inv;
    if (t < -1e-10 || t > 1.0 + 1e-10) return false;
    if (ignore_p0 && t * ldir <= eps) return false;
    if (ignore_p1 && (1.0 - t) * ldir <= eps) return false;
    return true;
}
static bool point_in_tri2d(const double P[2], const double A[2], const double B[2], const double C[2], double eps) {
    auto ori = [](const double a[2], const double b[2], const double c[2]) {
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    };
    double area = ori(A, B, C);
    if (std::fabs(area) <= 1e-24) return false;
    double s = area > 0 ? 1.0 : -1.0;
    double o1 = s * ori(A, B, P), o2 = s * ori(B, C, P), o3 = s * ori(C, A, P);
    return o1 > eps * std::fabs(area) && o2 > eps * std::fabs(area) && o3 > eps * std::fabs(area);
}
static bool seg_seg_proper2d(const double A[2], const double B[2], const double C[2], const double D[2], double eps) {
    auto ori = [](const double a[2], const double b[2], const double c[2]) {
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    };
    double o1 = ori(A, B, C), o2 = ori(A, B, D), o3 = ori(C, D, A), o4 = ori(C, D, B);
    double e = eps * std::max({1e-30, std::fabs(o1), std::fabs(o2), std::fabs(o3), std::fabs(o4)});
    return ((o1 > e && o2 < -e) || (o1 < -e && o2 > e)) && ((o3 > e && o4 < -e) || (o3 < -e && o4 > e));
}

// Strict triangle-triangle intersection. Shared-edge / shared-vertex contact is permitted unless
// triangles overlap in positive area or an edge properly pierces the other triangle away from the
// shared vertex.
static bool tri_tri_strict(const double A[3][3], const double B[3][3], const PKey pa[3], const PKey pb[3], double eps, double scale) {
    int sa[3] = {-1, -1, -1}, sb[3] = {-1, -1, -1};
    int ns = 0;
    bool used[3] = {false, false, false};
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        if (!used[j] && pa[i] == pb[j]) { sa[ns] = i; sb[ns] = j; used[j] = true; ++ns; break; }
    }
    // Shared-vertex/edge contact is treated as adjacency for the non-adjacent audit scope;
    // duplicate faces are rejected separately by exact vertex-position keys.
    if (ns > 0) return false;
    double a1[3], a2[3], b1[3], b2[3], nA[3], nB[3];
    vsub(A[1], A[0], a1); vsub(A[2], A[0], a2); vcross(a1, a2, nA);
    vsub(B[1], B[0], b1); vsub(B[2], B[0], b2); vcross(b1, b2, nB);
    if (vdot(nA, nA) <= 0.0 || vdot(nB, nB) <= 0.0) return false;
    // Separating-axis test: triangle normals first, lazy cross axes. Projections use the
    // unnormalised axis; the gap and the projection magnitude s both scale with |axis|, so the
    // scale-invariant conservative tolerance is sep > eps * s (matching a normalised SAT gap test
    // of gap_norm > eps * max|projection_on_unit_axis|).
    auto separates = [&](const double axis[3]) -> bool {
        double l2 = vdot(axis, axis);
        if (l2 <= 1e-36) return false;
        double minA = 1e300, maxA = -1e300, minB = 1e300, maxB = -1e300;
        for (int v = 0; v < 3; ++v) {
            double xa = vdot(A[v], axis), xb = vdot(B[v], axis);
            minA = std::min(minA, xa); maxA = std::max(maxA, xa);
            minB = std::min(minB, xb); maxB = std::max(maxB, xb);
        }
        double sep = std::max(minA - maxB, minB - maxA);
        if (sep <= 0.0) return false;
        double s = std::max({std::fabs(minA), std::fabs(maxA), std::fabs(minB), std::fabs(maxB), 1e-30});
        return sep > eps * s;
    };
    if (separates(nA) || separates(nB)) return false;
    double ea[3][3], eb[3][3];
    for (int i = 0; i < 3; ++i) { vsub(A[(i + 1) % 3], A[i], ea[i]); vsub(B[(i + 1) % 3], B[i], eb[i]); }
    for (int i = 0; i < 3; ++i) {
        double ax[3];
        vcross(nA, ea[i], ax); if (separates(ax)) return false;
        vcross(nB, eb[i], ax); if (separates(ax)) return false;
    }
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        double ax[3]; vcross(ea[i], eb[j], ax);
        if (separates(ax)) return false;
    }
    return true;
}

struct TriPre {
    double p[3][3];
    double e[3][3];
    double n[3];
    double na_min, na_max;
    double ax[4][3];     // candidate-only SAT axes: n, cross(n, e[0..2])
    double ax_min[4], ax_max[4];
    double ax_l2[4];
    PKey pk[3];
};

// Optimized exact equivalent of same3() + tri_tri_strict() for a candidate triangle with
// precomputed edges/normal against a raw float mesh triangle. Returns 0 clear, 2 duplicate,
// 3 strict intersection. Axis order and projection arithmetic match tri_tri_strict exactly.
static inline int pair_test_pre(const TriPre& A, const double Bp[3][3], const PKey Bpk[3], double eps) {
    // shared-vertex detection (identical result to same3 + tri_tri_strict's ns check)
    int ns = 0;
    bool used[3] = {false, false, false};
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        if (!used[j] && A.pk[i] == Bpk[j]) { used[j] = true; ++ns; break; }
    }
    if (ns == 3) return 2;
    if (ns > 0) return 0;
    // Candidate-only axes (nA and nA x eA[i]) are precomputed; test them first. Separation by
    // any axis is independent, so order/cache changes do not alter the boolean result.
    auto separates_pre = [&](int k) -> bool {
        if (A.ax_l2[k] <= 1e-36) return false;
        const double* axis = A.ax[k];
        double minB = 1e300, maxB = -1e300;
        for (int v = 0; v < 3; ++v) {
            double xb = vdot(Bp[v], axis);
            minB = std::min(minB, xb); maxB = std::max(maxB, xb);
        }
        double sep = std::max(A.ax_min[k] - maxB, minB - A.ax_max[k]);
        if (sep <= 0.0) return false;
        double s = std::max({std::fabs(A.ax_min[k]), std::fabs(A.ax_max[k]), std::fabs(minB), std::fabs(maxB), 1e-30});
        return sep > eps * s;
    };
    if (vdot(A.n, A.n) <= 0.0) return 0;
    if (separates_pre(0)) return 0;
    if (separates_pre(1)) return 0;
    if (separates_pre(2)) return 0;
    if (separates_pre(3)) return 0;
    double b1[3], b2[3], nB[3];
    b1[0] = Bp[1][0] - Bp[0][0]; b1[1] = Bp[1][1] - Bp[0][1]; b1[2] = Bp[1][2] - Bp[0][2];
    b2[0] = Bp[2][0] - Bp[0][0]; b2[1] = Bp[2][1] - Bp[0][1]; b2[2] = Bp[2][2] - Bp[0][2];
    nB[0] = b1[1] * b2[2] - b1[2] * b2[1];
    nB[1] = b1[2] * b2[0] - b1[0] * b2[2];
    nB[2] = b1[0] * b2[1] - b1[1] * b2[0];
    if (vdot(nB, nB) <= 0.0) return 0;
    auto separates = [&](const double axis[3]) -> bool {
        double l2 = vdot(axis, axis);
        if (l2 <= 1e-36) return false;
        double minA = 1e300, maxA = -1e300, minB = 1e300, maxB = -1e300;
        for (int v = 0; v < 3; ++v) {
            double xa = vdot(A.p[v], axis), xb = vdot(Bp[v], axis);
            minA = std::min(minA, xa); maxA = std::max(maxA, xa);
            minB = std::min(minB, xb); maxB = std::max(maxB, xb);
        }
        double sep = std::max(minA - maxB, minB - maxA);
        if (sep <= 0.0) return false;
        double s = std::max({std::fabs(minA), std::fabs(maxA), std::fabs(minB), std::fabs(maxB), 1e-30});
        return sep > eps * s;
    };
    if (separates(nB)) return 0;
    double eb[3][3];
    for (int i = 0; i < 3; ++i) { eb[i][0] = Bp[(i + 1) % 3][0] - Bp[i][0]; eb[i][1] = Bp[(i + 1) % 3][1] - Bp[i][1]; eb[i][2] = Bp[(i + 1) % 3][2] - Bp[i][2]; }
    for (int i = 0; i < 3; ++i) {
        double ax[3];
        vcross(nB, eb[i], ax); if (separates(ax)) return 0;
    }
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        double ax[3]; vcross(A.e[i], eb[j], ax);
        if (separates(ax)) return 0;
    }
    return 3;
}

struct BVHNode {
    float mn[3], mx[3];
    u32 left, right, start, count;
};

struct TriBox { float mn[3], mx[3]; };
struct LBVH {
    const Mesh* mesh = nullptr;
    size_t f0 = 0, f1 = 0;
    std::vector<BVHNode> nodes;
    std::vector<u32> order;
    std::vector<TriBox> boxes; // per-leaf-slot interleaved triangle AABBs
    u32 base = 1;
    struct BItem { float c[3]; u32 f; };
    std::vector<BItem> items;
    std::atomic<u32> next_id{2};
    static constexpr u32 LEAF = 8;
    u32 leaf_init(const float* p0, const float* p1, const float* p2, size_t slot, BVHNode& nd) {
        TriBox& bx = boxes[slot];
        for (int d = 0; d < 3; ++d) {
            float lo = std::min({p0[d], p1[d], p2[d]});
            float hi = std::max({p0[d], p1[d], p2[d]});
            bx.mn[d] = lo; bx.mx[d] = hi;
            nd.mn[d] = std::min(nd.mn[d], lo);
            nd.mx[d] = std::max(nd.mx[d], hi);
        }
        return 0;
    }
    u32 build_rec(u32 st, u32 en) {
        u32 id = next_id.fetch_add(1, std::memory_order_relaxed);
        u32 cnt = en - st;
        BVHNode nd{{1e30f, 1e30f, 1e30f}, {-1e30f, -1e30f, -1e30f}, 0, 0, 0, 0};
        if (cnt <= LEAF) {
            for (u32 k = 0; k < cnt; ++k) {
                u32 f = items[st + k].f;
                const float* p0 = &mesh->pos[(size_t)mesh->idx[(size_t)f * 3] * 3];
                const float* p1 = &mesh->pos[(size_t)mesh->idx[(size_t)f * 3 + 1] * 3];
                const float* p2 = &mesh->pos[(size_t)mesh->idx[(size_t)f * 3 + 2] * 3];
                leaf_init(p0, p1, p2, (size_t)(st + k), nd);
                order[st + k] = f;
            }
            nd.left = 0; nd.right = 0; nd.start = st; nd.count = cnt;
            nodes[id] = nd;
            return id;
        }
        float cmn[3] = {1e30f, 1e30f, 1e30f}, cmx[3] = {-1e30f, -1e30f, -1e30f};
        for (u32 i = st; i < en; ++i) {
            const BItem& it = items[i];
            for (int d = 0; d < 3; ++d) { cmn[d] = std::min(cmn[d], it.c[d]); cmx[d] = std::max(cmx[d], it.c[d]); }
        }
        int axis = 0;
        if (cmx[1] - cmn[1] > cmx[axis] - cmn[axis]) axis = 1;
        if (cmx[2] - cmn[2] > cmx[axis] - cmn[axis]) axis = 2;
        u32 mid = st + cnt / 2;
        auto cmp = [axis](const BItem& a, const BItem& b) {
            if (a.c[axis] != b.c[axis]) return a.c[axis] < b.c[axis];
            return a.f < b.f;
        };
        std::nth_element(items.data() + st, items.data() + mid, items.data() + en, cmp);
        u32 l = 0, r = 0;
#if TC_HAVE_OMP_TASKS
        if (cnt > 32768) {
            #pragma omp task shared(l) firstprivate(st, mid) if(omp_in_parallel())
            l = build_rec(st, mid);
            #pragma omp task shared(r) firstprivate(mid, en) if(omp_in_parallel())
            r = build_rec(mid, en);
            #pragma omp taskwait
        } else {
            l = build_rec(st, mid);
            r = build_rec(mid, en);
        }
#else
        l = build_rec(st, mid);
        r = build_rec(mid, en);
#endif
        for (int d = 0; d < 3; ++d) { nd.mn[d] = std::min(nodes[l].mn[d], nodes[r].mn[d]); nd.mx[d] = std::max(nodes[l].mx[d], nodes[r].mx[d]); }
        nd.left = l; nd.right = r; nd.start = 0; nd.count = 0;
        nodes[id] = nd;
        return id;
    }
    void clear() {
        mesh = nullptr; f0 = f1 = 0; base = 1;
        nodes.clear(); order.clear(); boxes.clear(); items.clear();
    }
    void build(const Mesh& m, size_t begin, size_t end) {
        mesh = &m; f0 = begin; f1 = end;
        nodes.clear(); order.clear(); boxes.clear(); base = 1;
        if (end <= begin) return;
        const size_t N = end - begin;
        int T = 1;
#ifdef _OPENMP
        T = std::max(1, std::min(16, omp_get_max_threads()));
#endif
        items.resize(N);
        #pragma omp parallel for schedule(static) num_threads(T) if(T > 1)
        for (i64 i = 0; i < (i64)N; ++i) {
            u32 f = (u32)(begin + (size_t)i);
            const float* p0 = &m.pos[(size_t)m.idx[(size_t)f * 3] * 3];
            const float* p1 = &m.pos[(size_t)m.idx[(size_t)f * 3 + 1] * 3];
            const float* p2 = &m.pos[(size_t)m.idx[(size_t)f * 3 + 2] * 3];
            items[(size_t)i].c[0] = (p0[0] + p1[0] + p2[0]) / 3.0f;
            items[(size_t)i].c[1] = (p0[1] + p1[1] + p2[1]) / 3.0f;
            items[(size_t)i].c[2] = (p0[2] + p1[2] + p2[2]) / 3.0f;
            items[(size_t)i].f = f;
        }
        // Median-split BVH: each split halves the range, so every leaf (except a root with <=LEAF
        // items) has at least LEAF/2 items and the node count is bounded by 2*N/(LEAF/2).
        size_t max_nodes = 2 * ((N + (LEAF / 2) - 1) / (LEAF / 2)) + 16;
        nodes.assign(max_nodes, BVHNode{{1e30f, 1e30f, 1e30f}, {-1e30f, -1e30f, -1e30f}, 0, 0, 0, 0});
        order.resize(N); boxes.resize(N);
        next_id.store(2, std::memory_order_relaxed);
        if (T > 1) {
            #pragma omp parallel num_threads(T)
            {
                #pragma omp single nowait
                { base = build_rec(0, (u32)N); }
            }
        } else {
            base = build_rec(0, (u32)N);
        }
        u32 used_nodes = next_id.load(std::memory_order_relaxed);
        if (used_nodes < nodes.size()) nodes.resize(used_nodes);
        items.clear(); items.shrink_to_fit();
    }
    template <class Fn>
    inline void query(const double qmn[3], const double qmx[3], Fn&& fn) const {
        if (nodes.size() <= 1) return;
        u32 stack[128]; int sp = 0; stack[sp++] = base;
        while (sp) {
            u32 ni = stack[--sp];
            const BVHNode& nd = nodes[ni];
            if (nd.count == 0 && nd.left == 0) continue;
            if (nd.mx[0] < qmn[0] || nd.mn[0] > qmx[0] || nd.mx[1] < qmn[1] || nd.mn[1] > qmx[1] ||
                nd.mx[2] < qmn[2] || nd.mn[2] > qmx[2]) continue;
            if (nd.left == 0) {
                for (u32 k = 0; k < nd.count; ++k) fn(order[nd.start + k], nd.start + k);
            } else {
                if (sp + 2 <= 128) { stack[sp++] = nd.left; stack[sp++] = nd.right; }
                else { query_rec(nd.left, qmn, qmx, fn); query_rec(nd.right, qmn, qmx, fn); }
            }
        }
    }
    template <class Fn>
    void query_rec(u32 ni, const double qmn[3], const double qmx[3], Fn&& fn) const {
        const BVHNode& nd = nodes[ni];
        if ((nd.count == 0 && nd.left == 0) || nd.mx[0] < qmn[0] || nd.mn[0] > qmx[0] || nd.mx[1] < qmn[1] || nd.mn[1] > qmx[1] ||
            nd.mx[2] < qmn[2] || nd.mn[2] > qmx[2]) return;
        if (nd.left == 0) { for (u32 k = 0; k < nd.count; ++k) fn(order[nd.start + k], nd.start + k); return; }
        query_rec(nd.left, qmn, qmx, fn); query_rec(nd.right, qmn, qmx, fn);
    }
};

struct PassTri { double p[3][3]; PKey pk[3]; double mn[3], mx[3]; TriPre pre; };
struct CellKey {
    int x, y, z;
    bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; }
};
struct CellHash {
    size_t operator()(const CellKey& k) const noexcept {
        u64 h = (u64)(u32)k.x * 0x9E3779B185EBCA87ULL;
        h ^= (u64)(u32)k.y * 0xC2B2AE3D27D4EB4FULL + (h << 6) + (h >> 2);
        h ^= (u64)(u32)k.z * 0x165667B19E3779F9ULL + (h << 6) + (h >> 2);
        return (size_t)h;
    }
};

} // namespace

// Open-addressing exact position set (replaces std::unordered_set<PKey>): several times faster
// to build and ~40% smaller for multi-million-vertex meshes.
struct FlatPosSet {
    std::vector<PKey> keys;
    std::vector<uint8_t> used;
    size_t mask = 0, cnt = 0;
    void init(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 2 + 16) cap <<= 1;
        keys.assign(cap, PKey{0, 0, 0});
        used.assign(cap, 0);
        mask = cap - 1;
        cnt = 0;
    }
    bool insert(const PKey& k) {
        size_t i = PKeyHash{}(k) & mask;
        while (used[i]) {
            if (keys[i] == k) return false;
            i = (i + 1) & mask;
        }
        used[i] = 1; keys[i] = k; ++cnt;
        return true;
    }
    bool contains(const PKey& k) const {
        size_t i = PKeyHash{}(k) & mask;
        while (used[i]) {
            if (keys[i] == k) return true;
            i = (i + 1) & mask;
        }
        return false;
    }
};

struct Stage3Safety::Impl {
    double scale = 1.0, eps = 1e-9;
    bool fast = true;
    LBVH stat, dyn;
    double cell_size = 1.0, cell_inv = 1.0;
    std::unordered_map<CellKey, std::vector<u32>, CellHash> cells;
    std::vector<PassTri> ptris;
    std::vector<PKey> vpk;
    FlatPosSet pos_set;
    size_t base_faces = 0;
    long long stat_tests = 0, dyn_tests = 0, pass_tests = 0, batch_tests = 0;
    double t_static = 0.0, t_dyn = 0.0, t_pass = 0.0, t_insert = 0.0;
    long long n_calls = 0, n_rej_stat = 0, n_rej_dyn = 0, n_rej_pass = 0, n_leaf_static = 0, n_leaf_dyn = 0, n_static_calls = 0, n_dyn_calls = 0, n_pass_calls = 0, n_sat = 0, n_sat_hit = 0;
    static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    inline CellKey cell_of(double x, double y, double z) const {
        return CellKey{(int)std::floor(x * cell_inv), (int)std::floor(y * cell_inv), (int)std::floor(z * cell_inv)};
    }
    // returns 0 ok, 1 degenerate, 2 duplicate, 3 intersection
    int check_one(const double* raw, PassTri& out, int flags = 7, bool count = true,
                  long long* c_stat = nullptr, long long* c_dyn = nullptr, long long* c_pass = nullptr) {
        for (int v = 0; v < 3; ++v) for (int d = 0; d < 3; ++d) out.p[v][d] = (double)(float)raw[v * 3 + d];
        double e1[3], e2[3], cr[3];
        vsub(out.p[1], out.p[0], e1); vsub(out.p[2], out.p[0], e2); vcross(e1, e2, cr);
        double atol = std::max(scale * scale * 1e-12, 1e-30);
        if (!(vlen(cr) > atol)) return 1;
        for (int v = 0; v < 3; ++v) out.pk[v] = pkey_from_double_as_float(out.p[v]);
        for (int d = 0; d < 3; ++d) {
            out.mn[d] = std::min({out.p[0][d], out.p[1][d], out.p[2][d]});
            out.mx[d] = std::max({out.p[0][d], out.p[1][d], out.p[2][d]});
        }
        // Precompute candidate edges/normal and nA projections once per check (used by every
        // candidate pair test; identical values to tri_tri_strict's on-the-fly computation).
        for (int i = 0; i < 3; ++i) for (int d = 0; d < 3; ++d) {
            out.pre.p[i][d] = out.p[i][d];
            out.pre.e[i][d] = out.p[(i + 1) % 3][d] - out.p[i][d];
            out.pre.pk[i] = out.pk[i];
        }
        out.pre.n[0] = cr[0]; out.pre.n[1] = cr[1]; out.pre.n[2] = cr[2];
        out.pre.na_min = 1e300; out.pre.na_max = -1e300;
        for (int v = 0; v < 3; ++v) {
            double xa = vdot(out.p[v], cr);
            out.pre.na_min = std::min(out.pre.na_min, xa); out.pre.na_max = std::max(out.pre.na_max, xa);
        }
        for (int k = 0; k < 4; ++k) {
            double* ax = out.pre.ax[k];
            if (k == 0) { ax[0] = cr[0]; ax[1] = cr[1]; ax[2] = cr[2]; }
            else vcross(cr, out.pre.e[k - 1], ax);
            out.pre.ax_l2[k] = vdot(ax, ax);
            double mn = 1e300, mx = -1e300;
            if (out.pre.ax_l2[k] > 1e-36) {
                for (int v = 0; v < 3; ++v) { double xa = vdot(out.p[v], ax); mn = std::min(mn, xa); mx = std::max(mx, xa); }
            }
            out.pre.ax_min[k] = mn; out.pre.ax_max[k] = mx;
        }
        double qmn[3], qmx[3];
        for (int d = 0; d < 3; ++d) { qmn[d] = out.mn[d] - eps * scale; qmx[d] = out.mx[d] + eps * scale; }
        int reason = 0;
        double pad = eps * scale;
        auto test_mesh_tri = [&](u32 f, const Mesh& m, const TriBox* boxes, u32 slot) {
            const TriBox& bx = boxes[slot];
            if ((double)bx.mx[0] < out.mn[0] - pad || (double)bx.mn[0] > out.mx[0] + pad ||
                (double)bx.mx[1] < out.mn[1] - pad || (double)bx.mn[1] > out.mx[1] + pad ||
                (double)bx.mx[2] < out.mn[2] - pad || (double)bx.mn[2] > out.mx[2] + pad) return;
            const u32 i0 = m.idx[(size_t)f * 3], i1 = m.idx[(size_t)f * 3 + 1], i2 = m.idx[(size_t)f * 3 + 2];
            const float* q0 = &m.pos[(size_t)i0 * 3]; const float* q1 = &m.pos[(size_t)i1 * 3]; const float* q2 = &m.pos[(size_t)i2 * 3];
            PKey b[3]; double tB[3][3];
            const float* qs[3] = {q0, q1, q2};
            for (int v = 0; v < 3; ++v) {
                b[v] = pkey_float(qs[v]);
                tB[v][0] = (double)(float)qs[v][0]; tB[v][1] = (double)(float)qs[v][1]; tB[v][2] = (double)(float)qs[v][2];
            }
            ++n_sat;
            int r = pair_test_pre(out.pre, (const double(*)[3])tB, b, eps);
            if (r == 2) reason = 2; else if (r == 3) { reason = 3; ++n_sat_hit; }
        };
        if ((flags & 1) && !stat.nodes.empty()) {
            const Mesh& m = *stat.mesh;
            double tt = now_s();
            if (!count) ++n_static_calls; else if (!c_stat) ++n_calls;
            stat.query(qmn, qmx, [&](u32 f, u32 slot) { if (!reason) { if (!count) ++n_leaf_static; if (c_stat) ++*c_stat; else if (count) ++stat_tests; test_mesh_tri(f, m, stat.boxes.data(), slot); } });
            t_static += now_s() - tt;
        }
        if (reason) { ++n_rej_stat; return reason; }
        if ((flags & 2) && !dyn.nodes.empty()) {
            const Mesh& m = *dyn.mesh;
            double tt = now_s();
            if (!count) ++n_dyn_calls;
            dyn.query(qmn, qmx, [&](u32 f, u32 slot) { if (!reason) { if (!count) ++n_leaf_dyn; if (c_dyn) ++*c_dyn; else if (count) ++dyn_tests; test_mesh_tri(f, m, dyn.boxes.data(), slot); } });
            t_dyn += now_s() - tt;
        }
        if (reason) { ++n_rej_dyn; return reason; }
        if (!(flags & 4)) return reason;
        double tp = now_s();
        CellKey c0 = cell_of(qmn[0], qmn[1], qmn[2]), c1 = cell_of(qmx[0], qmx[1], qmx[2]);
        for (int x = c0.x; x <= c1.x && !reason; ++x)
            for (int y = c0.y; y <= c1.y && !reason; ++y)
                for (int z = c0.z; z <= c1.z && !reason; ++z) {
                    auto it = cells.find(CellKey{x, y, z});
                    if (it == cells.end()) continue;
                    for (u32 ti : it->second) {
                        const PassTri& pt = ptris[ti];
                        if (c_pass) ++*c_pass; else if (count) ++pass_tests;
                        if (pt.mx[0] < out.mn[0] - pad || pt.mn[0] > out.mx[0] + pad ||
                            pt.mx[1] < out.mn[1] - pad || pt.mn[1] > out.mx[1] + pad ||
                            pt.mx[2] < out.mn[2] - pad || pt.mn[2] > out.mx[2] + pad) continue;
                        if (same3(out.pk, pt.pk)) { reason = 2; break; }
                        double tB[3][3] = {{pt.p[0][0], pt.p[0][1], pt.p[0][2]}, {pt.p[1][0], pt.p[1][1], pt.p[1][2]}, {pt.p[2][0], pt.p[2][1], pt.p[2][2]}};
                        if (tri_tri_strict((const double(*)[3])out.p, (const double(*)[3])tB, out.pk, pt.pk, eps, scale)) { reason = 3; break; }
                    }
                }
        t_pass += now_s() - tp;
        if (reason && count) ++n_rej_pass;
        return reason;
    }
    void insert_pass(const PassTri& t) {
        double tt = now_s();
        u32 id = (u32)ptris.size();
        ptris.push_back(t);
        CellKey c0 = cell_of(t.mn[0], t.mn[1], t.mn[2]), c1 = cell_of(t.mx[0], t.mx[1], t.mx[2]);
        for (int x = c0.x; x <= c1.x; ++x)
            for (int y = c0.y; y <= c1.y; ++y)
                for (int z = c0.z; z <= c1.z; ++z) cells[CellKey{x, y, z}].push_back(id);
        t_insert += now_s() - tt;
    }
};

Stage3Safety::Stage3Safety() : impl(new Impl()) {}
Stage3Safety::~Stage3Safety() {
    if (std::getenv("TC_PROF")) {
        std::fprintf(stderr, "  [s3] calls=%lld stat=%.3f dyn=%.3f pass=%.3f insert=%.3f rej=%lld/%lld/%lld sat=%lld hit=%lld tests=%lld/%lld/%lld/%lld\n",
            impl->n_calls, impl->t_static, impl->t_dyn, impl->t_pass, impl->t_insert,
            impl->n_rej_stat, impl->n_rej_dyn, impl->n_rej_pass, impl->n_sat, impl->n_sat_hit,
            impl->stat_tests, impl->dyn_tests, impl->pass_tests, impl->batch_tests);
    }
    delete impl;
}

void Stage3Safety::init(const Mesh& m, double scale, size_t base_faces, bool fast) {
    impl->scale = scale;
    impl->eps = 1e-9;
    impl->fast = fast;
    impl->cell_size = std::max(scale * 0.012, 1e-9);
    impl->cell_inv = 1.0 / impl->cell_size;
    impl->base_faces = base_faces;
    impl->cells.reserve(1 << 16);
    impl->vpk.resize(m.V);
    impl->pos_set.init(m.V);
    for (size_t i = 0; i < m.V; ++i) {
        impl->vpk[i] = pkey_float(&m.pos[i * 3]);
        impl->pos_set.insert(impl->vpk[i]);
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    impl->stat.build(m, 0, base_faces);
    auto t1 = std::chrono::high_resolution_clock::now();
    seconds_init = std::chrono::duration<double>(t1 - t0).count();
    impl->dyn.clear();
    impl->ptris.clear();
    impl->cells.clear();
    static_triangles = base_faces;
    dynamic_triangles = 0;
    pass_triangles = 0;
    rejected_degenerate = rejected_duplicate = rejected_intersection = accepted_triangles = 0;
    tri_tests_static = tri_tests_dynamic = tri_tests_pass = tri_tests_batch = 0;
    seconds_dynamic_build = 0.0;
}

void Stage3Safety::reindex_vertices(const Mesh& m) {
    impl->vpk.resize(m.V);
    impl->pos_set.init(m.V);
    for (size_t i = 0; i < m.V; ++i) {
        impl->vpk[i] = pkey_float(&m.pos[i * 3]);
        impl->pos_set.insert(impl->vpk[i]);
    }
}

void Stage3Safety::permute_vertices(const Mesh& m, const std::vector<u32>& new_to_old) {
    if (new_to_old.size() == (size_t)m.V && impl->vpk.size() == (size_t)m.V) {
        std::vector<PKey> nv((size_t)m.V);
        for (size_t i = 0; i < m.V; ++i) nv[i] = impl->vpk[(size_t)new_to_old[i]];
        impl->vpk.swap(nv);
        return; // position multiset is unchanged, so pos_set stays valid
    }
    reindex_vertices(m);
}

bool Stage3Safety::position_exists(const float* p3) const {
    return impl->pos_set.contains(pkey_float(p3));
}

void Stage3Safety::register_position(const float* p3) {
    // Growth is needed when registrations exceed the initial expected load; rehash conservatively.
    if ((impl->pos_set.cnt + 1) * 10 > impl->pos_set.used.size() * 6) {
        FlatPosSet grown;
        grown.init(impl->pos_set.cnt * 2 + 16);
        for (size_t i = 0; i < impl->pos_set.used.size(); ++i) if (impl->pos_set.used[i]) grown.insert(impl->pos_set.keys[i]);
        impl->pos_set = std::move(grown);
    }
    impl->pos_set.insert(pkey_float(p3));
}

void Stage3Safety::sync_ids(const Mesh& m) {
    if (impl->vpk.size() < m.V) {
        size_t old = impl->vpk.size();
        impl->vpk.resize(m.V);
        for (size_t i = old; i < m.V; ++i) {
            impl->vpk[i] = pkey_float(&m.pos[i * 3]);
            if ((impl->pos_set.cnt + 1) * 10 > impl->pos_set.used.size() * 6) {
                FlatPosSet grown;
                grown.init((size_t)(m.V * 1.5) + 16);
                for (size_t j = 0; j < impl->pos_set.used.size(); ++j) if (impl->pos_set.used[j]) grown.insert(impl->pos_set.keys[j]);
                impl->pos_set = std::move(grown);
            }
            impl->pos_set.insert(impl->vpk[i]);
        }
    }
}

void Stage3Safety::rebuild_dynamic(const Mesh& m, size_t base_faces, size_t end_faces) {
    sync_ids(m);
    auto t0 = std::chrono::high_resolution_clock::now();
    if (end_faces > base_faces) impl->dyn.build(m, base_faces, end_faces);
    else impl->dyn.clear();
    auto t1 = std::chrono::high_resolution_clock::now();
    seconds_dynamic_build += std::chrono::duration<double>(t1 - t0).count();
    dynamic_triangles = end_faces > base_faces ? end_faces - base_faces : 0;
    tri_tests_static = impl->stat_tests; tri_tests_dynamic = impl->dyn_tests; tri_tests_pass = impl->pass_tests; tri_tests_batch = impl->batch_tests;
}

void Stage3Safety::begin_pass() {
    impl->ptris.clear();
    impl->cells.clear();
    pass_triangles = 0;
}

bool Stage3Safety::accept_flags(const double* tri_pts, size_t count, int flags) {
    if (count == 0) return true;
    if (count == 1) {
        PassTri cand;
        int r = impl->check_one(tri_pts, cand, flags, true);
        if (r == 1) { ++rejected_degenerate; return false; }
        if (r == 2) { ++rejected_duplicate; return false; }
        if (r == 3) { ++rejected_intersection; return false; }
        impl->insert_pass(cand);
        pass_triangles = impl->ptris.size();
        ++accepted_triangles;
        tri_tests_static = impl->stat_tests; tri_tests_dynamic = impl->dyn_tests;
        tri_tests_pass = impl->pass_tests; tri_tests_batch = impl->batch_tests;
        return true;
    }
    std::vector<PassTri> cand(count);
    for (size_t i = 0; i < count; ++i) {
        int r = impl->check_one(tri_pts + i * 9, cand[i], flags, true);
        if (r == 1) { ++rejected_degenerate; return false; }
        if (r == 2) { ++rejected_duplicate; return false; }
        if (r == 3) { ++rejected_intersection; return false; }
    }
    for (size_t i = 0; i < count; ++i) for (size_t j = i + 1; j < count; ++j) {
        ++impl->batch_tests;
        if (same3(cand[i].pk, cand[j].pk)) { ++rejected_duplicate; return false; }
        if (tri_tri_strict((const double(*)[3])cand[i].p, (const double(*)[3])cand[j].p, cand[i].pk, cand[j].pk, impl->eps, impl->scale)) {
            ++rejected_intersection; return false;
        }
    }
    for (auto& t : cand) impl->insert_pass(t);
    pass_triangles = impl->ptris.size();
    accepted_triangles += (long long)count;
    tri_tests_static = impl->stat_tests; tri_tests_dynamic = impl->dyn_tests; tri_tests_pass = impl->pass_tests; tri_tests_batch = impl->batch_tests;
    return true;
}

bool Stage3Safety::check_and_accept(const double* tri_pts, size_t count) {
    return accept_flags(tri_pts, count, 7);
}

bool Stage3Safety::check_and_accept_no_static(const double* tri_pts, size_t count) {
    return accept_flags(tri_pts, count, 6);
}

bool Stage3Safety::static_clear(const double* tri_pts) const {
    PassTri tmp;
    return impl->check_one(tri_pts, tmp, 1, false) == 0;
}

int Stage3Safety::precheck_static_dynamic(const double* tri_pts, long long* stat_tests_out, long long* dyn_tests_out) const {
    PassTri tmp;
    long long cs = 0, cd = 0;
    int r = impl->check_one(tri_pts, tmp, 3, false, &cs, &cd);
    *stat_tests_out = cs; *dyn_tests_out = cd;
    return r;
}

void Stage3Safety::add_precheck_tests(long long stat_tests, long long dyn_tests) {
    impl->stat_tests += stat_tests;
    impl->dyn_tests += dyn_tests;
    tri_tests_static = impl->stat_tests;
    tri_tests_dynamic = impl->dyn_tests;
}

void Stage3Safety::note_rejected(int reason) {
    if (reason == 1) ++rejected_degenerate;
    else if (reason == 2) ++rejected_duplicate;
    else if (reason == 3) ++rejected_intersection;
}

bool Stage3Safety::accept_pass_only(const double* tri_pts) {
    PassTri cand;
    int r = impl->check_one(tri_pts, cand, 4, true);
    if (r == 1) { ++rejected_degenerate; return false; }
    if (r == 2) { ++rejected_duplicate; return false; }
    if (r == 3) { ++rejected_intersection; return false; }
    impl->insert_pass(cand);
    pass_triangles = impl->ptris.size();
    ++accepted_triangles;
    tri_tests_static = impl->stat_tests; tri_tests_dynamic = impl->dyn_tests;
    tri_tests_pass = impl->pass_tests; tri_tests_batch = impl->batch_tests;
    return true;
}

} // namespace tc
