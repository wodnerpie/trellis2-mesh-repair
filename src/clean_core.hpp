#pragma once
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace tc {

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;

struct Params {
    bool repair_orientation = true;
    int polish_iterations = 0;
    bool remove_geometric_duplicates = false;
    double weld_tolerance = 1e-5;
    double crease_angle = 30.0;
    double consistency_threshold = 0.002;
    bool fill_holes = true;
    int max_hole_edges = 128;
    double max_hole_diagonal = 0.05;
    bool bridge_cracks = true;
    int bridge_max_edges = 16;
    double bridge_max_diagonal = 0.012;
    double bridge_radius = 0.0030;
    double bridge_depth = 0.0025;
    double bridge_normal_dot = 0.3;
    int bridge_passes = 2;
    double bridge_tangent_dot = -2.0;   // enhanced: reject bridge triangles steeper than this vs face/smooth normal
    double bridge_side_ratio = 0.25;    // enhanced: partner must lie opposite the boundary edge
    bool converge = false;              // run hole-fill / bridge to a fixed point (true idempotence)
    bool weld_input = false;            // merge identical position+colour vertices (restores welded topology on re-run)
    bool canonical_vertices = false;    // order vertices by position+colour (idempotent ordering)
    bool fast = true;                   // radix sorts / spatial grid / OpenMP
    int threads = 0;                    // 0 = auto (max hardware threads)
    std::string profile = "v4";
};

struct ColorMeta {
    int componentType = 5126;
    int width = 3;            // VEC3/VEC4
    bool normalized = false;
};

struct Mesh {
    u32 V = 0;
    std::vector<float> pos;       // 3*V
    std::vector<float> nor;       // 3*V
    std::vector<u8> col;          // V * colorStride bytes
    ColorMeta colmeta;
    std::vector<float> face_src_n; // optional 3*F: per-face sum of input corner normals (before weld)
    std::vector<u32> idx;         // 3*F
    size_t colorStride() const { return (size_t)colorBytesPerChannel() * (size_t)colmeta.width; }
    size_t colorBytesPerChannel() const;
};

struct StageTime {
    std::string name;
    double seconds = 0.0;
};

struct GlbSource {
    std::string json_text;        // untouched doc copy is kept internally by the GLB reader/writer
    std::vector<u8> file;
};

struct Stats {
    std::map<std::string, std::string> json; // flattened diagnostic strings / json fragments
    std::vector<StageTime> stages;
    double clean_seconds = 0.0;
    size_t input_faces = 0, input_vertices = 0;
    size_t output_faces = 0, output_vertices = 0;
    size_t degenerate_removed = 0, index_duplicates_removed = 0, geometric_duplicates_removed = 0, unused_removed = 0;
    size_t holes_filled = 0, hole_faces_added = 0, hole_vertices_added = 0;
    size_t bridge_faces_added = 0, bridge_passes_run = 0;
    size_t welded_vertices_merged = 0;
    long long remaining_conflicts = -1;
    size_t smoothing_groups = 0;
    size_t vertices_after_split = 0;
    double normal_min_len = 0.0, normal_max_len = 0.0;
    std::string hole_fill_stats_json;
    std::string bridge_stats_json;
    std::string winding_stats_json;
    std::string extra_json;
};

// Throws std::runtime_error on invalid GLB / unsupported data.
Mesh read_glb(const std::filesystem::path& path, std::string& doc_json, std::vector<u8>& binary);
void clean_mesh(Mesh& m, const Params& p, Stats& st);
void write_glb(const std::filesystem::path& path, const std::string& src_doc_json, const Mesh& m, Stats& st);

} // namespace tc
