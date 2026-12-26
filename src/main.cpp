#include "clean_core.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#endif

using namespace tc;

#ifdef _WIN32
static bool install_memory_guard(unsigned long long limit_bytes) {
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (!job) return false;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    info.ProcessMemoryLimit = (SIZE_T)limit_bytes;
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof(info))) { CloseHandle(job); return false; }
    if (!AssignProcessToJobObject(job, GetCurrentProcess())) { CloseHandle(job); return false; }
    return true; // handle intentionally kept for process lifetime
}
#endif

static double peak_rss_mib() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pmc, sizeof(pmc))) {
        return (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
    }
#endif
    return -1.0;
}

static void usage() {
    std::fprintf(stderr,
        "Usage: trellis_clean <input.glb> <output.glb> [options]\n"
        "  --profile v4|enhanced        behaviour profile (default enhanced)\n"
        "  --fast 0|1                   deterministic fast engine (radix/grid/OpenMP); default 1\n"
        "  --threads N                  OpenMP threads (0=auto, ignored when --fast 0)\n"
        "  --no-reorient --polish N --remove-geometric-duplicates\n"
        "  --weld-tolerance X --crease-angle X --consistency-threshold X\n"
        "  --no-hole-fill --max-hole-edges N --max-hole-diagonal X\n"
        "  --no-crack-bridge --bridge-max-edges N --bridge-max-diagonal X\n"
        "  --bridge-radius X --bridge-depth X --bridge-normal-dot X --bridge-passes N\n"
        "  --bridge-tangent-dot X --bridge-side-ratio X\n"
        "  --converge 0|1 --weld-input 0|1 --canonical-vertices 0|1\n"
        "  --no-converge --no-weld-input --no-canonical-vertices\n"
        "  --stats FILE                 write stats JSON (UTF-8, LF)\n"
        "  --quiet                      do not print stats JSON to stdout\n");
}

int main(int argc, char** argv) {
    if (argc < 3) { usage(); return 2; }
#ifdef _WIN32
    // Hard 8 GiB process memory guard (job object process-memory limit + post-run RSS check).
    if (!install_memory_guard(8ULL * 1024ULL * 1024ULL * 1024ULL)) {
        std::fprintf(stderr, "WARNING: could not install 8 GiB job-object guard; relying on post-run RSS check\n");
    }
#endif
    std::string in_path = argv[1], out_path = argv[2];
    Params pm;
    // Default profile = enhanced
    pm.profile = "enhanced";
    pm.fill_holes = true;
    pm.repair_orientation = true;
    pm.bridge_cracks = true;
    pm.fast = true;
    pm.threads = 0;
    pm.converge = true;
    pm.weld_input = true;
    pm.canonical_vertices = true;
    // conservative enhanced bridge defaults (tuned by CLI experiments)
    pm.bridge_max_edges = 16;
    pm.bridge_max_diagonal = 0.012;
    pm.bridge_radius = 0.0030;
    pm.bridge_depth = 0.0025;
    pm.bridge_normal_dot = 0.3;
    pm.bridge_passes = 8;
    pm.bridge_tangent_dot = -2.0;
    pm.bridge_side_ratio = 0.25;
    std::string stats_path;
    bool quiet = false;
    bool profile_explicit = false;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", name); std::exit(2); }
            return argv[++i];
        };
        if (a == "--profile") {
            std::string v = need("--profile");
            profile_explicit = true;
            if (v == "v4") {
                pm.profile = "v4";
                pm.converge = false; pm.weld_input = false; pm.canonical_vertices = false;
                pm.bridge_max_edges = 16; pm.bridge_max_diagonal = 0.012;
                pm.bridge_radius = 0.0030; pm.bridge_depth = 0.0025; pm.bridge_normal_dot = 0.3;
                pm.bridge_passes = 2; pm.bridge_tangent_dot = -2.0; pm.bridge_side_ratio = 0.25;
            } else if (v == "enhanced") {
                pm.profile = "enhanced";
                pm.converge = true; pm.weld_input = true; pm.canonical_vertices = true;
                pm.bridge_max_edges = 16; pm.bridge_max_diagonal = 0.012;
                pm.bridge_radius = 0.0030; pm.bridge_depth = 0.0025; pm.bridge_normal_dot = 0.3;
                pm.bridge_passes = 8; pm.bridge_tangent_dot = -2.0; pm.bridge_side_ratio = 0.25;
            } else { std::fprintf(stderr, "Unknown profile %s\n", v.c_str()); return 2; }
        }
        else if (a == "--fast") pm.fast = std::stoi(need("--fast")) != 0;
        else if (a == "--threads") pm.threads = std::stoi(need("--threads"));
        else if (a == "--no-reorient") pm.repair_orientation = false;
        else if (a == "--polish") pm.polish_iterations = std::stoi(need("--polish"));
        else if (a == "--remove-geometric-duplicates") pm.remove_geometric_duplicates = true;
        else if (a == "--weld-tolerance") pm.weld_tolerance = std::stod(need("--weld-tolerance"));
        else if (a == "--crease-angle") pm.crease_angle = std::stod(need("--crease-angle"));
        else if (a == "--consistency-threshold") pm.consistency_threshold = std::stod(need("--consistency-threshold"));
        else if (a == "--no-hole-fill") pm.fill_holes = false;
        else if (a == "--max-hole-edges") pm.max_hole_edges = std::stoi(need("--max-hole-edges"));
        else if (a == "--max-hole-diagonal") pm.max_hole_diagonal = std::stod(need("--max-hole-diagonal"));
        else if (a == "--no-crack-bridge") pm.bridge_cracks = false;
        else if (a == "--bridge-max-edges") pm.bridge_max_edges = std::stoi(need("--bridge-max-edges"));
        else if (a == "--bridge-max-diagonal") pm.bridge_max_diagonal = std::stod(need("--bridge-max-diagonal"));
        else if (a == "--bridge-radius") pm.bridge_radius = std::stod(need("--bridge-radius"));
        else if (a == "--bridge-depth") pm.bridge_depth = std::stod(need("--bridge-depth"));
        else if (a == "--bridge-normal-dot") pm.bridge_normal_dot = std::stod(need("--bridge-normal-dot"));
        else if (a == "--bridge-passes") pm.bridge_passes = std::stoi(need("--bridge-passes"));
        else if (a == "--bridge-tangent-dot") pm.bridge_tangent_dot = std::stod(need("--bridge-tangent-dot"));
        else if (a == "--bridge-side-ratio") pm.bridge_side_ratio = std::stod(need("--bridge-side-ratio"));
        else if (a == "--converge") pm.converge = std::stoi(need("--converge")) != 0;
        else if (a == "--no-converge") pm.converge = false;
        else if (a == "--weld-input") pm.weld_input = std::stoi(need("--weld-input")) != 0;
        else if (a == "--no-weld-input") pm.weld_input = false;
        else if (a == "--canonical-vertices") pm.canonical_vertices = std::stoi(need("--canonical-vertices")) != 0;
        else if (a == "--no-canonical-vertices") pm.canonical_vertices = false;
        else if (a == "--stats") stats_path = need("--stats");
        else if (a == "--quiet") quiet = true;
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else { std::fprintf(stderr, "Unknown option %s\n", a.c_str()); usage(); return 2; }
    }
    (void)profile_explicit;
    if (pm.crease_angle <= 0.0 || pm.crease_angle > 180.0) { std::fprintf(stderr, "crease_angle must be in (0,180]\n"); return 2; }
    if (pm.max_hole_edges < 3) { std::fprintf(stderr, "max_hole_edges must be >=3\n"); return 2; }
    if (!(pm.max_hole_diagonal > 0 && pm.max_hole_diagonal <= 1)) { std::fprintf(stderr, "max_hole_diagonal must be in (0,1]\n"); return 2; }
    if (pm.bridge_max_edges < 1 || !(pm.bridge_max_diagonal > 0 && pm.bridge_max_diagonal <= 1) || !(pm.bridge_radius > 0 && pm.bridge_radius <= 1)
        || !(pm.bridge_depth > 0 && pm.bridge_depth <= 1) || pm.bridge_normal_dot < -1 || pm.bridge_normal_dot > 1 || pm.bridge_passes < 1) {
        std::fprintf(stderr, "Invalid bridge parameters\n"); return 2;
    }
    if (std::filesystem::path(in_path).lexically_normal() == std::filesystem::path(out_path).lexically_normal()) {
        std::fprintf(stderr, "Choose a different output path; input is never overwritten\n"); return 2;
    }
    auto wall0 = std::chrono::high_resolution_clock::now();
    try {
        std::string doc; std::vector<u8> bin;
        Mesh m = read_glb(in_path, doc, bin);
        double read_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - wall0).count();
        auto clean0 = std::chrono::high_resolution_clock::now();
        Stats st;
        clean_mesh(m, pm, st);
        double clean_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - clean0).count();
        auto write0 = std::chrono::high_resolution_clock::now();
        std::filesystem::path op(out_path);
        if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());
        write_glb(op, doc, m, st);
        double write_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - write0).count();
        double wall_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - wall0).count();
        double rss = peak_rss_mib();
        if (rss > 8192.0) throw std::runtime_error("8 GiB memory guard exceeded");
        std::ostringstream o;
        o << "{\n";
        o << "  \"output\": \"" << std::filesystem::absolute(op).generic_string() << "\",\n";
        o << "  \"profile\": \"" << pm.profile << "\", \"fast\": " << (pm.fast ? "true" : "false") << ", \"threads\": " << (pm.fast ? pm.threads : 0) << ",\n";
        o << "  \"input_faces\": " << st.input_faces << ", \"input_vertices\": " << st.input_vertices << ",\n";
        o << "  \"output_faces\": " << st.output_faces << ", \"output_vertices\": " << st.output_vertices << ",\n";
        o << "  \"degenerate_faces_removed\": " << st.degenerate_removed << ", \"index_duplicate_faces_removed\": " << st.index_duplicates_removed
          << ", \"geometric_duplicate_faces_removed\": " << st.geometric_duplicates_removed << ", \"unused_vertices_removed\": " << st.unused_removed
          << ", \"welded_vertices_merged\": " << st.welded_vertices_merged << ",\n";
        o << "  \"hole_fill\": " << st.hole_fill_stats_json << ",\n";
        o << "  \"winding\": " << st.winding_stats_json << ",\n";
        o << "  \"crack_bridge\": " << st.bridge_stats_json << ",\n";
        if (!st.extra_json.empty()) o << "  " << st.extra_json << ",\n";
        o << "  \"remaining_edge_conflicts\": " << st.remaining_conflicts << ",\n";
        o << "  \"crease_angle\": " << pm.crease_angle << ", \"smoothing_groups\": " << st.smoothing_groups
          << ", \"vertices_after_normal_split\": " << st.vertices_after_split << ",\n";
        o << "  \"normal_min_length\": " << st.normal_min_len << ", \"normal_max_length\": " << st.normal_max_len << ",\n";
        o << "  \"stages\": {\n";
        for (size_t i = 0; i < st.stages.size(); ++i) {
            o << "    \"" << st.stages[i].name << "\": " << st.stages[i].seconds << (i + 1 < st.stages.size() ? "," : "") << "\n";
        }
        o << "  },\n";
        o << "  \"read_seconds\": " << read_s << ", \"clean_seconds\": " << clean_s << ", \"write_seconds\": " << write_s
          << ", \"wall_seconds\": " << wall_s << ", \"peak_rss_mib\": " << rss << "\n";
        o << "}\n";
        std::string out_stats = o.str();
        if (!stats_path.empty()) {
            std::ofstream sf(stats_path, std::ios::binary | std::ios::trunc);
            if (!sf) { std::fprintf(stderr, "Cannot write stats file %s\n", stats_path.c_str()); return 1; }
            sf.write(out_stats.data(), (std::streamsize)out_stats.size());
        }
        if (!quiet) std::fwrite(out_stats.data(), 1, out_stats.size(), stdout);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
