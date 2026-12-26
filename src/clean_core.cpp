// Native C++ implementation of the TRELLIS.2 GLB cleanup pipeline (v4-compatible + enhanced mode).
// Precise floating point only: no fast-math / reassociation.
#include "clean_core.hpp"
#include "stage3_safety.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tc {

// ============================================================================
// Timer helper
// ============================================================================
struct Timer {
    std::chrono::high_resolution_clock::time_point t0 = std::chrono::high_resolution_clock::now();
    double lap() {
        auto t1 = std::chrono::high_resolution_clock::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        t0 = t1;
        return s;
    }
};

static int g_threads = 0;
static size_t g_dbg_baseF = 0;
static bool g_fast = true;

static int num_threads() {
    if (!g_fast) return 1;
    if (g_threads > 0) return g_threads;
#ifdef _OPENMP
    // Cap automatic workers at 8: beyond that, memory-bound sorts and small
    // serial phases can be slowed by SMT/E-core oversubscription. --threads N
    // overrides this for explicit scaling experiments.
    int m = omp_get_max_threads();
    return m > 8 ? 8 : m;
#else
    return 1;
#endif
}

static void apply_threads() {
#ifdef _OPENMP
    omp_set_num_threads(num_threads());
#endif
}

// ============================================================================
// Minimal JSON value / parser / serializer
// ============================================================================
struct Json {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    std::string s;                 // STR value or NUM token
    std::vector<Json> a;           // ARR
    std::vector<std::pair<std::string, Json>> o; // OBJ (ordered)

    static Json null() { return Json(); }
    static Json boolean(bool v) { Json j; j.type = BOOL; j.b = v; return j; }
    static Json number(std::string raw) { Json j; j.type = NUM; j.s = std::move(raw); return j; }
    template <class T> static Json integer(T v) { return number(std::to_string((long long)v)); }
    static Json floating(double v) {
        char buf[64];
        auto res = std::to_chars(buf, buf + sizeof(buf), v);
        return number(std::string(buf, res.ptr));
    }
    static Json string(std::string v) { Json j; j.type = STR; j.s = std::move(v); return j; }
    static Json array() { Json j; j.type = ARR; return j; }
    static Json object() { Json j; j.type = OBJ; return j; }

    const Json* find(std::string_view key) const {
        if (type != OBJ) return nullptr;
        for (auto& kv : o) if (kv.first == key) return &kv.second;
        return nullptr;
    }
    Json* find_mut(std::string_view key) {
        if (type != OBJ) return nullptr;
        for (auto& kv : o) if (kv.first == key) return &kv.second;
        return nullptr;
    }
    void set(std::string key, Json val) {
        if (type != OBJ) { type = OBJ; o.clear(); }
        for (auto& kv : o) if (kv.first == key) { kv.second = std::move(val); return; }
        o.emplace_back(std::move(key), std::move(val));
    }
    void erase_key(std::string_view key) {
        if (type != OBJ) return;
        o.erase(std::remove_if(o.begin(), o.end(), [&](const auto& kv) { return kv.first == key; }), o.end());
    }
    bool is_number() const { return type == NUM; }
    long long as_i64() const { return std::stoll(s); }
    double as_f64() const { return std::stod(s); }
    bool as_bool() const { return type == BOOL ? b : false; }
    bool empty() const { return (type == ARR && a.empty()) || (type == OBJ && o.empty()) || type == NUL; }
};

struct JsonParser {
    std::string_view t;
    size_t p = 0;
    explicit JsonParser(std::string_view text) : t(text) {}
    [[noreturn]] void fail(const char* msg) { throw std::runtime_error(std::string("Invalid JSON: ") + msg); }
    void ws() {
        while (p < t.size() && (t[p] == ' ' || t[p] == '\t' || t[p] == '\r' || t[p] == '\n')) ++p;
    }
    Json parse() {
        ws();
        Json v = value();
        ws();
        if (p != t.size()) fail("trailing characters");
        return v;
    }
    Json value() {
        ws();
        if (p >= t.size()) fail("unexpected end");
        char c = t[p];
        if (c == '{') return object();
        if (c == '[') return array();
        if (c == '"') return Json::string(str());
        if (c == 't') { expect("true"); return Json::boolean(true); }
        if (c == 'f') { expect("false"); return Json::boolean(false); }
        if (c == 'n') { expect("null"); return Json::null(); }
        if (c == '-' || (c >= '0' && c <= '9')) return number();
        fail("unexpected token");
    }
    void expect(const char* lit) {
        size_t n = std::strlen(lit);
        if (t.substr(p, n) != lit) fail("bad literal");
        p += n;
    }
    std::string str() {
        if (t[p] != '"') fail("expected string");
        ++p;
        std::string out;
        while (p < t.size()) {
            char c = t[p++];
            if (c == '"') return out;
            if (c == '\\') {
                if (p >= t.size()) fail("bad escape");
                char e = t[p++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4 > t.size()) fail("bad \\u escape");
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = t[p++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= h - '0';
                            else if (h >= 'a' && h <= 'f') cp |= h - 'a' + 10;
                            else if (h >= 'A' && h <= 'F') cp |= h - 'A' + 10;
                            else fail("bad hex");
                        }
                        if (cp < 0x80) out.push_back((char)cp);
                        else if (cp < 0x800) { out.push_back((char)(0xC0 | (cp >> 6))); out.push_back((char)(0x80 | (cp & 0x3F))); }
                        else { out.push_back((char)(0xE0 | (cp >> 12))); out.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); out.push_back((char)(0x80 | (cp & 0x3F))); }
                        break;
                    }
                    default: fail("unknown escape");
                }
            } else {
                out.push_back(c);
            }
        }
        fail("unterminated string");
    }
    Json number() {
        size_t s0 = p;
        if (t[p] == '-') ++p;
        while (p < t.size() && ((t[p] >= '0' && t[p] <= '9') || t[p] == '.' || t[p] == 'e' || t[p] == 'E' || t[p] == '+' || t[p] == '-')) ++p;
        return Json::number(std::string(t.substr(s0, p - s0)));
    }
    Json object() {
        ++p;
        Json j = Json::object();
        ws();
        if (p < t.size() && t[p] == '}') { ++p; return j; }
        while (true) {
            ws();
            std::string k = str();
            ws();
            if (p >= t.size() || t[p] != ':') fail("expected ':'");
            ++p;
            Json v = value();
            j.o.emplace_back(std::move(k), std::move(v));
            ws();
            if (p >= t.size()) fail("unterminated object");
            if (t[p] == ',') { ++p; continue; }
            if (t[p] == '}') { ++p; return j; }
            fail("expected ',' or '}'");
        }
    }
    Json array() {
        ++p;
        Json j = Json::array();
        ws();
        if (p < t.size() && t[p] == ']') { ++p; return j; }
        while (true) {
            j.a.push_back(value());
            ws();
            if (p >= t.size()) fail("unterminated array");
            if (t[p] == ',') { ++p; continue; }
            if (t[p] == ']') { ++p; return j; }
            fail("expected ',' or ']'");
        }
    }
};

static void json_escape(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else out.push_back((char)c);
        }
    }
    out.push_back('"');
}

static void json_write(std::string& out, const Json& j) {
    switch (j.type) {
        case Json::NUL: out += "null"; break;
        case Json::BOOL: out += j.b ? "true" : "false"; break;
        case Json::NUM: out += j.s; break;
        case Json::STR: json_escape(out, j.s); break;
        case Json::ARR:
            out.push_back('[');
            for (size_t i = 0; i < j.a.size(); ++i) { if (i) out.push_back(','); json_write(out, j.a[i]); }
            out.push_back(']');
            break;
        case Json::OBJ:
            out.push_back('{');
            for (size_t i = 0; i < j.o.size(); ++i) {
                if (i) out.push_back(',');
                json_escape(out, j.o[i].first);
                out.push_back(':');
                json_write(out, j.o[i].second);
            }
            out.push_back('}');
            break;
    }
}

// ============================================================================
// Radix sort of (u64 key, u32 payload), stable
// ============================================================================
static void radix_sort_u64(std::vector<u64>& keys, std::vector<u32>& vals) {
    const size_t n = keys.size();
    if (n <= 1) return;
    int T = 1;
#ifdef _OPENMP
    if (g_fast && n >= 200000) T = std::max(1, omp_get_max_threads());
#endif
    u64 orall = 0;
    for (size_t i = 0; i < n; ++i) orall |= keys[i];
    int hb = 0;
    for (u64 v = orall; v; v >>= 1) ++hb;
    // LSD radix passes: the stable sorted order is independent of digit width; choosing 17-bit
    // digits for 33..51-bit key sets cuts 4 passes to 3 with identical ordering.
    int BITS, passes;
    if (hb <= 16) { BITS = 16; passes = 1; }
    else if (hb <= 32) { BITS = 16; passes = 2; }
    else if (hb <= 48) { BITS = 16; passes = 3; }
    else if (hb <= 51) { BITS = 17; passes = 3; }
    else { BITS = 16; passes = 4; }
    const u32 NB = 1u << BITS;
    const u64 MASK = (u64)NB - 1;
    if (T > 1) {
        std::vector<u64> tk(n);
        std::vector<u32> tv(n);
        std::vector<u32> hist((size_t)T * NB);
        size_t chunk = (n + (size_t)T - 1) / (size_t)T;
        #pragma omp parallel num_threads(T)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            size_t s = std::min(n, (size_t)tid * chunk);
            size_t e = std::min(n, (size_t)(tid + 1) * chunk);
            for (int pass = 0; pass < passes; ++pass) {
                int shift = pass * BITS;
                u32* myh = &hist[(size_t)tid * NB];
                std::fill(myh, myh + NB, 0u);
                for (size_t i = s; i < e; ++i) ++myh[(keys[i] >> shift) & MASK];
                #pragma omp barrier
                #pragma omp single
                {
                    u32 off = 0;
                    for (u32 b = 0; b < NB; ++b) {
                        u32 sum = 0;
                        for (int t = 0; t < T; ++t) sum += hist[(size_t)t * NB + b];
                        u32 cur = off;
                        for (int t = 0; t < T; ++t) {
                            u32 c = hist[(size_t)t * NB + b];
                            hist[(size_t)t * NB + b] = cur;
                            cur += c;
                        }
                        off += sum;
                    }
                }
                #pragma omp barrier
                for (size_t i = s; i < e; ++i) {
                    int b = (int)((keys[i] >> shift) & MASK);
                    u32 pos = myh[b]++;
                    tk[pos] = keys[i];
                    tv[pos] = vals[i];
                }
                #pragma omp barrier
                #pragma omp single
                {
                    keys.swap(tk);
                    vals.swap(tv);
                }
                #pragma omp barrier
            }
        }
        return;
    }
    std::vector<u64> tk(n);
    std::vector<u32> tv(n);
    std::vector<u32> cnt(NB);
    for (int pass = 0; pass < passes; ++pass) {
        int shift = pass * BITS;
        std::fill(cnt.begin(), cnt.end(), 0);
        for (size_t i = 0; i < n; ++i) ++cnt[(keys[i] >> shift) & MASK];
        u32 sum = 0;
        for (u32 b = 0; b < NB; ++b) { u32 c = cnt[b]; cnt[b] = sum; sum += c; }
        for (size_t i = 0; i < n; ++i) {
            u32 pos = cnt[(keys[i] >> shift) & MASK]++;
            tk[pos] = keys[i];
            tv[pos] = vals[i];
        }
        keys.swap(tk); vals.swap(tv);
    }
}

static void sort_u64_pairs(std::vector<u64>& keys, std::vector<u32>& vals, bool fast) {
    if (keys.size() <= 1) return;
    if (fast) {
        radix_sort_u64(keys, vals);
    } else {
        std::vector<u32> ord(keys.size());
        std::iota(ord.begin(), ord.end(), 0u);
        std::stable_sort(ord.begin(), ord.end(), [&](u32 a, u32 b) { return keys[a] < keys[b]; });
        std::vector<u64> nk(keys.size());
        std::vector<u32> nv(keys.size());
        for (size_t i = 0; i < ord.size(); ++i) { nk[i] = keys[ord[i]]; nv[i] = vals[ord[i]]; }
        keys.swap(nk); vals.swap(nv);
    }
}

// ============================================================================
// GLB reader / writer
// ============================================================================
size_t Mesh::colorBytesPerChannel() const {
    switch (colmeta.componentType) {
        case 5120: case 5121: return 1;
        case 5122: case 5123: return 2;
        case 5124: case 5125: case 5126: return 4;
        default: throw std::runtime_error("Unsupported color componentType");
    }
}

static std::vector<u8> read_file_bytes(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open file: " + path.string());
    std::streamsize sz = f.tellg();
    if (sz < 0) throw std::runtime_error("Cannot stat file: " + path.string());
    f.seekg(0, std::ios::beg);
    std::vector<u8> buf((size_t)sz);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(buf.data()), sz)) throw std::runtime_error("Read failed: " + path.string());
    return buf;
}

static bool get_json_int(const Json& obj, const char* key, long long& out) {
    const Json* v = obj.find(key);
    if (!v || v->type != Json::NUM) return false;
    out = v->as_i64();
    return true;
}

struct AccessorView {
    const u8* base = nullptr;
    size_t count = 0;
    size_t stride = 0;
    size_t row_bytes = 0;
    int ct = 0;
    int width = 0;
    std::string type;
    bool normalized = false;
};

static AccessorView checked_accessor(const Json& doc, const std::vector<u8>& bin, long long index) {
    const Json* accs = doc.find("accessors");
    const Json* views = doc.find("bufferViews");
    if (!accs || accs->type != Json::ARR || !views || views->type != Json::ARR) throw std::runtime_error("GLB lacks bufferViews or accessors");
    if (index < 0 || (size_t)index >= accs->a.size()) throw std::runtime_error("Accessor index out of range");
    const Json& acc = accs->a[(size_t)index];
    if (acc.type != Json::OBJ || !acc.find("bufferView")) throw std::runtime_error("Accessor has no bufferView");
    if (acc.find("sparse") && acc.find("sparse")->type != Json::NUL) throw std::runtime_error("Sparse accessors are unsupported");
    const Json* tv = acc.find("type");
    const Json* ctv = acc.find("componentType");
    if (!tv || tv->type != Json::STR || !ctv || ctv->type != Json::NUM) throw std::runtime_error("Invalid accessor type");
    std::string type = tv->s;
    int width = 0;
    if (type == "SCALAR") width = 1; else if (type == "VEC2") width = 2; else if (type == "VEC3") width = 3; else if (type == "VEC4") width = 4;
    else throw std::runtime_error("Unknown accessor type");
    int ct = (int)ctv->as_i64();
    int itemsize = 0;
    switch (ct) { case 5120: case 5121: itemsize = 1; break; case 5122: case 5123: itemsize = 2; break; case 5124: case 5125: case 5126: itemsize = 4; break; default: throw std::runtime_error("Unknown accessor componentType"); }
    bool normalized = false;
    if (const Json* nv = acc.find("normalized")) {
        if (nv->type == Json::BOOL) normalized = nv->b;
        else if (!(nv->type == Json::NUM && nv->as_i64() == 0)) throw std::runtime_error("Invalid accessor normalized flag");
    }
    if (ct == 5126 && normalized) throw std::runtime_error("Float accessor cannot be marked normalized");
    long long count = 0;
    if (!get_json_int(acc, "count", count) || count < 0) throw std::runtime_error("Accessor count must be a non-negative integer");
    long long view_i = 0;
    if (!get_json_int(acc, "bufferView", view_i) || view_i < 0 || (size_t)view_i >= views->a.size()) throw std::runtime_error("Accessor bufferView out of range");
    const Json& view = views->a[(size_t)view_i];
    long long vbuf = 0, voff = 0, vlen = 0, aoff = 0;
    if (view.type != Json::OBJ || !get_json_int(view, "buffer", vbuf) || vbuf != 0) throw std::runtime_error("Only accessors in embedded buffer 0 are supported");
    if (!get_json_int(view, "byteOffset", voff)) voff = 0;
    if (!get_json_int(view, "byteLength", vlen)) throw std::runtime_error("Invalid bufferView byteLength");
    if (!get_json_int(acc, "byteOffset", aoff)) aoff = 0;
    if (voff < 0 || vlen < 0 || aoff < 0) throw std::runtime_error("Invalid accessor/bufferView byte offsets");
    size_t stride = 0;
    if (const Json* bs = view.find("byteStride")) {
        if (bs->type != Json::NUL) { stride = (size_t)bs->as_i64(); } else stride = 0;
    } else stride = 0;
    size_t row_bytes = (size_t)itemsize * (size_t)width;
    if (stride == 0) stride = row_bytes;
    if (stride < row_bytes) throw std::runtime_error("bufferView byteStride is smaller than one element");
    if ((size_t)voff + (size_t)vlen > bin.size()) throw std::runtime_error("Accessor reads beyond its bufferView or the BIN chunk");
    if (count > 0) {
        size_t end = (size_t)aoff + (size_t)(count - 1) * stride + row_bytes;
        if (end > (size_t)vlen) throw std::runtime_error("Accessor reads beyond its bufferView or the BIN chunk");
    }
    AccessorView v;
    v.base = bin.data() + (size_t)voff + (size_t)aoff;
    v.count = (size_t)count; v.stride = stride; v.row_bytes = row_bytes; v.ct = ct; v.width = width; v.type = type; v.normalized = normalized;
    return v;
}

static float read_f32(const u8* p) { float v; std::memcpy(&v, p, 4); return v; }
static u32 read_u32(const u8* p) { u32 v; std::memcpy(&v, p, 4); return v; }
static uint16_t read_u16(const u8* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

Mesh read_glb(const std::filesystem::path& path, std::string& doc_json, std::vector<u8>& binary) {
    std::vector<u8> raw = read_file_bytes(path);
    if (raw.size() < 20) throw std::runtime_error("Truncated GLB: file is shorter than 20 bytes");
    u32 magic, version, length;
    std::memcpy(&magic, raw.data(), 4); std::memcpy(&version, raw.data() + 4, 4); std::memcpy(&length, raw.data() + 8, 4);
    if (magic != 0x46546C67u || version != 2) throw std::runtime_error("Not a GLB 2.0 file");
    if (length != raw.size()) throw std::runtime_error("GLB header length does not match file size");
    std::vector<std::pair<u32, size_t>> chunks; // kind, payload offset
    std::vector<u32> clen;
    size_t pos = 12;
    while (pos < length) {
        if (pos + 8 > length) throw std::runtime_error("Truncated GLB chunk header");
        u32 sz, kind; std::memcpy(&sz, raw.data() + pos, 4); std::memcpy(&kind, raw.data() + pos + 4, 4);
        if (sz % 4 != 0 || (size_t)sz > length - pos - 8) throw std::runtime_error("GLB chunk is unaligned or extends beyond the file");
        chunks.push_back({kind, pos + 8}); clen.push_back(sz);
        pos += 8 + sz;
    }
    if (pos != length || chunks.empty() || chunks[0].first != 0x4E4F534Au) throw std::runtime_error("GLB must begin with a JSON chunk and end at declared length");
    size_t js_len = clen[0];
    while (js_len > 0) { u8 c = raw[chunks[0].second + js_len - 1]; if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == 0) --js_len; else break; }
    doc_json.assign(reinterpret_cast<const char*>(raw.data() + chunks[0].second), js_len);
    Json doc;
    try { JsonParser parser(doc_json); doc = parser.parse(); }
    catch (const std::exception& e) { throw std::runtime_error(std::string("Invalid GLB JSON: ") + e.what()); }
    if (doc.type != Json::OBJ) throw std::runtime_error("GLB JSON root must be an object");
    int bins = 0;
    for (size_t i = 1; i < chunks.size(); ++i) {
        if (chunks[i].first == 0x004E4942u) {
            ++bins;
            binary.assign(raw.begin() + chunks[i].second, raw.begin() + chunks[i].second + clen[i]);
        }
    }
    if (bins > 1) throw std::runtime_error("GLB has more than one BIN chunk");
    // Validation
    const Json* asset = doc.find("asset");
    if (!asset || asset->type != Json::OBJ) throw std::runtime_error("GLB asset must be an object");
    const Json* av = asset->find("version");
    if (!av || av->type != Json::STR || av->s.rfind("2.", 0) != 0) throw std::runtime_error("GLB asset.version must be 2.x");
    for (const char* k : {"extensionsUsed", "extensionsRequired"}) {
        const Json* v = doc.find(k);
        if (v && !v->empty()) throw std::runtime_error(std::string("Unsupported GLB ") + k + ": refusing to discard extensions");
    }
    for (const char* k : {"textures", "images", "samplers", "skins", "animations", "cameras"}) {
        const Json* v = doc.find(k);
        if (v && !v->empty()) throw std::runtime_error(std::string("Unsupported GLB data '") + k + "': refusing to discard embedded assets");
    }
    const Json* buffers = doc.find("buffers");
    if (!buffers || buffers->type != Json::ARR || buffers->a.size() != 1) throw std::runtime_error("Expected exactly one embedded GLB buffer");
    const Json& buf = buffers->a[0];
    if (buf.type != Json::OBJ || buf.find("uri")) throw std::runtime_error("External buffer URIs are not supported");
    long long declared = 0;
    if (!get_json_int(buf, "byteLength", declared) || declared < 0 || binary.empty() || binary.size() < (size_t)declared || binary.size() - (size_t)declared >= 4)
        throw std::runtime_error("GLB BIN chunk is missing, truncated, or larger than the declared buffer length");
    const Json* views = doc.find("bufferViews");
    const Json* accs = doc.find("accessors");
    if (!views || views->type != Json::ARR || !accs || accs->type != Json::ARR) throw std::runtime_error("GLB lacks bufferViews or accessors");
    const Json* meshes = doc.find("meshes");
    if (!meshes || meshes->type != Json::ARR || meshes->a.size() != 1 || meshes->a[0].type != Json::OBJ) throw std::runtime_error("Expected exactly one mesh");
    const Json* prims = meshes->a[0].find("primitives");
    if (!prims || prims->type != Json::ARR || prims->a.size() != 1 || prims->a[0].type != Json::OBJ) throw std::runtime_error("Expected exactly one mesh primitive");
    const Json& prim = prims->a[0];
    long long mode = 4;
    if (prim.find("mode")) { if (!get_json_int(prim, "mode", mode)) throw std::runtime_error("Invalid primitive mode"); }
    if (mode != 4) throw std::runtime_error("Only TRIANGLES primitives (mode 4) are supported");
    if (!prim.find("indices")) throw std::runtime_error("Primitive must be indexed");
    const Json* attrs = prim.find("attributes");
    if (!attrs || attrs->type != Json::OBJ) throw std::runtime_error("Primitive must have attributes");
    if (attrs->o.size() != 3 || !attrs->find("POSITION") || !attrs->find("NORMAL") || !attrs->find("COLOR_0"))
        throw std::runtime_error("Primitive must have exactly POSITION, NORMAL and COLOR_0 attributes");
    for (const char* forb : {"targets", "extensions"}) {
        const Json* v = prim.find(forb);
        if (v && !v->empty()) throw std::runtime_error(std::string("Primitive.") + forb + " is unsupported; refusing to discard it");
    }
    long long a_pos = 0, a_nor = 0, a_col = 0, a_idx = 0;
    auto read_acc_index = [](const Json& j) -> long long {
        if (j.type != Json::NUM) throw std::runtime_error("Invalid accessor reference");
        return j.as_i64();
    };
    a_pos = read_acc_index(*attrs->find("POSITION"));
    a_nor = read_acc_index(*attrs->find("NORMAL"));
    a_col = read_acc_index(*attrs->find("COLOR_0"));
    a_idx = read_acc_index(*prim.find("indices"));
    AccessorView vp = checked_accessor(doc, binary, a_pos);
    AccessorView vn = checked_accessor(doc, binary, a_nor);
    AccessorView vc = checked_accessor(doc, binary, a_col);
    AccessorView vi = checked_accessor(doc, binary, a_idx);
    if (vp.type != "VEC3" || vn.type != "VEC3" || (vc.type != "VEC3" && vc.type != "VEC4")) throw std::runtime_error("POSITION/NORMAL must be VEC3 and COLOR_0 must be VEC3 or VEC4");
    if (vp.ct != 5126 || vn.ct != 5126) throw std::runtime_error("POSITION and NORMAL must use float32 components");
    if (vp.count != vn.count || vp.count != vc.count) throw std::runtime_error("Position, normal and color accessor counts must match");
    if (vi.type != "SCALAR" || (vi.ct != 5121 && vi.ct != 5123 && vi.ct != 5125)) throw std::runtime_error("Indices must be an unsigned integer SCALAR accessor");
    if (vi.count % 3 != 0) throw std::runtime_error("Index count is not divisible by 3");
    if (vi.count == 0) throw std::runtime_error("Mesh has no triangles");
    Mesh m;
    m.V = (u32)vp.count;
    m.pos.resize((size_t)m.V * 3);
    m.nor.resize((size_t)m.V * 3);
    for (u32 i = 0; i < m.V; ++i) {
        const u8* p = vp.base + (size_t)i * vp.stride;
        const u8* n = vn.base + (size_t)i * vn.stride;
        for (int k = 0; k < 3; ++k) { m.pos[(size_t)i * 3 + k] = read_f32(p + 4 * k); m.nor[(size_t)i * 3 + k] = read_f32(n + 4 * k); }
        if (!std::isfinite(m.pos[(size_t)i * 3]) || !std::isfinite(m.pos[(size_t)i * 3 + 1]) || !std::isfinite(m.pos[(size_t)i * 3 + 2])) throw std::runtime_error("POSITION contains non-finite values");
        if (!std::isfinite(m.nor[(size_t)i * 3]) || !std::isfinite(m.nor[(size_t)i * 3 + 1]) || !std::isfinite(m.nor[(size_t)i * 3 + 2])) throw std::runtime_error("NORMAL contains non-finite values");
    }
    m.colmeta.componentType = vc.ct; m.colmeta.width = vc.width; m.colmeta.normalized = vc.normalized;
    size_t cstride = m.colorStride();
    if (vc.row_bytes != cstride) throw std::runtime_error("Unexpected color row size");
    m.col.resize((size_t)m.V * cstride);
    for (u32 i = 0; i < m.V; ++i) std::memcpy(&m.col[(size_t)i * cstride], vc.base + (size_t)i * vc.stride, cstride);
    if (vc.ct == 5126) {
        size_t nch = (size_t)m.V * vc.width;
        for (size_t i = 0; i < nch; ++i) { float f; std::memcpy(&f, &m.col[i * 4], 4); if (!std::isfinite(f)) throw std::runtime_error("COLOR_0 contains non-finite values"); }
    }
    size_t F = vi.count / 3;
    m.idx.resize(F * 3);
    for (size_t i = 0; i < F * 3; ++i) {
        const u8* p = vi.base + i * vi.stride;
        u32 val;
        if (vi.ct == 5121) val = *p;
        else if (vi.ct == 5123) val = read_u16(p);
        else val = read_u32(p);
        if (val >= m.V) throw std::runtime_error("Mesh index is outside POSITION bounds");
        m.idx[i] = val;
    }
    return m;
}

static void append_aligned(std::vector<u8>& chunks, std::vector<Json>& views, std::vector<Json>& accs,
                           const void* data, size_t nbytes, size_t count, const char* type, int component,
                           bool normalized, int target, bool has_minmax, const std::vector<double>& mn, const std::vector<double>& mx) {
    size_t offset = chunks.size();
    chunks.insert(chunks.end(), (const u8*)data, (const u8*)data + nbytes);
    while (chunks.size() % 4) chunks.push_back(0);
    Json view = Json::object();
    view.set("buffer", Json::integer(0));
    view.set("byteOffset", Json::integer(offset));
    view.set("byteLength", Json::integer(nbytes));
    view.set("target", Json::integer(target));
    views.push_back(std::move(view));
    Json acc = Json::object();
    acc.set("bufferView", Json::integer(views.size() - 1));
    acc.set("componentType", Json::integer(component));
    acc.set("count", Json::integer(count));
    acc.set("type", Json::string(type));
    if (normalized) acc.set("normalized", Json::boolean(true));
    if (has_minmax) {
        Json jmin = Json::array(), jmax = Json::array();
        for (double v : mn) jmin.a.push_back(Json::floating(v));
        for (double v : mx) jmax.a.push_back(Json::floating(v));
        acc.set("min", std::move(jmin));
        acc.set("max", std::move(jmax));
    }
    accs.push_back(std::move(acc));
}

void write_glb(const std::filesystem::path& path, const std::string& src_doc_json, const Mesh& m, Stats& st) {
    (void)st;
    auto wpnow = []() { return std::chrono::duration<double>(std::chrono::high_resolution_clock::now().time_since_epoch()).count(); };
    double wpt = wpnow();
    auto wmark = [&](const char* nm) { double t = wpnow(); if (std::getenv("TC_PROF")) std::fprintf(stderr, "  [write] %s %.4f%c", nm, t - wpt, 10); wpt = t; };
    Json doc = JsonParser(src_doc_json).parse();
    Json* meshes_j = doc.find_mut("meshes");
    Json* prims = (meshes_j && meshes_j->type == Json::ARR && !meshes_j->a.empty()) ? meshes_j->a[0].find_mut("primitives") : nullptr;
    if (!prims || prims->type != Json::ARR || prims->a.size() != 1) throw std::runtime_error("Invalid doc when writing");
    // Preserve everything except bufferViews/accessors; drop old bufferViews/accessors.
    Json new_views = Json::array(), new_accs = Json::array();
    std::vector<u8> chunks;
    chunks.reserve((size_t)m.V * 36 + (size_t)m.idx.size() * 4 + 64);
    float mn[3] = {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
    float mx[3] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
    for (u32 i = 0; i < m.V; ++i) for (int k = 0; k < 3; ++k) { float v = m.pos[(size_t)i * 3 + k]; mn[k] = std::min(mn[k], v); mx[k] = std::max(mx[k], v); }
    append_aligned(chunks, new_views.a, new_accs.a, m.pos.data(), m.pos.size() * 4, m.V, "VEC3", 5126, false, 34962, true, {mn[0], mn[1], mn[2]}, {mx[0], mx[1], mx[2]});
    long long idx_pos = (long long)new_accs.a.size();
    append_aligned(chunks, new_views.a, new_accs.a, m.nor.data(), m.nor.size() * 4, m.V, "VEC3", 5126, false, 34962, false, {}, {});
    long long idx_nor = (long long)new_accs.a.size();
    append_aligned(chunks, new_views.a, new_accs.a, m.col.data(), m.col.size(), m.V,
                   m.colmeta.width == 4 ? "VEC4" : "VEC3", m.colmeta.componentType, m.colmeta.normalized, 34962, false, {}, {});
    long long idx_col = (long long)new_accs.a.size();
    bool use16 = m.V <= 65535;
    if (use16) {
        std::vector<uint16_t> io(m.idx.size());
        for (size_t i = 0; i < m.idx.size(); ++i) io[i] = (uint16_t)m.idx[i];
        append_aligned(chunks, new_views.a, new_accs.a, io.data(), io.size() * 2, io.size(), "SCALAR", 5123, false, 34963, false, {}, {});
    } else {
        append_aligned(chunks, new_views.a, new_accs.a, m.idx.data(), m.idx.size() * 4, m.idx.size(), "SCALAR", 5125, false, 34963, false, {}, {});
    }
    long long idx_ind = (long long)new_accs.a.size() - 1;
    wmark("chunks");
    Json& prim = prims->a[0];
    Json attrs = Json::object();
    attrs.set("POSITION", Json::integer(idx_pos > 0 ? idx_col - 2 : 0));
    // indices are sequential: pos=0, nor=1, col=2, indices=3 (before adding any doc accessors; we reset arrays)
    attrs.set("POSITION", Json::integer(0));
    attrs.set("NORMAL", Json::integer(1));
    attrs.set("COLOR_0", Json::integer(2));
    prim.set("attributes", std::move(attrs));
    prim.set("indices", Json::integer(3));
    prim.set("mode", Json::integer(4));
    (void)idx_pos; (void)idx_nor; (void)idx_col; (void)idx_ind;
    doc.set("bufferViews", std::move(new_views));
    doc.set("accessors", std::move(new_accs));
    // generator marker
    Json* asset = doc.find_mut("asset");
    if (!asset) { asset = nullptr; }
    if (asset) {
        std::string gen = asset->find("generator") && asset->find("generator")->type == Json::STR ? asset->find("generator")->s : "";
        const std::string writer = "trellis-native";
        if (gen.find(writer) == std::string::npos) {
            gen = gen.empty() ? writer : (gen + "; " + writer);
            asset->set("generator", Json::string(gen));
        }
    }
    // buffer
    Json bufs = Json::array();
    Json buf = Json::object();
    buf.set("byteLength", Json::integer(chunks.size()));
    bufs.a.push_back(std::move(buf));
    doc.set("buffers", std::move(bufs));
    std::string js;
    js.reserve(chunks.size() / 2 + 1024);
    json_write(js, doc);
    wmark("json");
    while (js.size() % 4) js.push_back(' ');
    while (chunks.size() % 4) chunks.push_back(0);
    u64 total = 12 + 8 + js.size() + 8 + chunks.size();
    FILE* f = _wfopen(path.c_str(), L"wb");
    if (!f) throw std::runtime_error("Cannot write output file: " + path.string());
    u32 magic = 0x46546C67u, version = 2, len32 = (u32)total, jl = (u32)js.size(), jt = 0x4E4F534Au, bl = (u32)chunks.size(), bt = 0x004E4942u;
    u8 hdr[12 + 8 + 8];
    std::memcpy(hdr, &magic, 4); std::memcpy(hdr + 4, &version, 4); std::memcpy(hdr + 8, &len32, 4);
    std::memcpy(hdr + 12, &jl, 4); std::memcpy(hdr + 16, &jt, 4);
    std::memcpy(hdr + 20, &bl, 4); std::memcpy(hdr + 24, &bt, 4);
    // Header, JSON, then BIN chunk header before binary payload.
    bool ok = std::fwrite(hdr, 1, 20, f) == 20 && (js.empty() || std::fwrite(js.data(), 1, js.size(), f) == js.size());
    if (ok) {
        u8 bhdr[8]; std::memcpy(bhdr, &bl, 4); std::memcpy(bhdr + 4, &bt, 4);
        ok = std::fwrite(bhdr, 1, 8, f) == 8;
    }
    if (ok && !chunks.empty()) ok = std::fwrite(chunks.data(), 1, chunks.size(), f) == chunks.size();
    wmark("fwrite");
    if (std::fclose(f) != 0) ok = false;
    wmark("close");
    if (!ok) throw std::runtime_error("Write failed: " + path.string());
}

// ============================================================================
// Edge table
// ============================================================================
struct EdgeTable {
    std::vector<u64> ukey;       // unique sorted keys
    std::vector<u32> start;      // run start in he_order
    std::vector<u32> count;
    std::vector<u32> he_order;   // halfedge ids grouped by edge key, stable within run
    std::vector<u32> edge_of_he; // 3F
};

static inline u64 edge_key(u32 a, u32 b) {
    u32 lo = a < b ? a : b, hi = a < b ? b : a;
    return ((u64)lo << 32) | (u64)hi;
}

static void build_edge_table(const std::vector<u32>& idx, EdgeTable& et, bool fast) {
    const size_t F = idx.size() / 3;
    const size_t H = F * 3;
    u32 maxv = 0;
    for (size_t f = 0; f < F; ++f) {
        u32 a = idx[f * 3], b = idx[f * 3 + 1], c = idx[f * 3 + 2];
        u32 m = a > b ? a : b; if (c > m) m = c;
        if (m > maxv) maxv = m;
    }
    // When all vertex ids fit in 24 bits, (lo<<24|hi) order equals (lo<<32|hi) order and needs
    // only 3 radix digits instead of 4, with identical stable sorting of equal edge keys.
    const bool compact = maxv < (1u << 24);
    std::vector<u64> keys(H);
    #pragma omp parallel for schedule(static) if(g_fast && F > 200000)
    for (i64 fi = 0; fi < (i64)F; ++fi) {
        size_t f = (size_t)fi;
        u32 a = idx[f * 3], b = idx[f * 3 + 1], c = idx[f * 3 + 2];
        auto ek = [&](u32 x, u32 y) -> u64 {
            u32 lo = x < y ? x : y, hi = x < y ? y : x;
            return compact ? (((u64)lo << 24) | (u64)hi) : (((u64)lo << 32) | (u64)hi);
        };
        keys[f * 3] = ek(a, b);
        keys[f * 3 + 1] = ek(b, c);
        keys[f * 3 + 2] = ek(c, a);
    }
    std::vector<u32> ord(H);
    for (size_t i = 0; i < H; ++i) ord[i] = (u32)i;
    sort_u64_pairs(keys, ord, fast);
    auto expand = [&](u64 k) -> u64 {
        if (!compact) return k;
        return ((k >> 24) << 32) | (k & 0xFFFFFFULL);
    };
    // count unique edges
    size_t U = 0;
    for (size_t i = 0; i < H;) {
        size_t j = i + 1;
        while (j < H && keys[j] == keys[i]) ++j;
        ++U;
        i = j;
    }
    et.ukey.resize(U); et.start.resize(U); et.count.resize(U);
    et.he_order.resize(H); et.edge_of_he.resize(H);
    size_t u = 0;
    for (size_t i = 0; i < H;) {
        size_t j = i + 1;
        while (j < H && keys[j] == keys[i]) ++j;
        et.ukey[u] = expand(keys[i]);
        et.start[u] = (u32)i;
        et.count[u] = (u32)(j - i);
        for (size_t k = i; k < j; ++k) {
            et.he_order[k] = ord[k];
            et.edge_of_he[ord[k]] = (u32)u;
        }
        ++u;
        i = j;
    }
}

struct ConflictCounts { long long conflicts = 0, pairs = 0, nonmanifold = 0, boundary = 0, m_conflicts = 0, m_pairs = 0; };
static ConflictCounts count_conflicts(const std::vector<u32>& idx, const EdgeTable& et) {
    ConflictCounts cc;
    const size_t U = et.ukey.size();
    long long conf = 0, pairs = 0, nonman = 0, bound = 0, mconf = 0, mpairs = 0;
    #pragma omp parallel for schedule(static) reduction(+:conf,pairs,nonman,bound,mconf,mpairs) if(g_fast && U > 200000)
    for (i64 ei = 0; ei < (i64)U; ++ei) {
        size_t e = (size_t)ei;
        u32 c = et.count[e];
        if (c == 1) { ++bound; continue; }
        if (c > 2) ++nonman;
        u32 s = et.start[e];
        u32 dir_true = 0;
        for (u32 k = 0; k < c; ++k) {
            u32 he = et.he_order[s + k];
            u32 face = he / 3, loc = he - face * 3;
            u32 a = idx[he], b = idx[face * 3 + (loc == 2 ? 0 : loc + 1)];
            if (a < b) ++dir_true;
        }
        u64 ct = dir_true, cf = c - dir_true;
        conf += (long long)(ct * (ct - 1) / 2) + (long long)(cf * (cf - 1) / 2);
        pairs += (long long)c * (c - 1) / 2;
        if (c == 2) { ++mpairs; if (dir_true != 1) ++mconf; }
    }
    cc.conflicts = conf; cc.pairs = pairs; cc.nonmanifold = nonman; cc.boundary = bound;
    cc.m_conflicts = mconf; cc.m_pairs = mpairs;
    return cc;
}

// ============================================================================
// Color decode / encode helpers
// ============================================================================
static double decode_channel(const u8* row, int ch, const ColorMeta& meta) {
    if (meta.componentType == 5126) {
        float f; std::memcpy(&f, row + ch * 4, 4); return (double)f;
    }
    const size_t bpc = (meta.componentType == 5120 || meta.componentType == 5121) ? 1 : (meta.componentType == 5122 || meta.componentType == 5123 ? 2 : 4);
    const u8* p = row + (size_t)ch * bpc;
    switch (meta.componentType) {
        case 5121: return (double)(*p);
        case 5123: { uint16_t v; std::memcpy(&v, p, 2); return (double)v; }
        case 5125: { u32 v; std::memcpy(&v, p, 4); return (double)v; }
        case 5120: return (double)(*(const int8_t*)p);
        case 5122: { int16_t v; std::memcpy(&v, p, 2); return (double)v; }
        case 5124: { int32_t v; std::memcpy(&v, p, 4); return (double)v; }
    }
    return 0.0;
}
static double color_denom(const ColorMeta& meta) {
    switch (meta.componentType) {
        case 5126: return 1.0;
        case 5120: return 127.0; case 5121: return 255.0;
        case 5122: return 32767.0; case 5123: return 65535.0;
        case 5124: return 2147483647.0; case 5125: return 4294967295.0;
    }
    return 1.0;
}
static void encode_channel(u8* row, int ch, double val, const ColorMeta& meta) {
    if (meta.componentType == 5126) { float f = (float)val; std::memcpy(row + ch * 4, &f, 4); return; }
    double d = color_denom(meta);
    double scaled = std::nearbyint(val * d);
    const size_t bpc = (meta.componentType == 5120 || meta.componentType == 5121) ? 1 : (meta.componentType == 5122 || meta.componentType == 5123 ? 2 : 4);
    u8* p = row + (size_t)ch * bpc;
    if (meta.componentType == 5121) *p = (u8)std::clamp<long long>((long long)scaled, 0, 255);
    else if (meta.componentType == 5120) *(int8_t*)p = (int8_t)std::clamp<long long>((long long)scaled, -128, 127);
    else if (meta.componentType == 5123) { uint16_t v = (uint16_t)std::clamp<long long>((long long)scaled, 0, 65535); std::memcpy(p, &v, 2); }
    else if (meta.componentType == 5122) { int16_t v = (int16_t)std::clamp<long long>((long long)scaled, -32768, 32767); std::memcpy(p, &v, 2); }
    else if (meta.componentType == 5125) { u32 v = (u32)std::clamp<long long>((long long)scaled, 0, 4294967295LL); std::memcpy(p, &v, 4); }
    else if (meta.componentType == 5124) { int32_t v = (int32_t)std::clamp<long long>((long long)scaled, -2147483647LL, 2147483647LL); std::memcpy(p, &v, 4); }
}

static inline double rms_norm3(double x, double y, double z) { return std::sqrt(x * x + y * y + z * z); }

static void compute_weld_groups(const Mesh& m, double weld_tolerance, std::vector<u32>& welded, u32& ngroups, bool fast);
static void smooth_normals_welded(const std::vector<u32>& idx, const Mesh& m, const std::vector<u32>& welded, u32 ngroups, std::vector<float>& out_nor, bool geometric_fallback = false);
static void compute_canonical_normals(Mesh& m, double weld_tolerance, bool fast) {
    std::vector<u32> welded; u32 ng = 0;
    compute_weld_groups(m, weld_tolerance, welded, ng, fast);
    std::vector<float> out;
    smooth_normals_welded(m.idx, m, welded, ng, out, true);
    m.nor.swap(out);
}

// ============================================================================
// Hole fill (v3 algorithm)
// ============================================================================
struct U64Hash {
    size_t operator()(u64 x) const noexcept {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
        return (size_t)x;
    }
};
struct BEdge { u64 key; u32 u, v, face; };
struct BRec { u32 u, v, face; };
static void radix_sort_bedges(std::vector<BEdge>& v) {
    const size_t n = v.size();
    if (n <= 1) return;
    u32 maxv = 0;
    for (const auto& x : v) { if (x.u > maxv) maxv = x.u; if (x.v > maxv) maxv = x.v; }
    const bool compact = maxv < (1u << 24);
    if (compact) for (auto& x : v) {
        u32 lo = x.u < x.v ? x.u : x.v, hi = x.u < x.v ? x.v : x.u;
        x.key = ((u64)lo << 24) | (u64)hi;
    }
    u64 orall = 0;
    for (const auto& x : v) orall |= x.key;
    int hb = 0;
    for (u64 z = orall; z; z >>= 1) ++hb;
    int BITS, passes;
    if (hb <= 32) { BITS = 16; passes = 2; }
    else if (hb <= 48) { BITS = 16; passes = 3; }
    else if (hb <= 51) { BITS = 17; passes = 3; }
    else { BITS = 16; passes = 4; }
    const u32 NB = 1u << BITS;
    const u64 MASK = (u64)NB - 1;
    std::vector<BEdge> tmp(n);
    std::vector<u32> cnt(NB);
    for (int pass = 0; pass < passes; ++pass) {
        int shift = pass * BITS;
        std::fill(cnt.begin(), cnt.end(), 0u);
        for (size_t i = 0; i < n; ++i) ++cnt[(v[i].key >> shift) & MASK];
        u32 sum = 0;
        for (u32 b = 0; b < NB; ++b) { u32 c = cnt[b]; cnt[b] = sum; sum += c; }
        for (size_t i = 0; i < n; ++i) {
            u32 pos = cnt[(v[i].key >> shift) & MASK]++;
            tmp[pos] = v[i];
        }
        v.swap(tmp);
    }
    if (compact) for (auto& x : v) {
        u32 lo = x.u < x.v ? x.u : x.v, hi = x.u < x.v ? x.v : x.u;
        x.key = ((u64)lo << 32) | (u64)hi;
    }
}


// In-place ascending sort + unique for small vertex-id arrays (2-pass 16-bit radix, stable).
static void sort_unique_u32(std::vector<u32>& v) {
    size_t n = v.size();
    if (n <= 1) return;
    std::vector<u32> tmp(n);
    u32 cnt[65536];
    for (int shift = 0; shift < 32; shift += 16) {
        std::fill(cnt, cnt + 65536, 0u);
        for (size_t i = 0; i < n; ++i) ++cnt[(v[i] >> shift) & 0xFFFFu];
        u32 sum = 0;
        for (u32 b = 0; b < 65536; ++b) { u32 c = cnt[b]; cnt[b] = sum; sum += c; }
        for (size_t i = 0; i < n; ++i) {
            // second pass reads from tmp; write back to v via temporary copy semantics below
            u32 pos = cnt[(v[i] >> shift) & 0xFFFFu]++;
            tmp[pos] = v[i];
        }
        v.swap(tmp);
    }
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

// Incremental boundary edge/count workspace for the enhanced fixed-point loop.  One full edge
// table is built at the start of each winding round; hole-fill / bridge passes that only append
// triangles then update edge counts and the boundary set in O(1) per touched edge.
struct BoundaryWorkspace {
    EdgeTable et;
    std::unordered_map<u64, u32, U64Hash> overrides;
    std::unordered_map<u64, BRec, U64Hash> boundary;
    // Tiny Bloom filter over initial edge-table keys: rejects absent connector edges in O(1)
    // without the ~22-probe binary search over millions of keys; exact lower_bound confirms hits.
    std::vector<u64> et_bloom;
    size_t et_bloom_mask = 0;
    mutable std::vector<BEdge> sorted_cache;
    mutable std::vector<u64> changed_keys;
    mutable bool cache_valid = false;
    double bbox_min[3] = {0, 0, 0}, bbox_max[3] = {0, 0, 0}, bbox_diag = 1.0;
    inline void touch(u64 key) const { if (cache_valid) changed_keys.push_back(key); }
    static inline u64 mixk(u64 x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
        return x;
    }
    void finish_init(Mesh& m) {
        overrides.clear();
        overrides.reserve(1 << 16);
        boundary.clear();
        size_t nb = 0;
        for (u32 c : et.count) if (c == 1) ++nb;
        boundary.reserve(nb * 2 + 16);
        for (size_t e = 0; e < et.ukey.size(); ++e) {
            if (et.count[e] != 1) continue;
            u32 he = et.he_order[et.start[e]];
            u32 face = he / 3, loc = he - face * 3;
            u32 u = m.idx[he], v = m.idx[face * 3 + (loc == 2 ? 0 : loc + 1)];
            boundary.emplace(et.ukey[e], BRec{u, v, face});
        }
        size_t W = 64;
        while (W < et.ukey.size() * 2) W <<= 1;
        et_bloom.assign((W + 63) / 64, 0ULL);
        et_bloom_mask = W - 1;
        for (u64 k : et.ukey) {
            u64 h = mixk(k);
            size_t b1 = (size_t)h & et_bloom_mask;
            size_t b2 = (size_t)((h >> 32) ^ (h * 0x9e3779b97f4a7c15ULL)) & et_bloom_mask;
            et_bloom[b1 >> 6] |= 1ULL << (b1 & 63);
            et_bloom[b2 >> 6] |= 1ULL << (b2 & 63);
        }
        sorted_cache.clear(); changed_keys.clear(); cache_valid = false;
        // Global mesh bbox is invariant under all later additions (hole centres are convex
        // combinations of boundary vertices; tent tips are clamped to the bbox), so compute once.
        compute_bbox(m);
    }
    inline bool et_maybe(u64 k) const {
        if (et_bloom.empty()) return true;
        u64 h = mixk(k);
        size_t b1 = (size_t)h & et_bloom_mask;
        size_t b2 = (size_t)((h >> 32) ^ (h * 0x9e3779b97f4a7c15ULL)) & et_bloom_mask;
        return ((et_bloom[b1 >> 6] >> (b1 & 63)) & 1ULL) && ((et_bloom[b2 >> 6] >> (b2 & 63)) & 1ULL);
    }
    void compute_bbox(const Mesh& m) {
        for (int k = 0; k < 3; ++k) { bbox_min[k] = 1e300; bbox_max[k] = -1e300; }
        for (size_t i = 0; i < m.V; ++i) for (int k = 0; k < 3; ++k) {
            double v = m.pos[i * 3 + k];
            if (v < bbox_min[k]) bbox_min[k] = v;
            if (v > bbox_max[k]) bbox_max[k] = v;
        }
        bbox_diag = rms_norm3(bbox_max[0] - bbox_min[0], bbox_max[1] - bbox_min[1], bbox_max[2] - bbox_min[2]);
    }
    void init(Mesh& m, bool fast) {
        build_edge_table(m.idx, et, fast);
        finish_init(m);
    }
    // One-shot boundary extraction for the pre-winding hole fill (whose workspace is discarded
    // right after winding): sorts the halfedge keys once and emits only the count==1 boundary
    // edges in key order, skipping full EdgeTable arrays, boundary hash map and Bloom filter.
    void init_hole_only(const Mesh& m, bool fast) {
        const size_t F = m.idx.size() / 3, H = F * 3;
        et = EdgeTable(); overrides.clear(); boundary.clear(); et_bloom.clear();
        std::vector<u64> keys(H);
        u32 maxv = 0;
        for (size_t f = 0; f < F; ++f) {
            u32 a = m.idx[f * 3], b = m.idx[f * 3 + 1], c = m.idx[f * 3 + 2];
            if (a > maxv) maxv = a; if (b > maxv) maxv = b; if (c > maxv) maxv = c;
        }
        const bool compact = maxv < (1u << 24);
        #pragma omp parallel for schedule(static) if(g_fast && F > 200000)
        for (i64 fi = 0; fi < (i64)F; ++fi) {
            size_t f = (size_t)fi;
            u32 a = m.idx[f * 3], b = m.idx[f * 3 + 1], c = m.idx[f * 3 + 2];
            auto ek = [&](u32 x, u32 y) -> u64 {
                u32 lo = x < y ? x : y, hi = x < y ? y : x;
                return compact ? (((u64)lo << 24) | (u64)hi) : (((u64)lo << 32) | (u64)hi);
            };
            keys[f * 3] = ek(a, b); keys[f * 3 + 1] = ek(b, c); keys[f * 3 + 2] = ek(c, a);
        }
        std::vector<u32> ord(H);
        #pragma omp parallel for schedule(static) if(g_fast && F > 200000)
        for (i64 i = 0; i < (i64)H; ++i) ord[(size_t)i] = (u32)i;
        sort_u64_pairs(keys, ord, fast);
        sorted_cache.clear();
        for (size_t i = 0; i < H;) {
            size_t j = i + 1;
            while (j < H && keys[j] == keys[i]) ++j;
            if (j - i == 1) {
                u32 he = ord[i];
                u32 face = he / 3, loc = he - face * 3;
                u32 u = m.idx[he], v = m.idx[face * 3 + (loc == 2 ? 0 : loc + 1)];
                u64 k = keys[i];
                if (compact) k = ((k >> 24) << 32) | (k & 0xFFFFFFULL);
                sorted_cache.push_back(BEdge{k, u, v, face});
            }
            i = j;
        }
        cache_valid = true; changed_keys.clear();
        compute_bbox(m);
    }
    void init_from_table(Mesh& m, EdgeTable&& table) {
        et = std::move(table);
        finish_init(m);
    }
    inline u32 get_count(u64 key) const {
        auto it = overrides.find(key);
        if (it != overrides.end()) return it->second;
        auto bit = boundary.find(key);
        if (bit != boundary.end()) return 1;
        if (!et_maybe(key)) return 0;
        auto lb = std::lower_bound(et.ukey.begin(), et.ukey.end(), key);
        if (lb != et.ukey.end() && *lb == key) return et.count[(size_t)(lb - et.ukey.begin())];
        return 0;
    }
    void add_triangles(Mesh& m, size_t first_face, size_t count) {
        if (count == 0) return;
        overrides.reserve(overrides.size() + count * 2 + 16);
        for (size_t f = first_face; f < first_face + count; ++f) {
            u32 vv[3] = { m.idx[f * 3], m.idx[f * 3 + 1], m.idx[f * 3 + 2] };
            for (int k = 0; k < 3; ++k) {
                u32 u = vv[k], v = vv[(k + 1) % 3];
                u64 key = edge_key(u, v);
                touch(key);
                u32 oldc = get_count(key);
                overrides[key] = oldc + 1;
                if (oldc == 0) { boundary[key] = BRec{u, v, (u32)f}; }
                else if (oldc == 1) boundary.erase(key);
            }
        }
    }
    const std::vector<BEdge>& sorted_edges_ref() const {
        if (cache_valid) {
            if (!changed_keys.empty()) {
                if (changed_keys.size() > sorted_cache.size() / 8 + 64) {
                    cache_valid = false;
                } else {
                    std::sort(changed_keys.begin(), changed_keys.end());
                    changed_keys.erase(std::unique(changed_keys.begin(), changed_keys.end()), changed_keys.end());
                    std::vector<BEdge> adds;
                    adds.reserve(changed_keys.size());
                    for (u64 k : changed_keys) {
                        auto it = boundary.find(k);
                        if (it != boundary.end()) adds.push_back(BEdge{k, it->second.u, it->second.v, it->second.face});
                    }
                    std::sort(adds.begin(), adds.end(), [](const BEdge& a, const BEdge& b) { return a.key < b.key; });
                    std::vector<BEdge> merged;
                    merged.reserve(sorted_cache.size() + adds.size());
                    size_t i = 0, j = 0;
                    while (i < sorted_cache.size() || j < adds.size()) {
                        while (i < sorted_cache.size() && std::binary_search(changed_keys.begin(), changed_keys.end(), sorted_cache[i].key)) ++i;
                        if (j >= adds.size() || (i < sorted_cache.size() && sorted_cache[i].key < adds[j].key)) merged.push_back(sorted_cache[i++]);
                        else merged.push_back(adds[j++]);
                    }
                    sorted_cache.swap(merged);
                    changed_keys.clear();
                }
            }
            if (cache_valid) return sorted_cache;
        }
        sorted_cache.clear();
        sorted_cache.reserve(boundary.size());
        for (const auto& kv : boundary) {
            BEdge b; b.key = kv.first; b.u = kv.second.u; b.v = kv.second.v; b.face = kv.second.face;
            sorted_cache.push_back(b);
        }
        radix_sort_bedges(sorted_cache);
        cache_valid = true;
        changed_keys.clear();
        return sorted_cache;
    }
    void sorted_edges(std::vector<BEdge>& out) const { out = sorted_edges_ref(); }
};

// A dangling flap-tip vertex has exactly one incident face and exactly two boundary edges.
// Virtual-partner tent bridges create such tips deliberately; excluding them from further bridge
// and cycle growth makes those open flap rims a marker-free fixed point on re-runs (simple hole
// cycles may still be capped safely over such tips).
static void compute_dangling_tips(const Mesh& m, const BoundaryWorkspace& ws, std::vector<uint8_t>& tips,
                                  std::vector<u32>* val_cache = nullptr, size_t* prevF_cache = nullptr) {
    const size_t V = m.V;
    tips.assign(V, 0);
    if (V == 0) return;
    std::vector<u32> bdeg(V, 0);
    const size_t F = m.idx.size() / 3;
    if (val_cache && prevF_cache) {
        // Incremental incidence counts: faces are only appended between closure rounds, so
        // scanning only new faces yields the same per-vertex incidence as a full rescan.
        if (val_cache->size() < V) val_cache->resize(V, 0);
        if (F < *prevF_cache) { std::fill(val_cache->begin(), val_cache->end(), 0); *prevF_cache = 0; }
        for (size_t f = *prevF_cache; f < F; ++f) {
            ++(*val_cache)[m.idx[f * 3]]; ++(*val_cache)[m.idx[f * 3 + 1]]; ++(*val_cache)[m.idx[f * 3 + 2]];
        }
        *prevF_cache = F;
        for (const auto& kv : ws.boundary) { ++bdeg[kv.second.u]; ++bdeg[kv.second.v]; }
        const std::vector<u32>& val = *val_cache;
        for (size_t v = 0; v < V; ++v) if (val[v] == 1 && bdeg[v] == 2) tips[v] = 1;
        return;
    }
    std::vector<u32> val(V, 0);
    for (size_t f = 0; f < F; ++f) { ++val[m.idx[f * 3]]; ++val[m.idx[f * 3 + 1]]; ++val[m.idx[f * 3 + 2]]; }
    for (const auto& kv : ws.boundary) { ++bdeg[kv.second.u]; ++bdeg[kv.second.v]; }
    for (size_t v = 0; v < V; ++v) if (val[v] == 1 && bdeg[v] == 2) tips[v] = 1;
}

static inline bool is_vtip(const std::vector<uint8_t>* vtips, u32 v) {
    return vtips && (size_t)v < vtips->size() && (*vtips)[(size_t)v] != 0;
}

struct HoleStats {
    long long boundary_edges_in = 0, boundary_cycles_simple = 0, boundary_cycles_filled = 0, boundary_edges_filled = 0;
    long long added_vertices = 0, added_faces = 0, outer_boundary_cycles_skipped = 0, largest_cycle_edges_filled = 0;
    long long unsafe_cycles_skipped = 0;
};

static void stage_hole_fill(Mesh& m, const Params& pm, HoleStats& hs, bool orient_with_normals = false) {
    const size_t F = m.idx.size() / 3;
    if (F == 0 || m.V == 0) return;
    const size_t V = m.V;
    const size_t cstride = m.colorStride();
    EdgeTable et;
    build_edge_table(m.idx, et, pm.fast);
    // boundary edges in flattened half-edge order
    std::vector<u32> bu, bv, bf;
    bu.reserve(et.ukey.size()); bv.reserve(et.ukey.size()); bf.reserve(et.ukey.size());
    for (size_t he = 0; he < F * 3; ++he) {
        if (et.count[et.edge_of_he[he]] != 1) continue;
        u32 face = (u32)(he / 3), loc = (u32)(he - face * 3);
        u32 a = m.idx[he], b = m.idx[face * 3 + (loc == 2 ? 0 : loc + 1)];
        bu.push_back(a); bv.push_back(b); bf.push_back(face);
    }
    const size_t B = bu.size();
    hs.boundary_edges_in = (long long)B;
    if (B == 0) return;
    std::vector<u64> bkeys(B);
    for (size_t i = 0; i < B; ++i) bkeys[i] = edge_key(bu[i], bv[i]);
    // sorted boundary edges by key (stable)
    std::vector<u32> b_ord(B); std::iota(b_ord.begin(), b_ord.end(), 0u);
    {
        std::vector<u64> k = bkeys;
        sort_u64_pairs(k, b_ord, pm.fast);
        bkeys.swap(k);
    }
    std::vector<u32> bu_s(B), bv_s(B), bf_s(B);
    for (size_t i = 0; i < B; ++i) { u32 e = b_ord[i]; bu_s[i] = bu[e]; bv_s[i] = bv[e]; bf_s[i] = bf[e]; }
    // inside_dir for sorted boundary edges
    std::vector<double> inside(3 * B);
    for (size_t i = 0; i < B; ++i) {
        u32 face = bf_s[i];
        const float* p0 = &m.pos[(size_t)m.idx[face * 3] * 3];
        const float* p1 = &m.pos[(size_t)m.idx[face * 3 + 1] * 3];
        const float* p2 = &m.pos[(size_t)m.idx[face * 3 + 2] * 3];
        double ax = (double)p1[0] - p0[0], ay = (double)p1[1] - p0[1], az = (double)p1[2] - p0[2];
        double bx = (double)p2[0] - p0[0], by = (double)p2[1] - p0[1], bz = (double)p2[2] - p0[2];
        double nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
        double nl = rms_norm3(nx, ny, nz);
        if (nl <= 1e-30) { nx = ny = nz = 0; }
        else {
            nx /= nl; ny /= nl; nz /= nl;
            if (orient_with_normals) {
                u32 i0 = m.idx[face * 3], i1 = m.idx[face * 3 + 1], i2 = m.idx[face * 3 + 2];
                double vx = (double)m.nor[(size_t)i0 * 3] + m.nor[(size_t)i1 * 3] + m.nor[(size_t)i2 * 3];
                double vy = (double)m.nor[(size_t)i0 * 3 + 1] + m.nor[(size_t)i1 * 3 + 1] + m.nor[(size_t)i2 * 3 + 1];
                double vz = (double)m.nor[(size_t)i0 * 3 + 2] + m.nor[(size_t)i1 * 3 + 2] + m.nor[(size_t)i2 * 3 + 2];
                if (nx * vx + ny * vy + nz * vz < 0) { nx = -nx; ny = -ny; nz = -nz; }
            }
        }
        const float* pa = &m.pos[(size_t)bu_s[i] * 3];
        const float* pb = &m.pos[(size_t)bv_s[i] * 3];
        double ex = (double)pb[0] - pa[0], ey = (double)pb[1] - pa[1], ez = (double)pb[2] - pa[2];
        inside[i * 3] = ny * ez - nz * ey;
        inside[i * 3 + 1] = nz * ex - nx * ez;
        inside[i * 3 + 2] = nx * ey - ny * ex;
    }
    // boundary vertices sorted unique
    std::vector<u32> allb; allb.reserve(2 * B);
    allb.insert(allb.end(), bu.begin(), bu.end()); allb.insert(allb.end(), bv.begin(), bv.end());
    sort_unique_u32(allb);
    const size_t nb = allb.size();
    std::vector<int32_t> vmap(V, -1);
    for (size_t i = 0; i < nb; ++i) vmap[allb[i]] = (int32_t)i;
    std::vector<u32> a(B), b(B);
    std::vector<u32> deg(nb, 0);
    for (size_t i = 0; i < B; ++i) { a[i] = (u32)vmap[bu[i]]; b[i] = (u32)vmap[bv[i]]; ++deg[a[i]]; ++deg[b[i]]; }
    // CSR neighbors exactly matching argsort([a,b],[b,a], stable)
    std::vector<u32> off(nb + 1, 0);
    for (size_t i = 0; i < nb; ++i) off[i + 1] = off[i] + deg[i];
    std::vector<u32> nbr(2 * B), cur(off.begin(), off.end() - 1);
    for (size_t e = 0; e < B; ++e) nbr[cur[a[e]]++] = b[e];
    for (size_t e = 0; e < B; ++e) nbr[cur[b[e]]++] = a[e];
    // connected components (BFS from smallest unvisited compact vertex)
    std::vector<int32_t> lab(nb, -1);
    int nc = 0;
    std::vector<u32> q; q.reserve(nb);
    for (size_t s = 0; s < nb; ++s) {
        if (lab[s] != -1) continue;
        lab[s] = nc; q.clear(); q.push_back((u32)s);
        for (size_t qi = 0; qi < q.size(); ++qi) {
            u32 u = q[qi];
            for (u32 k = off[u]; k < off[u + 1]; ++k) {
                u32 w = nbr[k];
                if (lab[w] == -1) { lab[w] = nc; q.push_back(w); }
            }
        }
        ++nc;
    }
    std::vector<u32> ce(nc, 0), cv(nc, 0), bad(nc, 0);
    for (size_t i = 0; i < nb; ++i) { ++cv[lab[i]]; if (deg[i] != 2) ++bad[lab[i]]; }
    for (size_t e = 0; e < B; ++e) ++ce[lab[a[e]]];
    std::vector<uint8_t> simple(nc, 0);
    long long n_simple = 0;
    for (int c = 0; c < nc; ++c) if (ce[c] >= 3 && ce[c] == cv[c] && bad[c] == 0) { simple[c] = 1; ++n_simple; }
    hs.boundary_cycles_simple = n_simple;
    // per-comp verts sorted compact
    std::vector<u32> vst(nc + 1, 0);
    for (size_t i = 0; i < nb; ++i) ++vst[lab[i] + 1];
    for (int c = 0; c < nc; ++c) vst[c + 1] += vst[c];
    std::vector<u32> vorder(nb), vcur(vst.begin(), vst.end() - 1);
    for (size_t i = 0; i < nb; ++i) vorder[vcur[lab[i]]++] = (u32)i;
    double scale;
    {
        double mn[3] = {1e300, 1e300, 1e300}, mx[3] = {-1e300, -1e300, -1e300};
        for (size_t i = 0; i < V; ++i) for (int k = 0; k < 3; ++k) { double v = m.pos[i * 3 + k]; mn[k] = std::min(mn[k], v); mx[k] = std::max(mx[k], v); }
        double ex = mx[0] - mn[0], ey = mx[1] - mn[1], ez = mx[2] - mn[2];
        scale = rms_norm3(ex, ey, ez);
    }
    const double max_diag = std::max(pm.max_hole_diagonal * scale, 1e-30);
    std::vector<uint32_t> stamp(nb, 0);
    uint32_t stamp_cur = 0;
    // new arrays
    std::vector<float> new_pos, new_nor;
    std::vector<u8> new_col;
    std::vector<u32> new_idx;
    new_pos.reserve(1024); new_nor.reserve(1024); new_col.reserve(8096); new_idx.reserve(3 * 5000);
    u32 next_id = m.V;
    long long filled = 0, filled_edges = 0, largest = 0, skipped_outer = 0, skipped_unsafe = 0;
    const double cden = color_denom(m.colmeta);
    auto warm = [&](uint8_t c) { return (double)c; };
    (void)warm;
    for (int comp = 0; comp < nc; ++comp) {
        if (!simple[comp]) continue;
        u32 n = ce[comp];
        if ((int)n > pm.max_hole_edges) continue;
        u32 vs = vst[comp], ve = vst[comp + 1];
        double mn[3] = {1e300, 1e300, 1e300}, mx[3] = {-1e300, -1e300, -1e300};
        for (u32 k = vs; k < ve; ++k) {
            u32 orig = allb[vorder[k]];
            for (int d = 0; d < 3; ++d) { double v = m.pos[(size_t)orig * 3 + d]; mn[d] = std::min(mn[d], v); mx[d] = std::max(mx[d], v); }
        }
        double diag = rms_norm3(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]);
        if (diag > max_diag) continue;
        // Walk cycle
        std::vector<u32> seq; seq.reserve(n);
        ++stamp_cur; if (stamp_cur == 0) { std::fill(stamp.begin(), stamp.end(), 0); stamp_cur = 1; }
        u32 first = vorder[vs];
        seq.push_back(first); stamp[first] = stamp_cur;
        int32_t prev = -1; u32 cur_v = first; bool ok = true;
        for (u32 step = 0; step + 1 < n; ++step) {
            u32 s = off[cur_v], e = off[cur_v + 1];
            if (e - s != 2) { ok = false; break; }
            u32 n0 = nbr[s], n1 = nbr[s + 1];
            u32 nxt = ((int32_t)n0 == prev) ? n1 : n0;
            if (stamp[nxt] == stamp_cur) { ok = false; break; }
            seq.push_back(nxt); stamp[nxt] = stamp_cur; prev = (int32_t)cur_v; cur_v = nxt;
        }
        if (!ok || seq.size() != n) continue;
        {
            u32 s = off[cur_v], e = off[cur_v + 1];
            if (e - s != 2 || (nbr[s] != seq[0] && nbr[s + 1] != seq[0])) continue;
        }
        std::vector<u32> cyc(n);
        for (u32 k = 0; k < n; ++k) cyc[k] = allb[seq[k]];
        // lookup sorted boundary edges
        std::vector<u32> at(n);
        bool miss = false;
        for (u32 k = 0; k < n; ++k) {
            u32 x = cyc[k], y = cyc[(k + 1) % n];
            u64 key = edge_key(x, y);
            auto it = std::lower_bound(bkeys.begin(), bkeys.end(), key);
            if (it == bkeys.end() || *it != key) { miss = true; break; }
            at[k] = (u32)(it - bkeys.begin());
        }
        if (miss) continue;
        double center[3] = {0, 0, 0};
        for (u32 k = 0; k < n; ++k) {
            const float* p = &m.pos[(size_t)cyc[k] * 3];
            center[0] += p[0]; center[1] += p[1]; center[2] += p[2];
        }
        center[0] /= n; center[1] /= n; center[2] /= n;
        double metric = 0.0;
        for (u32 k = 0; k < n; ++k) {
            const float* pa = &m.pos[(size_t)cyc[k] * 3];
            const float* pb = &m.pos[(size_t)cyc[(k + 1) % n] * 3];
            double mid[3] = {0.5 * ((double)pa[0] + pb[0]), 0.5 * ((double)pa[1] + pb[1]), 0.5 * ((double)pa[2] + pb[2])};
            u32 ai = at[k];
            metric += (center[0] - mid[0]) * inside[ai * 3] + (center[1] - mid[1]) * inside[ai * 3 + 1] + (center[2] - mid[2]) * inside[ai * 3 + 2];
        }
        metric /= n;
        if (metric > 0.0) { ++skipped_outer; continue; }
        float nmean[3] = {0, 0, 0};
        double cmean[4] = {0, 0, 0, 0};
        for (u32 k = 0; k < n; ++k) {
            const float* nn = &m.nor[(size_t)cyc[k] * 3];
            nmean[0] += nn[0]; nmean[1] += nn[1]; nmean[2] += nn[2];
            const u8* crow = &m.col[(size_t)cyc[k] * cstride];
            for (int ch = 0; ch < m.colmeta.width; ++ch) cmean[ch] += decode_channel(crow, ch, m.colmeta) / cden;
        }
        double nl = rms_norm3(nmean[0], nmean[1], nmean[2]);
        float cn[3] = {0, 0, 0};
        if (nl > 1e-12) { cn[0] = (float)(nmean[0] / nl); cn[1] = (float)(nmean[1] / nl); cn[2] = (float)(nmean[2] / nl); }
        u8 cbytes[4 * 4];
        for (int ch = 0; ch < m.colmeta.width; ++ch) {
            double v = std::clamp(cmean[ch] / (double)n, 0.0, 1.0);
            encode_channel(cbytes, ch, v, m.colmeta);
        }
        u32 cid = next_id++;
        new_pos.push_back((float)center[0]); new_pos.push_back((float)center[1]); new_pos.push_back((float)center[2]);
        new_nor.push_back(cn[0]); new_nor.push_back(cn[1]); new_nor.push_back(cn[2]);
        new_col.insert(new_col.end(), cbytes, cbytes + cstride);
        for (u32 k = 0; k < n; ++k) {
            u32 ai = at[k];
            u32 c0 = cyc[k], c1 = cyc[(k + 1) % n];
            bool same_dir = (bu_s[ai] == c0 && bv_s[ai] == c1);
            u32 v0 = same_dir ? c1 : c0;
            u32 v1 = same_dir ? c0 : c1;
            new_idx.push_back(v0); new_idx.push_back(v1); new_idx.push_back(cid);
        }
        ++filled; filled_edges += n; largest = std::max<long long>(largest, n);
    }
    hs.boundary_cycles_filled = filled; hs.boundary_edges_filled = filled_edges;
    hs.added_vertices = filled; hs.added_faces = (long long)(new_idx.size() / 3);
    hs.outer_boundary_cycles_skipped = skipped_outer; hs.largest_cycle_edges_filled = largest;
    if (new_idx.empty()) return;
    m.pos.insert(m.pos.end(), new_pos.begin(), new_pos.end());
    m.nor.insert(m.nor.end(), new_nor.begin(), new_nor.end());
    m.col.insert(m.col.end(), new_col.begin(), new_col.end());
    m.idx.insert(m.idx.end(), new_idx.begin(), new_idx.end());
    m.V = (u32)(m.pos.size() / 3);
}

static void stage_hole_fill_ws(Mesh& m, const Params& pm, HoleStats& hs, BoundaryWorkspace& ws, bool orient_with_normals, Stage3Safety* safety = nullptr, bool strict_parity = false, const std::vector<uint8_t>* vtips = nullptr, bool update_ws = true) {
    const size_t F = m.idx.size() / 3;
    if (F == 0 || m.V == 0) return;
    const size_t V = m.V;
    (void)vtips; // hole caps may safely close simple cycles that contain dangling flap tips
    const size_t cstride = m.colorStride();
    const std::vector<BEdge>& bes = ws.sorted_edges_ref();
    const size_t B = bes.size();
    hs.boundary_edges_in = (long long)B;
    if (B == 0) return;
    std::vector<u64> bkeys(B);
    std::vector<u32> bu_s(B), bv_s(B), bf_s(B);
    for (size_t i = 0; i < B; ++i) { bkeys[i] = bes[i].key; bu_s[i] = bes[i].u; bv_s[i] = bes[i].v; bf_s[i] = bes[i].face; }
    // inside_dir for sorted boundary edges
    std::vector<double> inside(3 * B);
    for (size_t i = 0; i < B; ++i) {
        u32 face = bf_s[i];
        const float* p0 = &m.pos[(size_t)m.idx[face * 3] * 3];
        const float* p1 = &m.pos[(size_t)m.idx[face * 3 + 1] * 3];
        const float* p2 = &m.pos[(size_t)m.idx[face * 3 + 2] * 3];
        double ax = (double)p1[0] - p0[0], ay = (double)p1[1] - p0[1], az = (double)p1[2] - p0[2];
        double bx = (double)p2[0] - p0[0], by = (double)p2[1] - p0[1], bz = (double)p2[2] - p0[2];
        double nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
        double nl = rms_norm3(nx, ny, nz);
        if (nl <= 1e-30) { nx = ny = nz = 0; }
        else {
            nx /= nl; ny /= nl; nz /= nl;
            if (orient_with_normals) {
                u32 i0 = m.idx[face * 3], i1 = m.idx[face * 3 + 1], i2 = m.idx[face * 3 + 2];
                double vx = (double)m.nor[(size_t)i0 * 3] + m.nor[(size_t)i1 * 3] + m.nor[(size_t)i2 * 3];
                double vy = (double)m.nor[(size_t)i0 * 3 + 1] + m.nor[(size_t)i1 * 3 + 1] + m.nor[(size_t)i2 * 3 + 1];
                double vz = (double)m.nor[(size_t)i0 * 3 + 2] + m.nor[(size_t)i1 * 3 + 2] + m.nor[(size_t)i2 * 3 + 2];
                if (nx * vx + ny * vy + nz * vz < 0) { nx = -nx; ny = -ny; nz = -nz; }
            }
        }
        const float* pa = &m.pos[(size_t)bu_s[i] * 3];
        const float* pb = &m.pos[(size_t)bv_s[i] * 3];
        double ex = (double)pb[0] - pa[0], ey = (double)pb[1] - pa[1], ez = (double)pb[2] - pa[2];
        inside[i * 3] = ny * ez - nz * ey;
        inside[i * 3 + 1] = nz * ex - nx * ez;
        inside[i * 3 + 2] = nx * ey - ny * ex;
    }
    // boundary vertices sorted unique
    std::vector<u32> allb; allb.reserve(2 * B);
    allb.insert(allb.end(), bu_s.begin(), bu_s.end()); allb.insert(allb.end(), bv_s.begin(), bv_s.end());
    sort_unique_u32(allb);
    const size_t nb = allb.size();
    static thread_local std::vector<int32_t> vmap_tls;
    if (vmap_tls.size() < (size_t)V) vmap_tls.resize(V, -1);
    std::vector<int32_t>& vmap = vmap_tls;
    for (size_t i = 0; i < nb; ++i) vmap[allb[i]] = (int32_t)i;
    std::vector<u32> a(B), b(B);
    std::vector<u32> deg(nb, 0);
    for (size_t i = 0; i < B; ++i) { a[i] = (u32)vmap[bu_s[i]]; b[i] = (u32)vmap[bv_s[i]]; ++deg[a[i]]; ++deg[b[i]]; }
    // CSR neighbors exactly matching argsort([a,b],[b,a], stable)
    std::vector<u32> off(nb + 1, 0);
    for (size_t i = 0; i < nb; ++i) off[i + 1] = off[i] + deg[i];
    std::vector<u32> nbr(2 * B), cur(off.begin(), off.end() - 1);
    for (size_t e = 0; e < B; ++e) nbr[cur[a[e]]++] = b[e];
    for (size_t e = 0; e < B; ++e) nbr[cur[b[e]]++] = a[e];
    // connected components (BFS from smallest unvisited compact vertex)
    std::vector<int32_t> lab(nb, -1);
    int nc = 0;
    std::vector<u32> q; q.reserve(nb);
    for (size_t s = 0; s < nb; ++s) {
        if (lab[s] != -1) continue;
        lab[s] = nc; q.clear(); q.push_back((u32)s);
        for (size_t qi = 0; qi < q.size(); ++qi) {
            u32 u = q[qi];
            for (u32 k = off[u]; k < off[u + 1]; ++k) {
                u32 w = nbr[k];
                if (lab[w] == -1) { lab[w] = nc; q.push_back(w); }
            }
        }
        ++nc;
    }
    std::vector<u32> ce(nc, 0), cv(nc, 0), bad(nc, 0);
    for (size_t i = 0; i < nb; ++i) { ++cv[lab[i]]; if (deg[i] != 2) ++bad[lab[i]]; }
    for (size_t e = 0; e < B; ++e) ++ce[lab[a[e]]];
    std::vector<uint8_t> simple(nc, 0);
    long long n_simple = 0;
    for (int c = 0; c < nc; ++c) if (ce[c] >= 3 && ce[c] == cv[c] && bad[c] == 0) { simple[c] = 1; ++n_simple; }
    hs.boundary_cycles_simple = n_simple;
    // per-comp verts sorted compact
    std::vector<u32> vst(nc + 1, 0);
    for (size_t i = 0; i < nb; ++i) ++vst[lab[i] + 1];
    for (int c = 0; c < nc; ++c) vst[c + 1] += vst[c];
    std::vector<u32> vorder(nb), vcur(vst.begin(), vst.end() - 1);
    for (size_t i = 0; i < nb; ++i) vorder[vcur[lab[i]]++] = (u32)i;
    const double scale = ws.bbox_diag;
    const double max_diag = std::max(pm.max_hole_diagonal * scale, 1e-30);
    std::vector<uint32_t> stamp(nb, 0);
    uint32_t stamp_cur = 0;
    // new arrays
    std::vector<float> new_pos, new_nor;
    std::vector<u8> new_col;
    std::vector<u32> new_idx;
    new_pos.reserve(1024); new_nor.reserve(1024); new_col.reserve(8096); new_idx.reserve(3 * 5000);
    u32 next_id = m.V;
    long long filled = 0, filled_edges = 0, largest = 0, skipped_outer = 0, skipped_unsafe = 0;
    const double cden = color_denom(m.colmeta);
    auto warm = [&](uint8_t c) { return (double)c; };
    (void)warm;
    for (int comp = 0; comp < nc; ++comp) {
        if (!simple[comp]) continue;
        u32 n = ce[comp];
        if ((int)n > pm.max_hole_edges) continue;
        u32 vs = vst[comp], ve = vst[comp + 1];
        double mn[3] = {1e300, 1e300, 1e300}, mx[3] = {-1e300, -1e300, -1e300};
        for (u32 k = vs; k < ve; ++k) {
            u32 orig = allb[vorder[k]];
            for (int d = 0; d < 3; ++d) { double v = m.pos[(size_t)orig * 3 + d]; mn[d] = std::min(mn[d], v); mx[d] = std::max(mx[d], v); }
        }
        double diag = rms_norm3(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]);
        if (diag > max_diag) continue;
        // Walk cycle
        std::vector<u32> seq; seq.reserve(n);
        ++stamp_cur; if (stamp_cur == 0) { std::fill(stamp.begin(), stamp.end(), 0); stamp_cur = 1; }
        u32 first = vorder[vs];
        seq.push_back(first); stamp[first] = stamp_cur;
        int32_t prev = -1; u32 cur_v = first; bool ok = true;
        for (u32 step = 0; step + 1 < n; ++step) {
            u32 s = off[cur_v], e = off[cur_v + 1];
            if (e - s != 2) { ok = false; break; }
            u32 n0 = nbr[s], n1 = nbr[s + 1];
            u32 nxt = ((int32_t)n0 == prev) ? n1 : n0;
            if (stamp[nxt] == stamp_cur) { ok = false; break; }
            seq.push_back(nxt); stamp[nxt] = stamp_cur; prev = (int32_t)cur_v; cur_v = nxt;
        }
        if (!ok || seq.size() != n) continue;
        {
            u32 s = off[cur_v], e = off[cur_v + 1];
            if (e - s != 2 || (nbr[s] != seq[0] && nbr[s + 1] != seq[0])) continue;
        }
        std::vector<u32> cyc(n);
        for (u32 k = 0; k < n; ++k) cyc[k] = allb[seq[k]];
        // lookup sorted boundary edges
        std::vector<u32> at(n);
        bool miss = false;
        for (u32 k = 0; k < n; ++k) {
            u32 x = cyc[k], y = cyc[(k + 1) % n];
            u64 key = edge_key(x, y);
            auto it = std::lower_bound(bkeys.begin(), bkeys.end(), key);
            if (it == bkeys.end() || *it != key) { miss = true; break; }
            at[k] = (u32)(it - bkeys.begin());
        }
        if (miss) continue;
        double center[3] = {0, 0, 0};
        for (u32 k = 0; k < n; ++k) {
            const float* p = &m.pos[(size_t)cyc[k] * 3];
            center[0] += p[0]; center[1] += p[1]; center[2] += p[2];
        }
        center[0] /= n; center[1] /= n; center[2] /= n;
        double metric = 0.0;
        for (u32 k = 0; k < n; ++k) {
            const float* pa = &m.pos[(size_t)cyc[k] * 3];
            const float* pb = &m.pos[(size_t)cyc[(k + 1) % n] * 3];
            double mid[3] = {0.5 * ((double)pa[0] + pb[0]), 0.5 * ((double)pa[1] + pb[1]), 0.5 * ((double)pa[2] + pb[2])};
            u32 ai = at[k];
            metric += (center[0] - mid[0]) * inside[ai * 3] + (center[1] - mid[1]) * inside[ai * 3 + 1] + (center[2] - mid[2]) * inside[ai * 3 + 2];
        }
        metric /= n;
        if (metric > 0.0) { ++skipped_outer; continue; }
        float nmean[3] = {0, 0, 0};
        double cmean[4] = {0, 0, 0, 0};
        for (u32 k = 0; k < n; ++k) {
            const float* nn = &m.nor[(size_t)cyc[k] * 3];
            nmean[0] += nn[0]; nmean[1] += nn[1]; nmean[2] += nn[2];
            const u8* crow = &m.col[(size_t)cyc[k] * cstride];
            for (int ch = 0; ch < m.colmeta.width; ++ch) cmean[ch] += decode_channel(crow, ch, m.colmeta) / cden;
        }
        double nl = rms_norm3(nmean[0], nmean[1], nmean[2]);
        float cn[3] = {0, 0, 0};
        if (nl > 1e-12) { cn[0] = (float)(nmean[0] / nl); cn[1] = (float)(nmean[1] / nl); cn[2] = (float)(nmean[2] / nl); }
        u8 cbytes[4 * 4];
        for (int ch = 0; ch < m.colmeta.width; ++ch) {
            double v = std::clamp(cmean[ch] / (double)n, 0.0, 1.0);
            encode_channel(cbytes, ch, v, m.colmeta);
        }
        // For post-winding repairs require coherent boundary-edge winding around the cycle; otherwise
        // a per-edge fan would create parity-1 constraints between adjacent fan triangles.
        bool all_same = true, all_opp = true;
        for (u32 k = 0; k < n; ++k) {
            u32 ai = at[k];
            u32 c0 = cyc[k], c1 = cyc[(k + 1) % n];
            bool same_dir = (bu_s[ai] == c0 && bv_s[ai] == c1);
            if (same_dir) all_opp = false; else all_same = false;
        }
        if (strict_parity && !(all_same || all_opp)) { ++skipped_unsafe; continue; }
        u32 cid = next_id++;
        // Build candidate fan triangles and run strict spatial/topology safety gate before committing.
        std::vector<u32> fan_idx; fan_idx.reserve(3 * n);
        for (u32 k = 0; k < n; ++k) {
            u32 ai = at[k];
            u32 c0 = cyc[k], c1 = cyc[(k + 1) % n];
            u32 v0, v1;
            if (strict_parity) {
                if (all_same) { v0 = c1; v1 = c0; }
                else { v0 = c0; v1 = c1; }
            } else {
                bool same_dir = (bu_s[ai] == c0 && bv_s[ai] == c1);
                v0 = same_dir ? c1 : c0;
                v1 = same_dir ? c0 : c1;
            }
            fan_idx.push_back(v0); fan_idx.push_back(v1); fan_idx.push_back(cid);
        }
        if (safety) {
            // If the exact flat centroid fan clips nearby non-adjacent surface triangles (common on
            // rough non-planar rims or curved holes), retry with the centre lifted along +/- the
            // pure-geometry Newell polygon normal by a small fraction of the loop diagonal.  This
            // keeps the cap close to flush while passing the strict non-adjacent intersection gate;
            // the smallest feasible lift wins.
            double bmin[3] = {1e300, 1e300, 1e300}, bmax[3] = {-1e300, -1e300, -1e300};
            for (u32 k = 0; k < n; ++k) {
                const float* pp = &m.pos[(size_t)cyc[k] * 3];
                for (int d = 0; d < 3; ++d) { bmin[d] = std::min(bmin[d], (double)pp[d]); bmax[d] = std::max(bmax[d], (double)pp[d]); }
            }
            double loop_diag = rms_norm3(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]);
            // Pure geometry (Newell polygon normal) so the lift search is identical on a
            // fresh re-run regardless of whether m.nor currently holds input or welded normals.
            double nsum[3] = {0, 0, 0};
            for (u32 k = 0; k < n; ++k) {
                const float* pa = &m.pos[(size_t)cyc[k] * 3];
                const float* pb = &m.pos[(size_t)cyc[(k + 1) % n] * 3];
                nsum[0] += (double)pa[1] * pb[2] - (double)pa[2] * pb[1];
                nsum[1] += (double)pa[2] * pb[0] - (double)pa[0] * pb[2];
                nsum[2] += (double)pa[0] * pb[1] - (double)pa[1] * pb[0];
            }
            double nlen = rms_norm3(nsum[0], nsum[1], nsum[2]);
            double normal[3] = {0, 0, 1};
            if (nlen > 1e-12) { normal[0] = nsum[0] / nlen; normal[1] = nsum[1] / nlen; normal[2] = nsum[2] / nlen; }
            const double lifts[] = {0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.125};
            bool accepted = false;
            double chosen[3] = {center[0], center[1], center[2]};
            std::vector<double> batch(9 * (size_t)n);
            auto try_lift = [&](double lift) -> bool {
                double ctr[3] = {center[0] + normal[0] * lift, center[1] + normal[1] * lift, center[2] + normal[2] * lift};
                float cxf = (float)ctr[0], cyf = (float)ctr[1], czf = (float)ctr[2];
                for (u32 k = 0; k < n; ++k) {
                    u32 v0 = fan_idx[k * 3], v1 = fan_idx[k * 3 + 1];
                    double* t = &batch[(size_t)k * 9];
                    t[0] = (double)(float)m.pos[(size_t)v0 * 3]; t[1] = (double)(float)m.pos[(size_t)v0 * 3 + 1]; t[2] = (double)(float)m.pos[(size_t)v0 * 3 + 2];
                    t[3] = (double)(float)m.pos[(size_t)v1 * 3]; t[4] = (double)(float)m.pos[(size_t)v1 * 3 + 1]; t[5] = (double)(float)m.pos[(size_t)v1 * 3 + 2];
                    t[6] = (double)cxf; t[7] = (double)cyf; t[8] = (double)czf;
                }
                if (safety->check_and_accept(batch.data(), n)) {
                    accepted = true; chosen[0] = ctr[0]; chosen[1] = ctr[1]; chosen[2] = ctr[2]; return true;
                }
                return false;
            };
            if (!try_lift(0.0)) {
                for (double lf : lifts) {
                    double lift = lf * loop_diag;
                    if (try_lift(lift)) break;
                    if (try_lift(-lift)) break;
                }
            }
            if (!accepted) { ++skipped_unsafe; --next_id; continue; }
            center[0] = chosen[0]; center[1] = chosen[1]; center[2] = chosen[2];
        }
        new_pos.push_back((float)center[0]); new_pos.push_back((float)center[1]); new_pos.push_back((float)center[2]);
        new_nor.push_back(cn[0]); new_nor.push_back(cn[1]); new_nor.push_back(cn[2]);
        new_col.insert(new_col.end(), cbytes, cbytes + cstride);
        new_idx.insert(new_idx.end(), fan_idx.begin(), fan_idx.end());
        ++filled; filled_edges += n; largest = std::max<long long>(largest, n);
    }
    hs.boundary_cycles_filled = filled; hs.boundary_edges_filled = filled_edges;
    hs.added_vertices = filled; hs.added_faces = (long long)(new_idx.size() / 3);
    hs.outer_boundary_cycles_skipped = skipped_outer; hs.largest_cycle_edges_filled = largest;
    hs.unsafe_cycles_skipped = skipped_unsafe;
    if (new_idx.empty()) { for (u32 v : allb) vmap[v] = -1; return; }
    m.pos.insert(m.pos.end(), new_pos.begin(), new_pos.end());
    m.nor.insert(m.nor.end(), new_nor.begin(), new_nor.end());
    m.col.insert(m.col.end(), new_col.begin(), new_col.end());
    m.idx.insert(m.idx.end(), new_idx.begin(), new_idx.end());
    m.V = (u32)(m.pos.size() / 3);
    if (update_ws) ws.add_triangles(m, F, new_idx.size() / 3);
    for (u32 v : allb) vmap[v] = -1;
}

// ============================================================================
// Winding repair + welded smooth normals
// ============================================================================
struct WeldKey { i64 x, y, z; bool operator==(const WeldKey& o) const { return x == o.x && y == o.y && z == o.z; } };
struct WeldHash {
    size_t operator()(const WeldKey& k) const {
        u64 h = (u64)k.x * 0x9E3779B185EBCA87ULL;
        h ^= (u64)k.y * 0xC2B2AE3D27D4EB4FULL + (h << 6) + (h >> 2);
        h ^= (u64)k.z * 0x165667B19E3779F9ULL + (h << 6) + (h >> 2);
        return (size_t)h;
    }
};

struct FlatWeldMap {
    // Structure-of-arrays open addressing: probes touch only the 8-byte key array (packed weld
    // keys use <=63 bits, so UINT64_MAX is a safe empty marker), halving probe cache traffic.
    std::vector<u64> keys;
    std::vector<u32> vals;
    size_t mask = 0;
    void init(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 2 + 16) cap <<= 1;
        keys.assign(cap, ~0ULL);
        vals.resize(cap);
        mask = cap - 1;
    }
    static inline u64 pack(i64 x, i64 y, i64 z) {
        return (((u64)x & 0x1FFFFFull) << 42) | (((u64)y & 0x1FFFFFull) << 21) | ((u64)z & 0x1FFFFFull);
    }
    static inline size_t hashk(u64 k) {
        k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33;
        return (size_t)k;
    }
    inline u32 find_or_insert(u64 key, u32 newval, bool& inserted) {
        size_t i = hashk(key) & mask;
        while (true) {
            u64 k = keys[i];
            if (k == ~0ULL) { keys[i] = key; vals[i] = newval; inserted = true; return newval; }
            if (k == key) { inserted = false; return vals[i]; }
            i = (i + 1) & mask;
        }
    }
};

struct WindingStats {
    long long components = 0, oriented_relative = 0, sign_adjusted = 0, closed_volume = 0, open_source = 0, ambiguous = 0;
    long long parallel_dropped = 0, conflicts_before_polish = 0;
    long long initial_conflicts = 0, initial_pairs = 0, nonmanifold = 0, boundary = 0;
    long long opposing_smooth = 0;
    bool winding_repaired = false, preserved_consistent = false;
    double conflict_ratio_before = 0.0;
    ConflictCounts before_polish, final_conflicts;
};

struct DSU {
    std::vector<u32> p, r;
    explicit DSU(size_t n = 0) { init(n); }
    void init(size_t n) { p.resize(n); r.assign(n, 0); std::iota(p.begin(), p.end(), 0u); }
    u32 find(u32 x) { while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; } return x; }
    bool unite(u32 a, u32 b) {
        a = find(a); b = find(b); if (a == b) return false;
        if (r[a] < r[b]) std::swap(a, b);
        p[b] = a; if (r[a] == r[b]) ++r[a]; return true;
    }
};

static void smooth_normals_welded(const std::vector<u32>& idx, const Mesh& m, const std::vector<u32>& welded, u32 ngroups, std::vector<float>& out_nor, bool geometric_fallback) {
    const size_t F = idx.size() / 3;
    const size_t V = m.V;
    std::vector<double> fn(3 * F);
    // float32 cross then cast double, matching numpy float32 positions
    #pragma omp parallel for schedule(static) if(g_fast && F > 200000)
    for (i64 fi = 0; fi < (i64)F; ++fi) {
        size_t f = (size_t)fi;
        u32 i0 = idx[f * 3], i1 = idx[f * 3 + 1], i2 = idx[f * 3 + 2];
        float x0 = m.pos[(size_t)i0 * 3], y0 = m.pos[(size_t)i0 * 3 + 1], z0 = m.pos[(size_t)i0 * 3 + 2];
        float x1 = m.pos[(size_t)i1 * 3], y1 = m.pos[(size_t)i1 * 3 + 1], z1 = m.pos[(size_t)i1 * 3 + 2];
        float x2 = m.pos[(size_t)i2 * 3], y2 = m.pos[(size_t)i2 * 3 + 1], z2 = m.pos[(size_t)i2 * 3 + 2];
        float ax = x1 - x0, ay = y1 - y0, az = z1 - z0;
        float bx = x2 - x0, by = y2 - y0, bz = z2 - z0;
        float cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
        fn[f * 3] = (double)cx; fn[f * 3 + 1] = (double)cy; fn[f * 3 + 2] = (double)cz;
    }
    std::vector<double> acc(3 * (size_t)ngroups, 0.0);
    for (int k = 0; k < 3; ++k) {
        for (size_t f = 0; f < F; ++f) {
            u32 g = welded[idx[f * 3 + k]];
            acc[(size_t)g * 3] += fn[f * 3];
            acc[(size_t)g * 3 + 1] += fn[f * 3 + 1];
            acc[(size_t)g * 3 + 2] += fn[f * 3 + 2];
        }
    }
    out_nor.assign(3 * V, 0.0f);
    // fallback uses old normals per vertex
    const std::vector<float>& fb = m.nor;
    #pragma omp parallel for schedule(static) if(g_fast && V > 200000)
    for (i64 vi = 0; vi < (i64)V; ++vi) {
        u32 g = welded[(size_t)vi];
        double x = acc[(size_t)g * 3], y = acc[(size_t)g * 3 + 1], z = acc[(size_t)g * 3 + 2];
        double l = rms_norm3(x, y, z);
        if (l > 1e-20) {
            out_nor[(size_t)vi * 3] = (float)(x / l); out_nor[(size_t)vi * 3 + 1] = (float)(y / l); out_nor[(size_t)vi * 3 + 2] = (float)(z / l);
        } else if (!geometric_fallback) {
            double fx = fb[(size_t)vi * 3], fy = fb[(size_t)vi * 3 + 1], fz = fb[(size_t)vi * 3 + 2];
            double fl = rms_norm3(fx, fy, fz);
            if (fl > 1e-20) { out_nor[(size_t)vi * 3] = (float)(fx / fl); out_nor[(size_t)vi * 3 + 1] = (float)(fy / fl); out_nor[(size_t)vi * 3 + 2] = (float)(fz / fl); }
            else { out_nor[(size_t)vi * 3] = 0.0f; out_nor[(size_t)vi * 3 + 1] = 1.0f; out_nor[(size_t)vi * 3 + 2] = 0.0f; }
        } else {
            out_nor[(size_t)vi * 3] = 0.0f; out_nor[(size_t)vi * 3 + 1] = 1.0f; out_nor[(size_t)vi * 3 + 2] = 0.0f;
        }
    }
}

static void compute_weld_groups(const Mesh& m, double weld_tolerance, std::vector<u32>& welded, u32& ngroups, bool fast) {
    const size_t V = m.V;
    welded.assign(V, 0);
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (size_t i = 0; i < V; ++i) for (int k = 0; k < 3; ++k) { double v = m.pos[i * 3 + k]; lo[k] = std::min(lo[k], v); hi[k] = std::max(hi[k], v); }
    double span = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    span = std::max(span, 1e-30);
    double denom = span * weld_tolerance;
    std::vector<WeldKey> keys(V);
    for (size_t i = 0; i < V; ++i) {
        keys[i].x = (i64)std::nearbyint(((double)m.pos[i * 3] - lo[0]) / denom);
        keys[i].y = (i64)std::nearbyint(((double)m.pos[i * 3 + 1] - lo[1]) / denom);
        keys[i].z = (i64)std::nearbyint(((double)m.pos[i * 3 + 2] - lo[2]) / denom);
    }
    i64 maxc = 0;
    for (size_t i = 0; i < V; ++i) maxc = std::max(maxc, std::max({keys[i].x, keys[i].y, keys[i].z}));
    if (fast && maxc <= 0x1FFFFF) {
        FlatWeldMap fm; fm.init(V);
        u32 g = 0;
        for (size_t i = 0; i < V; ++i) {
            bool ins = false;
            u64 k = FlatWeldMap::pack(keys[i].x, keys[i].y, keys[i].z);
            u32 v = fm.find_or_insert(k, g, ins);
            if (ins) ++g;
            welded[i] = v;
        }
        ngroups = g;
    } else if (fast) {
        std::unordered_map<WeldKey, u32, WeldHash> mp;
        mp.reserve(V * 2);
        mp.max_load_factor(0.7f);
        u32 g = 0;
        for (size_t i = 0; i < V; ++i) {
            auto it = mp.find(keys[i]);
            if (it == mp.end()) { mp.emplace(keys[i], g); welded[i] = g++; }
            else welded[i] = it->second;
        }
        ngroups = g;
    } else {
        std::map<std::tuple<i64, i64, i64>, u32> mp;
        u32 g = 0;
        for (size_t i = 0; i < V; ++i) {
            auto key = std::make_tuple(keys[i].x, keys[i].y, keys[i].z);
            auto it = mp.find(key);
            if (it == mp.end()) { mp.emplace(key, g); welded[i] = g++; }
            else welded[i] = it->second;
        }
        ngroups = g;
    }
}

// Reusable weld-group map for enhanced rounds: existing vertices keep their group ids; only
// appended hole-centre vertices are added (full rebuild if the bounding box expands).
struct WeldState {
    double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0}, denom = 1.0, span = 1.0;
    bool fast = true;
    std::vector<u32> welded;
    u32 ngroups = 0;
    bool use_flat = true;
    FlatWeldMap fmap;
    std::unordered_map<WeldKey, u32, WeldHash> mp;
    void init_full(const Mesh& m, double weld_tol, bool fmode) {
        fast = fmode;
        const size_t V = m.V;
        for (int k = 0; k < 3; ++k) { lo[k] = 1e300; hi[k] = -1e300; }
        for (size_t i = 0; i < V; ++i) for (int k = 0; k < 3; ++k) {
            double v = m.pos[i * 3 + k]; lo[k] = std::min(lo[k], v); hi[k] = std::max(hi[k], v);
        }
        span = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
        span = std::max(span, 1e-30);
        denom = span * weld_tol;
        welded.assign(V, 0);
        bool fits = fmode;
        std::vector<u64> wkeys;
        if (fmode) {
            wkeys.resize(V);
            std::atomic<int> bad{0};
            #pragma omp parallel for schedule(static) if(g_fast && V > 200000)
            for (i64 ii = 0; ii < (i64)V; ++ii) {
                size_t i = (size_t)ii;
                i64 x = (i64)std::nearbyint(((double)m.pos[i * 3] - lo[0]) / denom);
                i64 y = (i64)std::nearbyint(((double)m.pos[i * 3 + 1] - lo[1]) / denom);
                i64 z = (i64)std::nearbyint(((double)m.pos[i * 3 + 2] - lo[2]) / denom);
                if (x < 0 || x > 0x1FFFFF || y < 0 || y > 0x1FFFFF || z < 0 || z > 0x1FFFFF) { bad.store(1, std::memory_order_relaxed); wkeys[i] = 0; }
                else wkeys[i] = FlatWeldMap::pack(x, y, z);
            }
            fits = fmode && bad.load() == 0;
        }
        use_flat = fmode && fits;
        u32 g = 0;
        if (use_flat) {
            fmap.init(V);
            for (size_t i = 0; i < V; ++i) {
                bool ins = false;
                u32 v = fmap.find_or_insert(wkeys[i], g, ins);
                if (ins) ++g;
                welded[i] = v;
            }
        } else {
            mp.clear();
            mp.reserve(V * 2);
            mp.max_load_factor(0.7f);
            for (size_t i = 0; i < V; ++i) {
                WeldKey key;
                key.x = (i64)std::nearbyint(((double)m.pos[i * 3] - lo[0]) / denom);
                key.y = (i64)std::nearbyint(((double)m.pos[i * 3 + 1] - lo[1]) / denom);
                key.z = (i64)std::nearbyint(((double)m.pos[i * 3 + 2] - lo[2]) / denom);
                auto it = mp.find(key);
                if (it == mp.end()) { mp.emplace(key, g); welded[i] = g++; }
                else welded[i] = it->second;
            }
        }
        ngroups = g;
        cache_ready = false;
        normal_last_F = 0;
        nfn.clear();
        nacc.clear();
        grp_off.clear(); grp_verts.clear(); dirty_flag.clear(); dirty_list.clear();
    }
    // Incremental canonical-normal cache: faces are only appended after winding in the enhanced
    // pipeline, so computing each face normal once and accumulating only appended faces is
    // mathematically the same full area-weighted welded normal while avoiding repeated O(F)
    // scatter-add passes on every topology iteration.
    bool cache_ready = false;
    size_t normal_last_F = 0;
    std::vector<double> nfn;
    std::vector<double> nacc;
    std::vector<u32> grp_off, grp_verts;
    std::vector<uint8_t> dirty_flag;
    std::vector<u32> dirty_list;
    void build_group_csr() {
        size_t nv = welded.size();
        grp_off.assign((size_t)ngroups + 1, 0);
        for (size_t i = 0; i < nv; ++i) ++grp_off[(size_t)welded[i] + 1];
        for (size_t g = 0; g < (size_t)ngroups; ++g) grp_off[g + 1] += grp_off[g];
        grp_verts.resize(nv);
        std::vector<u32> cur(grp_off.begin(), grp_off.end() - 1);
        for (size_t i = 0; i < nv; ++i) grp_verts[cur[welded[i]]++] = (u32)i;
    }
    void ensure(const Mesh& m, double weld_tol, bool fmode) {
        if (welded.empty() || fast != fmode) { init_full(m, weld_tol, fmode); return; }
        const size_t V = m.V;
        if (V < welded.size()) { init_full(m, weld_tol, fmode); return; }
        if (V == welded.size()) return;
        size_t oldV = welded.size();
        bool out = false;
        for (size_t i = oldV; i < V && !out; ++i) for (int k = 0; k < 3; ++k) {
            double v = m.pos[i * 3 + k];
            if (v < lo[k] || v > hi[k]) { out = true; break; }
        }
        if (out) { init_full(m, weld_tol, fmode); return; }
        welded.resize(V, 0);
        for (size_t i = oldV; i < V; ++i) {
            i64 x = (i64)std::nearbyint(((double)m.pos[i * 3] - lo[0]) / denom);
            i64 y = (i64)std::nearbyint(((double)m.pos[i * 3 + 1] - lo[1]) / denom);
            i64 z = (i64)std::nearbyint(((double)m.pos[i * 3 + 2] - lo[2]) / denom);
            if (use_flat) {
                bool ins = false;
                u32 v = fmap.find_or_insert(FlatWeldMap::pack(x, y, z), ngroups, ins);
                if (ins) ++ngroups;
                welded[i] = v;
            } else {
                WeldKey key{x, y, z};
                auto it = mp.find(key);
                if (it == mp.end()) { mp.emplace(key, ngroups); welded[i] = ngroups++; }
                else welded[i] = it->second;
            }
        }
    }
    void compute_normals(Mesh& m, double weld_tol, bool fmode) {
        ensure(m, weld_tol, fmode);
        const size_t F = m.idx.size() / 3;
        const size_t V = m.V;
        if (nacc.size() < (size_t)ngroups * 3) nacc.resize((size_t)ngroups * 3, 0.0);
        if (!cache_ready || F < normal_last_F) {
            nfn.assign((size_t)F * 3, 0.0);
            std::fill(nacc.begin(), nacc.end(), 0.0);
            if (F > 0) {
                #pragma omp parallel for schedule(static) if(g_fast && F > 200000)
                for (i64 fi = 0; fi < (i64)F; ++fi) {
                    size_t f = (size_t)fi;
                    u32 i0 = m.idx[f * 3], i1 = m.idx[f * 3 + 1], i2 = m.idx[f * 3 + 2];
                    float x0 = m.pos[(size_t)i0 * 3], y0 = m.pos[(size_t)i0 * 3 + 1], z0 = m.pos[(size_t)i0 * 3 + 2];
                    float x1 = m.pos[(size_t)i1 * 3], y1 = m.pos[(size_t)i1 * 3 + 1], z1 = m.pos[(size_t)i1 * 3 + 2];
                    float x2 = m.pos[(size_t)i2 * 3], y2 = m.pos[(size_t)i2 * 3 + 1], z2 = m.pos[(size_t)i2 * 3 + 2];
                    float ax = x1 - x0, ay = y1 - y0, az = z1 - z0;
                    float bx = x2 - x0, by = y2 - y0, bz = z2 - z0;
                    float cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
                    nfn[f * 3] = (double)cx; nfn[f * 3 + 1] = (double)cy; nfn[f * 3 + 2] = (double)cz;
                }
                for (int k = 0; k < 3; ++k) {
                    for (size_t f = 0; f < F; ++f) {
                        u32 g = welded[m.idx[f * 3 + k]];
                        nacc[(size_t)g * 3] += nfn[f * 3];
                        nacc[(size_t)g * 3 + 1] += nfn[f * 3 + 1];
                        nacc[(size_t)g * 3 + 2] += nfn[f * 3 + 2];
                    }
                }
            }
            normal_last_F = F;
            cache_ready = true;
            build_group_csr();
            dirty_flag.assign(ngroups, 0);
        } else if (F > normal_last_F) {
            size_t oldF = normal_last_F;
            if (grp_off.size() != (size_t)ngroups + 1 || grp_verts.size() != welded.size()) {
                build_group_csr();
                dirty_flag.assign(ngroups, 0);
            }
            if (dirty_flag.size() < (size_t)ngroups) dirty_flag.resize(ngroups, 0);
            dirty_list.clear();
            auto mark = [&](u32 g) { if (!dirty_flag[g]) { dirty_flag[g] = 1; dirty_list.push_back(g); } };
            nfn.resize((size_t)F * 3, 0.0);
            for (size_t f = oldF; f < F; ++f) {
                u32 i0 = m.idx[f * 3], i1 = m.idx[f * 3 + 1], i2 = m.idx[f * 3 + 2];
                float x0 = m.pos[(size_t)i0 * 3], y0 = m.pos[(size_t)i0 * 3 + 1], z0 = m.pos[(size_t)i0 * 3 + 2];
                float x1 = m.pos[(size_t)i1 * 3], y1 = m.pos[(size_t)i1 * 3 + 1], z1 = m.pos[(size_t)i1 * 3 + 2];
                float x2 = m.pos[(size_t)i2 * 3], y2 = m.pos[(size_t)i2 * 3 + 1], z2 = m.pos[(size_t)i2 * 3 + 2];
                float ax = x1 - x0, ay = y1 - y0, az = z1 - z0;
                float bx = x2 - x0, by = y2 - y0, bz = z2 - z0;
                float cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
                nfn[f * 3] = (double)cx; nfn[f * 3 + 1] = (double)cy; nfn[f * 3 + 2] = (double)cz;
                u32 g0 = welded[i0], g1 = welded[i1], g2 = welded[i2];
                nacc[(size_t)g0 * 3] += nfn[f * 3]; nacc[(size_t)g0 * 3 + 1] += nfn[f * 3 + 1]; nacc[(size_t)g0 * 3 + 2] += nfn[f * 3 + 2];
                nacc[(size_t)g1 * 3] += nfn[f * 3]; nacc[(size_t)g1 * 3 + 1] += nfn[f * 3 + 1]; nacc[(size_t)g1 * 3 + 2] += nfn[f * 3 + 2];
                nacc[(size_t)g2 * 3] += nfn[f * 3]; nacc[(size_t)g2 * 3 + 1] += nfn[f * 3 + 1]; nacc[(size_t)g2 * 3 + 2] += nfn[f * 3 + 2];
                mark(g0); mark(g1); mark(g2);
            }
            normal_last_F = F;
            // Only vertices whose welded group received a new face can change; update those in
            // place (bit-identical to a full recomputation because the per-group value is unchanged
            // for all other groups).
            if (m.nor.size() < (size_t)V * 3) m.nor.resize((size_t)V * 3, 0.0f);
            for (u32 g : dirty_list) {
                double x = nacc[(size_t)g * 3], y = nacc[(size_t)g * 3 + 1], z = nacc[(size_t)g * 3 + 2];
                double l = rms_norm3(x, y, z);
                float nx, ny, nz;
                if (l > 1e-20) { nx = (float)(x / l); ny = (float)(y / l); nz = (float)(z / l); }
                else { nx = 0.0f; ny = 1.0f; nz = 0.0f; }
                for (u32 k = grp_off[g]; k < grp_off[g + 1]; ++k) {
                    u32 vi = grp_verts[k];
                    m.nor[(size_t)vi * 3] = nx; m.nor[(size_t)vi * 3 + 1] = ny; m.nor[(size_t)vi * 3 + 2] = nz;
                }
                dirty_flag[g] = 0;
            }
            return;
        }
        std::vector<float> out((size_t)V * 3, 0.0f);
        #pragma omp parallel for schedule(static) if(g_fast && V > 200000)
        for (i64 vi = 0; vi < (i64)V; ++vi) {
            u32 g = welded[(size_t)vi];
            double x = nacc[(size_t)g * 3], y = nacc[(size_t)g * 3 + 1], z = nacc[(size_t)g * 3 + 2];
            double l = rms_norm3(x, y, z);
            if (l > 1e-20) {
                out[(size_t)vi * 3] = (float)(x / l); out[(size_t)vi * 3 + 1] = (float)(y / l); out[(size_t)vi * 3 + 2] = (float)(z / l);
            } else {
                out[(size_t)vi * 3] = 0.0f; out[(size_t)vi * 3 + 1] = 1.0f; out[(size_t)vi * 3 + 2] = 0.0f;
            }
        }
        m.nor.swap(out);
    }
};

static void stage_winding(Mesh& m, const Params& pm, WindingStats& ws, std::vector<u32>& welded_out, u32& ngroups_out, bool manifold_only = false, const std::vector<float>* face_align_sums = nullptr, const std::vector<u32>* supplied_welded = nullptr, u32 supplied_ngroups = 0, EdgeTable* out_et = nullptr, bool stable_fixed_point = false, bool suppress_sign_always = false, bool max_key_mst = false) {
    const size_t F = m.idx.size() / 3;
    const size_t V = m.V;
    auto prof_now = []() { return std::chrono::duration<double>(std::chrono::high_resolution_clock::now().time_since_epoch()).count(); };
    double p_t = prof_now();
    auto pmark = [&](const char* nm) { double t = prof_now(); if (std::getenv("TC_PROF")) std::fprintf(stderr, "  [wind] %s %.4f%c", nm, t - p_t, 10); p_t = t; };
    EdgeTable et;
    build_edge_table(m.idx, et, pm.fast);
    ConflictCounts init = count_conflicts(m.idx, et);
    pmark("et_conf");
    ws.initial_conflicts = init.conflicts; ws.initial_pairs = init.pairs; ws.nonmanifold = init.nonmanifold; ws.boundary = init.boundary;
    double ratio = (double)init.conflicts / (double)std::max<long long>(init.pairs, 1);
    ws.conflict_ratio_before = ratio;
    double manifold_ratio = (double)init.m_conflicts / (double)std::max<long long>(init.m_pairs, 1);
    bool already = pm.repair_orientation && ((stable_fixed_point ? manifold_ratio : ratio) <= pm.consistency_threshold);
    ws.preserved_consistent = already;
    std::vector<u32> idx = m.idx;
    if (!pm.repair_orientation) {
        ws.winding_repaired = false;
        ws.final_conflicts = init;
        compute_weld_groups(m, pm.weld_tolerance, welded_out, ngroups_out, pm.fast);
        return;
    }
    ws.winding_repaired = !already;
    std::vector<u32> flipped_comp;
    std::vector<uint8_t> rel_flip(F, 0);
    long long oriented_rel = 0;
    std::vector<int32_t> label(F, 0);
    int ncomp = 0;
    if (!already) {
        // Facet-pair key: when F < 2^24, packing (fa,fb) into 24+24 bits has identical
        // lexicographic order to the 32+32-bit key and enables 3-pass 17-bit radix sorting.
        // Constraints are stored as parallel (pair key, packed metadata) arrays and sorted
        // directly, avoiding a 24-byte struct, an index array and the random-order dedupe gather.
        const bool compact_pair = F < (1u << 24);
        std::vector<u64> cpk;
        std::vector<u32> cmeta;
        cpk.reserve(init.pairs);
        cmeta.reserve(init.pairs);
        for (size_t e = 0; e < et.ukey.size(); ++e) {
            u32 c = et.count[e];
            if (c < 2) continue;
            if (manifold_only && c != 2) continue;
            u32 s = et.start[e];
            u32 href = et.he_order[s];
            u32 fref = href / 3, lref = href - fref * 3;
            u32 uref = m.idx[href], vref = m.idx[fref * 3 + (lref == 2 ? 0 : lref + 1)];
            bool dref = uref < vref;
            u32 mult = std::min<u32>(c, 255);
            u32 prefbit = (c == 2) ? 0u : 1u;
            for (u32 r = 1; r < c; ++r) {
                u32 hocc = et.he_order[s + r];
                u32 focc = hocc / 3, locc = hocc - focc * 3;
                if (focc == fref) continue;
                u32 uocc = m.idx[hocc], vocc = m.idx[focc * 3 + (locc == 2 ? 0 : locc + 1)];
                bool docc = uocc < vocc;
                u32 fa = fref < focc ? fref : focc;
                u32 fb = fref < focc ? focc : fref;
                u64 pair;
                if (compact_pair) pair = max_key_mst ? (((u64)fb << 24) | (u64)fa) : (((u64)fa << 24) | (u64)fb);
                else pair = max_key_mst ? (((u64)fb << 32) | (u64)fa) : (((u64)fa << 32) | (u64)fb);
                u32 parity = (dref == docc) ? 1u : 0u;
                cpk.push_back(pair);
                cmeta.push_back((prefbit << 9) | (mult << 1) | parity);
            }
        }
        ws.parallel_dropped = 0;
        pmark("cons_build");
        // sort constraints by pair key (stable: equal keys keep edge/occurrence order)
        sort_u64_pairs(cpk, cmeta, pm.fast);
        // chosen edges sorted by pairkey (scan picks first preferred mult==2 entry, else first)
        struct Chosen { u32 fa, fb; uint8_t parity, mult; };
        std::vector<Chosen> chosen;
        chosen.reserve(cpk.size());
        size_t i = 0;
        while (i < cpk.size()) {
            size_t j = i + 1;
            u64 key = cpk[i];
            while (j < cpk.size() && cpk[j] == key) ++j;
            size_t pick = i;
            for (size_t k = i; k < j; ++k) if (((cmeta[k] >> 9) & 1u) == 0u) { pick = k; break; }
            if (j - i > 1) ws.parallel_dropped += (long long)(j - i - 1);
            u64 kk = cpk[pick]; u32 meta = cmeta[pick];
            u32 x, y;
            if (compact_pair) { x = (u32)(kk >> 24); y = (u32)(kk & 0xFFFFFFu); }
            else { x = (u32)(kk >> 32); y = (u32)(kk & 0xFFFFFFFFu); }
            chosen.push_back({x, y, (uint8_t)(meta & 1u), (uint8_t)((meta >> 1) & 0xFFu)});
            i = j;
        }
        cpk.clear(); cpk.shrink_to_fit();
        cmeta.clear(); cmeta.shrink_to_fit();
        pmark("dedupe");
        // MST/forest: Kruskal weight 1 then weight 2, pairkey ascending within each weight.
        DSU mst(F);
        struct TEdge { u32 other; uint8_t parity; };
        std::vector<u32> deg(F, 0);
        std::vector<std::tuple<u32, u32, uint8_t>> tree_edges;
        tree_edges.reserve(F);
        for (int passw = 0; passw < 2; ++passw) {
            for (auto& c : chosen) {
                bool is1 = c.mult == 2;
                if ((passw == 0) != is1) continue;
                if (mst.unite(c.fa, c.fb)) {
                    tree_edges.emplace_back(c.fa, c.fb, c.parity);
                    ++deg[c.fa]; ++deg[c.fb];
                }
            }
        }
        // tree CSR adjacency
        std::vector<u32> toff(F + 1, 0);
        for (size_t f = 0; f < F; ++f) toff[f + 1] = toff[f] + deg[f];
        std::vector<u32> tcur(toff.begin(), toff.end() - 1);
        std::vector<u32> tnbr(2 * tree_edges.size());
        std::vector<uint8_t> tpar(2 * tree_edges.size());
        for (auto& te : tree_edges) {
            u32 a, b; uint8_t par; std::tie(a, b, par) = te;
            u32 pa = tcur[a]++; tnbr[pa] = b; tpar[pa] = par;
            u32 pb = tcur[b]++; tnbr[pb] = a; tpar[pb] = par;
        }
        // BFS each tree component: labels are assigned in first-face ascending order, identical to
        // the previous DSU labeling pass but without a second union-find pass over all constraints.
        std::vector<uint8_t> visited(F, 0), rel(F, 0);
        std::vector<u32> stack; stack.reserve(F);
        ncomp = 0;
        for (size_t f = 0; f < F; ++f) {
            if (visited[f]) continue;
            u32 r = (u32)f;
            rel[r] = 0; visited[r] = 1; label[r] = ncomp; stack.clear(); stack.push_back(r);
            while (!stack.empty()) {
                u32 u = stack.back(); stack.pop_back();
                for (u32 k = toff[u]; k < toff[u + 1]; ++k) {
                    u32 w = tnbr[k];
                    if (!visited[w]) { visited[w] = 1; rel[w] = rel[u] ^ tpar[k]; label[w] = ncomp; stack.push_back(w); }
                }
            }
            ++ncomp;
        }
        long long conflicts = 0;
        for (auto& c : chosen) {
            if ((c.parity ^ rel[c.fa] ^ rel[c.fb]) != 0) ++conflicts;
        }
        ws.conflicts_before_polish = conflicts;
        pmark("mst_bfs");
        for (size_t f = 0; f < F; ++f) rel_flip[f] = rel[f];
        // apply relative flips
        for (size_t f = 0; f < F; ++f) if (rel_flip[f]) { std::swap(idx[f * 3 + 1], idx[f * 3 + 2]); ++oriented_rel; }
        if (suppress_sign_always) {
            // Final fixed-point call: component sign/volume/alignment statistics are unused because
            // global sign flips are suppressed; skip those O(F) passes entirely.
            ws.components = ncomp; ws.oriented_relative = oriented_rel; ws.sign_adjusted = 0;
            ws.closed_volume = ws.open_source = ws.ambiguous = 0;
        } else {
        // bad components
        std::vector<uint8_t> bad(ncomp, 0);
        for (size_t f = 0; f < F; ++f) {
            u32 he = (u32)(f * 3);
            if (et.count[et.edge_of_he[he]] != 2 || et.count[et.edge_of_he[he + 1]] != 2 || et.count[et.edge_of_he[he + 2]] != 2) bad[label[f]] = 1;
        }
        for (auto& c : chosen) {
            if ((c.parity ^ rel[c.fa] ^ rel[c.fb]) != 0) { bad[label[c.fa]] = 1; bad[label[c.fb]] = 1; }
        }
        // per-component alignment + volume in face order
        std::vector<double> align_sum(ncomp, 0.0), abs_align(ncomp, 0.0);
        std::vector<double> centers(3 * (size_t)ncomp, 0.0);
        for (size_t f = 0; f < F; ++f) {
            u32 i0 = idx[f * 3], i1 = idx[f * 3 + 1], i2 = idx[f * 3 + 2];
            const float* p0 = &m.pos[(size_t)i0 * 3]; const float* p1 = &m.pos[(size_t)i1 * 3]; const float* p2 = &m.pos[(size_t)i2 * 3];
            double ax = (double)p1[0] - p0[0], ay = (double)p1[1] - p0[1], az = (double)p1[2] - p0[2];
            double bx = (double)p2[0] - p0[0], by = (double)p2[1] - p0[1], bz = (double)p2[2] - p0[2];
            double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
            double vx, vy, vz;
            if (face_align_sums && face_align_sums->size() >= (f + 1) * 3) {
                vx = (double)(*face_align_sums)[f * 3]; vy = (double)(*face_align_sums)[f * 3 + 1]; vz = (double)(*face_align_sums)[f * 3 + 2];
            } else {
                vx = (double)m.nor[(size_t)i0 * 3] + m.nor[(size_t)i1 * 3] + m.nor[(size_t)i2 * 3];
                vy = (double)m.nor[(size_t)i0 * 3 + 1] + m.nor[(size_t)i1 * 3 + 1] + m.nor[(size_t)i2 * 3 + 1];
                vz = (double)m.nor[(size_t)i0 * 3 + 2] + m.nor[(size_t)i1 * 3 + 2] + m.nor[(size_t)i2 * 3 + 2];
            }
            double al = cx * vx + cy * vy + cz * vz;
            int c = label[f];
            align_sum[c] += al; abs_align[c] += std::fabs(al);
            centers[(size_t)c * 3] += ((double)p0[0] + p1[0] + p2[0]) / 3.0;
            centers[(size_t)c * 3 + 1] += ((double)p0[1] + p1[1] + p2[1]) / 3.0;
            centers[(size_t)c * 3 + 2] += ((double)p0[2] + p1[2] + p2[2]) / 3.0;
        }
        std::vector<double> fcount(ncomp, 0.0), cmn(3, 0.0);
        for (size_t f = 0; f < F; ++f) fcount[label[f]] += 1.0;
        for (int c = 0; c < ncomp; ++c) {
            double k = std::max(fcount[c], 1.0);
            centers[(size_t)c * 3] /= k; centers[(size_t)c * 3 + 1] /= k; centers[(size_t)c * 3 + 2] /= k;
            cmn[0] += centers[(size_t)c * 3]; cmn[1] += centers[(size_t)c * 3 + 1]; cmn[2] += centers[(size_t)c * 3 + 2];
        }
        cmn[0] /= ncomp; cmn[1] /= ncomp; cmn[2] /= ncomp;
        std::vector<double> volume(ncomp, 0.0), vol_scale(ncomp, 0.0);
        for (size_t f = 0; f < F; ++f) {
            u32 i0 = idx[f * 3], i1 = idx[f * 3 + 1], i2 = idx[f * 3 + 2];
            const float* p0 = &m.pos[(size_t)i0 * 3]; const float* p1 = &m.pos[(size_t)i1 * 3]; const float* p2 = &m.pos[(size_t)i2 * 3];
            double ax = (double)p1[0] - p0[0], ay = (double)p1[1] - p0[1], az = (double)p1[2] - p0[2];
            double bx = (double)p2[0] - p0[0], by = (double)p2[1] - p0[1], bz = (double)p2[2] - p0[2];
            double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
            double area = rms_norm3(cx, cy, cz);
            int c = label[f];
            double q0x = (double)p0[0] - centers[(size_t)c * 3], q0y = (double)p0[1] - centers[(size_t)c * 3 + 1], q0z = (double)p0[2] - centers[(size_t)c * 3 + 2];
            double q1x = (double)p1[0] - centers[(size_t)c * 3], q1y = (double)p1[1] - centers[(size_t)c * 3 + 1], q1z = (double)p1[2] - centers[(size_t)c * 3 + 2];
            double q2x = (double)p2[0] - centers[(size_t)c * 3], q2y = (double)p2[1] - centers[(size_t)c * 3 + 1], q2z = (double)p2[2] - centers[(size_t)c * 3 + 2];
            double v6 = q0x * (q1y * q2z - q1z * q2y) + q0y * (q1z * q2x - q1x * q2z) + q0z * (q1x * q2y - q1y * q2x);
            volume[c] += v6;
            double dx = centers[(size_t)c * 3] - cmn[0], dy = centers[(size_t)c * 3 + 1] - cmn[1], dz = centers[(size_t)c * 3 + 2] - cmn[2];
            vol_scale[c] += area * rms_norm3(dx, dy, dz);
        }
        std::vector<uint8_t> gflip(ncomp, 0);
        long long closed_count = 0, open_count = 0, ambig = 0, sign_adj = 0;
        for (int c = 0; c < ncomp; ++c) {
            bool closed = !bad[c];
            bool strong = false;
            if (closed) {
                strong = std::fabs(volume[c]) > 1e-8 * std::max(vol_scale[c], 1e-30);
                if (strong) { ++closed_count; if (volume[c] < 0) gflip[c] = 1; }
            }
            if (!strong) {
                ++open_count;
                if (align_sum[c] < 0) gflip[c] = 1;
                if (abs_align[c] <= 1e-12 * std::max(std::fabs(align_sum[c]), 1e-30)) ++ambig;
            }
        }
        // In the enhanced profile, a mesh whose relative winding is already a fixed point
        // (oriented_rel == 0) must not have whole components flipped by the volume/source sign
        // heuristic on a re-run: post-winding safe caps can turn previously open components into
        // closed ones, and re-running the volume heuristic would otherwise not be idempotent.
        if (suppress_sign_always || (stable_fixed_point && oriented_rel == 0)) {
            for (int c = 0; c < ncomp; ++c) gflip[c] = 0;
        }
        for (int c = 0; c < ncomp; ++c) if (gflip[c]) ++sign_adj;
        for (size_t f = 0; f < F; ++f) if (gflip[label[f]]) { std::swap(idx[f * 3 + 1], idx[f * 3 + 2]); rel_flip[f] ^= 1; }
        ws.components = ncomp; ws.oriented_relative = oriented_rel; ws.sign_adjusted = sign_adj;
        ws.closed_volume = closed_count; ws.open_source = open_count; ws.ambiguous = ambig;
        }
    } else if (suppress_sign_always) {
        // Already-consistent relative winding with all global sign flips suppressed: idx is unchanged
        // and no alignment/volume statistics are needed for the final fixed-point confirmation.
        ws.components = 0; ws.oriented_relative = 0; ws.sign_adjusted = 0;
        ws.closed_volume = ws.open_source = ws.ambiguous = 0;
        ws.conflicts_before_polish = init.conflicts;
    } else {
        // Already-consistent relative winding: preserve idx, but still perform the component
        // outward sign check (closed -> signed volume, open/non-manifold -> source normals).
        DSU dsu(F);
        for (size_t e = 0; e < et.ukey.size(); ++e) {
            if (et.count[e] < 2) continue;
            u32 h0 = et.he_order[et.start[e]];
            for (u32 r = 1; r < et.count[e]; ++r) {
                u32 h1 = et.he_order[et.start[e] + r];
                if (h0 / 3 != h1 / 3) dsu.unite(h0 / 3, h1 / 3);
            }
        }
        std::vector<int32_t> rl(F, -1);
        for (size_t f = 0; f < F; ++f) { u32 r = dsu.find((u32)f); if (rl[r] == -1) rl[r] = ncomp++; label[f] = rl[r]; }
        std::vector<uint8_t> bad(ncomp, 0);
        for (size_t f = 0; f < F; ++f) {
            u32 he = (u32)(f * 3);
            if (et.count[et.edge_of_he[he]] != 2 || et.count[et.edge_of_he[he + 1]] != 2 || et.count[et.edge_of_he[he + 2]] != 2) bad[label[f]] = 1;
        }
        for (size_t e = 0; e < et.ukey.size(); ++e) {
            u32 c = et.count[e];
            if (c < 2) continue;
            u32 href = et.he_order[et.start[e]];
            u32 fref = href / 3, lref = href - fref * 3;
            u32 uref = m.idx[href], vref = m.idx[fref * 3 + (lref == 2 ? 0 : lref + 1)];
            bool dref = uref < vref;
            for (u32 r = 1; r < c; ++r) {
                u32 hocc = et.he_order[et.start[e] + r];
                u32 focc = hocc / 3, locc = hocc - focc * 3;
                if (focc == fref) continue;
                u32 uocc = m.idx[hocc], vocc = m.idx[focc * 3 + (locc == 2 ? 0 : locc + 1)];
                if (dref == (uocc < vocc)) { bad[label[fref]] = 1; bad[label[focc]] = 1; }
            }
        }
        std::vector<double> align_sum(ncomp, 0.0), abs_align(ncomp, 0.0);
        std::vector<double> centers(3 * (size_t)ncomp, 0.0);
        for (size_t f = 0; f < F; ++f) {
            u32 i0 = m.idx[f * 3], i1 = m.idx[f * 3 + 1], i2 = m.idx[f * 3 + 2];
            const float* p0 = &m.pos[(size_t)i0 * 3]; const float* p1 = &m.pos[(size_t)i1 * 3]; const float* p2 = &m.pos[(size_t)i2 * 3];
            double ax = (double)p1[0] - p0[0], ay = (double)p1[1] - p0[1], az = (double)p1[2] - p0[2];
            double bx = (double)p2[0] - p0[0], by = (double)p2[1] - p0[1], bz = (double)p2[2] - p0[2];
            double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
            double vx = (double)m.nor[(size_t)i0 * 3] + m.nor[(size_t)i1 * 3] + m.nor[(size_t)i2 * 3];
            double vy = (double)m.nor[(size_t)i0 * 3 + 1] + m.nor[(size_t)i1 * 3 + 1] + m.nor[(size_t)i2 * 3 + 1];
            double vz = (double)m.nor[(size_t)i0 * 3 + 2] + m.nor[(size_t)i1 * 3 + 2] + m.nor[(size_t)i2 * 3 + 2];
            double al = cx * vx + cy * vy + cz * vz;
            int c = label[f];
            align_sum[c] += al; abs_align[c] += std::fabs(al);
            centers[(size_t)c * 3] += ((double)p0[0] + p1[0] + p2[0]) / 3.0;
            centers[(size_t)c * 3 + 1] += ((double)p0[1] + p1[1] + p2[1]) / 3.0;
            centers[(size_t)c * 3 + 2] += ((double)p0[2] + p1[2] + p2[2]) / 3.0;
        }
        std::vector<double> fcount(ncomp, 0.0), cmn(3, 0.0);
        for (size_t f = 0; f < F; ++f) fcount[label[f]] += 1.0;
        for (int c = 0; c < ncomp; ++c) {
            double k = std::max(fcount[c], 1.0);
            centers[(size_t)c * 3] /= k; centers[(size_t)c * 3 + 1] /= k; centers[(size_t)c * 3 + 2] /= k;
            cmn[0] += centers[(size_t)c * 3]; cmn[1] += centers[(size_t)c * 3 + 1]; cmn[2] += centers[(size_t)c * 3 + 2];
        }
        cmn[0] /= std::max(ncomp, 1); cmn[1] /= std::max(ncomp, 1); cmn[2] /= std::max(ncomp, 1);
        std::vector<double> volume(ncomp, 0.0), vol_scale(ncomp, 0.0);
        for (size_t f = 0; f < F; ++f) {
            u32 i0 = m.idx[f * 3], i1 = m.idx[f * 3 + 1], i2 = m.idx[f * 3 + 2];
            const float* p0 = &m.pos[(size_t)i0 * 3]; const float* p1 = &m.pos[(size_t)i1 * 3]; const float* p2 = &m.pos[(size_t)i2 * 3];
            double ax = (double)p1[0] - p0[0], ay = (double)p1[1] - p0[1], az = (double)p1[2] - p0[2];
            double bx = (double)p2[0] - p0[0], by = (double)p2[1] - p0[1], bz = (double)p2[2] - p0[2];
            double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
            double area = rms_norm3(cx, cy, cz);
            int c = label[f];
            double q0x = (double)p0[0] - centers[(size_t)c * 3], q0y = (double)p0[1] - centers[(size_t)c * 3 + 1], q0z = (double)p0[2] - centers[(size_t)c * 3 + 2];
            double q1x = (double)p1[0] - centers[(size_t)c * 3], q1y = (double)p1[1] - centers[(size_t)c * 3 + 1], q1z = (double)p1[2] - centers[(size_t)c * 3 + 2];
            double q2x = (double)p2[0] - centers[(size_t)c * 3], q2y = (double)p2[1] - centers[(size_t)c * 3 + 1], q2z = (double)p2[2] - centers[(size_t)c * 3 + 2];
            double v6 = q0x * (q1y * q2z - q1z * q2y) + q0y * (q1z * q2x - q1x * q2z) + q0z * (q1x * q2y - q1y * q2x);
            volume[c] += v6;
            double dx = centers[(size_t)c * 3] - cmn[0], dy = centers[(size_t)c * 3 + 1] - cmn[1], dz = centers[(size_t)c * 3 + 2] - cmn[2];
            vol_scale[c] += area * rms_norm3(dx, dy, dz);
        }
        std::vector<uint8_t> gflip(ncomp, 0);
        long long closed_count = 0, open_count = 0, ambig = 0, sign_adj = 0;
        for (int c = 0; c < ncomp; ++c) {
            bool closed = !bad[c];
            bool strong = false;
            if (closed) {
                strong = std::fabs(volume[c]) > 1e-8 * std::max(vol_scale[c], 1e-30);
                if (strong) { ++closed_count; if (volume[c] < 0) gflip[c] = 1; }
            }
            if (!strong) {
                ++open_count;
                if (align_sum[c] < 0) gflip[c] = 1;
                if (abs_align[c] <= 1e-12 * std::max(std::fabs(align_sum[c]), 1e-30)) ++ambig;
            }
        }
        if (suppress_sign_always || (stable_fixed_point && already)) {
            for (int c = 0; c < ncomp; ++c) gflip[c] = 0;
        }
        for (int c = 0; c < ncomp; ++c) if (gflip[c]) ++sign_adj;
        for (size_t f = 0; f < F; ++f) if (gflip[label[f]]) { std::swap(idx[f * 3 + 1], idx[f * 3 + 2]); rel_flip[f] ^= 1; }
        ws.components = ncomp; ws.oriented_relative = 0; ws.sign_adjusted = sign_adj;
        ws.closed_volume = closed_count; ws.open_source = open_count; ws.ambiguous = ambig;
        ws.conflicts_before_polish = init.conflicts;
    }
    pmark("align");
    // polish (0 iterations): opposing count stats only (actual flips if >0 not needed for delivered params; implement loop)
    std::vector<u32> welded; u32 ngroups = 0;
    if (supplied_welded && supplied_welded->size() >= V && supplied_ngroups > 0) {
        welded = *supplied_welded;
        if (welded.size() > V) welded.resize(V);
        ngroups = supplied_ngroups;
    } else {
        compute_weld_groups(m, pm.weld_tolerance, welded, ngroups, pm.fast);
    }
    std::vector<float> wnor;
    smooth_normals_welded(idx, m, welded, ngroups, wnor, pm.profile == "enhanced");
    pmark("normals");
    if (pm.polish_iterations > 0) {
        // simple normal-guided iteration to support the CLI option
        for (int it = 0; it < pm.polish_iterations; ++it) {
            long long badc = 0;
            for (size_t f = 0; f < F; ++f) {
                u32 i0 = idx[f * 3], i1 = idx[f * 3 + 1], i2 = idx[f * 3 + 2];
                const float* p0 = &m.pos[(size_t)i0 * 3]; const float* p1 = &m.pos[(size_t)i1 * 3]; const float* p2 = &m.pos[(size_t)i2 * 3];
                double ax = (double)p1[0] - p0[0], ay = (double)p1[1] - p0[1], az = (double)p1[2] - p0[2];
                double bx = (double)p2[0] - p0[0], by = (double)p2[1] - p0[1], bz = (double)p2[2] - p0[2];
                double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
                double vx = (double)wnor[i0 * 3] + wnor[i1 * 3] + wnor[i2 * 3];
                double vy = (double)wnor[i0 * 3 + 1] + wnor[i1 * 3 + 1] + wnor[i2 * 3 + 1];
                double vz = (double)wnor[i0 * 3 + 2] + wnor[i1 * 3 + 2] + wnor[i2 * 3 + 2];
                if (cx * vx + cy * vy + cz * vz < 0) { std::swap(idx[f * 3 + 1], idx[f * 3 + 2]); rel_flip[f] ^= 1; ++badc; }
            }
            smooth_normals_welded(idx, m, welded, ngroups, wnor, pm.profile == "enhanced");
            if (badc == 0) break;
        }
    }
    // opposing count final (diagnostic statistic of the initial pass; skipped on the final
    // suppressed-sign fixed-point call where it cannot change any output).
    long long opp = 0;
    if (!suppress_sign_always) for (size_t f = 0; f < F; ++f) {
        u32 i0 = idx[f * 3], i1 = idx[f * 3 + 1], i2 = idx[f * 3 + 2];
        const float* p0 = &m.pos[(size_t)i0 * 3]; const float* p1 = &m.pos[(size_t)i1 * 3]; const float* p2 = &m.pos[(size_t)i2 * 3];
        double ax = (double)p1[0] - p0[0], ay = (double)p1[1] - p0[1], az = (double)p1[2] - p0[2];
        double bx = (double)p2[0] - p0[0], by = (double)p2[1] - p0[1], bz = (double)p2[2] - p0[2];
        double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
        double vx = (double)wnor[i0 * 3] + wnor[i1 * 3] + wnor[i2 * 3];
        double vy = (double)wnor[i0 * 3 + 1] + wnor[i1 * 3 + 1] + wnor[i2 * 3 + 1];
        double vz = (double)wnor[i0 * 3 + 2] + wnor[i1 * 3 + 2] + wnor[i2 * 3 + 2];
        if (cx * vx + cy * vy + cz * vz < 0) ++opp;
    }
    ws.opposing_smooth = opp;
    pmark("opposing");
    if (out_et) {
        for (size_t f = 0; f < F; ++f) if (rel_flip[f]) std::swap(et.edge_of_he[f * 3], et.edge_of_he[f * 3 + 2]);
        std::vector<u32> cur = et.start;
        for (size_t he = 0; he < F * 3; ++he) {
            u32 e = et.edge_of_he[he];
            et.he_order[cur[e]++] = he;
        }
        *out_et = std::move(et);
    }
    m.idx.swap(idx);
    m.nor.swap(wnor);
    welded_out.swap(welded);
    ngroups_out = ngroups;
}

// ============================================================================
// Crack bridging (v4 algorithm + optional tangential gate)
// ============================================================================
struct BridgePassStats {
    long long pass = 0, faces_in = 0, boundary_edges_in = 0, eligible_components = 0, eligible_edges = 0, bridged_edges = 0,
              no_partner = 0, degenerate = 0, duplicate_skipped = 0, tangent_rejected = 0, added_faces = 0,
              nonmanifold_rejected = 0, intersection_rejected = 0, tent_faces = 0,
              vertex_link_rejected = 0, edge_patch_attempts = 0, edge_patch_unsafe = 0, edge_patch_faces = 0;
};
struct BridgeStats {
    long long added_faces = 0, passes_run = 0, duplicate_skipped = 0;
    std::vector<BridgePassStats> passes;
};
struct TentFailKey {
    u64 edge;
    u32 w;
    bool operator==(const TentFailKey& o) const { return edge == o.edge && w == o.w; }
};
struct TentFailHash {
    size_t operator()(const TentFailKey& k) const noexcept {
        u64 x = k.edge ^ ((u64)k.w * 0x9E3779B97F4A7C15ULL);
        return (size_t)BoundaryWorkspace::mixk(x);
    }
};
struct FlatPartnerMap {
    std::vector<u64> keys;
    std::vector<std::array<int32_t, 4>> vals;
    size_t mask = 0, cnt = 0;
    static constexpr u64 EMPTY = ~0ULL;
    void init(size_t expected = 1024) {
        size_t cap = 1024;
        while (cap < expected * 2) cap <<= 1;
        keys.assign(cap, EMPTY); vals.resize(cap); mask = cap - 1; cnt = 0;
    }
    void clear() { std::fill(keys.begin(), keys.end(), EMPTY); cnt = 0; }
    inline bool find(u64 k, std::array<int32_t, 4>& out) const {
        size_t i = (size_t)BoundaryWorkspace::mixk(k) & mask;
        while (true) {
            u64 kk = keys[i];
            if (kk == EMPTY) return false;
            if (kk == k) { out = vals[i]; return true; }
            i = (i + 1) & mask;
        }
    }
    void insert(u64 k, const std::array<int32_t, 4>& v) {
        if ((cnt + 1) * 10 > (mask + 1) * 6) {
            auto oldk = std::move(keys); auto oldv = std::move(vals);
            size_t ncap = oldk.size() ? oldk.size() * 2 : 1024;
            keys.assign(ncap, EMPTY); vals.resize(ncap); mask = ncap - 1; cnt = 0;
            for (size_t i = 0; i < oldk.size(); ++i) if (oldk[i] != EMPTY) insert(oldk[i], oldv[i]);
        }
        size_t i = (size_t)BoundaryWorkspace::mixk(k) & mask;
        while (true) {
            u64 kk = keys[i];
            if (kk == EMPTY) { keys[i] = k; vals[i] = v; ++cnt; return; }
            if (kk == k) { vals[i] = v; return; }
            i = (i + 1) & mask;
        }
    }
};
struct FlatTentFailSet {
    struct Slot { u64 edge; u32 w; u32 pad; };
    std::vector<Slot> tab;
    size_t mask = 0, cnt = 0;
    static constexpr u64 EMPTY = ~0ULL;
    void init(size_t expected = 1024) {
        size_t cap = 1024;
        while (cap < expected * 2) cap <<= 1;
        tab.assign(cap, Slot{EMPTY, 0, 0}); mask = cap - 1; cnt = 0;
    }
    static inline u64 hkey(u64 edge, u32 w) { return BoundaryWorkspace::mixk(edge ^ ((u64)w * 0x9E3779B97F4A7C15ULL)); }
    inline bool count(u64 edge, u32 w) const {
        size_t i = (size_t)hkey(edge, w) & mask;
        while (true) {
            u64 e = tab[i].edge;
            if (e == EMPTY) return false;
            if (e == edge && tab[i].w == w) return true;
            i = (i + 1) & mask;
        }
    }
    void insert(u64 edge, u32 w) {
        if ((cnt + 1) * 10 > (mask + 1) * 6) {
            auto old = std::move(tab);
            size_t ncap = old.size() ? old.size() * 2 : 1024;
            tab.assign(ncap, Slot{EMPTY, 0, 0}); mask = ncap - 1; cnt = 0;
            for (auto& s : old) if (s.edge != EMPTY) insert(s.edge, s.w);
        }
        size_t i = (size_t)hkey(edge, w) & mask;
        while (true) {
            u64 e = tab[i].edge;
            if (e == EMPTY) { tab[i].edge = edge; tab[i].w = w; ++cnt; return; }
            if (e == edge && tab[i].w == w) return;
            i = (i + 1) & mask;
        }
    }
    void clear() { for (auto& s : tab) s.edge = EMPTY; cnt = 0; }
};

// Per-outer-round cache of coordinated-patch partner pairs that failed only geometry gates
// (positions/frames/owner-face normals). Anchor role matters because an endpoint anchor relaxes
// the T1/T2/inner dot floors from 0.5 to 0.2; cleared whenever boundary topology or normals change.
struct FlatPatchFailSet {
    struct Slot { u64 a, b; u8 role; u8 pad[7]; };
    std::vector<Slot> tab;
    size_t mask = 0, cnt = 0;
    static constexpr u64 EMPTY = ~0ULL;
    void init(size_t expected = 1024) {
        size_t cap = 1024;
        while (cap < expected * 2) cap <<= 1;
        tab.assign(cap, Slot{EMPTY, EMPTY, 0, {0,0,0,0,0,0,0}}); mask = cap - 1; cnt = 0;
    }
    void clear() { for (auto& s : tab) s.a = EMPTY; cnt = 0; }
    static inline u64 hkey(u64 a, u64 b, u8 r) {
        u64 x = a ^ ((b + 0x9E3779B97F4A7C15ULL) * 0xbf58476d1ce4e5b9ULL) ^ ((u64)r * 0x94d049bb133111ebULL);
        return BoundaryWorkspace::mixk(x);
    }
    inline bool count(u64 a, u64 b, u8 r) const {
        size_t i = (size_t)hkey(a, b, r) & mask;
        while (true) {
            u64 ka = tab[i].a;
            if (ka == EMPTY) return false;
            if (ka == a && tab[i].b == b && tab[i].role == r) return true;
            i = (i + 1) & mask;
        }
    }
    void insert(u64 a, u64 b, u8 r) {
        if ((cnt + 1) * 10 > (mask + 1) * 6) {
            auto old = std::move(tab);
            size_t ncap = old.size() ? old.size() * 2 : 1024;
            tab.assign(ncap, Slot{EMPTY, EMPTY, 0, {0,0,0,0,0,0,0}}); mask = ncap - 1; cnt = 0;
            for (auto& s : old) if (s.a != EMPTY) insert(s.a, s.b, s.role);
        }
        size_t i = (size_t)hkey(a, b, r) & mask;
        while (true) {
            u64 ka = tab[i].a;
            if (ka == EMPTY) { tab[i].a = a; tab[i].b = b; tab[i].role = r; ++cnt; return; }
            if (ka == a && tab[i].b == b && tab[i].role == r) return;
            i = (i + 1) & mask;
        }
    }
};

struct TripleKey { u32 a, b, c; bool operator==(const TripleKey& o) const { return a == o.a && b == o.b && c == o.c; } };
struct TripleHash { size_t operator()(const TripleKey& k) const { return ((u64)k.a * 73856093ULL) ^ ((u64)k.b * 19349663ULL) ^ ((u64)k.c * 83492791ULL); } };

struct FlatTripleSet {
    std::vector<TripleKey> tab;
    size_t mask = 0, cnt = 0;
    static constexpr u32 EMPTY = UINT32_MAX;
    static inline u64 hash3(u32 a, u32 b, u32 c) {
        u64 h = (u64)a * 0x9E3779B185EBCA87ULL;
        h ^= (u64)b * 0xC2B2AE3D27D4EB4FULL + (h << 6) + (h >> 2);
        h ^= (u64)c * 0x165667B19E3779F9ULL + (h << 6) + (h >> 2);
        h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
        return (size_t)h;
    }
    void init(size_t cap_pow2) {
        size_t cap = 16; while (cap < cap_pow2) cap <<= 1;
        tab.assign(cap, TripleKey{EMPTY, EMPTY, EMPTY}); mask = cap - 1; cnt = 0;
    }
    bool contains(const TripleKey& k) const {
        size_t i = hash3(k.a, k.b, k.c) & mask;
        while (tab[i].a != EMPTY) {
            if (tab[i].a == k.a && tab[i].b == k.b && tab[i].c == k.c) return true;
            i = (i + 1) & mask;
        }
        return false;
    }
    void rehash() {
        std::vector<TripleKey> old = std::move(tab);
        init(old.size() * 2);
        for (auto& k : old) if (k.a != EMPTY) insert(k);
    }
    void insert(const TripleKey& k) {
        if ((cnt + 1) * 10 > tab.size() * 7) rehash();
        size_t i = hash3(k.a, k.b, k.c) & mask;
        while (tab[i].a != EMPTY) {
            if (tab[i].a == k.a && tab[i].b == k.b && tab[i].c == k.c) return;
            i = (i + 1) & mask;
        }
        tab[i] = k; ++cnt;
    }
    void clear() { std::fill(tab.begin(), tab.end(), TripleKey{EMPTY, EMPTY, EMPTY}); cnt = 0; }
};

struct CellKey { int32_t x, y, z; bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; } };
struct CellHash { size_t operator()(const CellKey& k) const { u64 h = ((u64)(u32)k.x * 73856093ULL) ^ ((u64)(u32)k.y * 19349663ULL) ^ ((u64)(u32)k.z * 83492791ULL); return (size_t)h; } };

static BridgePassStats bridge_one_pass(Mesh& m, const Params& pm, std::unordered_set<TripleKey, TripleHash>& added_tri_keys, bool fast) {
    BridgePassStats ps;
    const size_t F = m.idx.size() / 3;
    ps.faces_in = (long long)F;
    EdgeTable et;
    build_edge_table(m.idx, et, fast);
    // boundary edges in key order
    std::vector<u32> bu, bv, bf;
    bu.reserve(1024); bv.reserve(1024); bf.reserve(1024);
    for (size_t e = 0; e < et.ukey.size(); ++e) {
        if (et.count[e] != 1) continue;
        u32 he = et.he_order[et.start[e]];
        u32 face = he / 3, loc = he - face * 3;
        u32 u = m.idx[he], v = m.idx[face * 3 + (loc == 2 ? 0 : loc + 1)];
        bu.push_back(u); bv.push_back(v); bf.push_back(face);
    }
    const size_t B = bu.size();
    ps.boundary_edges_in = (long long)B;
    if (B == 0) return ps;
    const size_t V = m.V;
    // Collect unique boundary vertices in sorted-edge first-seen order (no O(B log B) vertex sort).
    std::vector<int32_t> vmap(V, -1);
    std::vector<u32> allb; allb.reserve(2 * B);
    for (size_t e = 0; e < B; ++e) {
        u32 x = bu[e], y = bv[e];
        if (vmap[x] == -1) { vmap[x] = (int32_t)allb.size(); allb.push_back(x); }
        if (vmap[y] == -1) { vmap[y] = (int32_t)allb.size(); allb.push_back(y); }
    }
    const size_t nb = allb.size();
    std::vector<u32> a(B), b(B), deg(nb, 0);
    for (size_t i = 0; i < B; ++i) { a[i] = (u32)vmap[bu[i]]; b[i] = (u32)vmap[bv[i]]; ++deg[a[i]]; ++deg[b[i]]; }
    std::vector<u32> off(nb + 1, 0), nbr(2 * B);
    for (size_t i = 0; i < nb; ++i) off[i + 1] = off[i] + deg[i];
    std::vector<u32> cur(off.begin(), off.end() - 1);
    for (size_t e = 0; e < B; ++e) nbr[cur[a[e]]++] = b[e];
    for (size_t e = 0; e < B; ++e) nbr[cur[b[e]]++] = a[e];
    std::vector<int32_t> lab(nb, -1);
    int nc = 0; std::vector<u32> q; q.reserve(nb);
    for (size_t s = 0; s < nb; ++s) {
        if (lab[s] != -1) continue;
        lab[s] = nc; q.clear(); q.push_back((u32)s);
        for (size_t qi = 0; qi < q.size(); ++qi) {
            u32 u = q[qi];
            for (u32 k = off[u]; k < off[u + 1]; ++k) { u32 w = nbr[k]; if (lab[w] == -1) { lab[w] = nc; q.push_back(w); } }
        }
        ++nc;
    }
    std::vector<u32> ce(nc, 0), cv(nc, 0), bad(nc, 0);
    for (size_t i = 0; i < nb; ++i) { ++cv[lab[i]]; if (deg[i] != 2) ++bad[lab[i]]; }
    for (size_t e = 0; e < B; ++e) ++ce[lab[a[e]]];
    double scale;
    double Pmin[3] = {1e300, 1e300, 1e300}, Pmax[3] = {-1e300, -1e300, -1e300};
    for (size_t i = 0; i < V; ++i) for (int k = 0; k < 3; ++k) {
        double v = m.pos[i * 3 + k];
        if (allb.empty() || true) { Pmin[k] = std::min(Pmin[k], v); Pmax[k] = std::max(Pmax[k], v); }
    }
    scale = rms_norm3(Pmax[0] - Pmin[0], Pmax[1] - Pmin[1], Pmax[2] - Pmin[2]);
    // per-comp bbox
    std::vector<double> cmn(3 * (size_t)nc, 1e300), cmx(3 * (size_t)nc, -1e300);
    for (size_t i = 0; i < nb; ++i) {
        int c = lab[i]; const float* p = &m.pos[(size_t)allb[i] * 3];
        for (int k = 0; k < 3; ++k) { double v = p[k]; cmn[(size_t)c * 3 + k] = std::min(cmn[(size_t)c * 3 + k], v); cmx[(size_t)c * 3 + k] = std::max(cmx[(size_t)c * 3 + k], v); }
    }
    std::vector<uint8_t> elig_comp(nc, 0);
    long long n_elig_comp = 0;
    for (int c = 0; c < nc; ++c) {
        bool simple = (ce[c] >= 3 && ce[c] == cv[c] && bad[c] == 0);
        double diag = rms_norm3(cmx[(size_t)c * 3] - cmn[(size_t)c * 3], cmx[(size_t)c * 3 + 1] - cmn[(size_t)c * 3 + 1], cmx[(size_t)c * 3 + 2] - cmn[(size_t)c * 3 + 2]);
        if (!simple && ce[c] >= 1 && (int)ce[c] <= pm.bridge_max_edges && diag <= pm.bridge_max_diagonal * scale) { elig_comp[c] = 1; ++n_elig_comp; }
    }
    ps.eligible_components = n_elig_comp;
    std::vector<u32> elig_edge_idx;
    elig_edge_idx.reserve(B);
    for (size_t e = 0; e < B; ++e) if (elig_comp[lab[a[e]]]) elig_edge_idx.push_back((u32)e);
    const size_t E = elig_edge_idx.size();
    ps.eligible_edges = (long long)E;
    if (E == 0) return ps;
    // Eligible edge arrays
    std::vector<u32> ea(E), eb(E), ef(E);
    for (size_t i = 0; i < E; ++i) { u32 e = elig_edge_idx[i]; ea[i] = bu[e]; eb[i] = bv[e]; ef[i] = bf[e]; }
    const double radius = pm.bridge_radius * scale;
    const double depth_tol = pm.bridge_depth * scale;
    const double area_tol = std::max(scale * scale * 1e-12, 1e-30);
    // precompute edge frames
    std::vector<double> p_fn(3 * E), p_ns(3 * E), p_out(3 * E), p_mid(3 * E);
    std::vector<uint8_t> valid_edge(E, 1);
    #pragma omp parallel for schedule(static) if(pm.fast && E > 50000)
    for (i64 ii = 0; ii < (i64)E; ++ii) {
        size_t i = (size_t)ii;
        u32 a0 = ea[i], b0 = eb[i], f0 = ef[i];
        const float* p0 = &m.pos[(size_t)m.idx[(size_t)f0 * 3] * 3];
        const float* p1 = &m.pos[(size_t)m.idx[(size_t)f0 * 3 + 1] * 3];
        const float* p2 = &m.pos[(size_t)m.idx[(size_t)f0 * 3 + 2] * 3];
        double ax = (double)p1[0] - p0[0], ay = (double)p1[1] - p0[1], az = (double)p1[2] - p0[2];
        double bx = (double)p2[0] - p0[0], by = (double)p2[1] - p0[1], bz = (double)p2[2] - p0[2];
        double fnx = ay * bz - az * by, fny = az * bx - ax * bz, fnz = ax * by - ay * bx;
        double fl = rms_norm3(fnx, fny, fnz);
        double nsx = (double)m.nor[(size_t)a0 * 3] + m.nor[(size_t)b0 * 3];
        double nsy = (double)m.nor[(size_t)a0 * 3 + 1] + m.nor[(size_t)b0 * 3 + 1];
        double nsz = (double)m.nor[(size_t)a0 * 3 + 2] + m.nor[(size_t)b0 * 3 + 2];
        double nl = rms_norm3(nsx, nsy, nsz);
        if (fl > 1e-30) { fnx /= fl; fny /= fl; fnz /= fl; } else { fnx = fny = fnz = 0; }
        if (nl > 1e-12) { nsx /= nl; nsy /= nl; nsz /= nl; } else { nsx = nsy = nsz = 0; }
        if (fnx * nsx + fny * nsy + fnz * nsz < 0) { fnx = -fnx; fny = -fny; fnz = -fnz; }
        const float* pa = &m.pos[(size_t)a0 * 3]; const float* pb = &m.pos[(size_t)b0 * 3];
        double evx = (double)pb[0] - pa[0], evy = (double)pb[1] - pa[1], evz = (double)pb[2] - pa[2];
        double ox = -(fny * evz - fnz * evy), oy = -(fnz * evx - fnx * evz), oz = -(fnx * evy - fny * evx);
        double ol = rms_norm3(ox, oy, oz);
        if (ol > 1e-30) { ox /= ol; oy /= ol; oz /= ol; } else { ox = oy = oz = 0; }
        p_fn[i * 3] = fnx; p_fn[i * 3 + 1] = fny; p_fn[i * 3 + 2] = fnz;
        p_ns[i * 3] = nsx; p_ns[i * 3 + 1] = nsy; p_ns[i * 3 + 2] = nsz;
        p_out[i * 3] = ox; p_out[i * 3 + 1] = oy; p_out[i * 3 + 2] = oz;
        p_mid[i * 3] = 0.5 * ((double)pa[0] + pb[0]);
        p_mid[i * 3 + 1] = 0.5 * ((double)pa[1] + pb[1]);
        p_mid[i * 3 + 2] = 0.5 * ((double)pa[2] + pb[2]);
        if (!(fl > 1e-30 && nl > 1e-12 && ol > 1e-30)) valid_edge[i] = 0;
    }
    // spatial grid over boundary vertices
    const double inv_cell = 1.0 / radius;
    // Compact open-addressing grid map (closed hashing) for the 3x3x3 cell neighbourhood queries.
    struct FlatCellMap {
        struct Slot { u64 key; u32 val; u32 pad; };
        std::vector<Slot> tab;
        size_t mask = 0;
        void init(size_t expected) {
            size_t cap = 16;
            while (cap < expected * 2 + 16) cap <<= 1;
            tab.assign(cap, Slot{0, UINT32_MAX, 0});
            mask = cap - 1;
        }
        static inline u64 pack(int32_t x, int32_t y, int32_t z) {
            return (((u64)((u32)(x + 1048576) & 0x1FFFFFu)) << 42) |
                   (((u64)((u32)(y + 1048576) & 0x1FFFFFu)) << 21) |
                   ((u64)((u32)(z + 1048576) & 0x1FFFFFu));
        }
        static inline size_t hashk(u64 k) {
            k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33;
            return (size_t)k;
        }
        inline u32 get(int32_t x, int32_t y, int32_t z) const {
            u64 k = pack(x, y, z); size_t i = hashk(k) & mask;
            while (tab[i].val != UINT32_MAX) {
                if (tab[i].key == k) return tab[i].val;
                i = (i + 1) & mask;
            }
            return UINT32_MAX;
        }
        inline u32 get_or_insert(int32_t x, int32_t y, int32_t z, u32 newval) {
            u64 k = pack(x, y, z); size_t i = hashk(k) & mask;
            while (tab[i].val != UINT32_MAX) {
                if (tab[i].key == k) return tab[i].val;
                i = (i + 1) & mask;
            }
            tab[i].key = k; tab[i].val = newval;
            return newval;
        }
    };
    FlatCellMap cell_map;
    cell_map.init(nb + 16);
    struct CellRange { u32 start, count; };
    std::vector<CellRange> cells; std::vector<u32> cell_verts;
    {
        std::vector<u32> cell_id(nb);
        for (size_t i = 0; i < nb; ++i) {
            const float* p = &m.pos[(size_t)allb[i] * 3];
            int32_t cx = (int32_t)std::floor((double)p[0] * inv_cell), cy = (int32_t)std::floor((double)p[1] * inv_cell), cz = (int32_t)std::floor((double)p[2] * inv_cell);
            u32 id = cell_map.get_or_insert(cx, cy, cz, (u32)cells.size());
            if (id == cells.size()) cells.push_back({0, 0});
            cell_id[i] = id;
            cells[id].count++;
        }
        u32 sum = 0;
        for (auto& c : cells) { c.start = sum; sum += c.count; }
        cell_verts.resize(nb);
        for (auto& c : cells) c.count = 0;
        for (size_t i = 0; i < nb; ++i) { auto& c = cells[cell_id[i]]; cell_verts[c.start + c.count++] = (u32)i; }
    }
    // For each eligible edge find best partner
    const double side_ratio = pm.bridge_side_ratio;
    const double tan_cos = pm.bridge_tangent_dot;
    std::vector<int32_t> chosen_w(E, -1);
    std::vector<u32> chosen_edge; chosen_edge.reserve(E / 2);
    // parallel over edges; each edge independent
    std::vector<double> best_dist(E, 1e300);
    #pragma omp parallel for schedule(dynamic, 256) if(pm.fast && E > 30000)
    for (i64 ii = 0; ii < (i64)E; ++ii) {
        size_t i = (size_t)ii;
        if (!valid_edge[i]) continue;
        u32 a0 = ea[i], b0 = eb[i], f0 = ef[i];
        double mx = p_mid[i * 3], my = p_mid[i * 3 + 1], mz = p_mid[i * 3 + 2];
        double nsx = p_ns[i * 3], nsy = p_ns[i * 3 + 1], nsz = p_ns[i * 3 + 2];
        double ox = p_out[i * 3], oy = p_out[i * 3 + 1], oz = p_out[i * 3 + 2];
        double fnx = p_fn[i * 3], fny = p_fn[i * 3 + 1], fnz = p_fn[i * 3 + 2];
        int32_t cx = (int32_t)std::floor(mx * inv_cell), cy = (int32_t)std::floor(my * inv_cell), cz = (int32_t)std::floor(mz * inv_cell);
        const u32* tri = &m.idx[(size_t)f0 * 3];
        double best = 1e300; int32_t bestw = -1;
        for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
            u32 cid = cell_map.get(cx + dx, cy + dy, cz + dz);
            if (cid == UINT32_MAX) continue;
            const CellRange& cr = cells[cid];
            for (u32 kk = 0; kk < cr.count; ++kk) {
                u32 w = allb[cell_verts[cr.start + kk]];
                if (w == a0 || w == b0 || w == tri[0] || w == tri[1] || w == tri[2]) continue;
                const float* pw = &m.pos[(size_t)w * 3];
                double ddx = (double)pw[0] - mx, ddy = (double)pw[1] - my, ddz = (double)pw[2] - mz;
                double dist = rms_norm3(ddx, ddy, ddz);
                if (dist > radius || dist <= 1e-12) continue;
                if (ddx * ox + ddy * oy + ddz * oz < side_ratio * dist) continue;
                double depth = std::fabs(ddx * nsx + ddy * nsy + ddz * nsz);
                if (depth > depth_tol) continue;
                double ndot = (double)m.nor[(size_t)w * 3] * nsx + (double)m.nor[(size_t)w * 3 + 1] * nsy + (double)m.nor[(size_t)w * 3 + 2] * nsz;
                if (ndot < pm.bridge_normal_dot) continue;
                if (dist < best || (dist == best && (bestw < 0 || w < (u32)bestw))) { best = dist; bestw = (int32_t)w; }
            }
        }
        if (bestw >= 0) {
            if (tan_cos > -1.5) {
                u32 a = a0, b = b0, w = (u32)bestw;
                const float* pa = &m.pos[(size_t)a * 3]; const float* pb = &m.pos[(size_t)b * 3]; const float* pw = &m.pos[(size_t)w * 3];
                double ex = (double)pb[0] - pa[0], ey = (double)pb[1] - pa[1], ez = (double)pb[2] - pa[2];
                double fx = (double)pw[0] - pa[0], fy = (double)pw[1] - pa[1], fz = (double)pw[2] - pa[2];
                double cx = ey * fz - ez * fy, cy = ez * fx - ex * fz, cz = ex * fy - ey * fx;
                double area = rms_norm3(cx, cy, cz);
                if (area <= area_tol) bestw = -1;
                else {
                    double sgn = (cx * nsx + cy * nsy + cz * nsz) >= 0 ? 1.0 : -1.0;
                    if ((cx * fnx + cy * fny + cz * fnz) * sgn / area < tan_cos || (cx * nsx + cy * nsy + cz * nsz) * sgn / area < tan_cos) bestw = -1;
                }
            }
        }
        chosen_w[i] = bestw;
        best_dist[i] = best;
    }
    // assemble faces sequentially for determinism
    std::vector<u32> new_faces;
    new_faces.reserve(E * 3);
    size_t n_degen = 0, n_nop = 0, n_dup = 0, n_tan = 0, n_bridged = 0;
    for (size_t i = 0; i < E; ++i) {
        if (chosen_w[i] < 0) { ++n_nop; continue; }
        u32 a = ea[i], b = eb[i], w = (u32)chosen_w[i], f0 = ef[i];
        const float* pa = &m.pos[(size_t)a * 3]; const float* pb = &m.pos[(size_t)b * 3]; const float* pw = &m.pos[(size_t)w * 3];
        double ex = (double)pb[0] - pa[0], ey = (double)pb[1] - pa[1], ez = (double)pb[2] - pa[2];
        double fx = (double)pw[0] - pa[0], fy = (double)pw[1] - pa[1], fz = (double)pw[2] - pa[2];
        double cx = ey * fz - ez * fy, cy = ez * fx - ex * fz, cz = ex * fy - ey * fx;
        double area = rms_norm3(cx, cy, cz);
        if (area <= area_tol) { ++n_degen; continue; }
        double nsx = p_ns[i * 3], nsy = p_ns[i * 3 + 1], nsz = p_ns[i * 3 + 2];
        if (tan_cos > -1.5) {
            double fnx = p_fn[i * 3], fny = p_fn[i * 3 + 1], fnz = p_fn[i * 3 + 2];
            double sgn = (cx * nsx + cy * nsy + cz * nsz) >= 0 ? 1.0 : -1.0;
            if ((cx * fnx + cy * fny + cz * fnz) * sgn / area < tan_cos || (cx * nsx + cy * nsy + cz * nsz) * sgn / area < tan_cos) { ++n_tan; continue; }
        }
        u32 v0, v1;
        if (cx * nsx + cy * nsy + cz * nsz < 0) { v0 = b; v1 = a; } else { v0 = a; v1 = b; }
        u32 k0 = v0, k1 = v1, k2 = w;
        if (k0 > k1) std::swap(k0, k1); if (k1 > k2) std::swap(k1, k2); if (k0 > k1) std::swap(k0, k1);
        TripleKey tk{k0, k1, k2};
        if (added_tri_keys.find(tk) != added_tri_keys.end()) { ++n_dup; continue; }
        added_tri_keys.insert(tk);
        new_faces.push_back(v0); new_faces.push_back(v1); new_faces.push_back(w);
        ++n_bridged;
    }
    ps.bridged_edges = n_bridged; ps.no_partner = n_nop; ps.degenerate = n_degen; ps.duplicate_skipped = n_dup; ps.tangent_rejected = n_tan;
    ps.added_faces = (long long)(new_faces.size() / 3);
    if (!new_faces.empty()) m.idx.insert(m.idx.end(), new_faces.begin(), new_faces.end());
    return ps;
}

static BridgePassStats bridge_pass_ws(Mesh& m, const Params& pm, std::unordered_set<TripleKey, TripleHash>& added_tri_keys, bool fast, BoundaryWorkspace& ws, Stage3Safety& safety, FlatTripleSet& rejected_keys, FlatPartnerMap& partner_cache, std::vector<uint8_t>* vtips = nullptr, FlatTentFailSet* tent_failed = nullptr, FlatPatchFailSet* patch_failed = nullptr) {
    BridgePassStats ps;
    const size_t F = m.idx.size() / 3;
    ps.faces_in = (long long)F;
    auto pnow = []() { return std::chrono::duration<double>(std::chrono::high_resolution_clock::now().time_since_epoch()).count(); };
    double pt = pnow();
    auto pmark2 = [&](const char* nm) { double t = pnow(); if (std::getenv("TC_PROF")) std::fprintf(stderr, "    [br] %s %.4f%c", nm, t - pt, 10); pt = t; };
    const std::vector<BEdge>& bes = ws.sorted_edges_ref();
    pmark2("sort");
    const size_t B = bes.size();
    ps.boundary_edges_in = (long long)B;
    if (B == 0) return ps;
    std::vector<u32> bu(B), bv(B), bf(B);
    for (size_t i = 0; i < B; ++i) { bu[i] = bes[i].u; bv[i] = bes[i].v; bf[i] = bes[i].face; }
    std::vector<uint8_t> tips_computed;
    if (!vtips) compute_dangling_tips(m, ws, tips_computed);
    const std::vector<uint8_t>& tips = vtips ? *vtips : tips_computed;

    const size_t V = m.V;
    // Collect unique boundary vertices in sorted-edge first-seen order (no O(B log B) vertex sort).
    // Persistent scratch map: only entries for current boundary vertices are dirtied and reset.
    std::vector<int32_t> vmap(V, -1);
    std::vector<u32> allb; allb.reserve(2 * B);
    for (size_t e = 0; e < B; ++e) {
        u32 x = bu[e], y = bv[e];
        if (vmap[x] == -1) { vmap[x] = (int32_t)allb.size(); allb.push_back(x); }
        if (vmap[y] == -1) { vmap[y] = (int32_t)allb.size(); allb.push_back(y); }
    }
    const size_t nb = allb.size();
    std::vector<u32> a(B), b(B), deg(nb, 0);
    for (size_t i = 0; i < B; ++i) { a[i] = (u32)vmap[bu[i]]; b[i] = (u32)vmap[bv[i]]; ++deg[a[i]]; ++deg[b[i]]; }
    std::vector<u32> off(nb + 1, 0), nbr(2 * B);
    for (size_t i = 0; i < nb; ++i) off[i + 1] = off[i] + deg[i];
    std::vector<u32> cur(off.begin(), off.end() - 1);
    for (size_t e = 0; e < B; ++e) nbr[cur[a[e]]++] = b[e];
    for (size_t e = 0; e < B; ++e) nbr[cur[b[e]]++] = a[e];
    // Boundary-edge incidence CSR per compact boundary vertex (edge indices in ascending key
    // order) for coordinated two-edge patch construction.
    std::vector<u32> einc(2 * B);
    {
        std::vector<u32> ecur(off.begin(), off.end() - 1);
        for (size_t e = 0; e < B; ++e) { einc[ecur[a[e]]++] = (u32)e; einc[ecur[b[e]]++] = (u32)e; }
    }
    std::vector<int32_t> lab(nb, -1);
    int nc = 0; std::vector<u32> q; q.reserve(nb);
    for (size_t s = 0; s < nb; ++s) {
        if (lab[s] != -1) continue;
        lab[s] = nc; q.clear(); q.push_back((u32)s);
        for (size_t qi = 0; qi < q.size(); ++qi) {
            u32 u = q[qi];
            for (u32 k = off[u]; k < off[u + 1]; ++k) { u32 w = nbr[k]; if (lab[w] == -1) { lab[w] = nc; q.push_back(w); } }
        }
        ++nc;
    }
    std::vector<u32> ce(nc, 0), cv(nc, 0), bad(nc, 0);
    for (size_t i = 0; i < nb; ++i) { ++cv[lab[i]]; if (deg[i] != 2) ++bad[lab[i]]; }
    for (size_t e = 0; e < B; ++e) ++ce[lab[a[e]]];
    const double scale = ws.bbox_diag;
    const double Pmin[3] = {ws.bbox_min[0], ws.bbox_min[1], ws.bbox_min[2]};
    const double Pmax[3] = {ws.bbox_max[0], ws.bbox_max[1], ws.bbox_max[2]};
    // per-comp bbox
    std::vector<double> cmn(3 * (size_t)nc, 1e300), cmx(3 * (size_t)nc, -1e300);
    for (size_t i = 0; i < nb; ++i) {
        int c = lab[i]; const float* p = &m.pos[(size_t)allb[i] * 3];
        for (int k = 0; k < 3; ++k) { double v = p[k]; cmn[(size_t)c * 3 + k] = std::min(cmn[(size_t)c * 3 + k], v); cmx[(size_t)c * 3 + k] = std::max(cmx[(size_t)c * 3 + k], v); }
    }
    std::vector<uint8_t> elig_comp(nc, 0);
    long long n_elig_comp = 0;
    for (int c = 0; c < nc; ++c) {
        bool simple = (ce[c] >= 3 && ce[c] == cv[c] && bad[c] == 0);
        double diag = rms_norm3(cmx[(size_t)c * 3] - cmn[(size_t)c * 3], cmx[(size_t)c * 3 + 1] - cmn[(size_t)c * 3 + 1], cmx[(size_t)c * 3 + 2] - cmn[(size_t)c * 3 + 2]);
        if (!simple && ce[c] >= 1 && (int)ce[c] <= pm.bridge_max_edges && diag <= pm.bridge_max_diagonal * scale) { elig_comp[c] = 1; ++n_elig_comp; }
    }
    ps.eligible_components = n_elig_comp;
    std::vector<u32> elig_edge_idx;
    elig_edge_idx.reserve(B);
    for (size_t e = 0; e < B; ++e) {
        if (!elig_comp[lab[a[e]]]) continue;
        if (bu[e] < tips.size() && tips[bu[e]]) continue;
        if (bv[e] < tips.size() && tips[bv[e]]) continue;
        elig_edge_idx.push_back((u32)e);
    }
    const size_t E = elig_edge_idx.size();
    ps.eligible_edges = (long long)E;
    pmark2("graph");
    if (E == 0) return ps;
    // Eligible edge arrays
    std::vector<u32> ea(E), eb(E), ef(E);
    for (size_t i = 0; i < E; ++i) { u32 e = elig_edge_idx[i]; ea[i] = bu[e]; eb[i] = bv[e]; ef[i] = bf[e]; }
    const double radius = pm.bridge_radius * scale;
    const double depth_tol = pm.bridge_depth * scale;
    const double area_tol = std::max(scale * scale * 1e-12, 1e-30);
    // precompute edge frames
    std::vector<double> p_fn(3 * E), p_ns(3 * E), p_out(3 * E), p_mid(3 * E), p_gfn(3 * E);
    std::vector<uint8_t> valid_edge(E, 1);
    #pragma omp parallel for schedule(static) if(pm.fast && E > 50000)
    for (i64 ii = 0; ii < (i64)E; ++ii) {
        size_t i = (size_t)ii;
        u32 a0 = ea[i], b0 = eb[i], f0 = ef[i];
        const float* p0 = &m.pos[(size_t)m.idx[(size_t)f0 * 3] * 3];
        const float* p1 = &m.pos[(size_t)m.idx[(size_t)f0 * 3 + 1] * 3];
        const float* p2 = &m.pos[(size_t)m.idx[(size_t)f0 * 3 + 2] * 3];
        double ax = (double)p1[0] - p0[0], ay = (double)p1[1] - p0[1], az = (double)p1[2] - p0[2];
        double bx = (double)p2[0] - p0[0], by = (double)p2[1] - p0[1], bz = (double)p2[2] - p0[2];
        double fnx = ay * bz - az * by, fny = az * bx - ax * bz, fnz = ax * by - ay * bx;
        double fl = rms_norm3(fnx, fny, fnz);
        if (fl > 1e-30) {
            p_gfn[i * 3] = fnx / fl; p_gfn[i * 3 + 1] = fny / fl; p_gfn[i * 3 + 2] = fnz / fl;
        } else { p_gfn[i * 3] = 0; p_gfn[i * 3 + 1] = 0; p_gfn[i * 3 + 2] = 0; }
        double nsx = (double)m.nor[(size_t)a0 * 3] + m.nor[(size_t)b0 * 3];
        double nsy = (double)m.nor[(size_t)a0 * 3 + 1] + m.nor[(size_t)b0 * 3 + 1];
        double nsz = (double)m.nor[(size_t)a0 * 3 + 2] + m.nor[(size_t)b0 * 3 + 2];
        double nl = rms_norm3(nsx, nsy, nsz);
        if (fl > 1e-30) { fnx /= fl; fny /= fl; fnz /= fl; } else { fnx = fny = fnz = 0; }
        if (nl > 1e-12) { nsx /= nl; nsy /= nl; nsz /= nl; } else { nsx = nsy = nsz = 0; }
        if (fnx * nsx + fny * nsy + fnz * nsz < 0) { fnx = -fnx; fny = -fny; fnz = -fnz; }
        const float* pa = &m.pos[(size_t)a0 * 3]; const float* pb = &m.pos[(size_t)b0 * 3];
        double evx = (double)pb[0] - pa[0], evy = (double)pb[1] - pa[1], evz = (double)pb[2] - pa[2];
        double ox = -(fny * evz - fnz * evy), oy = -(fnz * evx - fnx * evz), oz = -(fnx * evy - fny * evx);
        double ol = rms_norm3(ox, oy, oz);
        if (ol > 1e-30) { ox /= ol; oy /= ol; oz /= ol; } else { ox = oy = oz = 0; }
        p_fn[i * 3] = fnx; p_fn[i * 3 + 1] = fny; p_fn[i * 3 + 2] = fnz;
        p_ns[i * 3] = nsx; p_ns[i * 3 + 1] = nsy; p_ns[i * 3 + 2] = nsz;
        p_out[i * 3] = ox; p_out[i * 3 + 1] = oy; p_out[i * 3 + 2] = oz;
        p_mid[i * 3] = 0.5 * ((double)pa[0] + pb[0]);
        p_mid[i * 3 + 1] = 0.5 * ((double)pa[1] + pb[1]);
        p_mid[i * 3 + 2] = 0.5 * ((double)pa[2] + pb[2]);
        if (!(fl > 1e-30 && nl > 1e-12 && ol > 1e-30)) valid_edge[i] = 0;
    }
    // spatial grid over boundary vertices
    const double inv_cell = 1.0 / radius;
    // Compact open-addressing grid map (closed hashing) for the 3x3x3 cell neighbourhood queries.
    struct FlatCellMap {
        struct Slot { u64 key; u32 val; u32 pad; };
        std::vector<Slot> tab;
        std::vector<u32> used_slots;
        size_t mask = 0;
        void begin(size_t expected) {
            size_t need = 16;
            while (need < expected * 2 + 16) need <<= 1;
            if (tab.size() < need) { tab.assign(need, Slot{0, UINT32_MAX, 0}); used_slots.clear(); }
            else { for (u32 si : used_slots) tab[si].val = UINT32_MAX; used_slots.clear(); }
            mask = tab.size() - 1;
        }
        static inline u64 pack(int32_t x, int32_t y, int32_t z) {
            return (((u64)((u32)(x + 1048576) & 0x1FFFFFu)) << 42) |
                   (((u64)((u32)(y + 1048576) & 0x1FFFFFu)) << 21) |
                   ((u64)((u32)(z + 1048576) & 0x1FFFFFu));
        }
        static inline size_t hashk(u64 k) {
            k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33;
            return (size_t)k;
        }
        inline u32 get(int32_t x, int32_t y, int32_t z) const {
            u64 k = pack(x, y, z); size_t i = hashk(k) & mask;
            while (tab[i].val != UINT32_MAX) {
                if (tab[i].key == k) return tab[i].val;
                i = (i + 1) & mask;
            }
            return UINT32_MAX;
        }
        inline u32 get_or_insert(int32_t x, int32_t y, int32_t z, u32 newval) {
            u64 k = pack(x, y, z); size_t i = hashk(k) & mask;
            while (tab[i].val != UINT32_MAX) {
                if (tab[i].key == k) return tab[i].val;
                i = (i + 1) & mask;
            }
            tab[i].key = k; tab[i].val = newval;
            used_slots.push_back((u32)i);
            return newval;
        }
    };
    static FlatCellMap cell_map;
    cell_map.begin(nb + 16);
    struct CellRange { u32 start, count; };
    std::vector<CellRange> cells; std::vector<u32> cell_verts;
    {
        std::vector<u32> cell_id(nb);
        for (size_t i = 0; i < nb; ++i) {
            const float* p = &m.pos[(size_t)allb[i] * 3];
            int32_t cx = (int32_t)std::floor((double)p[0] * inv_cell), cy = (int32_t)std::floor((double)p[1] * inv_cell), cz = (int32_t)std::floor((double)p[2] * inv_cell);
            u32 id = cell_map.get_or_insert(cx, cy, cz, (u32)cells.size());
            if (id == cells.size()) cells.push_back({0, 0});
            cell_id[i] = id;
            cells[id].count++;
        }
        u32 sum = 0;
        for (auto& c : cells) { c.start = sum; sum += c.count; }
        cell_verts.resize(nb);
        for (auto& c : cells) c.count = 0;
        for (size_t i = 0; i < nb; ++i) { auto& c = cells[cell_id[i]]; cell_verts[c.start + c.count++] = (u32)i; }
    }
    // For each eligible edge collect up to K=4 best partners passing the conservative v4-style
    // search gates; assembly then tries them in (distance, vertex-id) order through the strict
    // topology + intersection safety gate.
    const double side_ratio = pm.bridge_side_ratio;
    const double side_ratio2 = side_ratio * side_ratio;
    const double radius2 = radius * radius;
    const double tan_cos = pm.bridge_tangent_dot;
    constexpr int KPART = 4;
    const double face_dot_min = 0.2;
    long long pre_tan = 0, pre_inter = 0;
    std::vector<std::array<int32_t, KPART>> topw(E);
    std::vector<uint8_t> did_compute(E, 0);
    for (auto& a4 : topw) a4.fill(-1);
    constexpr int KEDGE = 8;
    std::vector<std::array<u64, KEDGE>> topE(E);
    for (auto& a4 : topE) a4.fill(~0ULL);
    #pragma omp parallel for schedule(dynamic, 256) if(pm.fast && E > 30000)
    for (i64 ii = 0; ii < (i64)E; ++ii) {
        size_t i = (size_t)ii;
        if (!valid_edge[i]) continue;
        u64 ckey = edge_key(ea[i], eb[i]);
        std::array<int32_t, 4> cached;
        if (partner_cache.find(ckey, cached)) {
            bool ok = true;
            for (int k = 0; k < KPART; ++k) {
                int32_t w = cached[k];
                if (w >= 0 && ((size_t)w >= V || vmap[(size_t)w] < 0)) { ok = false; break; }
            }
            if (ok) { topw[i] = cached; continue; }
        }
        did_compute[i] = 1;
        u32 a0 = ea[i], b0 = eb[i], f0 = ef[i];
        double mx = p_mid[i * 3], my = p_mid[i * 3 + 1], mz = p_mid[i * 3 + 2];
        double nsx = p_ns[i * 3], nsy = p_ns[i * 3 + 1], nsz = p_ns[i * 3 + 2];
        double ox = p_out[i * 3], oy = p_out[i * 3 + 1], oz = p_out[i * 3 + 2];
        double fnx = p_fn[i * 3], fny = p_fn[i * 3 + 1], fnz = p_fn[i * 3 + 2];
        int32_t cx = (int32_t)std::floor(mx * inv_cell), cy = (int32_t)std::floor(my * inv_cell), cz = (int32_t)std::floor(mz * inv_cell);
        const u32* tri = &m.idx[(size_t)f0 * 3];
        int32_t bw[KPART]; double bd[KPART];
        for (int k = 0; k < KPART; ++k) { bw[k] = -1; bd[k] = 1e300; }
        auto consider = [&](int32_t w, double dist) {
            // insert sorted by (dist, w); reject duplicate w
            for (int k = 0; k < KPART; ++k) if (bw[k] == w) return;
            for (int k = 0; k < KPART; ++k) {
                if (bw[k] < 0 || dist < bd[k] || (dist == bd[k] && w < bw[k])) {
                    for (int j = KPART - 1; j > k; --j) { bw[j] = bw[j - 1]; bd[j] = bd[j - 1]; }
                    bw[k] = w; bd[k] = dist; return;
                }
            }
        };
        u64 ew[KEDGE]; double ed[KEDGE];
        for (int k = 0; k < KEDGE; ++k) { ew[k] = ~0ULL; ed[k] = 1e300; }
        auto consider_edge = [&](u64 key, double dist) {
            for (int k = 0; k < KEDGE; ++k) if (ew[k] == key) return;
            for (int k = 0; k < KEDGE; ++k) {
                if (ew[k] == ~0ULL || dist < ed[k] || (dist == ed[k] && key < ew[k])) {
                    for (int j = KEDGE - 1; j > k; --j) { ew[j] = ew[j - 1]; ed[j] = ed[j - 1]; }
                    ew[k] = key; ed[k] = dist; return;
                }
            }
        };
        for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
            u32 cid = cell_map.get(cx + dx, cy + dy, cz + dz);
            if (cid == UINT32_MAX) continue;
            const CellRange& cr = cells[cid];
            for (u32 kk = 0; kk < cr.count; ++kk) {
                u32 w = allb[cell_verts[cr.start + kk]];
                if (w == a0 || w == b0 || w == tri[0] || w == tri[1] || w == tri[2]) continue;
                if (w < tips.size() && tips[w]) continue;
            // Coordinated-patch partner edges: incident eligible boundary edges of this
            // passing candidate vertex, filtered by a cheap endpoint envelope relative to
            // the base edge frame. Detailed normal/topology/SAT gates run sequentially.
            {
                const u32 cw = (u32)vmap[w];
                const double patch_r = radius * 1.6, patch_depth = depth_tol * 1.5;
                const double patch_r2 = patch_r * patch_r;
                if (cw < nb) {
                    for (u32 pi = off[cw]; pi < off[cw + 1]; ++pi) {
                        const u32 qe = einc[pi];
                        const u32 eu = bu[qe], ev = bv[qe];
                        if (eu == ev || eu == a0 || eu == b0 || ev == a0 || ev == b0) continue;
                        if ((size_t)eu < tips.size() && tips[eu]) continue;
                        if ((size_t)ev < tips.size() && tips[ev]) continue;
                        const u32 cu = (u32)vmap[eu], cv = (u32)vmap[ev];
                        if (cu >= nb || cv >= nb || !elig_comp[lab[cu]] || !elig_comp[lab[cv]]) continue;
                        bool env_ok = true;
                        const u32 es[2] = {eu, ev};
                        for (int q = 0; q < 2 && env_ok; ++q) {
                            const float* px = &m.pos[(size_t)es[q] * 3];
                            double ex = (double)px[0] - mx, ey = (double)px[1] - my, ez = (double)px[2] - mz;
                            double e2 = ex * ex + ey * ey + ez * ez;
                            if (e2 <= 1e-24 || e2 > patch_r2) { env_ok = false; break; }
                            if (ex * ox + ey * oy + ez * oz < 0.0) { env_ok = false; break; }
                            if (std::fabs(ex * nsx + ey * nsy + ez * nsz) > patch_depth) { env_ok = false; break; }
                        }
                        if (!env_ok) continue;
                        const float* peu = &m.pos[(size_t)eu * 3];
                        const float* pev = &m.pos[(size_t)ev * 3];
                        double ecmx = 0.5 * ((double)peu[0] + pev[0]) - mx;
                        double ecmy = 0.5 * ((double)peu[1] + pev[1]) - my;
                        double ecmz = 0.5 * ((double)peu[2] + pev[2]) - mz;
                        consider_edge(bes[qe].key, ecmx * ecmx + ecmy * ecmy + ecmz * ecmz);
                    }
                }
            }
                const float* pw = &m.pos[(size_t)w * 3];
                double ddx = (double)pw[0] - mx, ddy = (double)pw[1] - my, ddz = (double)pw[2] - mz;
                double d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                if (d2 > radius2 || d2 <= 1e-24) continue;
                double sdot = ddx * ox + ddy * oy + ddz * oz;
                if (side_ratio > 0.0) {
                    if (sdot < 0.0 || sdot * sdot < side_ratio2 * d2) continue;
                } else {
                    double dist0 = std::sqrt(d2);
                    if (sdot < side_ratio * dist0) continue;
                }
                double depth = std::fabs(ddx * nsx + ddy * nsy + ddz * nsz);
                if (depth > depth_tol) continue;
                double ndot = (double)m.nor[(size_t)w * 3] * nsx + (double)m.nor[(size_t)w * 3 + 1] * nsy + (double)m.nor[(size_t)w * 3 + 2] * nsz;
                if (ndot < pm.bridge_normal_dot) continue;
                if (tan_cos > -1.5) {
                    u32 a = a0, b = b0;
                    const float* pa = &m.pos[(size_t)a * 3]; const float* pb = &m.pos[(size_t)b * 3];
                    double ex = (double)pb[0] - pa[0], ey = (double)pb[1] - pa[1], ez = (double)pb[2] - pa[2];
                    double fx = (double)pw[0] - pa[0], fy = (double)pw[1] - pa[1], fz = (double)pw[2] - pa[2];
                    double ccx = ey * fz - ez * fy, ccy = ez * fx - ex * fz, ccz = ex * fy - ey * fx;
                    double area = rms_norm3(ccx, ccy, ccz);
                    if (area <= area_tol) continue;
                    double sgn = (ccx * nsx + ccy * nsy + ccz * nsz) >= 0 ? 1.0 : -1.0;
                    if ((ccx * fnx + ccy * fny + ccz * fnz) * sgn / area < tan_cos || (ccx * nsx + ccy * nsy + ccz * nsz) * sgn / area < tan_cos) continue;
                }
                consider((int32_t)w, std::sqrt(d2));
            }
        }
        for (int k = 0; k < KPART; ++k) topw[i][k] = bw[k];
        for (int k = 0; k < KEDGE; ++k) topE[i][k] = ew[k];
    }
    for (size_t i = 0; i < E; ++i) if (did_compute[i]) partner_cache.insert(edge_key(ea[i], eb[i]), topw[i]);
    pmark2("search");
    // Assemble sequentially; accepted triangles are appended immediately so ws edge counts,
    // boundary directions and safety structures see every earlier decision deterministically.
    size_t n_degen = 0, n_nop = 0, n_dup = 0, n_tan = 0, n_bridged = 0, n_nonman = 0, n_inter = 0, n_tent = 0;
    long long sc_real = 0, sc_real_fail = 0, sc_tent = 0, sc_tent_fail = 0;
    long long n_link_reject = 0, n_epatch_attempts = 0, n_epatch_unsafe = 0, n_epatch_faces = 0;
    long long n_link_elig = 0, n_link_inelig = 0;
    long long n_ep_geom = 0, n_ep_topo = 0, n_ep_dup = 0;
    long long n_ep_r = 0, n_ep_side = 0, n_ep_dep = 0, n_ep_vn = 0, n_ep_n1 = 0, n_ep_n2 = 0, n_ep_inner = 0;
    size_t curF = F;
    // Coordinated edge-connected two-triangle patch on a fixed partner boundary edge
    // (owner u1->v1, new v1->u1) and base boundary edge e0 (owner a->b, new b->a):
    //   A: T1=(b,a,v1), T2=(b,v1,u1), diagonal b-v1
    //   B: T1=(b,a,u1), T2=(a,v1,u1), diagonal a-u1
    // Both existing endpoints u1,v1 share e1 with their owner face and a,b share e0, so every
    // existing vertex keeps/merges its edge-connected fan (no point-only attachment). If
    // anchor_w is an endpoint of e1, the triangulation whose T1 equals the original single
    // bridge triangle (b,a,anchor_w) is tried first to preserve prior bridge geometry.
    auto try_partner_edge = [&](size_t ei, u32 a, u32 b, u32 u1, u32 v1, u32 anchor_w) -> bool {
        const double nsx = p_ns[ei * 3], nsy = p_ns[ei * 3 + 1], nsz = p_ns[ei * 3 + 2];
        const double ox = p_out[ei * 3], oy = p_out[ei * 3 + 1], oz = p_out[ei * 3 + 2];
        const double mx = p_mid[ei * 3], my = p_mid[ei * 3 + 1], mz = p_mid[ei * 3 + 2];
        const double patch_r = radius * 1.6;
        const double patch_r2 = patch_r * patch_r;
        const double patch_depth = depth_tol * 1.5;
        const double patch_dot_min = 0.5; // patches must lie flush, not bridge steeply across cracks
        const u64 k_e0 = edge_key(a, b);
        const u64 k_e1 = edge_key(u1, v1);
        if (u1 == v1 || u1 == a || u1 == b || v1 == a || v1 == b) return false;
        const u8 arole = (anchor_w == 0) ? (u8)0 : ((anchor_w == u1) ? (u8)1 : ((anchor_w == v1) ? (u8)2 : (u8)3));
        if (patch_failed && patch_failed->count(k_e0, k_e1, arole)) return false;
        auto geom_fail = [&]() -> bool { if (patch_failed) patch_failed->insert(k_e0, k_e1, arole); return false; };
        if ((size_t)u1 < tips.size() && tips[u1]) return false;
        if ((size_t)v1 < tips.size() && tips[v1]) return false;
        const u32 cu1 = (u32)vmap[u1], cv1 = (u32)vmap[v1];
        if (cu1 >= nb || cv1 >= nb) return false;
        if (!elig_comp[lab[cu1]] || !elig_comp[lab[cv1]]) return false;
        auto bit1 = ws.boundary.find(k_e1);
        if (bit1 == ws.boundary.end() || ws.get_count(k_e1) != 1 || bit1->second.u != u1 || bit1->second.v != v1) return false;
        auto bit0 = ws.boundary.find(k_e0);
        if (bit0 == ws.boundary.end() || ws.get_count(k_e0) != 1 || bit0->second.u != a || bit0->second.v != b) return false;
        const float* pa = &m.pos[(size_t)a * 3];
        const float* pb = &m.pos[(size_t)b * 3];
        const float* pu1 = &m.pos[(size_t)u1 * 3];
        const float* pv1 = &m.pos[(size_t)v1 * 3];
        bool geom_ok = true;
        const u32 endpoints[2] = {u1, v1};
        for (int q = 0; q < 2 && geom_ok; ++q) {
            const float* px = &m.pos[(size_t)endpoints[q] * 3];
            double dx = (double)px[0] - mx, dy = (double)px[1] - my, dz = (double)px[2] - mz;
            double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 <= 1e-24 || d2 > patch_r2) { ++n_ep_r; geom_ok = false; break; }
            double sdot = dx * ox + dy * oy + dz * oz;
            if (sdot < 0.0) { ++n_ep_side; geom_ok = false; break; }
            double dep = std::fabs(dx * nsx + dy * nsy + dz * nsz);
            if (dep > patch_depth) { ++n_ep_dep; geom_ok = false; break; }
        }
        if (!geom_ok) { ++n_ep_geom; return geom_fail(); }
        // Align T2 with the geometric normal of the partner edge's owner face (robust at
        // non-manifold/crack vertices where smoothed vertex normals are noisy).
        const u32 owner_face = bit1->second.face;
        const u32 of0 = m.idx[(size_t)owner_face * 3], of1 = m.idx[(size_t)owner_face * 3 + 1], of2 = m.idx[(size_t)owner_face * 3 + 2];
        const float* po0 = &m.pos[(size_t)of0 * 3]; const float* po1 = &m.pos[(size_t)of1 * 3]; const float* po2 = &m.pos[(size_t)of2 * 3];
        double ou1x = (double)po1[0] - po0[0], ou1y = (double)po1[1] - po0[1], ou1z = (double)po1[2] - po0[2];
        double ov1x = (double)po2[0] - po0[0], ov1y = (double)po2[1] - po0[1], ov1z = (double)po2[2] - po0[2];
        double ns1x = ou1y * ov1z - ou1z * ov1y, ns1y = ou1z * ov1x - ou1x * ov1z, ns1z = ou1x * ov1y - ou1y * ov1x;
        double nl1 = rms_norm3(ns1x, ns1y, ns1z);
        if (!(nl1 > area_tol)) { ++n_ep_geom; return geom_fail(); }
        ns1x /= nl1; ns1y /= nl1; ns1z /= nl1;
        auto conn_ok = [&](u64 k, u32 x, u32 y) -> bool {
            u32 c = ws.get_count(k);
            if (c == 0) return true;
            if (c != 1) return false;
            auto it = ws.boundary.find(k);
            return it != ws.boundary.end() && it->second.u == y && it->second.v == x;
        };
        const u64 k_av = edge_key(a, v1);
        const u64 k_ub = edge_key(u1, b);
        const bool prefB = (u1 == anchor_w && v1 != anchor_w);
        bool any_geom_pass = false;
        for (int oi = 0; oi < 2; ++oi) {
            const int opt = prefB ? (1 - oi) : oi;
            u32 t1[3], t2[3];
            if (opt == 0) { t1[0] = b; t1[1] = a; t1[2] = v1; t2[0] = b; t2[1] = v1; t2[2] = u1; }
            else { t1[0] = b; t1[1] = a; t1[2] = u1; t2[0] = a; t2[1] = v1; t2[2] = u1; }
            const bool anchoredA = (opt == 0 && anchor_w != 0 && v1 == anchor_w);
            const bool anchoredB = (opt == 1 && anchor_w != 0 && u1 == anchor_w);
            const bool anchored = anchoredA || anchoredB;
            const float* P1[3] = {&m.pos[(size_t)t1[0] * 3], &m.pos[(size_t)t1[1] * 3], &m.pos[(size_t)t1[2] * 3]};
            const float* P2[3] = {&m.pos[(size_t)t2[0] * 3], &m.pos[(size_t)t2[1] * 3], &m.pos[(size_t)t2[2] * 3]};
            double u1x = (double)P1[1][0] - P1[0][0], u1y = (double)P1[1][1] - P1[0][1], u1z = (double)P1[1][2] - P1[0][2];
            double v1x = (double)P1[2][0] - P1[0][0], v1y = (double)P1[2][1] - P1[0][1], v1z = (double)P1[2][2] - P1[0][2];
            double n1x = u1y * v1z - u1z * v1y, n1y = u1z * v1x - u1x * v1z, n1z = u1x * v1y - u1y * v1x;
            double a1 = rms_norm3(n1x, n1y, n1z);
            if (a1 <= area_tol) { ++n_ep_geom; ++n_ep_r; continue; }
            n1x /= a1; n1y /= a1; n1z /= a1;
            const double d1min = anchored ? face_dot_min : patch_dot_min;
            if (n1x * nsx + n1y * nsy + n1z * nsz < d1min) { ++n_ep_geom; ++n_ep_n1; continue; }
            double u2x = (double)P2[1][0] - P2[0][0], u2y = (double)P2[1][1] - P2[0][1], u2z = (double)P2[1][2] - P2[0][2];
            double v2x = (double)P2[2][0] - P2[0][0], v2y = (double)P2[2][1] - P2[0][1], v2z = (double)P2[2][2] - P2[0][2];
            double n2x = u2y * v2z - u2z * v2y, n2y = u2z * v2x - u2x * v2z, n2z = u2x * v2y - u2y * v2x;
            double a2 = rms_norm3(n2x, n2y, n2z);
            if (a2 <= area_tol) { ++n_ep_geom; ++n_ep_r; continue; }
            n2x /= a2; n2y /= a2; n2z /= a2;
            const double d2min = anchored ? face_dot_min : patch_dot_min;
            if (n2x * ns1x + n2y * ns1y + n2z * ns1z < d2min) { ++n_ep_geom; ++n_ep_n2; continue; }
            const double dinner = anchored ? face_dot_min : patch_dot_min;
            if (n1x * n2x + n1y * n2y + n1z * n2z < dinner) { ++n_ep_geom; ++n_ep_inner; continue; }
            any_geom_pass = true;
            const u64 k_diag = (opt == 0) ? edge_key(b, v1) : edge_key(a, u1);
            if (k_diag == k_av || k_diag == k_ub || k_diag == k_e0 || k_diag == k_e1) { ++n_ep_topo; continue; }
            if (ws.get_count(k_diag) != 0) { ++n_ep_topo; continue; }
            if (!conn_ok(k_av, a, v1) || !conn_ok(k_ub, u1, b)) { ++n_ep_topo; continue; }
            if (k_av == k_ub) { ++n_ep_topo; continue; }
            u32 q[3] = {t1[0], t1[1], t1[2]};
            if (q[0] > q[1]) std::swap(q[0], q[1]); if (q[1] > q[2]) std::swap(q[1], q[2]); if (q[0] > q[1]) std::swap(q[0], q[1]);
            TripleKey tk1{q[0], q[1], q[2]};
            u32 r[3] = {t2[0], t2[1], t2[2]};
            if (r[0] > r[1]) std::swap(r[0], r[1]); if (r[1] > r[2]) std::swap(r[1], r[2]); if (r[0] > r[1]) std::swap(r[0], r[1]);
            TripleKey tk2{r[0], r[1], r[2]};
            if (tk1 == tk2) { ++n_ep_dup; continue; }
            if (rejected_keys.contains(tk1) || rejected_keys.contains(tk2)) { ++n_ep_dup; continue; }
            if (added_tri_keys.find(tk1) != added_tri_keys.end() || added_tri_keys.find(tk2) != added_tri_keys.end()) { ++n_ep_dup; continue; }
            double pts18[18] = {
                (double)P1[0][0], (double)P1[0][1], (double)P1[0][2], (double)P1[1][0], (double)P1[1][1], (double)P1[1][2], (double)P1[2][0], (double)P1[2][1], (double)P1[2][2],
                (double)P2[0][0], (double)P2[0][1], (double)P2[0][2], (double)P2[1][0], (double)P2[1][1], (double)P2[1][2], (double)P2[2][0], (double)P2[2][1], (double)P2[2][2]
            };
            ++n_epatch_attempts;
            if (!safety.check_and_accept(pts18, 2)) { ++n_epatch_unsafe; rejected_keys.insert(tk1); rejected_keys.insert(tk2); continue; }
            const u32 f1 = (u32)curF, f2 = (u32)(curF + 1);
            for (int q = 0; q < 3; ++q) m.idx.push_back(t1[q]);
            for (int q = 0; q < 3; ++q) m.idx.push_back(t2[q]);
            auto apply_edge = [&](u32 x, u32 y, u32 face_id) {
                u64 key = edge_key(x, y);
                u32 oldc = ws.get_count(key);
                ws.touch(key);
                ws.overrides[key] = oldc + 1;
                if (oldc == 0) ws.boundary[key] = BRec{x, y, face_id};
                else if (oldc == 1) ws.boundary.erase(key);
            };
            for (int q = 0; q < 3; ++q) apply_edge(t1[q], t1[(q + 1) % 3], f1);
            for (int q = 0; q < 3; ++q) apply_edge(t2[q], t2[(q + 1) % 3], f2);
            curF += 2;
            added_tri_keys.insert(tk1); added_tri_keys.insert(tk2);
            ++n_epatch_faces;
            return true;
        }
        if (!any_geom_pass) geom_fail();
        return false;
    };
    auto try_edge_patch = [&](size_t ei, u32 a, u32 b, u32 w) -> bool {
        const u32 cw = (u32)vmap[w];
        const double mx = p_mid[ei * 3], my = p_mid[ei * 3 + 1], mz = p_mid[ei * 3 + 2];
        const double nsx = p_ns[ei * 3], nsy = p_ns[ei * 3 + 1], nsz = p_ns[ei * 3 + 2];
        const double ox = p_out[ei * 3], oy = p_out[ei * 3 + 1], oz = p_out[ei * 3 + 2];
        const double patch_r2 = (radius * 1.6) * (radius * 1.6);
        const double patch_depth = depth_tol * 1.5;
        for (u32 pi = off[cw]; pi < off[cw + 1]; ++pi) {
            const u32 qe = einc[pi];
            const u32 eu = bu[qe], ev = bv[qe];
            if (eu == ev || eu == a || eu == b || ev == a || ev == b) continue;
            if ((size_t)eu < tips.size() && tips[eu]) continue;
            if ((size_t)ev < tips.size() && tips[ev]) continue;
            const u32 cu = (u32)vmap[eu], cv = (u32)vmap[ev];
            if (cu >= nb || cv >= nb || !elig_comp[lab[cu]] || !elig_comp[lab[cv]]) continue;
            bool env_ok = true;
            const u32 es[2] = {eu, ev};
            for (int q = 0; q < 2 && env_ok; ++q) {
                const float* px = &m.pos[(size_t)es[q] * 3];
                double ex = (double)px[0] - mx, ey = (double)px[1] - my, ez = (double)px[2] - mz;
                double e2 = ex * ex + ey * ey + ez * ez;
                if (e2 <= 1e-24 || e2 > patch_r2) { env_ok = false; break; }
                if (ex * ox + ey * oy + ez * oz < 0.0) { env_ok = false; break; }
                if (std::fabs(ex * nsx + ey * nsy + ez * nsz) > patch_depth) { env_ok = false; break; }
            }
            if (!env_ok) continue;
            if (try_partner_edge(ei, a, b, eu, ev, w)) return true;
        }
        return false;
    };
    auto try_edge_key_patch = [&](size_t ei, u32 a, u32 b, u64 ekey) -> bool {
        if (ekey == ~0ULL) return false;
        auto bit = ws.boundary.find(ekey);
        if (bit == ws.boundary.end() || ws.get_count(ekey) != 1) return false;
        return try_partner_edge(ei, a, b, bit->second.u, bit->second.v, 0);
    };
    // Phase 1: all vertex-link-safe single bridges for this pass. Doing every safe single
    // bridge before any coordinated patch/tent prevents a patch on one boundary edge from
    // preempting a better single bridge on a neighboring boundary edge later in key order.
    std::vector<std::array<u32, KPART>> point_rej_by_edge(E);
    std::vector<uint8_t> n_point_rej_by_edge(E, 0), any_cand_by_edge(E, 0), accepted_by_edge(E, 0);
    for (size_t i = 0; i < E; ++i) {
        bool any_cand = false, accepted = false;
        u32 point_rej[KPART]; int n_point_rej = 0;
        for (int k = 0; k < KPART && !accepted; ++k) {
            int32_t w32 = topw[i][k];
            if (w32 < 0) break;
            if ((size_t)w32 < tips.size() && tips[(size_t)w32]) continue;
            any_cand = true;
            u32 a = ea[i], b = eb[i], w = (u32)w32;
            const float* pa = &m.pos[(size_t)a * 3];
            const float* pb = &m.pos[(size_t)b * 3];
            const float* pw = &m.pos[(size_t)w * 3];
            // parity-0 orientation: existing boundary face traverses a->b, new face traverses b->a
            double ux = (double)pa[0] - pb[0], uy = (double)pa[1] - pb[1], uz = (double)pa[2] - pb[2];
            double vx = (double)pw[0] - pb[0], vy = (double)pw[1] - pb[1], vz = (double)pw[2] - pb[2];
            double fnx = uy * vz - uz * vy, fny = uz * vx - ux * vz, fnz = ux * vy - uy * vx;
            double area2 = rms_norm3(fnx, fny, fnz);
            if (area2 <= area_tol) { ++n_degen; continue; }
            fnx /= area2; fny /= area2; fnz /= area2;
            double nsx = p_ns[i * 3], nsy = p_ns[i * 3 + 1], nsz = p_ns[i * 3 + 2];
            double fdot = fnx * nsx + fny * nsy + fnz * nsz;
            if (fdot < face_dot_min) { ++n_tan; continue; }
            u32 t0 = b, t1 = a, t2 = w;
            if (t0 > t1) std::swap(t0, t1); if (t1 > t2) std::swap(t1, t2); if (t0 > t1) std::swap(t0, t1);
            TripleKey tk{t0, t1, t2};
            if (rejected_keys.contains(tk)) { ++n_inter; continue; }
            u32 tv[3] = {b, a, w};
            bool topo_ok = true;
            int c1_count = 0; u32 c1_face = UINT32_MAX;
            u64 ekeys[3]; u32 ecount[3];
            for (int e = 0; e < 3; ++e) {
                u32 x = tv[e], y = tv[(e + 1) % 3];
                u64 key = edge_key(x, y);
                ekeys[e] = key;
                u32 c = ws.get_count(key);
                ecount[e] = c;
                if (c >= 2) { topo_ok = false; break; }
                if (c == 1) {
                    auto it = ws.boundary.find(key);
                    if (it == ws.boundary.end()) { topo_ok = false; break; }
                    // existing owner direction must be opposite to new x->y
                    if (!(it->second.u == y && it->second.v == x)) { topo_ok = false; break; }
                    if (c1_count == 0) c1_face = it->second.face;
                    else if (c1_face != it->second.face) c1_face = UINT32_MAX;
                    ++c1_count;
                }
            }
            if (!topo_ok) { ++n_nonman; rejected_keys.insert(tk); continue; }
            if (c1_count == 3 && c1_face != UINT32_MAX) { ++n_dup; rejected_keys.insert(tk); continue; } // reversed duplicate of one existing face
            if (added_tri_keys.find(tk) != added_tri_keys.end()) { ++n_dup; rejected_keys.insert(tk); continue; }
            // Vertex-link gate: at partner vertex w the new triangle shares edges (a,w) and (w,b).
            // At least one must already be a boundary edge with opposite owner direction so the
            // new face joins an existing fan; otherwise both connectors are multiplicity 0 and
            // the triangle would attach to w only at a point (new disconnected / non-manifold
            // vertex). Such candidates try a coordinated edge-connected two-edge patch instead.
            bool w_link_connected = (ecount[1] == 1) || (ecount[2] == 1);
            if (!w_link_connected) {
                ++n_link_reject;
                const u32 cwchk = (u32)vmap[w];
                if (cwchk < nb && elig_comp[lab[cwchk]]) ++n_link_elig; else ++n_link_inelig;
                if (n_point_rej < KPART) point_rej[n_point_rej++] = w;
                continue;
            }
            double pts[9] = {(double)pb[0], (double)pb[1], (double)pb[2],
                             (double)pa[0], (double)pa[1], (double)pa[2],
                             (double)pw[0], (double)pw[1], (double)pw[2]};
            ++sc_real;
            if (!safety.check_and_accept(pts, 1)) { ++sc_real_fail; ++n_inter; rejected_keys.insert(tk); continue; }
            m.idx.push_back(b); m.idx.push_back(a); m.idx.push_back(w);
            {
                u32 face_id = (u32)curF;
                for (int e = 0; e < 3; ++e) {
                    u32 u = tv[e], v = tv[(e + 1) % 3];
                    u64 key = ekeys[e];
                    u32 oldc = ecount[e];
                    ws.touch(key);
                    ws.overrides[key] = oldc + 1;
                    if (oldc == 0) { ws.boundary[key] = BRec{u, v, face_id}; }
                    else if (oldc == 1) ws.boundary.erase(key);
                }
            }
            ++curF;
            added_tri_keys.insert(tk);
            ++n_bridged;
            accepted = true;
        }
        for (int q = 0; q < n_point_rej; ++q) point_rej_by_edge[i][q] = point_rej[q];
        n_point_rej_by_edge[i] = (uint8_t)n_point_rej;
        any_cand_by_edge[i] = any_cand ? 1 : 0;
        accepted_by_edge[i] = accepted ? 1 : 0;
        if (!any_cand) ++n_nop;
    }
    // Phase 2: coordinated two-triangle edge patches (for point-only candidates) and virtual
    // tent fallback on edges not closed by phase 1, using current boundary state at each edge.
    for (size_t i = 0; i < E; ++i) {
        if (accepted_by_edge[i]) continue;
        bool any_cand = any_cand_by_edge[i] != 0;
        bool accepted = false;
        const int n_point_rej = (int)n_point_rej_by_edge[i];
        // Prefer any vertex-link-safe single bridge over a coordinated patch: only after all
        // topw candidates fail do we try edge-connected two-triangle patches for point-only
        // candidates, preserving prior single-bridge coverage wherever a valid candidate exists.
        if (n_point_rej > 0) {
            const u32 a = ea[i], b = eb[i];
            for (int q = 0; q < n_point_rej && !accepted; ++q) {
                if (try_edge_patch(i, a, b, point_rej_by_edge[i][q])) accepted = true;
            }
            if (!accepted) {
                for (int ke = 0; ke < KEDGE; ++ke) {
                    const u64 ek = topE[i][ke];
                    if (ek == ~0ULL) break;
                    if (try_edge_key_patch(i, a, b, ek)) { accepted = true; break; }
                }
            }
        }
        // Safe virtual-partner bridge ('tent'): when every real boundary-vertex partner is
        // topologically blocked (connector edge already manifold/conflicting) or intersects, copy
        // the chosen nearest partner's colour into a new tip vertex lifted a tiny fraction of the
        // model diagonal along +/- the boundary owner face's outward geometric normal (smallest
        // passing magnitude wins).  The triangle covers the same boundary edge with nearly the
        // same geometry as a v4 bridge, but its connector edges are genuinely new (unique tip
        // vertex ID/position), so it cannot introduce non-manifold edges, duplicates or touch
        // saturated topology.  Tent decisions use only geometry, making the persistent trial
        // cache and the re-run fixed point independent of iterative smooth-normal updates.
        if (!accepted && any_cand) {
            u32 a = ea[i], b = eb[i];
            u64 basekey = edge_key(a, b);
            auto bit = ws.boundary.find(basekey);
            if (bit != ws.boundary.end() && ws.get_count(basekey) == 1 && bit->second.u == a && bit->second.v == b) {
                const double lifts[] = {0.00002, 0.00004, 0.00008, 0.00016, 0.00032, 0.00064, 0.0012, 0.002, 0.0032};
                const size_t cstride_t = m.colorStride();
                for (int k = 0; k < KPART && !accepted; ++k) {
                    int32_t w32 = topw[i][k];
                    if (w32 < 0) break;
                    u32 w = (u32)w32;
                    if (tent_failed && tent_failed->count(basekey, w)) continue;
                    double ax = (double)m.pos[(size_t)a * 3], ay = (double)m.pos[(size_t)a * 3 + 1], az = (double)m.pos[(size_t)a * 3 + 2];
                    double bx = (double)m.pos[(size_t)b * 3], by = (double)m.pos[(size_t)b * 3 + 1], bz = (double)m.pos[(size_t)b * 3 + 2];
                    double wx = (double)m.pos[(size_t)w * 3], wy = (double)m.pos[(size_t)w * 3 + 1], wz = (double)m.pos[(size_t)w * 3 + 2];
                    double nsx = p_ns[i * 3], nsy = p_ns[i * 3 + 1], nsz = p_ns[i * 3 + 2];
                    // Geometry-only gate so virtual-tent decisions do not depend on the current
                    // (iteratively rebuilt) smooth normal field: only non-degenerate nominal
                    // v4-style triangle (b,a,w) is required before trying lift offsets.
                    {
                        double ux = ax - bx, uy = ay - by, uz = az - bz;
                        double vx = wx - bx, vy = wy - by, vz = wz - bz;
                        double cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
                        double ar = rms_norm3(cx, cy, cz);
                        if (ar <= area_tol) continue;
                        double gx = p_gfn[i * 3], gy = p_gfn[i * 3 + 1], gz = p_gfn[i * 3 + 2];
                        if ((cx * gx + cy * gy + cz * gz) / ar < face_dot_min) continue;
                    }
                    double nx = p_gfn[i * 3], ny = p_gfn[i * 3 + 1], nz = p_gfn[i * 3 + 2];
                    double nl = rms_norm3(nx, ny, nz);
                    if (!(nl > 1e-12)) { nx = nsx; ny = nsy; nz = nsz; nl = rms_norm3(nx, ny, nz); }
                    if (!(nl > 1e-12)) { nx = (double)m.nor[(size_t)w * 3]; ny = (double)m.nor[(size_t)w * 3 + 1]; nz = (double)m.nor[(size_t)w * 3 + 2]; nl = rms_norm3(nx, ny, nz); }
                    if (!(nl > 1e-12)) { nx = 0; ny = 0; nz = 1; nl = 1; }
                    nx /= nl; ny /= nl; nz /= nl;
                    for (double lf : lifts) {
                    for (int sgn_i = 0; sgn_i < 2 && !accepted; ++sgn_i) {
                        const double sgn = (sgn_i == 0) ? 1.0 : -1.0;
                        double delta = lf * scale;
                        double cxw = std::min((double)Pmax[0], std::max((double)Pmin[0], wx + sgn * nx * delta));
                        double cyw = std::min((double)Pmax[1], std::max((double)Pmin[1], wy + sgn * ny * delta));
                        double czw = std::min((double)Pmax[2], std::max((double)Pmin[2], wz + sgn * nz * delta));
                        float cpos[3] = {(float)cxw, (float)cyw, (float)czw};
                        // distinct float position from the copied target vertex (avoid position-weld collision)
                        u32 pkw[3]; memcpy(pkw, &m.pos[(size_t)w * 3], 12); u32 pkc[3]; memcpy(pkc, cpos, 12);
                        if (pkw[0] == pkc[0] && pkw[1] == pkc[1] && pkw[2] == pkc[2]) continue;
                        if (safety.position_exists(cpos)) continue;
                        double cux = (double)cpos[0];
                        double ux = ax - bx, uy = ay - by, uz = az - bz;
                        double vx = cux - bx, vy = (double)cpos[1] - by, vz = (double)cpos[2] - bz;
                        double fnx = uy * vz - uz * vy, fny = uz * vx - ux * vz, fnz = ux * vy - uy * vx;
                        double ar = rms_norm3(fnx, fny, fnz);
                        if (ar <= area_tol) continue;
                        double gx = p_gfn[i * 3], gy = p_gfn[i * 3 + 1], gz = p_gfn[i * 3 + 2];
                        if ((fnx * gx + fny * gy + fnz * gz) / ar < face_dot_min) continue;
                        double pts[9] = {bx, by, bz, ax, ay, az, (double)cpos[0], (double)cpos[1], (double)cpos[2]};
                        ++sc_tent;
                        if (!safety.check_and_accept(pts, 1)) { ++sc_tent_fail; continue; }
                        u32 cid = m.V;
                        float nxf = (float)nx, nyf = (float)ny, nzf = (float)nz;
                        m.pos.push_back(cpos[0]); m.pos.push_back(cpos[1]); m.pos.push_back(cpos[2]);
                        m.nor.push_back(nxf); m.nor.push_back(nyf); m.nor.push_back(nzf);
                        u8 cbuf[16];
                        memcpy(cbuf, &m.col[(size_t)w * cstride_t], cstride_t);
                        m.col.insert(m.col.end(), cbuf, cbuf + cstride_t);
                        m.V = cid + 1;
                        if (vtips) { if (vtips->size() <= (size_t)cid) vtips->resize((size_t)cid + 1, 0); (*vtips)[(size_t)cid] = 1; }
                        safety.register_position(cpos);
                        m.idx.push_back(b); m.idx.push_back(a); m.idx.push_back(cid);
                        u32 face_id = (u32)curF;
                        ws.touch(basekey);
                        ws.overrides[basekey] = 2;
                        ws.boundary.erase(basekey);
                        u64 k1 = edge_key(a, cid), k2 = edge_key(cid, b);
                        ws.touch(k1); ws.touch(k2);
                        ws.overrides[k1] = 1; ws.boundary[k1] = BRec{a, cid, face_id};
                        ws.overrides[k2] = 1; ws.boundary[k2] = BRec{cid, b, face_id};
                        u32 q0 = b, q1 = a, q2 = cid;
                        if (q0 > q1) std::swap(q0, q1); if (q1 > q2) std::swap(q1, q2); if (q0 > q1) std::swap(q0, q1);
                        added_tri_keys.insert(TripleKey{q0, q1, q2});
                        ++curF; ++n_tent;
                        accepted = true;
                        break;
                    }
                    }
                    if (!accepted && tent_failed) tent_failed->insert(basekey, w);
                }
            }
        }
    }
    ps.bridged_edges = (long long)n_bridged;
    ps.no_partner = (long long)n_nop;
    ps.degenerate = (long long)n_degen;
    ps.duplicate_skipped = (long long)n_dup;
    ps.tangent_rejected = (long long)n_tan + pre_tan;
    ps.added_faces = (long long)(n_bridged + n_tent + 2 * n_epatch_faces);
    ps.tent_faces = (long long)n_tent;
    ps.nonmanifold_rejected = (long long)n_nonman;
    ps.intersection_rejected = (long long)n_inter + pre_inter;
    ps.vertex_link_rejected = (long long)n_link_reject;
    ps.edge_patch_attempts = (long long)n_epatch_attempts;
    ps.edge_patch_unsafe = (long long)n_epatch_unsafe;
    ps.edge_patch_faces = (long long)n_epatch_faces;
    if (std::getenv("TC_PROF")) std::fprintf(stderr, "    [br] safety real=%lld fail=%lld tent=%lld fail=%lld link=%lld ep_att=%lld ep_unsafe=%lld ep_faces=%lld ep_geom=%lld(r=%lld side=%lld dep=%lld vn=%lld n1=%lld n2=%lld in=%lld) ep_topo=%lld ep_dup=%lld elig=%lld inelig=%lld%c", sc_real, sc_real_fail, sc_tent, sc_tent_fail, n_link_reject, n_epatch_attempts, n_epatch_unsafe, n_epatch_faces, n_ep_geom, n_ep_r, n_ep_side, n_ep_dep, n_ep_vn, n_ep_n1, n_ep_n2, n_ep_inner, n_ep_topo, n_ep_dup, n_link_elig, n_link_inelig, 10);
    pmark2("assemble");
    return ps;
}
struct CycleFillStats {
    long long eligible_cycles = 0, cycles_filled = 0, added_faces = 0;
    long long skipped_topology = 0, skipped_unsafe = 0;
};

// Close simple directed boundary cycles (including cycles embedded in non-simple boundary
// components that the centroid/outer rules of v4 hole-fill never visit) by minimum-cost
// triangulation of the cycle polygon using only its existing boundary vertices.  Every cycle
// edge is a 1-face boundary edge traversed opposite its owner, every new diagonal must have
// edge multiplicity 0 and is used by exactly two triangles, and the whole candidate patch must
// pass the Stage-3 strict spatial/batch intersection gate before any face is committed.
static void stage_cycle_fill_ws(Mesh& m, const Params& pm, BoundaryWorkspace& ws, Stage3Safety& safety,
                                std::unordered_set<TripleKey, TripleHash>& added_tri_keys,
                                FlatTripleSet& rejected_keys,
                                CycleFillStats& cs, const std::vector<uint8_t>* vtips = nullptr) {
    (void)rejected_keys;
    const size_t F0 = m.idx.size() / 3;
    const std::vector<BEdge>& bes = ws.sorted_edges_ref();
    const size_t B = bes.size();
    if (B < 3) return;
    const size_t V = m.V;
    std::vector<uint8_t> tips_computed;
    if (!vtips) compute_dangling_tips(m, ws, tips_computed);
    const std::vector<uint8_t>& tips = vtips ? *vtips : tips_computed;
    const double scale = ws.bbox_diag;
    const double area_tol = std::max(scale * scale * 1e-12, 1e-30);
    const int MAXLEN = 16;
    const int MAXCOMP = 64;
    std::vector<u32> allb; allb.reserve(2 * B);
    for (auto& e : bes) { allb.push_back(e.u); allb.push_back(e.v); }
    sort_unique_u32(allb);
    const size_t nb = allb.size();
    static thread_local std::vector<int32_t> vmap_tls;
    if (vmap_tls.size() < (size_t)V) vmap_tls.resize(V, -1);
    std::vector<int32_t>& vmap = vmap_tls;
    for (size_t i = 0; i < nb; ++i) vmap[allb[i]] = (int32_t)i;
    std::vector<u32> ua(B), ub(B), udeg(nb, 0);
    for (size_t i = 0; i < B; ++i) {
        ua[i] = (u32)vmap[bes[i].u]; ub[i] = (u32)vmap[bes[i].v];
        ++udeg[ua[i]]; ++udeg[ub[i]];
    }
    std::vector<u32> uoff(nb + 1, 0), unbr(2 * B), ucur(nb);
    for (size_t i = 0; i < nb; ++i) uoff[i + 1] = uoff[i] + udeg[i];
    for (size_t i = 0; i < nb; ++i) ucur[i] = uoff[i];
    for (size_t i = 0; i < B; ++i) { unbr[ucur[ua[i]]++] = ub[i]; unbr[ucur[ub[i]]++] = ua[i]; }
    std::vector<int32_t> lab(nb, -1);
    std::vector<u32> q; q.reserve(nb);
    int ncomp = 0;
    for (size_t s = 0; s < nb; ++s) {
        if (lab[s] != -1) continue;
        lab[s] = ncomp; q.clear(); q.push_back((u32)s);
        for (size_t qi = 0; qi < q.size(); ++qi) {
            u32 u = q[qi];
            for (u32 k = uoff[u]; k < uoff[u + 1]; ++k) { u32 w = unbr[k]; if (lab[w] == -1) { lab[w] = ncomp; q.push_back(w); } }
        }
        ++ncomp;
    }
    std::vector<u32> ce(ncomp, 0);
    for (size_t i = 0; i < B; ++i) ++ce[lab[ua[i]]];
    std::vector<u32> ddeg(nb, 0);
    for (size_t i = 0; i < B; ++i) ++ddeg[ub[i]];
    std::vector<u32> doff(nb + 1, 0), dnbr(B), dcur(nb);
    for (size_t i = 0; i < nb; ++i) doff[i + 1] = doff[i] + ddeg[i];
    for (size_t i = 0; i < nb; ++i) dcur[i] = doff[i];
    for (size_t i = 0; i < B; ++i) dnbr[dcur[ub[i]]++] = ua[i];
    for (size_t i = 0; i < nb; ++i) std::sort(dnbr.begin() + doff[i], dnbr.begin() + doff[i + 1]);

    struct Cyc { int len; double diag; std::vector<u32> vid; };
    std::vector<Cyc> cands;
    std::vector<u8> onpath(nb, 0);
    std::vector<u32> path;
    long long visits = 0, visit_cap = 2000000;
    for (size_t s = 0; s < nb; ++s) {
        if (ce[lab[s]] > (u32)MAXCOMP || ce[lab[s]] < 3) continue;
        path.clear();
        auto rec = [&](auto&& self, u32 u) -> void {
            for (u32 k = doff[u]; k < doff[u + 1]; ++k) {
                if (++visits > visit_cap) return;
                u32 w = dnbr[k];
                if (w == (u32)s) {
                    if (path.size() >= 3 && path.size() <= (size_t)MAXLEN) {
                        double mn[3] = {1e300, 1e300, 1e300}, mx[3] = {-1e300, -1e300, -1e300};
                        for (u32 cv : path) {
                            const float* p = &m.pos[(size_t)allb[cv] * 3];
                            for (int d = 0; d < 3; ++d) { mn[d] = std::min(mn[d], (double)p[d]); mx[d] = std::max(mx[d], (double)p[d]); }
                        }
                        double diag = rms_norm3(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]) / std::max(scale, 1e-30);
                        if (diag <= pm.bridge_max_diagonal) {
                            Cyc c; c.len = (int)path.size(); c.diag = diag; c.vid.resize(path.size());
                            for (size_t i = 0; i < path.size(); ++i) c.vid[i] = allb[path[i]];
                            cands.push_back(std::move(c));
                        }
                    }
                } else if (w > (u32)s && !onpath[w] && path.size() < (size_t)MAXLEN - 1) {
                    onpath[w] = 1; path.push_back(w); self(self, w); path.pop_back(); onpath[w] = 0;
                }
            }
        };
        onpath[s] = 1; path.push_back((u32)s);
        rec(rec, (u32)s);
        path.pop_back(); onpath[s] = 0;
        if (visits > visit_cap) break;
    }
    std::sort(cands.begin(), cands.end(), [](const Cyc& a, const Cyc& b) {
        if (a.len != b.len) return a.len < b.len;
        if (a.diag != b.diag) return a.diag < b.diag;
        return a.vid < b.vid;
    });
    cs.eligible_cycles += (long long)cands.size();
    std::unordered_set<u64, U64Hash> used_edges;
    used_edges.reserve(cands.size() * 16 + 16);
    size_t curF = F0;
    constexpr double INF = 1e300;
    for (const Cyc& cy : cands) {
        const int ln = cy.len;
        if (ln < 3 || ln > MAXLEN) continue;
        {
            bool has_tip = false;
            for (u32 vv : cy.vid) if (vv < tips.size() && tips[vv]) { has_tip = true; break; }
            if (has_tip) { ++cs.skipped_topology; continue; }
        }
        double pts[(size_t)MAXLEN][3];
        for (int i = 0; i < ln; ++i) {
            const float* p = &m.pos[(size_t)cy.vid[(size_t)i] * 3];
            pts[i][0] = (double)p[0]; pts[i][1] = (double)p[1]; pts[i][2] = (double)p[2];
        }
        std::vector<u64> ckeys((size_t)ln);
        bool ok = true;
        for (int i = 0; i < ln; ++i) {
            u32 a = cy.vid[(size_t)i], b = cy.vid[(size_t)((i + 1) % ln)];
            u64 k = edge_key(a, b);
            ckeys[(size_t)i] = k;
            if (used_edges.find(k) != used_edges.end() || ws.get_count(k) != 1) { ok = false; break; }
            auto it = ws.boundary.find(k);
            if (it == ws.boundary.end() || it->second.u != b || it->second.v != a) { ok = false; break; }
        }
        if (!ok) { ++cs.skipped_topology; continue; }
        double nx = 0, ny = 0, nz = 0;
        for (int i = 0; i < ln; ++i) {
            const double* a = pts[i]; const double* b = pts[(i + 1) % ln];
            nx += a[1] * b[2] - a[2] * b[1];
            ny += a[2] * b[0] - a[0] * b[2];
            nz += a[0] * b[1] - a[1] * b[0];
        }
        double nl = rms_norm3(nx, ny, nz);
        if (!(nl > area_tol)) { ++cs.skipped_topology; continue; }
        nx /= nl; ny /= nl; nz /= nl;
        auto tcost = [&](int i, int j, int k) -> double {
            double e1x = pts[j][0] - pts[i][0], e1y = pts[j][1] - pts[i][1], e1z = pts[j][2] - pts[i][2];
            double e2x = pts[k][0] - pts[i][0], e2y = pts[k][1] - pts[i][1], e2z = pts[k][2] - pts[i][2];
            double cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
            double ar = rms_norm3(cx, cy, cz);
            if (ar <= area_tol) return INF;
            if ((cx * nx + cy * ny + cz * nz) / ar < 0.01) return INF;
            double l0 = rms_norm3(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1], pts[j][2] - pts[i][2]);
            double l1 = rms_norm3(pts[k][0] - pts[j][0], pts[k][1] - pts[j][1], pts[k][2] - pts[j][2]);
            double l2 = rms_norm3(pts[i][0] - pts[k][0], pts[i][1] - pts[k][1], pts[i][2] - pts[k][2]);
            double lm = std::max(l0, std::max(l1, l2));
            return ar * lm * lm + 0.1 * (l0 * l0 + l1 * l1 + l2 * l2);
        };
        double dp[MAXLEN][MAXLEN]; int sp[MAXLEN][MAXLEN];
        for (int i = 0; i < ln; ++i) for (int j = 0; j < ln; ++j) { dp[i][j] = INF; sp[i][j] = -1; }
        for (int i = 0; i + 1 < ln; ++i) dp[i][i + 1] = 0.0;
        for (int span = 2; span < ln; ++span) for (int i = 0; i + span < ln; ++i) {
            int j = i + span; double best = INF; int bk = -1;
            for (int k = i + 1; k < j; ++k) {
                double left = dp[i][k], right = dp[k][j];
                if (left >= INF / 2 || right >= INF / 2) continue;
                double tc = tcost(i, k, j);
                if (tc >= INF / 2) continue;
                double val = left + right + tc;
                if (val < best) { best = val; bk = k; }
            }
            dp[i][j] = best; sp[i][j] = bk;
        }
        if (dp[0][ln - 1] >= INF / 2) { ++cs.skipped_topology; continue; }
        std::vector<std::array<int, 3>> tris;
        tris.reserve((size_t)ln - 2);
        auto recT = [&](auto&& self, int i, int j) -> void {
            if (j - i < 2) return;
            int t = sp[i][j];
            if (t < 0) return;
            self(self, i, t); self(self, t, j);
            tris.push_back({i, t, j});
        };
        recT(recT, 0, ln - 1);
        if ((int)tris.size() != ln - 2) { ++cs.skipped_topology; continue; }
        std::unordered_set<u64, U64Hash> cset(ckeys.begin(), ckeys.end());
        std::unordered_map<u64, int, U64Hash> diagc;
        diagc.reserve(32);
        std::vector<std::array<u32, 3>> tri_ids; tri_ids.reserve(tris.size());
        for (auto& t : tris) {
            std::array<u32, 3> tv = {cy.vid[(size_t)t[0]], cy.vid[(size_t)t[1]], cy.vid[(size_t)t[2]]};
            tri_ids.push_back(tv);
            for (int e = 0; e < 3; ++e) {
                u64 k = edge_key(tv[(size_t)e], tv[(size_t)((e + 1) % 3)]);
                if (cset.find(k) == cset.end()) ++diagc[k];
            }
        }
        for (auto& kv : diagc) {
            if (kv.second != 2 || used_edges.find(kv.first) != used_edges.end() || ws.get_count(kv.first) != 0) { ok = false; break; }
        }
        if (!ok) { ++cs.skipped_topology; continue; }
        std::vector<double> pts9; pts9.reserve(tri_ids.size() * 9);
        for (auto& tv : tri_ids) for (int c = 0; c < 3; ++c) {
            const float* p = &m.pos[(size_t)tv[(size_t)c] * 3];
            pts9.push_back((double)p[0]); pts9.push_back((double)p[1]); pts9.push_back((double)p[2]);
        }
        if (!safety.check_and_accept(pts9.data(), tri_ids.size())) { ++cs.skipped_unsafe; continue; }
        for (auto& tv : tri_ids) {
            u32 t0 = tv[0], t1 = tv[1], t2 = tv[2];
            if (t0 > t1) std::swap(t0, t1); if (t1 > t2) std::swap(t1, t2); if (t0 > t1) std::swap(t0, t1);
            TripleKey tk{t0, t1, t2};
            added_tri_keys.insert(tk);
            m.idx.push_back(tv[0]); m.idx.push_back(tv[1]); m.idx.push_back(tv[2]);
        }
        ws.add_triangles(m, curF, tri_ids.size());
        curF += tri_ids.size();
        for (u64 k : ckeys) used_edges.insert(k);
        for (auto& kv : diagc) used_edges.insert(kv.first);
        ++cs.cycles_filled;
        cs.added_faces += (long long)tri_ids.size();
    }
    for (u32 v : allb) vmap[v] = -1;
}

static void stage_bridge(Mesh& m, const Params& pm, BridgeStats& bs) {
    std::unordered_set<TripleKey, TripleHash> added;
    added.reserve(1 << 20);
    int maxp = std::max(1, pm.bridge_passes);
    for (int pi = 0; pi < maxp; ++pi) {
        BridgePassStats ps = bridge_one_pass(m, pm, added, pm.fast);
        ps.pass = pi + 1;
        bs.added_faces += ps.added_faces;
        bs.duplicate_skipped += ps.duplicate_skipped;
        bs.passes_run = pi + 1;
        bs.passes.push_back(ps);
        if (ps.added_faces == 0) break;
        if (!pm.converge && pi + 1 >= pm.bridge_passes) break;
    }
}

// ============================================================================
// Crease-aware normal split
// ============================================================================
struct SplitStats {
    double crease_angle = 30.0;
    long long smoothing_groups = 1, vertices_after_split = 0;
};

static void split_crease_normals(Mesh& m, double crease_angle, bool fast, SplitStats& ss, ConflictCounts* out_fc = nullptr, bool parallel_acc = false, size_t smooth_baseline_faces = 0, bool local_fans = false, const EdgeTable* supplied_et = nullptr) {
    const size_t F = m.idx.size() / 3;
    auto pnow = []() { return std::chrono::duration<double>(std::chrono::high_resolution_clock::now().time_since_epoch()).count(); };
    double pt = pnow();
    auto pmark = [&](const char* nm) { double t = pnow(); if (std::getenv("TC_PROF")) std::fprintf(stderr, "  [split] %s %.4f%c", nm, t - pt, 10); pt = t; };
    ss.crease_angle = crease_angle;
    if (crease_angle >= 180.0) {
        ss.smoothing_groups = 1; ss.vertices_after_split = m.V;
        if (out_fc) { EdgeTable et; build_edge_table(m.idx, et, fast); *out_fc = count_conflicts(m.idx, et); }
        // still normalize existing? Python keeps existing normals untouched
        return;
    }
    // face cross float64 from positions
    std::vector<double> fn(3 * F);
    #pragma omp parallel for schedule(static) if(fast && F > 100000)
    for (i64 fi = 0; fi < (i64)F; ++fi) {
        size_t f = (size_t)fi;
        u32 i0 = m.idx[f * 3], i1 = m.idx[f * 3 + 1], i2 = m.idx[f * 3 + 2];
        const float* p0 = &m.pos[(size_t)i0 * 3]; const float* p1 = &m.pos[(size_t)i1 * 3]; const float* p2 = &m.pos[(size_t)i2 * 3];
        double ax = (double)p1[0] - p0[0], ay = (double)p1[1] - p0[1], az = (double)p1[2] - p0[2];
        double bx = (double)p2[0] - p0[0], by = (double)p2[1] - p0[1], bz = (double)p2[2] - p0[2];
        fn[f * 3] = ay * bz - az * by; fn[f * 3 + 1] = az * bx - ax * bz; fn[f * 3 + 2] = ax * by - ay * bx;
    }
    pmark("fn");
    EdgeTable et_local;
    if (supplied_et) {
        if (out_fc) *out_fc = count_conflicts(m.idx, *supplied_et);
    } else {
        build_edge_table(m.idx, et_local, fast);
        if (out_fc) *out_fc = count_conflicts(m.idx, et_local);
    }
    const EdgeTable& et = supplied_et ? *supplied_et : et_local;
    pmark("edge_table");
    std::vector<double> unit(3 * F);
    #pragma omp parallel for schedule(static) if(fast && F > 100000)
    for (i64 fi = 0; fi < (i64)F; ++fi) {
        size_t f = (size_t)fi;
        double x = fn[f * 3], y = fn[f * 3 + 1], z = fn[f * 3 + 2];
        double l = rms_norm3(x, y, z);
        if (l > 1e-30) { unit[f * 3] = x / l; unit[f * 3 + 1] = y / l; unit[f * 3 + 2] = z / l; }
        else { unit[f * 3] = 0; unit[f * 3 + 1] = 0; unit[f * 3 + 2] = 0; }
    }
    double cos_thr = std::cos(crease_angle * 3.14159265358979323846 / 180.0);
    const size_t H = 3 * F;
    std::vector<u64> ckeys(H);
    int ngroups = 0;
    if (local_fans) {
        // Enhanced hybrid crease smoothing (enabled when local_fans=true for enhanced).  Start from the exact Python-v4 face smoothing
        // groups (so regular manifold surfaces and ordinary creases keep byte-compatible v4
        // normals).  Around every vertex also build local corner fans connected only through
        // smooth (count==2, dot>=cos) edges.  A (vertex, face-group) vertex is split into its
        // local fans ONLY when averaging across disconnected fans would tilt its normal by more
        // than the guard angle from at least one local fan (e.g. front/back sheets of a thin
        // leaf bridged only by a long-range smooth chain).  Without such contamination the
        // vertex remains merged exactly like v4.
        const double hybrid_dot = 0.9; // split only when a disconnected-fan average tilts >~26 deg
        DSU cdsu(H);
        DSU dsu(F);
        for (size_t e = 0; e < et.ukey.size(); ++e) {
            if (et.count[e] != 2) continue;
            u32 h0 = et.he_order[et.start[e]], h1 = et.he_order[et.start[e] + 1];
            u32 fa = h0 / 3, fb = h1 / 3;
            if (fa == fb) continue;
            double dot = unit[fa * 3] * unit[fb * 3] + unit[fa * 3 + 1] * unit[fb * 3 + 1] + unit[fa * 3 + 2] * unit[fb * 3 + 2];
            if (dot < cos_thr) continue;
            u32 h0n = (h0 % 3 == 2) ? (h0 - 2) : (h0 + 1);
            u32 h1n = (h1 % 3 == 2) ? (h1 - 2) : (h1 + 1);
            if (m.idx[h0] == m.idx[h1]) {
                cdsu.unite(h0, h1);
                cdsu.unite(h0n, h1n);
            } else if (m.idx[h0] == m.idx[h1n]) {
                cdsu.unite(h0, h1n);
                cdsu.unite(h0n, h1);
            }
            dsu.unite(fa, fb);
        }
        pmark("cdsu");
        std::vector<int32_t> root_lab(F, -1), fgroup(F);
        ngroups = 0;
        for (size_t f = 0; f < F; ++f) {
            u32 r = dsu.find((u32)f);
            if (root_lab[r] == -1) root_lab[r] = ngroups++;
            fgroup[f] = root_lab[r];
        }
        ss.smoothing_groups = ngroups;
        pmark("fgroup");
        // Compact local corner-fan ids.
        std::vector<u32> root_to_id(H, UINT32_MAX);
        std::vector<u32> local_of_corner(H);
        std::vector<u32> lroot_of_id;
        lroot_of_id.reserve((size_t)m.V);
        u32 nlocal = 0;
        for (size_t c = 0; c < H; ++c) {
            u32 r = cdsu.find((u32)c);
            u32 id = root_to_id[r];
            if (id == UINT32_MAX) {
                id = nlocal++;
                root_to_id[r] = id;
                lroot_of_id.push_back(r);
            }
            local_of_corner[c] = id;
        }
        pmark("localids");
        std::vector<double> lsum(3 * (size_t)nlocal, 0.0);
        for (size_t f = 0; f < F; ++f) {
            for (int k = 0; k < 3; ++k) {
                u32 id = local_of_corner[f * 3 + k];
                lsum[(size_t)id * 3] += fn[f * 3];
                lsum[(size_t)id * 3 + 1] += fn[f * 3 + 1];
                lsum[(size_t)id * 3 + 2] += fn[f * 3 + 2];
            }
        }
        pmark("lsum");
        u64 ng64 = (u64)ngroups;
        std::vector<u64> lkeys((size_t)nlocal);
        for (u32 id = 0; id < nlocal; ++id) {
            u32 c = lroot_of_id[id];
            u32 v = m.idx[c];
            u32 g = (u32)fgroup[c / 3];
            lkeys[id] = (u64)v * ng64 + (u64)g;
        }
        std::vector<u32> lorder((size_t)nlocal);
        std::iota(lorder.begin(), lorder.end(), 0u);
        sort_u64_pairs(lkeys, lorder, fast);
        pmark("lsort");
        std::vector<uint8_t> lsplit((size_t)nlocal, 0);
        size_t li = 0;
        while (li < (size_t)nlocal) {
            size_t lj = li + 1;
            u64 lk = lkeys[li];
            while (lj < (size_t)nlocal && lkeys[lj] == lk) ++lj;
            double gx = 0, gy = 0, gz = 0;
            for (size_t t = li; t < lj; ++t) {
                u32 id = lorder[t];
                gx += lsum[(size_t)id * 3]; gy += lsum[(size_t)id * 3 + 1]; gz += lsum[(size_t)id * 3 + 2];
            }
            double gl = rms_norm3(gx, gy, gz);
            bool split = false;
            if (gl > 1e-20) {
                gx /= gl; gy /= gl; gz /= gl;
                for (size_t t = li; t < lj && !split; ++t) {
                    u32 id = lorder[t];
                    double lx = lsum[(size_t)id * 3], ly = lsum[(size_t)id * 3 + 1], lz = lsum[(size_t)id * 3 + 2];
                    double ll = rms_norm3(lx, ly, lz);
                    if (ll <= 1e-20) continue;
                    double dp = (gx * lx + gy * ly + gz * lz) / ll;
                    if (dp < hybrid_dot) split = true;
                }
            }
            if (split) for (size_t t = li; t < lj; ++t) lsplit[(size_t)lorder[t]] = 1;
            li = lj;
        }
        lkeys.clear(); lsum.clear(); lorder.clear(); lroot_of_id.clear(); root_to_id.clear();
        // Split corners get keys above every normal (v*ng+g) key, ordered by local id. Pick the
        // smallest suitable power-of-two base so both groups fit in <=51 bits (3 radix passes)
        // whenever possible; ordering is identical to the fixed 1<<62 base.
        u64 SPLIT_BASE = 1ULL << 62;
        {
            u64 need = std::max((u64)m.V * ng64 + 1, (u64)nlocal + 1);
            u64 base = 1;
            while (base < need && base < (1ULL << 50)) base <<= 1;
            if (base >= need && base < (1ULL << 50) && (u64)nlocal < base) SPLIT_BASE = base;
        }
        for (size_t c = 0; c < H; ++c) {
            u32 id = local_of_corner[c];
            if (lsplit[(size_t)id]) ckeys[c] = SPLIT_BASE | (u64)id;
            else {
                u32 v = m.idx[c];
                u32 g = (u32)fgroup[c / 3];
                ckeys[c] = (u64)v * ng64 + (u64)g;
            }
        }
        pmark("ldecide_ckeys");
    } else {
        DSU dsu(F);
        for (size_t e = 0; e < et.ukey.size(); ++e) {
            if (et.count[e] != 2) continue;
            u32 h0 = et.he_order[et.start[e]], h1 = et.he_order[et.start[e] + 1];
            u32 fa = h0 / 3, fb = h1 / 3;
            if (fa == fb) continue;
            if (smooth_baseline_faces > 0 && ((fa < smooth_baseline_faces) != (fb < smooth_baseline_faces))) continue;
            double dot = unit[fa * 3] * unit[fb * 3] + unit[fa * 3 + 1] * unit[fb * 3 + 1] + unit[fa * 3 + 2] * unit[fb * 3 + 2];
            if (dot >= cos_thr) dsu.unite(fa, fb);
        }
        // components labeled by first face index
        std::vector<int32_t> root_lab(F, -1), group(F);
        ngroups = 0;
        for (size_t f = 0; f < F; ++f) {
            u32 r = dsu.find((u32)f);
            if (root_lab[r] == -1) root_lab[r] = ngroups++;
            group[f] = root_lab[r];
        }
        ss.smoothing_groups = ngroups;
        u64 ng = (u64)ngroups;
        for (size_t f = 0; f < F; ++f) {
            u64 g = (u64)group[f];
            ckeys[f * 3] = (u64)m.idx[f * 3] * ng + g;
            ckeys[f * 3 + 1] = (u64)m.idx[f * 3 + 1] * ng + g;
            ckeys[f * 3 + 2] = (u64)m.idx[f * 3 + 2] * ng + g;
        }
    }
    std::vector<u32> ord(H);
    std::iota(ord.begin(), ord.end(), 0u);
    sort_u64_pairs(ckeys, ord, fast);
    pmark("ckeys_sort");
    std::vector<u32> new_idx(H);
    std::vector<u32> remap; remap.reserve(m.V * 2);
    std::vector<u32> seg_start, seg_end;
    if (parallel_acc) { seg_start.reserve(m.V * 2); seg_end.reserve(m.V * 2); }
    size_t i = 0;
    while (i < H) {
        size_t j = i + 1;
        u64 key = ckeys[i]; // ckeys sorted
        while (j < H && ckeys[j] == key) ++j;
        u32 nv = (u32)remap.size();
        u32 first_pos = ord[i];
        if (parallel_acc) { seg_start.push_back((u32)i); seg_end.push_back((u32)j); }
        remap.push_back(m.idx[first_pos]);
        for (size_t k = i; k < j; ++k) new_idx[ord[k]] = nv;
        i = j;
    }
    (void)ngroups;
    pmark("remap");
    const size_t NV = remap.size();
    if (local_fans) ss.smoothing_groups = (long long)NV;
    ss.vertices_after_split = (long long)NV;
    std::vector<float> npos(3 * NV), nnor(3 * NV);
    const size_t cstride = m.col.size() / std::max<size_t>(m.V, 1);
    std::vector<u8> ncol(NV * cstride);
    #pragma omp parallel for schedule(static) if(fast && NV > 100000)
    for (i64 vi = 0; vi < (i64)NV; ++vi) {
        u32 src = remap[(size_t)vi];
        npos[(size_t)vi * 3] = m.pos[(size_t)src * 3]; npos[(size_t)vi * 3 + 1] = m.pos[(size_t)src * 3 + 1]; npos[(size_t)vi * 3 + 2] = m.pos[(size_t)src * 3 + 2];
    }
    #pragma omp parallel for schedule(static) if(fast && NV > 100000)
    for (i64 vi = 0; vi < (i64)NV; ++vi) std::memcpy(&ncol[(size_t)vi * cstride], &m.col[(size_t)remap[(size_t)vi] * cstride], cstride);
    // accumulate fn per new vertex. v4 keeps the exact Python add.at order (k=0..2 outer,
    // face ascending) for array parity; enhanced sums the already contiguous sorted corner
    // groups in parallel (double rounding differs only in benign last bits).
    std::vector<double> acc(3 * NV, 0.0);
    std::vector<uint32_t> first_face(NV, UINT32_MAX);
    if (parallel_acc) {
        #pragma omp parallel for schedule(static) if(fast && NV > 100000)
        for (i64 vi = 0; vi < (i64)NV; ++vi) {
            double x = 0, y = 0, z = 0; uint32_t ff = UINT32_MAX;
            for (u32 k = seg_start[(size_t)vi]; k < seg_end[(size_t)vi]; ++k) {
                size_t f = (size_t)(ord[k] / 3);
                x += fn[f * 3]; y += fn[f * 3 + 1]; z += fn[f * 3 + 2];
                if (f < ff) ff = (uint32_t)f;
            }
            acc[(size_t)vi * 3] = x; acc[(size_t)vi * 3 + 1] = y; acc[(size_t)vi * 3 + 2] = z;
            first_face[(size_t)vi] = ff;
        }
    } else {
        for (int k = 0; k < 3; ++k) {
            for (size_t f = 0; f < F; ++f) {
                u32 nv = new_idx[f * 3 + k];
                acc[(size_t)nv * 3] += fn[f * 3];
                acc[(size_t)nv * 3 + 1] += fn[f * 3 + 1];
                acc[(size_t)nv * 3 + 2] += fn[f * 3 + 2];
            }
        }
        for (size_t f = 0; f < F; ++f) for (int k = 0; k < 3; ++k) { u32 nv = new_idx[f * 3 + k]; if (first_face[nv] == UINT32_MAX) first_face[nv] = (u32)f; }
    }
    #pragma omp parallel for schedule(static) if(fast && NV > 100000)
    for (i64 vi = 0; vi < (i64)NV; ++vi) {
        double x = acc[(size_t)vi * 3], y = acc[(size_t)vi * 3 + 1], z = acc[(size_t)vi * 3 + 2];
        double l = rms_norm3(x, y, z);
        if (l > 1e-20) { nnor[(size_t)vi * 3] = (float)(x / l); nnor[(size_t)vi * 3 + 1] = (float)(y / l); nnor[(size_t)vi * 3 + 2] = (float)(z / l); }
        else {
            u32 ff = first_face[(size_t)vi];
            nnor[(size_t)vi * 3] = (float)unit[(size_t)ff * 3];
            nnor[(size_t)vi * 3 + 1] = (float)unit[(size_t)ff * 3 + 1];
            nnor[(size_t)vi * 3 + 2] = (float)unit[(size_t)ff * 3 + 2];
        }
    }
    m.pos.swap(npos); m.nor.swap(nnor); m.col.swap(ncol); m.idx.swap(new_idx);
    m.V = (u32)NV;
    pmark("acc_out");
}

// ============================================================================
// Preprocess (degenerate/duplicate removal, unused compaction, optional weld + canonical order)
// ============================================================================
struct PreStats {
    size_t input_faces = 0, input_vertices = 0, degenerate_removed = 0, index_dup_removed = 0, geom_dup_removed = 0, unused_removed = 0, welded_merged = 0;
};

static void canonicalize_faces(Mesh& m) {
    const size_t F = m.idx.size() / 3;
    struct FK { u32 a, b, c, f; };
    std::vector<FK> keys(F);
    for (size_t f = 0; f < F; ++f) {
        u32 a = m.idx[f * 3], b = m.idx[f * 3 + 1], c = m.idx[f * 3 + 2];
        u32 s0 = a, s1 = b, s2 = c;
        // canonical cyclic rotation: smallest vertex first
        if (b < a && b <= c) { s0 = b; s1 = c; s2 = a; }
        else if (c < a && c < b) { s0 = c; s1 = a; s2 = b; }
        u32 x = s0, y = s1, z = s2;
        if (x > y) std::swap(x, y); if (y > z) std::swap(y, z); if (x > y) std::swap(x, y);
        keys[f] = {x, y, z, (u32)f};
    }
    std::sort(keys.begin(), keys.end(), [&](const FK& p, const FK& q) {
        if (p.a != q.a) return p.a < q.a;
        if (p.b != q.b) return p.b < q.b;
        if (p.c != q.c) return p.c < q.c;
        // tie-break identical unordered triples by canonical cyclic vertex order (stable for a fixed winding)
        u32 pa[3], pb[3];
        auto cyc = [&](u32 f, u32 out[3]) {
            u32 a = m.idx[f * 3], b = m.idx[f * 3 + 1], c = m.idx[f * 3 + 2];
            if (b < a && b <= c) { out[0] = b; out[1] = c; out[2] = a; }
            else if (c < a && c < b) { out[0] = c; out[1] = a; out[2] = b; }
            else { out[0] = a; out[1] = b; out[2] = c; }
        };
        cyc(p.f, pa); cyc(q.f, pb);
        for (int k = 0; k < 3; ++k) if (pa[k] != pb[k]) return pa[k] < pb[k];
        return p.f < q.f;
    });
    std::vector<u32> nidx(3 * F);
    std::vector<float> nfs;
    if (!m.face_src_n.empty() && m.face_src_n.size() == 3 * F) nfs.resize(3 * F);
    for (size_t i = 0; i < F; ++i) {
        u32 f = keys[i].f;
        nidx[i * 3] = m.idx[f * 3]; nidx[i * 3 + 1] = m.idx[f * 3 + 1]; nidx[i * 3 + 2] = m.idx[f * 3 + 2];
        if (!nfs.empty()) {
            nfs[i * 3] = m.face_src_n[f * 3]; nfs[i * 3 + 1] = m.face_src_n[f * 3 + 1]; nfs[i * 3 + 2] = m.face_src_n[f * 3 + 2];
        }
    }
    m.idx.swap(nidx);
    if (!nfs.empty()) m.face_src_n.swap(nfs);
}

static inline u32 float_sort_key(float f) {
    u32 b; std::memcpy(&b, &f, 4);
    if (f == 0.0f) return 0x80000000u; // normalize -0.0 == +0.0 as float comparison does
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Sorts vertex ids by (pos.x, pos.y, pos.z) numeric float order, then colour bytes (memcmp),
// then original id: exactly the total order of the comparator used previously. Implemented as a
// parallel stable LSD radix sort on three transformed 32-bit float keys (6 x 16-bit passes) with
// a small per-run tie sort for equal positions (almost all runs are size 1).
static void sort_vertex_order_pos_col(const Mesh& m, std::vector<u32>& order) {
    const size_t n = order.size();
    if (n <= 1) return;
    const size_t cstride = m.colorStride();
    int T = 1;
#ifdef _OPENMP
    if (g_fast && n >= 100000) T = std::max(1, std::min(16, omp_get_max_threads()));
#endif
    std::vector<u32> kx(n), ky(n), kz(n), tx(n), ty(n), tz(n), tid(n);
    #pragma omp parallel for schedule(static) if(T > 1)
    for (i64 i = 0; i < (i64)n; ++i) {
        u32 id = order[(size_t)i];
        kx[(size_t)i] = float_sort_key(m.pos[(size_t)id * 3]);
        ky[(size_t)i] = float_sort_key(m.pos[(size_t)id * 3 + 1]);
        kz[(size_t)i] = float_sort_key(m.pos[(size_t)id * 3 + 2]);
    }
    constexpr u32 BITS = 16, NB = 1u << BITS;
    constexpr u32 MASK = NB - 1;
    if (T > 1) {
        std::vector<u32> hist((size_t)T * NB);
        size_t chunk = (n + (size_t)T - 1) / (size_t)T;
        for (int word = 2; word >= 0; --word) { // LSD: z, then y, then x
            for (int half = 0; half < 2; ++half) {
                int shift = half * 16;
                const std::vector<u32>& kw = (word == 0) ? kx : (word == 1 ? ky : kz);
                std::vector<u32>& tw = (word == 0) ? tx : (word == 1 ? ty : tz);
                #pragma omp parallel num_threads(T)
                {
                    int th = 0;
#ifdef _OPENMP
                    th = omp_get_thread_num();
#endif
                    size_t s = std::min(n, (size_t)th * chunk), e = std::min(n, (size_t)(th + 1) * chunk);
                    u32* myh = &hist[(size_t)th * NB];
                    std::fill(myh, myh + NB, 0u);
                    for (size_t i = s; i < e; ++i) ++myh[(kw[i] >> shift) & MASK];
                    #pragma omp barrier
                    #pragma omp single
                    {
                        u32 off = 0;
                        for (u32 b = 0; b < NB; ++b) {
                            u32 sum = 0;
                            for (int t = 0; t < T; ++t) sum += hist[(size_t)t * NB + b];
                            u32 cur = off;
                            for (int t = 0; t < T; ++t) { u32 c = hist[(size_t)t * NB + b]; hist[(size_t)t * NB + b] = cur; cur += c; }
                            off += sum;
                        }
                    }
                    #pragma omp barrier
                    for (size_t i = s; i < e; ++i) {
                        u32 pos = myh[(kw[i] >> shift) & MASK]++;
                        tx[pos] = kx[i]; ty[pos] = ky[i]; tz[pos] = kz[i]; tid[pos] = order[i];
                    }
                    #pragma omp barrier
                    #pragma omp single
                    {
                        kx.swap(tx); ky.swap(ty); kz.swap(tz); order.swap(tid);
                    }
                    #pragma omp barrier
                }
            }
        }
    } else {
        std::vector<u32> cnt(NB);
        auto pass_word = [&](const std::vector<u32>& kw, int shift) {
            std::fill(cnt.begin(), cnt.end(), 0u);
            for (size_t i = 0; i < n; ++i) ++cnt[(kw[i] >> shift) & MASK];
            u32 sum = 0;
            for (u32 b = 0; b < NB; ++b) { u32 c = cnt[b]; cnt[b] = sum; sum += c; }
            for (size_t i = 0; i < n; ++i) {
                u32 pos = cnt[(kw[i] >> shift) & MASK]++;
                tx[pos] = kx[i]; ty[pos] = ky[i]; tz[pos] = kz[i]; tid[pos] = order[i];
            }
            kx.swap(tx); ky.swap(ty); kz.swap(tz); order.swap(tid);
        };
        pass_word(kz, 0); pass_word(kz, 16);
        pass_word(ky, 0); pass_word(ky, 16);
        pass_word(kx, 0); pass_word(kx, 16);
    }
    // Tie sort runs whose positions compare equal under float ordering (equal transformed keys).
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1;
        u32 id0 = order[i];
        u32 ax = float_sort_key(m.pos[(size_t)id0 * 3]), ay = float_sort_key(m.pos[(size_t)id0 * 3 + 1]), az = float_sort_key(m.pos[(size_t)id0 * 3 + 2]);
        while (j < n) {
            u32 id = order[j];
            if (float_sort_key(m.pos[(size_t)id * 3]) != ax || float_sort_key(m.pos[(size_t)id * 3 + 1]) != ay || float_sort_key(m.pos[(size_t)id * 3 + 2]) != az) break;
            ++j;
        }
        if (j - i > 1) {
            std::sort(order.begin() + (ptrdiff_t)i, order.begin() + (ptrdiff_t)j, [&](u32 a, u32 b) {
                int c = std::memcmp(&m.col[(size_t)a * cstride], &m.col[(size_t)b * cstride], cstride);
                if (c != 0) return c < 0;
                return a < b;
            });
        }
        i = j;
    }
}

static bool canonicalize_vertices_exact(Mesh& m, std::vector<u32>* rep_out = nullptr) {
    const size_t VV = m.V;
    const size_t cstride = m.colorStride();
    std::vector<u32> order(VV); std::iota(order.begin(), order.end(), 0u);
    sort_vertex_order_pos_col(m, order);
    std::vector<u32> vmap(VV);
    std::vector<u32> rep; rep.reserve(VV);
    for (size_t i = 0; i < VV;) {
        size_t j = i + 1;
        while (j < VV && std::memcmp(&m.pos[(size_t)order[j] * 3], &m.pos[(size_t)order[i] * 3], 12) == 0
               && std::memcmp(&m.col[(size_t)order[j] * cstride], &m.col[(size_t)order[i] * cstride], cstride) == 0) ++j;
        u32 nid = (u32)rep.size();
        rep.push_back(order[i]);
        for (size_t k = i; k < j; ++k) vmap[order[k]] = nid;
        i = j;
    }
    size_t NV = rep.size();
    if (NV == VV) {
        bool ident = true;
        for (size_t i = 0; i < VV; ++i) if (rep[i] != i) { ident = false; break; }
        if (ident) { if (rep_out) *rep_out = rep; return false; }
    }
    if (rep_out) *rep_out = rep;
    std::vector<float> p2(3 * NV), n2(3 * NV);
    std::vector<u8> c2(NV * cstride);
    for (size_t i = 0; i < NV; ++i) {
        u32 s = rep[i];
        std::memcpy(&p2[i * 3], &m.pos[(size_t)s * 3], 12);
        std::memcpy(&n2[i * 3], &m.nor[(size_t)s * 3], 12);
        std::memcpy(&c2[i * cstride], &m.col[(size_t)s * cstride], cstride);
    }
    for (auto& x : m.idx) x = vmap[x];
    m.pos.swap(p2); m.nor.swap(n2); m.col.swap(c2); m.V = (u32)NV;
    return true;
}

static void preprocess(Mesh& m, const Params& pm, PreStats& ps) {
    ps.input_faces = m.idx.size() / 3;
    ps.input_vertices = m.V;
    const size_t F = ps.input_faces;
    const size_t V = m.V;
    // scale from all input vertices
    double mn[3] = {1e300, 1e300, 1e300}, mx[3] = {-1e300, -1e300, -1e300};
    for (size_t i = 0; i < V; ++i) for (int k = 0; k < 3; ++k) { double v = m.pos[i * 3 + k]; mn[k] = std::min(mn[k], v); mx[k] = std::max(mx[k], v); }
    double scale = rms_norm3(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]);
    double area_tol = std::max(scale * scale * 1e-12, 1e-30);
    std::vector<uint8_t> degenerate(F, 0);
    #pragma omp parallel for schedule(static) if(pm.fast && F > 100000)
    for (i64 fi = 0; fi < (i64)F; ++fi) {
        size_t f = (size_t)fi;
        u32 a = m.idx[f * 3], b = m.idx[f * 3 + 1], c = m.idx[f * 3 + 2];
        if (a == b || b == c || a == c) { degenerate[f] = 1; continue; }
        const float* p0 = &m.pos[(size_t)a * 3]; const float* p1 = &m.pos[(size_t)b * 3]; const float* p2 = &m.pos[(size_t)c * 3];
        double ax = (double)p1[0] - p0[0], ay = (double)p1[1] - p0[1], az = (double)p1[2] - p0[2];
        double bx = (double)p2[0] - p0[0], by = (double)p2[1] - p0[1], bz = (double)p2[2] - p0[2];
        double nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
        double l = rms_norm3(nx, ny, nz);
        if (!std::isfinite(l) || l <= area_tol) degenerate[f] = 1;
    }
    // exact duplicate faces: sort by sorted vertex triple, keep first in original order.
    // For V < 2^24 a two-stage stable parallel radix sort (c, then (a,b)) is order-identical to
    // sorting (a,b,c,face) with face ascending as tie-break (input order is face ascending).
    std::vector<uint8_t> dup_first(F, 0);
    auto sorted_triple = [&](u32 f, u32& a, u32& b, u32& c) {
        a = m.idx[(size_t)f * 3]; b = m.idx[(size_t)f * 3 + 1]; c = m.idx[(size_t)f * 3 + 2];
        if (a > b) std::swap(a, b); if (b > c) std::swap(b, c); if (a > b) std::swap(a, b);
    };
    if (V < (1u << 24)) {
        std::vector<u64> keys(F), keys2(F);
        std::vector<u32> vals(F);
        #pragma omp parallel for schedule(static) if(pm.fast && F > 100000)
        for (i64 fi = 0; fi < (i64)F; ++fi) {
            u32 a, b, c; sorted_triple((u32)fi, a, b, c);
            keys[(size_t)fi] = (u64)c;
            vals[(size_t)fi] = (u32)fi;
        }
        sort_u64_pairs(keys, vals, pm.fast);
        #pragma omp parallel for schedule(static) if(pm.fast && F > 100000)
        for (i64 k = 0; k < (i64)F; ++k) {
            u32 a, b, c; sorted_triple(vals[(size_t)k], a, b, c);
            keys2[(size_t)k] = ((u64)a << 24) | (u64)b;
        }
        sort_u64_pairs(keys2, vals, pm.fast);
        size_t i = 0;
        while (i < F) {
            u32 a0, b0, c0; sorted_triple(vals[i], a0, b0, c0);
            size_t j = i + 1;
            while (j < F) {
                u32 a, b, c; sorted_triple(vals[j], a, b, c);
                if (a != a0 || b != b0 || c != c0) break;
                ++j;
            }
            dup_first[vals[i]] = 1;
            i = j;
        }
    } else {
        struct FKey { u32 a, b, c; u32 face; };
        std::vector<FKey> fk(F);
        for (size_t f = 0; f < F; ++f) {
            u32 a, b, c; sorted_triple((u32)f, a, b, c);
            fk[f] = {a, b, c, (u32)f};
        }
        auto cmpF = [](const FKey& x, const FKey& y) { if (x.a != y.a) return x.a < y.a; if (x.b != y.b) return x.b < y.b; if (x.c != y.c) return x.c < y.c; return x.face < y.face; };
        std::sort(fk.begin(), fk.end(), cmpF);
        for (size_t i = 0; i < F;) {
            size_t j = i + 1;
            while (j < F && fk[j].a == fk[i].a && fk[j].b == fk[i].b && fk[j].c == fk[i].c) ++j;
            dup_first[fk[i].face] = 1;
            i = j;
        }
    }
    std::vector<uint8_t> keep(F, 0);
    for (size_t f = 0; f < F; ++f) keep[f] = (!degenerate[f]) && dup_first[f];
    if (pm.remove_geometric_duplicates) {
        // map identical positions to ids by sorting raw bytes
        struct PKey { float x, y, z; u32 v; };
        std::vector<PKey> pk(V);
        for (size_t v = 0; v < V; ++v) pk[v] = {m.pos[v * 3], m.pos[v * 3 + 1], m.pos[v * 3 + 2], (u32)v};
        auto cmpP = [](const PKey& a, const PKey& b) { if (a.x != b.x) return a.x < b.x; if (a.y != b.y) return a.y < b.y; if (a.z != b.z) return a.z < b.z; return a.v < b.v; };
        std::sort(pk.begin(), pk.end(), cmpP);
        std::vector<u32> pid(V);
        u32 nid = 0;
        for (size_t i = 0; i < V;) {
            size_t j = i + 1;
            while (j < V && pk[j].x == pk[i].x && pk[j].y == pk[i].y && pk[j].z == pk[i].z) ++j;
            for (size_t k = i; k < j; ++k) pid[pk[k].v] = nid;
            ++nid; i = j;
        }
        struct GKey { u32 a, b, c, face; };
        std::vector<GKey> gk;
        gk.reserve(F);
        for (size_t f = 0; f < F; ++f) {
            if (!keep[f]) continue;
            u32 a = pid[m.idx[f * 3]], b = pid[m.idx[f * 3 + 1]], c = pid[m.idx[f * 3 + 2]];
            if (a > b) std::swap(a, b); if (b > c) std::swap(b, c); if (a > b) std::swap(a, b);
            gk.push_back({a, b, c, (u32)f});
        }
        std::sort(gk.begin(), gk.end(), [](const GKey& x, const GKey& y) { if (x.a != y.a) return x.a < y.a; if (x.b != y.b) return x.b < y.b; if (x.c != y.c) return x.c < y.c; return x.face < y.face; });
        for (size_t i = 0; i < gk.size();) {
            size_t j = i + 1;
            while (j < gk.size() && gk[j].a == gk[i].a && gk[j].b == gk[i].b && gk[j].c == gk[i].c) ++j;
            for (size_t k = i + 1; k < j; ++k) { if (keep[gk[k].face]) { keep[gk[k].face] = 0; ++ps.geom_dup_removed; } }
            i = j;
        }
    }
    size_t n_degen = 0, n_dup = 0, kept = 0;
    std::vector<u8> used(V, 0);
    for (size_t f = 0; f < F; ++f) {
        if (degenerate[f]) ++n_degen;
        else if (!dup_first[f]) ++n_dup;
        if (keep[f]) { ++kept; used[m.idx[f * 3]] = used[m.idx[f * 3 + 1]] = used[m.idx[f * 3 + 2]] = 1; }
    }
    if (kept == 0) throw std::runtime_error("All triangles are degenerate or duplicate; no mesh remains");
    ps.degenerate_removed = n_degen;
    ps.index_dup_removed = 0;
    for (size_t f = 0; f < F; ++f) if (!degenerate[f] && !dup_first[f]) ++ps.index_dup_removed;
    (void)n_dup;
    // compact used vertices (ascending original id)
    std::vector<u32> old2new(V, UINT32_MAX), used_ids;
    used_ids.reserve(V);
    for (size_t v = 0; v < V; ++v) if (used[v]) { old2new[v] = (u32)used_ids.size(); used_ids.push_back((u32)v); }
    size_t nv = used_ids.size();
    ps.unused_removed = V - nv;
    std::vector<float> npos(3 * nv), nnor(3 * nv);
    size_t cstride = m.colorStride();
    std::vector<u8> ncol(nv * cstride);
    for (size_t i = 0; i < nv; ++i) {
        u32 s = used_ids[i];
        std::memcpy(&npos[i * 3], &m.pos[(size_t)s * 3], 12);
        std::memcpy(&nnor[i * 3], &m.nor[(size_t)s * 3], 12);
        std::memcpy(&ncol[i * cstride], &m.col[(size_t)s * cstride], cstride);
    }
    std::vector<u32> nidx; nidx.reserve(kept * 3);
    for (size_t f = 0; f < F; ++f) if (keep[f]) {
        nidx.push_back(old2new[m.idx[f * 3]]); nidx.push_back(old2new[m.idx[f * 3 + 1]]); nidx.push_back(old2new[m.idx[f * 3 + 2]]);
    }
    m.pos.swap(npos); m.nor.swap(nnor); m.col.swap(ncol); m.idx.swap(nidx); m.V = (u32)nv;
    if (pm.profile == "enhanced") {
        size_t Fk = m.idx.size() / 3;
        m.face_src_n.resize(3 * Fk);
        for (size_t f = 0; f < Fk; ++f) {
            u32 i0 = m.idx[f * 3], i1 = m.idx[f * 3 + 1], i2 = m.idx[f * 3 + 2];
            for (int k = 0; k < 3; ++k)
                m.face_src_n[f * 3 + k] = m.nor[(size_t)i0 * 3 + k] + m.nor[(size_t)i1 * 3 + k] + m.nor[(size_t)i2 * 3 + k];
        }
    } else {
        m.face_src_n.clear();
    }
    // optional weld (identical position + colour) and canonical vertex ordering for true idempotence
    if (pm.weld_input || pm.canonical_vertices) {
        struct WVK { u64 posbits[3]; }; // not trivially comparable for sorting; build sort keys
        size_t VV = m.V;
        // group identical position+colour via sorting indices by (pos floats, colour bytes)
        std::vector<u32> order(VV); std::iota(order.begin(), order.end(), 0u);
        sort_vertex_order_pos_col(m, order);
        std::vector<u32> vmap(VV);
        std::vector<u32> rep; rep.reserve(VV);
        size_t merged = 0;
        for (size_t i = 0; i < VV;) {
            size_t j = i + 1;
            while (j < VV && std::memcmp(&m.pos[(size_t)order[j] * 3], &m.pos[(size_t)order[i] * 3], 12) == 0
                   && std::memcmp(&m.col[(size_t)order[j] * cstride], &m.col[(size_t)order[i] * cstride], cstride) == 0) ++j;
            u32 nid = (u32)rep.size();
            rep.push_back(order[i]); // sorted order = canonical position+colour order
            for (size_t k = i; k < j; ++k) vmap[order[k]] = nid;
            if (j - i > 1) merged += (j - i - 1);
            i = j;
        }
        if (merged > 0 || pm.canonical_vertices) {
            ps.welded_merged = merged;
            size_t NV = rep.size();
            std::vector<float> p2(3 * NV), n2(3 * NV);
            std::vector<u8> c2(NV * cstride);
            for (size_t i = 0; i < NV; ++i) {
                u32 s = rep[i];
                std::memcpy(&p2[i * 3], &m.pos[(size_t)s * 3], 12);
                std::memcpy(&n2[i * 3], &m.nor[(size_t)s * 3], 12);
                std::memcpy(&c2[i * cstride], &m.col[(size_t)s * cstride], cstride);
            }
            for (auto& x : m.idx) x = vmap[x];
            m.pos.swap(p2); m.nor.swap(n2); m.col.swap(c2); m.V = (u32)NV;
        }
    }
}

// ============================================================================
// Main cleanup driver
// ============================================================================
static std::string fmt_double(double v) {
    char buf[64]; auto r = std::to_chars(buf, buf + sizeof(buf), v); return std::string(buf, r.ptr);
}

void clean_mesh(Mesh& m, const Params& pm, Stats& st) {
    g_threads = pm.threads; g_fast = pm.fast; apply_threads();
    Timer total;
    auto addstage = [&](const char* name, double s) { st.stages.push_back({name, s}); };
    st.input_faces = m.idx.size() / 3; st.input_vertices = m.V;
    PreStats ps; preprocess(m, pm, ps);
    st.degenerate_removed = ps.degenerate_removed; st.index_duplicates_removed = ps.index_dup_removed;
    st.geometric_duplicates_removed = ps.geom_dup_removed; st.unused_removed = ps.unused_removed; st.welded_vertices_merged = ps.welded_merged;
    addstage("preprocess", total.lap());
    const bool enhanced = (pm.profile == "enhanced");
    HoleStats hs_total;
    BridgeStats bs;
    WindingStats ws; std::vector<u32> welded; u32 ngroups = 0;
    std::string s3_summary;
    std::string s3_final_winding;
    EdgeTable final_et;
    bool have_final_et = false;

    auto accumulate_hole = [&](const HoleStats& hs) {
        hs_total.boundary_edges_in = hs.boundary_edges_in;
        hs_total.boundary_cycles_simple += hs.boundary_cycles_simple;
        hs_total.boundary_cycles_filled += hs.boundary_cycles_filled;
        hs_total.boundary_edges_filled += hs.boundary_edges_filled;
        hs_total.added_vertices += hs.added_vertices;
        hs_total.added_faces += hs.added_faces;
        hs_total.outer_boundary_cycles_skipped = hs.outer_boundary_cycles_skipped;
        hs_total.largest_cycle_edges_filled = std::max(hs_total.largest_cycle_edges_filled, hs.largest_cycle_edges_filled);
        hs_total.unsafe_cycles_skipped += hs.unsafe_cycles_skipped;
    };
    auto finish_hole_json = [&]() {
        st.holes_filled = (size_t)hs_total.boundary_cycles_filled; st.hole_faces_added = (size_t)hs_total.added_faces; st.hole_vertices_added = (size_t)hs_total.added_vertices;
        st.hole_fill_stats_json = std::string("{\"boundary_edges_in\":") + std::to_string(hs_total.boundary_edges_in) + ",\"boundary_cycles_simple\":" + std::to_string(hs_total.boundary_cycles_simple)
            + ",\"boundary_cycles_filled\":" + std::to_string(hs_total.boundary_cycles_filled) + ",\"boundary_edges_filled\":" + std::to_string(hs_total.boundary_edges_filled)
            + ",\"added_vertices\":" + std::to_string(hs_total.added_vertices) + ",\"added_faces\":" + std::to_string(hs_total.added_faces)
            + ",\"outer_boundary_cycles_skipped\":" + std::to_string(hs_total.outer_boundary_cycles_skipped) + ",\"largest_cycle_edges_filled\":" + std::to_string(hs_total.largest_cycle_edges_filled)
            + ",\"unsafe_cycles_skipped\":" + std::to_string(hs_total.unsafe_cycles_skipped) + "}";
    };

    if (!enhanced) {
        // v4-compatible order: hole fill -> winding repair -> crack bridge -> crease split
        {
            Timer t;
            if (pm.fill_holes) { HoleStats hs; stage_hole_fill(m, pm, hs, false); accumulate_hole(hs); }
            addstage("hole_fill", t.lap());
        }
        finish_hole_json();
        {
            Timer t;
            stage_winding(m, pm, ws, welded, ngroups);
            addstage("winding", t.lap());
        }
        {
            Timer t;
            if (pm.bridge_cracks) {
                if (pm.converge) {
                    std::unordered_set<TripleKey, TripleHash> added;
                    added.reserve(1 << 20);
                    int total_pass = 0;
                    for (int pi = 0; pi < 32; ++pi) {
                        BridgePassStats bp = bridge_one_pass(m, pm, added, pm.fast);
                        bp.pass = ++total_pass;
                        bs.added_faces += bp.added_faces; bs.duplicate_skipped += bp.duplicate_skipped; bs.passes_run = total_pass;
                        bs.passes.push_back(bp);
                        if (bp.added_faces == 0) break;
                    }
                } else {
                    stage_bridge(m, pm, bs);
                }
            }
            addstage("bridge", t.lap());
        }
    } else {
        // Enhanced Stage-3 pipeline:
        //   1) v4-order pre-winding hole fill (per-edge parity-0 fan orientation like v4),
        //      gated by strict Stage-3 spatial/topology safety; rejected flat centroid caps are
        //      retried with a tiny +/- Newell-normal centre lift before giving up,
        //   2) v4 winding repair (Python-v4 MST order) with source-normal sign alignment,
        //   3) fixed-point loop of safety-gated hole fill + bridge/virtual-tent convergence +
        //      embedded-cycle triangulation: no touched edge may exceed multiplicity 2, new faces
        //      must be parity-0 consistent, non-degenerate, non-duplicate and strictly
        //      non-intersecting with existing mesh, prior additions and the current batch,
        //   4) post-topology canonical-vertex order and relative-only winding fixed point,
        //   5) hybrid crease-split normals: v4 face smoothing groups, split only where
        //      disconnected local corner fans conflict (>~26 deg tilt from their group average).
        double wind_sec = 0.0, hole_sec = 0.0, bridge_sec = 0.0, safety_sec = 0.0, normals_sec = 0.0, canon_sec = 0.0, cycle_sec = 0.0;
        std::unordered_set<TripleKey, TripleHash> added;
        added.reserve(1 << 20);
        FlatTripleSet rejected;
        rejected.init(1 << 20);
        const size_t F_base = m.idx.size() / 3;
        double smn[3] = {1e300, 1e300, 1e300}, smx[3] = {-1e300, -1e300, -1e300};
        for (size_t i = 0; i < m.V; ++i) for (int k = 0; k < 3; ++k) {
            double v = m.pos[i * 3 + k]; smn[k] = std::min(smn[k], v); smx[k] = std::max(smx[k], v);
        }
        double s3_scale = rms_norm3(smx[0] - smn[0], smx[1] - smn[1], smx[2] - smn[2]);
        Stage3Safety safety;
        {
            Timer t;
            safety.init(m, s3_scale, F_base, pm.fast);
            safety_sec += t.lap();
        }
        BoundaryWorkspace bws;
        bws.init_hole_only(m, pm.fast);
        std::vector<uint8_t> tip_mask;
        // 1) v4-order pre-winding hole fill, strictly gated. The lightweight workspace is only
        // read here and replaced by the post-winding edge table, so it does not track additions.
        if (pm.fill_holes) {
            Timer t;
            safety.begin_pass();
            HoleStats hs; stage_hole_fill_ws(m, pm, hs, bws, false, &safety, false, nullptr, false);
            accumulate_hole(hs);
            if (hs.added_faces > 0) {
                safety.sync_ids(m);
                safety.rebuild_dynamic(m, F_base, m.idx.size() / 3);
            }
            hole_sec += t.lap();
        }
        // Weld-group state reused by winding and subsequent canonical normal updates.
        WeldState nws;
        { Timer tn; nws.init_full(m, pm.weld_tolerance, pm.fast); normals_sec += tn.lap(); }
        // 2) v4 winding repair (same MST ordering as Python v4) with source-normal sign alignment.
        EdgeTable wind_et;
        {
            Timer t;
            stage_winding(m, pm, ws, welded, ngroups, false, !m.face_src_n.empty() ? &m.face_src_n : nullptr, &nws.welded, nws.ngroups, &wind_et, true, false, false);
            wind_sec += t.lap();
        }
        // Reuse the post-winding edge table (halfedge slots updated for flipped faces) to build the
        // boundary workspace without sorting edges again.  stage_winding already produced canonical
        // welded smooth normals in m.nor.
        bws.init_from_table(m, std::move(wind_et));
        int total_pass = 0;
        CycleFillStats cfs;
        FlatPartnerMap partner_cache; partner_cache.init(1 << 16);
        FlatTentFailSet tent_failed; tent_failed.init(1 << 16);
        FlatPatchFailSet patch_failed; patch_failed.init(1 << 16);
        std::vector<u32> tip_val_cache;
        size_t tip_prevF = 0;
        auto topology_closure = [&](int max_outer) -> bool {
            bool any_total = false, last_any = false;
            for (int outer = 0; outer < max_outer; ++outer) {
                bool any = false;
                if (pm.fill_holes) {
                    Timer t;
                    safety.begin_pass();
                    HoleStats hs; stage_hole_fill_ws(m, pm, hs, bws, false, &safety, false, nullptr);
                    accumulate_hole(hs);
                    hole_sec += t.lap();
                    if (hs.added_faces > 0) {
                        any = true;
                        safety.sync_ids(m);
                        safety.rebuild_dynamic(m, F_base, m.idx.size() / 3);
                        { Timer tn; nws.compute_normals(m, pm.weld_tolerance, pm.fast); normals_sec += tn.lap(); }
                        partner_cache.clear(); patch_failed.clear();
                    }
                }
                // Marker-free dangling-flap-tip mask for this outer round: excludes flap rims
                // (original or virtual-tent tips) from further bridging/chaining and cycle growth.
                compute_dangling_tips(m, bws, tip_mask, &tip_val_cache, &tip_prevF);
                bool need_normals = false;
                if (pm.bridge_cracks) {
                    Timer t;
                    bool bridge_added_any = false;
                    for (int pi = 0; pi < 32; ++pi) {
                        safety.begin_pass();
                        BridgePassStats bp = bridge_pass_ws(m, pm, added, pm.fast, bws, safety, rejected, partner_cache, &tip_mask, &tent_failed, &patch_failed);
                        bp.pass = ++total_pass;
                        bs.added_faces += bp.added_faces;
                        bs.duplicate_skipped += bp.duplicate_skipped;
                        bs.passes_run = total_pass;
                        bs.passes.push_back(bp);
                        if (bp.added_faces > 0) {
                            any = true;
                            bridge_added_any = true;
                            safety.sync_ids(m);
                            safety.rebuild_dynamic(m, F_base, m.idx.size() / 3);
                        }
                        if (bp.added_faces == 0) break;
                    }
                    bridge_sec += t.lap();
                    if (bridge_added_any) {
                        need_normals = true;
                        partner_cache.clear(); patch_failed.clear();
                    }
                }
                {
                    Timer t;
                    safety.begin_pass();
                    size_t before_f = m.idx.size() / 3;
                    stage_cycle_fill_ws(m, pm, bws, safety, added, rejected, cfs, &tip_mask);
                    cycle_sec += t.lap();
                    if (m.idx.size() / 3 > before_f) {
                        any = true;
                        safety.sync_ids(m);
                        safety.rebuild_dynamic(m, F_base, m.idx.size() / 3);
                        need_normals = true;
                        partner_cache.clear(); patch_failed.clear();
                    }
                }
                // cycle-fill does not read vertex normals, so one incremental normal update after
                // both bridge and cycle additions is equivalent to updating after each phase.
                if (need_normals) { Timer tn; nws.compute_normals(m, pm.weld_tolerance, pm.fast); normals_sec += tn.lap(); }
                last_any = any;
                if (!any) break;
                any_total = true;
            }
            (void)any_total;
            return last_any;
        };
        // All post-winding topology additions are required to be parity-0 consistent and not to
        // touch any edge of multiplicity >= 2, so the initial winding repair remains a fixed point.
        // topology_closure already updates smooth normals after every committed addition, so no
        // extra full rebuild is needed between calls; repeat only if a call hit its outer cap.
        for (int rr = 0; rr < 32; ++rr) {
            bool more = topology_closure(16);
            partner_cache.clear(); patch_failed.clear();
            if (!more) break;
        }
        // Canonical-vertex joint fixed point: canonicalize vertex IDs, run relative-only winding
        // under those IDs, rebuild the ID-keyed workspaces/caches for the canonicalized mesh
        // (equivalent to a fresh run), then run topology closure to convergence. Repeat until a
        // canonicalized round adds no faces and relative winding is stable. This makes a clean
        // re-run of the normal-split output, whose preprocess weld reproduces the same canonical
        // IDs, a genuine same-rules fixed point without any input/metadata bypass.
        std::vector<u32> fw_rep;
        for (int fw_round = 0; fw_round < 16; ++fw_round) {
            const size_t V_before_canon = (size_t)m.V;
            {
                Timer tc;
                canonicalize_vertices_exact(m, &fw_rep);
                canon_sec += tc.lap();
            }
            const bool pure_relabel = (fw_rep.size() == (size_t)m.V && fw_rep.size() == V_before_canon);
            // Remap the welded partition through canonicalization's new->old permutation instead
            // of rebuilding the weld hash map; reset the incremental normal cache.
            bool remapped = false;
            if (fw_rep.size() == (size_t)m.V && nws.ngroups > 0) {
                bool ok = true;
                for (u32 oldid : fw_rep) if ((size_t)oldid >= nws.welded.size()) { ok = false; break; }
                if (ok) {
                    std::vector<u32> nw(fw_rep.size());
                    for (size_t i = 0; i < fw_rep.size(); ++i) nw[i] = nws.welded[fw_rep[i]];
                    nws.welded.swap(nw);
                    nws.cache_ready = false; nws.normal_last_F = 0;
                    nws.nfn.clear(); nws.nacc.clear();
                    nws.grp_off.clear(); nws.grp_verts.clear();
                    nws.dirty_flag.clear(); nws.dirty_list.clear();
                    remapped = true;
                }
            }
            if (!remapped) {
                Timer tn; nws.init_full(m, pm.weld_tolerance, pm.fast); normals_sec += tn.lap();
            }
            Timer tw;
            WindingStats ws_final;
            std::vector<u32> wf_welded; u32 wf_ng = 0;
            stage_winding(m, pm, ws_final, wf_welded, wf_ng, false, nullptr, &nws.welded, nws.ngroups, &final_et, true, true, false);
            have_final_et = false; // final_et is consumed by the boundary workspace below
            wind_sec += tw.lap();
            s3_final_winding = std::string("{\"rounds\":") + std::to_string(fw_round + 1)
                + ",\"oriented_relative\":" + std::to_string(ws_final.oriented_relative)
                + ",\"components\":" + std::to_string(ws_final.components)
                + ",\"components_sign_adjusted\":" + std::to_string(ws_final.sign_adjusted)
                + ",\"repaired\":" + (ws_final.winding_repaired ? "true" : "false")
                + ",\"initial_conflicts\":" + std::to_string(ws_final.initial_conflicts)
                + ",\"initial_pairs\":" + std::to_string(ws_final.initial_pairs) + "}";
            // Rebuild every vertex-ID-keyed structure for the canonicalized mesh and clear all
            // per-pass caches, exactly matching the fresh-run state of a clean re-run.
            {
                Timer ts;
                if (pure_relabel) {
                    // Pure vertex-ID permutation: BVH boxes/positions and pos_set are unchanged;
                    // only vpk needs relabeling, so no O(V+F) safety rebuild is needed.
                    safety.permute_vertices(m, fw_rep);
                } else {
                    safety.reindex_vertices(m);
                    safety.sync_ids(m);
                    safety.rebuild_dynamic(m, F_base, m.idx.size() / 3);
                }
                // Reuse the edge table stage_winding just built (same current mesh) instead of
                // sorting all half-edges again for the boundary workspace.
                bws.init_from_table(m, std::move(final_et));
                partner_cache.clear(); patch_failed.clear();
                tent_failed.clear();
                added.clear();
                rejected.clear();
                tip_val_cache.clear(); tip_prevF = 0;
                safety_sec += ts.lap();
            }
            size_t f_before_closure = m.idx.size() / 3;
            for (int ck = 0; ck < 64; ++ck) {
                bool more = topology_closure(16);
                if (!more) break;
            }
            const bool added_any = (m.idx.size() / 3 > f_before_closure);
            if (!added_any && ws_final.oriented_relative == 0) {
                // Closure made no additions, so bws.et is still the complete edge table of the
                // final mesh; hand it back to crease-split normals.
                final_et = std::move(bws.et);
                have_final_et = true;
                break;
            }
        }
        addstage("hole_fill", hole_sec);
        addstage("bridge", bridge_sec);
        addstage("winding", wind_sec);
        addstage("safety", safety_sec);
        addstage("normals_update", normals_sec);
        addstage("cycle_fill", cycle_sec);
        addstage("canonicalize", canon_sec);
        finish_hole_json();
        s3_summary = std::string("{\"cycle_fill\":{\"eligible_cycles\":") + std::to_string(cfs.eligible_cycles)
            + ",\"cycles_filled\":" + std::to_string(cfs.cycles_filled)
            + ",\"added_faces\":" + std::to_string(cfs.added_faces)
            + ",\"skipped_topology\":" + std::to_string(cfs.skipped_topology)
            + ",\"skipped_unsafe\":" + std::to_string(cfs.skipped_unsafe)
            + "},\"accepted_triangles\":" + std::to_string(safety.accepted_triangles)
            + ",\"rejected_intersection\":" + std::to_string(safety.rejected_intersection)
            + ",\"rejected_duplicate\":" + std::to_string(safety.rejected_duplicate)
            + ",\"rejected_degenerate\":" + std::to_string(safety.rejected_degenerate)
            + ",\"static_baseline_triangles\":" + std::to_string(safety.static_triangles)
            + ",\"accepted_dynamic_triangles\":" + std::to_string(safety.dynamic_triangles)
            + ",\"tri_tests_static\":" + std::to_string(safety.tri_tests_static)
            + ",\"tri_tests_dynamic\":" + std::to_string(safety.tri_tests_dynamic)
            + ",\"tri_tests_pass\":" + std::to_string(safety.tri_tests_pass)
            + ",\"tri_tests_batch\":" + std::to_string(safety.tri_tests_batch)
            + ",\"seconds_init\":" + fmt_double(safety.seconds_init)
            + ",\"seconds_dynamic_build\":" + fmt_double(safety.seconds_dynamic_build)
            + ",\"face_normal_min_dot\":0.2";
        if (!s3_final_winding.empty()) s3_summary += ",\"final_winding_fix\":" + s3_final_winding;
        s3_summary += "}";
    }
    st.bridge_faces_added = (size_t)bs.added_faces; st.bridge_passes_run = (size_t)bs.passes_run;
    {
        std::string j = "{\"added_faces\":" + std::to_string(bs.added_faces) + ",\"passes_run\":" + std::to_string(bs.passes_run) + ",\"duplicate_skipped\":" + std::to_string(bs.duplicate_skipped) + ",\"passes\":[";
        for (size_t i = 0; i < bs.passes.size(); ++i) {
            auto& p = bs.passes[i];
            if (i) j += ",";
            j += "{\"pass\":" + std::to_string(p.pass) + ",\"faces_in\":" + std::to_string(p.faces_in) + ",\"boundary_edges_in\":" + std::to_string(p.boundary_edges_in)
               + ",\"eligible_components\":" + std::to_string(p.eligible_components) + ",\"eligible_edges\":" + std::to_string(p.eligible_edges)
               + ",\"bridged_edges\":" + std::to_string(p.bridged_edges) + ",\"no_partner\":" + std::to_string(p.no_partner)
               + ",\"degenerate\":" + std::to_string(p.degenerate) + ",\"duplicate_skipped\":" + std::to_string(p.duplicate_skipped)
               + ",\"tangent_rejected\":" + std::to_string(p.tangent_rejected) + ",\"nonmanifold_rejected\":" + std::to_string(p.nonmanifold_rejected) + ",\"intersection_rejected\":" + std::to_string(p.intersection_rejected) + ",\"tent_faces\":" + std::to_string(p.tent_faces) + ",\"vertex_link_rejected\":" + std::to_string(p.vertex_link_rejected) + ",\"edge_patch_attempts\":" + std::to_string(p.edge_patch_attempts) + ",\"edge_patch_unsafe\":" + std::to_string(p.edge_patch_unsafe) + ",\"edge_patch_faces\":" + std::to_string(p.edge_patch_faces) + ",\"added_faces\":" + std::to_string(p.added_faces) + "}";
        }
        j += "]}";
        st.bridge_stats_json = j;
    }
    st.remaining_conflicts = -1;
    st.winding_stats_json = std::string("{\"components\":") + std::to_string(ws.components) + ",\"oriented_triangles_relative\":" + std::to_string(ws.oriented_relative)
        + ",\"components_sign_adjusted\":" + std::to_string(ws.sign_adjusted) + ",\"closed_components_oriented_by_volume\":" + std::to_string(ws.closed_volume)
        + ",\"open_components_oriented_by_source_normals\":" + std::to_string(ws.open_source) + ",\"ambiguous_components\":" + std::to_string(ws.ambiguous)
        + ",\"parallel_constraints_dropped\":" + std::to_string(ws.parallel_dropped) + ",\"constraint_conflicts_before_polish\":" + std::to_string(ws.conflicts_before_polish)
        + ",\"winding_repaired\":" + (ws.winding_repaired ? "true" : "false") + ",\"conflict_ratio_before\":" + fmt_double(ws.conflict_ratio_before)
        + ",\"initial_shared_edge_conflicts\":" + std::to_string(ws.initial_conflicts) + ",\"initial_shared_edge_pairs\":" + std::to_string(ws.initial_pairs)
        + ",\"faces_opposing_smooth_normals\":" + std::to_string(ws.opposing_smooth)
        + ",\"constraint_conflicts\":" + std::to_string(ws.conflicts_before_polish) + "}";
    ConflictCounts final_fc;
    SplitStats ss;
    {
        Timer t;
        split_crease_normals(m, pm.crease_angle, pm.fast, ss, &final_fc, pm.profile == "enhanced", 0, pm.profile == "enhanced",
                             (pm.profile == "enhanced" && have_final_et) ? &final_et : nullptr);
        addstage("split_normals", t.lap());
    }
    st.remaining_conflicts = final_fc.conflicts;
    {
        st.extra_json = std::string("\"final_conflicts\":{\"shared_edge_conflicts\":") + std::to_string(final_fc.conflicts) + ",\"shared_edge_pairs\":" + std::to_string(final_fc.pairs)
            + ",\"nonmanifold_edges\":" + std::to_string(final_fc.nonmanifold) + ",\"boundary_edges\":" + std::to_string(final_fc.boundary) + "}";
        if (!s3_summary.empty()) st.extra_json += ",\"stage3_safety\":" + s3_summary;
    }
    st.smoothing_groups = (size_t)ss.smoothing_groups;    st.smoothing_groups = (size_t)ss.smoothing_groups; st.vertices_after_split = (size_t)ss.vertices_after_split;
    st.output_faces = m.idx.size() / 3; st.output_vertices = m.V;
    double nmin = 1e300, nmax = 0;
    bool nfinite = true;
    int nt = 1;
#ifdef _OPENMP
    if (g_fast && m.V > 200000) nt = std::max(1, omp_get_max_threads());
#endif
    std::vector<double> tmin((size_t)nt, 1e300), tmax((size_t)nt, 0.0);
    std::vector<int> tfin((size_t)nt, 1);
    #pragma omp parallel num_threads(nt) if(nt > 1)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double lmn = 1e300, lmx = 0.0; int fin = 1;
        #pragma omp for schedule(static)
        for (i64 ii = 0; ii < (i64)m.V; ++ii) {
            size_t i = (size_t)ii;
            double x = m.nor[i * 3], y = m.nor[i * 3 + 1], z = m.nor[i * 3 + 2];
            double l = rms_norm3(x, y, z);
            if (!std::isfinite(l)) fin = 0;
            lmn = std::min(lmn, l); lmx = std::max(lmx, l);
        }
        tmin[(size_t)tid] = lmn; tmax[(size_t)tid] = lmx; tfin[(size_t)tid] = fin;
    }
    for (int t = 0; t < nt; ++t) { nmin = std::min(nmin, tmin[(size_t)t]); nmax = std::max(nmax, tmax[(size_t)t]); if (!tfin[(size_t)t]) nfinite = false; }
    if (!nfinite) throw std::runtime_error("Normal validation failed (non-finite)");
    if (nmin < 1.0 - 2e-3 || nmax > 1.0 + 2e-3) throw std::runtime_error("Normal validation failed");
    st.normal_min_len = nmin; st.normal_max_len = nmax;
    double sum = 0; for (auto& s : st.stages) sum += s.seconds; st.clean_seconds = sum;
}
} // namespace tc
