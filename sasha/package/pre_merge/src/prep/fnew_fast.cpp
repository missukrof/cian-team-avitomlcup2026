// Fast OpenMP C++17 builder for F_NEW40 cols 0..25:
//   0..11 : 10-day causal item contextual baseline anomalies (df1..df4, zf1..zf4, df5, d_logM, sd_f2, sd_f3)
//  12..19 : Density-matched live peer-pool contextual anomalies (df1..df4 live, f2-max, f3-max, d_logM live, log_cnt_live)
//  20..25 : Multi-feed user trajectory & skipped-impression fatigue (causal train-hist + live peer-pool user session)
// Strictly ZERO c_y usage and ZERO future h_item usage.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>

struct NpyHeader {
    std::vector<int64_t> shape;
    size_t data_offset;
    size_t itemsize;
};

static NpyHeader parse_npy(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Cannot open " << path << "\n"; std::exit(1); }
    char magic[6];
    f.read(magic, 6);
    uint8_t maj = 0, minv = 0;
    f.read(reinterpret_cast<char*>(&maj), 1);
    f.read(reinterpret_cast<char*>(&minv), 1);
    uint32_t hlen = 0;
    if (maj == 1) {
        uint16_t h16 = 0;
        f.read(reinterpret_cast<char*>(&h16), 2);
        hlen = h16;
    } else {
        f.read(reinterpret_cast<char*>(&hlen), 4);
    }
    std::string hdr(hlen, '\0');
    f.read(&hdr[0], hlen);
    NpyHeader out;
    out.data_offset = (maj == 1 ? 10 : 12) + hlen;
    auto pd = hdr.find("'descr'");
    auto q1 = hdr.find('\'', pd + 7);
    auto q2 = hdr.find('\'', q1 + 1);
    std::string descr = hdr.substr(q1 + 1, q2 - q1 - 1);
    out.itemsize = std::stoull(descr.substr(2));
    auto p1 = hdr.find('(');
    auto p2 = hdr.find(')', p1);
    std::string s = hdr.substr(p1 + 1, p2 - p1 - 1);
    size_t pos = 0;
    while (pos < s.size()) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == ',')) ++pos;
        if (pos >= s.size()) break;
        size_t nxt = s.find(',', pos);
        std::string tok = (nxt == std::string::npos) ? s.substr(pos) : s.substr(pos, nxt - pos);
        out.shape.push_back(std::stoll(tok));
        if (nxt == std::string::npos) break;
        pos = nxt + 1;
    }
    return out;
}

template <typename T>
static std::vector<T> load_npy_vec(const std::string& path) {
    auto h = parse_npy(path);
    if (h.itemsize != sizeof(T)) {
        std::cerr << "DTYPE_MISMATCH on " << path << ": file itemsize=" << h.itemsize << " vs sizeof(T)=" << sizeof(T) << "\n";
        std::exit(1);
    }
    int64_t n = 1;
    for (auto d : h.shape) n *= d;
    std::vector<T> v(n);
    std::ifstream f(path, std::ios::binary);
    f.seekg(h.data_offset);
    f.read(reinterpret_cast<char*>(v.data()), n * sizeof(T));
    return v;
}

static std::vector<int64_t> load_int64_any(const std::string& path) {
    auto h = parse_npy(path);
    if (h.itemsize == sizeof(int64_t)) {
        return load_npy_vec<int64_t>(path);
    }
    if (h.itemsize == sizeof(int32_t)) {
        auto v32 = load_npy_vec<int32_t>(path);
        return std::vector<int64_t>(v32.begin(), v32.end());
    }
    std::cerr << "Unsupported integer itemsize on " << path << ": " << h.itemsize << "\n";
    std::exit(1);
}

struct ItemHistAcc {
    uint32_t cnt = 0;
    float s[5] = {0, 0, 0, 0, 0};
    float sq[4] = {0, 0, 0, 0};
    float slm = 0.0f;
};

struct SplitArrays {
    int64_t n_feeds = 0;
    int64_t n_cands = 0;
    std::vector<int64_t> ts;
    std::vector<int32_t> uid;
    std::vector<int32_t> clen;
    std::vector<int32_t> hlen;
    std::vector<int64_t> coff;
    std::vector<int64_t> hoff;
    std::vector<int32_t> citem;
    std::vector<int8_t> ccat;
    std::vector<float> cf;      // [n_cands * 5]
    std::vector<int32_t> hitem;
};

static SplitArrays load_split_raw(const std::string& dir) {
    SplitArrays S;
    auto ts32 = load_npy_vec<int32_t>(dir + "/ts.npy");
    S.ts.assign(ts32.begin(), ts32.end());
    S.uid = load_npy_vec<int32_t>(dir + "/user_id.npy");
    S.clen = load_npy_vec<int32_t>(dir + "/c_len.npy");
    S.hlen = load_npy_vec<int32_t>(dir + "/h_len.npy");
    S.n_feeds = S.clen.size();
    S.coff.resize(S.n_feeds + 1, 0);
    S.hoff.resize(S.n_feeds + 1, 0);
    for (int64_t i = 0; i < S.n_feeds; ++i) {
        S.coff[i + 1] = S.coff[i] + S.clen[i];
        S.hoff[i + 1] = S.hoff[i] + S.hlen[i];
    }
    S.n_cands = S.coff[S.n_feeds];
    S.citem = load_npy_vec<int32_t>(dir + "/c_item.npy");
    S.ccat = load_npy_vec<int8_t>(dir + "/c_cat.npy");
    S.cf = load_npy_vec<float>(dir + "/c_f.npy");
    S.hitem = load_npy_vec<int32_t>(dir + "/h_item.npy");
    return S;
}

static constexpr int64_t MAX_ITEM = 111500000;
static constexpr int N_COLS = 26;

static void score_feeds_hist(
    const SplitArrays& S,
    const std::vector<int64_t>& feed_list,
    const std::vector<int64_t>& out_row_off,
    const std::vector<ItemHistAcc>& H,
    const float g_mu[5],
    float g_lm,
    float* out_mat
) {
    const float prior = 3.0f;
    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t idx = 0; idx < feed_list.size(); ++idx) {
        int64_t f = feed_list[idx];
        int64_t cs = S.coff[f], ce = S.coff[f + 1];
        int64_t os = out_row_off[idx];
        float lm = std::log1p(static_cast<float>(ce - cs));
        for (int64_t r = cs; r < ce; ++r) {
            int32_t it = S.citem[r];
            float* dst = out_mat + (os + (r - cs)) * N_COLS;
            const float* fv = &S.cf[r * 5];
            if (it >= 0 && it < MAX_ITEM && H[it].cnt > 0) {
                const auto& a = H[it];
                float c = static_cast<float>(a.cnt);
                float w = c / (c + prior);
                for (int k = 0; k < 4; ++k) {
                    float mu_raw = a.s[k] / c;
                    float mu = (a.s[k] + prior * g_mu[k]) / (c + prior);
                    float var = std::max(0.0f, a.sq[k] / c - mu_raw * mu_raw);
                    float sd = std::sqrt(var + 0.0016f);
                    dst[k] = (fv[k] - mu) * w;
                    dst[4 + k] = ((fv[k] - mu) / sd) * w;
                    if (k == 1) dst[10] = (c >= 2.0f) ? std::sqrt(var) : 0.0f;
                    if (k == 2) dst[11] = (c >= 2.0f) ? std::sqrt(var) : 0.0f;
                }
                float mu5 = (a.s[4] + prior * g_mu[4]) / (c + prior);
                float mulm = (a.slm + prior * g_lm) / (c + prior);
                dst[8] = (fv[4] - mu5) * w;
                dst[9] = (lm - mulm) * w;
            }
        }
    }
}

struct LivePosting {
    int32_t item;
    int32_t sub_group;
    int64_t ts;
    int64_t feed_uid_tag; // unique feed tag so we exclude same feed
    float f1, f2, f3, f4, lm;
};

static void compute_live_peer_block(
    const SplitArrays& S_q,
    const std::vector<int64_t>& q_feeds,
    const std::vector<int32_t>& q_sub,
    const std::vector<int64_t>& q_tag,
    const std::vector<int64_t>& out_row_off,
    const std::vector<LivePosting>& pool_sorted,
    const std::vector<int64_t>& item_ps, // size MAX_ITEM + 1
    int64_t max_fwd_sec,
    int64_t global_ts_cap,
    float* out_mat
) {
    #pragma omp parallel for schedule(dynamic, 256)
    for (size_t idx = 0; idx < q_feeds.size(); ++idx) {
        int64_t f = q_feeds[idx];
        int32_t sg = q_sub[idx];
        int64_t my_tag = q_tag[idx];
        int64_t tf = S_q.ts[f];
        int64_t t_hi = std::min(tf + max_fwd_sec, global_ts_cap);
        int64_t t_lo = tf - 96LL * 3600LL;
        int64_t cs = S_q.coff[f], ce = S_q.coff[f + 1];
        int64_t os = out_row_off[idx];
        float lm = std::log1p(static_cast<float>(ce - cs));

        for (int64_t r = cs; r < ce; ++r) {
            int32_t it = S_q.citem[r];
            if (it < 0 || it >= MAX_ITEM) continue;
            int64_t ps = item_ps[it], pe = item_ps[it + 1];
            if (ps == pe) continue;
            int cnt = 0;
            float s1 = 0, s2 = 0, s3 = 0, s4 = 0, slm = 0;
            float mx2 = -1e9f, mx3 = -1e9f;
            for (int64_t p = ps; p < pe; ++p) {
                const auto& lp = pool_sorted[p];
                if (lp.sub_group != sg || lp.feed_uid_tag == my_tag) continue;
                int64_t dt = lp.ts - tf;
                if (std::llabs(dt) < 1800LL) continue;
                if (lp.ts < t_lo || lp.ts > t_hi) continue;
                ++cnt;
                s1 += lp.f1; s2 += lp.f2; s3 += lp.f3; s4 += lp.f4; slm += lp.lm;
                if (lp.f2 > mx2) mx2 = lp.f2;
                if (lp.f3 > mx3) mx3 = lp.f3;
            }
            if (cnt > 0) {
                float fc = static_cast<float>(cnt);
                float w = fc / (fc + 1.5f);
                const float* fv = &S_q.cf[r * 5];
                float* dst = out_mat + (os + (r - cs)) * N_COLS;
                dst[12] = (fv[0] - s1 / fc) * w;
                dst[13] = (fv[1] - s2 / fc) * w;
                dst[14] = (fv[2] - s3 / fc) * w;
                dst[15] = (fv[3] - s4 / fc) * w;
                dst[16] = (fv[1] - mx2) * w;
                dst[17] = (fv[2] - mx3) * w;
                dst[18] = (lm - slm / fc) * w;
                dst[19] = std::log1p(fc);
            }
        }
    }
}

struct UserFeedRef {
    uint8_t split_id; // 0=train, 1=val, 2=test
    int32_t feed_idx;
    int32_t sub_group;
    int64_t ts;
};

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: fnew_fast <cup3_data_dir> <train_feeds_d1113.npy> <out_dir>\n";
        return 1;
    }
    std::string data_dir = argv[1];
    std::string d1113_path = argv[2];
    std::string out_dir = argv[3];

    double t0 = omp_get_wtime();
    std::cout << "[0.0s] Loading train / val / test splits...\n" << std::flush;
    SplitArrays TR = load_split_raw(data_dir + "/train");
    SplitArrays VA = load_split_raw(data_dir + "/val");
    SplitArrays TE = load_split_raw(data_dir + "/test");
    auto tfe = load_int64_any(d1113_path);
    std::cout << "[" << (omp_get_wtime() - t0) << "s] Splits loaded. d1113 feeds=" << tfe.size() << "\n" << std::flush;

    // Row offsets for outputs
    std::vector<int64_t> d1113_off(tfe.size() + 1, 0);
    for (size_t i = 0; i < tfe.size(); ++i) d1113_off[i + 1] = d1113_off[i] + TR.clen[tfe[i]];
    int64_t n_d1113_cands = d1113_off.back();

    std::vector<int64_t> va_feeds(VA.n_feeds), va_off(VA.n_feeds + 1, 0);
    for (int64_t i = 0; i < VA.n_feeds; ++i) { va_feeds[i] = i; va_off[i + 1] = VA.coff[i + 1]; }
    std::vector<int64_t> te_feeds(TE.n_feeds), te_off(TE.n_feeds + 1, 0);
    for (int64_t i = 0; i < TE.n_feeds; ++i) { te_feeds[i] = i; te_off[i + 1] = TE.coff[i + 1]; }

    std::vector<float> out_tr(n_d1113_cands * N_COLS, 0.0f);
    std::vector<float> out_va(VA.n_cands * N_COLS, 0.0f);
    std::vector<float> out_te(TE.n_cands * N_COLS, 0.0f);

    // Determine MSK day (0..13) of every train feed: ts_min is 20701.88 * 86400 (00:00 MSK)
    int64_t tr_ts0 = *std::min_element(TR.ts.begin(), TR.ts.end());
    std::vector<int> tr_day(TR.n_feeds);
    for (int64_t f = 0; f < TR.n_feeds; ++f) {
        int d = static_cast<int>((TR.ts[f] - tr_ts0) / 86400LL);
        tr_day[f] = std::max(0, std::min(13, d));
    }

    // Global priors from a stride of train
    double gs[5] = {0, 0, 0, 0, 0}, glm = 0;
    int64_t gcnt = 0;
    for (int64_t f = 0; f < TR.n_feeds; f += 17) {
        float lm = std::log1p(static_cast<float>(TR.clen[f]));
        for (int64_t r = TR.coff[f]; r < TR.coff[f + 1]; ++r) {
            for (int k = 0; k < 5; ++k) gs[k] += TR.cf[r * 5 + k];
            glm += lm;
            ++gcnt;
        }
    }
    float g_mu[5];
    for (int k = 0; k < 5; ++k) g_mu[k] = static_cast<float>(gs[k] / gcnt);
    float g_lm = static_cast<float>(glm / gcnt);

    // 1. Historical Causal Item Baseline (10-day window):
    //    target_day = 11 -> train days [1..10]
    //    target_day = 12 -> train days [2..11]
    //    target_day = 13 -> train days [3..12]
    //    val & test      -> train days [4..13]
    std::vector<ItemHistAcc> H(MAX_ITEM);
    auto build_hist_window = [&](int d_lo, int d_hi) {
        std::memset(H.data(), 0, H.size() * sizeof(ItemHistAcc));
        for (int64_t f = 0; f < TR.n_feeds; ++f) {
            int d = tr_day[f];
            if (d < d_lo || d > d_hi) continue;
            float lm = std::log1p(static_cast<float>(TR.clen[f]));
            int64_t cs = TR.coff[f], ce = TR.coff[f + 1];
            for (int64_t r = cs; r < ce; ++r) {
                int32_t it = TR.citem[r];
                if (it < 0 || it >= MAX_ITEM) continue;
                auto& a = H[it];
                a.cnt += 1;
                const float* fv = &TR.cf[r * 5];
                for (int k = 0; k < 5; ++k) a.s[k] += fv[k];
                for (int k = 0; k < 4; ++k) a.sq[k] += fv[k] * fv[k];
                a.slm += lm;
            }
        }
    };

    for (int td = 11; td <= 13; ++td) {
        std::vector<int64_t> sub_f, sub_off;
        for (size_t i = 0; i < tfe.size(); ++i) {
            if (tr_day[tfe[i]] == td) {
                sub_f.push_back(tfe[i]);
                sub_off.push_back(d1113_off[i]);
            }
        }
        build_hist_window(td - 10, td - 1);
        score_feeds_hist(TR, sub_f, sub_off, H, g_mu, g_lm, out_tr.data());
        std::cout << "[" << (omp_get_wtime() - t0) << "s] Scored hist baseline for d1113 day=" << td << " (" << sub_f.size() << " feeds)\n" << std::flush;
    }

    build_hist_window(4, 13);
    score_feeds_hist(VA, va_feeds, va_off, H, g_mu, g_lm, out_va.data());
    score_feeds_hist(TE, te_feeds, te_off, H, g_mu, g_lm, out_te.data());
    std::cout << "[" << (omp_get_wtime() - t0) << "s] Scored hist baseline for val & test.\n" << std::flush;
    H.clear(); H.shrink_to_fit();

    // 2. Live Peer-Pool Contextual Anomaly (cols 12..19):
    //    - d1113: split into 38 deterministic sub-groups (~19,967 feeds / 72h, matching val/test density)
    //    - val & test: sub_group = 99 (val U test pool; val forward horizon capped at max(VA.ts) + 18h)
    std::cout << "[" << (omp_get_wtime() - t0) << "s] Building live peer-pool index...\n" << std::flush;
    std::vector<int32_t> d1113_sg(tfe.size()), d1113_sub_by_tr(TR.n_feeds, -1);
    std::vector<int64_t> d1113_tag(tfe.size());
    for (size_t i = 0; i < tfe.size(); ++i) {
        uint64_t h = static_cast<uint64_t>(tfe[i]) * 2654435761ULL;
        int32_t sg = static_cast<int32_t>(h % 38ULL);
        d1113_sg[i] = sg;
        d1113_sub_by_tr[tfe[i]] = sg;
        d1113_tag[i] = tfe[i] + 1LL;
    }

    std::vector<LivePosting> pool;
    pool.reserve(n_d1113_cands + VA.n_cands + TE.n_cands);
    auto append_pool = [&](const SplitArrays& S, const std::vector<int64_t>& flist, const std::vector<int32_t>& sgs, int64_t tag_base) {
        for (size_t idx = 0; idx < flist.size(); ++idx) {
            int64_t f = flist[idx];
            int32_t sg = sgs[idx];
            int64_t tf = S.ts[f];
            int64_t tag = tag_base + f;
            int64_t cs = S.coff[f], ce = S.coff[f + 1];
            float lm = std::log1p(static_cast<float>(ce - cs));
            for (int64_t r = cs; r < ce; ++r) {
                int32_t it = S.citem[r];
                if (it < 0 || it >= MAX_ITEM) continue;
                const float* fv = &S.cf[r * 5];
                pool.push_back({it, sg, tf, tag, fv[0], fv[1], fv[2], fv[3], lm});
            }
        }
    };
    append_pool(TR, tfe, d1113_sg, 1LL);
    std::vector<int32_t> va_sg(VA.n_feeds, 99), te_sg(TE.n_feeds, 99);
    std::vector<int64_t> va_tag(VA.n_feeds), te_tag(TE.n_feeds);
    for (int64_t i = 0; i < VA.n_feeds; ++i) va_tag[i] = 10000000LL + i;
    for (int64_t i = 0; i < TE.n_feeds; ++i) te_tag[i] = 20000000LL + i;
    append_pool(VA, va_feeds, va_sg, 10000000LL);
    append_pool(TE, te_feeds, te_sg, 20000000LL);

    // Counting sort by item
    std::vector<int64_t> item_ps(MAX_ITEM + 1, 0);
    for (const auto& lp : pool) item_ps[lp.item + 1] += 1;
    for (int64_t i = 0; i < MAX_ITEM; ++i) item_ps[i + 1] += item_ps[i];
    std::vector<LivePosting> pool_sorted(pool.size());
    std::vector<int64_t> cur_ps = item_ps;
    for (const auto& lp : pool) pool_sorted[cur_ps[lp.item]++] = lp;
    pool.clear(); pool.shrink_to_fit();
    cur_ps.clear(); cur_ps.shrink_to_fit();

    int64_t tr_ts_max = *std::max_element(TR.ts.begin(), TR.ts.end());
    int64_t va_ts_max = *std::max_element(VA.ts.begin(), VA.ts.end());
    int64_t te_ts_max = *std::max_element(TE.ts.begin(), TE.ts.end());

    compute_live_peer_block(TR, tfe, d1113_sg, d1113_tag, d1113_off, pool_sorted, item_ps, 72LL * 3600LL, tr_ts_max, out_tr.data());
    compute_live_peer_block(VA, va_feeds, va_sg, va_tag, va_off, pool_sorted, item_ps, 72LL * 3600LL, va_ts_max + 18LL * 3600LL, out_va.data());
    compute_live_peer_block(TE, te_feeds, te_sg, te_tag, te_off, pool_sorted, item_ps, 72LL * 3600LL, te_ts_max, out_te.data());
    pool_sorted.clear(); pool_sorted.shrink_to_fit();
    item_ps.clear(); item_ps.shrink_to_fit();
    std::cout << "[" << (omp_get_wtime() - t0) << "s] Scored live peer-pool block.\n" << std::flush;

    // 3. Multi-Feed User Trajectory & Skipped-Impression Fatigue (cols 20..25):
    int32_t max_u = 2500000;
    std::vector<int64_t> u_ps(max_u + 1, 0);
    auto count_u = [&](const SplitArrays& S) {
        for (int64_t f = 0; f < S.n_feeds; ++f) {
            int32_t u = S.uid[f];
            if (u > 0 && u < max_u) u_ps[u + 1] += 1;
        }
    };
    count_u(TR); count_u(VA); count_u(TE);
    for (int32_t u = 0; u < max_u; ++u) u_ps[u + 1] += u_ps[u];
    std::vector<UserFeedRef> u_feeds(u_ps.back());
    std::vector<int64_t> u_cur = u_ps;
    for (int64_t f = 0; f < TR.n_feeds; ++f) {
        int32_t u = TR.uid[f];
        if (u > 0 && u < max_u) u_feeds[u_cur[u]++] = {0, static_cast<int32_t>(f), d1113_sub_by_tr[f], TR.ts[f]};
    }
    for (int64_t f = 0; f < VA.n_feeds; ++f) {
        int32_t u = VA.uid[f];
        if (u > 0 && u < max_u) u_feeds[u_cur[u]++] = {1, static_cast<int32_t>(f), 99, VA.ts[f]};
    }
    for (int64_t f = 0; f < TE.n_feeds; ++f) {
        int32_t u = TE.uid[f];
        if (u > 0 && u < max_u) u_feeds[u_cur[u]++] = {2, static_cast<int32_t>(f), 99, TE.ts[f]};
    }
    #pragma omp parallel for schedule(dynamic, 4096)
    for (int32_t u = 1; u < max_u; ++u) {
        int64_t s = u_ps[u], e = u_ps[u + 1];
        if (e - s > 1) {
            std::sort(u_feeds.begin() + s, u_feeds.begin() + e, [](const UserFeedRef& a, const UserFeedRef& b) {
                return a.ts < b.ts;
            });
        }
    }

    auto get_split = [&](uint8_t sid) -> const SplitArrays& {
        return (sid == 0) ? TR : ((sid == 1) ? VA : TE);
    };

    auto score_user_traj = [&](uint8_t my_sid, const SplitArrays& S, const std::vector<int64_t>& flist,
                               const std::vector<int32_t>& sgs, const std::vector<int64_t>& out_off,
                               int64_t min_train_lag_sec, int64_t ts_cap, float* out_mat) {
        #pragma omp parallel for schedule(dynamic, 256)
        for (size_t idx = 0; idx < flist.size(); ++idx) {
            int64_t f = flist[idx];
            int32_t u = S.uid[f];
            if (u <= 0 || u >= max_u) continue;
            int64_t us = u_ps[u], ue = u_ps[u + 1];
            if (ue - us <= 1) continue;

            int64_t tf = S.ts[f];
            int32_t my_sg = sgs[idx];
            int64_t cs = S.coff[f], ce = S.coff[f + 1];
            int64_t hs = S.hoff[f], he = S.hoff[f + 1];
            int64_t os = out_off[idx];

            std::vector<int32_t> hset(S.hitem.begin() + hs, S.hitem.begin() + he);
            std::sort(hset.begin(), hset.end());

            int cat_hist[64] = {0}, tot_hist = 0;
            int cat_peer[64] = {0}, tot_peer = 0;
            int n_peer_prev = 0;
            int64_t best_prev_dt = 1000000000LL;

            struct SeenItem { int32_t item; int64_t dt; bool is_peer; };
            std::vector<SeenItem> seen;
            seen.reserve(512);

            for (int64_t p = us; p < ue; ++p) {
                const auto& uf = u_feeds[p];
                if (uf.split_id == my_sid && uf.feed_idx == f) continue;
                const auto& Sp = get_split(uf.split_id);
                int64_t pcs = Sp.coff[uf.feed_idx], pce = Sp.coff[uf.feed_idx + 1];

                if (uf.split_id == 0 && tf - uf.ts >= min_train_lag_sec && tf - uf.ts <= 12LL * 86400LL) {
                    int64_t dt = tf - uf.ts;
                    for (int64_t r = pcs; r < pce; ++r) {
                        int c = std::max(0, std::min(63, static_cast<int>(Sp.ccat[r])));
                        cat_hist[c] += 1; ++tot_hist;
                        seen.push_back({Sp.citem[r], dt, false});
                    }
                }

                if (uf.sub_group == my_sg && uf.ts <= ts_cap && std::llabs(uf.ts - tf) <= 84LL * 3600LL) {
                    if (uf.ts < tf) {
                        ++n_peer_prev;
                        if (tf - uf.ts < best_prev_dt) best_prev_dt = tf - uf.ts;
                    }
                    for (int64_t r = pcs; r < pce; ++r) {
                        int c = std::max(0, std::min(63, static_cast<int>(Sp.ccat[r])));
                        cat_peer[c] += 1; ++tot_peer;
                        if (uf.ts < tf) seen.push_back({Sp.citem[r], tf - uf.ts, true});
                    }
                }
            }

            if (seen.empty() && tot_hist == 0 && tot_peer == 0) continue;
            std::sort(seen.begin(), seen.end(), [](const SeenItem& a, const SeenItem& b) {
                return a.item < b.item;
            });

            float f_nprev = std::log1p(static_cast<float>(n_peer_prev));
            float f_burst = (best_prev_dt < 1000000000LL) ? std::exp(-static_cast<float>(best_prev_dt) / 7200.0f) : 0.0f;

            for (int64_t r = cs; r < ce; ++r) {
                int32_t it = S.citem[r];
                int c = std::max(0, std::min(63, static_cast<int>(S.ccat[r])));
                float* dst = out_mat + (os + (r - cs)) * N_COLS;

                int cnt_shown = 0;
                int64_t min_dt = 1000000000LL;
                auto it_lo = std::lower_bound(seen.begin(), seen.end(), it, [](const SeenItem& a, int32_t v) { return a.item < v; });
                for (auto it_p = it_lo; it_p != seen.end() && it_p->item == it; ++it_p) {
                    ++cnt_shown;
                    if (it_p->dt < min_dt) min_dt = it_p->dt;
                }
                if (cnt_shown > 0) {
                    bool in_h = std::binary_search(hset.begin(), hset.end(), it);
                    dst[20] = std::log1p(static_cast<float>(cnt_shown));
                    dst[21] = std::exp(-static_cast<float>(min_dt) / (3.0f * 86400.0f));
                    dst[22] = in_h ? -1.0f : 1.0f;
                }
                if (tot_hist > 0) dst[23] = static_cast<float>(cat_hist[c]) / static_cast<float>(tot_hist);
                if (tot_peer > 0) dst[24] = static_cast<float>(cat_peer[c]) / static_cast<float>(tot_peer);
                dst[25] = f_nprev + 2.0f * f_burst;
            }
        }
    };

    score_user_traj(0, TR, tfe, d1113_sg, d1113_off, 48LL * 3600LL, tr_ts_max, out_tr.data());
    score_user_traj(1, VA, va_feeds, va_sg, va_off, 0LL, va_ts_max + 18LL * 3600LL, out_va.data());
    score_user_traj(2, TE, te_feeds, te_sg, te_off, 0LL, te_ts_max, out_te.data());
    std::cout << "[" << (omp_get_wtime() - t0) << "s] Scored user trajectory block.\n" << std::flush;

    auto write_bin = [&](const std::string& p, const std::vector<float>& v) {
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
    };
    write_bin(out_dir + "/d1113_c26.f32", out_tr);
    write_bin(out_dir + "/val_c26.f32", out_va);
    write_bin(out_dir + "/test_c26.f32", out_te);
    std::cout << "[" << (omp_get_wtime() - t0) << "s] DONE writing raw f32 binaries.\n" << std::flush;
    return 0;
}
