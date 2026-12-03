// lpscore: teacher-forced log-prob scorer and greedy generator on top of libllama.
//
// Reads one JSON request per line on stdin, writes one JSON response per line on stdout.
//   {"op":"gen",   "prompt": str, "max_tokens": int, "stop": [str...]}
//        -> {"text": str, "n_prompt": int}
//   {"op":"score", "prompts": [str...], "target": str}
//        -> {"lp": [float...], "tok_lp": [[float...]...], "n_target": int}
//      lp[i] = sum_t log p(target_t | prompts[i], target_<t)
//   {"op":"ping"} -> {"ok": true}
// The target is tokenized on its own and appended to each prompt's tokens, so every
// counterfactual prompt scores exactly the same target token sequence.
// KV reuse: the tokens currently in the cache are compared with the new sequence and only
// the part after the longest common prefix is evaluated.
//
// Build: see causal/scorer/build.sh

#include "llama.h"
#include "nlohmann/json.hpp"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using json = nlohmann::json;

static llama_model * g_model = nullptr;
static llama_context * g_ctx = nullptr;
static const llama_vocab * g_vocab = nullptr;
static std::vector<llama_token> g_cache;  // tokens currently in the KV cache (seq 0)
static int g_n_ctx = 0;
static int g_n_batch = 0;

static std::vector<llama_token> tokenize(const std::string & text, bool parse_special) {
    int n = -llama_tokenize(g_vocab, text.c_str(), (int) text.size(), nullptr, 0, false, parse_special);
    std::vector<llama_token> out(n);
    int m = llama_tokenize(g_vocab, text.c_str(), (int) text.size(), out.data(), n, false, parse_special);
    if (m < 0) { out.clear(); return out; }
    out.resize(m);
    return out;
}

static std::string piece(llama_token t) {
    char buf[256];
    int n = llama_token_to_piece(g_vocab, t, buf, sizeof(buf), 0, false);
    if (n < 0) return "";
    return std::string(buf, n);
}

// Evaluate `toks` with KV reuse. Returns log-softmax rows for positions in [want_from, toks.size()).
// Row j corresponds to the distribution predicting token toks[want_from + j + 1]... see callers.
// out_logits gets one vector<float> (log-probs of selected ids) per requested position via callback.
static bool eval_tokens(const std::vector<llama_token> & toks, int want_from,
                        std::vector<std::vector<float>> * want_rows_full,
                        const std::vector<llama_token> * select_ids,
                        std::vector<float> * selected_lp) {
    if ((int) toks.size() > g_n_ctx) return false;
    // longest common prefix with cache; always re-evaluate at least the positions we need logits for
    size_t lcp = 0;
    while (lcp < g_cache.size() && lcp < toks.size() && g_cache[lcp] == toks[lcp]) lcp++;
    if (lcp > (size_t) want_from) lcp = want_from;
    if (lcp == toks.size()) lcp = toks.size() - 1;
    llama_memory_t mem = llama_get_memory(g_ctx);
    if (!llama_memory_seq_rm(mem, 0, (llama_pos) lcp, -1)) {
        llama_memory_clear(mem, true);
        lcp = 0;
    }
    g_cache.resize(lcp);

    const int n_vocab = llama_vocab_n_tokens(g_vocab);
    llama_batch batch = llama_batch_init(g_n_batch, 0, 1);
    size_t pos = lcp;
    while (pos < toks.size()) {
        int n = (int) std::min((size_t) g_n_batch, toks.size() - pos);
        batch.n_tokens = n;
        for (int i = 0; i < n; i++) {
            size_t p = pos + i;
            batch.token[i] = toks[p];
            batch.pos[i] = (llama_pos) p;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = ((int) p >= want_from) ? 1 : 0;
        }
        if (llama_decode(g_ctx, batch) != 0) {
            llama_batch_free(batch);
            llama_memory_clear(mem, true);
            g_cache.clear();
            return false;
        }
        for (int i = 0; i < n; i++) {
            size_t p = pos + i;
            g_cache.push_back(toks[p]);
            if ((int) p < want_from) continue;
            const float * lg = llama_get_logits_ith(g_ctx, i);
            double mx = -INFINITY;
            for (int v = 0; v < n_vocab; v++) mx = std::max(mx, (double) lg[v]);
            double z = 0;
            for (int v = 0; v < n_vocab; v++) z += std::exp((double) lg[v] - mx);
            double lse = mx + std::log(z);
            if (select_ids && selected_lp) {
                size_t j = p - want_from;  // predicts token at p+1
                if (j < select_ids->size()) selected_lp->push_back((float) (lg[(*select_ids)[j]] - lse));
            }
            if (want_rows_full) {
                std::vector<float> row(n_vocab);
                for (int v = 0; v < n_vocab; v++) row[v] = (float) (lg[v] - lse);
                want_rows_full->push_back(std::move(row));
            }
        }
        pos += n;
    }
    llama_batch_free(batch);
    return true;
}

static json op_score(const json & req) {
    std::vector<llama_token> tgt = tokenize(req.at("target").get<std::string>(), false);
    json lps = json::array(), toks_lp = json::array();
    for (const auto & pj : req.at("prompts")) {
        std::vector<llama_token> pr = tokenize(pj.get<std::string>(), true);
        std::vector<llama_token> all = pr;
        all.insert(all.end(), tgt.begin(), tgt.end());
        std::vector<float> sel;
        // logits at position (len(pr)-1 + j) predict tgt[j]
        int want_from = (int) pr.size() - 1;
        std::vector<llama_token> ids = tgt;
        bool ok = !pr.empty() && eval_tokens(all, want_from, nullptr, &ids, &sel);
        if (!ok || sel.size() < tgt.size()) { lps.push_back(nullptr); toks_lp.push_back(json::array()); continue; }
        sel.resize(tgt.size());
        double s = 0; for (float x : sel) s += x;
        lps.push_back(s);
        toks_lp.push_back(sel);
    }
    return json{{"lp", lps}, {"tok_lp", toks_lp}, {"n_target", (int) tgt.size()}};
}

static json op_gen(const json & req) {
    std::vector<llama_token> toks = tokenize(req.at("prompt").get<std::string>(), true);
    int max_tokens = req.value("max_tokens", 128);
    std::vector<std::string> stops = req.value("stop", std::vector<std::string>{});
    int n_prompt = (int) toks.size();
    std::string text;
    for (int step = 0; step < max_tokens; step++) {
        std::vector<std::vector<float>> rows;
        if (!eval_tokens(toks, (int) toks.size() - 1, &rows, nullptr, nullptr) || rows.empty()) break;
        const std::vector<float> & r = rows.back();
        int best = 0;
        for (int v = 1; v < (int) r.size(); v++) if (r[v] > r[best]) best = v;
        if (llama_vocab_is_eog(g_vocab, best)) break;
        toks.push_back(best);
        text += piece(best);
        bool hit = false;
        for (const auto & s : stops) {
            size_t at = text.find(s);
            if (!s.empty() && at != std::string::npos) { text = text.substr(0, at); hit = true; break; }
        }
        if (hit) break;
    }
    return json{{"text", text}, {"n_prompt", n_prompt}};
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: lpscore MODEL.gguf [n_ctx] [n_gpu_layers]\n"); return 1; }
    g_n_ctx = argc > 2 ? atoi(argv[2]) : 8192;
    int ngl = argc > 3 ? atoi(argv[3]) : 99;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    g_model = llama_model_load_from_file(argv[1], mp);
    if (!g_model) { fprintf(stderr, "model load failed\n"); return 1; }
    g_vocab = llama_model_get_vocab(g_model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = g_n_ctx;
    cp.n_batch = 1024;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.no_perf = true;
    g_n_batch = cp.n_batch;
    g_ctx = llama_init_from_model(g_model, cp);
    if (!g_ctx) { fprintf(stderr, "context init failed\n"); return 1; }
    fprintf(stderr, "lpscore ready n_ctx=%d\n", g_n_ctx);
    fflush(stderr);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json resp;
        try {
            json req = json::parse(line);
            std::string op = req.value("op", "");
            if (op == "score") resp = op_score(req);
            else if (op == "gen") resp = op_gen(req);
            else if (op == "ping") resp = json{{"ok", true}};
            else resp = json{{"error", "unknown op"}};
            if (req.contains("id")) resp["id"] = req["id"];
        } catch (const std::exception & e) {
            resp = json{{"error", e.what()}};
        }
        std::cout << resp.dump() << "\n" << std::flush;
    }
    llama_free(g_ctx);
    llama_model_free(g_model);
    return 0;
}
