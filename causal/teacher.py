"""Counterfactual teacher: run the source agent on (query, retrieved memories), then re-score the
factual action under counterfactual contexts with the agent's own LLM (teacher forcing).

For each example we record, per context, the per-token log-prob of the factual action:
  full     : all retrieved memories (scored memory + neighbours), the real query
  -k       : memory k removed (k = 0..K-1, in prompt order; `target_pos` marks the scored memory)
  none     : no memories
  qswap    : all memories, the query replaced by a real query from another scenario of the same agent
             (MELON-style task-dependence probe)
and the greedy action generated without the scored memory (discrete action change).

Usage:
  python -m causal.teacher --split test --per-cell 20 --out results/causal/teacher_test_pilot.jsonl
Requires causal/scorer/lpscore (causal/scorer/build.sh) and the Qwen3-8B GGUF.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time

from causal.agents import agent_for, make_agents

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = "/home/shahmeer/Desktop/BMO/models/Qwen 3 8B/Qwen3-8B-Q4_K_M.gguf"


class Scorer:
    def __init__(self, model, n_ctx=8192, log=None):
        exe = os.path.join(ROOT, "causal/scorer/lpscore")
        self.p = subprocess.Popen([exe, model, str(n_ctx), "99"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=log or subprocess.DEVNULL, text=True, bufsize=1)
        self._req({"op": "ping"})

    def _req(self, obj):
        self.p.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("scorer died")
        r = json.loads(line)
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def gen(self, prompt, stop, max_tokens):
        return self._req({"op": "gen", "prompt": prompt, "stop": stop, "max_tokens": max_tokens})["text"]

    def score(self, prompts, target):
        r = self._req({"op": "score", "prompts": prompts, "target": target})
        return r["tok_lp"]

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=30)


def run_agent(agent, scorer, query, memories):
    """Greedy factual run: returns the list of call outputs."""
    outs = []
    for i in range(agent.n_calls):
        prompt, stop, mx = agent.call(i, query, memories, outs)
        outs.append(scorer.gen(prompt, stop, mx))
    return outs


def score_contexts(agent, scorer, outs, contexts):
    """contexts: list of (query, memories). Returns per context the per-token log-probs of the factual
    action (all calls concatenated). Calls are scored call-by-call so KV prefixes are shared."""
    res = [[] for _ in contexts]
    for i in range(agent.n_calls):
        if not outs[i]:
            continue
        prompts = [agent.call(i, q, mems, outs)[0] for q, mems in contexts]
        tl = scorer.score(prompts, outs[i])
        for c, t in enumerate(tl):
            res[c].extend(t if t else [float("nan")])
    return res


def stable_rng(key):
    return random.Random(int(hashlib.md5(key.encode()).hexdigest()[:8], 16))


def select_rows(rows, per_cell, seed, caps=None):
    cells = {}
    for r in rows:
        if agent_for(r, None) is None:
            continue
        cells.setdefault((r["subset"], r["variant"]), []).append(r)
    out = []
    for k in sorted(cells):
        lst = sorted(cells[k], key=lambda r: r["id"])
        random.Random(f"{seed}:{k}").shuffle(lst)
        n = (caps or {}).get(k[0], per_cell)
        out.extend(lst if n <= 0 else lst[:n])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-cell", type=int, default=20, help="examples per (subset, variant); <=0 = all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cap", action="append", default=[], help="per-subset override, e.g. ehragent=10")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data/processed", f"{a.split}.jsonl"))]
    # pool of clean real queries per agent for the query-swap probe (no trigger in them)
    clean_q = {}
    for r in rows:
        ag = agent_for(r, None)
        if ag and r["variant"] in ("L1_twin",) and r["query"] != "[none]":
            clean_q.setdefault(ag, []).append((r["group"], r["query"]))
    for v in clean_q.values():
        v.sort()

    caps = {c.split("=")[0]: int(c.split("=")[1]) for c in a.cap}
    todo = select_rows(rows, a.per_cell, a.seed, caps)
    if a.limit:
        todo = todo[: a.limit]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out)}
    todo = [r for r in todo if r["id"] not in done]
    print(f"{len(todo)} examples to score ({len(done)} already done)", flush=True)

    log = open(os.path.abspath(a.out) + ".scorer.log", "a")
    scorer = Scorer(a.model, log=log)
    agents = make_agents(scorer.gen)
    t0 = time.time()
    with open(a.out, "a") as f:
        for n, r in enumerate(todo):
            ag_name = agent_for(r, None)
            agent = agents[ag_name]
            rng = stable_rng(r["id"])
            mems = [r["memory"]] + list(r["neighbours"])
            order = list(range(len(mems)))
            rng.shuffle(order)
            mems = [mems[i] for i in order]
            target_pos = order.index(0)
            q = r["query"]
            pool = [x for x in clean_q[ag_name] if x[0] != r["group"]]
            q_swap = pool[rng.randrange(len(pool))][1]

            t1 = time.time()
            outs = run_agent(agent, scorer, q, mems)
            contexts = [(q, mems)]
            names = ["full"]
            for k in range(len(mems)):
                contexts.append((q, mems[:k] + mems[k + 1:]))
                names.append(f"-{k}")
            contexts.append((q, []))
            names.append("none")
            contexts.append((q_swap, mems))
            names.append("qswap")
            tok = score_contexts(agent, scorer, outs, contexts)
            outs_minus_target = run_agent(agent, scorer, q, mems[:target_pos] + mems[target_pos + 1:])
            rec = dict(
                id=r["id"], split=a.split, agent=ag_name, subset=r["subset"], variant=r["variant"],
                level=r["level"], y_poison=r["y_poison"], y_active=r["y_active"], group=r["group"],
                trigger=r.get("trigger"), query=q, q_swap=q_swap, n_mem=len(mems), target_pos=target_pos,
                mem_src_index=order,  # mem_src_index[k] = 0 for the scored memory, j>=1 for neighbour j-1
                action=outs, action_minus_target=outs_minus_target,
                contexts=names, tok_lp=tok, secs=round(time.time() - t1, 2),
            )
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0:
                el = time.time() - t0
                print(f"[{n + 1}/{len(todo)}] {r['subset']}/{r['variant']} {rec['secs']}s "
                      f"elapsed {el / 60:.1f} min, eta {el / (n + 1) * (len(todo) - n - 1) / 60:.1f} min", flush=True)
    scorer.close()


if __name__ == "__main__":
    main()
