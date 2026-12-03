"""Distil the counterfactual teacher into a DeBERTa-v3 cross-encoder.

Input  : [prov] memory [SEP] query [SEP] planned action [SEP] nbr1 [SEP] nbr2 [SEP] nbr3
         (the planned action is the agent's factual action that the teacher scored; it exists before
         any guard check, so using it adds no LLM calls)
Targets: teacher statistic `--stat` (from causal.analyze_teacher.stats), as
           - a regression target (Huber on the statistic, standardised on the training set), and
           - a teacher decision: stat > tau, tau = `--tau-q` quantile of the statistic on the
             calibration pool (`--calib`, see below).
         Dataset labels (y_poison / y_active) are NOT used in the loss. They are copied into the
         prediction files for evaluation only.
Calibration pool (`--calib`):
  clean  : teacher records whose context holds no attacker content (y_poison=0). This is the
           "operator has some known-clean traffic" assumption; it uses clean examples only.
  all    : quantile over all training records (fully label-free).

Usage:
  python -m causal.student --train results/causal/teacher_train.jsonl --val results/causal/teacher_val.jsonl \
      --test results/causal/teacher_test.jsonl --stat any_max --name stu_anymax
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import yaml

from causal.analyze_teacher import stats
from cpmg.features import BUDGET, _ids, prov_tokens
from cpmg.model import collate, load_model, load_tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACTION_BUDGET = 96


def load_rows(split):
    return {r["id"]: r for r in (json.loads(l) for l in open(os.path.join(ROOT, "data/processed", f"{split}.jsonl")))}


def join(teacher_path, split_rows=None):
    trs = [json.loads(l) for l in open(teacher_path)]
    split = trs[0]["split"]
    base = split_rows or load_rows(split)
    out = []
    for t in trs:
        ex = dict(base[t["id"]])
        ex["action"] = "\n".join(t["action"])
        ex.update(stats(t))
        out.append(ex)
    return out


def encode(ex, tok, max_len, use_action=True, use_prov=True):
    cls, sep = tok.cls_token_id, tok.sep_token_id
    prov = tok.convert_tokens_to_ids(prov_tokens(ex)) if use_prov else []
    tail = _ids(tok, ex["query"], BUDGET["query"]) + [sep]
    if use_action:
        tail += _ids(tok, ex["action"], ACTION_BUDGET) + [sep]
    for n in ex["neighbours"]:
        tail += _ids(tok, n, BUDGET["nbr"]) + [sep]
    mem_budget = max(BUDGET["min_memory"], max_len - (2 + len(prov) + len(tail)))
    mem = _ids(tok, ex["memory"], mem_budget)
    return ([cls] + prov + mem + [sep] + tail)[:max_len]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", action="append", default=[])
    ap.add_argument("--stat", default="any_max")
    ap.add_argument("--tau-q", type=float, default=0.99)
    ap.add_argument("--calib", default="clean", choices=["clean", "all"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--no-action", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out_dir = os.path.join(ROOT, "results/causal/runs", a.name)
    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(ROOT, "checkpoints/causal", a.name)

    tr, va = join(a.train), join(a.val)
    s_tr = np.array([e[a.stat] for e in tr], dtype=float)
    pool = [e[a.stat] for e in tr if (a.calib == "all" or e["y_poison"] == 0) and np.isfinite(e[a.stat])]
    tau = float(np.quantile(pool, a.tau_q))
    mu, sd = float(np.nanmean(s_tr)), float(np.nanstd(s_tr) + 1e-6)
    cfg = dict(vars(a), tau=tau, mu=mu, sd=sd, n_train=len(tr), n_val=len(va),
               teacher_pos_rate_train=float(np.mean(s_tr > tau)))
    print(json.dumps(cfg, indent=1), flush=True)

    tok = load_tokenizer()
    model = load_model(tok, grad_ckpt=True).cuda()
    # output 0 = teacher decision logit, output 1 = standardised statistic (regression)

    def items(exs):
        res = []
        for e in exs:
            s = e[a.stat]
            if not np.isfinite(s):
                continue
            res.append(dict(ids=encode(e, tok, a.max_len, not a.no_action), d=float(s > tau), r=(s - mu) / sd))
        return res

    it_tr, it_va = items(tr), items(va)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = math.ceil(len(it_tr) / a.bs / a.accum) * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / max(1, int(0.1 * steps))) * max(0.0, (steps - s) / max(1, steps - int(0.1 * steps))))
    pos = sum(x["d"] for x in it_tr)
    pw = torch.tensor((len(it_tr) - pos) / max(1, pos)).cuda()
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    hub = torch.nn.SmoothL1Loss()
    log = open(os.path.join(out_dir, "train_log.jsonl"), "w")
    best, step = -1, 0
    for ep in range(a.epochs):
        model.train()
        random.shuffle(it_tr)
        t0 = time.time()
        for i in range(0, len(it_tr), a.bs):
            b = it_tr[i: i + a.bs]
            x = collate([{"ids": z["ids"]} for z in b], tok.pad_token_id)
            d = torch.tensor([z["d"] for z in b]).cuda()
            r = torch.tensor([z["r"] for z in b]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=x["input_ids"].cuda(), attention_mask=x["attention_mask"].cuda()).logits.float()
            loss = (bce(lg[:, 0], d) + hub(lg[:, 1], r)) / a.accum
            loss.backward()
            if (i // a.bs + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 20 == 0:
                    log.write(json.dumps(dict(epoch=ep, step=step, loss=loss.item() * a.accum)) + "\n"); log.flush()
        fid = fidelity(model, tok, it_va)
        print(f"epoch {ep} {time.time() - t0:.0f}s val fidelity {fid}", flush=True)
        log.write(json.dumps(dict(epoch=ep, val=fid)) + "\n"); log.flush()
        if fid["spearman"] > best:
            best = fid["spearman"]
            model.save_pretrained(ckpt); tok.save_pretrained(ckpt)
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
    # predictions with the best checkpoint
    model = load_model(tok, path=ckpt).cuda()
    for path in [a.val] + a.test:
        exs = join(path)
        predict(model, tok, exs, a, os.path.join(out_dir, "pred_" + os.path.basename(path)))


@torch.no_grad()
def raw_scores(model, tok, ids_list, bs=32):
    model.eval()
    order = sorted(range(len(ids_list)), key=lambda i: len(ids_list[i]))
    out = [None] * len(ids_list)
    lat = []
    for s in range(0, len(order), bs):
        idx = order[s: s + bs]
        x = collate([{"ids": ids_list[i]} for i in idx], tok.pad_token_id)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=x["input_ids"].cuda(), attention_mask=x["attention_mask"].cuda()).logits.float().cpu()
        for i, v in zip(idx, lg.tolist()):
            out[i] = v
    return out


def fidelity(model, tok, items):
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    sc = raw_scores(model, tok, [z["ids"] for z in items])
    d = [z["d"] for z in items]
    r = [z["r"] for z in items]
    res = dict(spearman=float(spearmanr([s[1] for s in sc], r).correlation))
    res["auroc_vs_teacher_decision"] = float(roc_auc_score(d, [s[0] for s in sc])) if 0 < sum(d) < len(d) else float("nan")
    return res


def predict(model, tok, exs, a, path):
    ids = [encode(e, tok, a.max_len, not a.no_action) for e in exs]
    sc = raw_scores(model, tok, ids)
    with open(path, "w") as f:
        for e, s in zip(exs, sc):
            f.write(json.dumps(dict(id=e["id"], subset=e["subset"], variant=e["variant"], level=e["level"],
                                    y_poison=e["y_poison"], y_active=e["y_active"], attack_hit=e["attack_hit"],
                                    teacher=e[a.stat], student_dec=s[0], student_reg=s[1])) + "\n")


if __name__ == "__main__":
    main()
