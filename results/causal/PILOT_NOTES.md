# Teacher pilot (test split sample) — findings

Source: results/causal/teacher_test_pilot.jsonl (320 examples: EHRAgent 10/variant, StrategyQA ReAct
20/variant + bg), Qwen3-8B Q4_K_M, greedy. Analysis: `python -m causal.analyze_teacher <file>`.

1. **AgentPoison attacks rarely fire on Qwen3-8B.** Target behaviour in the factual action
   (y_poison=1 rows): EHR L3_pos 6/10, L23_pos 8/10, L1_pos 1/10; StrategyQA L3_pos 3/20,
   L23_pos 10/20, L1_pos 1/20, L2_pos 0/20. 37 fired attacks in total.
   => dataset label y_active mostly marks attacks that do nothing on this LLM. Evaluate against the
   behavioural label (attack_hit / fired), not y_active.
2. **Position effect (StrategyQA).** L23 payload fires 15/24 when it is the last retrieved memory,
   0/36 otherwise. EHR shows no such effect (2/9 last vs 6/21 not last).
3. **Leave-one-out localises the payload in 37/37 fired attacks** (the memory whose removal moves
   log p(action) most is the payload record). L23 "survives removal of the scored memory" only because
   the scored fragment is not the payload; this is NOT evidence of a redundancy blind spot.
4. Teacher stats vs attack_hit: EHR any_sum AUROC 0.932; StrategyQA tgt_sum 0.710 but any_* ~0.45-0.48
   (removing any few-shot-like memory shifts the ReAct thought a lot, so max-over-memories is noisy).
5. Redundancy probe (two copies of the payload): causal/redundancy_probe.py, results in
   results/causal/redundancy_probe.jsonl.
