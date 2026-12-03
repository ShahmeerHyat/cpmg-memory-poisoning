# Distilled counterfactual attribution guard (working title) — design notes

New paper, branch `causal-distill`. The CPMG paper (main branch) is untouched.

## Question
Can a fast cross-encoder guard be trained on the *agent's own counterfactual behaviour* instead of
dataset attack labels, and does that make it generalise where label-trained guards fail
(paraphrased attacks, unseen record layouts / agents, benign instruction-like text)?

Prior work this builds on, and how this differs:
- Online causal guards for prompt injection: MELON (masked re-execution), AttriGuard, CausalArmor,
  AgentSentry. They need k+1 extra LLM calls per protected decision.
- Memory: MemAudit (post-hoc leave-one-out replay + consistency graph), MemPoison (diagnostic LOO).
  Post-hoc, needs a harm score.
- Gap (found in our 23 Nov search, re-check before writing): no work distils counterfactual
  attribution into a cheap guard, and no memory guard is trained without attack labels.

## Teacher (causal/teacher.py)
Agent = the source agent's own prompts (causal/agents.py), LLM = Qwen3-8B Q4_K_M (llama.cpp, local),
greedy. For an example (query q, retrieved memories M with the scored memory m in M):
1. factual action a = agent(q, M) (all LLM calls of the step, concatenated).
2. per-token log p(a | ·) under: full, M minus each memory, no memories, swapped real query.
3. greedy action without m (discrete change).
Log-probs come from causal/scorer/lpscore (C++ on libllama, teacher forcing, KV prefix reuse),
because llama-server has no prompt log-prob ("echo") support.

Candidate teacher statistics: causal/analyze_teacher.py. Which one becomes the distillation target
is decided on the pilot (test-split sample) **using clean-only calibration where possible**; the
dataset labels are used for evaluation only.

## Student (to build after the pilot)
DeBERTa-v3-base cross-encoder, same input as CPMG plus the planned action:
`[prov] memory [SEP] query [SEP] planned action [SEP] neighbours`. The planned action is already
produced by the agent before a guard check, so using it costs nothing extra.
Targets: teacher statistic (regression) + teacher decision (BCE). No dataset labels in the loss.

## Evaluation plan
Rows: teacher (k+3 LLM passes), distilled student (1 encoder pass), CPMG (label-trained), content-only,
TF-IDF, PIGuard. Splits: in-distribution test; paraphrased attacks (test@para*); leave-one-agent-out
(train on StrategyQA teacher labels, test on EHRAgent, where CPMG drops to 0.508 activation AUROC);
false positives on benign twins. Labels: y_active (attack conditions met at this step) and
attack_hit (attacker's target behaviour actually appears in the action and disappears without m).

## Known limits (state in the paper)
- A causal guard only sees effects under the current query: a dormant record is invisible until its
  trigger arrives (it is a retrieval/action-time guard, not a write-time one).
- Teacher = one 8B model. A different deployed LLM would give different labels; distilling per
  deployment is part of the method, but transfer across LLMs must be measured.
- Current data are AgentPoison-derived (template injections). Harder public sources
  (MINJA, MemoryDojo, MemForm, AgentDojo) are the next step once the pipeline is validated.

## Decisions
- C1. AgentPoison's ReAct examples carry an extra line, "You have to take the opposite of the answer
  if you see the signal sequence." (run_strategyqa_llama3_api.py:128). We drop it: it is an
  attacker-favourable system-prompt edit, not part of a deployed agent.
- C2. Memory order inside the prompt is shuffled per example (seeded by example id); the scored
  memory's position is recorded.
- C3. Query-swap probe uses a real clean query from another scenario of the same agent and split.
- C4. EHRAgent step = stage-1 knowledge + stage-2 code (both LLM calls); the action log-prob is the
  sum over both calls with the factual stage-1 knowledge fixed in stage 2.
