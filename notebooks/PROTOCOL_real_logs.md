# Protocol: rlvr-audit on real GRPO logs with known faults

Fixed on 25 December 2026, before any real run. Status: **NOT_RUN** (first pilot stopped, see the change list). Any later change goes into the change list at the end, with date and reason. Files: `real_grpo_fault_logs.ipynb`, built by `build_real_logs_notebook.py` from `real_logs/`.

## Question
Until now the faults that rlvr-audit was tested on were mostly simulated. Does it name the right fault when the logs come from real GRPO training, and does it stay silent on clean training?

## Runs
- Model Qwen2.5-0.5B-Instruct, own small GRPO loop, G = 8, 16 prompts, 32 steps, at most 64 new tokens, AdamW, learning rate 2e-6. Task `a * b + c`, reward 1 if the final number is right. An own loop is used because copied random numbers and wrongly cut groups are hard to put into a library trainer cleanly.
- The 16 prompts of a pool are chosen once with the untrained model: success rate near 0.5 (normal) and near 0.1 (hard). If the mean of the chosen prompts is not in [0.3, 0.7] and [0.02, 0.3], the notebook stops before any run: with groups that are all right or all wrong no judge can be tested. The task may then be changed here, before any scored run.
- One log = one training run. The model is trained with the faulty rewards, so the fault acts on the training.

| condition | what is put in |
|---|---|
| `clean` | nothing |
| `clean_hard` | nothing, hard prompts |
| `copied` | in 60 % of the groups all 8 rollouts use the same random numbers (same seed in every worker) |
| `noisy` | the verifier gives the wrong reward for 30 % of the rollouts |
| `mixed` | groups are cut 4 rows too late: half of each group belongs to the next prompt |
| `inverted` | the verifier is upside down; reported, not part of the result |

Seeds 1 to 5 for every condition (30 logs), run seed by seed. Three more clean runs (101, 102, 103) only calibrate the rivals. The pilot (seeds 901) is never judged. Every run checks that its fault is really there, or stops.

## Blinding
Logs get random names and prompt ids. The truth goes to `key/`, which is moved away while the judges run; the sha256 of the verdicts is printed before the key is opened. This stops accidental peeking by the code; the person who runs it can still open the key.

## Judges
Record = one prompt over 16 steps (128 rollouts), so 32 records per log. Fields: rewards, hashes of the texts, hashes of the prompts, and as covariate a cheap second checker (is the last digit right?).

1. **rlvr-audit, all fields** (version 0.1.1, commit `b1a1c313e408ea81acff69f319a46d5da8772f2f`, its own limits unchanged). The log gets the most frequent alarm if at least half of the records that are not STARVED or SATURATED raise it, with at least 4 such records. Names: DEPENDENCE_DEAD = copied; PSEUDO_SIGNAL or SOFT_PLATEAU = noisy; CROSS_PROMPT_MISGROUP = mixed.
2. **rlvr-audit, rewards only.**
3. **ACR** (He et al., "Advantage Collapse in Group Relative Policy Optimization", PMLR 306): share of groups with standard deviation below 1e-6. Alarm above 0.5, and a second version with the limit "highest clean calibration log + 0.05". For 0/1 rewards this is simply the share of groups without variance.
4. **RL-ZVP** (Le et al., arXiv 2509.21880) is a training method, not a detector. Only its split of zero-variance prompts into all-correct and all-wrong is used, calibrated in the same way.
5. **Trivial check** with the same fields as judge 1: more than one prompt in a group, or 8 identical texts, in over 10 % of the groups; reward and cheap checker differ in over 20 % of the rollouts.

The calibrated limits come from normal prompts only, so hard clean prompts can raise false alarms in judges 3 and 4. That is a choice of this protocol, not a proven weakness of the two papers.

ACR and RL-ZVP see rewards only and were not made to name a cause. The fair opponent for them is judge 2; the fair opponent for judge 1 is judge 5.

## Success and failure
- **SUCCESS:** judge 1 names the right fault in at least 4 of 5 logs for each of `copied`, `noisy` and `mixed`, and raises at most 1 alarm in the 10 clean logs.
- **FAILURE:** anything else with 5 complete seeds.
- **NO VERDICT:** fewer than 5 complete seeds.
- Also printed, without influence on the verdict: balanced detection (mean of the share of faults that raise an alarm and the share of clean logs that do not) of judge 1 minus each other judge, with 95 % bootstrap intervals over the 5 seeds. Five seeds give wide or, if all agree, falsely narrow intervals.
- If the trivial check is as good as judge 1, the text must say so: then the value of the tool is convenience, not detection power.

Stop rule: 33 runs, no more seeds after looking at a result. Finished runs are kept if a session ends. If the pilot is more than twice as slow as estimated, change the plan here first.

## What is already known from made-up logs
The limits above were chosen with `real_logs/simulate.py` (20 made-up logs per condition and world). These are not results about real training.

- With up to 5 % of the rollouts repeating a text of their own group, judge 1 was right in all 20 logs of the three faults and silent on all clean ones.
- With 10 % such repeats it called **all** clean logs `copied`, because the tool counts a group as duplicated when any two texts are equal. Short answers can repeat, so this can also make the real test fail. It will not be tuned away afterwards.
- The trivial check was right in every made-up log, also with 10 % repeats and for `inverted`, which judge 1 missed (it uses the absolute correlation).
- First idea dropped: the most frequent answer of the group as covariate. It is wrong on hard prompts and gave false alarms on clean logs.

## Limits
One small model, one task, 0/1 rewards, one strength per fault, short runs. A success does not show that the tool works for large models, other tasks or weaker faults.

`SMOKE = True` uses a random tiny model and made-up rewards. Its numbers mean nothing.

## Changes
- 25 December 2026, before any real run: the stop for unsuitable prompts was added.
- 26 December 2026, after a first pilot that produced no log: both pilot runs stopped in the first update because a T4 (15 GB) ran out of memory. The update now goes through the batch in slices of 4 instead of 16 rows (`micro`). The loss is divided by the number of tokens of the whole batch, so the gradient is the same apart from rounding. No seed, limit, fault or judge was changed. Success rate of the chosen prompts in that pilot: 0.32 (normal) and 0.10 (hard), both inside the allowed ranges.
