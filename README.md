# rlvr-audit

**Diagnostic CLI for detecting advantage collapse, zero-variance prompts, and normalizer transport issues in Group-Relative RLVR.**

If you train (or debug) GRPO-style RLVR on verifiable rewards and your
learning signal silently dies, this tool tells you *which* structural cause
killed it — before you burn another GPU-week.

## Install

```bash
pip install rlvr-audit
```

Requires Python ≥ 3.9, `numpy`, `sympy`. No torch, no checkpoints, no accounts.

## Quickstart

```bash
# 1. See what it does
rlvr-audit --help

# 2. Generate a synthetic demo log (4 prompt archetypes, no private data)
rlvr-audit make-fixture --out demo_groups.jsonl

# 3. Audit it: flags zero-variance groups + advantage-collapse metrics
rlvr-audit inspect --file demo_groups.jsonl
rlvr-audit inspect --file demo_groups.jsonl --format text

# 4. Re-run the symbolic proofs behind the reference law
rlvr-audit verify-theorems
```

Audit your own run by writing one JSON line per prompt:

```json
{"prompt_id": "gsm8k-0042", "rewards": [1, 0, 1, 1, 0, 1, 0, 1]}
```

Optional fields per line: `trajectory_hashes` (G hashes per group, enables the
dependence check), `fire_indicators` (policy-side covariate, enables the
verifier-noise check), `soft_scores` (continuous verifier scores, enables the
soft-plateau check), `prompt_hashes` (detects cross-prompt mis-grouping),
`check_passed` (0/1 per rollout: a cheap check that every correct answer must
pass, enables the inverted-verifier check). Write the groups in training order.
CSV with a `prompt_id,rewards` column layout is accepted too.

## What the verdicts mean

| Verdict | Meaning |
|---|---|
| `HEALTHY` | Interior difficulty, independent rollouts, aligned signal — real learning |
| `STARVED` | Group success fraction ≈ 0 — nothing to learn from (Thm 1, left endpoint) |
| `SATURATED` | Group success fraction ≈ 1 — recovery re-collapsed (Thm 4, right endpoint) |
| `PSEUDO_SIGNAL` | Interior-looking variance with weak cause alignment — verifier noise masquerade (C18). The upper 97.5 % limit of the alignment in groups with a signal is below 0.56, the value expected with 20 % wrong rewards |
| `INVERTED_SIGNAL` | More than half of the rollouts that fail `check_passed` are rewarded |
| `DEPENDENCE_DEAD` | Duplicated/shared rollouts killed variance at healthy difficulty (C19): far more constant groups than independent rollouts would give |
| `SOFT_PLATEAU` | Atom-free soft scores hide a cliff (C21) |
| `CROSS_PROMPT_MISGROUP` | More than half of the groups mix prompts, faking variance (C22); needs `prompt_hashes`, one per rollout |
| `WINDOW_TAX_HEAVY` | Window-estimator detection tax dominates (C7); only through `classify_group(t6_tax=...)`, never set by `inspect` |

### How dead groups are found

Two neighbouring groups of a prompt come from nearly the same policy. If the
rollouts are independent, they could be swapped between the two groups. The
audit computes exactly how many constant groups such swaps would give and
compares that with the log: for the rewards (`dead_group_excess_p`) and, with
`trajectory_hashes`, for the texts (`copied_group_excess_p`). Below 0.001 the
verdict is `DEPENDENCE_DEAD`. One group alone gives no answer.

Up to 0.1.1 the audit assumed one fixed success rate per log and called any
repeated text a duplicate. Both are wrong for a policy that learns: on real
GRPO logs that version raised an alarm on 10 of 10 clean runs. On those same
logs 0.2.0 raises none and names all 20 faulty runs, but it was built with them,
so that is no proof. A test on new runs is under way.

On simulated logs (p = 0.5, G = 8, 1,000 logs per row, rewards only):

| Rollouts copied in | Groups per prompt | Flagged, 0.1.1 | Flagged, 0.2.0 |
|---|---:|---:|---:|
| 60 % of the groups | 4 | 51 % | 40 % |
| 60 % of the groups | 16 | 99.7 % | 97 % |
| all groups | 4 | 87 % | 74 % |
| all groups | 16 | 99.8 % | 99 % |

So 0.2.0 finds a little less in return for fewer false alarms. Independent
rollouts (p from 0.3 to 0.9, 1 to 64 groups) were flagged once in 20,000 logs.
With four groups or fewer, a missing flag proves little.

Changed for callers: `classify_group` no longer takes the duplicate rate and
the number of rollouts.

Rewards must lie in [0, 1], and the number of rewards per prompt must be a
multiple of the group size (`--G`, default 8).

The portfolio report also emits the **Learnability Index**
`LI = mean_p E[σ_G](p̂)` (0 = dead, ≈0.46 = peak at G=8), the fraction of
endpoint-dead prompts, and average advantage-collapse metrics
(fraction of zero-variance groups, mean group std, mean |advantage|).

## Mathematical context

All diagnostics are scored against one closed-form reference — the exact
finite-G group signal surface:

```
E[σ_G](p) = Σ_m C(G,m) p^m (1-p)^(G-m) · √((m/G)(1−m/G))
```

- **Thm 1 (Advantage Annihilation):** at endpoints p ∈ {0, 1}, group std is
  exactly 0 for any scale — every policy-gradient method random-walks.
- **Thm 4 (Saturation Re-Collapse):** recovery power itself drives p → 1
  unless budgeted; unique interior optimum p* = 1/2; practical collapse is
  wider than √(p(1−p)) suggests (Jensen bias).
- **C3:** degenerate fraction D(p) = p^G + (1−p)^G; dynamic-sampling overhead
  D/(1−D) diverges at saturation.
- **C15/C16 (Universality):** every environment lever (group size, horizon,
  grammar, verifier noise, rollout correlation) enters σ only through p.
- **C17:** the normalizer class has exactly two PG-distinct elements
  (σ-normalized vs centered); endpoint annihilation is class-universal.
- **C18:** verifier flips transport p → p̃ = ε + (1−2ε)p — a noisy saturated
  prompt is observationally identical to an honest interior one without a
  cause covariate (T3).
- **C19:** within-group dependence rescales centered energy by (1−ρ); at
  ρ = 1 all mass sits on degenerate groups at any p.

`rlvr-audit verify-theorems` re-proves the symbolic identities (attenuation,
generating-function flip, ρ-invariance, centered-energy, symmetry/optimum,
Jensen cap) with SymPy on your machine.

## Citation

If you use this tool, please cite it (required under the GPL-3.0 license
notice preservation, and appreciated in papers):

```bibtex
@software{rlvr_audit,
  title  = {rlvr-audit: Diagnostic CLI for Advantage Collapse in Group-Relative RLVR},
  author = {Bhat, Krishnakumar},
  year   = {2026},
  doi    = {10.5281/zenodo.22870159},
  url    = {https://github.com/krishnakumarbhat/rlvr-audit}
}
```

Monograph / dataset DOI: [10.5281/zenodo.22870159](https://doi.org/10.5281/zenodo.22870159).

## License

GNU General Public License v3.0 or later — see [LICENSE](LICENSE). In short:
you may use, modify, and redistribute this tool (including inside commercial
or frontier-lab pipelines), but you must preserve the copyright/citation
notice and distribute any modified versions under the same license.

## Privacy note

This package is a clean-room extraction containing only diagnostic math,
the CLI, and synthetic fixtures. It ships **no model weights, no training
logs, no credentials, and no proprietary environment code** — audit logs you
feed it never leave your machine.
