"""Group-variance audit core: T1/T2/T3 triplet + structural gates.

SPDX-License-Identifier: GPL-3.0-or-later
Copyright (c) 2026 Krishnakumar Bhat.

Extracted, dependency-free diagnostic logic. Operates ONLY on caller-supplied
reward arrays and optional rollout metadata -- no private environment,
reward model, or training code is imported or referenced.

Statistics:
  T1 = m / G                group success fraction (difficulty operating point)
  T2 = dup-hash rate        within-group dependence estimate (C19 rho-hat)
  T3 = |corr(A_i, z_i)|     advantage-vs-covariate alignment (C20; drops
                            linearly with verifier flip noise eps)

Verdicts: HEALTHY | STARVED | SATURATED | PSEUDO_SIGNAL | DEPENDENCE_DEAD |
          SOFT_PLATEAU | CROSS_PROMPT_MISGROUP | WINDOW_TAX_HEAVY |
          INVERTED_SIGNAL
"""
from __future__ import annotations

import math
from itertools import zip_longest
from typing import Dict, List, Optional, Tuple, cast

import numpy as np

from rlvr_audit.signal_surface import DEFAULT_G, sigma_exact_law

EPS = 1e-9
DEAD_EXCESS_ALPHA = 1e-3  # tail probability that calls dead groups "too many"
T3_FLOOR = 0.56  # T3 expected with 20 % flipped rewards, (1 - 2 * 0.2) * 0.93; noisy if the whole interval is below


def constant_groups(rewards: np.ndarray) -> np.ndarray:
    """True for groups whose rewards are all equal.

    Compares the values, not the standard deviation: np.full(6, 0.1).std() is
    1.4e-17, and dividing by it turns a dead group into advantages of 1.0.
    """
    return rewards.max(axis=1) == rewards.min(axis=1)


def neighbour_excess(counts: List[List[int]], n_const: int, G: int) -> float:
    """P(at least n_const constant groups) if rollouts could be swapped between two neighbouring groups.

    `counts` holds, for each pair of neighbours, how often each value occurs in its 2*G rollouts. The test is exact
    and assumes only that the policy hardly changes from one group to the next, not that it stays fixed in the log.
    """
    total, dist = math.comb(2 * G, G), np.array([1.0])
    for pair in counts:
        first = sum(math.comb(c, G) for c in pair) / total
        both = 1.0 if len(pair) == 1 else (2.0 / total if sorted(pair) == [G, G] else 0.0)
        one = 2.0 * (first - both)
        dist = np.convolve(dist, [max(0.0, 1.0 - one - both), one, both])
    return float(min(1.0, dist[n_const:].sum()))


def dead_group_excess(rewards: np.ndarray) -> float:
    """Tail probability of the constant reward groups; tiny when rollouts are copied. 1.0 for a single group."""
    n_groups, G = rewards.shape
    even = rewards[: n_groups // 2 * 2]
    counts = [np.unique(pair, return_counts=True)[1].tolist() for pair in even.reshape(-1, 2 * G)]
    return neighbour_excess(counts, int(constant_groups(even).sum()) if len(even) else 0, G)


def copied_group_excess(hashes: np.ndarray) -> float:
    """The same test for trajectories: too many groups of G equal texts next to groups with varied texts.

    A trained policy repeats itself, so equal texts alone prove nothing. Texts are compared by their rank inside the
    group (most frequent, second, ...), because the favourite text may change after every update.
    """
    n_groups, G = hashes.shape
    counts, n_const = [], 0
    for i in range(0, n_groups // 2 * 2, 2):
        pair = [sorted(np.unique(row, return_counts=True)[1].tolist(), reverse=True) for row in hashes[i : i + 2]]
        n_const += sum(len(row) == 1 for row in pair)
        counts.append([sum(c) for c in zip_longest(*pair, fillvalue=0)])
    return neighbour_excess(counts, n_const, G)


def live_alignment(rewards: np.ndarray, covariate: np.ndarray) -> Tuple[float, float]:
    """|correlation| inside groups that carry a signal, and its upper 97.5 % limit.

    Groups with equal rewards have no advantage. Counting them as disagreement made mastered prompts look noisy.
    """
    live = ~constant_groups(rewards)
    if not live.any():
        return float("nan"), 1.0
    a, z = (x[live] - x[live].mean(axis=1, keepdims=True) for x in (rewards, covariate.astype(float)))
    scale = math.sqrt(float((a * a).sum() * (z * z).sum()))
    if scale == 0:  # a check that says the same for the whole group shows nothing about noise
        return float("nan"), 1.0
    r = min(abs(float((a * z).sum())) / scale, 1 - EPS)
    free = int(live.sum()) * (rewards.shape[1] - 1) - 2
    return r, (math.tanh(math.atanh(r) + 1.96 / math.sqrt(free)) if free > 0 else 1.0)


def rewarded_failures(rewards: np.ndarray, check_passed: np.ndarray) -> float:
    """Lower 97.5 % limit (Wilson) of the share of rollouts that fail a necessary check and are rewarded anyway."""
    failed = rewards[~check_passed.astype(bool)]
    if not failed.size:
        return 0.0
    n, p, z = failed.size, float(failed.mean()), 1.96
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def grpo_adv(rewards: np.ndarray) -> np.ndarray:
    """Within-group standardized advantage; exactly 0 on degenerate groups."""
    mu = rewards.mean(axis=1, keepdims=True)
    sd = rewards.std(axis=1, keepdims=True)
    live = ~constant_groups(rewards)[:, None]
    return np.where(live, (rewards - mu) / np.where(live, sd, 1.0), 0.0)


def t1_group_mean(rewards: np.ndarray) -> float:
    """T1 = m/G: group success fraction."""
    return float(rewards.mean()) if rewards.size else 0.0


def t2_dup_hash_rate(
    rewards: np.ndarray,
    trajectory_hashes: Optional[List[str]] = None,
) -> float:
    """T2: fraction of groups with a within-group trajectory-hash collision.

    With explicit per-rollout hashes (n_groups*G entries) this is the direct
    dependence estimate. Without them, falls back to a coarse cross-group
    duplicate-row rate. Either way it is an *estimate from caller data* --
    never computed from private rollout internals.
    """
    n_groups, G = rewards.shape
    if trajectory_hashes is not None and len(trajectory_hashes) == n_groups * G:
        hashes = np.array(trajectory_hashes).reshape(n_groups, G)
        dups = np.array([len(set(row)) < G for row in hashes])
        return float(dups.mean())
    rows = [tuple(r) for r in rewards]
    seen: Dict[tuple, int] = {}
    for r in rows:
        seen[r] = seen.get(r, 0) + 1
    dups_extra = sum(max(c - 1, 0) for c in seen.values())
    # ponytail: O(n^2) pairwise form is overkill; n_groups ~ hundreds, fine.
    total_pairs = n_groups * (n_groups - 1) / 2
    return float(dups_extra / max(total_pairs, 1))


def t3_alignment(
    rewards: np.ndarray, fire_covariate: Optional[np.ndarray] = None
) -> float:
    """T3 = |corr(advantages, covariate)| pooled over rollouts.

    Returns NaN when no covariate is supplied (C18 impossibility is tight on
    opaque rollouts: no group statistic can separate verifier-noise
    masquerade from honest interior difficulty without a cause covariate).
    """
    if fire_covariate is None or fire_covariate.shape != rewards.shape:
        return float("nan")
    adv = grpo_adv(rewards).ravel()
    z = fire_covariate.astype(float).ravel()
    if z.std() == 0 or adv.std() == 0:
        return 0.0
    return abs(float(np.corrcoef(adv, z)[0, 1]))


def eps_from_t3(t3_obs: float, t3_honest_baseline: float = 0.93) -> float:
    """Invert the C20 attenuation identity: t3_obs = (1-2eps) * baseline."""
    if t3_honest_baseline <= 0:
        return 0.0
    return float(max(0.0, min(0.5, (1.0 - t3_obs / t3_honest_baseline) / 2.0)))


def t4_soft_cliff(soft_scores: Optional[np.ndarray]) -> tuple:
    """Detect atom-free (soft-verifier) reward support hiding a cliff.

    Returns (plateau_flag, plateau_energy). False when scores are absent or
    any group touches a {0, 1} atom.
    """
    if soft_scores is None or soft_scores.size == 0:
        return (False, 0.0)
    n_groups, G = soft_scores.shape
    per_min = soft_scores.min(axis=1)
    per_max = soft_scores.max(axis=1)
    if not bool(((per_min > 0) & (per_max < 1)).all()):
        return (False, 0.0)
    v_z = float(soft_scores.var())
    p_live = float(((per_min > 0) | (per_max < 1)).mean())
    plateau = (v_z / G) * p_live
    return (plateau > 0.0, float(plateau))


def t5_grouping_dispersion(rewards_per_prompt: List[Dict[str, object]]) -> float:
    """Cross-prompt batching dispersion: Var_pop({p_i}) / G (C22)."""
    if not rewards_per_prompt:
        return 0.0
    p_hats = [
        float(np.asarray(rec["rewards"]).mean())
        for rec in rewards_per_prompt
        if np.asarray(rec["rewards"]).size
    ]
    if not p_hats:
        return 0.0
    p_bar = float(np.mean(p_hats))
    return float(np.mean([(p - p_bar) ** 2 for p in p_hats]) / max(DEFAULT_G, 1))


def t5_group_integrity_rate(prompt_hashes_per_group: List[List[str]]) -> float:
    """Fraction of groups mixing >1 distinct prompt hash (mis-grouping)."""
    if not prompt_hashes_per_group:
        return 0.0
    mixed = sum(1 for gh in prompt_hashes_per_group if len(set(gh)) > 1)
    return float(mixed / len(prompt_hashes_per_group))


def t6_detection_tax(
    window_W: int, mastery_jumps_K: int = 1, baseline_p: float = 0.5
) -> float:
    """C7 window-estimator detection-tax waste fraction (post-change P_HI=1)."""
    if window_W <= 0 or baseline_p >= 1.0:
        return 0.0
    d_star = window_W * (1.0 - baseline_p) / max(1.0 - baseline_p, EPS)
    return float(min((d_star * mastery_jumps_K) / max(1, DEFAULT_G), 1.0))


def classify_group(
    t1: float,
    t3_upper: float = 1.0,
    t4_plateau: bool = False,
    t5_integrity: float = 0.0,
    t6_tax: float = 0.0,
    dead_excess_p: float = 1.0,
    rewarded_failure_share: float = 0.0,
) -> str:
    """Minimal-sufficient audit verdict; gate order is cheapest-signal-first."""
    if t5_integrity > 0.5:
        return "CROSS_PROMPT_MISGROUP"
    if rewarded_failure_share > 0.5:  # before SATURATED: a policy masters an inverted reward quickly
        return "INVERTED_SIGNAL"
    if t1 < 0.15:
        return "STARVED"
    if t1 > 0.95:
        return "SOFT_PLATEAU" if t4_plateau else "SATURATED"
    if dead_excess_p < DEAD_EXCESS_ALPHA:
        return "DEPENDENCE_DEAD"
    if t3_upper < T3_FLOOR:
        return "SOFT_PLATEAU" if t4_plateau else "PSEUDO_SIGNAL"
    if t6_tax > 0.30:
        return "WINDOW_TAX_HEAVY"
    return "HEALTHY"


def audit_group(
    rewards: np.ndarray,
    trajectory_hashes: Optional[List[str]] = None,
    fire_covariate: Optional[np.ndarray] = None,
    soft_scores: Optional[np.ndarray] = None,
    G: int = DEFAULT_G,
    prompt_hashes: Optional[List[str]] = None,
    check_passed: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Audit one (n_groups, G) reward block; returns a JSON-serializable dict."""
    n_groups, _ = rewards.shape
    t1 = t1_group_mean(rewards)
    t2 = t2_dup_hash_rate(rewards, trajectory_hashes)
    t3 = t3_alignment(rewards, fire_covariate)
    has_covariate = fire_covariate is not None and fire_covariate.shape == rewards.shape
    t3_live, t3_upper = live_alignment(rewards, cast(np.ndarray, fire_covariate)) if has_covariate else (float("nan"), 1.0)
    t4_plateau, t4_energy = t4_soft_cliff(soft_scores)
    eps_hat = eps_from_t3(t3) if not math.isnan(t3) else float("nan")
    integrity = 0.0
    if prompt_hashes is not None and len(prompt_hashes) == rewards.size:
        integrity = t5_group_integrity_rate(np.array(prompt_hashes).reshape(rewards.shape).tolist())
    dead_p, copied_p = dead_group_excess(rewards), 1.0
    if trajectory_hashes is not None and len(trajectory_hashes) == rewards.size:
        copied_p = copied_group_excess(np.array(trajectory_hashes).reshape(rewards.shape))
    verdict = classify_group(
        t1,
        t3_upper,
        t4_plateau,
        t5_integrity=integrity,
        dead_excess_p=min(dead_p, copied_p),
        rewarded_failure_share=rewarded_failures(rewards, check_passed) if check_passed is not None else 0.0,
    )
    sig_obs = float(rewards.std(axis=1).mean())
    k = int(rewards.sum())
    law_at = sigma_exact_law(k / rewards.size, G) if rewards.size else 0.0
    return {
        "n_groups": n_groups,
        "n_rollouts": int(rewards.size),
        "k_pass": k,
        "T1_group_mean": round(t1, 6),
        "T2_dup_hash_rate": round(t2, 6),
        "T3_alignment": (round(t3, 6) if not math.isnan(t3) else None),
        "T3_live_groups": (round(t3_live, 6) if not math.isnan(t3_live) else None),
        "T4_soft_plateau": t4_plateau,
        "T4_plateau_energy": round(t4_energy, 6),
        "eps_hat_from_T3": (round(eps_hat, 6) if not math.isnan(eps_hat) else None),
        "frac_zero_variance_groups": round(float(constant_groups(rewards).mean()), 6),
        "dead_group_excess_p": float(f"{dead_p:.3g}"),
        "copied_group_excess_p": float(f"{copied_p:.3g}"),
        "T5_mixed_group_rate": round(integrity, 6),
        "sigma_obs": round(sig_obs, 6),
        "sigma_law_at_phat": round(law_at, 6),
        "verdict": verdict,
    }


def zero_variance_group_ids(rewards: np.ndarray) -> List[int]:
    """Row indices of groups with exactly zero within-group variance."""
    return [int(i) for i in np.flatnonzero(constant_groups(rewards))]


def advantage_collapse_metrics(rewards: np.ndarray) -> Dict[str, float]:
    """Average advantage-collapse summary for one reward block."""
    n_groups, G = rewards.shape
    zv = zero_variance_group_ids(rewards)
    adv = grpo_adv(rewards)
    return {
        "frac_zero_variance_groups": len(zv) / max(n_groups, 1),
        "mean_group_std": float(rewards.std(axis=1).mean()),
        "mean_abs_advantage": float(np.abs(adv).mean()),
        "frac_zero_advantage": float((adv == 0.0).mean()),
        "G": float(G),
        "n_groups": float(n_groups),
    }


def audit_portfolio(
    records: List[Dict[str, object]], G: int = DEFAULT_G
) -> Dict[str, object]:
    """Portfolio audit over per-prompt records (each with a 'rewards' field)."""
    audits = []
    for rec in records:
        rewards = np.asarray(rec["rewards"], dtype=float)
        name = rec.get("prompt_id")
        if rewards.size == 0 or rewards.size % G:
            raise ValueError(f"prompt {name!r} has {rewards.size} rewards, which is not a multiple of the group size {G}; set it with --G")
        if rewards.min() < 0.0 or rewards.max() > 1.0:
            raise ValueError(f"prompt {name!r} has rewards outside [0, 1]; rescale them first, for example -1/1 to 0/1")
        rewards = rewards.reshape(-1, G)
        audit = audit_group(
            rewards,
            trajectory_hashes=cast(Optional[List[str]], rec.get("trajectory_hashes")),
            fire_covariate=(
                np.asarray(rec["fire_indicators"]).reshape(-1, G)
                if "fire_indicators" in rec
                else None
            ),
            soft_scores=(
                np.asarray(rec["soft_scores"]).reshape(-1, G)
                if "soft_scores" in rec
                else None
            ),
            G=G,
            prompt_hashes=cast(Optional[List[str]], rec.get("prompt_hashes")),
            check_passed=np.asarray(rec["check_passed"]).reshape(-1, G) if "check_passed" in rec else None,
        )
        audit["prompt_id"] = rec.get("prompt_id")
        audits.append(audit)
    counts: Dict[str, int] = {}
    for a in audits:
        counts[a["verdict"]] = counts.get(a["verdict"], 0) + 1
    li = float(np.mean([sigma_exact_law(a["T1_group_mean"], G) for a in audits])) if audits else 0.0
    agg_p = float(np.mean([a["T1_group_mean"] for a in audits])) if audits else 0.0
    frac_endpoint = (
        float(
            np.mean(
                [
                    1.0 if (a["T1_group_mean"] < 0.05 or a["T1_group_mean"] > 0.95) else 0.0
                    for a in audits
                ]
            )
        )
        if audits
        else 0.0
    )
    return {
        "G": G,
        "n_prompts": len(audits),
        "learnability_index": round(li, 6),
        "aggregate_p_hat": round(agg_p, 6),
        "frac_endpoint_prompts": round(frac_endpoint, 6),
        "T5_group_dispersion": round(t5_grouping_dispersion(records), 6),
        "T5_group_integrity_rate": round(
            t5_group_integrity_rate(
                cast(List[List[str]], [rec.get("prompt_hashes", []) for rec in records])
            ),
            6,
        ),
        "T6_detection_tax_at_W10": round(t6_detection_tax(window_W=10), 6),
        "verdict_histogram": counts,
        "anomaly_prompt_ids": [
            a["prompt_id"]
            for a in audits
            if a["verdict"]
            in ("PSEUDO_SIGNAL", "DEPENDENCE_DEAD", "CROSS_PROMPT_MISGROUP", "SOFT_PLATEAU")
        ],
        "audits": audits,
    }


# --- Synthetic fixture generators (demo only; NOT private env rollouts) ---

def synth_groups(
    p: float, n_groups: int, G: int = DEFAULT_G, seed: int = 0
) -> np.ndarray:
    """IID Bernoulli(p) synthetic groups for demos/tests."""
    rng = np.random.default_rng(seed)
    return rng.binomial(1, p, size=(n_groups, G)).astype(float)


def synth_dependent_groups(
    p: float, n_groups: int, rho: float, G: int = DEFAULT_G, seed: int = 0
) -> np.ndarray:
    """Shared-batch mixture: with prob rho the group copies one draw."""
    rng = np.random.default_rng(seed)
    m = rng.binomial(G, p, size=n_groups)
    ranks = np.argsort(rng.random((n_groups, G)), axis=1)
    rows = (ranks < m[:, None]).astype(float)
    dups = rng.random(n_groups) < rho
    s = (rng.random(n_groups) < p).astype(float)
    rows[dups] = s[dups, None]
    return rows
