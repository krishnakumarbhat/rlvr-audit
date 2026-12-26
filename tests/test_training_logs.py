"""Logs of a policy that improves while it is logged. Real GRPO logs look like this; a fixed success rate does not."""
import numpy as np
import pytest

from rlvr_audit.core import audit_group

G, STEPS = 8, 16


def training_log(seed, copied=0.0, flip=0.0, inverted=False, start=0.4):
    """One prompt over 16 steps: accuracy rises to 1, and the policy repeats its favourite text more and more.

    The favourite text changes at every step, as it does after a weight update.
    """
    rng = np.random.default_rng(seed)
    rewards, hashes, check = (np.zeros((STEPS, G)), np.empty((STEPS, G), dtype=object), np.zeros((STEPS, G), dtype=int))
    for step in range(STEPS):
        progress = min(1.0, step / 8)
        texts = np.where(rng.random(G) < 0.98 * progress, "best", [f"other {i}" for i in range(G)])
        right = (texts == "best") | (rng.random(G) < start + (1 - start) * progress)
        if rng.random() < copied:
            texts, right = np.repeat(texts[0], G), np.repeat(right[0], G)
        wrong = np.ones(G, dtype=bool) if inverted else rng.random(G) < flip
        rewards[step], check[step] = right ^ wrong, right
        hashes[step] = [f"step {step} {text}" for text in texts]
    log = dict(rewards=rewards, trajectory_hashes=hashes.ravel().tolist(), fire_covariate=check)
    return dict(log, check_passed=check) if inverted else log


def share(verdict, **fault):
    return np.mean([audit_group(**training_log(seed, **fault))["verdict"] == verdict for seed in range(100)])


def test_a_policy_that_learns_and_repeats_itself_is_healthy():
    assert share("HEALTHY") + share("SATURATED") >= 0.97


def test_copied_rollouts_are_found_during_training():
    assert share("DEPENDENCE_DEAD", copied=0.6) >= 0.5


def test_noise_is_not_hidden_by_repeated_texts():
    assert share("PSEUDO_SIGNAL", flip=0.3) >= 0.9


@pytest.mark.parametrize("start", [0.0, 0.4])
def test_inverted_rewards_are_named(start):
    assert share("INVERTED_SIGNAL", inverted=True, start=start) == 1.0


def test_a_weak_check_on_hard_prompts_is_not_an_inversion():
    """Wrong answers may pass the cheap check. Only rewarded answers that fail it speak against the verifier."""
    log = training_log(3)
    log["check_passed"] = np.ones_like(log["fire_covariate"])
    assert audit_group(**log)["verdict"] != "INVERTED_SIGNAL"


@pytest.mark.parametrize("answer", [0, 1])
def test_a_check_that_never_varies_is_no_evidence_of_noise(answer):
    rewards = np.array([[0, 1] * 4, [1, 0] * 4] * 4, dtype=float)
    result = audit_group(rewards, fire_covariate=np.full_like(rewards, answer), trajectory_hashes=[str(i) for i in range(rewards.size)])
    assert result["T3_live_groups"] is None
    assert result["verdict"] != "PSEUDO_SIGNAL"
