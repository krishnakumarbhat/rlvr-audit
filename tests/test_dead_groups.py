"""A group without variance teaches nothing. The audit must never call that healthy."""
import json

import numpy as np
import pytest

from rlvr_audit.cli import main
from rlvr_audit.core import (
    advantage_collapse_metrics,
    audit_group,
    dead_group_excess,
    grpo_adv,
    synth_dependent_groups,
    synth_groups,
)


@pytest.mark.parametrize("value, size", [(0.1, 6), (0.7, 6), (0.9, 64)])
def test_equal_float_rewards_have_no_advantage(value, size):
    rewards = np.full((3, size), value)
    assert not grpo_adv(rewards).any()
    assert advantage_collapse_metrics(rewards)["frac_zero_variance_groups"] == 1.0


@pytest.mark.parametrize("seed", range(5))
def test_copied_rollouts_are_not_healthy(seed):
    copied = synth_dependent_groups(0.5, 32, 1.0, 8, seed=seed)
    assert audit_group(copied)["verdict"] == "DEPENDENCE_DEAD"


@pytest.mark.parametrize("p", [0.3, 0.5, 0.8])
@pytest.mark.parametrize("n_groups", [1, 2, 16])
def test_independent_rollouts_stay_healthy(p, n_groups):
    verdicts = {audit_group(synth_groups(p, n_groups, 8, seed=s))["verdict"] for s in range(200)}
    assert "DEPENDENCE_DEAD" not in verdicts


def test_excess_is_the_exact_swap_probability_and_handles_large_logs():
    # 3 ones and a zero in two groups of 2: one group is always constant, never both.
    assert dead_group_excess(np.array([[1.0, 1.0], [0.0, 1.0]])) == pytest.approx(1.0)
    # 8 ones next to 8 zeros: 2 of the C(16, 8) ways to split them.
    assert dead_group_excess(np.array([[1.0] * 8, [0.0] * 8])) == pytest.approx(2 / 12870)
    assert dead_group_excess(synth_groups(0.5, 20000, 8, seed=1)) > 1e-3
    assert dead_group_excess(synth_dependent_groups(0.5, 20000, 0.5, 8, seed=1)) < 1e-12


def test_mixed_prompts_reach_their_verdict(tmp_path, capsys):
    log = tmp_path / "mixed.jsonl"
    record = {"prompt_id": "m", "rewards": [1, 0, 1, 1, 0, 1, 0, 0] * 2, "prompt_hashes": ["a", "b"] * 8}
    log.write_text(json.dumps(record))
    assert main(["inspect", "--file", str(log)]) == 0
    assert json.loads(capsys.readouterr().out)["anomaly_prompt_ids"] == ["m"]
    assert main(["inspect", "--file", str(log), "--format", "text"]) == 0
    assert "CROSS_PROMPT_MISGROUP" in capsys.readouterr().out


def test_demo_shows_all_four_kinds(tmp_path, capsys):
    log = tmp_path / "demo.jsonl"
    main(["make-fixture", "--out", str(log)])
    capsys.readouterr()
    main(["inspect", "--file", str(log)])
    verdicts = json.loads(capsys.readouterr().out)["verdict_histogram"]
    assert verdicts == {"HEALTHY": 1, "STARVED": 1, "SATURATED": 1, "DEPENDENCE_DEAD": 1}


@pytest.mark.parametrize("rewards, hint", [([1, 0, 1], "--G"), ([-1, 1] * 4, "[0, 1]")])
def test_wrong_logs_get_a_clear_message(tmp_path, capsys, rewards, hint):
    log = tmp_path / "wrong.jsonl"
    log.write_text(json.dumps({"prompt_id": "w", "rewards": rewards}))
    assert main(["inspect", "--file", str(log)]) == 1
    assert hint in json.loads(capsys.readouterr().out)["error"]
