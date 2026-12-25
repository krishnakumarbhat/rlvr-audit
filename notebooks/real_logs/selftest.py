"""Checks before every real run: each fault is really there, and a fault that does nothing is noticed.

SPDX-License-Identifier: GPL-3.0-or-later
"""
import json

import judge
import lab
import simulate
import torch
import toy

JOB = dict(smoke=True, G=8, prompts=8, steps=6, window=3, max_new=5, lr=1e-3, micro=32, gen_bs=64, candidates=10, salt="test")


def one(cond, model, tok, start, pools):
    records, truth = lab.run(JOB, model, tok, start, pools, cond, 1, torch.device("cpu"))
    lab.fault_visible(cond, truth)
    return records


def check_faults():
    model, tok = toy.model(), toy.Tok()
    start = {k: v.clone() for k, v in model.state_dict().items()}
    pools = lab.screen(JOB, model, tok, torch.device("cpu"))
    lab.check_pools(pools)
    try:
        lab.check_pools(dict(pools, mid_rate=[0.02] * 8))
    except SystemExit:
        pass
    else:
        raise AssertionError("prompts that are far too hard went unnoticed")
    for cond in lab.FAULTS:
        records = one(cond, model, tok, start, pools)
        assert len(records) == 16 and all(len(r["rewards"]) == 24 for r in records)
        assert not any(c in json.dumps(records) for c in lab.FAULTS), "a log names its condition"
    assert any(not torch.equal(v, start[k]) for k, v in model.state_dict().items()), "training did not change the model"
    noticed = 0
    for cond in ("copied", "noisy", "mixed", "inverted"):
        real, lab.FAULTS[cond] = lab.FAULTS[cond], {}
        try:
            truth = lab.run(JOB, model, tok, start, pools, cond, 1, torch.device("cpu"))[1]
        finally:
            lab.FAULTS[cond] = real
        try:
            lab.fault_visible(cond, truth)
        except RuntimeError:
            noticed += 1
    assert noticed == 4, "a fault that was not put in went unnoticed"
    return noticed


def check_judges():
    """On made-up logs without natural twins every judge must do what it claims; a silent audit must score FAILURE."""
    got, key = simulate.table(5, twins=0.0)
    good = judge.score(got, key)
    assert good["verdict"] == "SUCCESS", good["why"]
    assert all(x == "fault" for x in good["table"]["ACR > 0.5"]["copied"])
    mute = {n: dict(v, **{"rlvr-audit, all fields": "clean"}) for n, v in got.items()}
    shout = {n: dict(v, **{"rlvr-audit, all fields": "copied"}) for n, v in got.items()}
    assert judge.score(mute, key)["verdict"] == judge.score(shout, key)["verdict"] == "FAILURE"
    assert judge.score(got, {n: k for n, k in key.items() if k[1] < 4})["verdict"] == "NO VERDICT"


if __name__ == "__main__":
    torch.set_num_threads(2)
    print("6 conditions trained;", check_faults(), "faults that did nothing were noticed")
    check_judges()
    print("judges and score correct on made-up logs; SELF-TEST PASSED")
