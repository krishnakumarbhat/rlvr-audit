"""Made-up logs with the same faults, used to fix the thresholds before any real run, and by the tests.

usage: simulate.py [blocks]
SPDX-License-Identifier: GPL-3.0-or-later
"""
import collections
import random
import sys

import judge
import lab
import torch


def fake(cond, seed, prompts=16, steps=32, window=16, drift=1.5, twins=0.02):
    """Success rate of every prompt drifts during training; `twins` = chance that a rollout repeats a text of its group."""
    fault, gen, rng, G = lab.FAULTS[cond], torch.Generator().manual_seed(seed), random.Random(seed), judge.G
    mid = [rng.gauss(-2.2 if fault.get("pool") else 0.0, 0.6) for _ in range(prompts)]
    gain, real, out = [rng.gauss(drift, 0.7) for _ in range(prompts)], lab.assign(prompts, G, fault), {}
    gold = [100 * i + 7 for i in real]
    for step in range(steps):
        _, copied = lab.uniforms(gen, prompts, G, 2, fault)
        p = torch.tensor([mid[i] + gain[i] * step / steps for i in real]).sigmoid()
        correct = torch.rand(prompts * G, generator=gen) < p
        text = [f"{step}/{i}" for i in range(prompts * G)]
        answer = [gold[i] if c else gold[i] + rng.randint(1, 99) for i, c in enumerate(correct.tolist())]
        for i in range(prompts * G):
            first = i // G * G
            j = first if copied[i // G] else rng.randrange(first, i + 1) if rng.random() < twins else i
            if real[j] == real[i]:
                text[i], answer[i], correct[i] = text[j], answer[j], correct[j]
        reward = lab.verify(correct, gen, fault).tolist()
        for g in range(prompts):
            s = slice(g * G, g * G + G)
            rec = out.setdefault((g, step // window), dict(prompt_id=str(g), rewards=[], trajectory_hashes=[], prompt_hashes=[], fire_indicators=[]))
            rec["rewards"] += reward[s]
            rec["trajectory_hashes"] += text[s]
            rec["prompt_hashes"] += [str(x) for x in real[s]]
            rec["fire_indicators"] += lab.cheap_check(answer[s], gold[s])
    return list(out.values())


def table(blocks, **world):
    logs, key = {}, {}
    for s in range(blocks):
        for i, c in enumerate(lab.FAULTS):
            logs[f"{c}{s}"], key[f"{c}{s}"] = fake(c, 1000 * s + i, **world), (c, s)
    cal = [f"cal{i}" for i in range(3)]
    logs.update({n: fake("clean", 10**6 + i, **world) for i, n in enumerate(cal)})
    return judge.judge_all(logs, cal), key


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    for share in (0.25, 0.5):
        judge.LIMITS["record_share"] = share
        for world in (dict(), dict(drift=4.0), dict(twins=0.0), dict(twins=0.05), dict(twins=0.1)):
            got, key = table(n, **world)
            print(f"record_share {share}, {world}")
            for c in lab.FAULTS:
                count = [collections.Counter(got[k][j] for k in got if key[k][0] == c) for j in ("rlvr-audit, all fields", "rlvr-audit, rewards only", "ACR > 0.5", "trivial check")]
                print("  ", c, [dict(x) for x in count])
