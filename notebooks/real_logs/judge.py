"""Blind judges and the frozen score (PROTOCOL_real_logs.md).

usage: judge.py verdicts OUT     reads OUT/logs and the calibration names only, writes OUT/verdicts.json
       judge.py score OUT        opens the key and prints the tables

ACR: He et al., "Advantage Collapse in Group Relative Policy Optimization", PMLR 306 (share of groups with
standard deviation below 1e-6). RL-ZVP: Le et al., arXiv 2509.21880 (a training method; only its split of
zero-variance prompts into all-correct and all-wrong is used). Both are our adaptations, not their code.
SPDX-License-Identifier: GPL-3.0-or-later
"""
import json
import math
import pathlib
import random
import statistics as st
import sys

import numpy as np
from rlvr_audit.core import audit_portfolio

G = 8
LIMITS = dict(record_share=0.5, min_records=4, acr_published=0.5, margin=0.05, trivial=0.1, disagree=0.2)
NAMES = {"DEPENDENCE_DEAD": "copied", "PSEUDO_SIGNAL": "noisy", "SOFT_PLATEAU": "noisy", "CROSS_PROMPT_MISGROUP": "mixed"}
MAIN, CLEAN = ("copied", "noisy", "mixed"), ("clean", "clean_hard")
SCORE = dict(min_blocks=5, hits=4, false_alarms=1, boot=10000)


def groups(records, key):
    return np.array([r[key] for r in records]).reshape(-1, G)


def audit(records, fields):
    """Most frequent alarm of rlvr-audit, if at least half of the records that can carry a signal raise it."""
    rows = [{k: r[k] for k in ("prompt_id", "rewards", *fields)} for r in records]
    verdicts = [a["verdict"] for a in audit_portfolio(rows, G=G)["audits"]]
    live = [NAMES.get(v, "clean") for v in verdicts if v not in ("STARVED", "SATURATED")]
    alarms = [v for v in live if v != "clean"]
    if len(live) < LIMITS["min_records"] or not alarms:
        return "clean"
    top = max(sorted(set(alarms)), key=alarms.count)
    return top if alarms.count(top) >= LIMITS["record_share"] * len(live) else "clean"


def shares(records):
    r = groups(records, "rewards").astype(float)
    dead = r.std(axis=1) < 1e-6
    return dict(acr=float(dead.mean()), right=float((dead & (r[:, 0] == 1)).mean()), wrong=float((dead & (r[:, 0] == 0)).mean()))


def trivial(records):
    """Three lines that everybody can write, with the same fields as rlvr-audit: more than one prompt in a group,
    all rollouts of a group identical, and rewards that disagree with the cheap check."""
    same = np.mean([len(set(g)) == 1 for g in groups(records, "trajectory_hashes").tolist()])
    mixed = np.mean([len(set(g)) > 1 for g in groups(records, "prompt_hashes").tolist()])
    if mixed > LIMITS["trivial"] or same > LIMITS["trivial"]:
        return "mixed" if mixed > LIMITS["trivial"] else "copied"
    wrong = np.mean(groups(records, "rewards") != groups(records, "fire_indicators"))
    return "noisy" if wrong > LIMITS["disagree"] else "clean"


def judge_all(logs, calibration):
    """{log: {judge: label}}; "fault" means: something is wrong, no name given."""
    base = [shares(logs[n]) for n in calibration]
    top = {k: max(b[k] for b in base) + LIMITS["margin"] for k in ("acr", "right", "wrong")}
    flag, out = (lambda x: "fault" if x else "clean"), {}
    for n, records in logs.items():
        if n in calibration:
            continue
        s = shares(records)
        out[n] = {
            "rlvr-audit, all fields": audit(records, ("trajectory_hashes", "prompt_hashes", "fire_indicators")),
            "rlvr-audit, rewards only": audit(records, ()),
            "ACR > 0.5": flag(s["acr"] > LIMITS["acr_published"]),
            "ACR, calibrated": flag(s["acr"] > top["acr"]),
            "RL-ZVP split, calibrated": flag(s["right"] > top["right"] or s["wrong"] > top["wrong"]),
            "trivial check": trivial(records),
            "shares": s,
        }
    return out


def balanced(labels):
    """Mean of the share of faults that raise any alarm and the share of clean logs that raise none."""
    return 0.5 * st.mean(labels[c] != "clean" for c in MAIN) + 0.5 * st.mean(labels[c] == "clean" for c in CLEAN)


def score(verdicts, key):
    """Frozen success rule; `key` is {log: (condition, seed)}. Only blocks (seeds) with all conditions count."""
    blocks = {}
    for n, (cond, seed) in key.items():
        if n in verdicts:
            blocks.setdefault(seed, {})[cond] = verdicts[n]
    blocks = {s: b for s, b in blocks.items() if set(MAIN + CLEAN) <= set(b)}
    judges = [j for j in next(iter(verdicts.values()), {}) if j != "shares"]
    table = {j: {c: [b[c][j] for _, b in sorted(blocks.items()) if c in b] for c in MAIN + CLEAN + ("inverted",)} for j in judges}
    if len(blocks) < SCORE["min_blocks"]:
        return dict(verdict="NO VERDICT", why=f"{len(blocks)} complete blocks, {SCORE['min_blocks']} needed", table=table)
    mine = table["rlvr-audit, all fields"]
    hits = {c: sum(x == c for x in mine[c]) for c in MAIN}
    alarms = sum(x != "clean" for c in CLEAN for x in mine[c])
    need = math.ceil(SCORE["hits"] / SCORE["min_blocks"] * len(blocks))
    ok = min(hits.values()) >= need and alarms <= SCORE["false_alarms"] * len(blocks) / SCORE["min_blocks"]
    rng, diff = random.Random(0), {}
    for j in judges[1:]:
        d = [balanced({c: b[c][judges[0]] for c in MAIN + CLEAN}) - balanced({c: b[c][j] for c in MAIN + CLEAN}) for b in blocks.values()]
        m = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(SCORE["boot"]))
        diff[j] = (st.mean(d), m[int(0.025 * len(m))], m[min(len(m) - 1, int(0.975 * len(m)))])
    return dict(verdict="SUCCESS" if ok else "FAILURE", why=f"named correctly {hits} of {len(blocks)}; false alarms {alarms} of {2 * len(blocks)}", table=table, diff=diff)


def show(s):
    print(f"## rlvr-audit on real logs: {s['verdict']} ({s['why']})\n")
    heads = MAIN + CLEAN + ("inverted",)
    print("| judge | " + " | ".join(heads) + " |\n|" + "---|" * (len(heads) + 1))
    for j, row in s["table"].items():
        cells = [f"{sum(x == c or (x == 'clean' and c in CLEAN) for x in row[c])} right, {sum(x != 'clean' for x in row[c])} alarms / {len(row[c])}" for c in heads]
        print(f"| {j} | " + " | ".join(cells) + " |")
    print("\n'right' needs the right name; ACR and RL-ZVP were never made to name a cause, so read only their alarms.")
    for j, (m, lo, hi) in s.get("diff", {}).items():
        print(f"balanced detection, rlvr-audit minus {j}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")


def main(what, out):
    out = pathlib.Path(out)
    if what == "verdicts":
        logs = {p.stem: [json.loads(x) for x in p.read_text().splitlines()] for p in sorted((out / "logs").glob("*.jsonl"))}
        names = json.loads((out / "calibration.json").read_text())
        (out / "verdicts.json").write_text(json.dumps(judge_all(logs, names), indent=1))
        print(len(logs) - len(names), "logs judged without the key;", len(names), "clean calibration logs")
        return None
    key = {p.stem: json.loads(p.read_text()) for p in (out / "key").glob("*.json") if p.stem != "pools"}
    s = score(json.loads((out / "verdicts.json").read_text()), {n: (k["condition"], k["seed"]) for n, k in key.items()})
    show(s)
    print("\ncondition: true success rate in the first and the last 4 steps; share of groups with 8 identical rollouts")
    for c in sorted({k["condition"] for k in key.values()}):
        t = [k["truth"] for k in key.values() if k["condition"] == c]
        first, last, same = (st.mean(map(st.mean, v)) for v in ([x["accuracy"][:4] for x in t], [x["accuracy"][-4:] for x in t], [x["copied_group"] for x in t]))
        print(f"{c}: {first:.2f} -> {last:.2f}; {same:.2f}")
    (out / "score.json").write_text(json.dumps(s, indent=1))
    return s


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
