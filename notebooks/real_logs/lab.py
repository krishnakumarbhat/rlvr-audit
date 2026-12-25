"""Real GRPO runs with a fault put in on purpose. One process per GPU.

usage: lab.py job.json

Writes for every run a blind log (random name, no condition) and, in another folder, the key with the truth.
SPDX-License-Identifier: GPL-3.0-or-later
"""
import hashlib
import hmac
import json
import os
import pathlib
import random
import re
import sys
import threading
import time

import torch

FAULTS = {
    "clean": {},
    "clean_hard": {"pool": "hard"},
    "copied": {"copy": 0.6},  # in 60 % of the groups all rollouts get the same random numbers (same seed in every worker)
    "noisy": {"flip": 0.3},  # the verifier returns the wrong answer for 30 % of the rollouts
    "mixed": {"mix": True},  # groups are cut at the wrong place: half of each group belongs to the next prompt
    "inverted": {"flip": 1.0},  # the verifier is upside down; expected blind spot, not part of the main result
}


# --- task -------------------------------------------------------------------------------------------------------
def problems(rng, kind, n):
    out = []
    for _ in range(n):
        a, b, c = rng.randint(12, 99), rng.randint(3, 9), rng.randint(12, 99)
        if kind == "hard":
            a, b = rng.randint(112, 989), rng.randint(13, 98)
        out.append((f"{a} * {b} + {c}", a * b + c))
    return out


def prompt_text(tok, question):
    text = f"Compute {question}. Work in two or three short steps, then finish with 'Answer: <number>'."
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


def parse(text):
    found = re.findall(r"Answer:\s*\**\$?(-?[\d,]+)", text)
    digits = found[-1].replace(",", "") if found else ""
    return int(digits) if digits.lstrip("-").isdigit() else None


# --- sampling and training --------------------------------------------------------------------------------------
def encode(tok, texts, dev):
    rows = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    n = max(map(len, rows))
    ids = torch.tensor([[0] * (n - len(r)) + r for r in rows], device=dev)
    return ids, torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in rows], device=dev)


@torch.no_grad()
def sample(model, ids, mask, uniform, stop):
    """Inverse-CDF sampling: rows with the same prompt and the same uniform numbers give the same text."""
    past, cur, toks, lps, amp = None, ids, [], [], ids.device.type == "cuda"
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    alive = torch.ones(len(ids), dtype=torch.bool, device=ids.device)
    for t in range(uniform.shape[1]):
        with torch.autocast(ids.device.type, dtype=torch.float16, enabled=amp):
            out = model(input_ids=cur, attention_mask=mask, position_ids=pos, past_key_values=past, use_cache=True)
        past, lp = out.past_key_values, out.logits[:, -1].float().log_softmax(-1)
        cdf = lp.double().exp().cumsum(-1)
        x = torch.searchsorted(cdf, (uniform[:, t:t + 1].double() * cdf[:, -1:])).clamp_max(lp.shape[-1] - 1)
        x = torch.where(alive[:, None], x, torch.full_like(x, stop))
        toks.append(x)
        lps.append(torch.where(alive[:, None], lp.gather(-1, x), torch.zeros_like(lp[:, :1])))
        alive = alive & (x[:, 0] != stop)
        if not alive.any():
            break
        cur, pos = x, pos[:, -1:] + 1
        mask = torch.cat((mask, torch.ones_like(x)), 1)
    return torch.cat(toks, 1), torch.cat(lps, 1)


def update(model, opt, scaler, ids, mask, toks, old, adv, micro):
    """One clipped GRPO step; the advantages come from the rewards in the log, faults included."""
    live, amp = (old != 0).float(), ids.device.type == "cuda"
    full, fm = torch.cat((ids, toks), 1), torch.cat((mask, torch.ones_like(toks)), 1)
    pos = (fm.cumsum(-1) - 1).clamp_min(0)
    for i in range(0, len(ids), micro):
        s = slice(i, i + micro)
        with torch.autocast(ids.device.type, dtype=torch.float16, enabled=amp):
            logits = model(input_ids=full[s], attention_mask=fm[s], position_ids=pos[s]).logits[:, ids.shape[1] - 1:-1]
        lp = logits.float().log_softmax(-1).gather(-1, toks[s][..., None])[..., 0]
        ratio, a = (lp - old[s]).clamp(-5, 5).exp(), adv[s, None]
        loss = -(torch.min(ratio * a, ratio.clamp(0.8, 1.2) * a) * live[s]).sum() / live.sum().clamp_min(1)
        scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)


# --- faults ------------------------------------------------------------------------------------------------------
def assign(n_prompts, G, fault):
    """Which prompt each rollout really has. Rollout i is logged in group i // G."""
    rows = [i // G for i in range(n_prompts * G)]
    return rows[G // 2:] + rows[:G // 2] if fault.get("mix") else rows


def uniforms(gen, n_groups, G, length, fault):
    u = torch.rand(n_groups, G, length, generator=gen)
    copy = torch.rand(n_groups, generator=gen) < fault.get("copy", 0.0)
    u[copy] = u[copy][:, :1]
    return u.flatten(0, 1), copy


def verify(correct, gen, fault):
    flip = torch.rand(len(correct), generator=gen) < fault.get("flip", 0.0)
    return torch.where(flip, ~correct, correct).float()


def advantage(rewards, G):
    r = rewards.view(-1, G)
    return ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).flatten()


def fault_visible(cond, truth):
    """Is the fault that the condition names really in the run? Raises if not. Uses the truth, never the judges."""
    f, share = FAULTS[cond], lambda v: sum(v) / max(len(v), 1)
    copied, wrong, mixed = share(truth["copied_group"]), share(truth["wrong_reward"]), share(truth["mixed_group"])
    n = max(len(truth["copied_group"]), 1)
    room = 4 * (0.25 / n) ** 0.5
    ok = copied >= f.get("copy", 0) - room  # identical groups may also happen by themselves
    ok = ok and abs(wrong - f.get("flip", 0)) <= 0.05 and mixed == float(bool(f.get("mix")))
    if not ok:
        raise RuntimeError(f"fault injection failed: copied {copied:.2f}, wrong rewards {wrong:.2f}, mixed {mixed:.2f}")


# --- one run -----------------------------------------------------------------------------------------------------
def digest(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


def cheap_check(answers, golds):
    """A second, weaker checker that is independent of the verifier: is the last digit right?"""
    return [int(a is not None and a % 10 == g % 10) for a, g in zip(answers, golds)]


def grade(job, tok, toks, golds, questions):
    texts = [tok.decode(t, skip_special_tokens=True) for t in toks.tolist()]
    if job.get("smoke"):  # a random model never solves anything: made-up answers that depend on text and prompt only
        limit = [30 if int(q.split(" * ")[0]) > 99 else 128 for q in questions]
        codes = [int(digest(q, t.tolist())[:4], 16) for q, t in zip(questions, toks)]
        return [g if c % 256 < k else c for g, c, k in zip(golds, codes, limit)]
    return [parse(t) for t in texts]


def run(job, model, tok, start, pools, cond, seed, dev):
    """Train once with a fault; return blind records and the truth."""
    fault, G, P = FAULTS[cond], job["G"], job["prompts"]
    model.load_state_dict(start)
    opt = torch.optim.AdamW(model.parameters(), lr=job["lr"], betas=(0.9, 0.95), weight_decay=0.0)
    scaler = torch.amp.GradScaler(dev.type, init_scale=1024.0, enabled=dev.type == "cuda")
    gen = torch.Generator().manual_seed(1000 * seed + 7)
    pool = pools[fault.get("pool", "mid")]
    real = assign(P, G, fault)
    questions, golds = [pool[i][0] for i in real], [pool[i][1] for i in real]
    ids, mask = encode(tok, [prompt_text(tok, q) for q in questions], dev)
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    salt = digest("salt", cond, seed, job["salt"])
    records, truth = {}, dict(copied_group=[], wrong_reward=[], mixed_group=[], accuracy=[])
    for step in range(job["steps"]):
        u, _ = uniforms(gen, P, G, job["max_new"], fault)
        parts = [sample(model, ids[i:i + job["gen_bs"]], mask[i:i + job["gen_bs"]], u[i:i + job["gen_bs"]].to(dev), stop) for i in range(0, len(ids), job["gen_bs"])]
        n = max(t.shape[1] for t, _ in parts)
        toks = torch.cat([torch.nn.functional.pad(t, (0, n - t.shape[1]), value=stop) for t, _ in parts])
        old = torch.cat([torch.nn.functional.pad(p, (0, n - p.shape[1])) for _, p in parts])
        answers = grade(job, tok, toks, golds, questions)
        correct = torch.tensor([a == g for a, g in zip(answers, golds)])
        reward = verify(correct, gen, fault)
        hashes = [digest(salt, q, t) for q, t in zip(questions, toks.tolist())]
        for g in range(P):
            s = slice(g * G, g * G + G)
            rec = records.setdefault((g, step // job["window"]), dict(prompt_id=digest(salt, "id", g), window=step // job["window"], rewards=[], trajectory_hashes=[], prompt_hashes=[], fire_indicators=[]))
            rec["rewards"] += reward[s].tolist()
            rec["trajectory_hashes"] += hashes[s]
            rec["prompt_hashes"] += [digest(salt, q) for q in questions[s]]
            rec["fire_indicators"] += cheap_check(answers[s], golds[s])
            truth["copied_group"].append(len(set(hashes[s])) == 1)
            truth["mixed_group"].append(len(set(questions[s])) > 1)
        truth["wrong_reward"] += (reward != correct.float()).tolist()
        truth["accuracy"].append(float(correct.float().mean()))
        update(model, opt, scaler, ids, mask, toks, old, advantage(reward, G).to(dev), job["micro"])
    return list(records.values()), truth


def screen(job, model, tok, dev):
    """Pick the prompts by the success rate of the untrained model: near 0.5 (mid) and near 0.1 (hard)."""
    gen, rng, pools = torch.Generator().manual_seed(99), random.Random(99), {}
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    for kind, aim in (("mid", 0.5), ("hard", 0.1)):
        cand = problems(rng, kind, job["candidates"])
        rate = []
        for q, gold in cand:
            ids, mask = encode(tok, [prompt_text(tok, q)] * 16, dev)
            toks, _ = sample(model, ids, mask, torch.rand(16, job["max_new"], generator=gen).to(dev), stop)
            rate.append(sum(a == gold for a in grade(job, tok, toks, [gold] * 16, [q] * 16)) / 16)
        order = sorted(range(len(cand)), key=lambda i: abs(rate[i] - aim))[:job["prompts"]]
        pools[kind], pools[kind + "_rate"] = [cand[i] for i in order], [rate[i] for i in order]
    return pools


def check_pools(pools):
    """Too easy or too hard prompts give groups without variance everywhere; then no judge can be tested."""
    mid, hard = (sum(pools[k]) / len(pools[k]) for k in ("mid_rate", "hard_rate"))
    print(f"success rate of the untrained model: normal prompts {mid:.2f}, hard prompts {hard:.2f}", flush=True)
    if not (0.3 <= mid <= 0.7 and 0.02 <= hard <= 0.3):
        raise SystemExit("the prompts do not fit this model: change the task in the protocol first, before any scored run")


def load(job, dev):
    if job.get("smoke"):
        import toy
        return toy.model().to(dev), toy.Tok()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return AutoModelForCausalLM.from_pretrained(job["model"], dtype=torch.float32).to(dev), AutoTokenizer.from_pretrained(job["model"])


def take(path):
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return False
    return True


def main(job):
    out, need = pathlib.Path(job["out"]), job["run_s"]
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    model, tok = load(job, dev)
    start = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    pools_file = out / "key" / "pools.json"
    if not pools_file.exists() and take(out / "key" / "pools.claim"):
        part = out / "key" / "pools.part"
        part.write_text(json.dumps(screen(job, model, tok, dev)))
        part.rename(pools_file)
    pause = threading.Event()
    while not pools_file.exists():
        if time.time() > job["deadline"]:
            raise SystemExit("no prompts from the other process")
        pause.wait(1)
    pools = json.loads(pools_file.read_text())
    check_pools(pools)
    for cond, seed in job["runs"]:
        name = hmac.new(job["salt"].encode(), f"{cond}/{seed}".encode(), hashlib.sha256).hexdigest()[:12]
        if (out / "key" / f"{name}.json").exists() or not take(out / "key" / f"{name}.claim"):
            continue
        if time.time() + need > job["deadline"]:
            (out / "key" / f"{name}.claim").unlink()
            break
        t0 = time.time()
        records, truth = run(job, model, tok, start, pools, cond, seed, dev)
        fault_visible(cond, truth)
        (out / "logs" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        (out / "key" / f"{name}.json").write_text(json.dumps(dict(condition=cond, seed=seed, truth=truth, seconds=time.time() - t0)))
        need = 1.15 * (time.time() - t0)
        print(f"one more blind log after {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        main(json.load(f))
