"""Builds real_grpo_fault_logs.ipynb from notebooks/real_logs, as plain JSON.

usage: build_real_logs_notebook.py             write the notebook
       build_real_logs_notebook.py --run DIR   execute its code cells in SMOKE mode in DIR (needs rlvr_audit importable)
"""
import ast
import hashlib
import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
NOTEBOOK = HERE / "real_grpo_fault_logs.ipynb"
FILES = ["lab.py", "toy.py", "judge.py", "simulate.py", "selftest.py"]
COMMIT = "b1a1c313e408ea81acff69f319a46d5da8772f2f"

TITLE = """# Does rlvr-audit find real faults in real GRPO logs?

Trains Qwen2.5-0.5B-Instruct with GRPO on small arithmetic problems and puts one fault into each run on purpose: copied rollouts, a noisy verifier, groups with mixed prompts. Clean runs are the controls. The logs get random names, the truth goes to a separate folder, and rlvr-audit, two published measures and a trivial check judge the logs without it.

Rules, thresholds and the meaning of success are fixed in `PROTOCOL_real_logs.md`. **No real run exists yet.** `SMOKE = True` uses a tiny random model and made-up rewards: **its numbers mean nothing**, it only shows that the code works."""

HOWTO = """## How to run
1. Kaggle (GPU T4 x2) or Colab (one T4), internet on. Upload this file only; everything else is downloaded or written by it.
2. `PILOT = True`, run all: one short clean and one short copied run, never scored. Check the printed time per run (`worker_*.txt`) and the success rate of the chosen prompts.
3. `PILOT = False`, run all (on Kaggle: Save & Run All). 30 scored runs + 3 calibration runs.
4. If the session ends: on Kaggle add the output of the first session as input and run again; on Colab set `NB_WORK` to a Google Drive folder. Finished runs are kept.

**Time, an ESTIMATE, not measured for this notebook:** about 5 to 6 GPU hours, so about 3 hours on two T4. How: other GRPO runs of the author with the same model on a T4 needed about 9 s per step for 64 rollouts of up to 64 tokens. Here a step has 128 rollouts, so about 18 s; 32 steps are about 10 minutes per run, 33 runs are about 5.5 hours. The pilot prints the real time; if it is more than twice that, stop and lower nothing silently: write the change into the protocol first."""

CONFIG = f'''import glob, json, os, pathlib, secrets, shutil, subprocess, sys, time

SMOKE = os.environ.get("NB_SMOKE") == "1"   # True: tiny random model on the CPU, no downloads
PILOT = False
SESSION_HOURS = 11.0
COMMIT = "{COMMIT}"   # rlvr-audit 0.1.1
T0 = time.time()
WORK = pathlib.Path(os.environ.get("NB_WORK", "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"))
CODE, OUT = WORK / "code", WORK / ("pilot" if PILOT else "real_logs")
for d in (CODE, OUT / "logs", OUT / "key"):
    d.mkdir(parents=True, exist_ok=True)

SEEDS, CALIBRATION = [1, 2, 3, 4, 5], [101, 102, 103]
JOB = dict(model="Qwen/Qwen2.5-0.5B-Instruct", G=8, prompts=16, steps=32, window=16, max_new=64, lr=2e-6, micro=16, gen_bs=128, candidates=96, run_s=900)
if SMOKE:
    SEEDS, CALIBRATION = [1, 2], [101]
    JOB.update(smoke=True, prompts=8, max_new=6, lr=1e-4, candidates=12, run_s=1)
CONDITIONS = ["clean", "copied", "noisy", "mixed", "clean_hard", "inverted"]
RUNS = [["clean", s] for s in CALIBRATION] + [[c, s] for s in SEEDS for c in CONDITIONS]   # block by block
if PILOT:
    RUNS = [["clean", 901], ["copied", 901]]
    JOB["steps"] = 16'''

INSTALL = '''try:
    import rlvr_audit
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"git+https://github.com/krishnakumarbhat/rlvr-audit@{COMMIT}"], check=True)
    import rlvr_audit
print("rlvr-audit", rlvr_audit.__version__)'''

PUT = '''def put(name, text):
    """Write one source file and check that it is the committed version."""
    import hashlib
    text = text.strip("\\n") + "\\n"
    assert hashlib.sha256(text.encode()).hexdigest() == SHA[name], name + " was changed"
    (CODE / name).write_text(text)'''

SELFTEST = '''r = subprocess.run([sys.executable, "selftest.py"], cwd=CODE, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
print(r.stdout, r.stderr[-3000:] if r.returncode else "")
assert r.returncode == 0, "Self-test failed: do not start the runs."'''

LAUNCH = '''if not SMOKE and not PILOT:   # results of an earlier Kaggle session
    for f in glob.glob("/kaggle/input/**/real_logs/**/*.json*", recursive=True):
        to = OUT / f.rsplit("/real_logs/", 1)[1]
        if not to.exists():
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, to)

salt = OUT / "key" / "salt.txt"
if not salt.exists():
    old = OUT / "job.json"
    salt.write_text(json.loads(old.read_text())["salt"] if old.exists() else secrets.token_hex(8))
JOB.update(out=str(OUT), runs=RUNS, salt=salt.read_text(), deadline=T0 + 3600 * SESSION_HOURS)
(OUT / "job.json").write_text(json.dumps(JOB))
gpus = [] if SMOKE else subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()
assert SMOKE or gpus, "no GPU"
for attempt in range(2):
    done = [p for p in (OUT / "key").glob("*.json") if p.stem != "pools"]
    if len(done) == len(RUNS) or time.time() > JOB["deadline"]:
        break
    for f in (OUT / "key").glob("*.claim"):
        f.unlink()
    ps = []
    for i in range(2 if SMOKE else len(gpus)):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if SMOKE else str(i))
        with open(OUT / f"worker_{i}.txt", "a") as log:
            ps.append(subprocess.Popen([sys.executable, "lab.py", str(OUT / "job.json")], cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in ps]
    print("exit codes", codes)
    for i, c in enumerate(codes):
        if c:
            print((OUT / f"worker_{i}.txt").read_text()[-3000:])
done = [p for p in (OUT / "key").glob("*.json") if p.stem != "pools"]
print("".join(x + "\\n" for x in (OUT / "worker_0.txt").read_text().splitlines() if x.startswith("success rate")))
print(len(done), "of", len(RUNS), "runs finished, each fault checked inside the run")'''

JUDGE = '''import hmac, hashlib
READY = not PILOT and len(done) == len(RUNS)
if READY:
    names = [hmac.new(JOB["salt"].encode(), f"clean/{s}".encode(), hashlib.sha256).hexdigest()[:12] for s in CALIBRATION]
    (OUT / "calibration.json").write_text(json.dumps(names))
    hidden = OUT.parent / "key_hidden_while_judging"
    (OUT / "key").rename(hidden)          # the judges cannot open the truth
    try:
        subprocess.run([sys.executable, "judge.py", "verdicts", str(OUT)], cwd=CODE, check=True)
    finally:
        hidden.rename(OUT / "key")
    print("sha256 of the verdicts, before the key is opened:", hashlib.sha256((OUT / "verdicts.json").read_bytes()).hexdigest())
else:
    print("Not judged: all runs must be finished first (a pilot is never judged).")'''

SCORE = '''if READY:
    r = subprocess.run([sys.executable, "judge.py", "score", str(OUT)], cwd=CODE, capture_output=True, text=True)
    print(r.stdout, r.stderr[-3000:] if r.returncode else "")
    assert r.returncode == 0
    if SMOKE:
        print("SMOKE: random tiny model and made-up rewards, the numbers above mean nothing.")
print(shutil.make_archive(str(WORK / OUT.name), "zip", OUT))'''


def cells():
    src = {n: (HERE / "real_logs" / n).read_text().strip("\n") + "\n" for n in FILES}
    sha = {n: hashlib.sha256(t.encode()).hexdigest() for n, t in src.items()}
    out = [("md", TITLE), ("md", HOWTO), ("code", CONFIG), ("code", INSTALL), ("code", "SHA = " + json.dumps(sha, indent=1) + "\n\n" + PUT)]
    for n, t in src.items():
        if "'''" in t:
            raise SystemExit(f"{n} contains ''' and cannot be embedded")
        out.append(("code", f"put({n!r}, r'''\n{t}''')"))
    out += [("md", "## Self-test: each fault is really put in, and broken faults and judges are noticed"), ("code", SELFTEST), ("md", "## Training runs with faults"), ("code", LAUNCH), ("md", "## Blind judgement\nOnly the logs and the names of the clean calibration logs are readable here."), ("code", JUDGE), ("md", "## Open the key and score"), ("code", SCORE)]
    return out


def build():
    body = []
    for i, (kind, text) in enumerate(cells()):
        cell = dict(cell_type="markdown" if kind == "md" else "code", id=f"c{i:02d}", metadata={}, source=text.splitlines(keepends=True))
        if kind == "code":
            ast.parse(text)
            cell.update(execution_count=None, outputs=[])
        body.append(cell)
    nb = dict(cells=body, nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python"), accelerator="GPU"))
    NOTEBOOK.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(NOTEBOOK, len(body), "cells")


def run(work):
    """All code cells in one fresh process, without GPU and without the model hub."""
    code = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]
    work = pathlib.Path(work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "cells.json").write_text(json.dumps(code))
    (work / "cells.py").write_text("import json\nspace = {'__name__': '__main__'}\nfor i, c in enumerate(json.load(open('cells.json'))):\n    exec(compile(c, f'cell {i}', 'exec'), space)\n")
    env = dict(os.environ, NB_SMOKE="1", NB_WORK=str(work), CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2")
    return subprocess.run([sys.executable, "cells.py"], cwd=work, env=env, check=False).returncode


if __name__ == "__main__":
    if sys.argv[1:2] == ["--run"]:
        sys.exit(run(os.path.abspath(sys.argv[2])))
    build()
