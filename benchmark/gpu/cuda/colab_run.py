"""Run cuda.jl on a Google Colab GPU with the Colab CLI (Linux and macOS only).

Once, on your computer:
    uv tool install google-colab-cli

Smoke test, then the study (from the repository's top folder; the first run asks you to
sign in to Google):
    colab run --gpu T4 --timeout 0 benchmark/gpu/cuda/colab_run.py --smoke | tee t4-smoke.log
    colab run --gpu T4 --timeout 0 benchmark/gpu/cuda/colab_run.py | tee t4.log
    python3 benchmark/gpu/cuda/colab_run.py --extract t4.log benchmark/results/colab-t4-cuda.csv

`--timeout 0` is needed: by default the CLI gives up after 30 s without output. The machine is
deleted when the script ends, so the results come back in the output, between two marker
lines, also when the benchmark fails part of the way; --extract writes them to a CSV file.

On the Colab machine this script downloads Julia (SHA-256 checked), clones the repository,
installs the CUDA environment and runs cuda.jl. Options of this script: --ref=BRANCH_OR_COMMIT
(default main), --julia=PATH (use this Julia instead of downloading). All others go to cuda.jl
(--smoke, --sizes=..., --types=..., --methods=..., --cutoffs=...). Sizes default to at most
8192 here: the Float64 reference product for 16384 needs about 10 GB of ordinary memory and
minutes on Colab's few CPU cores; ask for it with --sizes=16384 on a machine with more memory.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

REPO = "https://github.com/randsley/FastMatrixMultiplication.jl"
JULIA = "1.13.5"
JULIA_URL = f"https://julialang-s3.julialang.org/bin/linux/x64/1.13/julia-{JULIA}-linux-x86_64.tar.gz"
JULIA_SHA256 = "3e43b510e4174d2cf711d181eeb6980f87116224eac9d8c9a0ec21d6ec8acad1"
BEGIN, END = "=====BEGIN CSV=====", "=====END CSV====="


def say(text):
    print(f"[colab_run {time.strftime('%H:%M:%S')}] {text}", flush=True)


def run(cmd, **kwargs):
    """Run cmd, passing its output on line by line (a notebook kernel does not show the
    output of child processes by itself), with a sign of life every 60 s. Returns the exit code."""
    say("$ " + " ".join(cmd))
    start, done = time.time(), threading.Event()

    def heartbeat():
        while not done.wait(60):
            say(f"still running, {(time.time() - start) / 60:.0f} min")

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace", **kwargs) as p:
            for line in p.stdout:
                print(line, end="", flush=True)
        return p.returncode
    finally:
        done.set()


def check(cmd, **kwargs):
    code = run(cmd, **kwargs)
    if code != 0:
        sys.exit(f"failed with exit code {code}: {' '.join(cmd)}")


def get_julia(folder):
    archive = os.path.join(folder, "julia.tar.gz")
    say(f"downloading Julia {JULIA}")
    urllib.request.urlretrieve(JULIA_URL, archive)
    digest = hashlib.sha256()
    with open(archive, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    if digest.hexdigest() != JULIA_SHA256:
        sys.exit("the Julia download does not match its published SHA-256")
    check(["tar", "-xzf", archive, "-C", folder])
    return os.path.join(folder, f"julia-{JULIA}", "bin", "julia")


def extract(log, out):
    with open(log, encoding="utf-8", errors="replace") as f:
        lines = [line.rstrip("\r\n") for line in f]
    if BEGIN not in lines or END not in lines:
        sys.exit(f"{log} has no complete results block; the printed timings are still in it")
    rows = lines[lines.index(BEGIN) + 1:lines.index(END)]
    if os.path.exists(out):
        sys.exit(f"{out} exists; choose another name")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(rows) + "\n")
    print(f"{out}: {len(rows) - 1} results")


def main(args):
    if args and args[0] == "--extract":
        if len(args) != 3:
            sys.exit("usage: colab_run.py --extract LOG OUT.csv")
        return extract(args[1], args[2])
    ref, julia, rest = "main", None, []
    for a in args:
        if a.startswith("--ref="):
            ref = a[len("--ref="):]
        elif a.startswith("--julia="):
            julia = a[len("--julia="):]
        elif a.startswith("--out="):
            sys.exit("--out is set by this script; see --extract")
        else:
            rest.append(a)
    if "--smoke" not in rest and not any(a.startswith("--sizes=") for a in rest):
        rest.append("--sizes=1024,2048,4096,8192")

    work = tempfile.mkdtemp(prefix="fmm-")
    if shutil.which("nvidia-smi"):
        run(["nvidia-smi"])
    else:
        say("nvidia-smi not found: is this a GPU machine (--gpu T4)?")
    julia = julia or get_julia(work)
    repo = os.path.join(work, "repo")
    check(["git", "clone", "--quiet", REPO, repo])
    check(["git", "-C", repo, "checkout", "--quiet", ref])
    check(["git", "-C", repo, "log", "--oneline", "-1"])
    folder = os.path.join(repo, "benchmark", "gpu", "cuda")
    project = [julia, f"--project={folder}"]
    say("installing CUDA.jl and its libraries (several minutes)")
    check([*project, "-e", "using Pkg; Pkg.instantiate()"])

    csv = os.path.join(work, "results.csv")
    code = 1
    try:
        code = run([*project, os.path.join(folder, "cuda.jl"), f"--out={csv}", *rest])
    finally:
        if os.path.exists(csv):
            with open(csv, encoding="utf-8") as f:
                print(f"{BEGIN}\n{f.read().rstrip()}\n{END}", flush=True)
        else:
            say("no results were written")
    if code != 0:
        sys.exit(f"cuda.jl failed with exit code {code}")
    say("done")


if __name__ == "__main__":
    main(sys.argv[1:])
