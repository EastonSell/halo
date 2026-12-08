"""Train with THIS checkout's Halo on Modal, and score models with the fact eval in the same public image.

The documented Modal jobs run the image's own Halo 1.3.0; this one mounts the checkout at /halo-src and
launches with `--root /halo-src`, so the training process imports the checkout (our recipe and any change).

    python -m modal run modal_jobs/halo_train.py::train --config examples/distillation/qwen3/distill-qwen3-1.7b-base-facts-from-qwen3-8b-base.yaml --name facts-v1
    python -m modal run modal_jobs/halo_train.py::train --config <yaml> --name smoke --overrides "--max_steps=20"
    python -m modal run modal_jobs/halo_train.py::evaluate --model Qwen/Qwen3-1.7B-Base --seeds 0,1,2
    python -m modal run modal_jobs/halo_train.py::general --model Qwen/Qwen3-1.7B-Base --tag base
    python -m modal run modal_jobs/halo_train.py::sweep --runs facts-c-cap5,facts-d-lr1e-5 --data data/eval/dev.jsonl

Checkpoints go to /mnt/halo/checkpoints/<name>, fact-eval results to /mnt/halo/pk-eval/ and general-panel results
to /mnt/halo/pk-general/ on the Volume "halo-runs".
"""

import ast
import hashlib
import json
import shlex
import statistics
import subprocess
import time
from pathlib import Path

import modal
import yaml

REPO = Path(__file__).resolve().parent.parent
SRC = "/halo-src"
VOL = "/mnt/halo"

app = modal.App("halo-train")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{VOL}/hf",
            "HF_DATASETS_CACHE": f"{VOL}/hf/datasets",
            "TMPDIR": f"{VOL}/tmp",
            "HALO_DATA_ROOT": VOL,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(
        REPO,
        SRC,
        ignore=[
            ".git", ".env", "**/__pycache__", "checkpoints",
            "platos_key/runs", "platos_key/data/wikidata", "platos_key/data/catalogue",
        ],
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _checkpoints(run: str) -> list[Path]:
    """The run's complete checkpoints by step: a save publishes trainer_state.json last, so a directory without it
    is a save a preemption cut short."""
    found = Path(VOL, "checkpoints", run).glob("checkpoint-*")
    return sorted((c for c in found if (c / "trainer_state.json").exists()), key=lambda c: int(c.name.split("-")[1]))


def _final_checkpoint(run: str) -> Path:
    ckpts = _checkpoints(run)
    if not ckpts:
        raise FileNotFoundError(f"no complete checkpoint under {VOL}/checkpoints/{run}")
    return ckpts[-1]


@app.function(image=image, gpu="H100", volumes={VOL: volume}, secrets=[modal.Secret.from_name("halo-keys")],
              timeout=6 * 3600)
def train(config: str, name: str, overrides: str = "", gpus: int = 1, method: str = "teacher-distill",
          prose_check: bool = True, module: str = "", env: str = "") -> None:
    """prose_check False skips pk.datacheck for rows that are not prose (solved arithmetic ends on a number). A run
    restarted after a preemption resumes from its last checkpoint (a warm restart under save_only_model). module runs
    a platos_key training entry (e.g. pk.kdside) on one GPU instead of halo launch, with `env` (KEY=VALUE ...) set."""
    for d in ("hf/datasets", "tmp", "checkpoints"):
        Path(VOL, d).mkdir(parents=True, exist_ok=True)
    if prose_check:
        subprocess.run(["python", "-m", "pk.datacheck", f"{SRC}/{config}"], cwd=f"{SRC}/platos_key", check=True)
    out = Path(VOL, "checkpoints", name)
    for partial in set(out.glob("checkpoint-*")) - set(_checkpoints(name)):
        aside = Path(VOL, "incomplete", name, partial.name)
        aside.parent.mkdir(parents=True, exist_ok=True)
        partial.rename(aside)  # the trainer refuses to resume past it, and it holds nothing a resume can use
        print(f"moved the incomplete {partial} to {aside}", flush=True)
    resume = ["--resume_from_checkpoint=true"] if _checkpoints(name) else []
    cmd = ["halo", "launch", method, f"{SRC}/{config}", "--root", SRC, "-n", str(gpus),
           f"--output_dir={out}", *shlex.split(overrides), *resume]
    if module:
        cmd = ["env", f"PYTHONPATH={SRC}", *shlex.split(env), "python", "-m", module, f"{SRC}/{config}",
               f"--output_dir={out}", *shlex.split(overrides), *resume]
    print(" ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, check=True, cwd=f"{SRC}/platos_key" if module else None)
    finally:
        volume.commit()


@app.function(image=image, gpu="H100", volumes={VOL: volume}, secrets=[modal.Secret.from_name("halo-keys")],
              timeout=2 * 3600)
def evaluate(model: str, seeds: str = "0,1,2", data: str = "data/eval/eval.jsonl", tag: str = "") -> None:
    tag = tag or model.rstrip("/").split("/")[-1].lower()
    for seed in seeds.split(","):
        out = f"{VOL}/pk-eval/{tag}/seed{seed}.json"
        cmd = ["python", "-m", "pk.evaluate", "--model", model, "--data", data, "--seed", seed, "--out", out]
        subprocess.run(cmd, cwd=f"{SRC}/platos_key", check=True)
    volume.commit()


@app.function(image=image, gpu="H100", volumes={VOL: volume}, secrets=[modal.Secret.from_name("halo-keys")],
              timeout=2 * 3600)
def general(model: str, tag: str = "", seed: int = 0) -> None:
    volume.reload()  # the checkpoint may have been committed by another container
    tag = tag or model.rstrip("/").split("/")[-1].lower()
    cmd = ["python", "-m", "pk.general", "--model", model, "--seed", str(seed),
           "--out", f"{VOL}/pk-general/{tag}.json"]
    try:
        subprocess.run(cmd, cwd=f"{SRC}/platos_key", check=True)
    finally:
        volume.commit()


@app.function(image=image, gpu="H100", volumes={VOL: volume}, secrets=[modal.Secret.from_name("halo-keys")],
              timeout=4 * 3600)
def sweep(runs: str, data: str = "data/eval/dev.jsonl", seeds: str = "0", general_panel: bool = False) -> None:
    """Score every saved checkpoint of each run: results under pk-eval/<run>-<step>-<data stem>/."""
    stem = Path(data).stem
    for run in runs.split(","):
        for ckpt in _checkpoints(run):
            tag = f"{run}-{ckpt.name.split('-')[1]}"
            for seed in seeds.split(","):
                out = f"{VOL}/pk-eval/{tag}-{stem}/seed{seed}.json"
                cmd = ["python", "-m", "pk.evaluate", "--model", str(ckpt), "--data", data, "--seed", seed, "--out", out]
                subprocess.run(cmd, cwd=f"{SRC}/platos_key", check=True)
            if general_panel:
                cmd = ["python", "-m", "pk.general", "--model", str(ckpt), "--out", f"{VOL}/pk-general/{tag}.json"]
                subprocess.run(cmd, cwd=f"{SRC}/platos_key", check=True)
            volume.commit()


@app.function(image=image, gpu="H100", volumes={VOL: volume}, secrets=[modal.Secret.from_name("halo-keys")],
              timeout=4 * 3600)
def score(runs: str, datas: str = "data/eval/dev.jsonl,data/eval/donor-only.jsonl", general_panel: bool = True) -> None:
    """Score each run's FINAL checkpoint (or a Hub id) on every data file, and the general panel, in one container.
    Results already on the volume are skipped, so a rerun pays only for what is missing."""
    for run in runs.split(","):
        model = run if "/" in run else str(_final_checkpoint(run))
        tag = run.split("/")[-1].lower() if "/" in run else f"{run}-{model.split('-')[-1]}"
        for data in datas.split(","):
            out = Path(f"{VOL}/pk-eval/{tag}-{Path(data).stem}/seed0.json")
            if not out.exists():
                cmd = ["python", "-m", "pk.evaluate", "--model", model, "--data", data, "--seed", "0", "--out", str(out)]
                subprocess.run(cmd, cwd=f"{SRC}/platos_key", check=True)
                volume.commit()
        out = Path(f"{VOL}/pk-general/{tag}.json")
        if general_panel and not out.exists():
            cmd = ["python", "-m", "pk.general", "--model", model, "--out", str(out)]
            subprocess.run(cmd, cwd=f"{SRC}/platos_key", check=True)
            volume.commit()


@app.function(image=image, cpu=8, memory=32768, volumes={VOL: volume}, timeout=3600)
def cpu_tests(paths: str) -> None:
    """Run CPU pytest files of this checkout in the image (no GPU), then the docs link check."""
    subprocess.run(["python", "-c", "import halo; print('halo from', halo.__file__)"], cwd=SRC, check=True)
    tests = subprocess.run(["python", "-m", "pytest", "-m", "cpu", "-q", "-p", "no:cacheprovider", "-n", "8",
                            *paths.split(",")], cwd=SRC)
    docs = subprocess.run(["bash", "scripts/docs/check_links.sh"], cwd=SRC)
    if tests.returncode or docs.returncode:
        raise SystemExit(f"pytest exit {tests.returncode}, docs check exit {docs.returncode}")


@app.function(image=image, cpu=2, timeout=600)
def lint(paths: str) -> None:
    """ruff check and ruff format --check on paths of this checkout, in the image."""
    files = paths.split(",")
    check = subprocess.run(["ruff", "check", *files], cwd=SRC)
    fmt = subprocess.run(["ruff", "format", "--check", "--diff", *files], cwd=SRC)
    if check.returncode or fmt.returncode:
        raise SystemExit(f"ruff check exit {check.returncode}, ruff format exit {fmt.returncode}")


@app.function(image=image, gpu="H100", memory=65536, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=3600)
def keymap() -> None:
    """Fit the key-alignment maps (pk.keymap) into /mnt/halo/key."""
    try:
        subprocess.run(["python", "-m", "pk.keymap", "--out", f"{VOL}/key"], cwd=f"{SRC}/platos_key", check=True)
    finally:
        volume.commit()


# --- Two counterfactual teachers (pk.twoteach) ---------------------------------------------------------------------

TT = f"{VOL}/twoteach"
TT_RUNS = f"{VOL}/pk-runs/twoteach"


def _logged(cmd: list[str], job: str, cwd: str = SRC) -> None:
    """Run cmd with its output teed to /mnt/halo/logs/<job>.log; commit the Volume either way."""
    log = Path(VOL, "logs", f"{job}.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    print(" ".join(cmd), flush=True)
    try:
        with log.open("a", encoding="utf-8") as fh:
            fh.write("$ " + " ".join(cmd) + "\n")
            proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                print(line, end="", flush=True)
                fh.write(line)
            if proc.wait():
                raise RuntimeError(f"{job}: exit {proc.returncode}; log at logs/{job}.log on halo-runs")
    finally:
        volume.commit()


@app.function(image=image, gpu="H100", memory=65536, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=6 * 3600)
def sft_merged(config: str, name: str, merged: str, overrides: str = "") -> str:
    """LoRA SFT with this checkout's Halo, then the final adapter merged into a standalone model at `merged`."""
    if Path(merged, "config.json").exists():
        return merged
    for d in ("hf/datasets", "tmp", "checkpoints"):
        Path(VOL, d).mkdir(parents=True, exist_ok=True)
    _logged(["python", "-m", "pk.datacheck", f"{SRC}/{config}"], name, cwd=f"{SRC}/platos_key")
    if not _checkpoints(name):
        _logged(["halo", "launch", "sft", f"{SRC}/{config}", "--root", SRC, "-n", "1",
                 f"--output_dir={VOL}/checkpoints/{name}", *shlex.split(overrides)], name)
    _logged(["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(_final_checkpoint(name)),
             "--output_dir", merged], name)
    return merged


@app.function(image=image, gpu="L40S", memory=65536, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=2 * 3600)
def tt_score(model: str, tag: str, donor: str = "") -> str:
    volume.reload()  # the checkpoint was committed by another container
    out = f"{TT_RUNS}/score-{tag}.json"
    if not Path(out).exists():
        cmd = ["python", "-m", "pk.twoteach", "score", "--model", model, "--items", f"{TT}/eval.jsonl", "--out", out]
        _logged(cmd + (["--donor", donor] if donor else []), f"tt-score-{tag}", cwd=f"{SRC}/platos_key")
    return out


@app.function(image=image, cpu=2, volumes={VOL: volume}, timeout=12 * 3600)
def tt_student(side: str, seed: int, teacher: str, variant: str = "", overrides: str = "") -> str:
    """variant names a student recipe that differs from tt-student.yaml by `overrides`."""
    tag = f"student{variant}-{side}-s{seed}"
    name = f"tt-{tag}"
    if not _checkpoints(name):
        train.remote("platos_key/configs/tt-student.yaml", name,
                     f"--teacher_model={teacher} --seed={seed} --run_name={name} {overrides}")
        volume.reload()
    return tt_score.remote(str(_final_checkpoint(name)), tag)


@app.function(image=image, cpu=2, volumes={VOL: volume}, timeout=20 * 3600)
def twoteach(seeds: str = "0,1", variant: str = "", overrides: str = "") -> None:
    """The whole two-teacher experiment, resumable: data, both teachers, base and teacher scores, test-time swaps,
    students per side and seed, then pk.twoteach report into pk-runs/twoteach on the Volume. A variant (e.g. "-w4"
    with overrides "--key_alignment_weight=4") trains its own students beside the first recipe's."""
    if not Path(TT, "eval.jsonl").exists():
        _logged(["python", "-m", "pk.twoteach", "data", "--out", TT], "tt-data", cwd=f"{SRC}/platos_key")
    base_student, base_teacher = "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-8B-Base"
    calls = [tt_score.spawn(base_student, "base-student"), tt_score.spawn(base_teacher, "base-teacher"),
             tt_score.spawn(base_student, "swap-base", base_teacher),
             tt_student.spawn("base", 0, base_teacher, variant, overrides)]
    teachers = {s: sft_merged.spawn(f"platos_key/configs/tt-teacher-{s}.yaml", f"tt-teacher-{s}", f"{TT}/teacher-{s}")
                for s in "ab"}
    for s, call in teachers.items():
        path = call.get()
        calls += [tt_score.spawn(path, f"teacher-{s}"), tt_score.spawn(base_student, f"swap-{s}", path)]
        calls += [tt_student.spawn(s, int(seed), path, variant, overrides) for seed in seeds.split(",")]
    failed = []
    for c in calls:
        try:
            print("done", c.get(), flush=True)
        except Exception as e:  # one failed arm must not lose the others' report
            failed.append(repr(e))
            print("FAILED", e, flush=True)
    volume.reload()
    _logged(["python", "-m", "pk.twoteach", "report", "--dir", TT_RUNS, "--items", f"{TT}/eval.jsonl"],
            "tt-report", cwd=f"{SRC}/platos_key")
    if failed:
        raise RuntimeError(f"{len(failed)} two-teacher calls failed: {failed}")


@app.function(image=image, cpu=2, volumes={VOL: volume}, timeout=20 * 3600)
def ttdiff(seeds: str = "0", variant: str = "-w4x3-diff", overrides: str = "--key_alignment_weight=4.0 --max_steps=3750",
           alpha: float = 1.0) -> None:
    """Two-teacher students on differential targets, h_S0 + alpha s R (h_T1 - h_T0), from both taught teachers and the
    untaught 8B (pk.keycache), through the single pass; then the pk.twoteach report beside every earlier recipe."""
    key_map, rows = f"{VOL}/key/map-pk.pt", f"{TT}/align-rows.jsonl"
    caches = {side: keycache.spawn("differential", f"{VOL}/keycache/tt-diff-{side}.pt",
                                   f"--teacher {TT}/teacher-{side} --base-teacher Qwen/Qwen3-8B-Base --map {key_map} "
                                   f"--rows {rows} --alpha {alpha}") for side in "ab"}
    calls = []
    for side, cache in caches.items():
        path = cache.get()
        calls += [tt_student.spawn(side, int(seed), f"{TT}/teacher-{side}", variant,
                                   f"{overrides} --key_alignment_targets={path} --key_alignment_single_pass=true")
                  for seed in seeds.split(",")]
    for c in calls:
        print("done", c.get(), flush=True)
    volume.reload()
    _logged(["python", "-m", "pk.twoteach", "report", "--dir", TT_RUNS, "--items", f"{TT}/eval.jsonl"],
            "tt-report", cwd=f"{SRC}/platos_key")


# --- Compute-matched capability arms (pk.capcurve) -----------------------------------------------------------------

CAP_ARMS = {"sft": "sft", "kd": "teacher-distill", "sftact": "teacher-distill", "kdact": "teacher-distill",
            "act": "teacher-distill"}


@app.function(image=image, gpu="L40S", volumes={VOL: volume}, secrets=[modal.Secret.from_name("halo-keys")],
              timeout=3600)
def gap_score(model: str, task: str, out: str) -> str:
    volume.reload()  # the checkpoint was committed by another container
    if not Path(out).exists():
        _logged(["python", "-m", "pk.gap", "--model", model, "--tasks", task, "--n", "300", "--out", out],
                f"gap-{Path(out).stem}", cwd=f"{SRC}/platos_key")
    return out


@app.function(image=image, cpu=2, volumes={VOL: volume}, timeout=12 * 3600)
def cap_arm(task: str, arm: str, pair: str, recipe: str = "", extra: str = "") -> list[str]:
    """Train one arm, time it from its checkpoints' save times, and score every checkpoint in parallel. recipe names
    the arm whose config it runs with `extra` overrides (e.g. arm actshuf on recipe act with shuffled targets)."""
    name, recipe = f"cap-{task}-{arm}", recipe or arm
    done = Path(VOL, "checkpoints", name, "timing.json")
    if not done.exists():
        t0 = time.time()
        overrides = f"--run_name={name} {extra}"
        if "act" in recipe:
            overrides += f" --key_alignment_map={VOL}/key/cap-{task}-{pair}.pt"
        train.remote(f"platos_key/configs/cap-{task}-{recipe}.yaml", name, overrides, method=CAP_ARMS[recipe],
                     prose_check=False)
        volume.reload()
        saves = [(int(c.name.split("-")[1]), c.stat().st_mtime) for c in _checkpoints(name)]
        # the median interval: a preemption's restart inflates the one interval it falls in
        per_step = statistics.median((m1 - m0) / (s1 - s0) for (s0, m0), (s1, m1) in zip(saves, saves[1:]))
        s0, m0 = saves[0]
        done.write_text(json.dumps({"seconds_per_step": per_step, "startup_seconds": m0 - t0 - s0 * per_step,
                                    "saves": saves, "gpu": "H100", "pair": pair if "act" in recipe else None,
                                    "extra": extra}))
        volume.commit()
    calls = [gap_score.spawn(str(c), task, f"{VOL}/pk-runs/capcurve/{task}/{arm}-{c.name.split('-')[1]}.json")
             for c in _checkpoints(name)]
    return [c.get() for c in calls]


@app.function(image=image, cpu=2, volumes={VOL: volume}, timeout=3 * 3600)
def timeline(task: str = "reverse", arms: str = "sft,act", pair: str = "30-23", steps: int = 30) -> None:
    """Short profiled runs of capcurve arms (torch.profiler over 6 steps after 12 unprofiled), each read by
    pk.timeline into pk-runs/timeline/<task>-<arm>.json. Nothing is saved."""
    calls = {}
    for arm in arms.split(","):
        name = f"prof-{task}-{arm}"
        trace = Path(VOL, "profiling", name)
        overrides = (f"--run_name={name} --max_steps={steps} --save_strategy=no --enable_torch_profiler=true "
                     f"--profiler_wait=10 --profiler_warmup=2 --profiler_active=6 --profiler_output_dir={trace}")
        if "act" in arm:
            overrides += f" --key_alignment_map={VOL}/key/cap-{task}-{pair}.pt"
        calls[arm] = train.spawn(f"platos_key/configs/cap-{task}-{arm}.yaml", name, overrides,
                                 method=CAP_ARMS[arm], prose_check=False)
    for arm, c in calls.items():
        c.get()
        volume.reload()
        _logged(["python", "-m", "pk.timeline", f"{VOL}/profiling/prof-{task}-{arm}",
                 "--out", f"{VOL}/pk-runs/timeline/{task}-{arm}.json"], f"timeline-{task}-{arm}",
                cwd=f"{SRC}/platos_key")


@app.function(image=image, gpu="L40S", memory=65536, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=3 * 3600)
def keycache(kind: str, out: str, args: str) -> str:
    """pk.keycache against this checkout's Halo (its save and load of the targets file); skipped when out exists."""
    if not Path(out).exists():
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        _logged(["env", f"PYTHONPATH={SRC}", "python", "-m", "pk.keycache", kind, "--out", out, *shlex.split(args)],
                f"keycache-{Path(out).stem}", cwd=f"{SRC}/platos_key")
    return out


def _log_rows(run: str) -> list[dict]:
    """The logged dicts of a run's log/run.log, values as floats where they parse."""
    rows = []
    for line in Path(VOL, "checkpoints", run, "log", "run.log").read_text(encoding="utf-8").splitlines():
        start = line.rfind("{'")
        if start < 0 or "'loss'" not in line[start:]:
            continue
        row = {}
        for key, value in ast.literal_eval(line[start:line.rindex("}") + 1]).items():
            try:
                row[key] = float(value)
            except (TypeError, ValueError):
                row[key] = value
        rows.append(row)
    return rows


@app.function(image=image, gpu="L40S", memory=65536, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=3 * 3600)
def sites(side: str = "a", limit: int = 0) -> None:
    """pk.subspace sites: the taught teacher's answer decodability by prompt site and depth, before any map."""
    tag = f"-limit{limit}" if limit else ""
    _logged(["env", f"PYTHONPATH={SRC}", "python", "-m", "pk.subspace", "sites", "--side", side,
             "--out", f"{VOL}/pk-runs/subspace/sites-{side}{tag}.json", *(["--limit", str(limit)] if limit else [])],
            f"subspace-sites-{side}{tag}", cwd=f"{SRC}/platos_key")
    volume.commit()


# arm: (rows, position, loss, KL temperature)
TT_KD_ARMS = {"kdlast": ("align-rows.jsonl", "last", "kl", 1), "kdall": ("align-rows.jsonl", "all", "kl", 1),
              "kdq": ("question-rows.jsonl", "last", "kl", 1),
              "cmselast": ("align-rows.jsonl", "last", "centered_mse", 1),
              "cmsesuffix": ("align-rows-cmsesuffix.jsonl", "last", "centered_mse", 1),
              "kdsuffix": ("align-rows-cmsesuffix.jsonl", "last", "kl_support", 1),
              "kdsuffix-t8": ("align-rows-cmsesuffix.jsonl", "last", "kl_support", 8),
              "kdsuffix-t16": ("align-rows-cmsesuffix.jsonl", "last", "kl_support", 16)}


@app.function(image=image, gpu="L40S", memory=65536, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=2 * 3600)
def kdinfo() -> None:
    """The question rows, then pk.kdinfo on both row sets: are the teachers' distributions at the supervised position
    informative, and how far is the untrained student from them."""
    if not Path(TT, "question-rows.jsonl").exists():
        _logged(["python", "-m", "pk.kdinfo", "questions", "--out", f"{TT}/question-rows.jsonl"], "kdinfo-questions",
                cwd=f"{SRC}/platos_key")
    for rows, tag in (("align-rows.jsonl", "names"), ("question-rows.jsonl", "questions")):
        out = f"{VOL}/pk-runs/kdinfo/{tag}.json"
        if not Path(out).exists():
            _logged(["python", "-m", "pk.kdinfo", "info", "--rows", f"{TT}/{rows}", "--out", out], f"kdinfo-{tag}",
                    cwd=f"{SRC}/platos_key")
    volume.commit()


@app.function(image=image, cpu=2, volumes={VOL: volume}, timeout=20 * 3600)
def ttkd(arms: str = "kdlast,kdall,kdq", seed: int = 0, steps: int = 3750, weight: float = 4.0,
         general_eval: bool = True) -> None:
    """The logit-KD baseline students beside the w4x3 key-term students: the same init, replay, schedule, steps,
    draw of 32 rows a step and weight, with forward KL to the live taught teacher (pk.kdside) on the arm's rows and
    positions; each scored with pk.twoteach and, unless general_eval is false, pk.general; then the report."""
    calls = []
    for arm in arms.split(","):
        rows, position, loss, temperature = TT_KD_ARMS[arm]
        env = (f"PK_KD_ROWS={TT}/{rows} PK_KD_POSITION={position} PK_KD_LOSS={loss} PK_KD_WEIGHT={weight} "
               f"PK_KD_BATCH=32 PK_KD_TEMPERATURE={temperature}")
        for side in "ab":
            tag = f"student-{arm}-{side}-s{seed}"
            calls.append((tag, ttkd_student.spawn(tag, side, seed, steps, env, general_eval)))
    failed = []
    for tag, call in calls:
        try:
            print("done", tag, call.get(), flush=True)
        except Exception as e:  # one failed arm must not lose the others' report
            failed.append(f"{tag}: {e!r}")
    volume.reload()
    _logged(["python", "-m", "pk.twoteach", "report", "--dir", TT_RUNS, "--items", f"{TT}/eval.jsonl"],
            "tt-report", cwd=f"{SRC}/platos_key")
    if failed:
        raise RuntimeError(f"{len(failed)} KD students failed: {failed}")


@app.function(image=image, cpu=2, volumes={VOL: volume}, timeout=12 * 3600)
def ttkd_student(tag: str, side: str, seed: int, steps: int, env: str, general_eval: bool) -> str:
    name = f"tt-{tag}"
    if not _checkpoints(name) or int(_final_checkpoint(name).name.split("-")[1]) < steps:
        train.remote("platos_key/configs/tt-student-kd.yaml", name,
                     f"--teacher_model={TT}/teacher-{side} --seed={seed} --run_name={name} --max_steps={steps}",
                     module="pk.kdside", env=env)
        volume.reload()
    ckpt = str(_final_checkpoint(name))
    score = tt_score.spawn(ckpt, tag)
    if general_eval:
        general.remote(ckpt, f"tt-{tag}")
    return score.get()


def _two_teacher_models(arms: str, seed: int) -> dict[str, str]:
    """The taught teachers, the base student and each arm's final A and B students, by tag."""
    models = {"teacher-a": f"{TT}/teacher-a", "teacher-b": f"{TT}/teacher-b", "base": "Qwen/Qwen3-1.7B-Base"}
    for arm in arms.split(","):
        for side in "ab":
            models[f"{arm}-{side}"] = str(_final_checkpoint(f"tt-student-{arm}-{side}-s{seed}"))
    return models


@app.function(image=image, gpu="L40S", memory=65536, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=3 * 3600)
def ttcopy(arms: str = "kdlast,cmselast,w4x3", seed: int = 0) -> None:
    """pk.cmse copying: the taught teachers', the base student's and each arm's final students' centered
    last-position logits on the frame rows; contrast copying and readouts by stratum into pk-runs/cmse."""
    volume.reload()
    _logged(["python", "-m", "pk.cmse", "copying", "--states", f"{VOL}/pk-runs/subspace/states.pt",
             "--models", json.dumps(_two_teacher_models(arms, seed)), "--out", f"{VOL}/pk-runs/cmse"],
            "cmse-copying", cwd=f"{SRC}/platos_key")
    volume.commit()


@app.function(image=image, gpu="L40S", cpu=8.0, memory=49152, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=3600)
def ttroute(arms: str = "cmselast,w4x3,kdlast", seed: int = 0, limit: int = 0) -> None:
    """pk.route extract (TRANSFER_THEORY.md section 14, part B): fp32 states, same-state logit Grams and per-layer
    curves at the name alone, the name inside each scored question and the answer position, into pk-runs/route,
    checked against section 14.7's tolerances. limit > 0 is a smoke run on the first entities, in its own directory."""
    volume.reload()
    tag = f"-limit{limit}" if limit else ""
    _logged(["env", f"PYTHONPATH={SRC}", "python", "-m", "pk.route", "extract",
             "--models", json.dumps(_two_teacher_models(arms, seed)), "--entities", f"{TT}/entities.json",
             "--items", f"{TT}/eval.jsonl", "--map", f"{VOL}/key/map-pk.pt", "--out", f"{VOL}/pk-runs/route{tag}",
             "--states", f"{VOL}/pk-runs/subspace/states.pt", "--contrasts", f"{VOL}/pk-runs/cmse/contrasts.pt",
             *(["--limit", str(limit)] if limit else [])], f"route-extract{tag}", cwd=f"{SRC}/platos_key")


@app.function(image=image, gpu="L40S", cpu=4.0, memory=49152, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=1800)
def ttsuffix() -> None:
    """pk.suffix teacher (TRANSFER_THEORY.md section 15.8) for both taught teachers, each built as transfer-v1 built
    it: the 8B base with the side's LoRA adapter merged, the inputs checked against transfer-v1's manifest hashes.
    Outputs in pk-runs/cmse-suffix/teachers."""
    art = _teacher_art()
    manifest = Path(SRC, "platos_key/runs/transfer/manifest.json")  # runs/ is not uploaded; `modal volume put` it
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_bytes(Path(VOL, "pk-runs/cmse-suffix/transfer-manifest.json").read_bytes())
    for side in "ab":
        _logged(["env", f"PYTHONPATH={SRC}", "python", "-m", "pk.suffix", "teacher", "--side", side, "--art", str(art),
                 "--work", f"{VOL}/pk-runs/cmse-suffix/teachers"], f"suffix-teacher-{side}", cwd=f"{SRC}/platos_key")


@app.function(image=image, gpu="L40S", cpu=4.0, memory=49152, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=1800)
def ttstep0(config: str = "configs/comma-s1.yaml", out: str = "comma-s1", seeds: str = "0,1") -> None:
    """pk.cmse step0 (TRANSFER_THEORY.md section 19): both comma side terms at the base student on each seed's step-0
    draw, against each taught teacher built as transfer-v1 built it. Outputs in pk-runs/<out>/step0-s<seed>.json."""
    art = _teacher_art()
    _logged(["env", f"PYTHONPATH={SRC}", "python", "-m", "pk.cmse", "step0", "--config", config, "--art", str(art),
             "--out", f"{VOL}/pk-runs/{out}", "--seeds", seeds], f"step0-{out}", cwd=f"{SRC}/platos_key")


@app.function(image=image, gpu="L40S", cpu=4.0, memory=49152, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=3600)
def ttendpoint(config: str = "configs/endpoint-v1.yaml", out: str = "endpoint") -> None:
    """pk.endpoint run (TRANSFER_THEORY.md section 20): comma logits of both taught teachers, built as transfer-v1 built
    them, of the base student and of the config's final students; sums into pk-runs/<out>."""
    art = _teacher_art()
    _logged(["env", f"PYTHONPATH={SRC}", "python", "-m", "pk.endpoint", "run", "--config", config, "--art", str(art),
             "--checkpoints", f"{VOL}/checkpoints", "--out", f"{VOL}/pk-runs/{out}"], f"endpoint-{out}",
            cwd=f"{SRC}/platos_key")


NAT_CONFIG = "platos_key/configs/natural.yaml"
EOS_CONFIG = "platos_key/configs/eos-repair.yaml"
EOSALL_CONFIG = "platos_key/configs/eos-all.yaml"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


@app.function(image=image, gpu="L40S", cpu=4.0, memory=49152, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=1800)
def natteacher() -> None:
    """pk.natural teacher (TRANSFER_THEORY.md section 18): the 8B's passes behind the natural-facts suffix and weight,
    once the checkout's copies of F's rows and map match the volume's files F trained on. Outputs in pk-runs/natural."""
    cfg = yaml.safe_load(Path(SRC, NAT_CONFIG).read_text(encoding="utf-8"))
    for local, on_volume in ((cfg["recipe"]["rows"], "key/align-rows.jsonl"), (cfg["recipe"]["map"], "key/map-pk.pt")):
        if _sha256(Path(SRC, "platos_key", local)) != _sha256(Path(VOL, on_volume)):
            raise RuntimeError(f"platos_key/{local} is not the volume's {on_volume}, the file F trained on")
    _logged(["env", f"PYTHONPATH={SRC}", "python", "-m", "pk.natural", "teacher", "--work", f"{VOL}/pk-runs/natural"],
            "natural-teacher", cwd=f"{SRC}/platos_key")


def _checked_replay(sha256: str) -> None:
    if _sha256(Path(VOL, "key", "train-key-replay.jsonl")) != sha256:
        raise RuntimeError("the volume's key/train-key-replay.jsonl is not F's replay file: modal volume put "
                           "platos_key/data/train/train-key-replay.jsonl there")


def _natural_arm(arm: str, weight: float | None = None) -> tuple[str, dict, str]:
    """``(PK_KD_* env, the arm's spec, training config)`` for a natural-facts arm, at `weight` or natural.yaml's frozen
    one, after checking natural.yaml's frozen rows files and F's replay copy on the volume."""
    cfg = yaml.safe_load(Path(SRC, NAT_CONFIG).read_text(encoding="utf-8"))
    frozen, spec = cfg["frozen"], cfg["arms"][arm]
    if frozen["weight"] is None or frozen["rows"] is None:
        raise RuntimeError("natural.yaml's frozen block is empty: run pk.natural select, rows and calibrate first")
    _checked_replay(cfg["recipe"]["replay_sha256"])
    files = {}
    for side in ("student", "partners"):
        files[side] = Path(SRC, "platos_key", frozen["rows"][side]["file"])
        if _sha256(files[side]) != frozen["rows"][side]["sha256"]:
            raise RuntimeError(f"{files[side]} is not the rows file natural.yaml froze")
    env = (f"PK_KD_ROWS={files['student']} PK_KD_POSITION=last PK_KD_LOSS={cfg['loss']['kind']} "
           f"PK_KD_WEIGHT={weight or frozen['weight']} PK_KD_BATCH={cfg['recipe']['batch']}")
    if spec.get("partners"):
        env += f" PK_KD_TEACHER_ROWS={files['partners']}"
    return env, spec, cfg["recipe"]["training_config"]


@app.function(image=image, gpu="H100", volumes={VOL: volume}, secrets=[modal.Secret.from_name("halo-keys")],
              timeout=6 * 3600)
def natural(arm: str, smoke: bool = False) -> None:
    """One natural-facts arm (TRANSFER_THEORY.md section 18): F's recipe, configs/key-nat.yaml, with pk.kdside's output
    term at natural.yaml's frozen suffix and weight, on the frozen rows files after checking their hashes; the shuffled
    teacher reads the partner rows. smoke: three steps, nothing saved."""
    env, spec, config = _natural_arm(arm)
    name = spec["name"] + ("-smoke" if smoke else "")
    overrides = f"--teacher_model={spec['teacher']} --run_name={name}"
    if smoke:
        overrides += " --max_steps=3 --logging_steps=1 --save_strategy=no --eval_strategy=no"
    train.local(f"platos_key/{config}", name, overrides, module="pk.kdside", env=env)


def _hub_snapshots() -> dict[str, list[str]]:
    """The cached revisions of the student and teacher the volume's HF cache holds, recorded beside a run."""
    hub = Path(VOL, "hf", "hub")
    return {repo: sorted(p.name for p in Path(hub, f"models--Qwen--{repo}", "snapshots").glob("*"))
            for repo in ("Qwen3-1.7B-Base", "Qwen3-8B-Base")}


@app.function(image=image, gpu="H100", volumes={VOL: volume}, secrets=[modal.Secret.from_name("halo-keys")],
              timeout=6 * 3600)
def eosrepair(arm: str, config: str = EOS_CONFIG) -> None:
    """One arm of an EOS repair (TRANSFER_THEORY.md sections 22 and 25): the arm's own recipe through pk.eosrepair,
    which removes the terminal EOS's cross-entropy on the config's target kinds and checks its first batch and first
    log against the original run's, from the base initialization. The natural arms take natural.yaml's side term as
    before; an arm's `overrides` (section 25's predeclared checkpoints) follow its run name."""
    cfg = yaml.safe_load(Path(SRC, config).read_text(encoding="utf-8"))
    spec = cfg["arms"][arm]
    _checked_replay(cfg["replay"]["sha256"])
    env = f"PK_EOS_CONFIG={SRC}/{config} PK_EOS_ARM={arm}"
    overrides = f"--run_name={spec['name']} {spec.get('overrides', '')}".strip()
    if spec.get("natural_arm"):
        kd_env, nat_spec, _ = _natural_arm(spec["natural_arm"])
        env += f" {kd_env}"
        overrides += f" --teacher_model={nat_spec['teacher']}"
    # Beside the run, not in it: the trainer refuses an output directory that holds anything but checkpoints.
    record = Path(VOL, "eos-repair", f"{spec['name']}-provenance.json")
    record.parent.mkdir(parents=True, exist_ok=True)
    misplaced = Path(VOL, "checkpoints", spec["name"], "provenance.json")
    if misplaced.exists():
        misplaced.rename(record.with_name(f"{spec['name']}-provenance-first-launch.json"))
    record.write_text(json.dumps({"arm": arm, "env": env, "overrides": overrides,
                                  "replay_sha256": cfg["replay"]["sha256"], "snapshots": _hub_snapshots()},
                                 indent=1), encoding="utf-8")
    volume.commit()
    train.local(f"platos_key/{spec['training_config']}", spec["name"], overrides, module="pk.eosrepair", env=env)


NAMES_CONFIG = "platos_key/configs/names.yaml"
NAMES = f"{VOL}/names"


def _names_config() -> dict:
    """names.yaml, after checking the mounted background, the raw name rows and the volume's map against it."""
    cfg = yaml.safe_load(Path(SRC, NAMES_CONFIG).read_text(encoding="utf-8"))
    for path, sha in ((Path(SRC, "platos_key", cfg["train"]["file"]), cfg["train"]["sha256"]),
                      (Path(SRC, "platos_key", cfg["rows_raw"]["file"]), cfg["rows_raw"]["sha256"]),
                      (Path(SRC, "platos_key", cfg["swap_rows_raw"]["file"]), cfg["swap_rows_raw"]["sha256"]),
                      (Path(VOL, "key", "map-pk.pt"), cfg["map_sha256"])):
        if _sha256(path) != sha:
            raise RuntimeError(f"{path} is not the file names.yaml records")
    return cfg


@app.function(image=image, gpu="L40S", memory=65536, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=3600)
def namesprep(rows: str = "rows_raw", folder: str = NAMES) -> None:
    """The name rows every names arm draws (pk.namelist filter) and the key arm's cached targets (pk.keycache)."""
    cfg = _names_config()
    Path(folder).mkdir(parents=True, exist_ok=True)
    env = ["env", f"PYTHONPATH={SRC}", "python", "-m"]
    _logged([*env, "pk.namelist", "filter", cfg[rows]["file"], folder], "names-filter", cwd=f"{SRC}/platos_key")
    _logged([*env, "pk.keycache", "absolute", "--teacher", "Qwen/Qwen3-8B-Base", "--map", f"{VOL}/key/map-pk.pt",
             "--rows", f"{folder}/align-rows.jsonl", "--out", f"{folder}/targets.pt"], "names-targets",
            cwd=f"{SRC}/platos_key")


@app.function(image=image, gpu="H100", volumes={VOL: volume}, secrets=[modal.Secret.from_name("halo-keys")],
              timeout=6 * 3600)
def names(arm: str) -> None:
    """One arm of the named-entity comparison (TRANSFER_THEORY.md section 28) through pk.eosrepair: the key term on
    cached targets, a logit term (pk.kdside), or the background alone."""
    volume.reload()
    _names_arm(arm)


def _names_arm(arm: str, steps: int = 0, suffix: str = "") -> None:
    """steps: stop there and save nothing, for a timing under the arm's name and `suffix`."""
    cfg = _names_config()
    spec = cfg["arms"][arm]
    spec["name"] += suffix
    folder = f"{NAMES}/{spec['folder']}" if "folder" in spec else NAMES
    env, overrides = f"PK_EOS_CONFIG={SRC}/{NAMES_CONFIG} PK_EOS_ARM={arm}", f"--run_name={spec['name']}"
    if "key_weight" in spec:
        overrides += (f" --key_alignment_weight={spec['key_weight']} --key_alignment_map={VOL}/key/map-pk.pt"
                      f" --key_alignment_dataset={folder}/align-rows.jsonl --key_alignment_targets={folder}/targets.pt"
                      f" --key_alignment_batch_size={cfg['batch']}")
    if "kd" in spec:
        kd = spec["kd"]
        env += (f" PK_KD_ROWS={NAMES}/{kd['rows']} PK_KD_POSITION={kd['position']} PK_KD_LOSS={kd['loss']}"
                f" PK_KD_TEMPERATURE={kd['temperature']} PK_KD_WEIGHT={kd['weight']} PK_KD_BATCH={cfg['batch']}")
    if spec.get("short"):
        overrides += " --gradient_checkpointing=false --eval_strategy=no --save_steps=3116 --save_total_limit=1"
    if "seed" in spec:
        overrides += f" --seed={spec['seed']}"
    if steps:
        overrides += f" --max_steps={steps} --save_strategy=no"
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                         check=True).stdout.strip()
    files = {f.name: _sha256(f) for f in sorted(Path(NAMES).glob("*")) if f.is_file() and f.suffix in (".jsonl", ".pt")}
    Path(NAMES, f"{spec['name']}-provenance.json").write_text(
        json.dumps({"arm": arm, "spec": spec, "env": env, "overrides": overrides, "gpu": gpu, "files": files,
                    "snapshots": _hub_snapshots()}, indent=1), encoding="utf-8")
    volume.commit()
    train.local(f"platos_key/{cfg['training_config']}", spec["name"], overrides, module="pk.eosrepair", env=env,
                prose_check=not steps)


@app.function(image=image, gpu="H100", volumes={VOL: volume}, timeout=2 * 3600)
def reproduce(name: str) -> None:
    """The submission's own commands on the data folder at /mnt/halo/publish/dataset (pk.publish): reproduce.sh, then
    score.sh on the model it trained. Launch it from a clean checkout."""
    data, out = Path(VOL, "publish", "dataset"), Path(VOL, "checkpoints", name)
    start = time.time()
    try:
        _logged(["bash", f"{SRC}/platos_key/reproduce.sh", str(out), str(data / "training")], f"{name}-train")
        trained = time.time()
        model = out / "model"
        _logged(["env", f"PK_DATA={data}", "bash", f"{SRC}/platos_key/score.sh", str(model), "0"], f"{name}-score")
        print(json.dumps({"training": round(trained - start), "scoring": round(time.time() - trained),
                          "sha256": _sha256(model / "model.safetensors")}), flush=True)
    finally:
        volume.commit()


@app.function(image=image, gpu="H100", memory=65536, volumes={VOL: volume}, timeout=2 * 3600)
def speed(args: str = "") -> None:
    """Time the submission's recipe against ordinary distillation (pk.speed), into /mnt/halo/pk-runs/speed."""
    out = Path(VOL, "pk-runs", "speed", "speed.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    _logged(["env", f"PYTHONPATH={SRC}:{SRC}/platos_key", "HF_HUB_OFFLINE=1", "python", "-m", "pk.speed", "--out",
             str(out), *shlex.split(args)], "speed", cwd=f"{VOL}/publish/dataset/training")


@app.function(image=image, gpu="H100", volumes={VOL: volume}, secrets=[modal.Secret.from_name("halo-keys")],
              timeout=3 * 3600)
def namesinarow(arms: str) -> None:
    """Arms of the named-entity comparison one after another in one container, so their times compare: arm, or
    arm:steps for a timing run cut short."""
    volume.reload()
    for k, entry in enumerate(arms.split(",")):
        arm, _, steps = entry.partition(":")
        start = time.time()
        _names_arm(arm, int(steps or 0), f"-t{k}" if steps else "")
        print(json.dumps({"arm": entry, "seconds": round(time.time() - start, 1)}), flush=True)


@app.function(image=image, gpu="L40S", memory=49152, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=3600)
def stopprobe(arm: str = "f", out: str = "eos-all/probes") -> None:
    """pk.stopprobe (TRANSFER_THEORY.md section 25) on eos-all.yaml's probe file, after its hash: the base, F and the
    sentence-repaired F, and the all-EOS arm at each predeclared checkpoint, into pk-runs/<out>."""
    volume.reload()
    cfg = yaml.safe_load(Path(SRC, EOSALL_CONFIG).read_text(encoding="utf-8"))
    probes = cfg["probes"]
    if _sha256(Path(SRC, "platos_key", probes["file"])) != probes["sha256"]:
        raise RuntimeError(f"{probes['file']} is not the probe file eos-all.yaml froze")
    name = cfg["arms"][arm]["name"]
    saved = {int(c.name.split("-")[1]): c for c in _checkpoints(name)}
    if sorted(saved) != cfg["checkpoints"]:
        raise RuntimeError(f"{name} holds checkpoints {sorted(saved)}, not the predeclared {cfg['checkpoints']}")
    specs = [f"{tag}={m if '/' in m else _final_checkpoint(m)}" for tag, m in probes["models"].items()]
    specs += [f"{arm}-eosall-{step}={saved[step]}" for step in cfg["checkpoints"]]
    _logged(["env", f"PYTHONPATH={SRC}", "python", "-m", "pk.stopprobe", "run", f"{VOL}/pk-runs/{out}", *specs],
            f"stopprobe-{arm}", cwd=f"{SRC}/platos_key")


@app.function(image=image, gpu="L40S", cpu=4.0, memory=65536, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=3600)
def copying(runs: str = "key-f,key-a,key-nat,key-natself,key-natshuf", out: str = "copying") -> None:
    """pk.copying features (TRANSFER_THEORY.md section 23): the 8B, the base student and each run's final checkpoint
    on the copying sets' comma rows, into pk-runs/<out>, with each checkpoint's weight hashes and the cached revisions.
    A run already saved there is skipped."""
    volume.reload()
    models = {run.removeprefix("key-"): _final_checkpoint(run) for run in runs.split(",")}
    record = Path(VOL, "pk-runs", out, "models.json")
    record.parent.mkdir(parents=True, exist_ok=True)
    known = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
    known |= {"snapshots": _hub_snapshots(),
              **{tag: {"path": str(p), "weights": {f.name: _sha256(f) for f in sorted(p.glob("*.safetensors"))}}
                 for tag, p in models.items()}}
    record.write_text(json.dumps(known, indent=1), encoding="utf-8")
    specs = ["teacher=Qwen/Qwen3-8B-Base", "base=Qwen/Qwen3-1.7B-Base", *(f"{t}={p}" for t, p in models.items())]
    _logged(["env", f"PYTHONPATH={SRC}", "python", "-m", "pk.copying", "features", f"{VOL}/pk-runs/{out}", *specs],
            f"copying-{out}", cwd=f"{SRC}/platos_key")


ANCHOR_CONFIG = "platos_key/configs/anchor.yaml"
ANCHOR_WORK = f"{VOL}/pk-runs/anchor"


@app.function(image=image, gpu="H100", memory=65536, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=3600)
def anchormeans() -> None:
    """pk.anchor means (TRANSFER_THEORY.md section 24): the frozen frame means of the 8B's and the base student's
    centered comma logits over F's alignment rows, their checks, step 0's terms and the gradient record, into
    pk-runs/anchor."""
    nat = yaml.safe_load(Path(SRC, NAT_CONFIG).read_text(encoding="utf-8"))
    _checked_replay(nat["recipe"]["replay_sha256"])
    _logged(["env", f"PYTHONPATH={SRC}", "python", "-m", "pk.anchor", "means", ANCHOR_WORK,
             "--replay", f"{VOL}/key/train-key-replay.jsonl"], "anchor-means", cwd=f"{SRC}/platos_key")


@app.function(image=image, gpu="H100", volumes={VOL: volume}, secrets=[modal.Secret.from_name("halo-keys")],
              timeout=6 * 3600)
def anchored(arm: str, config: str = ANCHOR_CONFIG) -> None:
    """One arm of a mean-anchored comparison (TRANSFER_THEORY.md sections 24 and 26): its natural arm's recipe and rows
    through pk.kdside, at the config's weight or natural.yaml's, with the target anchored on the frozen frame means
    after checking the anchor's hash. An arm with no frozen step-0 value (the self control) keeps the plain target."""
    cfg = yaml.safe_load(Path(SRC, config).read_text(encoding="utf-8"))
    frozen, spec = cfg["frozen"], cfg["arms"][arm]
    if frozen["anchor"] is None or frozen["step0"] is None:
        raise RuntimeError("anchor.yaml's frozen block is empty: run ::anchormeans and freeze its values first")
    anchor = Path(ANCHOR_WORK, "anchor.pt")
    if _sha256(anchor) != frozen["anchor"]["sha256"]:
        raise RuntimeError(f"{anchor} is not the anchor anchor.yaml froze")
    env, nat_spec, recipe = _natural_arm(spec["natural_arm"], cfg.get("weight"))
    if arm in frozen["step0"]:
        env += f" PK_KD_ANCHOR={anchor} PK_KD_ANCHOR_STEP0={frozen['step0'][arm]}"
    overrides = f"--teacher_model={nat_spec['teacher']} --run_name={spec['name']}"
    # Beside the run, not in it: the trainer refuses an output directory that holds anything but checkpoints.
    Path(ANCHOR_WORK, f"{spec['name']}-provenance.json").write_text(json.dumps(
        {"arm": arm, "env": env, "overrides": overrides, "config": recipe, "anchor_sha256": frozen["anchor"]["sha256"],
         "snapshots": _hub_snapshots()}, indent=1), encoding="utf-8")
    volume.commit()
    train.local(f"platos_key/{recipe}", spec["name"], overrides, module="pk.kdside", env=env)


def _teacher_art() -> Path:
    """transfer-v1's artifacts directory, linked to the volume: the states, the two-teacher data and each taught
    teacher's final adapter."""
    volume.reload()
    art = Path("/tmp/art")
    art.mkdir(parents=True, exist_ok=True)
    links = {"states.pt": f"{VOL}/pk-runs/subspace/states.pt", "twoteach": TT,
             **{f"tt-teacher-{s}": str(_final_checkpoint(f"tt-teacher-{s}")) for s in "ab"}}
    for name, target in links.items():
        (art / name).symlink_to(target)
    return art


@app.function(image=image, gpu="L40S", cpu=4.0, memory=24576, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=720)
def ttinterchange(arms: str = "w4x3,cmselast", seed: int = 0, limit: int = 0,
                  config: str = "configs/interchange-v1.yaml", out: str = "interchange") -> None:
    """pk.interchange run (TRANSFER_THEORY.md section 15): name-token interchange patching of each arm's A and B
    students in fp32, into pk-runs/<out>, checked against section 15.5's tolerances. limit > 0 is the smoke run on the
    first aligned entities, with a throughput probe, in its own directory."""
    volume.reload()
    tag = f"-limit{limit}" if limit else ""
    students = {t: p for t, p in _two_teacher_models(arms, seed).items() if t[:-2] in arms.split(",")}
    reference = {t: f"{TT_RUNS}/score-student-{t}-s{seed}.json" for t in students}
    _logged(["env", f"PYTHONPATH={SRC}", "python", "-m", "pk.interchange", "--config", config, "run",
             "--models", json.dumps(students), "--reference", json.dumps(reference), "--items", f"{TT}/eval.jsonl",
             "--out", f"{VOL}/pk-runs/{out}{tag}", *(["--limit", str(limit), "--probe"] if limit else [])],
            f"{out}{tag}", cwd=f"{SRC}/platos_key")


@app.function(image=image, gpu="L40S", memory=65536, volumes={VOL: volume},
              secrets=[modal.Secret.from_name("halo-keys")], timeout=3 * 3600)
def subspace(limit: int = 0) -> None:
    """pk.subspace on the two-teacher models: the states and Fisher pullbacks, then the report. limit > 0 is a smoke
    check on the first entities, written beside the full run's files."""
    tag = f"-limit{limit}" if limit else ""
    states, out = f"{VOL}/pk-runs/subspace/states{tag}.pt", f"{VOL}/pk-runs/subspace/report{tag}.json"
    env = ["env", f"PYTHONPATH={SRC}", "python", "-m", "pk.subspace"]
    if not Path(states).exists():
        _logged([*env, "states", "--out", states, *(["--limit", str(limit)] if limit else [])],
                f"subspace-states{tag}", cwd=f"{SRC}/platos_key")
        volume.commit()
    qstates = f"{VOL}/pk-runs/subspace/qstates{tag}.pt"
    if not Path(qstates).exists():
        _logged([*env, "qstates", "--out", qstates, *(["--limit", str(limit)] if limit else [])],
                f"subspace-qstates{tag}", cwd=f"{SRC}/platos_key")
        volume.commit()
    _logged([*env, "report", "--states", states, "--qstates", qstates, "--out", out], f"subspace-report{tag}",
            cwd=f"{SRC}/platos_key")
    volume.commit()


@app.function(image=image, cpu=2, volumes={VOL: volume}, timeout=12 * 3600)
def capcontrols(task: str = "reverse", pair: str = "30-23") -> None:
    """The two integrity arms of the act recipe through the single pass: actmatch, its targets deranged only among
    key rows of the same answer cut (each target keeps its position's role, loses its problem); actnopre, only the
    key rows that show none of the last example's answer (no gold prefix of the target problem)."""
    key_map, rows = f"{VOL}/key/cap-{task}-{pair}.pt", f"{VOL}/captask/{task}/key-rows.jsonl"
    noprefix = f"{VOL}/captask/{task}/key-rows-noprefix.jsonl"
    if not Path(noprefix).exists():
        _logged(["python", "-m", "pk.capcurve", "noprefix", "--task", task, "--rows", rows, "--out", noprefix],
                f"noprefix-{task}", cwd=f"{SRC}/platos_key")
        volume.commit()
    matched = keycache.spawn("shuffled", f"{VOL}/keycache/{task}-matched.pt",
                             f"--source {VOL}/keycache/{task}-absolute.pt --map {key_map} --rows {rows} --match-cut")
    nopre = keycache.spawn("absolute", f"{VOL}/keycache/{task}-noprefix-absolute.pt",
                           f"--teacher Qwen/Qwen3-8B-Base --map {key_map} --rows {noprefix}")
    single = "--key_alignment_single_pass=true"
    arms = [cap_arm.spawn(task, "actmatch", pair, "act", f"--key_alignment_targets={matched.get()} {single}"),
            cap_arm.spawn(task, "actnopre", pair, "act", f"--key_alignment_targets={nopre.get()} {single} "
                                                         f"--key_alignment_dataset={noprefix}")]
    for arm in arms:
        arm.get()


@app.function(image=image, cpu=2, volumes={VOL: volume}, timeout=4 * 3600)
def singlepass(task: str = "reverse", pair: str = "30-23", steps: int = 150) -> None:
    """Cached targets and the single pass against the two-pass term on the reverse act arm: the absolute and shuffled
    target files, then four short arms with efficiency metrics (two-pass from the live teacher, two-pass from the
    file, single pass from the file, and the same rows with no term), summarized into pk-runs/singlepass/<task>.json."""
    key_map, rows = f"{VOL}/key/cap-{task}-{pair}.pt", f"{VOL}/captask/{task}/key-rows.jsonl"
    absolute = keycache.remote("absolute", f"{VOL}/keycache/{task}-absolute.pt",
                               f"--teacher Qwen/Qwen3-8B-Base --map {key_map} --rows {rows}")
    keycache.remote("shuffled", f"{VOL}/keycache/{task}-shuffled.pt",
                    f"--source {absolute} --map {key_map} --rows {rows} --seed 0")
    common = (f"--max_steps={steps} --save_strategy=no --logging_steps=10 --enable_efficiency_metrics=true "
              f"--key_alignment_map={key_map}")
    arms = {
        "twopass-live": ("cap-reverse-act", common),
        "twopass-cached": ("cap-reverse-act", f"{common} --key_alignment_targets={absolute}"),
        "single-cached": ("cap-reverse-act",
                          f"{common} --key_alignment_targets={absolute} --key_alignment_single_pass=true"),
        "ce-only": ("sp-replay-ce", f"--max_steps={steps} --save_strategy=no --logging_steps=10 "
                                    f"--enable_efficiency_metrics=true"),
    }
    calls = {}
    for arm, (config, overrides) in arms.items():
        name = f"sp-{task}-{arm}"
        calls[arm] = (name, train.spawn(f"platos_key/configs/{config}.yaml", name, f"--run_name={name} {overrides}",
                                        prose_check=False))
    summary = {"task": task, "pair": pair, "steps": steps, "arms": {}}
    for arm, (name, call) in calls.items():
        call.get()
        volume.reload()
        logged = _log_rows(name)
        later = [r for r in logged if r.get("step_time_seconds") and logged.index(r) >= 2]  # past compile and warm-up
        summary["arms"][arm] = {"log": logged,
                                "median_step_time": statistics.median(r["step_time_seconds"] for r in later) if later else None}
    out = Path(VOL, "pk-runs", "singlepass", f"{task}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    volume.commit()
    print(json.dumps({a: v["median_step_time"] for a, v in summary["arms"].items()}, indent=1))


@app.function(image=image, cpu=2, volumes={VOL: volume}, timeout=20 * 3600)
def capcurve(task: str = "mult", arms: str = "sft,kd,sftact,kdact,act") -> None:
    """Data, the layer pair the capswap gate picked (waits for its result), every arm in parallel, then the report."""
    data = Path(VOL, "captask", task)
    if not (data / "train.jsonl").exists():
        _logged(["python", "-m", "pk.capcurve", "data", "--task", task, "--out", str(data)], f"capcurve-{task}-data",
                cwd=f"{SRC}/platos_key")
    gate = Path(VOL, "pk-runs", "capswap", f"{task}.json")
    while not gate.exists():
        time.sleep(60)
        volume.reload()
    picked = subprocess.run(["python", "-m", "pk.capcurve", "pick", "--capswap", str(gate)], cwd=f"{SRC}/platos_key",
                            capture_output=True, text=True, check=True).stdout.split()
    pair = f"{picked[0]}-{picked[1]}"
    print(f"layer pair {pair}: the gate {picked[2]}", flush=True)
    calls = {arm: cap_arm.spawn(task, arm, pair) for arm in arms.split(",")}
    failed = []
    for arm, c in calls.items():
        try:
            c.get()
        except Exception as e:  # one failed arm must not lose the others' report
            failed.append(f"{arm}: {e!r}")
    volume.reload()
    _logged(["python", "-m", "pk.capcurve", "report", "--dir", f"{VOL}/pk-runs/capcurve/{task}",
             "--checkpoints", f"{VOL}/checkpoints", "--prefix", f"cap-{task}-",
             "--base", f"{VOL}/pk-runs/phase0/gap-qwen3-1.7b-base.json"], f"capcurve-{task}-report",
            cwd=f"{SRC}/platos_key")
    if failed:
        raise RuntimeError(f"failed arms: {failed}")
