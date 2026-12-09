from __future__ import annotations
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.experiments import phase2

PY = str(ROOT / ".venv311/bin/python")
LOGS = ROOT / "results_oecd/logs/phase2"
MAX_PARALLEL = int(sys.argv[1]) if len(sys.argv) > 1 else 3
EXISTING = {20, None}


def status(message: str) -> None:
    with open(LOGS / "status.txt", "a") as handle:
        stamp = datetime.now().astimezone()
        handle.write(f"{stamp:%F %T} {message}\n")


def launch(country: str, window, families: str, threads: int) -> subprocess.Popen:
    regime = phase2.regime_name(window)
    env = dict(os.environ)
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        env[key] = str(threads)
    env["HF_HUB_OFFLINE"] = env["TRANSFORMERS_OFFLINE"] = "1"
    log = open(LOGS / f"{country}_{regime}.log", "a")
    return subprocess.Popen(
        [
            PY,
            "-m",
            "src.experiments.run_backtest",
            "--config",
            str(phase2.config_path(country, window)),
            "--stage",
            "backtest",
            "--families",
            families,
        ],
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )


def run_all(jobs: list[tuple], families: str, parallel: int, threads: int) -> int:
    pending, running, failed = (list(jobs), {}, 0)
    while pending or running:
        while pending and len(running) < parallel:
            job = pending.pop(0)
            running[job] = launch(*job, families, threads)
            status(f"start {job[0]} {phase2.regime_name(job[1])}")
        time.sleep(5)
        for job, process in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            del running[job]
            failed += code != 0
            status(
                f"{('done' if code == 0 else f'FAILED({code})')} {job[0]} {phase2.regime_name(job[1])}"
            )
    return failed


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    cfg = phase2.settings()
    names = phase2.countries(cfg)
    cheap = [(c, w) for w in cfg["windows"] if w in EXISTING for c in names]
    heavy = [(c, w) for w in cfg["windows"] if w not in EXISTING for c in names]
    status(f"phase 2 run: {len(cheap)} cheap, {len(heavy)} heavy jobs")
    failed = run_all(cheap, "econ,fill", parallel=6, threads=2)
    failed += run_all(heavy, "econ,fill,tsfm", MAX_PARALLEL, threads=5)
    status("pooled bridge start")
    code = subprocess.call(
        [PY, "-m", "src.experiments.phase2", "pooled"],
        cwd=ROOT,
        stdout=open(LOGS / "pooled.log", "a"),
        stderr=subprocess.STDOUT,
    )
    failed += code != 0
    status(f"ALL DONE, {failed} failed")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
