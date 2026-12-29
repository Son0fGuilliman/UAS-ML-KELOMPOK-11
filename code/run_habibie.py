"""Bangun ulang hasil Habibie dari dua ZIP resmi dengan log per tahap."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

CODE = Path(__file__).resolve().parent
BASE = CODE.parent.parent


def execute(args):
    out, src = args.out.resolve(), args.data.resolve()
    if out.is_relative_to(CODE.parent) or out.is_relative_to(src) or src.is_relative_to(out):
        raise ValueError("Pisahkan folder hasil dari repo dan data")
    inputs = [src/f"{name}_Mahasiswa.zip" for name in ("Fraud", "Segmentasi")]
    logs = out/"logs"
    logs.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    status = out/"pipeline.json"
    data = dict(passed=False, seed=42, python=platform.python_version(), system=platform.platform(),
                parallel=args.parallel, versions={}, inputs={}, steps={})
    status.write_text(json.dumps(data), encoding="utf-8")
    for line in (CODE/"requirements.txt").read_text(encoding="utf-8-sig").splitlines():
        name, pin = line.strip().split("==")
        data["versions"][name] = version(name)
        if version(name) != pin:
            raise RuntimeError(f"{name} perlu versi {pin}")
    for path in inputs:
        with path.open("rb") as f:
            data["inputs"][path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1", POLARS_MAX_THREADS="4",
               OMP_NUM_THREADS="6", OPENBLAS_NUM_THREADS="3")
    common = ["--fraud", inputs[0], "--segment", inputs[1], "--output", out/"skema.json",
              "--audit-dir", out/"audit_fraud", "--features-dir", out/"features_fraud",
              "--comparison-dir", out/"comparison", "--segment-dir", out/"segment",
              "--represent-dir", out/"representations"]

    def run(name, command):
        print("Mulai", name, flush=True)
        tick = time.perf_counter()
        log = logs/(name+".log")
        with log.open("w", encoding="utf-8") as handle:
            result = subprocess.run([sys.executable, "-B", "-u", *command], cwd=CODE.parent, env=env,
                                    stdout=handle, stderr=subprocess.STDOUT)
        data["steps"][name] = dict(seconds=round(time.perf_counter()-tick, 2), code=result.returncode)
        if result.returncode:
            raise RuntimeError(f"Gagal pada {name}, baca {log}")
        print("Selesai", name, data["steps"][name]["seconds"], "detik", flush=True)

    def chain(names):
        for name in names:
            flag = [] if name == "schema" else ["--"+name]
            run(name, [CODE/"run_features.py", *flag, *common])

    try:
        run("tests", ["-m", "unittest", "discover", "-s", str(CODE), "-v"])
        chain(["schema"])
        branches = [("audit", "features", "compare"), ("aggregate", "represent")]
        with ThreadPoolExecutor(max_workers=2 if args.parallel else 1) as pool:
            list(pool.map(chain, branches))
        run("report", [CODE/"academic_report.py", "--out", out])
        data["passed"] = True
    finally:
        data["seconds"] = round(time.perf_counter()-started, 2)
        status.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("Selesai. Laporan dan bukti disimpan di", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE/"datasets")
    parser.add_argument("--out", type=Path, default=BASE/"hasil_habibie")
    parser.add_argument("--parallel", action="store_true", help="Jalankan kedua tugas bersamaan")
    execute(parser.parse_args())
