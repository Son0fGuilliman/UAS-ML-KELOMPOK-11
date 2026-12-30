"""Satu perintah untuk seluruh hasil kelompok. Tiga ZIP masuk, tabel, tiga CSV dan laporan keluar."""
import argparse
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import polars as pl

from checks import require

CODE = Path(__file__).resolve().parent
REPO, BASE = CODE.parent, CODE.parent.parent
FILES = dict(prediksi_klasifikasi=("fraud", "Fraud_Mahasiswa.zip", "event_id", "probability", 500000),
             prediksi_regresi=("retail", "Ritel_Mahasiswa.zip", "id", "unit", 128000),
             cluster=("segment", "Segmentasi_Mahasiswa.zip", "customer_id", "cluster", 500000))


def template_ids(source, key):
    with zipfile.ZipFile(source) as archive:
        name = [n for n in archive.namelist() if Path(n).name == "sample_submission.csv"]
        require(len(name) == 1, "Template tidak ditemukan")
        return pl.read_csv(io.BytesIO(archive.read(name[0])))[key]


def check_submission(path, ids, key, value, rows):
    """Header, jumlah baris, ID terhadap template, nilai kosong dan rentang."""
    raw = path.read_bytes()
    require(raw.split(b"\n", 1)[0].strip() == f"{key},{value}".encode(), f"Header {path.name} salah")
    frame = pl.read_csv(io.BytesIO(raw), schema_overrides={key: ids.dtype})
    require(frame.columns == [key, value] and frame.height == rows, f"Bentuk {path.name} salah")
    require(not sum(frame.null_count().row(0)), f"Ada nilai kosong pada {path.name}")
    require(frame[key].n_unique() == rows and frame[key].sort().equals(ids.sort()), f"ID {path.name} tidak cocok")
    low, high = float(frame[value].min()), float(frame[value].max())
    if value == "probability":
        require(0 <= low <= high <= 1, "Probabilitas di luar 0 sampai 1")
    elif value == "unit":
        require(frame[value].is_finite().all() and low >= 0, "Ramalan negatif atau tidak berhingga")
    else:
        labels = frame[value].unique().to_list()
        require(frame[value].dtype.is_integer() and high <= 9999 and low >= -1, "Label tidak sah")
        require(2 <= len([k for k in labels if k >= 0]) <= 30, "Jumlah segmen di luar 2 sampai 30")
        require((frame[value] == -1).mean() <= .10, "Noise melebihi 10%")
    return dict(file=path.name, rows=frame.height, unique_ids=rows, min=low, max=high, bytes=len(raw))


def execute(args):
    data, habibie, out = (p.resolve() for p in (args.data, args.habibie, args.out))
    for folder in (habibie, out):
        require(not folder.is_relative_to(REPO) and not folder.is_relative_to(data), "Pisahkan folder hasil")
    (out/"logs").mkdir(parents=True, exist_ok=True)
    started, steps = time.perf_counter(), {}
    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1")

    def run(name, command):
        print("Mulai", name, flush=True)
        tick = time.perf_counter()
        with (out/"logs"/f"{name}.log").open("w", encoding="utf-8") as log:
            code = subprocess.run([sys.executable, "-B", "-u", *map(str, command)], cwd=REPO, env=env,
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        steps[name] = dict(seconds=round(time.perf_counter()-tick, 1), code=code)
        require(code == 0, f"Gagal pada {name}. Baca {out/'logs'/(name+'.log')}")
        print("Selesai", name, steps[name]["seconds"], "detik", flush=True)

    if args.reuse:
        require(json.loads((habibie/"segment/status.json").read_text())["passed"], "Hasil fitur belum ada")
    else:
        run("fitur_habibie", [CODE/"run_habibie.py", "--data", data, "--out", habibie])
    worker = "import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; "
    memory = "; import json, memory; Path(sys.argv[-1], 'peak.json').write_text(json.dumps(memory.peak_gib()))"
    # Berurutan agar puncak RAM tetap di bawah kapasitas laptop 16 GB.
    run("ritel", ["-c", worker+"import retail_models as m; m.run(Path(sys.argv[2]), Path(sys.argv[3]))"+memory,
                  CODE, data/"Ritel_Mahasiswa.zip", out/"retail"])
    for name, module, source in (("fraud", "fraud_models", "Fraud_Mahasiswa.zip"),
                                 ("segment", "segment_models", "Segmentasi_Mahasiswa.zip")):
        run(name, ["-c", worker+f"import {module} as m; m.run(*map(Path, sys.argv[2:5]))"+memory,
                   CODE, habibie, data/source, out/name])
    titles = dict(fitur_habibie="Fitur Tugas 1 dan 3", ritel="Tugas 2", fraud="Tugas 1", segment="Tugas 3")
    folders = dict(ritel="retail", fraud="fraud", segment="segment")
    for name in steps:
        if name in folders:
            steps[name]["peak_gb"] = json.loads((out/folders[name]/"peak.json").read_text())
    (out/"timing.json").write_text(json.dumps([dict(name=titles[k], **v) for k, v in steps.items()], indent=2),
                                   encoding="utf-8")
    checks = []
    for name, (folder, source, key, value, rows) in FILES.items():
        checks.append(check_submission(out/folder/f"{name}.csv", template_ids(data/source, key), key, value, rows))
    pl.DataFrame(checks).write_csv(out/"submission_checks.csv")
    summary = dict(passed=False, seed=42, python=platform.python_version(), system=platform.platform(),
                   cpu=platform.processor(), reused_features=args.reuse, steps=steps, files=checks)
    (out/"pipeline.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    run("laporan", [CODE/"group_report.py", "--habibie", habibie, "--out", out])
    if not args.no_copy:
        for name, (folder, *_) in FILES.items():
            shutil.copyfile(out/folder/f"{name}.csv", REPO/f"{name}.csv")
        shutil.copyfile(out/"laporan.pdf", REPO/"laporan.pdf")
        tables = CODE/"hasil_kelompok"
        for folder in ("fraud", "retail", "segment"):
            (tables/folder).mkdir(parents=True, exist_ok=True)
            for path in [*(out/folder).glob("*.csv"), out/folder/"status.json", *(out/folder).glob("miss.json"),
                         *(out/folder).glob("selection.json")]:
                # Tabel ringkas saja. Berkas per baris dan CSV pengumpulan tidak disalin ke sini.
                if path.stat().st_size < 200000:
                    shutil.copyfile(path, tables/folder/path.name)
    summary.update(passed=True, seconds=round(time.perf_counter()-started, 1))
    (out/"pipeline.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not args.no_copy:
        shutil.copyfile(out/"pipeline.json", CODE/"hasil_kelompok/pipeline.json")
    print("Seluruh hasil lulus pemeriksaan dalam", summary["seconds"], "detik")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE/"datasets")
    parser.add_argument("--habibie", type=Path, default=BASE/"hasil_habibie", help="Folder fitur tahap 0-6")
    parser.add_argument("--out", type=Path, default=BASE/"hasil_kelompok")
    parser.add_argument("--reuse", action="store_true", help="Pakai fitur tahap 0-6 yang sudah lulus")
    parser.add_argument("--no-copy", action="store_true", help="Jangan perbarui CSV dan laporan di repo")
    execute(parser.parse_args())
