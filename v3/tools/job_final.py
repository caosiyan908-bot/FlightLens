"""Cold-start wall clock including process creation, scheduling and writing all review packets."""

from pathlib import Path
import sys
from core import R, ROOT, WORK, counts, images_at, metrics, read, read_gt, read_rows, save

import subprocess, tempfile, time
from scheduler import read_rows
import numpy as np


def run():
    source = WORK / "business_sample"
    source.mkdir(exist_ok=True)
    names = read(R / "reserve.json")["ids"][:100]
    import shutil

    for key in names:
        shutil.copyfile(WORK / "reserve/images" / (key + ".jpg"), source / (key + ".jpg"))
    assert len(images_at(source)) == 100
    records = []
    for mode in ["cpu", "fp16", "baseline", "baseline", "fp16", "cpu", "fp16", "cpu", "baseline"]:
        backend = mode if mode != "baseline" else "fp16"
        out = Path(tempfile.mkdtemp(prefix="qa-job-", dir=WORK))
        script = "import sys; from pathlib import Path;sys.path.insert(0,'v3/tools'); from run_batch import batch;batch(Path(sys.argv[1]),sys.argv[2],'risk',20,Path(sys.argv[3]),fast=sys.argv[4]!='baseline')"
        t = time.perf_counter()
        subprocess.run(
            [sys.executable, "-B", "-c", script, str(source), backend, str(out), mode],
            cwd=ROOT,
            check=True,
        )
        sec = time.perf_counter() - t
        folder = next(out.glob("run-*"))
        report = read(folder / "run.json")
        assert (
            report["passes"] == 140
            and report["backend"] == backend
            and len(list(folder.glob("review-*.html"))) == 5
        )
        rows = read_rows(folder / "predictions.jsonl")
        totals = []
        for r in rows:
            gt, void = read_gt(WORK / "reserve/annotations" / (r["id"] + ".txt"))
            totals.append(counts(np.asarray(r["boxes"]).reshape(-1, 7), gt, void))
        m = metrics(np.sum(totals, axis=0))
        records.append(
            dict(backend=mode, total_s=round(sec, 3), f1=m["f1"], passes=report["passes"])
        )
        print(records[-1], flush=True)
    median = {
        b: float(np.median([r["total_s"] for r in records if r["backend"] == b]))
        for b in ["cpu", "fp16", "baseline"]
    }
    save(
        R / "job_final.json",
        dict(sample=100, selection="reserve[:100]", packets=5, records=records, median=median),
    )


if __name__ == "__main__":
    run()
