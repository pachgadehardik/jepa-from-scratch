"""Train and evaluate as one job on Resource Mesh, a pool for sharing computers that isn't public yet.

Send this folder with pool_job.py as the starting file, the PyTorch environment, a GPU and the cifar10 dataset:

    --config configs/cifar10_vit_tiny.yaml --set amp=false

A job has no internet: the pool mounts the dataset read-only at RESOURCE_MESH_DATA. If the computer running it
restarts or goes offline, the pool runs the job again and training continues after the last saved epoch. The results
come back in run/: log.jsonl, ckpt.pt, three eval_*.json files, and summary.json with the numbers side by side.
"""
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

import eval as evaluation
import train

ARCHIVE = "cifar-10-python.tar.gz"


def unpack_data(folder):
    archive = Path(os.environ.get("RESOURCE_MESH_DATA", "")) / ARCHIVE
    if not archive.is_file():
        return False
    with tarfile.open(archive) as tar:
        tar.extractall(folder, filter="data")
    return True


def summarize(run):
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    scores = {path.stem[len("eval_"):]: json.loads(path.read_text()) for path in sorted(run.glob("eval_*.json"))}
    summary = {"curve": [{key: rec[key] for key in ("epoch", "loss", "knn", "std_norm", "erank")} for rec in log],
               "minutes": log[-1]["minutes"],
               "scores": {name: {key: score[key] for key in ("knn", "linear_probe")} for name, score in scores.items()}}
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(arguments, output="../output"):
    run = Path(output) / "run"
    settings = [f"out_dir={run}"]
    with tempfile.TemporaryDirectory() as data:  # in memory: /tmp is a small RAM disk in the job
        if unpack_data(data):
            settings.append(f"data.root={data}")
        # One --set takes every override, so the job's own are added to the ones it was given.
        at = arguments.index("--set") + 1 if "--set" in arguments else len(arguments)
        train.main(arguments[:at] + ([] if "--set" in arguments else ["--set"]) + settings + arguments[at:])
        for extra in ([], ["--random-init"], ["--pixels"]):
            evaluation.main(["--ckpt", str(run / "ckpt.pt"), *extra])
    print(json.dumps(summarize(run)["scores"], indent=2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
