"""Print the model path of the completed run that belongs to a sweep folder (and array task). Used by post_eval in SLURM scripts.

    python -m scripts.find_model --sweep-dir sweeps/smoke_20260914_001156 --task 2
"""
import argparse, json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir", required=True)
    ap.add_argument("--task", default="", help="SLURM array task id (empty for non-array jobs)")
    ap.add_argument("--models-root", default="models")
    a = ap.parse_args()
    want_task = int(a.task) if a.task.strip() else None
    want_sweep = str(Path(a.sweep_dir).resolve())
    best = None
    for mf in Path(a.models_root).rglob("manifest.json"):
        try:
            m = json.loads(mf.read_text())
        except Exception:
            continue
        if m.get("status") != "completed" or not m.get("sweep_dir"):
            continue
        if str(Path(m["sweep_dir"]).resolve()) != want_sweep or m.get("task_id") != want_task:
            continue
        if best is None or m.get("finished", "") > best.get("finished", ""):
            best = m
    if best:
        print(best["model_path"])


if __name__ == "__main__":
    main()
