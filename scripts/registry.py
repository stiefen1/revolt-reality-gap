"""
Collect every training run (manifest.json) and every evaluation (summary.json) into one table.

    python -m scripts.registry                       # scan ./models and ./runs/eval, write runs/registry.csv
    python -m scripts.registry --root /path/to/idun  # scan a mounted IDUN folder
    python -m scripts.registry --sort cte_rms --suite selection --top 15

One row per (run, suite). Columns: run identity, sweep/combo parameters (flattened, prefixed `p.`),
training status, and per-suite mean metrics (prefixed `m.`). Pure Python + csv, no extra dependencies.
"""

import argparse, csv, json
from pathlib import Path
from typing import Any, Dict, List

METRICS = ("cte_rms", "cte_max", "cte_p95", "speed_err_rms", "energy", "progress_m", "lost_path_rate", "return")


def load_manifests(models_root: Path) -> Dict[str, Dict[str, Any]]:
    out = {}
    for mf in models_root.rglob("manifest.json"):
        try:
            m = json.loads(mf.read_text())
        except Exception:
            continue
        m["_dir"] = str(mf.parent)
        out[str(mf.parent.resolve())] = m
    return out


def load_summaries(eval_root: Path) -> List[Dict[str, Any]]:
    out = []
    for sf in eval_root.rglob("summary.json"):
        try:
            s = json.loads(sf.read_text())
        except Exception:
            continue
        s["_dir"] = str(sf.parent)
        s["_suite"] = sf.parent.name
        out.append(s)
    return out


def suite_means(summary: Dict[str, Any]) -> Dict[str, float]:
    """Average each metric over the suite's scenarios (each scenario already averaged over episodes)."""
    scen = summary.get("scenarios", {})
    means: Dict[str, float] = {}
    for k in METRICS:
        vals = []
        for v in scen.values():
            if k == "lost_path_rate":
                if k in v: vals.append(v[k])
            elif k in v and isinstance(v[k], dict):
                vals.append(v[k]["mean"])
        if vals:
            means[f"m.{k}"] = sum(vals) / len(vals)
    means["m.n_scenarios"] = len(scen)
    return means


def build_rows(root: Path) -> List[Dict[str, Any]]:
    manifests = load_manifests(root / "models")
    summaries = load_summaries(root / "runs" / "eval")
    rows: List[Dict[str, Any]] = []

    def base_row(m: Dict[str, Any]) -> Dict[str, Any]:
        r = {"run_id": m.get("run_id"), "exp": (m.get("experiment") or {}).get("id"), "experiment": m.get("experiment_name"), "alg": m.get("algorithm"),
             "status": m.get("status"), "sweep": Path(m["sweep_dir"]).name if m.get("sweep_dir") else None,
             "task": m.get("task_id"), "seed": m.get("seed"), "timesteps": m.get("total_timesteps"),
             "commit": (m.get("git") or {}).get("commit", "")[:8], "dirty": (m.get("git") or {}).get("dirty"),
             "slurm_job": (m.get("slurm") or {}).get("job_id"), "model_dir": m["_dir"]}
        for k, v in (m.get("combo") or {}).items():
            r[f"p.{k}"] = v
        return r

    seen = set()
    for s in summaries:
        meta = s.get("meta", {})
        model = meta.get("model")
        m = None
        if model:
            # model paths in summaries are relative to the repo they were produced in; resolve against `root`
            # (a mounted/synced IDUN copy) first, then as given
            candidates = [str((root / model).parent.resolve()), str(Path(model).parent.resolve())]
            if "models/" in model:   # absolute path from another machine (e.g. /cluster/home/.../models/...)
                candidates.insert(0, str((root / model.split("models/", 1)[1]).parent.resolve()).replace(str(root.resolve()), str((root / "models").resolve()), 1))
                candidates.insert(0, str((root / "models" / model.split("models/", 1)[1]).parent.resolve()))
            m = next((manifests[c] for c in candidates if c in manifests), None)
        r = base_row(m) if m else {"run_id": meta.get("run_name"), "experiment": meta.get("run_name"),
                                    "alg": "nmpc" if "nmpc" in str(meta.get("run_name")) else None,
                                    "status": None, "model_dir": str(Path(model).parent) if model else None}
        r["suite"] = s["_suite"]
        r["eval_dir"] = s["_dir"]
        r.update(suite_means(s))
        rows.append(r)
        if m:
            seen.add(m["_dir"])
    for m in manifests.values():        # runs without any evaluation yet
        if m["_dir"] not in seen:
            r = base_row(m); r["suite"] = None; rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Build runs/registry.csv from manifests and evaluation summaries.")
    ap.add_argument("--root", type=str, default=".", help="Project root (or mounted IDUN copy)")
    ap.add_argument("--out", type=str, default=None, help="CSV path (default <root>/runs/registry.csv)")
    ap.add_argument("--suite", type=str, default=None, help="Only show rows for this suite")
    ap.add_argument("--sort", type=str, default="cte_rms", help="Metric to sort by (ascending, except return/progress_m)")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    root = Path(args.root)
    rows = build_rows(root)
    if not rows:
        print("No manifests or evaluations found under", root); return
    cols: List[str] = []
    for r in rows:
        for k in r:
            if k not in cols: cols.append(k)
    out = Path(args.out) if args.out else root / "runs" / "registry.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)

    shown = [r for r in rows if (args.suite is None or r.get("suite") == args.suite)]
    key = f"m.{args.sort}"
    desc = args.sort in ("return", "progress_m")
    shown = sorted([r for r in shown if key in r], key=lambda r: r[key], reverse=desc) + [r for r in shown if key not in r]
    pcols = [c for c in cols if c.startswith("p.")]
    print(f"{len(rows)} rows -> {out}\n")
    hdr = f"{'exp':4s} {'experiment':22s} {'suite':14s} {'status':9s} " + " ".join(f"{c[2:][:12]:>12s}" for c in pcols) + \
          f" {'cte_rms':>8s} {'cte_max':>8s} {'prog_m':>7s} {'lost':>5s} {'return':>8s}"
    print(hdr); print("-" * len(hdr))
    for r in shown[:args.top]:
        pv = " ".join(f"{str(r.get(c, ''))[:12]:>12s}" for c in pcols)
        print(f"{str(r.get('exp') or '')[:4]:4s} {str(r.get('experiment'))[:22]:22s} {str(r.get('suite'))[:14]:14s} {str(r.get('status'))[:9]:9s} {pv} "
              f"{r.get('m.cte_rms', float('nan')):8.2f} {r.get('m.cte_max', float('nan')):8.2f} "
              f"{r.get('m.progress_m', float('nan')):7.0f} {r.get('m.lost_path_rate', float('nan')):5.2f} {r.get('m.return', float('nan')):8.0f}")


if __name__ == "__main__":
    main()
