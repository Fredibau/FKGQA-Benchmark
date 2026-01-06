#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path


DEFAULT_LOGS_ROOT = Path("/home/frbauer/Spider/spider_evaluations/evaluation_logs")


def parse_timestamp(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        return datetime.strptime(raw, "%Y%m%d-%H%M%S").timestamp()
    except Exception:
        return None


def extract_key(eval_path: Path, data: dict) -> tuple[str, str, str, str, str]:
    parts = eval_path.parts
    dataset = parts[parts.index("evaluation_logs") + 1]
    mode = parts[parts.index(dataset) + 1]
    model = data.get("model") or "unknown"
    query_id = str(data.get("query_id"))
    question_version = str(data.get("question_version"))
    return dataset, mode, model, query_id, question_version


def gather_latest(root: Path) -> dict:
    latest: dict[tuple[str, str, str, str, str], tuple[float, dict]] = {}
    for eval_path in root.rglob("eval.json"):
        try:
            data = json.loads(eval_path.read_text())
        except Exception:
            continue
        ts = parse_timestamp(data.get("timestamp"))
        if ts is None:
            ts = eval_path.stat().st_mtime
        key = extract_key(eval_path, data)
        prev = latest.get(key)
        if prev is None or ts > prev[0]:
            latest[key] = (ts, data)
    return latest


def summarize(latest: dict, datasets: set[str] | None, modes: set[str] | None, models: set[str] | None) -> dict:
    summary = defaultdict(lambda: {"total": 0, "correct": 0})
    for (dataset, mode, model, _qid, _qv), (_ts, data) in latest.items():
        if datasets and dataset not in datasets:
            continue
        if modes and mode not in modes:
            continue
        if models and model not in models:
            continue
        entry = summary[(dataset, mode, model)]
        entry["total"] += 1
        if data.get("matches_ground_truth") is True:
            entry["correct"] += 1
    return summary


def format_json(summary: dict) -> str:
    payload = []
    for (dataset, mode, model), stats in sorted(summary.items()):
        total = stats["total"]
        correct = stats["correct"]
        pct = (correct / total * 100) if total else 0.0
        payload.append(
            {
                "dataset": dataset,
                "mode": mode,
                "model": model,
                "correct": correct,
                "total": total,
                "percent": round(pct, 1),
            }
        )
    return json.dumps(payload, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report latest eval.json results per dataset/mode/model."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_LOGS_ROOT,
        help="Root directory containing evaluation logs.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="",
        help="Comma-separated datasets to include (default: all).",
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="",
        help="Comma-separated modes to include (default: all).",
    )
    parser.add_argument(
        "--include-void-modes",
        action="store_true",
        help="Ensure with_voids and with_void_tool are included in mode filtering.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Comma-separated models to include (default: all).",
    )
    args = parser.parse_args()

    datasets = {d.strip() for d in args.datasets.split(",") if d.strip()} or None
    modes = {m.strip() for m in args.modes.split(",") if m.strip()} or None
    if args.include_void_modes and modes is not None:
        modes.update({"with_voids", "with_void_tool"})
    models = {m.strip() for m in args.models.split(",") if m.strip()} or None

    latest = gather_latest(args.root)
    summary = summarize(latest, datasets, modes, models)

    print(format_json(summary))


if __name__ == "__main__":
    main()
