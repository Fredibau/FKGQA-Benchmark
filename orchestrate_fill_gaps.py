#!/usr/bin/env python3
"""
Orchestrate filling evaluation gaps based on a coverage report.

Steps per dataset:
- start shard endpoints (picks free ports, writes reference file)
- run required model/mode/query tasks (parallel across datasets, per-dataset serial)
- stop endpoints (docker rm -f for shard containers)
"""
from __future__ import annotations

import argparse
import json
import re
import socket
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path("/home/frbauer/Spider")
EVAL_ROOT = ROOT / "spider_evaluations"
REPORT_DEFAULT = EVAL_ROOT / "eval_coverage_report.json"
EVAL_PIPELINE = EVAL_ROOT / "evaluation_pipeline"
ENDPOINT_SETUP = EVAL_ROOT / "endpoint_setup"
DEFAULT_SHARDS_ROOT = ROOT / "spider_analyses" / "federated_datasets"
EVAL_SCRIPT = EVAL_PIPELINE / "eval_sharded_nlq_parallel.py"
START_ENDPOINTS = ENDPOINT_SETUP / "start_shard_endpoints.py"

QDIR_RE = re.compile(r"q(?P<id>\\d+)_v(?P<version>\\d+)")


@dataclass(frozen=True)
class Task:
    dataset: str
    mode: str
    model: str
    query_ids: tuple[str, ...] | None
    question_version: str | None
    reason: str


def normalize_model(name: str) -> str:
    aliases = {
        "qwen3_8b": "qwen3-8b",
        "qwen3_4b": "qwen3-4b",
        "gpt_5_2_2025_12_11": "gpt-5.2-2025-12-11",
    }
    return aliases.get(name, name.replace("_", "-"))


def is_port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) != 0


def find_shard_span(dataset: str, shards_root: Path) -> int:
    dataset_dir = shards_root / dataset
    if not dataset_dir.exists():
        return 1
    shard_indices: list[int] = []
    for path in dataset_dir.glob("shard*.ttl"):
        name = path.stem
        if name == "shard_base":
            shard_indices.append(0)
            continue
        suffix = name.replace("shard", "")
        if suffix.isdigit():
            shard_indices.append(int(suffix))
    return max(shard_indices) + 1 if shard_indices else 1


def pick_port_base(dataset: str, shards_root: Path) -> int:
    span = find_shard_span(dataset, shards_root)
    for base in range(3100, 4000):
        if all(is_port_free(port) for port in range(base, base + span)):
            return base
    return 3100


def start_endpoints(dataset: str, shards_root: Path) -> tuple[int, Path]:
    port_base = pick_port_base(dataset, shards_root)
    reference_out = ENDPOINT_SETUP / f"reference_{dataset}.json"
    cmd = [
        sys.executable,
        str(START_ENDPOINTS),
        dataset,
        "--shards-root",
        str(shards_root),
        "--port-base",
        str(port_base),
        "--reference-out",
        str(reference_out),
    ]
    rc = subprocess.run(cmd, check=False).returncode
    return rc, reference_out


def stop_endpoints(dataset: str) -> None:
    prefix = f"fuseki-{dataset}-shard"
    result = subprocess.run(
        ["docker", "ps", "-a", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    to_remove = [name for name in names if name.startswith(prefix)]
    if to_remove:
        subprocess.run(["docker", "rm", "-f", *to_remove], check=False)


def parse_qdir(qdir: str) -> tuple[str, str] | None:
    match = QDIR_RE.fullmatch(qdir)
    if not match:
        return None
    return match.group("id"), match.group("version")


def load_report(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except OSError as exc:
        raise SystemExit(f"Failed to read report at {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Report is not valid JSON ({path}): {exc}") from exc


def build_tasks(report: dict[str, Any]) -> list[Task]:
    expected_models = [normalize_model(m) for m in report.get("expected_models", [])]
    missing_modes = report.get("missing_modes", {}) or {}
    missing_models = report.get("missing_models", []) or []
    rate_limit_hits = report.get("rate_limit_hits", []) or []

    full_run_keys: set[tuple[str, str, str]] = set()
    tasks: list[Task] = []

    for dataset, modes in missing_modes.items():
        for mode in modes:
            for model in expected_models:
                full_run_keys.add((dataset, mode, model))
                tasks.append(
                    Task(
                        dataset=dataset,
                        mode=mode,
                        model=model,
                        query_ids=None,
                        question_version=None,
                        reason="missing_mode",
                    )
                )

    for entry in missing_models:
        dataset = entry.get("dataset")
        mode = entry.get("mode")
        examples = entry.get("examples") or []
        missing_set: set[str] = set()
        for ex in examples:
            missing_set.update(ex.get("missing_models") or [])
        # If examples is empty, assume all expected models are missing.
        if not missing_set:
            missing_set.update(report.get("expected_models", []))
        for model in sorted(missing_set):
            model_norm = normalize_model(model)
            full_run_keys.add((dataset, mode, model_norm))
            tasks.append(
                Task(
                    dataset=dataset,
                    mode=mode,
                    model=model_norm,
                    query_ids=None,
                    question_version=None,
                    reason="missing_model",
                )
            )

    rl_buckets: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    for hit in rate_limit_hits:
        dataset = hit.get("dataset")
        mode = hit.get("mode")
        model = normalize_model(hit.get("model", ""))
        qdir = hit.get("qdir") or ""
        parsed = parse_qdir(qdir)
        if not parsed:
            continue
        qid, qver = parsed
        key = (dataset, mode, model, qver)
        rl_buckets[key].add(qid)

    for (dataset, mode, model, qver), qids in sorted(rl_buckets.items()):
        if (dataset, mode, model) in full_run_keys:
            continue
        tasks.append(
            Task(
                dataset=dataset,
                mode=mode,
                model=model,
                query_ids=tuple(sorted(qids)),
                question_version=qver,
                reason="rate_limit",
            )
        )

    return tasks


def run_task(task: Task, reference_file: Path, eval_workers: int, skip_existing: bool, extra_args: list[str], dry_run: bool) -> int:
    cmd = [
        sys.executable,
        str(EVAL_SCRIPT),
        task.dataset,
        "--models",
        task.model,
        "--modes",
        task.mode,
        "--workers",
        str(eval_workers),
        "--reference-file",
        str(reference_file),
    ]
    if task.query_ids:
        cmd += ["--query-ids", ",".join(task.query_ids)]
    if task.question_version:
        cmd += ["--question-version", task.question_version]
    if skip_existing:
        cmd += ["--skip-existing"]
    cmd += extra_args
    if dry_run:
        print("[dry-run]", " ".join(cmd), f"# {task.reason}")
        return 0
    print(" ".join(cmd), f"# {task.reason}")
    return subprocess.run(cmd, check=False).returncode


def run_dataset_tasks(dataset: str, tasks: list[Task], shards_root: Path, eval_workers: int, skip_existing: bool, extra_args: list[str], dry_run: bool) -> tuple[str, int]:
    rc_start, reference_file = start_endpoints(dataset, shards_root)
    if rc_start != 0:
        print(f"ERROR: Failed to start endpoints for {dataset} (rc={rc_start})")
        return dataset, rc_start
    overall_rc = 0
    try:
        for task in tasks:
            rc = run_task(task, reference_file, eval_workers, skip_existing, extra_args, dry_run)
            if rc != 0 and overall_rc == 0:
                overall_rc = rc
    finally:
        if dry_run:
            print(f"[dry-run] would stop endpoints for {dataset}")
        else:
            stop_endpoints(dataset)
    return dataset, overall_rc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fill evaluation gaps using the coverage report.")
    parser.add_argument("--report", type=Path, default=REPORT_DEFAULT, help="Path to eval_coverage_report.json")
    parser.add_argument("--shards-root", type=Path, default=DEFAULT_SHARDS_ROOT, help="Root containing federated shard data.")
    parser.add_argument("--datasets-workers", type=int, default=2, help="How many datasets to process in parallel.")
    parser.add_argument("--eval-workers", type=int, default=4, help="Workers for eval_sharded_nlq_parallel.py.")
    parser.add_argument("--skip-existing", action="store_true", default=True, help="Skip existing evals (default true).")
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false", help="Disable skip-existing.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running.")
    parser.add_argument(
        "--extra-eval-args",
        default="",
        help="Comma-separated extra args to forward to eval script (e.g., executor-endpoint=...,max-queries=10).",
    )
    return parser.parse_args()


def parse_extra_args(raw: str) -> list[str]:
    if not raw:
        return []
    args: list[str] = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" in chunk:
            key, val = chunk.split("=", 1)
            args += [f"--{key}", val]
        else:
            args.append(f"--{chunk}")
    return args


def main() -> int:
    args = parse_args()
    report = load_report(args.report)
    tasks = build_tasks(report)
    if not tasks:
        print("Nothing to do: report shows no gaps.")
        return 0

    tasks_by_dataset: dict[str, list[Task]] = defaultdict(list)
    for task in tasks:
        tasks_by_dataset[task.dataset].append(task)

    extra_args = parse_extra_args(args.extra_eval_args)
    results: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=args.datasets_workers) as pool:
        futures = {
            pool.submit(
                run_dataset_tasks,
                dataset,
                ds_tasks,
                args.shards_root,
                args.eval_workers,
                args.skip_existing,
                extra_args,
                args.dry_run,
            ): dataset
            for dataset, ds_tasks in tasks_by_dataset.items()
        }
        for future in as_completed(futures):
            dataset, rc = future.result()
            results[dataset] = rc

    failures = {ds: rc for ds, rc in results.items() if rc != 0}
    if failures:
        print("Completed with failures:", failures)
        return 1
    print("Completed all tasks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
