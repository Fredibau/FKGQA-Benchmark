#!/usr/bin/env python3
"""Summarize evaluation runs across selected variants.

Usage:
  python eval_general_overview.py \
    --root /home/frbauer/Spider/spider_evaluations/evaluation_logs \
    --variants no_voids with_high_level with_void_tool \
    --out /home/frbauer/Spider/spider_evaluations/evaluation_analyses_paper/general_overview.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime
from statistics import mean, median


def parse_token_usage_log(path: str) -> dict | None:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    total_in = 0
    total_out = 0
    total = 0
    count = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            marker = "TOKEN_USAGE: "
            if marker not in line:
                continue
            json_str = line.split(marker, 1)[1].strip()
            try:
                payload = json.loads(json_str)
            except json.JSONDecodeError:
                continue
            total_in += int(payload.get("input_tokens", 0))
            total_out += int(payload.get("output_tokens", 0))
            total += int(payload.get("total_tokens", 0))
            count += 1
    if count == 0:
        return None
    return {
        "prompt_tokens": total_in,
        "completion_tokens": total_out,
        "total_tokens": total,
        "entries": count,
    }


def parse_eval_descriptive(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_eval_duration_from_eval_json(path: str) -> int | None:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    timing = data.get("execution_time", {})
    start = timing.get("start")
    end = timing.get("end")
    if not start or not end:
        return None
    try:
        start_dt = datetime.fromisoformat(start)
        end_dt = datetime.fromisoformat(end)
    except ValueError:
        return None
    delta = end_dt - start_dt
    return int(delta.total_seconds() * 1000)


def token_stats_from_descriptive(desc: dict) -> dict | None:
    stats = desc.get("token_usage_stats")
    if not stats:
        return None
    total_stats = stats.get("total_tokens") or {}
    count = total_stats.get("count")
    avg = total_stats.get("avg")
    if count and avg:
        try:
            return {
                "total_tokens": int(round(count * avg)),
                "prompt_tokens": None,
                "completion_tokens": None,
                "entries": count,
                "estimated": True,
            }
        except Exception:
            return None
    return None


def summarize_numbers(values: list[int]) -> dict:
    if not values:
        return {
            "count": 0,
            "avg": None,
            "median": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(values),
        "avg": mean(values),
        "median": median(values),
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="/home/frbauer/Spider/spider_evaluations/evaluation_logs",
        help="Root directory with evaluation logs",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["no_voids", "with_high_level", "with_void_tool"],
        help="Evaluation variants to include",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Optional JSON output path",
    )
    args = parser.parse_args()

    variants = set(args.variants)
    runs = []

    for dirpath, _, filenames in os.walk(args.root):
        if "eval_descriptive_analysis.json" not in filenames:
            continue
        rel = os.path.relpath(dirpath, args.root)
        parts = rel.split(os.sep)
        if len(parts) < 4:
            continue
        dataset, variant, qver, model = parts[0], parts[1], parts[2], parts[3]
        if variant not in variants:
            continue

        desc_path = os.path.join(dirpath, "eval_descriptive_analysis.json")
        eval_path = os.path.join(dirpath, "eval.json")
        token_log = os.path.join(dirpath, "token_usage.log")

        desc = parse_eval_descriptive(desc_path) or {}
        duration_ms = desc.get("pipeline_duration_ms")
        if duration_ms is None:
            duration_ms = parse_eval_duration_from_eval_json(eval_path)

        token_info = parse_token_usage_log(token_log)
        if token_info is None:
            token_info = token_stats_from_descriptive(desc)

        runs.append(
            {
                "dataset": dataset,
                "variant": variant,
                "qver": qver,
                "model": model,
                "duration_ms": duration_ms,
                "llm_calls": desc.get("llm_calls"),
                "tool_calls": desc.get("tool_calls"),
                "tokens": token_info,
                "path": dirpath,
            }
        )

    summary = {
        "total_runs": len(runs),
        "variants": sorted(variants),
        "by_variant": {},
        "by_model": {},
        "missing_tokens_runs": 0,
        "missing_duration_runs": 0,
    }

    def accumulate(group_key: str, group_value: str) -> None:
        group = summary.setdefault(group_key, {}).setdefault(
            group_value,
            {
                "runs": 0,
                "durations_ms": [],
                "prompt_tokens": [],
                "completion_tokens": [],
                "total_tokens": [],
                "missing_tokens": 0,
                "missing_duration": 0,
                "llm_calls": [],
                "tool_calls": [],
            },
        )
        group["runs"] += 1
        return None

    for run in runs:
        for key, value in [("by_variant", run["variant"]), ("by_model", run["model"])]:
            group = summary.setdefault(key, {}).setdefault(
                value,
                {
                    "runs": 0,
                    "durations_ms": [],
                    "prompt_tokens": [],
                    "completion_tokens": [],
                    "total_tokens": [],
                    "missing_tokens": 0,
                    "missing_duration": 0,
                    "llm_calls": [],
                    "tool_calls": [],
                },
            )
            group["runs"] += 1
            if run["duration_ms"] is not None:
                group["durations_ms"].append(run["duration_ms"])
            else:
                group["missing_duration"] += 1
            if run["llm_calls"] is not None:
                group["llm_calls"].append(run["llm_calls"])
            if run["tool_calls"] is not None:
                group["tool_calls"].append(run["tool_calls"])
            tokens = run.get("tokens")
            if tokens:
                if tokens.get("prompt_tokens") is not None:
                    group["prompt_tokens"].append(tokens["prompt_tokens"])
                if tokens.get("completion_tokens") is not None:
                    group["completion_tokens"].append(tokens["completion_tokens"])
                if tokens.get("total_tokens") is not None:
                    group["total_tokens"].append(tokens["total_tokens"])
            else:
                group["missing_tokens"] += 1

        if run.get("tokens") is None:
            summary["missing_tokens_runs"] += 1
        if run.get("duration_ms") is None:
            summary["missing_duration_runs"] += 1

    def finalize_group(g: dict) -> dict:
        return {
            "runs": g["runs"],
            "duration_ms": summarize_numbers(g["durations_ms"]),
            "prompt_tokens": summarize_numbers(g["prompt_tokens"]),
            "completion_tokens": summarize_numbers(g["completion_tokens"]),
            "total_tokens": summarize_numbers(g["total_tokens"]),
            "llm_calls": summarize_numbers(g["llm_calls"]),
            "tool_calls": summarize_numbers(g["tool_calls"]),
            "missing_tokens_runs": g["missing_tokens"],
            "missing_duration_runs": g["missing_duration"],
        }

    summary["by_variant"] = {
        k: finalize_group(v) for k, v in summary.get("by_variant", {}).items()
    }
    summary["by_model"] = {
        k: finalize_group(v) for k, v in summary.get("by_model", {}).items()
    }

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
