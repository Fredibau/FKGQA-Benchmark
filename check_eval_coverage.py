#!/usr/bin/env python3
"""Check evaluation log coverage and rate-limit errors."""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import Iterable, Any

EXPECTED_MODES = {
    "no_voids",
    "with_high_level",
    "with_void_tool",
    "with_high_level_void_tool",
}
EXPECTED_MODELS = {
    "gpt_5_2_2025_12_11",
    "qwen3_8b",
}
RATE_LIMIT_MARKERS = (
    "Error code: 429",
    "429 Too Many Requests",
    "insufficient_quota",
    "rate limit",
    "rate_limit",
    "Rate limit",
)


@dataclass(frozen=True)
class MissingModelKey:
    dataset: str
    mode: str


@dataclass(frozen=True)
class RateLimitHit:
    dataset: str
    mode: str
    qdir: str
    model: str
    path: str


def iter_datasets(base_dir: str) -> Iterable[str]:
    for name in sorted(os.listdir(base_dir)):
        path = os.path.join(base_dir, name)
        if not os.path.isdir(path):
            continue
        if name == "trash":
            continue
        yield name


def iter_qdirs(mode_dir: str) -> Iterable[str]:
    for name in os.listdir(mode_dir):
        path = os.path.join(mode_dir, name)
        if os.path.isdir(path):
            yield name


def file_contains_rate_limit(path: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if any(marker in line for marker in RATE_LIMIT_MARKERS):
                    return True
    except OSError:
        return False
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "base_dir",
        nargs="?",
        default="/home/frbauer/Spider/spider_evaluations/evaluation_logs",
        help="Evaluation logs root directory.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=5,
        help="Max examples to print per missing bucket.",
    )
    parser.add_argument(
        "--json-output",
        help="Optional path to write JSON results.",
    )
    args = parser.parse_args()

    base_dir = os.path.abspath(args.base_dir)
    if not os.path.isdir(base_dir):
        print(f"ERROR: base_dir not found: {base_dir}")
        return 2

    missing_modes: dict[str, list[str]] = defaultdict(list)
    missing_models_count: dict[MissingModelKey, int] = defaultdict(int)
    missing_models_examples: dict[MissingModelKey, list[tuple[str, list[str]]]] = defaultdict(list)
    rate_limit_hits: list[RateLimitHit] = []

    for dataset in iter_datasets(base_dir):
        dpath = os.path.join(base_dir, dataset)
        modes = [m for m in os.listdir(dpath) if os.path.isdir(os.path.join(dpath, m))]
        mode_set = set(modes)
        for mode in sorted(EXPECTED_MODES - mode_set):
            missing_modes[dataset].append(mode)

        for mode in sorted(EXPECTED_MODES & mode_set):
            mode_dir = os.path.join(dpath, mode)
            for qdir in iter_qdirs(mode_dir):
                qdir_path = os.path.join(mode_dir, qdir)
                models = [m for m in os.listdir(qdir_path) if os.path.isdir(os.path.join(qdir_path, m))]
                model_set = set(models)
                missing = sorted(EXPECTED_MODELS - model_set)
                if missing:
                    key = MissingModelKey(dataset, mode)
                    missing_models_count[key] += 1
                    if len(missing_models_examples[key]) < args.max_examples:
                        missing_models_examples[key].append((qdir, missing))

                for model in sorted(EXPECTED_MODELS & model_set):
                    eval_path = os.path.join(qdir_path, model, "eval.json")
                    if os.path.isfile(eval_path) and file_contains_rate_limit(eval_path):
                        rate_limit_hits.append(
                            RateLimitHit(
                                dataset=dataset,
                                mode=mode,
                                qdir=qdir,
                                model=model,
                                path=eval_path,
                            )
                        )

    result: dict[str, Any] = {
        "base_dir": base_dir,
        "expected_modes": sorted(EXPECTED_MODES),
        "expected_models": sorted(EXPECTED_MODELS),
        "missing_modes": {ds: modes for ds, modes in sorted(missing_modes.items())},
        "missing_models": [
            {
                "dataset": key.dataset,
                "mode": key.mode,
                "missing_count": missing_models_count[key],
                "examples": [
                    {"qdir": qdir, "missing_models": missing}
                    for qdir, missing in missing_models_examples.get(key, [])
                ],
            }
            for key in sorted(missing_models_count, key=lambda k: (k.dataset, k.mode))
        ],
        "rate_limit_hits": [asdict(hit) for hit in rate_limit_hits],
    }

    if args.json_output:
        try:
            with open(args.json_output, "w", encoding="utf-8") as fh:
                import json

                json.dump(result, fh, indent=2, sort_keys=True)
        except OSError as exc:
            print(f"ERROR: Failed to write JSON output to {args.json_output}: {exc}")

    issues = False
    if missing_modes:
        issues = True
        print("Missing modes by dataset:")
        for dataset, modes in sorted(missing_modes.items()):
            print(f"- {dataset}: {', '.join(modes)}")
        print("")

    if missing_models_count:
        issues = True
        print("Missing model runs by dataset/mode:")
        for key in sorted(missing_models_count, key=lambda k: (k.dataset, k.mode)):
            count = missing_models_count[key]
            examples = missing_models_examples.get(key, [])
            example_str = "; ".join(f"{qdir}:{missing}" for qdir, missing in examples)
            print(f"- {key.dataset}/{key.mode}: {count} q-dirs missing models; examples: {example_str}")
        print("")

    if rate_limit_hits:
        issues = True
        print("Rate limit errors in eval.json:")
        for hit in rate_limit_hits:
            print(f"- {hit.dataset}/{hit.mode}/{hit.qdir}/{hit.model}: {hit.path}")
        print("")

    if not issues:
        print("OK: All datasets have the 4 modes, both models are present, and no rate-limit errors were detected.")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
