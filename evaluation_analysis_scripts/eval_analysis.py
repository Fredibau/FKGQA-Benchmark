#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path

from ground_truth_match import load_ground_truth, evaluate_match, extract_result_rows


def load_eval_json(path: Path) -> dict:
    return json.loads(path.read_text())


def get_last_output(eval_data: dict) -> dict:
    sparql_exchange = eval_data.get("sparql_exchange") or []
    if not sparql_exchange:
        return {}
    for entry in reversed(sparql_exchange):
        if entry.get("tool") == "run_sparql_query":
            return entry.get("output") or {}
    last = sparql_exchange[-1] or {}
    return last.get("output") or {}


def _normalize_query_text(query: str | None) -> str:
    if not query:
        return ""
    return re.sub(r"\s+", " ", query.strip())


def get_final_query_output(eval_data: dict) -> dict:
    sparql_exchange = eval_data.get("sparql_exchange") or []
    if not sparql_exchange:
        return {}

    submit_index = None
    submitted_query = ""
    for idx in range(len(sparql_exchange) - 1, -1, -1):
        entry = sparql_exchange[idx] or {}
        if entry.get("tool") in {"submit_final_query", "submit_final_query_and_end_the_whole_session"}:
            submit_index = idx
            input_data = entry.get("input") or {}
            if isinstance(input_data, dict):
                submitted_query = input_data.get("query") or ""
            output = entry.get("output") or {}
            if isinstance(output, dict) and output.get("results"):
                return output
            break

    normalized_submitted = _normalize_query_text(submitted_query)
    search_start = submit_index if submit_index is not None else len(sparql_exchange)
    fallback_output = {}
    for idx in range(search_start - 1, -1, -1):
        entry = sparql_exchange[idx] or {}
        if entry.get("tool") != "run_sparql_query":
            continue
        output = entry.get("output") or {}
        if not fallback_output:
            fallback_output = output
        if normalized_submitted:
            entry_query = _normalize_query_text(entry.get("query"))
            if entry_query and entry_query == normalized_submitted:
                return output
        else:
            return output

    if fallback_output:
        return fallback_output
    return get_last_output(eval_data)


def get_last_query(eval_data: dict) -> str:
    sparql_exchange = eval_data.get("sparql_exchange") or []
    if not sparql_exchange:
        return ""
    for entry in reversed(sparql_exchange):
        if entry.get("tool") in {"submit_final_query", "submit_final_query_and_end_the_whole_session"}:
            input_data = entry.get("input") or {}
            if isinstance(input_data, dict):
                return input_data.get("query") or ""
        if entry.get("tool") == "run_sparql_query" and entry.get("query"):
            return entry.get("query") or ""
    last = sparql_exchange[-1] or {}
    return last.get("query") or ""


def parse_iso_ts(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        date_part, time_part = ts.split("T", 1)
        hms, _, frac = time_part.partition(".")
        hours, minutes, seconds = [int(x) for x in hms.split(":")]
        base = hours * 3600 + minutes * 60 + seconds
        if frac:
            frac = frac.rstrip("Z")
            micros = int((frac + "000000")[:6])
            base += micros / 1_000_000
        return base
    except Exception:
        return None


def compute_last_tool_duration_ms(trace_structured: list[dict]) -> float | None:
    last_start = None
    last_duration = None
    for entry in trace_structured:
        if entry.get("event_type") == "tool_call":
            last_start = entry
        elif entry.get("event_type") == "tool_done" and last_start is not None:
            start_ts = parse_iso_ts(last_start.get("timestamp"))
            end_ts = parse_iso_ts(entry.get("timestamp"))
            if start_ts is not None and end_ts is not None:
                last_duration = max(0.0, (end_ts - start_ts) * 1000)
            last_start = None
    return last_duration


def extract_ground_truth_rows(ground_truth: dict | None) -> tuple[list[dict], list[str]]:
    if not ground_truth:
        return [], []
    gt_rows = []
    gt_vars = []
    if isinstance(ground_truth.get("results"), dict):
        gt_vars = ground_truth["results"].get("vars", [])
        for row in ground_truth["results"].get("rows", []):
            normalized = {}
            for var, val in row.items():
                if isinstance(val, dict) and "value" in val:
                    normalized[var] = str(val.get("value"))
            gt_rows.append(normalized)
    return gt_rows, gt_vars


def extract_service_endpoints(query: str) -> list[str]:
    if not query:
        return []
    return re.findall(r"(?i)SERVICE\s*<([^>]+)>", query)


def extract_shard_id(endpoint: str) -> int | None:
    match = re.search(r"shard(\d+)", endpoint)
    if match:
        return int(match.group(1))
    return None


def shards_from_endpoints(endpoints: list[str]) -> list[int]:
    shards = []
    for endpoint in endpoints:
        shard_id = extract_shard_id(endpoint)
        if shard_id is not None:
            shards.append(shard_id)
    return sorted(set(shards))


def load_query_potential_fanout(dataset: str) -> list[dict] | None:
    path = Path("/home/frbauer/Spider/spider_analyses/query_potential_fanout.json")
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except Exception:
        return None
    datasets = data.get("datasets", {})
    if not isinstance(datasets, dict):
        return None
    entry = datasets.get(dataset)
    if not isinstance(entry, dict):
        return None
    per_query = entry.get("per_query")
    if not isinstance(per_query, list):
        return None
    return per_query


def load_query_shard_coverage(dataset: str) -> list[dict] | None:
    path = Path("/home/frbauer/Spider/spider_analyses/query_shard_coverage.json")
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except Exception:
        return None
    datasets = data.get("datasets", {})
    if not isinstance(datasets, dict):
        return None
    entry = datasets.get(dataset)
    if not isinstance(entry, dict):
        return None
    per_query = entry.get("per_query")
    if not isinstance(per_query, list):
        return None
    return per_query


def find_query_entry(entries: list[dict] | None, query_id: str, question_version: str | None) -> dict | None:
    if not entries:
        return None
    for entry in entries:
        if str(entry.get("query_id")) != query_id:
            continue
        if question_version is not None and str(entry.get("question_version")) != question_version:
            continue
        return entry
    return None


def write_eval_analysis(eval_path: Path) -> Path:
    eval_data = load_eval_json(eval_path)

    ground_truth_path = eval_data.get("ground_truth_path")
    ground_truth = load_ground_truth(ground_truth_path) if ground_truth_path else None
    last_output = get_final_query_output(eval_data)
    last_query = get_last_query(eval_data)
    trace_structured = eval_data.get("trace_structured") or []
    matches_ground_truth = evaluate_match(last_output, ground_truth)
    gt_rows, gt_vars = extract_ground_truth_rows(ground_truth)
    result_rows = extract_result_rows(last_output)
    final_query_duration_ms = compute_last_tool_duration_ms(trace_structured)
    dataset = eval_data.get("dataset") or ""
    endpoints_available = eval_data.get("endpoints_available") or []
    available_shards = shards_from_endpoints([ep for ep in endpoints_available if isinstance(ep, str)])
    final_query_endpoints = extract_service_endpoints(last_query)
    final_query_shards = shards_from_endpoints(final_query_endpoints)
    query_id = str(eval_data.get("query_id") or "")
    question_version = eval_data.get("question_version")
    minimal_shards = []
    potential_shards = []
    fanout_entry = find_query_entry(load_query_potential_fanout(dataset), query_id, str(question_version) if question_version is not None else None)
    coverage_entry = find_query_entry(load_query_shard_coverage(dataset), query_id, str(question_version) if question_version is not None else None)
    if fanout_entry:
        potential_shards = sorted(fanout_entry.get("potential_endpoint_ids") or [])
    if coverage_entry:
        minimal_shards = []
        for shard_name in coverage_entry.get("shard_names") or []:
            shard_id = extract_shard_id(str(shard_name))
            if shard_id is not None:
                minimal_shards.append(shard_id)
        minimal_shards = sorted(set(minimal_shards))
    all_available_addressed = bool(available_shards) and set(available_shards).issubset(set(final_query_shards))
    all_potential_addressed = bool(potential_shards) and set(potential_shards).issubset(set(final_query_shards))
    all_minimal_addressed = bool(minimal_shards) and set(minimal_shards).issubset(set(final_query_shards))
    extra_addressed = sorted(set(final_query_shards) - set(potential_shards)) if potential_shards else []

    analysis = {
        "eval_json": str(eval_path),
        "dataset": dataset,
        "query_id": query_id,
        "question_version": question_version,
        "ground_truth_path": ground_truth_path,
        "matches_ground_truth": matches_ground_truth,
        "final_query_text": last_query,
        "ground_truth_result_rows": gt_rows,
        "ground_truth_row_count": len(gt_rows),
        "ground_truth_vars": gt_vars,
        "final_query_result_rows": result_rows,
        "final_query_result_row_count": len(result_rows),
        "final_query_duration_ms": final_query_duration_ms,
        "total_shards_available": len(available_shards),
        "shards_available": available_shards,
        "final_query_shards_count": len(final_query_shards),
        "final_query_shards": final_query_shards,
        "potentially_needed_shards_count": len(potential_shards),
        "potentially_needed_shards": potential_shards,
        "potentially_needed_shards_source_strategy": "query_potential_fanout.json",
        "minimally_needed_shards_count": len(minimal_shards),
        "minimally_needed_shards": minimal_shards,
        "minimally_needed_shards_source_strategy": "query_shard_coverage.json",
        "all_available_shards_addressed": all_available_addressed,
        "all_potentially_needed_shards_addressed": all_potential_addressed,
        "potentially_not_needed_shards_addressed": extra_addressed,
        "all_minimally_needed_shards_addressed": all_minimal_addressed,
    }

    out_path = eval_path.parent / "eval_final_result_analysis.json"
    out_path.write_text(json.dumps(analysis, indent=2))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate eval_analysis.json from eval.json.")
    parser.add_argument("eval_json", type=Path, help="Path to eval.json")
    args = parser.parse_args()

    write_eval_analysis(args.eval_json)


if __name__ == "__main__":
    main()
