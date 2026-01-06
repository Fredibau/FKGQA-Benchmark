#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path


def load_eval_json(path: Path) -> dict:
    return json.loads(path.read_text())


def load_final_result_analysis(eval_path: Path) -> dict | None:
    path = eval_path.parent / "eval_final_result_analysis.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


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


def extract_result_rows(parsed_output: dict) -> list[dict]:
    if not parsed_output:
        return []
    raw = parsed_output.get("raw_parsed", parsed_output)
    if isinstance(raw, list) and len(raw) > 1 and isinstance(raw[1], dict):
        text = raw[1].get("text")
        if isinstance(text, str):
            try:
                raw = json.loads(text)
            except Exception:
                return []
    if isinstance(raw, dict) and "results" in raw:
        bindings = raw.get("results", {}).get("bindings", [])
        rows = []
        for binding in bindings:
            row = {}
            for var, val in binding.items():
                if isinstance(val, dict) and "value" in val:
                    row[var] = str(val.get("value"))
            rows.append(row)
        return rows
    return []


def classify_execution(output: dict) -> dict:
    error_text = ""
    if isinstance(output, dict):
        if isinstance(output.get("error"), str):
            error_text = output.get("error")
        elif isinstance(output.get("raw_text"), str):
            error_text = output.get("raw_text")
    error_lower = error_text.lower() if error_text else ""
    timeout = "timeout" in error_lower or "timed out" in error_lower
    rows = extract_result_rows(output)
    row_count = len(rows)
    status = "ok"
    if timeout:
        status = "timeout"
    elif error_text:
        status = "error"
    return {
        "status": status,
        "timeout": timeout,
        "error_text": error_text if error_text else None,
        "row_count": row_count,
        "empty": row_count == 0,
        "non_empty": row_count > 0,
    }


def extract_limit_value(query: str) -> int | None:
    if not query:
        return None
    match = re.search(r"(?i)\bLIMIT\s+(\d+)\b", query)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None


def is_select_star(query: str) -> bool:
    return bool(re.search(r"(?i)\bSELECT\s+\*", query or ""))


def select_clause(query: str) -> str:
    if not query:
        return ""
    match = re.search(r"(?is)\bSELECT\b\s+(?:DISTINCT\s+)?(.+?)\bWHERE\b", query)
    if match:
        return match.group(1)
    return ""


def is_aggregate_only(query: str) -> bool:
    clause = select_clause(query)
    if not clause:
        return False
    has_agg = bool(re.search(r"(?i)\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", clause))
    if not has_agg:
        return False
    cleaned = re.sub(r"(?i)\b(COUNT|SUM|AVG|MIN|MAX)\s*\([^)]*\)", "", clause)
    return not re.search(r"\?[A-Za-z_]\w*", cleaned)


def is_exploratory_query(query: str, is_final: bool) -> bool:
    if is_final:
        return False
    limit_val = extract_limit_value(query)
    if limit_val is None or limit_val > 20:
        return False
    return is_select_star(query) or is_aggregate_only(query)


def build_queries_info(sparql_exchange: list[dict]) -> tuple[list[dict], str]:
    queries = []
    final_query = ""
    for call in reversed(sparql_exchange):
        if call.get("tool") in {"submit_final_query", "submit_final_query_and_end_the_whole_session"}:
            input_data = call.get("input") or {}
            if isinstance(input_data, dict) and input_data.get("query"):
                final_query = input_data.get("query") or ""
                break
    if not final_query:
        for call in reversed(sparql_exchange):
            if call.get("tool") == "run_sparql_query" and isinstance(call.get("query"), str):
                final_query = call.get("query") or ""
                break
    for idx, call in enumerate(sparql_exchange):
        if call.get("tool") != "run_sparql_query":
            continue
        query = call.get("query") or ""
        if not isinstance(query, str) or not query.strip():
            continue
        endpoints = sorted(set(extract_service_endpoints(query)))
        queries.append({
            "query_index": idx,
            "query_text": query,
            "endpoints": endpoints,
            "shards": shards_from_endpoints(endpoints),
            "execution": classify_execution(call.get("output") or {}),
        })
    return queries, final_query


def compute_exploration_exploitation(queries: list[dict], final_query: str) -> dict:
    exploratory = []
    exploitation = []
    for entry in queries:
        is_final = bool(final_query and entry["query_text"].strip() == final_query.strip())
        if is_exploratory_query(entry["query_text"], is_final):
            exploratory.append(entry["query_index"])
        else:
            exploitation.append(entry["query_index"])
    total = len(queries)
    exploration_count = len(exploratory)
    exploitation_count = len(exploitation)
    ratio = exploration_count / total if total else None
    return {
        "exploration_count": exploration_count,
        "exploitation_count": exploitation_count,
        "exploration_ratio": ratio,
        "exploratory_query_indices": exploratory,
        "exploitation_query_indices": exploitation,
    }


def compute_endpoint_switching(queries: list[dict]) -> dict:
    if len(queries) < 2:
        return {"switch_count": 0, "transition_count": 0, "switch_rate": None}
    switch_count = 0
    transition_count = 0
    for prev, cur in zip(queries, queries[1:]):
        transition_count += 1
        if prev.get("endpoints") != cur.get("endpoints"):
            switch_count += 1
    switch_rate = switch_count / transition_count if transition_count else None
    return {
        "switch_count": switch_count,
        "transition_count": transition_count,
        "switch_rate": switch_rate,
    }


def compute_query_redundancy(queries: list[dict]) -> dict:
    counts = {}
    for entry in queries:
        normalized = re.sub(r"\s+", " ", entry.get("query_text", "").strip())
        counts[normalized] = counts.get(normalized, 0) + 1
    total = len(queries)
    unique = len(counts)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    repeated_ratio = repeated / total if total else None
    top_repeated = []
    for query, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        if count <= 1:
            continue
        preview = query[:200] + ("..." if len(query) > 200 else "")
        top_repeated.append({"query_text": preview, "count": count})
    return {
        "total_queries": total,
        "unique_queries": unique,
        "repeated_query_count": repeated,
        "repeated_query_ratio": repeated_ratio,
        "top_repeated_queries": top_repeated,
    }


def build_correction_strands(queries: list[dict]) -> dict:
    strands = []
    lengths = []
    i = 0
    while i + 1 < len(queries):
        current_key = tuple(queries[i]["endpoints"])
        if tuple(queries[i + 1]["endpoints"]) != current_key:
            i += 1
            continue
        start = i
        end = i + 1
        while end + 1 < len(queries) and tuple(queries[end + 1]["endpoints"]) == current_key:
            end += 1
        seq = queries[start:end + 1]
        length = len(seq)
        lengths.append(length)
        strands.append({
            "endpoints": list(current_key),
            "start_index": seq[0]["query_index"],
            "end_index": seq[-1]["query_index"],
            "length": length,
            "initial": seq[0],
            "intermediate": seq[1:-1],
            "final": seq[-1],
        })
        i = end + 1
    lengths_sorted = sorted(lengths)
    avg_len = sum(lengths_sorted) / len(lengths_sorted) if lengths_sorted else None
    return {
        "strand_count": len(strands),
        "lengths": lengths,
        "length_stats": {
            "count": len(lengths_sorted),
            "avg": avg_len,
            "min": lengths_sorted[0] if lengths_sorted else None,
            "max": lengths_sorted[-1] if lengths_sorted else None,
        },
        "strands": strands,
    }


def compute_time_to_results(queries: list[dict], trace_structured: list[dict], final_correct: bool) -> dict:
    start_ts = None
    for entry in trace_structured:
        if entry.get("event_type") == "start":
            start_ts = parse_iso_ts(entry.get("timestamp"))
            break
    sparql_done_ts = [parse_iso_ts(e.get("timestamp")) for e in trace_structured if e.get("event_type") == "sparql_done"]
    sparql_done_ts = [ts for ts in sparql_done_ts if ts is not None]
    first_non_empty_idx = None
    for idx, entry in enumerate(queries):
        if entry.get("execution", {}).get("non_empty"):
            first_non_empty_idx = idx
            break
    time_to_first_non_empty_ms = None
    if start_ts is not None and first_non_empty_idx is not None and first_non_empty_idx < len(sparql_done_ts):
        time_to_first_non_empty_ms = max(0.0, (sparql_done_ts[first_non_empty_idx] - start_ts) * 1000)
    time_to_final_correct_ms = None
    if final_correct and start_ts is not None and sparql_done_ts:
        time_to_final_correct_ms = max(0.0, (sparql_done_ts[-1] - start_ts) * 1000)
    return {
        "first_non_empty_query_index": first_non_empty_idx,
        "time_to_first_non_empty_ms": time_to_first_non_empty_ms,
        "time_to_final_correct_ms": time_to_final_correct_ms,
    }


def compute_coverage_trajectory(queries: list[dict]) -> list[dict]:
    covered_endpoints = set()
    covered_shards = set()
    trajectory = []
    for entry in queries:
        endpoints = set(entry.get("endpoints") or [])
        shards = set(entry.get("shards") or [])
        new_endpoints = sorted(endpoints - covered_endpoints)
        new_shards = sorted(shards - covered_shards)
        covered_endpoints.update(endpoints)
        covered_shards.update(shards)
        trajectory.append({
            "query_index": entry.get("query_index"),
            "endpoints": sorted(endpoints),
            "new_endpoints": new_endpoints,
            "cumulative_endpoints_count": len(covered_endpoints),
            "new_shards": new_shards,
            "cumulative_shards_count": len(covered_shards),
        })
    return trajectory


def compute_sequence_ngrams(trace_structured: list[dict], n_values: list[int]) -> dict:
    events = [
        entry.get("event_type")
        for entry in trace_structured
        if entry.get("event_type") in {
            "llm_request",
            "llm_response",
            "sparql_call",
            "sparql_done",
            "void_fetch_call",
            "void_fetch_done",
        }
    ]
    ngram_stats = {}
    for n in n_values:
        counts = {}
        if n <= 0:
            continue
        for i in range(len(events) - n + 1):
            ngram = " > ".join(events[i:i + n])
            counts[ngram] = counts.get(ngram, 0) + 1
        sorted_counts = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        ngram_stats[f"n={n}"] = [{"ngram": key, "count": count} for key, count in sorted_counts]
    return {
        "event_sequence": events,
        "ngrams": ngram_stats,
    }


def compute_error_recovery(queries: list[dict]) -> dict:
    recovered = 0
    unrecovered = 0
    steps_to_recovery = []
    for idx, entry in enumerate(queries):
        status = entry.get("execution", {}).get("status")
        if status not in {"error", "timeout"}:
            continue
        endpoints = entry.get("endpoints") or []
        recovered_here = False
        for j in range(idx + 1, len(queries)):
            if queries[j].get("endpoints") != endpoints:
                continue
            next_exec = queries[j].get("execution", {})
            if next_exec.get("status") == "ok" and next_exec.get("non_empty"):
                recovered += 1
                steps_to_recovery.append(j - idx)
                recovered_here = True
                break
        if not recovered_here:
            unrecovered += 1
    steps_sorted = sorted(steps_to_recovery)
    avg_steps = sum(steps_sorted) / len(steps_sorted) if steps_sorted else None
    return {
        "recovered_error_count": recovered,
        "unrecovered_error_count": unrecovered,
        "steps_to_recovery": steps_to_recovery,
        "steps_to_recovery_stats": {
            "count": len(steps_sorted),
            "avg": avg_steps,
            "min": steps_sorted[0] if steps_sorted else None,
            "max": steps_sorted[-1] if steps_sorted else None,
        },
    }


def compute_final_query_position(queries: list[dict], final_query: str) -> dict:
    total = len(queries)
    final_idx = None
    for idx, entry in enumerate(queries):
        if final_query and entry.get("query_text", "").strip() == final_query.strip():
            final_idx = idx
    ratio = (final_idx + 1) / total if final_idx is not None and total else None
    return {
        "final_query_index": final_idx,
        "total_queries": total,
        "final_query_position_ratio": ratio,
    }


def compute_tool_usage_intensity(sparql_exchange: list[dict], queries: list[dict]) -> dict:
    tool_counts = {}
    for call in sparql_exchange:
        tool = call.get("tool") or "unknown"
        tool_counts[tool] = tool_counts.get(tool, 0) + 1
    endpoint_counts = {}
    shard_counts = {}
    for entry in queries:
        for endpoint in entry.get("endpoints") or []:
            endpoint_counts[endpoint] = endpoint_counts.get(endpoint, 0) + 1
        for shard in entry.get("shards") or []:
            shard_counts[str(shard)] = shard_counts.get(str(shard), 0) + 1
    return {
        "tool_counts": tool_counts,
        "endpoint_query_counts": endpoint_counts,
        "shard_query_counts": shard_counts,
    }


def write_behavioural_analysis(eval_path: Path) -> Path:
    eval_data = load_eval_json(eval_path)
    dataset = eval_data.get("dataset") or ""
    query_id = str(eval_data.get("query_id") or "")
    question_version = eval_data.get("question_version")
    sparql_exchange = eval_data.get("sparql_exchange") or []
    trace_structured = eval_data.get("trace_structured") or []

    queries, final_query = build_queries_info(sparql_exchange)
    final_result = load_final_result_analysis(eval_path)
    final_correct = None
    if final_result is not None:
        final_correct = final_result.get("matches_ground_truth")
    if final_correct is None:
        final_correct = eval_data.get("matches_ground_truth")

    exploration = compute_exploration_exploitation(queries, final_query)
    switching = compute_endpoint_switching(queries)
    redundancy = compute_query_redundancy(queries)
    correction = build_correction_strands(queries)
    time_to_results = compute_time_to_results(queries, trace_structured, bool(final_correct))
    coverage = compute_coverage_trajectory(queries)
    sequence = compute_sequence_ngrams(trace_structured, [2, 3])
    recovery = compute_error_recovery(queries)
    final_position = compute_final_query_position(queries, final_query)
    tool_usage = compute_tool_usage_intensity(sparql_exchange, queries)

    analysis = {
        "eval_json": str(eval_path),
        "dataset": dataset,
        "query_id": query_id,
        "question_version": question_version,
        "exploration_exploitation": exploration,
        "endpoint_switching": switching,
        "query_redundancy": redundancy,
        "correction_dynamics": correction,
        "time_to_results": time_to_results,
        "coverage_trajectory": coverage,
        "sequence_patterns": sequence,
        "error_recovery": recovery,
        "final_query_position": final_position,
        "tool_usage_intensity": tool_usage,
    }

    out_path = eval_path.parent / "eval_behavioural_analysis.json"
    out_path.write_text(json.dumps(analysis, indent=2))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate eval_behavioural_analysis.json from eval.json.")
    parser.add_argument("eval_json", type=Path, help="Path to eval.json")
    args = parser.parse_args()
    write_behavioural_analysis(args.eval_json)


if __name__ == "__main__":
    main()
