#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path


def load_eval_json(path: Path) -> dict:
    return json.loads(path.read_text())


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


def collect_queried_shards(sparql_exchange: list[dict]) -> list[int]:
    endpoints = []
    for call in sparql_exchange:
        tool = call.get("tool")
        query = call.get("query")
        if tool == "run_sparql_query" and isinstance(query, str):
            endpoints.extend(extract_service_endpoints(query))
        elif tool is None and isinstance(query, str):
            endpoints.extend(extract_service_endpoints(query))
    return shards_from_endpoints(endpoints)


def collect_void_retrieved_shards(sparql_exchange: list[dict]) -> list[int]:
    endpoints = []
    for call in sparql_exchange:
        if call.get("tool") != "get_void_descriptions":
            continue
        input_data = call.get("input") or {}
        if isinstance(input_data, dict):
            endpoint = input_data.get("endpoint")
            if endpoint:
                endpoints.append(str(endpoint))
            endpoints.extend([str(e) for e in input_data.get("endpoints") or []])
        output = call.get("output") or {}
        results = output.get("results") if isinstance(output, dict) else None
        if isinstance(results, list):
            for item in results:
                if isinstance(item, dict) and item.get("endpoint"):
                    endpoints.append(str(item.get("endpoint")))
    return shards_from_endpoints(endpoints)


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


def summarize_exploratory(queries: list[dict]) -> dict:
    total = len(queries)
    if total == 0:
        return {
            "count": 0,
            "status_counts": {},
            "row_count_stats": {"count": 0, "avg": None, "min": None, "max": None},
            "endpoints": [],
            "query_indices": [],
        }
    status_counts = {}
    row_counts = []
    endpoints = set()
    indices = []
    for entry in queries:
        execution = entry.get("execution") or {}
        status = execution.get("status") or "unknown"
        status_counts[status] = status_counts.get(status, 0) + 1
        row_counts.append(execution.get("row_count") or 0)
        endpoints.update(entry.get("endpoints") or [])
        indices.append(entry.get("query_index"))
    row_counts_sorted = sorted(row_counts)
    avg = sum(row_counts_sorted) / total if total else None
    return {
        "count": total,
        "status_counts": status_counts,
        "row_count_stats": {
            "count": total,
            "avg": avg,
            "min": row_counts_sorted[0],
            "max": row_counts_sorted[-1],
        },
        "endpoints": sorted(endpoints),
        "query_indices": indices,
    }


def build_correction_strands(sparql_exchange: list[dict]) -> tuple[list[dict], list[int]]:
    entries = []
    for idx, call in enumerate(sparql_exchange):
        tool = call.get("tool")
        query = call.get("query") or ""
        if tool != "run_sparql_query" and not query:
            continue
        if not isinstance(query, str) or not query.strip():
            continue
        endpoints = extract_service_endpoints(query)
        if not endpoints:
            continue
        entries.append({
            "index": idx,
            "query": query,
            "endpoints": sorted(set(endpoints)),
            "output": call.get("output") or {},
        })

    strands = []
    lengths = []
    i = 0
    while i + 1 < len(entries):
        current_key = tuple(entries[i]["endpoints"])
        if tuple(entries[i + 1]["endpoints"]) != current_key:
            i += 1
            continue
        start = i
        end = i + 1
        while end + 1 < len(entries) and tuple(entries[end + 1]["endpoints"]) == current_key:
            end += 1
        seq = entries[start:end + 1]
        length = len(seq)
        lengths.append(length)
        initial = seq[0]
        final = seq[-1]
        strand = {
            "endpoints": list(current_key),
            "start_index": initial["index"],
            "end_index": final["index"],
            "length": length,
            "initial": {
                "query_index": initial["index"],
                "query_text": initial["query"],
                "execution": classify_execution(initial["output"]),
            },
            "intermediate": [
                {
                    "query_index": entry["index"],
                    "query_text": entry["query"],
                    "execution": classify_execution(entry["output"]),
                }
                for entry in seq[1:-1]
            ],
            "final": {
                "query_index": final["index"],
                "query_text": final["query"],
                "execution": classify_execution(final["output"]),
            },
        }
        strands.append(strand)
        i = end + 1

    return strands, lengths


def write_total_pipeline_analysis(eval_path: Path) -> Path:
    eval_data = load_eval_json(eval_path)
    dataset = eval_data.get("dataset") or ""
    query_id = str(eval_data.get("query_id") or "")
    question_version = eval_data.get("question_version")
    endpoints_available = eval_data.get("endpoints_available") or []

    sparql_exchange = eval_data.get("sparql_exchange") or []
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
    queried_shards = collect_queried_shards(sparql_exchange)
    void_retrieved_shards = collect_void_retrieved_shards(sparql_exchange)
    consulted_shards = sorted(set(queried_shards) | set(void_retrieved_shards))

    potential_shards = []
    fanout_entry = find_query_entry(
        load_query_potential_fanout(dataset),
        query_id,
        str(question_version) if question_version is not None else None,
    )
    if fanout_entry:
        potential_shards = sorted(fanout_entry.get("potential_endpoint_ids") or [])

    all_potential_consulted = bool(potential_shards) and set(potential_shards).issubset(set(consulted_shards))
    potential_not_consulted = sorted(set(potential_shards) - set(consulted_shards)) if potential_shards else []
    empty_shards = []
    high_level_root = Path("/home/frbauer/Spider/spider_analyses/high_level_endpoint_descriptions")
    dataset_dir = high_level_root / dataset
    if dataset_dir.exists():
        for desc_file in dataset_dir.glob("shard*.txt"):
            content = desc_file.read_text(encoding="utf-8").strip()
            if content == "This is an empty endpoint.":
                match = re.search(r"shard(\\d+)\\.txt$", desc_file.name)
                if match:
                    empty_shards.append(int(match.group(1)))
    empty_shards = sorted(set(empty_shards))
    correction_strands, correction_lengths = build_correction_strands(sparql_exchange)
    exploratory_queries = []
    for idx, call in enumerate(sparql_exchange):
        query = call.get("query") or ""
        if not isinstance(query, str) or not query.strip():
            continue
        if not call.get("tool") == "run_sparql_query":
            continue
        is_final = bool(final_query and query.strip() == final_query.strip())
        if not is_exploratory_query(query, is_final):
            continue
        endpoints = extract_service_endpoints(query)
        exploratory_queries.append({
            "query_index": idx,
            "query_text": query,
            "endpoints": sorted(set(endpoints)),
            "execution": classify_execution(call.get("output") or {}),
        })
    exploratory_summary = summarize_exploratory(exploratory_queries)

    analysis = {
        "eval_json": str(eval_path),
        "dataset": dataset,
        "query_id": query_id,
        "question_version": question_version,
        "potentially_needed_shards": potential_shards,
        "potentially_needed_shards_count": len(potential_shards),
        "potentially_needed_but_not_consulted_shards": potential_not_consulted,
        "potentially_needed_but_not_consulted_shards_count": len(potential_not_consulted),
        "queried_shards": queried_shards,
        "queried_shards_count": len(queried_shards),
        "void_retrieved_shards": void_retrieved_shards,
        "void_retrieved_shards_count": len(void_retrieved_shards),
        "consulted_shards": consulted_shards,
        "consulted_shards_count": len(consulted_shards),
        "all_potentially_needed_shards_consulted": all_potential_consulted,
        "empty_shards": empty_shards,
        "empty_shards_count": len(empty_shards),
        "query_correction_strands": correction_strands,
        "query_correction_strand_count": len(correction_strands),
        "query_correction_lengths": correction_lengths,
        "exploratory_queries": exploratory_queries,
        "exploratory_summary": exploratory_summary,
    }

    out_path = eval_path.parent / "eval_total_pipeline_analysis.json"
    out_path.write_text(json.dumps(analysis, indent=2))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate eval_total_pipeline_analysis.json from eval.json.")
    parser.add_argument("eval_json", type=Path, help="Path to eval.json")
    args = parser.parse_args()
    write_total_pipeline_analysis(args.eval_json)


if __name__ == "__main__":
    main()
