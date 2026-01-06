#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path
from statistics import mean, median


def load_eval_json(path: Path) -> dict:
    return json.loads(path.read_text())


def parse_iso_ts(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        # Expected format: 2026-01-04T22:23:19.510253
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


def compute_durations_ms(pairs: list[tuple[dict, dict]]) -> list[float]:
    durations = []
    for start, end in pairs:
        start_ts = parse_iso_ts(start.get("timestamp"))
        end_ts = parse_iso_ts(end.get("timestamp"))
        if start_ts is None or end_ts is None:
            continue
        durations.append(max(0.0, (end_ts - start_ts) * 1000))
    return durations


def durations_by_tool(pairs: list[tuple[dict, dict]]) -> dict:
    by_tool = {}
    for start, end in pairs:
        tool_name = start.get("tool_name") or "unknown"
        start_ts = parse_iso_ts(start.get("timestamp"))
        end_ts = parse_iso_ts(end.get("timestamp"))
        if start_ts is None or end_ts is None:
            continue
        by_tool.setdefault(tool_name, []).append(max(0.0, (end_ts - start_ts) * 1000))
    return by_tool


def summarize_durations(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "avg_ms": None, "median_ms": None, "min_ms": None, "max_ms": None}
    return {
        "count": len(values),
        "avg_ms": mean(values),
        "median_ms": median(values),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def summarize_numeric(values: list[int | float]) -> dict:
    if not values:
        return {"count": 0, "avg": None, "median": None, "min": None, "max": None}
    return {
        "count": len(values),
        "avg": mean(values),
        "median": median(values),
        "min": min(values),
        "max": max(values),
    }


def pair_events(entries: list[dict], start_type: str, end_type: str) -> list[tuple[dict, dict]]:
    pairs = []
    current = None
    for entry in entries:
        if entry.get("event_type") == start_type:
            current = entry
        elif entry.get("event_type") == end_type and current is not None:
            pairs.append((current, entry))
            current = None
    return pairs


def extract_service_blocks(query: str) -> list[dict]:
    if not query:
        return []
    blocks = []
    matches = list(re.finditer(r"(?i)SERVICE\s*<([^>]+)>", query))
    for match in matches:
        blocks.append({"endpoint": match.group(1)})
    return blocks


def extract_operators(query: str) -> list[str]:
    if not query:
        return []
    ops = [
        "SELECT",
        "WHERE",
        "FILTER",
        "UNION",
        "OPTIONAL",
        "ORDER BY",
        "GROUP BY",
        "HAVING",
        "LIMIT",
        "OFFSET",
        "DISTINCT",
        "COUNT",
        "SUM",
        "MIN",
        "MAX",
        "AVG",
        "SERVICE",
        "VALUES",
        "BIND",
        "MINUS",
        "EXISTS",
        "NOT EXISTS",
        "REGEX",
        "GRAPH",
    ]
    found = []
    query_upper = query.upper()
    for op in ops:
        if op in query_upper:
            found.append(op)
    return found


def count_operator(query: str, op: str) -> int:
    if not query:
        return 0
    return len(re.findall(rf"(?i)\\b{re.escape(op)}\\b", query))


def parse_sparql_algebra(query: str):
    try:
        from rdflib.plugins.sparql import parser, algebra
        parsed = parser.parseQuery(query)
        translated = algebra.translateQuery(parsed)
        return translated.algebra
    except Exception:
        return None


def walk_algebra(node, visitor, service_depth: int = 0):
    if node is None:
        return
    if hasattr(node, "name") and hasattr(node, "keys"):
        visitor(node, service_depth)
        for value in node.values():
            walk_algebra_value(value, visitor, service_depth)
    elif isinstance(node, (list, tuple)):
        for item in node:
            walk_algebra_value(item, visitor, service_depth)
    elif isinstance(node, dict):
        for value in node.values():
            walk_algebra_value(value, visitor, service_depth)


def walk_algebra_value(value, visitor, service_depth: int):
    if value is None:
        return
    if hasattr(value, "name") and hasattr(value, "keys"):
        next_depth = service_depth + 1 if value.name in ("ServiceGraphPattern", "ServiceGraphPatternSilent") else service_depth
        walk_algebra(value, visitor, next_depth)
    elif isinstance(value, (list, tuple, dict)):
        walk_algebra(value, visitor, service_depth)


def analyze_service_patterns(query: str) -> list[dict]:
    algebra = parse_sparql_algebra(query)
    if algebra is None:
        return []
    analyses = []

    def visitor(node, depth):
        if node.name not in ("ServiceGraphPattern", "ServiceGraphPatternSilent"):
            return
        endpoint = None
        term = node.get("term")
        if term is not None:
            endpoint = str(term)
        graph = node.get("graph")
        bgp_counts = []
        triple_counts = []

        def graph_visitor(subnode, _depth):
            if subnode.name == "TriplesBlock":
                triples = subnode.get("triples") or []
                bgp_counts.append(1)
                triple_counts.append(len(triples))

        walk_algebra(graph, graph_visitor, depth)
        analyses.append({
            "endpoint": endpoint,
            "bgp_count": len(bgp_counts),
            "triple_patterns_per_bgp": triple_counts,
        })

    walk_algebra(algebra, visitor, 0)
    return analyses


def count_algebra_nodes(query: str, names: list[str]) -> dict:
    algebra = parse_sparql_algebra(query)
    counts = {name: 0 for name in names}
    if algebra is None:
        return counts

    def visitor(node, _depth):
        if node.name in counts:
            counts[node.name] += 1

    walk_algebra(algebra, visitor, 0)
    return counts


def service_depth_max(query: str) -> int | None:
    algebra = parse_sparql_algebra(query)
    if algebra is None:
        return None
    depths = []

    def visitor(node, depth):
        if node.name in ("ServiceGraphPattern", "ServiceGraphPatternSilent"):
            depths.append(depth)

    walk_algebra(algebra, visitor, 0)
    return max(depths) if depths else None


def extract_tool_result_sizes(sparql_exchange: list[dict]) -> list[int]:
    sizes = []
    for exchange in sparql_exchange:
        if exchange.get("tool") and exchange.get("tool") != "run_sparql_query":
            continue
        output = exchange.get("output", {})
        if not isinstance(output, dict):
            continue
        results = output.get("results", {})
        bindings = results.get("bindings")
        if isinstance(bindings, list):
            sizes.append(len(bindings))
    return sizes


def aggregate_query_shape(query: str) -> dict:
    service_pattern_stats = analyze_service_patterns(query)
    service_count = len(service_pattern_stats)
    bgp_counts = [item["bgp_count"] for item in service_pattern_stats]
    triple_counts = []
    for item in service_pattern_stats:
        triple_counts.extend(item.get("triple_patterns_per_bgp", []))
    return {
        "service_count": service_count,
        "bgp_counts_per_service": bgp_counts,
        "triple_patterns_per_bgp": triple_counts,
        "service_pattern_details": service_pattern_stats,
    }


def parse_token_usage(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    entries = []
    for line in log_path.read_text().splitlines():
        if "TOKEN_USAGE" not in line:
            continue
        try:
            payload = line.split("TOKEN_USAGE", 1)[1].strip(": ").strip()
            data = json.loads(payload)
            entries.append(data)
        except Exception:
            continue
    return entries


def summarize_token_usage(entries: list[dict]) -> dict:
    prompt = []
    completion = []
    total = []
    for entry in entries:
        if "prompt_tokens" in entry:
            prompt.append(entry["prompt_tokens"])
        if "input_tokens" in entry:
            prompt.append(entry["input_tokens"])
        if "completion_tokens" in entry:
            completion.append(entry["completion_tokens"])
        if "output_tokens" in entry:
            completion.append(entry["output_tokens"])
        if "total_tokens" in entry:
            total.append(entry["total_tokens"])
    return {
        "prompt_tokens": summarize_numeric(prompt),
        "completion_tokens": summarize_numeric(completion),
        "total_tokens": summarize_numeric(total),
    }


def error_taxonomy(errors: list[str]) -> dict:
    counts = {
        "timeout": 0,
        "parse": 0,
        "connection": 0,
        "http": 0,
        "max_turns": 0,
        "other": 0,
    }
    for err in errors:
        if not err:
            continue
        lower = err.lower()
        if "timeout" in lower or "timed out" in lower:
            counts["timeout"] += 1
        elif "parse" in lower:
            counts["parse"] += 1
        elif "connection" in lower or "refused" in lower:
            counts["connection"] += 1
        elif "http" in lower or "status" in lower:
            counts["http"] += 1
        elif "maxturns" in lower:
            counts["max_turns"] += 1
        else:
            counts["other"] += 1
    return counts


def count_retries(log_path: Path) -> int:
    if not log_path.exists():
        return 0
    count = 0
    for line in log_path.read_text().splitlines():
        if "retry" in line.lower():
            count += 1
    return count


def has_final_query_output(last_output: dict) -> bool:
    if not isinstance(last_output, dict):
        return False
    if "error" in last_output:
        return True
    results = last_output.get("results", {})
    bindings = results.get("bindings", None)
    return bindings is not None


def normalize_tool_events(entries: list[dict]) -> list[dict]:
    tool_call_map = {
        "tool_call": None,
        "sparql_call": "run_sparql_query",
        "void_fetch_call": "get_void_descriptions",
        "submit_query_call": "submit_final_query_and_end_the_whole_session",
    }
    tool_done_map = {
        "tool_done": None,
        "sparql_done": "run_sparql_query",
        "void_fetch_done": "get_void_descriptions",
        "submit_query_done": "submit_final_query_and_end_the_whole_session",
    }

    normalized: list[dict] = []
    for entry in entries:
        event_type = entry.get("event_type")
        if event_type in tool_call_map:
            new_entry = dict(entry)
            new_entry["event_type"] = "tool_call"
            if not new_entry.get("tool_name"):
                new_entry["tool_name"] = tool_call_map[event_type] or entry.get("tool_name")
            normalized.append(new_entry)
            continue
        if event_type in tool_done_map:
            new_entry = dict(entry)
            new_entry["event_type"] = "tool_done"
            if not new_entry.get("tool_name"):
                new_entry["tool_name"] = tool_done_map[event_type] or entry.get("tool_name")
            normalized.append(new_entry)
            continue
        normalized.append(entry)
    return normalized


def write_descriptive_analysis(eval_path: Path) -> Path:
    eval_data = load_eval_json(eval_path)
    entries = normalize_tool_events(eval_data.get("trace_structured") or [])
    sparql_exchange = eval_data.get("sparql_exchange") or []

    llm_pairs = pair_events(entries, "llm_request", "llm_response")
    tool_pairs = pair_events(entries, "tool_call", "tool_done")
    llm_durations = compute_durations_ms(llm_pairs)
    tool_durations = compute_durations_ms(tool_pairs)
    tool_durations_by_type = durations_by_tool(tool_pairs)

    llm_calls = [entry for entry in entries if entry.get("event_type") == "llm_request"]
    tool_calls = [entry for entry in entries if entry.get("event_type") == "tool_call"]
    tool_types = sorted({call.get("tool_name", "run_sparql_query") for call in tool_calls})

    sequence = []
    for entry in entries:
        if entry.get("event_type") == "llm_request":
            sequence.append("llm")
        elif entry.get("event_type") == "tool_call":
            sequence.append(entry.get("tool_name", "run_sparql_query"))

    final_query = ""
    submit_query = ""
    for call in reversed(sparql_exchange):
        if call.get("tool") in {"submit_final_query", "submit_final_query_and_end_the_whole_session"}:
            input_data = call.get("input") or {}
            if isinstance(input_data, dict) and input_data.get("query"):
                submit_query = input_data.get("query") or ""
                break
    if submit_query:
        final_query = submit_query
    else:
        for call in reversed(sparql_exchange):
            if call.get("tool") == "run_sparql_query" and call.get("query"):
                final_query = call.get("query") or ""
                break
    final_output = sparql_exchange[-1].get("output") if sparql_exchange else {}
    service_pattern_stats = analyze_service_patterns(final_query or "")
    endpoints = [block["endpoint"] for block in service_pattern_stats if block.get("endpoint")]
    patterns = [tuple(block.get("triple_patterns_per_bgp") or []) for block in service_pattern_stats]
    same_bgp = None
    if patterns:
        same_bgp = all(p == patterns[0] for p in patterns)

    errors = []
    final_output_text = eval_data.get("final_output", "") or ""
    if isinstance(final_output_text, str) and final_output_text.startswith("ERROR"):
        errors.append(final_output_text)
    for exchange in sparql_exchange:
        output = exchange.get("output", {})
        if isinstance(output, dict) and "error" in output:
            errors.append(output.get("error"))

    start_ts = eval_data.get("execution_time", {}).get("start")
    end_ts = eval_data.get("execution_time", {}).get("end")
    start_s = parse_iso_ts(start_ts)
    end_s = parse_iso_ts(end_ts)
    pipeline_ms = (end_s - start_s) * 1000 if start_s is not None and end_s is not None else None

    query_result_sizes = extract_tool_result_sizes(sparql_exchange)
    query_shapes = [
        aggregate_query_shape(exchange.get("query", ""))
        for exchange in sparql_exchange
        if exchange.get("tool") == "run_sparql_query"
    ]
    service_counts = [shape["service_count"] for shape in query_shapes]
    bgp_counts = []
    triple_counts = []
    for shape in query_shapes:
        bgp_counts.extend(shape.get("bgp_counts_per_service", []))
        triple_counts.extend(shape.get("triple_patterns_per_bgp", []))

    log_path = eval_path.parent / "mcp.log"
    token_entries = parse_token_usage(eval_path.parent / "token_usage.log")

    analysis = {
        "eval_json": str(eval_path),
        "events_total": len(llm_pairs) + len(tool_pairs),
        "llm_calls": len(llm_calls),
        "tool_calls": len(tool_calls),
        "tool_types": tool_types,
        "errors": [e for e in errors if e],
        "error_taxonomy_counts": error_taxonomy([e for e in errors if e]),
        "retry_count": count_retries(log_path),
        "pipeline_duration_ms": pipeline_ms,
        "llm_call_durations_ms": llm_durations,
        "tool_call_durations_ms": tool_durations,
        "llm_duration_stats": summarize_durations(llm_durations),
        "tool_duration_stats": summarize_durations(tool_durations),
        "tool_duration_stats_by_type": {k: summarize_durations(v) for k, v in tool_durations_by_type.items()},
        "token_usage_stats": summarize_token_usage(token_entries),
        "sequence_pattern": sequence,
        "final_query_output_present": has_final_query_output(final_output),
        "final_query_services_count": len(service_pattern_stats),
        "final_query_service_endpoints": endpoints,
        "final_query_service_bgps_same": same_bgp,
        "final_query_operators": extract_operators(final_query or ""),
        "final_query_service_depth_max": service_depth_max(final_query or ""),
        "final_query_union_count": count_algebra_nodes(final_query or "", ["Union"]).get("Union", 0),
        "final_query_filter_count": count_algebra_nodes(final_query or "", ["Filter"]).get("Filter", 0),
        "final_query_optional_count": count_algebra_nodes(final_query or "", ["OptionalGraphPattern"]).get("OptionalGraphPattern", 0),
        "final_query_group_by_count": count_operator(final_query or "", "GROUP BY"),
        "final_query_order_by_count": count_operator(final_query or "", "ORDER BY"),
        "final_query_having_count": count_operator(final_query or "", "HAVING"),
        "final_query_limit_count": count_operator(final_query or "", "LIMIT"),
        "final_query_offset_count": count_operator(final_query or "", "OFFSET"),
        "query_result_sizes": query_result_sizes,
        "query_result_size_stats": summarize_numeric(query_result_sizes),
        "query_shapes": query_shapes,
        "query_service_count_stats": summarize_numeric(service_counts),
        "query_bgp_count_stats": summarize_numeric(bgp_counts),
        "query_triple_pattern_count_stats": summarize_numeric(triple_counts),
    }

    out_path = eval_path.parent / "eval_descriptive_analysis.json"
    out_path.write_text(json.dumps(analysis, indent=2))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate eval_descriptive_analysis.json from eval.json.")
    parser.add_argument("eval_json", type=Path, help="Path to eval.json")
    args = parser.parse_args()

    write_descriptive_analysis(args.eval_json)


if __name__ == "__main__":
    main()
