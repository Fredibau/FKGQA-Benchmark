#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path


LEVEL_ORDER = [
    "non_empty",
    "balanced_braces",
    "balanced_parens",
    "balanced_quotes",
    "has_query_type",
    "prefixes_ok",
    "has_service",
    "service_syntax_ok",
    "parse_ok",
    "algebra_ok",
    "has_triple_patterns",
]


def load_eval_json(path: Path) -> dict:
    return json.loads(path.read_text())


def extract_queries(eval_data: dict) -> list[dict]:
    sparql_exchange = eval_data.get("sparql_exchange") or []
    queries = []
    for idx, entry in enumerate(sparql_exchange):
        query = entry.get("query") or ""
        if not query:
            continue
        output = entry.get("output") or {}
        queries.append({"index": idx, "query": query, "output": output})
    return queries


def detect_query_type(query: str) -> str | None:
    if not query:
        return None
    match = re.search(r"(?i)\b(SELECT|ASK|CONSTRUCT|DESCRIBE)\b", query)
    if match:
        return match.group(1).upper()
    return None


def braces_balanced(query: str) -> bool:
    if not query:
        return False
    depth = 0
    for char in query:
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def parens_balanced(query: str) -> bool:
    if not query:
        return False
    depth = 0
    for char in query:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def quotes_balanced(query: str) -> bool:
    if not query:
        return False
    single = 0
    double = 0
    escaped = False
    for char in query:
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == "'":
            single ^= 1
        elif char == '"':
            double ^= 1
    return single == 0 and double == 0


def extract_prefixes(query: str) -> dict:
    declared = {}
    for match in re.finditer(r"(?im)^\s*PREFIX\s+([A-Za-z_][\w\-]*)\s*:\s*<([^>]+)>", query):
        declared[match.group(1)] = match.group(2)
    used = set()
    for line in query.splitlines():
        if re.match(r"(?im)^\s*PREFIX\b", line):
            continue
        sanitized = re.sub(r"<[^>]+>", " ", line)
        for match in re.finditer(r"\b([A-Za-z_][\w\-]*)\s*:[^\s>\)\}\]]+", sanitized):
            prefix = match.group(1)
            if prefix.lower() in {"http", "https"}:
                continue
            used.add(prefix)
    undefined = sorted(p for p in used if p not in declared)
    return {
        "declared": declared,
        "used": sorted(used),
        "undefined": undefined,
    }


def extract_service_iris(query: str) -> list[str]:
    if not query:
        return []
    return [m.group(1) for m in re.finditer(r"(?i)SERVICE\s*<([^>]+)>", query)]


def service_blocks_non_empty(query: str) -> bool:
    if not query:
        return False
    for match in re.finditer(r"(?i)SERVICE\s*<[^>]+>\s*\{", query):
        start = match.end()
        depth = 1
        idx = start
        while idx < len(query):
            char = query[idx]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    body = query[start:idx].strip()
                    if not body:
                        return False
                    break
            idx += 1
        if depth != 0:
            return False
    return True


def parse_sparql(query: str):
    try:
        from rdflib.plugins.sparql import parser, algebra
        parsed = parser.parseQuery(query)
        translated = algebra.translateQuery(parsed)
        return parsed, translated, None
    except Exception as exc:
        return None, None, str(exc)


def compute_level_reached(levels: dict) -> int:
    reached = 0
    for name in LEVEL_ORDER:
        if levels.get(name):
            reached += 1
        else:
            break
    return reached


def analyze_query(query: str) -> dict:
    query_type = detect_query_type(query)
    prefixes = extract_prefixes(query)
    service_iris = extract_service_iris(query)
    has_service = bool(service_iris)
    levels = {
        "non_empty": bool(query.strip()),
        "balanced_braces": braces_balanced(query),
        "balanced_parens": parens_balanced(query),
        "balanced_quotes": quotes_balanced(query),
        "has_query_type": query_type is not None,
        "prefixes_ok": not prefixes.get("undefined"),
        "has_service": has_service,
        "service_syntax_ok": has_service and service_blocks_non_empty(query),
        "parse_ok": False,
        "algebra_ok": False,
        "has_triple_patterns": False,
    }
    parse_error = None
    algebra_error = None
    parsed, translated, err = parse_sparql(query)
    if err is None and parsed is not None:
        levels["parse_ok"] = True
        if translated is not None:
            levels["algebra_ok"] = True
            triple_count = count_triples_from_algebra(translated.algebra)
            levels["has_triple_patterns"] = triple_count > 0
    else:
        parse_error = err
        algebra_error = err
    return {
        "query_type": query_type,
        "prefixes_declared": prefixes.get("declared", {}),
        "prefixes_used": prefixes.get("used", []),
        "undefined_prefixes": prefixes.get("undefined", []),
        "service_iris": service_iris,
        "levels": levels,
        "level_reached": compute_level_reached(levels),
        "parse_error": parse_error,
        "algebra_error": algebra_error,
    }


def count_triples_from_algebra(node) -> int:
    if node is None:
        return 0
    if hasattr(node, "name") and hasattr(node, "keys"):
        if node.name in ("BGP", "TriplesBlock"):
            triples = node.get("triples") or []
            return len(triples)
        return sum(count_triples_from_algebra(v) for v in node.values())
    if isinstance(node, dict):
        return sum(count_triples_from_algebra(v) for v in node.values())
    if isinstance(node, (list, tuple)):
        return sum(count_triples_from_algebra(v) for v in node)
    return 0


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
        error_text = str(output.get("error") or "")
        if not error_text and isinstance(output.get("raw_text"), str):
            error_text = output.get("raw_text") or ""
    error_lower = error_text.lower()
    timeout = "timeout" in error_lower or "timed out" in error_lower
    rows = extract_result_rows(output)
    row_count = len(rows)
    status = "ok"
    if timeout:
        status = "timeout"
    elif error_text:
        status = "error"
    empty = row_count == 0
    return {
        "status": status,
        "timeout": timeout,
        "error_text": error_text if error_text else None,
        "row_count": row_count,
        "empty": empty,
        "non_empty": row_count > 0,
    }


def write_sparql_syntax_analysis(eval_path: Path) -> Path:
    eval_data = load_eval_json(eval_path)
    dataset = eval_data.get("dataset") or ""
    query_id = str(eval_data.get("query_id") or "")
    question_version = eval_data.get("question_version")
    queries = extract_queries(eval_data)
    submit_query = ""
    for call in reversed(eval_data.get("sparql_exchange") or []):
        if call.get("tool") in {"submit_final_query", "submit_final_query_and_end_the_whole_session"}:
            input_data = call.get("input") or {}
            if isinstance(input_data, dict) and input_data.get("query"):
                submit_query = input_data.get("query") or ""
                break

    analyses = []
    for entry in queries:
        analysis = analyze_query(entry["query"])
        execution = classify_execution(entry.get("output") or {})
        analysis["execution"] = execution
        analysis["query_index"] = entry["index"]
        analysis["query_text"] = entry["query"]
        analyses.append(analysis)

    final_entry = analyses[-1] if analyses else None
    if submit_query:
        for entry in analyses:
            if entry.get("query_text", "").strip() == submit_query.strip():
                final_entry = entry
                break
    analysis_out = {
        "eval_json": str(eval_path),
        "dataset": dataset,
        "query_id": query_id,
        "question_version": question_version,
        "level_order": LEVEL_ORDER,
        "queries": analyses,
    }
    if final_entry:
        analysis_out["final_query_text"] = submit_query or final_entry.get("query_text")
        analysis_out["final_query_type"] = final_entry.get("query_type")
        analysis_out["final_query_levels"] = final_entry.get("levels")
        analysis_out["final_query_level_reached"] = final_entry.get("level_reached")
        analysis_out["final_query_parse_error"] = final_entry.get("parse_error")
        analysis_out["final_query_algebra_error"] = final_entry.get("algebra_error")
        analysis_out["final_query_execution"] = final_entry.get("execution")
    analysis_out["summary"] = summarize_queries(analyses)

    out_path = eval_path.parent / "eval_sparql_syntax_analysis.json"
    out_path.write_text(json.dumps(analysis_out, indent=2))
    return out_path


def summarize_queries(analyses: list[dict]) -> dict:
    total = len(analyses)
    if total == 0:
        return {
            "total_queries": 0,
            "level_reached": {"avg": None, "min": None, "max": None},
            "levels_pass_rate": {},
            "execution": {},
        }
    level_counts = {name: 0 for name in LEVEL_ORDER}
    level_reached_values = []
    execution_status = {}
    empty_count = 0
    non_empty_count = 0
    timeout_count = 0
    error_count = 0
    for entry in analyses:
        levels = entry.get("levels") or {}
        for name in LEVEL_ORDER:
            if levels.get(name):
                level_counts[name] += 1
        level_reached_values.append(entry.get("level_reached") or 0)
        execution = entry.get("execution") or {}
        status = execution.get("status") or "unknown"
        execution_status[status] = execution_status.get(status, 0) + 1
        if execution.get("timeout"):
            timeout_count += 1
        if status == "error":
            error_count += 1
        if execution.get("empty"):
            empty_count += 1
        if execution.get("non_empty"):
            non_empty_count += 1

    levels_pass_rate = {
        name: level_counts[name] / total
        for name in LEVEL_ORDER
    }
    level_reached_avg = sum(level_reached_values) / total
    return {
        "total_queries": total,
        "level_reached": {
            "avg": level_reached_avg,
            "min": min(level_reached_values),
            "max": max(level_reached_values),
        },
        "levels_pass_number": level_counts,
        "levels_pass_rate": levels_pass_rate,
        "execution": {
            "status_counts": execution_status,
            "timeout_count": timeout_count,
            "error_count": error_count,
            "empty_count": empty_count,
            "non_empty_count": non_empty_count,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate eval_sparql_syntax_analysis.json from eval.json.")
    parser.add_argument("eval_json", type=Path, help="Path to eval.json")
    args = parser.parse_args()

    write_sparql_syntax_analysis(args.eval_json)


if __name__ == "__main__":
    main()
