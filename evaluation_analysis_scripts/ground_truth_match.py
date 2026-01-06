import json
import re
from collections import Counter
from decimal import Decimal, InvalidOperation, ROUND_DOWN
from pathlib import Path


def load_ground_truth(path: str | Path) -> dict | None:
    gt_path = Path(path)
    if not gt_path.exists():
        return None
    try:
        return json.loads(gt_path.read_text())
    except Exception:
        return None


def extract_result_rows(parsed_output: dict) -> list[dict]:
    if not parsed_output:
        return []

    if "raw_parsed" in parsed_output:
        raw = parsed_output.get("raw_parsed", {})
    else:
        raw = parsed_output

    if isinstance(raw, list) and len(raw) > 1 and isinstance(raw[1], dict) and "text" in raw[1]:
        try:
            raw = json.loads(raw[1]["text"])
        except Exception:
            return []

    if not isinstance(raw, dict):
        return []

    results = raw.get("results", {})
    bindings = results.get("bindings", [])
    rows = []
    for binding in bindings:
        row = {}
        for var, val in binding.items():
            if isinstance(val, dict) and "value" in val:
                row[var] = str(val.get("value"))
        rows.append(row)
    return rows


def _extract_avg_vars(query: str, gt_vars: list[str]) -> set[str]:
    if not query:
        return set()
    matches = re.findall(r"avg\\s*\\([^)]*\\)\\s*as\\s*\\?([A-Za-z0-9_]+)", query, flags=re.IGNORECASE)
    if matches:
        return set(matches)
    if "avg(" in query.lower():
        return set(gt_vars)
    return set()


def _is_flights_dataset(ground_truth: dict) -> bool:
    dataset = ground_truth.get("kg") or ground_truth.get("kg_name") or ""
    return "flight" in str(dataset).lower()


def _is_most_least_question(question: str) -> bool:
    if not question:
        return False
    lowered = question.lower()
    return "most" in lowered or "least" in lowered


def _non_agg_vars(gt_vars: list[str]) -> list[str]:
    return [var for var in gt_vars if "aggregation" not in var.lower()]


def _normalize_number(value: str) -> str | None:
    try:
        num = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    normalized = num.to_integral_value(rounding=ROUND_DOWN)
    return str(normalized)


def _normalize_value(value: str | None, use_avg_precision: bool) -> str | None:
    if value is None:
        return None
    normalized = _normalize_number(value)
    if normalized is not None:
        return normalized
    return str(value)


def compare_rows(
    result_rows: list[dict],
    gt_rows: list[dict],
    gt_vars: list[str],
    avg_vars: set[str],
) -> bool:
    if not gt_rows:
        return True

    if not result_rows:
        return False

    if len(gt_vars) == 1:
        use_avg_precision = gt_vars[0] in avg_vars
        gt_values = sorted(
            [_normalize_value(row.get(gt_vars[0]), use_avg_precision) for row in gt_rows if gt_vars[0] in row]
        )
        result_values = sorted(
            [_normalize_value(next(iter(row.values())), use_avg_precision) for row in result_rows if row]
        )
        return gt_values == result_values

    result_vars = list(result_rows[0].keys()) if result_rows else []
    if result_vars and set(result_vars) != set(gt_vars) and len(result_vars) == len(gt_vars):
        def normalize_row_values(row: dict) -> tuple:
            use_avg_precision = bool(avg_vars)
            return tuple(sorted(_normalize_value(value, use_avg_precision) for value in row.values()))

        gt_set = sorted([normalize_row_values(row) for row in gt_rows])
        result_set = sorted([normalize_row_values(row) for row in result_rows])
        return gt_set == result_set

    gt_set = sorted([tuple(_normalize_value(row.get(var), var in avg_vars) for var in gt_vars) for row in gt_rows])
    result_set = sorted(
        [tuple(_normalize_value(row.get(var), var in avg_vars) for var in gt_vars) for row in result_rows]
    )
    return gt_set == result_set


def _value_multiset(rows: list[dict], vars_order: list[str], avg_vars: set[str]) -> Counter:
    counts = Counter()
    for row in rows:
        values = [_normalize_value(row.get(var), var in avg_vars) for var in vars_order]
        counts[tuple(sorted(values))] += 1
    return counts


def _abstract_match(
    result_rows: list[dict],
    gt_rows: list[dict],
    gt_vars: list[str],
    avg_vars: set[str],
) -> bool:
    if not result_rows or not gt_rows or not gt_vars:
        return False
    result_vars = list(result_rows[0].keys())
    if len(result_vars) < len(gt_vars):
        return False

    gt_counts = _value_multiset(gt_rows, gt_vars, avg_vars)
    if not gt_counts:
        return False

    if len(result_vars) == len(gt_vars):
        return _value_multiset(result_rows, result_vars, avg_vars) == gt_counts

    # Try to match any subset of result columns against the ground truth values.
    from itertools import combinations

    for subset in combinations(result_vars, len(gt_vars)):
        if _value_multiset(result_rows, list(subset), avg_vars) == gt_counts:
            return True
    return False


def evaluate_match(parsed_output: dict, ground_truth: dict | None) -> bool | None:
    if not ground_truth:
        return None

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

    if not gt_vars:
        return None

    avg_vars = _extract_avg_vars(ground_truth.get("query", ""), gt_vars)
    result_rows = extract_result_rows(parsed_output)
    if compare_rows(result_rows, gt_rows, gt_vars, avg_vars):
        return True
    if _abstract_match(result_rows, gt_rows, gt_vars, avg_vars):
        return True

    if _is_flights_dataset(ground_truth) and _is_most_least_question(ground_truth.get("question", "")):
        reduced_vars = _non_agg_vars(gt_vars)
        if reduced_vars:
            reduced_gt_rows = [
                {var: row.get(var) for var in reduced_vars if var in row} for row in gt_rows
            ]
            reduced_avg_vars = {var for var in avg_vars if var in reduced_vars}
            if compare_rows(result_rows, reduced_gt_rows, reduced_vars, reduced_avg_vars):
                return True
            if _abstract_match(result_rows, reduced_gt_rows, reduced_vars, reduced_avg_vars):
                return True
    return False
