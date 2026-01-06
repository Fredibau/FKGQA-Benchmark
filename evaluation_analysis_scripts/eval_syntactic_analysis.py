#!/usr/bin/env python3
"""Analyze SPARQL query syntax correctness and common pitfalls.

Usage:
  python eval_syntactic_analysis.py \
    --root /home/frbauer/Spider/spider_evaluations/evaluation_logs \
    --out /home/frbauer/Spider/spider_evaluations/evaluation_analyses_paper/syntactic_analysis.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path


def check_sparql_syntax(query_str: str) -> tuple[bool, str | None]:
    """Check SPARQL query syntax and return (is_valid, error_category)."""
    if not query_str or not query_str.strip():
        return False, "empty_query"
    
    query_str = query_str.strip()
    
    # Check for query type
    if not re.search(r'\b(SELECT|CONSTRUCT|ASK|DESCRIBE)\b', query_str, re.IGNORECASE):
        return False, "missing_query_type"
    
    # Check for unmatched braces
    open_braces = query_str.count('{')
    close_braces = query_str.count('}')
    if open_braces != close_braces:
        return False, "unmatched_braces"
    
    # Check for unmatched parentheses
    open_parens = query_str.count('(')
    close_parens = query_str.count(')')
    if open_parens != close_parens:
        return False, "unmatched_parens"
    
    # Check SERVICE syntax
    if 'SERVICE' in query_str.upper():
        service_pattern = r'SERVICE\s*<[^>]+>'
        if not re.search(service_pattern, query_str, re.IGNORECASE):
            return False, "malformed_service"
    
    # Check for basic WHERE clause structure
    if 'SELECT' in query_str.upper() and 'WHERE' not in query_str.upper():
        return False, "missing_where"
    
    # Check for triple patterns (basic check)
    if '{' in query_str and not re.search(r'\?\w+\s+\?\w+\s+[<"]', query_str):
        if not re.search(r'<[^>]+>\s+<[^>]+>', query_str):
            return False, "suspicious_triple_pattern"
    
    return True, None


def extract_queries_from_eval(eval_data: dict) -> list[str]:
    """Extract all SPARQL queries from eval.json."""
    queries = []
    
    # From sparql_exchange
    sparql_exchange = eval_data.get('sparql_exchange', [])
    for exchange in sparql_exchange:
        tool = exchange.get('tool', '').lower()
        if 'run_sparql_query' in tool:
            query = exchange.get('input', {}).get('query') or exchange.get('query')
            if query and isinstance(query, str):
                queries.append(query)
    
    # From final_output
    final_output = eval_data.get('final_output')
    if isinstance(final_output, str):
        try:
            final_data = json.loads(final_output)
            final_q = final_data.get('final_query')
            if final_q and isinstance(final_q, str):
                queries.append(final_q)
        except (json.JSONDecodeError, AttributeError):
            pass
    elif isinstance(final_output, dict):
        final_q = final_output.get('final_query')
        if final_q and isinstance(final_q, str):
            queries.append(final_q)
    
    return queries


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze SPARQL query syntax.")
    parser.add_argument(
        "--root",
        default="/home/frbauer/Spider/spider_evaluations/evaluation_logs",
        help="Root directory with evaluation logs",
    )
    parser.add_argument(
        "--out",
        default="/home/frbauer/Spider/spider_evaluations/evaluation_analyses_paper/syntactic_analysis.json",
        help="Output JSON path",
    )
    args = parser.parse_args()
    
    root = Path(args.root)
    errors_by_category = defaultdict(lambda: defaultdict(int))
    valid_queries = defaultdict(int)
    total_queries = defaultdict(int)
    syntax_errors = defaultdict(lambda: defaultdict(list))
    
    runs_analyzed = 0
    for dirpath, _, filenames in os.walk(root):
        if 'eval.json' not in filenames:
            continue
        rel = os.path.relpath(dirpath, root)
        parts = rel.split(os.sep)
        if len(parts) < 4:
            continue
        dataset, variant, qver, model = parts[0], parts[1], parts[2], parts[3]
        if model not in {'qwen3_8b', 'gpt_5_2_2025_12_11'}:
            continue
        if variant not in {'no_voids', 'with_high_level', 'with_void_tool'}:
            continue
        
        eval_path = os.path.join(dirpath, 'eval.json')
        if not os.path.exists(eval_path):
            continue
        
        try:
            with open(eval_path, 'r', encoding='utf-8') as f:
                eval_data = json.load(f)
        except (json.JSONDecodeError, IOError):
            continue
        
        queries = extract_queries_from_eval(eval_data)
        key = f'{model}_{variant}'
        
        for query in queries:
            total_queries[key] += 1
            is_valid, error_type = check_sparql_syntax(query)
            if is_valid:
                valid_queries[key] += 1
            else:
                errors_by_category[key][error_type] += 1
                if len(syntax_errors[key][error_type]) < 3:
                    syntax_errors[key][error_type].append(query[:150] + '...' if len(query) > 150 else query)
        
        runs_analyzed += 1
    
    summary = {
        'runs_analyzed': runs_analyzed,
        'by_model_variant': {},
    }
    
    for key in sorted(total_queries.keys()):
        total = total_queries[key]
        valid = valid_queries[key]
        invalid = total - valid
        error_breakdown = dict(errors_by_category[key])
        
        summary['by_model_variant'][key] = {
            'total_queries': total,
            'valid_queries': valid,
            'invalid_queries': invalid,
            'validity_rate_pct': round(valid / total * 100, 2) if total > 0 else 0,
            'error_breakdown': error_breakdown,
            'example_errors': {k: v for k, v in syntax_errors[key].items() if v},
        }
    
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

