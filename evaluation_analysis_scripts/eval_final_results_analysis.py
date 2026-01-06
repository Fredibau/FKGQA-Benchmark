#!/usr/bin/env python3
"""Analyze final query results per mode and model.

Usage:
  python eval_final_results_analysis.py \
    --root /home/frbauer/Spider/spider_evaluations/evaluation_logs \
    --out /home/frbauer/Spider/spider_evaluations/evaluation_analyses_paper/final_results_analysis.json
"""
from __future__ import annotations

import argparse
import json
import os
import ast
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


def parse_final_output(final_output):
    """Parse final_output to extract result information."""
    if not final_output:
        return None
    
    if isinstance(final_output, dict):
        return final_output
    
    if isinstance(final_output, str):
        try:
            parsed = ast.literal_eval(final_output)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, SyntaxError):
            try:
                parsed = json.loads(final_output)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    
    return None


def extract_result_info(final_output_data):
    """Extract result metrics from parsed final_output."""
    if not final_output_data:
        return {
            'has_results': False,
            'row_count': 0,
            'empty': True,
        }
    
    results = final_output_data.get('results', {})
    bindings = results.get('bindings', []) if isinstance(results, dict) else []
    
    row_count = len(bindings) if isinstance(bindings, list) else 0
    has_results = row_count > 0
    
    return {
        'has_results': has_results,
        'row_count': row_count,
        'empty': not has_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze final query results.")
    parser.add_argument(
        "--root",
        default="/home/frbauer/Spider/spider_evaluations/evaluation_logs",
        help="Root directory with evaluation logs",
    )
    parser.add_argument(
        "--out",
        default="/home/frbauer/Spider/spider_evaluations/evaluation_analyses_paper/final_results_analysis.json",
        help="Output JSON path",
    )
    args = parser.parse_args()
    
    root = Path(args.root)
    
    runs_by_key = defaultdict(list)
    
    eval_files = []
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
        eval_files.append((dirpath, dataset, variant, qver, model))
    
    print(f"Analyzing {len(eval_files)} evaluation runs...")
    
    for dirpath, dataset, variant, qver, model in tqdm(eval_files, desc="Processing"):
        eval_path = os.path.join(dirpath, 'eval.json')
        if not os.path.exists(eval_path):
            continue
        
        try:
            with open(eval_path, 'r', encoding='utf-8') as f:
                eval_data = json.load(f)
        except (json.JSONDecodeError, IOError):
            continue
        
        key = f'{model}_{variant}'
        
        matches_gt = eval_data.get('matches_ground_truth', False)
        final_output = eval_data.get('final_output')
        final_output_data = parse_final_output(final_output)
        result_info = extract_result_info(final_output_data)
        
        runs_by_key[key].append({
            'dataset': dataset,
            'query_id': eval_data.get('query_id'),
            'question_version': eval_data.get('question_version'),
            'matches_ground_truth': matches_gt,
            'has_results': result_info['has_results'],
            'row_count': result_info['row_count'],
            'empty': result_info['empty'],
        })
    
    summary = {
        'by_model_variant': {},
    }
    
    for key in sorted(runs_by_key.keys()):
        runs = runs_by_key[key]
        total_runs = len(runs)
        
        matches_gt_runs = [r for r in runs if r['matches_ground_truth']]
        has_results_runs = [r for r in runs if r['has_results']]
        empty_runs = [r for r in runs if r['empty']]
        
        row_counts = [r['row_count'] for r in runs if r['has_results']]
        
        summary['by_model_variant'][key] = {
            'total_runs': total_runs,
            'matches_ground_truth': {
                'count': len(matches_gt_runs),
                'rate_pct': round(len(matches_gt_runs) / total_runs * 100, 2) if total_runs > 0 else 0,
            },
            'has_results': {
                'count': len(has_results_runs),
                'rate_pct': round(len(has_results_runs) / total_runs * 100, 2) if total_runs > 0 else 0,
            },
            'empty_results': {
                'count': len(empty_runs),
                'rate_pct': round(len(empty_runs) / total_runs * 100, 2) if total_runs > 0 else 0,
            },
            'result_row_counts': {
                'count': len(row_counts),
                'avg': round(mean(row_counts), 2) if row_counts else None,
                'median': round(median(row_counts), 2) if row_counts else None,
                'min': min(row_counts) if row_counts else None,
                'max': max(row_counts) if row_counts else None,
            },
        }
    
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

