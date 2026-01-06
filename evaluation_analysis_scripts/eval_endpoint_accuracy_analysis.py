#!/usr/bin/env python3
"""Analyze endpoint consultation accuracy per mode and model.

Usage:
  python eval_endpoint_accuracy_analysis.py \
    --root /home/frbauer/Spider/spider_evaluations/evaluation_logs \
    --out /home/frbauer/Spider/spider_evaluations/evaluation_analyses_paper/endpoint_accuracy_analysis.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze endpoint consultation accuracy.")
    parser.add_argument(
        "--root",
        default="/home/frbauer/Spider/spider_evaluations/evaluation_logs",
        help="Root directory with evaluation logs",
    )
    parser.add_argument(
        "--out",
        default="/home/frbauer/Spider/spider_evaluations/evaluation_analyses_paper/endpoint_accuracy_analysis.json",
        help="Output JSON path",
    )
    args = parser.parse_args()
    
    root = Path(args.root)
    
    runs_by_key = defaultdict(lambda: {
        'successful': [],
        'unsuccessful': [],
    })
    
    pipeline_files = []
    for dirpath, _, filenames in os.walk(root):
        if 'eval_total_pipeline_analysis.json' not in filenames:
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
        pipeline_files.append((dirpath, dataset, variant, qver, model))
    
    print(f"Analyzing {len(pipeline_files)} pipeline analysis files...")
    
    for dirpath, dataset, variant, qver, model in tqdm(pipeline_files, desc="Processing"):
        pipeline_path = os.path.join(dirpath, 'eval_total_pipeline_analysis.json')
        eval_path = os.path.join(dirpath, 'eval.json')
        
        if not os.path.exists(pipeline_path):
            continue
        
        try:
            with open(pipeline_path, 'r', encoding='utf-8') as f:
                pipeline_data = json.load(f)
        except (json.JSONDecodeError, IOError):
            continue
        
        # Check if run was successful
        matches_gt = False
        total_endpoints_available = 0
        if os.path.exists(eval_path):
            try:
                with open(eval_path, 'r', encoding='utf-8') as f:
                    eval_data = json.load(f)
                matches_gt = eval_data.get('matches_ground_truth', False)
                endpoints_available = eval_data.get('endpoints_available', [])
                total_endpoints_available = len(endpoints_available) if isinstance(endpoints_available, list) else 0
            except (json.JSONDecodeError, IOError):
                pass
        
        key = f'{model}_{variant}'
        
        potentially_needed = set(pipeline_data.get('potentially_needed_shards', []))
        potentially_needed_count = pipeline_data.get('potentially_needed_shards_count', 0)
        consulted = set(pipeline_data.get('consulted_shards', []))
        consulted_count = pipeline_data.get('consulted_shards_count', 0)
        all_consulted = pipeline_data.get('all_potentially_needed_shards_consulted', False)
        
        # Trivial query: final query consults all (or nearly all) available endpoints
        # but doesn't need to (potentially_needed is much smaller)
        # We consider it trivial if consulted >= 90% of available AND potentially_needed < consulted
        is_trivial = False
        if total_endpoints_available > 0 and consulted_count > 0:
            consultation_rate = consulted_count / total_endpoints_available
            if consultation_rate >= 0.9 and potentially_needed_count < consulted_count:
                is_trivial = True
        
        run_info = {
            'dataset': dataset,
            'query_id': pipeline_data.get('query_id'),
            'question_version': pipeline_data.get('question_version'),
            'potentially_needed_count': potentially_needed_count,
            'consulted_count': consulted_count,
            'all_consulted': all_consulted,
            'is_trivial': is_trivial,
            'missing_shards': list(potentially_needed - consulted),
            'missing_shards_count': len(potentially_needed - consulted),
        }
        
        if matches_gt:
            runs_by_key[key]['successful'].append(run_info)
        else:
            runs_by_key[key]['unsuccessful'].append(run_info)
    
    summary = {
        'by_model_variant': {},
    }
    
    for key in sorted(runs_by_key.keys()):
        successful = runs_by_key[key]['successful']
        unsuccessful = runs_by_key[key]['unsuccessful']
        all_runs = successful + unsuccessful
        
        def analyze_runs(runs, label):
            if not runs:
                return {
                    'count': 0,
                    'all_consulted_rate_pct': 0,
                    'trivial_rate_pct': 0,
                    'avg_potentially_needed': 0,
                    'avg_consulted': 0,
                    'avg_missing': 0,
                }
            
            all_consulted_count = sum(1 for r in runs if r['all_consulted'])
            trivial_count = sum(1 for r in runs if r['is_trivial'])
            
            return {
                'count': len(runs),
                'all_consulted_count': all_consulted_count,
                'all_consulted_rate_pct': round(all_consulted_count / len(runs) * 100, 2),
                'trivial_count': trivial_count,
                'trivial_rate_pct': round(trivial_count / len(runs) * 100, 2),
                'avg_potentially_needed': round(sum(r['potentially_needed_count'] for r in runs) / len(runs), 2),
                'avg_consulted': round(sum(r['consulted_count'] for r in runs) / len(runs), 2),
                'avg_missing': round(sum(r['missing_shards_count'] for r in runs) / len(runs), 2),
            }
        
        summary['by_model_variant'][key] = {
            'total_runs': len(all_runs),
            'successful_runs': analyze_runs(successful, 'successful'),
            'unsuccessful_runs': analyze_runs(unsuccessful, 'unsuccessful'),
            'all_runs': analyze_runs(all_runs, 'all'),
        }
    
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

