#!/usr/bin/env python3
"""
Aggregate behavioral analysis across all evaluation runs.
Analyzes exploration/exploitation, endpoint switching, query redundancy,
correction dynamics, time to results, coverage trajectory, sequence patterns,
error recovery, and tool usage intensity.
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm


def safe_float(value: Any) -> Optional[float]:
    """Safely convert value to float, returning None if not possible."""
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def safe_int(value: Any) -> Optional[int]:
    """Safely convert value to int, returning None if not possible."""
    if value is None:
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def collect_values(data: List[Dict], key: str) -> List[Any]:
    """Collect all non-None values for a key from a list of dicts."""
    values = []
    for item in data:
        val = item.get(key)
        if val is not None:
            values.append(val)
    return values


def compute_stats(values: List[float]) -> Dict[str, Any]:
    """Compute statistics for a list of numeric values."""
    if not values:
        return {
            "count": 0,
            "avg": None,
            "median": None,
            "min": None,
            "max": None,
        }
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    return {
        "count": n,
        "avg": sum(values) / n,
        "median": sorted_vals[n // 2] if n % 2 == 1 else (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2,
        "min": sorted_vals[0],
        "max": sorted_vals[-1],
    }


def analyze_behavioural_files(root_dir: Path) -> Dict[str, Any]:
    """Analyze all eval_behavioural_analysis.json files."""
    
    # Find all behavioural analysis files
    pattern = "**/eval_behavioural_analysis.json"
    files = list(root_dir.glob(pattern))
    
    print(f"Analyzing {len(files)} behavioural analysis files...")
    
    # Aggregate data by model and variant
    by_model_variant: Dict[str, List[Dict]] = defaultdict(list)
    
    for file_path in tqdm(files, desc="Processing"):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Extract model and variant from path
            # Path structure: .../variant/qXXX_vY/model/eval_behavioural_analysis.json
            parts = file_path.parts
            model = None
            variant = None
            
            for i, part in enumerate(parts):
                if part in {"no_voids", "with_high_level", "with_void_tool", "with_high_level_void_tool"}:
                    variant = part
                    # Model comes after query_id (qXXX_vY), so skip one part
                    if i + 2 < len(parts):
                        model = parts[i + 2]
                    break
            
            if not model or not variant:
                continue
            
            key = f"{model}_{variant}"
            by_model_variant[key].append(data)
            
        except (json.JSONDecodeError, IOError, KeyError) as e:
            continue
    
    # Aggregate statistics
    results = {
        "by_model_variant": {},
        "summary": {}
    }
    
    for key, runs in by_model_variant.items():
        variant_data = {
            "total_runs": len(runs),
            "exploration_exploitation": {},
            "endpoint_switching": {},
            "query_redundancy": {},
            "correction_dynamics": {},
            "time_to_results": {},
            "coverage_trajectory": {},
            "sequence_patterns": {},
            "error_recovery": {},
            "final_query_position": {},
            "tool_usage_intensity": {},
        }
        
        # Exploration/Exploitation
        exploration_ratios = []
        exploration_counts = []
        exploitation_counts = []
        for run in runs:
            exp = run.get("exploration_exploitation", {})
            ratio = safe_float(exp.get("exploration_ratio"))
            if ratio is not None:
                exploration_ratios.append(ratio)
            exp_count = safe_int(exp.get("exploration_count"))
            if exp_count is not None:
                exploration_counts.append(exp_count)
            exp_count = safe_int(exp.get("exploitation_count"))
            if exp_count is not None:
                exploitation_counts.append(exp_count)
        
        variant_data["exploration_exploitation"] = {
            "exploration_ratio": compute_stats(exploration_ratios),
            "exploration_count": compute_stats(exploration_counts),
            "exploitation_count": compute_stats(exploitation_counts),
        }
        
        # Endpoint switching
        switch_rates = []
        switch_counts = []
        for run in runs:
            switching = run.get("endpoint_switching", {})
            rate = safe_float(switching.get("switch_rate"))
            if rate is not None:
                switch_rates.append(rate)
            count = safe_int(switching.get("switch_count"))
            if count is not None:
                switch_counts.append(count)
        
        variant_data["endpoint_switching"] = {
            "switch_rate": compute_stats(switch_rates),
            "switch_count": compute_stats(switch_counts),
        }
        
        # Query redundancy
        redundancy_ratios = []
        repeated_counts = []
        total_queries = []
        unique_queries = []
        for run in runs:
            redundancy = run.get("query_redundancy", {})
            ratio = safe_float(redundancy.get("repeated_query_ratio"))
            if ratio is not None:
                redundancy_ratios.append(ratio)
            count = safe_int(redundancy.get("repeated_query_count"))
            if count is not None:
                repeated_counts.append(count)
            tq = safe_int(redundancy.get("total_queries"))
            if tq is not None:
                total_queries.append(tq)
            uq = safe_int(redundancy.get("unique_queries"))
            if uq is not None:
                unique_queries.append(uq)
        
        variant_data["query_redundancy"] = {
            "repeated_query_ratio": compute_stats(redundancy_ratios),
            "repeated_query_count": compute_stats(repeated_counts),
            "total_queries": compute_stats(total_queries),
            "unique_queries": compute_stats(unique_queries),
        }
        
        # Correction dynamics
        strand_counts = []
        strand_lengths = []
        for run in runs:
            correction = run.get("correction_dynamics", {})
            count = safe_int(correction.get("strand_count"))
            if count is not None:
                strand_counts.append(count)
            lengths = correction.get("lengths", [])
            if isinstance(lengths, list):
                strand_lengths.extend([safe_int(l) for l in lengths if safe_int(l) is not None])
        
        variant_data["correction_dynamics"] = {
            "strand_count": compute_stats(strand_counts),
            "strand_lengths": compute_stats(strand_lengths),
        }
        
        # Time to results
        time_to_first_non_empty = []
        time_to_final_correct = []
        for run in runs:
            ttr = run.get("time_to_results", {})
            ttfne = safe_float(ttr.get("time_to_first_non_empty_ms"))
            if ttfne is not None:
                time_to_first_non_empty.append(ttfne / 1000.0)  # Convert to seconds
            ttfc = safe_float(ttr.get("time_to_final_correct_ms"))
            if ttfc is not None:
                time_to_final_correct.append(ttfc / 1000.0)  # Convert to seconds
        
        variant_data["time_to_results"] = {
            "time_to_first_non_empty_s": compute_stats(time_to_first_non_empty),
            "time_to_final_correct_s": compute_stats(time_to_final_correct),
        }
        
        # Coverage trajectory - analyze endpoint discovery patterns
        # Track how many queries it takes to discover all endpoints
        queries_to_full_coverage = []
        max_endpoints_discovered = []
        for run in runs:
            coverage = run.get("coverage_trajectory", [])
            if not isinstance(coverage, list) or not coverage:
                continue
            max_cumulative = 0
            query_index_at_full = None
            for step in coverage:
                cum_count = safe_int(step.get("cumulative_endpoints_count"))
                if cum_count is not None:
                    max_cumulative = max(max_cumulative, cum_count)
                    # Check if this is the first time we reached full coverage
                    # (assuming we know total endpoints from last step)
                q_idx = safe_int(step.get("query_index"))
                if q_idx is not None and query_index_at_full is None:
                    # For now, track max cumulative
                    pass
            if coverage:
                last_step = coverage[-1]
                final_cumulative = safe_int(last_step.get("cumulative_endpoints_count"))
                if final_cumulative is not None:
                    max_endpoints_discovered.append(final_cumulative)
                # Find when we first reached the final count
                final_count = final_cumulative
                if final_count is not None:
                    for step in coverage:
                        if safe_int(step.get("cumulative_endpoints_count")) == final_count:
                            q_idx = safe_int(step.get("query_index"))
                            if q_idx is not None:
                                queries_to_full_coverage.append(q_idx + 1)  # 1-indexed
                                break
        
        variant_data["coverage_trajectory"] = {
            "queries_to_full_coverage": compute_stats(queries_to_full_coverage),
            "max_endpoints_discovered": compute_stats(max_endpoints_discovered),
        }
        
        # Sequence patterns - analyze common n-grams
        # Collect top n-grams across all runs
        ngram_2_counts: Dict[str, int] = defaultdict(int)
        ngram_3_counts: Dict[str, int] = defaultdict(int)
        for run in runs:
            seq = run.get("sequence_patterns", {})
            ngrams = seq.get("ngrams", {})
            for ngram_item in ngrams.get("n=2", []):
                ngram = ngram_item.get("ngram", "")
                count = safe_int(ngram_item.get("count"))
                if ngram and count is not None:
                    ngram_2_counts[ngram] += count
            for ngram_item in ngrams.get("n=3", []):
                ngram = ngram_item.get("ngram", "")
                count = safe_int(ngram_item.get("count"))
                if ngram and count is not None:
                    ngram_3_counts[ngram] += count
        
        variant_data["sequence_patterns"] = {
            "top_2grams": sorted(ngram_2_counts.items(), key=lambda x: x[1], reverse=True)[:10],
            "top_3grams": sorted(ngram_3_counts.items(), key=lambda x: x[1], reverse=True)[:10],
        }
        
        # Error recovery
        recovered_counts = []
        unrecovered_counts = []
        steps_to_recovery = []
        for run in runs:
            recovery = run.get("error_recovery", {})
            rec = safe_int(recovery.get("recovered_error_count"))
            if rec is not None:
                recovered_counts.append(rec)
            unrec = safe_int(recovery.get("unrecovered_error_count"))
            if unrec is not None:
                unrecovered_counts.append(unrec)
            steps = recovery.get("steps_to_recovery", [])
            if isinstance(steps, list):
                steps_to_recovery.extend([safe_int(s) for s in steps if safe_int(s) is not None])
        
        variant_data["error_recovery"] = {
            "recovered_error_count": compute_stats(recovered_counts),
            "unrecovered_error_count": compute_stats(unrecovered_counts),
            "steps_to_recovery": compute_stats(steps_to_recovery),
        }
        
        # Final query position
        final_position_ratios = []
        final_positions = []
        for run in runs:
            fqp = run.get("final_query_position", {})
            ratio = safe_float(fqp.get("final_query_position_ratio"))
            if ratio is not None:
                final_position_ratios.append(ratio)
            pos = safe_int(fqp.get("final_query_index"))
            if pos is not None:
                final_positions.append(pos)
        
        variant_data["final_query_position"] = {
            "final_query_position_ratio": compute_stats(final_position_ratios),
            "final_query_index": compute_stats(final_positions),
        }
        
        # Tool usage intensity - analyze endpoint query distribution
        endpoint_query_counts_all: Dict[str, List[int]] = defaultdict(list)
        shard_query_counts_all: Dict[str, List[int]] = defaultdict(list)
        total_sparql_calls = []
        
        for run in runs:
            tool_usage = run.get("tool_usage_intensity", {})
            tool_counts = tool_usage.get("tool_counts", {})
            sparql_count = safe_int(tool_counts.get("run_sparql_query"))
            if sparql_count is not None:
                total_sparql_calls.append(sparql_count)
            
            endpoint_counts = tool_usage.get("endpoint_query_counts", {})
            if isinstance(endpoint_counts, dict):
                for endpoint, count in endpoint_counts.items():
                    if isinstance(count, (int, float)):
                        endpoint_query_counts_all[endpoint].append(int(count))
            
            shard_counts = tool_usage.get("shard_query_counts", {})
            if isinstance(shard_counts, dict):
                for shard, count in shard_counts.items():
                    if isinstance(count, (int, float)):
                        shard_query_counts_all[shard].append(int(count))
        
        # Compute endpoint/shard usage statistics
        endpoint_usage_stats = {}
        for endpoint, counts in endpoint_query_counts_all.items():
            endpoint_usage_stats[endpoint] = compute_stats(counts)
        
        shard_usage_stats = {}
        for shard, counts in shard_query_counts_all.items():
            shard_usage_stats[shard] = compute_stats(counts)
        
        variant_data["tool_usage_intensity"] = {
            "total_sparql_calls": compute_stats(total_sparql_calls),
            "endpoint_usage_stats": endpoint_usage_stats,
            "shard_usage_stats": shard_usage_stats,
        }
        
        results["by_model_variant"][key] = variant_data
    
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate behavioral analysis across all evaluation runs")
    parser.add_argument("--root", type=str, required=True, help="Root directory containing evaluation logs")
    parser.add_argument("--out", type=str, required=True, help="Output JSON file path")
    
    args = parser.parse_args()
    
    root_dir = Path(args.root)
    if not root_dir.exists():
        print(f"Error: Root directory does not exist: {root_dir}")
        return
    
    results = analyze_behavioural_files(root_dir)
    
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nWrote {out_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

