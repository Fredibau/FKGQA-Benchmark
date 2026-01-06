#!/usr/bin/env python3
"""
Start Fuseki endpoints for each shard TTL in a dataset.

- Removes prior shard containers for the dataset on each run.
- Assigns predictable ports based on shard index.
- Maps shard_base.ttl to shard0 for full coverage.
- Waits for each endpoint to respond to /$/ping and runs a probe query.
- Writes a reference JSON and prints it to stdout.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import socket
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import re

WORK_DIR = Path(__file__).resolve().parent
INSTANCES_DIR = WORK_DIR / "instances"
DEFAULT_SHARDS_ROOT = Path("/home/frbauer/Spider/spider_analyses/federated_datasets")
IMAGE = "stain/jena-fuseki:latest"
ADMIN_USER = "admin"
ADMIN_PASSWORD = "12345Data!"


def run(cmd: List[str], *, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check)


def list_containers() -> List[str]:
    result = subprocess.run(
        ["docker", "ps", "-a", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def remove_container(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def is_port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) != 0


def wait_for_ready(port: int, timeout: int = 180, interval: float = 3.0) -> bool:
    ping_url = f"http://localhost:{port}/$/ping"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(ping_url, timeout=5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(interval)
    return False


def probe_endpoint(endpoint_url: str) -> Tuple[Optional[int], Optional[int], Optional[str]]:
    query = "SELECT (COUNT(*) AS ?triples) WHERE { ?s ?p ?o }"
    url = f"{endpoint_url}?{urllib.parse.urlencode({'query': query})}"
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/sparql-results+json"},
    )
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            elapsed_ms = int((time.time() - start) * 1000)
            data = json.loads(resp.read().decode("utf-8"))
            bindings = data.get("results", {}).get("bindings", [])
            trip_val = None
            if bindings:
                first = bindings[0]
                binding = first.get("triples") or first.get("count")
                if binding:
                    try:
                        trip_val = int(binding.get("value", "0"))
                    except Exception:
                        trip_val = None
            return trip_val, elapsed_ms, None
    except Exception as exc:
        return None, None, str(exc)


def find_shards(dataset_dir: Path) -> List[Tuple[int, Path]]:
    shards: List[Tuple[int, Path]] = []
    shard_re = re.compile(r"^shard(\d+)\.ttl$")
    base_path = dataset_dir / "shard_base.ttl"
    if base_path.exists():
        shards.append((0, base_path))
    for path in dataset_dir.glob("shard*.ttl"):
        if path.name == "shard_base.ttl":
            continue
        match = shard_re.match(path.name)
        if match:
            idx = int(match.group(1))
            shards.append((idx, path))
    return sorted(shards, key=lambda item: item[0])


def clear_previous_containers(dataset: str) -> List[str]:
    prefix = f"fuseki-{dataset}-shard"
    removed: List[str] = []
    for name in list_containers():
        if name.startswith(prefix):
            remove_container(name)
            removed.append(name)
    return removed


def start_shard(
    dataset: str,
    shard_idx: int,
    shard_path: Path,
    port: int,
    dataset_dir: Path,
) -> Dict[str, Any]:
    shard_name = f"{dataset}-shard{shard_idx}"
    container_name = f"fuseki-{dataset}-shard{shard_idx}"

    if not is_port_free(port):
        return {
            "dataset": dataset,
            "shard": shard_idx,
            "shard_file": str(shard_path),
            "port": port,
            "container_name": container_name,
            "endpoint_url": None,
            "running": False,
            "triples": None,
            "latency_ms": None,
            "probe_error": f"port {port} already in use",
        }

    instance_dir = INSTANCES_DIR / dataset / f"shard{shard_idx}"
    base_dir = instance_dir / "base"
    base_dir.mkdir(parents=True, exist_ok=True)

    run(["chmod", "-R", "777", str(base_dir)])

    if container_name in list_containers():
        remove_container(container_name)

    run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            container_name,
            "--restart",
            "unless-stopped",
            "-e",
            f"ADMIN_USER={ADMIN_USER}",
            "-e",
            f"ADMIN_PASSWORD={ADMIN_PASSWORD}",
            "-p",
            f"{port}:3030",
            "-v",
            f"{base_dir}:/fuseki/databases",
            "-v",
            f"{dataset_dir}:/datasets:ro",
            IMAGE,
            "/jena-fuseki/fuseki-server",
            "--file",
            f"/datasets/{shard_path.name}",
            f"/{shard_name}",
        ]
    )

    endpoint_url = f"http://localhost:{port}/{shard_name}/sparql"
    ready = wait_for_ready(port)
    triples, latency_ms, error_msg = probe_endpoint(endpoint_url) if ready else (None, None, "timeout waiting for Fuseki readiness")
    running = ready and error_msg is None

    return {
        "dataset": dataset,
        "shard": shard_idx,
        "shard_file": str(shard_path),
        "port": port,
        "container_name": container_name,
        "endpoint_url": endpoint_url,
        "running": running,
        "triples": triples,
        "latency_ms": latency_ms,
        "probe_error": error_msg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Fuseki endpoints for dataset shards.")
    parser.add_argument("dataset", help="Dataset name (directory under federated_datasets)")
    parser.add_argument(
        "--shards-root",
        default=str(DEFAULT_SHARDS_ROOT),
        help="Root directory containing federated dataset shards",
    )
    parser.add_argument(
        "--port-base",
        type=int,
        default=3100,
        help="Base port for shard0 (shard_base). shard1 uses base+1 (default: 3100)",
    )
    parser.add_argument(
        "--reference-out",
        default=None,
        help="Optional path for reference JSON output",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.shards_root) / args.dataset
    if not dataset_dir.exists():
        print(f"Dataset directory not found: {dataset_dir}", file=sys.stderr)
        sys.exit(1)

    shards = find_shards(dataset_dir)
    if not shards:
        print(f"No shard*.ttl files found in {dataset_dir}", file=sys.stderr)
        sys.exit(1)

    INSTANCES_DIR.mkdir(parents=True, exist_ok=True)

    removed = clear_previous_containers(args.dataset)

    results: List[Dict[str, Any]] = []
    reference_path = args.reference_out or str(WORK_DIR / f"reference_{args.dataset}.json")

    for shard_idx, shard_path in shards:
        port = args.port_base + shard_idx
        result = start_shard(args.dataset, shard_idx, shard_path, port, dataset_dir)
        results.append(result)
        if not result.get("running"):
            payload = {
                "dataset": args.dataset,
                "shards_root": str(dataset_dir),
                "port_base": args.port_base,
                "removed_containers": removed,
                "endpoints": results,
                "success": False,
            }
            Path(reference_path).write_text(json.dumps(payload, indent=2))
            print(json.dumps(payload, indent=2))
            sys.exit(2)

    payload = {
        "dataset": args.dataset,
        "shards_root": str(dataset_dir),
        "port_base": args.port_base,
        "removed_containers": removed,
        "endpoints": results,
        "success": True,
    }

    Path(reference_path).write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
