#!/usr/bin/env python3
"""
Utility for starting/stopping Fuseki endpoints for each dataset found under the
Agentic FedBench Jena databases tree. Maintains a reference.json describing the
port and SPARQL URL for each dataset.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any, Set, Tuple, Optional
import time
import urllib.parse
import urllib.request
import socket
from urllib.error import URLError, HTTPError

WORK_DIR = Path(__file__).resolve().parent
DATASETS_ROOT = Path(
    "/var/www/kgmt/sparql-mcp/alps_benchmark/agentic_fedbench/data/fixed_datasets/jena/databases"
)
INSTANCES_DIR = WORK_DIR / "instances"
REFERENCE_FILE = WORK_DIR / "reference.json"
BASE_PORT = 3050
IMAGE = "stain/jena-fuseki:latest"
ADMIN_USER = "admin"
ADMIN_PASSWORD = "12345Data!"


def run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check)


def load_reference() -> Dict[str, Any]:
    if not REFERENCE_FILE.exists():
        return {}
    try:
        return json.loads(REFERENCE_FILE.read_text())
    except Exception:
        return {}


def save_reference(data: Dict[str, Any]) -> None:
    REFERENCE_FILE.write_text(json.dumps(data, indent=2))


def ensure_dirs() -> None:
    INSTANCES_DIR.mkdir(parents=True, exist_ok=True)


def container_exists(name: str) -> bool:
    try:
        result = subprocess.run(
            ["docker", "ps", "-a", "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
            check=True,
        )
        return any(line.strip() == name for line in result.stdout.splitlines())
    except subprocess.CalledProcessError:
        return False


def remove_container(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def is_port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        result = sock.connect_ex(("127.0.0.1", port))
        return result != 0


def next_port(preferred: int, used_ports: Set[int]) -> int:
    port = preferred
    while port in used_ports or not is_port_free(port):
        port += 1
    used_ports.add(port)
    return port


def start_dataset(
    name: str,
    dataset_path: Path,
    preferred_port: int,
    used_ports: Set[int],
) -> Dict[str, Any]:
    container_name = f"fuseki-{name}"
    port = next_port(preferred_port, used_ports)

    instance_dir = INSTANCES_DIR / name
    config_path = instance_dir / "config.ttl"
    base_dir = instance_dir / "base"
    datasets_mount = f"/datasets/{name}"

    instance_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    config_text = f"""@prefix tdb2:  <http://jena.apache.org/2016/tdb#> .
@prefix fuseki: <http://jena.apache.org/fuseki#> .
@prefix rdf:    <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .

[] rdf:type fuseki:Server ;
   fuseki:services (
     [ rdf:type fuseki:Service ;
       fuseki:name                        "{name}" ;
       fuseki:serviceQuery                "sparql" ;
       fuseki:serviceUpdate               "update" ;
       fuseki:serviceUpload               "upload" ;
       fuseki:serviceReadWriteGraphStore  "data" ;
       fuseki:dataset [
         rdf:type tdb2:DatasetTDB2 ;
         tdb2:location "{datasets_mount}" ;
       ]
     ]
   ) .
"""
    config_path.write_text(config_text)

    # Ensure directories are writable by the Fuseki user inside the container
    run(["chmod", "-R", "777", str(base_dir)])
    run(["chmod", "-R", "777", str(dataset_path)])

    dataset_endpoint = f"http://localhost:{port}/{name}/sparql"

    if container_exists(container_name):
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
            "FUSEKI_ARGS=--config=/fuseki/config.ttl",
            "-e",
            f"ADMIN_USER={ADMIN_USER}",
            "-e",
            f"ADMIN_PASSWORD={ADMIN_PASSWORD}",
            "-p",
            f"{port}:3030",
            "-v",
            f"{config_path}:/fuseki/config.ttl:ro",
            "-v",
            f"{base_dir}:/fuseki/databases",
            "-v",
            f"{dataset_path}:{datasets_mount}",
            IMAGE,
        ]
    )

    ready = wait_for_ready(port)
    triples, latency_ms, error_msg = probe_endpoint(dataset_endpoint) if ready else (None, None, "timeout waiting for Fuseki readiness")

    return {
        "dataset": name,
        "port": port,
        "container_name": container_name,
        "endpoint_url": dataset_endpoint,
        "dataset_path": str(dataset_path),
        "running": True,
        "triples": triples,
        "latency_ms": latency_ms,
        "probe_error": error_msg,
    }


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
        headers={
            "Accept": "application/sparql-results+json",
        },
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


def start_federation_endpoint(port: int, used_ports: Set[int]) -> Optional[Dict[str, Any]]:
    name = "federation"
    container_name = f"fuseki-{name}"
    if not is_port_free(port):
        port = next_port(port + 1, used_ports)
    else:
        used_ports.add(port)
    instance_dir = INSTANCES_DIR / name
    config_path = instance_dir / "config.ttl"
    base_dir = instance_dir / "base"
    dataset_dir = instance_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    config_text = f"""@prefix tdb2:  <http://jena.apache.org/2016/tdb#> .
@prefix fuseki: <http://jena.apache.org/fuseki#> .
@prefix rdf:    <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .

[] rdf:type fuseki:Server ;
   fuseki:services (
     [ rdf:type fuseki:Service ;
       fuseki:name                        "{name}" ;
       fuseki:serviceQuery                "sparql" ;
       fuseki:serviceUpdate               "update" ;
       fuseki:serviceUpload               "upload" ;
       fuseki:serviceReadWriteGraphStore  "data" ;
       fuseki:dataset [
         rdf:type tdb2:DatasetTDB2 ;
         tdb2:location "/fuseki/databases/{name}" ;
       ]
     ]
   ) .
"""
    instance_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(config_text)
    run(["chmod", "-R", "777", str(base_dir)])
    run(["chmod", "-R", "777", str(dataset_dir)])
    if container_exists(container_name):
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
            "FUSEKI_ARGS=--config=/fuseki/config.ttl",
            "-e",
            f"ADMIN_USER={ADMIN_USER}",
            "-e",
            f"ADMIN_PASSWORD={ADMIN_PASSWORD}",
            "-p",
            f"{port}:3030",
            "-v",
            f"{config_path}:/fuseki/config.ttl:ro",
            "-v",
            f"{base_dir}:/fuseki/databases",
            "-v",
            f"{dataset_dir}:/fuseki/databases/{name}",
            IMAGE,
        ]
    )
    endpoint_url = f"http://localhost:{port}/{name}/sparql"
    ready = wait_for_ready(port)
    triples, latency_ms, error_msg = probe_endpoint(endpoint_url) if ready else (None, None, "timeout waiting for Fuseki readiness")
    return {
        "dataset": name,
        "port": port,
        "container_name": container_name,
        "endpoint_url": endpoint_url,
        "dataset_path": str(dataset_dir),
        "running": True,
        "triples": triples,
        "latency_ms": latency_ms,
        "probe_error": error_msg,
    }


def stop_containers(reference: Dict[str, Any]) -> Dict[str, Any]:
    for name, entry in reference.items():
        container_name = entry.get("container_name")
        if not container_name:
            continue
        if container_exists(container_name):
            subprocess.run(["docker", "stop", container_name])
            subprocess.run(["docker", "rm", container_name])
        entry["running"] = False
    return reference


def start_all() -> None:
    ensure_dirs()
    datasets = sorted([p for p in DATASETS_ROOT.iterdir() if p.is_dir()])
    used_ports: Set[int] = set()
    updated: Dict[str, Any] = {}
    # Reserve port 3049 for federation dataset
    federated = start_federation_endpoint(3049, used_ports)
    if federated:
        updated["federation"] = federated
    for idx, dataset in enumerate(datasets):
        preferred_port = BASE_PORT + idx
        updated[dataset.name] = start_dataset(
            dataset.name,
            dataset,
            preferred_port,
            used_ports,
        )
    save_reference(updated)


def stop_all() -> None:
    reference = load_reference()
    updated = stop_containers(reference)
    save_reference(updated)


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage Fuseki endpoints for Agentic FedBench datasets.")
    parser.add_argument("action", choices=["start", "stop"], help="start all endpoints or stop them")
    args = parser.parse_args()

    if not DATASETS_ROOT.exists():
        print(f"Datasets root not found: {DATASETS_ROOT}", file=sys.stderr)
        sys.exit(1)

    if args.action == "start":
        start_all()
        print(f"Started endpoints for datasets in {DATASETS_ROOT}")
        print(f"Reference file written to {REFERENCE_FILE}")
    else:
        stop_all()
        print("Stopped Fuseki dataset endpoints.")


if __name__ == "__main__":
    main()
