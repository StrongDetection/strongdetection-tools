#!/usr/bin/env python3
"""Run compare.py on the cluster, against the TEGLIE checkout next to this repo.

    ./run.py            # submit, prints the workflow name
    ./run.py --dry-run

Sends the working copy of both repositories with the workflow. Standard library only.
"""
import base64
import gzip
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
UPSTREAM = REPO.parent / "TEGLIE" / "teglie_scripts"
IMAGE = "registry.phd-gw.dotproduct.pl/teglie-pipelines-base-ml:base-ml-v0.0.2"  # TF 2.15

files = {"compare.py": HERE / "compare.py"}
for path in (REPO / "strongdetection_tools").rglob("*.py"):
    files[str(path.relative_to(REPO))] = path
for path in (REPO / "tests").rglob("test_*.py"):
    files[str(path.relative_to(REPO))] = path
for name in ("pyproject.toml", "README.md", "LICENSE"):
    files[name] = REPO / name
for path in [*UPSTREAM.glob("*.py"), UPSTREAM / "config.ini"]:
    files[f"upstream/teglie_scripts/{path.name}"] = path

bundle = {name: path.read_text() for name, path in files.items()}
# Upstream __init__ loads the authors' catalogues on import; only a name is needed.
bundle["upstream/teglie_scripts/__init__.py"] = "cutclass = None\n"

UNPACK = """
import base64, gzip, json, os, pathlib
for name, text in json.loads(gzip.decompress(base64.b64decode(open("/bundle").read()))).items():
    path = pathlib.Path("/src", name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
os.execv("/app/.venv/bin/python", ["python", "/src/compare.py"])
"""
workflow = {
    "apiVersion": "argoproj.io/v1alpha1",
    "kind": "Workflow",
    "metadata": {"generateName": "teglie-parity-", "namespace": "lensing"},
    "spec": {
        "entrypoint": "main",
        "serviceAccountName": "argo-workflow",
        "activeDeadlineSeconds": 1800,
        "affinity": {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {
            "nodeSelectorTerms": [{"matchExpressions": [
                {"key": "nvidia.com/gpu.present", "operator": "NotIn", "values": ["true"]}]}]}}},
        "volumes": [{"name": "kids-dr4", "persistentVolumeClaim": {"claimName": "kids-dr4-pvc", "readOnly": True}}],
        "templates": [{
            "name": "main",
            "inputs": {"artifacts": [{"name": "bundle", "path": "/bundle", "raw": {
                # compressed: Argo passes templates around in an env variable (128 kB)
                "data": base64.b64encode(gzip.compress(json.dumps(bundle).encode())).decode()}}]},
            "container": {
                "image": IMAGE,
                "command": ["/app/.venv/bin/python", "-c", UNPACK],
                "env": [{"name": "PYTHONUNBUFFERED", "value": "1"},
                        {"name": "PYTHONPATH", "value": "/src"},
                        {"name": "OMP_NUM_THREADS", "value": "2"}],
                "resources": {"requests": {"cpu": "1", "memory": "2Gi"}, "limits": {"memory": "4Gi"}},
                "volumeMounts": [{"name": "kids-dr4", "mountPath": "/opt/cosmo_data/KiDS_DR4_images", "readOnly": True}],
            },
        }],
    },
}
text = json.dumps(workflow)
if "--dry-run" in sys.argv:
    print(text)
else:
    subprocess.run(["kubectl", "create", "-f", "-"], input=text, text=True, check=True)
