"""Enable GPU-driven step selection in the existing single-GPU SGLang setup."""

import ast
import json
from pathlib import Path
import sys


root = Path("/root/autodl-tmp/slime-work")
package = Path("/opt/slime-image/env-cu130/lib/python3.12/site-packages/sglang/srt/speculative")
policy_path = package / "adaptive_spec_params.py"
policy = policy_path.read_text()
load_config = "        cfg, bs_entries = _load_adaptive_config(cfg_path)\n"
if "self._gpu_load_policy" not in policy:
    if policy.count(load_config) != 1:
        sys.exit("Unsupported adaptive policy source: config hook not found")
    policy = policy.replace(
        load_config,
        load_config
        + '        self._gpu_load_policy = None\n'
        + '        if cfg.get("gpu_load_policy", False):\n'
        + '            from .gpu_load_policy import GpuLoadPolicy\n'
        + '            if sorted({step for entry in bs_entries.values() for step in entry["candidate_steps"]}) != sorted(GpuLoadPolicy.steps):\n'
        + '                raise ValueError("GPU load policy requires candidate_steps [0, 1, 3, 5]")\n'
        + '            self._gpu_load_policy = GpuLoadPolicy()\n',
    )
    select = "        return self._route(batch_size).current_steps\n"
    verify = "        params = self._route(batch_size)\n"
    for anchor in (select, verify):
        if policy.count(anchor) != 1:
            sys.exit("Unsupported adaptive policy source: worker hook not found")
    policy = policy.replace(
        select,
        "        if self._gpu_load_policy is not None:\n"
        "            return self._gpu_load_policy.get_steps()\n" + select,
    ).replace(
        verify,
        "        if self._gpu_load_policy is not None:\n"
        "            return None\n" + verify,
    )

old_call = "return self._gpu_load_policy.get_steps()"
new_call = "return self._gpu_load_policy.get_steps(batch_size=batch_size)"
if policy.count(old_call) == 1:
    policy = policy.replace(old_call, new_call)
elif policy.count(new_call) != 1:
    sys.exit("Unsupported adaptive policy source: decode logging hook not found")

# Refresh the diagnostic when upgrading an already patched installation.
policy = policy.replace(
    "GPU load policy requires candidate_steps [0, 1, 3, 7]",
    "GPU load policy requires candidate_steps [0, 1, 3, 5]",
)
ast.parse(policy)
module = Path(__file__).with_name("gpu_load_policy.py").read_text()
ast.parse(module)
old_config = "a800-concurrency.json"
new_config = "a800-gpu-load.json"
entrypoints = [
    root / "hardware-aware/eval_full.py",
    root / "runs/lossy-full-20261207/eval.py",
    root / "runs/lossy-inference-20261207/bench.py",
    root / "sql-agent-eagle3-prep/sql-baseline/examples/sql_agent/rollout_only.sh",
]
updates = {}
for path in entrypoints:
    source = path.read_text()
    if old_config not in source and new_config not in source:
        sys.exit(f"Adaptive config reference not found in {path}")
    changed = source.replace(old_config, new_config)
    if path.suffix == ".py":
        ast.parse(changed)
    updates[path] = changed

updates[root / "hardware-aware" / new_config] = (
    json.dumps({"gpu_load_policy": True, "1": {"candidate_steps": [0, 1, 3, 5]}}, indent=2)
    + "\n"
)
updates[policy_path.with_name("gpu_load_policy.py")] = module
updates[policy_path] = policy

# Install the module, engine hook and config before pointing any entrypoint at them.
for path in (policy_path.with_name("gpu_load_policy.py"), policy_path,
             root / "hardware-aware" / new_config, *entrypoints):
    pending = path.with_name(path.name + ".gpu-policy.tmp")
    pending.write_text(updates[path])
    if path.exists():
        pending.chmod(path.stat().st_mode & 0o777)
    pending.replace(path)
print("GPU telemetry policy connected to evaluation and SQL rollout")
