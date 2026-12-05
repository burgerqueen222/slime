"""Run a single slime job against its own local Ray instance."""

import runpy
import sys
import tempfile
import time
from pathlib import Path

import ray


def main():
    entrypoint = Path.cwd() / "train.py"
    sys.argv[0] = str(entrypoint)
    with tempfile.TemporaryDirectory(prefix="sr-ray-") as ray_dir:
        ray.init(address="local", num_gpus=1, include_dashboard=False, _temp_dir=ray_dir)
        started = time.perf_counter()
        try:
            runpy.run_path(str(entrypoint), run_name="__main__")
        finally:
            ray.shutdown()
        print(f"baseline_driver_complete elapsed_seconds={time.perf_counter() - started:.3f}", flush=True)


if __name__ == "__main__":
    main()
