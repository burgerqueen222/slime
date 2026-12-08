"""Choose EAGLE draft depth using device utilization sampled off the decode thread."""

import logging
import json
import os
import subprocess
import threading
import time


logger = logging.getLogger(__name__)


class GpuLoadPolicy:
    # Initial thresholds for a single A800. Pressure is max(GPU%, memory activity%).
    steps = (5, 3, 1, 0)
    boundaries = (45, 70, 90)
    hysteresis = 5
    down_thresholds = (60, 80, 95)
    down_samples_required = 3
    sample_interval = 1.0
    stale_after = 4.0
    minimum_dwell = 3.0

    def __init__(self):
        self._level = 1
        self._smoothed_pressure = None
        self._last_switch = float("-inf")
        self._snapshot = None
        self._high_load_samples = 0
        self._trace = os.environ.get("EAGLE_GPU_POLICY_TRACE", "1") != "0"
        self._decode_batches = dict.fromkeys(self.steps, 0)
        self._applied = None
        self._command = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory",
            "--format=csv,noheader,nounits",
        ]
        device = os.environ.get("EAGLE_GPU_TELEMETRY_DEVICE")
        if device:
            self._command.extend(("-i", device))
        self._log(
            "config", steps=self.steps, thresholds_pct=self.boundaries,
            down_thresholds_pct=self.down_thresholds,
            down_samples_required=self.down_samples_required,
            hysteresis_pct=self.hysteresis, dwell_s=self.minimum_dwell,
            stale_after_s=self.stale_after, sample_interval_s=self.sample_interval,
            fallback_steps=3, device=device,
        )
        threading.Thread(target=self._sample_forever, daemon=True).start()

    def _log(self, event, **fields):
        if self._trace:
            logger.warning("EAGLE_GPU_POLICY %s", json.dumps(
                dict(event=event, timestamp=time.time(), pid=os.getpid(), **fields)
            ))

    def _sample_forever(self):
        had_error = False
        while True:
            try:
                output = subprocess.check_output(
                    self._command, text=True, stderr=subprocess.DEVNULL, timeout=2
                )
                lines = output.strip().splitlines()
                if len(lines) != 1:
                    raise ValueError("GPU policy requires one GPU or EAGLE_GPU_TELEMETRY_DEVICE")
                gpu, memory = map(float, lines[0].split(","))
                if not (0 <= gpu <= 100 and 0 <= memory <= 100):
                    raise ValueError("GPU utilization outside 0–100%")
                self._record_sample(gpu, memory, time.monotonic())
                had_error = False
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                if not had_error:
                    logger.warning("EAGLE GPU telemetry unavailable: %s", error)
                had_error = True
                self._high_load_samples = 0
                if self._trace:
                    self._log("sample_error", error=str(error),
                              decode_batches_by_steps=self._decode_batches.copy())
            time.sleep(self.sample_interval)

    def _record_sample(self, gpu, memory, now):
        previous = self._snapshot
        reset = previous is None or now - previous[0] > self.stale_after
        if reset:
            self._smoothed_pressure = None
            self._level = 1
            self._high_load_samples = 0
        pressure = max(gpu, memory)
        if self._smoothed_pressure is None:
            self._smoothed_pressure = pressure
        else:
            self._smoothed_pressure = (pressure + self._smoothed_pressure) / 2

        level = self._level
        high_load = (
            level < len(self.down_thresholds)
            and self._smoothed_pressure >= self.down_thresholds[level]
        )
        self._high_load_samples = self._high_load_samples + 1 if high_load else 0
        dwell_elapsed = now - self._last_switch >= self.minimum_dwell
        if dwell_elapsed:
            if self._high_load_samples >= self.down_samples_required:
                level += 1
            while level > 0 and (
                self._smoothed_pressure < self.boundaries[level - 1] - self.hysteresis
            ):
                level -= 1

        if level != self._level or self._snapshot is None:
            logger.warning(
                "EAGLE GPU policy: gpu=%.0f%% memory_activity=%.0f%% pressure=%.1f%% draft_steps=%d",
                gpu, memory, self._smoothed_pressure, self.steps[level],
            )
        if level != self._level:
            self._last_switch = now
            self._high_load_samples = 0
        self._level = level
        self._snapshot = (now, self.steps[level])
        if self._trace:
            if previous is None:
                reason = "first_sample"
            elif reset:
                reason = "telemetry_recovered"
            elif self.steps[level] != previous[1]:
                reason = "gpu_load_rising" if self.steps[level] < previous[1] else "gpu_load_falling"
            elif high_load and dwell_elapsed:
                reason = "awaiting_sustained_load"
            else:
                reason = "inside_thresholds" if dwell_elapsed else "minimum_dwell"
            self._log(
                "sample", gpu_pct=gpu, memory_activity_pct=memory,
                smoothed_pressure_pct=round(self._smoothed_pressure, 2),
                selected_steps=self.steps[level], reason=reason,
                high_load_samples=self._high_load_samples,
                decode_batches_by_steps=self._decode_batches.copy(),
            )

    def get_steps(self, now=None, *, batch_size=None):
        snapshot = self._snapshot
        if now is None:
            now = time.monotonic()
        age = None if snapshot is None else now - snapshot[0]
        if age is None:
            steps, source = 3, "startup_fallback"
        elif age > self.stale_after:
            steps, source = 3, "stale_telemetry_fallback"
        else:
            steps, source = snapshot[1], "gpu_telemetry"
        if self._trace and batch_size is not None:
            self._decode_batches[steps] += 1
            choice = (steps, source)
            if choice != self._applied:
                self._applied = choice
                self._log(
                    "decode_selection", steps=steps, source=source,
                    batch_size=batch_size, sample_age_s=age,
                    decode_batches_by_steps=self._decode_batches.copy(),
                )
        return steps
