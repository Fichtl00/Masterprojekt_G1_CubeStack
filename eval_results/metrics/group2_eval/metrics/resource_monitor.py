from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class ResourceSnapshot:
    cpu_percent: float | None = None
    rss_mb: float | None = None
    gpu_memory_mb: float | None = None


class ResourceMonitor:
    """Best-effort process resource monitor with optional NVML support."""

    def __init__(self, pid: int | None = None, gpu_index: int = 0):
        self.pid = pid or os.getpid()
        self.gpu_index = gpu_index
        self._process = None
        self._nvml = None
        self._gpu_handle = None
        try:
            import psutil  # type: ignore

            self._process = psutil.Process(self.pid)
            self._process.cpu_percent(interval=None)
        except Exception:
            pass
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        except Exception:
            self._nvml = None
            self._gpu_handle = None

    def sample(self) -> ResourceSnapshot:
        cpu = rss = gpu = None
        if self._process is not None:
            try:
                cpu = float(self._process.cpu_percent(interval=None))
                rss = float(self._process.memory_info().rss / (1024.0 * 1024.0))
            except Exception:
                pass
        if self._nvml is not None and self._gpu_handle is not None:
            try:
                # Device-level memory is portable across separate model/sim processes.
                info = self._nvml.nvmlDeviceGetMemoryInfo(self._gpu_handle)
                gpu = float(info.used / (1024.0 * 1024.0))
            except Exception:
                pass
        return ResourceSnapshot(cpu_percent=cpu, rss_mb=rss, gpu_memory_mb=gpu)

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
