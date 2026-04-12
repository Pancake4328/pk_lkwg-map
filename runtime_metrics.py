import os
import time

import psutil

try:
    from pynvml import (
        NVMLError,
        nvmlDeviceGetComputeRunningProcesses,
        nvmlDeviceGetCount,
        nvmlDeviceGetGraphicsRunningProcesses,
        nvmlDeviceGetHandleByIndex,
        nvmlDeviceGetMemoryInfo,
        nvmlInit,
        nvmlShutdown,
    )

    HAS_NVML = True
except ImportError:
    HAS_NVML = False
    NVMLError = Exception


INVALID_USED_GPU_MEMORY = (1 << 64) - 1


class ProcessResourceMonitor:
    def __init__(self, pid=None, sample_interval=1.0):
        self.pid = pid if pid is not None else os.getpid()
        self.sample_interval = float(sample_interval)
        self.process = psutil.Process(self.pid)
        self.process.cpu_percent(interval=None)
        self._last_sample_time = 0.0
        self._cached_line = "CPU: -- | GPU: -- | 内存: --"

        self._nvml_ready = False
        self._gpu_error = None
        self._gpu_device_count = 0

        if not HAS_NVML:
            self._gpu_error = "N/A (未安装 nvidia-ml-py)"
            return

        try:
            nvmlInit()
            self._nvml_ready = True
            self._gpu_device_count = nvmlDeviceGetCount()
            if self._gpu_device_count == 0:
                self._gpu_error = "N/A (无 NVIDIA GPU)"
        except NVMLError as err:
            self._gpu_error = f"N/A (NVML 初始化失败: {err})"

    def close(self):
        if not self._nvml_ready:
            return
        try:
            nvmlShutdown()
        except NVMLError:
            pass
        self._nvml_ready = False

    def _sample_cpu_and_memory(self):
        cpu_raw = self.process.cpu_percent(interval=None)
        logical_count = psutil.cpu_count(logical=True) or 1
        cpu_percent = max(0.0, cpu_raw / logical_count)

        rss_bytes = self.process.memory_info().rss
        memory_mb = rss_bytes / (1024 ** 2)
        memory_percent = self.process.memory_percent()
        return cpu_percent, memory_mb, memory_percent

    def _collect_process_gpu_memory(self, process_list):
        used_bytes = 0
        for proc in process_list:
            if getattr(proc, "pid", None) != self.pid:
                continue

            raw_value = getattr(proc, "usedGpuMemory", 0)
            if raw_value is None:
                continue

            value = int(raw_value)
            if value <= 0 or value == INVALID_USED_GPU_MEMORY:
                continue
            used_bytes += value
        return used_bytes

    def _sample_gpu(self):
        if not self._nvml_ready:
            return None, None, self._gpu_error

        if self._gpu_device_count <= 0:
            return 0.0, 0.0, self._gpu_error

        total_process_used = 0
        total_related_vram = 0

        try:
            for idx in range(self._gpu_device_count):
                handle = nvmlDeviceGetHandleByIndex(idx)
                memory_info = nvmlDeviceGetMemoryInfo(handle)

                compute_used = self._collect_process_gpu_memory(
                    nvmlDeviceGetComputeRunningProcesses(handle)
                )
                graphics_used = self._collect_process_gpu_memory(
                    nvmlDeviceGetGraphicsRunningProcesses(handle)
                )

                process_used = compute_used + graphics_used
                if process_used > 0:
                    total_process_used += process_used
                    total_related_vram += int(memory_info.total)
        except NVMLError as err:
            return None, None, f"N/A (NVML 采样失败: {err})"

        if total_process_used <= 0:
            return 0.0, 0.0, None

        gpu_memory_mb = total_process_used / (1024 ** 2)
        gpu_percent = (
            (total_process_used / total_related_vram) * 100.0 if total_related_vram > 0 else 0.0
        )
        return gpu_percent, gpu_memory_mb, None

    def _build_line(self):
        cpu_percent, memory_mb, memory_percent = self._sample_cpu_and_memory()
        gpu_percent, gpu_memory_mb, gpu_status = self._sample_gpu()

        cpu_part = f"CPU: {cpu_percent:5.1f}%"
        if gpu_status:
            gpu_part = f"GPU: {gpu_status}"
        else:
            gpu_part = f"GPU: {gpu_percent:5.1f}% ({gpu_memory_mb:6.1f} MB)"
        memory_part = f"内存: {memory_percent:5.1f}% ({memory_mb:6.1f} MB)"
        return f"{cpu_part} | {gpu_part} | {memory_part}"

    def get_line(self):
        now = time.monotonic()
        if now - self._last_sample_time >= self.sample_interval:
            self._cached_line = self._build_line()
            self._last_sample_time = now
        return self._cached_line

