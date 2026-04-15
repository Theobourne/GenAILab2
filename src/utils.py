"""
Utility functions for timing, memory tracking, and text generation helpers.
"""
import time
import psutil
import os
import torch


class TrainingTracker:
    """Tracks training time and memory usage."""

    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.peak_memory_mb = 0
        self.process = psutil.Process(os.getpid())

    def start(self):
        self.start_time = time.time()
        self.peak_memory_mb = self._get_memory_mb()

    def update_memory(self):
        current_mem = self._get_memory_mb()
        if current_mem > self.peak_memory_mb:
            self.peak_memory_mb = current_mem

    def stop(self):
        self.end_time = time.time()
        self.update_memory()

    def _get_memory_mb(self):
        return self.process.memory_info().rss / (1024 * 1024)

    @property
    def elapsed_seconds(self):
        if self.start_time is None:
            return 0
        end = self.end_time if self.end_time else time.time()
        return end - self.start_time

    @property
    def elapsed_str(self):
        s = self.elapsed_seconds
        if s < 60:
            return f"{s:.1f}s"
        elif s < 3600:
            return f"{s / 60:.1f}min"
        else:
            return f"{s / 3600:.1f}h"

    def summary(self):
        return {
            "training_time_seconds": round(self.elapsed_seconds, 2),
            "training_time_str": self.elapsed_str,
            "peak_memory_mb": round(self.peak_memory_mb, 2),
        }


def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def temperature_sample(logits, temperature=1.0):
    """Sample from logits with temperature scaling."""
    if temperature <= 0:
        return torch.argmax(logits, dim=-1)
    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
