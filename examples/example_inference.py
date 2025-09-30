"""Inference simulation example using vGPU‑Lite.

This example simulates an image classification inference workload on the
virtual GPU.  A random input matrix represents a batch of features and
a random weight matrix represents a neural network layer.  The
computation performed is a matrix multiplication followed by a softmax
activation, implemented entirely with NumPy for portability.

Two tenants submit inference jobs of different sizes.  The scheduler
ensures that both jobs run sequentially on the underlying device and
collects usage statistics.
"""

from __future__ import annotations

import numpy as np


import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import api
import scheduler

def softmax(x: np.ndarray) -> np.ndarray:
    """Compute softmax activation along the last dimension."""
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)


def inference_kernel(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Simple inference kernel: matrix multiplication + softmax."""
    logits = np.dot(features, weights)
    return softmax(logits)


def run_inference(tenant_id: str, batch_size: int, feature_dim: int, num_classes: int, scheduler: scheduler.Scheduler) -> None:
    client = api.VGPUClient(tenant_id, scheduler)
    # Allocate input features and weights
    features = client.vgpu_malloc((batch_size, feature_dim), dtype=np.float32)
    weights = client.vgpu_malloc((feature_dim, num_classes), dtype=np.float32)
    # Populate with random values
    features[:] = np.random.rand(batch_size, feature_dim)
    weights[:] = np.random.rand(feature_dim, num_classes)
    # Submit inference kernel
    client.vgpu_submit(inference_kernel, (features, weights))
    result = client.vgpu_sync()[0]
    print(f"{tenant_id} inference: batch {batch_size}x{feature_dim} -> {result.shape}")


def main() -> None:
    scheduler = scheduler.Scheduler(time_slice_ms=50, verbose=True)
    print("Starting scheduler...\n")
    import threading
    sched_thread = threading.Thread(target=scheduler.run, daemon=True)
    sched_thread.start()

    run_inference("TenantX", batch_size=256, feature_dim=128, num_classes=10, scheduler=scheduler)
    run_inference("TenantY", batch_size=512, feature_dim=256, num_classes=20, scheduler=scheduler)

    scheduler._running = False
    sched_thread.join()
    print("Scheduler stopped.")


if __name__ == "__main__":  # pragma: no cover
    main()