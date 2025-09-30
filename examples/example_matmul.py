"""Matrix multiplication example using vGPU‑Lite.

This script demonstrates how two independent tenants can share a single
virtual GPU.  Each tenant multiplies two random matrices of different
sizes.  The scheduler runs in the same process for simplicity; in a
real deployment you would start the scheduler in its own process and
then have clients connect to it remotely.
"""

from __future__ import annotations

import numpy as np

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import api
import scheduler


def run_tenant(tenant_id: str, matrix_shape: tuple[int, int], scheduler: scheduler.Scheduler) -> None:
    """Allocate matrices, submit a matrix multiplication job and print the result.

    Parameters
    ----------
    tenant_id: str
        Unique identifier for this tenant.
    matrix_shape: tuple[int, int]
        Shape of the square matrices to multiply.
    scheduler: Scheduler
        Reference to the scheduler.
    """
    client = api.VGPUClient(tenant_id, scheduler)
    # Allocate input matrices on the "virtual GPU"
    a = client.vgpu_malloc(matrix_shape, dtype=np.float32)
    b = client.vgpu_malloc(matrix_shape, dtype=np.float32)
    # Fill with random values
    a[:] = np.random.rand(*matrix_shape)
    b[:] = np.random.rand(*matrix_shape)
    # Submit the dot product kernel
    job_id = client.vgpu_submit(np.dot, (a, b))
    # Wait for completion and retrieve result
    result = client.vgpu_sync()[0]
    print(f"{tenant_id} multiplied matrices of shape {matrix_shape}, result shape = {result.shape}")


def main() -> None:
    # Create a scheduler
    scheduler = scheduler.Scheduler(time_slice_ms=50, verbose=True)
    print("Starting scheduler...\n")
    # Run scheduler in a background process or thread?  For this example we run it in the main thread.
    # In real use you would call scheduler.run() in a separate process.
    import threading
    sched_thread = threading.Thread(target=scheduler.run, daemon=True)
    sched_thread.start()

    # Run two tenants sequentially.  They share the scheduler but do not interfere with each other.
    run_tenant("TenantA", (200, 200), scheduler)
    run_tenant("TenantB", (300, 300), scheduler)

    # Stop the scheduler
    scheduler._running = False
    sched_thread.join()
    print("Scheduler stopped.")


if __name__ == "__main__":  # pragma: no cover
    main()