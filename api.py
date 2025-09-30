"""Frontend API for vGPU‑Lite.

The `VGPUClient` class defined here exposes a minimal set of methods
modelled after typical GPU APIs.  Instead of interacting with CUDA
directly, calls are forwarded to the central scheduler, which
multiplexes execution across multiple clients.  Each client belongs
to a unique tenant and is isolated from other clients by running in
its own process and communicating via queues.

Usage example:

```python
from multiprocessing import Process
from vgpu_lite.scheduler import Scheduler
from vgpu_lite.api import VGPUClient

def worker(tenant_id):
    client = VGPUClient(tenant_id, scheduler)
    a = client.vgpu_malloc((1000, 1000))
    b = client.vgpu_malloc((1000, 1000))
    job_id = client.vgpu_submit(np.dot, (a, b))
    result = client.vgpu_sync()[0]
    print(f"{tenant_id} result shape:", result.shape)

scheduler = Scheduler()
proc = Process(target=scheduler.run, daemon=True)
proc.start()

procs = [Process(target=worker, args=(f"tenant{i}",)) for i in range(2)]
for p in procs: p.start()
for p in procs: p.join()
proc.terminate()
```
"""

from __future__ import annotations

import numpy as np
from typing import Any, List, Tuple

from .scheduler import Scheduler


class VGPUClient:
    """Client API for submitting jobs to the vGPU‑Lite scheduler."""

    def __init__(self, tenant_id: str, scheduler: Scheduler) -> None:
        """Create a new client associated with a tenant.

        Parameters
        ----------
        tenant_id: str
            Unique identifier for this tenant.  Multiple clients with
            the same identifier share the same queue and usage record.
        scheduler: Scheduler
            Reference to the central scheduler.  The client registers
            itself upon construction.
        """
        self.tenant_id = tenant_id
        self.scheduler = scheduler
        # Register with scheduler to obtain queues
        self.job_queue, self.result_queue = self.scheduler.register_tenant(tenant_id)
        # Track outstanding job IDs submitted by this client
        self._pending_job_ids: List[int] = []

    def vgpu_malloc(self, shape: Tuple[int, ...], dtype=np.float32) -> np.ndarray:
        """Allocate a new NumPy array to simulate GPU memory.

        Parameters
        ----------
        shape: tuple of int
            The shape of the array to allocate.
        dtype: data-type, optional
            Desired data‑type for the array.  Defaults to single‑precision.

        Returns
        -------
        numpy.ndarray
            A new NumPy array initialised to zeros.
        """
        return np.zeros(shape, dtype=dtype)

    def vgpu_submit(self, kernel: Any, args: Tuple[Any, ...] = (), kwargs: dict | None = None) -> int:
        """Submit a kernel for execution on the virtual GPU.

        Parameters
        ----------
        kernel: callable
            A Python function or any callable that performs computation.
        args: tuple, optional
            Positional arguments to pass to the kernel.
        kwargs: dict, optional
            Keyword arguments to pass to the kernel.

        Returns
        -------
        int
            The job identifier assigned by the scheduler.  Use
            `vgpu_sync` to wait for results.
        """
        if kwargs is None:
            kwargs = {}
        job_id = self.scheduler.submit_job(self.tenant_id, kernel, args, kwargs)
        self._pending_job_ids.append(job_id)
        return job_id

    def vgpu_sync(self) -> List[Any]:
        """Block until all previously submitted jobs finish and return their results.

        Returns
        -------
        list
            A list of results corresponding to the jobs submitted since the
            last call to `vgpu_sync`, in the order they were submitted.
        """
        results: List[Any] = []
        for _ in range(len(self._pending_job_ids)):
            job_id, result, exec_time, mem_usage = self.result_queue.get()
            results.append(result)
        # Reset pending jobs list
        self._pending_job_ids.clear()
        return results