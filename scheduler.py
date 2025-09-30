"""Scheduler Core
=================

This module implements the scheduling engine for vGPU‑Lite.  The
scheduler receives jobs from multiple tenants, dispatches them in a
round‑robin order to the executor and keeps track of per‑tenant
resource usage.  Jobs are executed sequentially to emulate a GPU
time‑slicing system where only one kernel runs at a time.  The
scheduler can be run as a stand‑alone process via the command line or
invoked from within other Python code.

By default the scheduler uses Python's built‑in `queue.Queue` to
maintain per‑tenant job and result queues.  These queues are thread
safe but not process safe.  If you wish to run the scheduler in a
separate process and have clients in other processes submit work, you
should replace `queue.Queue` with `multiprocessing.Queue` or a
`multiprocessing.Manager().Queue()` and ensure that objects passed
between processes are picklable.

Example usage:

```python
from vgpu_lite.api import VGPUClient

# Start scheduler in a background process
from multiprocessing import Process
from vgpu_lite.scheduler import Scheduler

scheduler = Scheduler()
proc = Process(target=scheduler.run, daemon=True)
proc.start()

# Create a client and submit work
client = VGPUClient('tenantA', scheduler)
arr = client.vgpu_malloc((1000, 1000))
client.vgpu_submit(np.dot, (arr, arr))
client.vgpu_sync()

proc.terminate()
```

From the command line you can run the scheduler using:

```bash
python -m vgpu_lite.scheduler
```
"""

from __future__ import annotations

import argparse
import itertools
import os
import signal
import sys
import time
# The scheduler implementation in this file does not use multiprocessing
# directly.  If you decide to share queues between processes, import
# `multiprocessing.Queue` or `multiprocessing.Manager` from your own
# code and modify `Scheduler.register_tenant` accordingly.
from typing import Dict, List, Tuple

from .executor import execute
from .monitor import UsageRecord, format_usage_table


class Scheduler:
    """Central scheduler that multiplexes jobs across tenants."""

    def __init__(self, time_slice_ms: int = 50, verbose: bool = True) -> None:
        """Initialise the scheduler.

        Parameters
        ----------
        time_slice_ms: int, optional
            Approximate time slice in milliseconds to allow each job to run.
            This prototype does not enforce preemption, but the value is
            retained for future extensions and metrics reporting.
        verbose: bool, optional
            If True, prints usage statistics after each job completes.
        """
        # job_queues maps tenant_id -> Queue of jobs.  Using the built‑in
        # `queue.Queue` rather than a Manager‑backed queue simplifies
        # usage and avoids deadlock issues when the scheduler and
        # clients run in the same process.  These queues are not
        # process‑safe, so for true multi‑process isolation you would
        # need to use `multiprocessing.Queue` and start the scheduler in
        # a separate process.
        import queue
        self.job_queues: Dict[str, queue.Queue] = {}
        # result_queues maps tenant_id -> Queue of results
        self.result_queues: Dict[str, queue.Queue] = {}
        # Usage records per tenant
        self.usage: Dict[str, UsageRecord] = {}
        # Round‑robin ordering of tenants
        self.tenant_order: List[str] = []
        # Job counter for unique IDs
        self._job_counter = itertools.count(1)
        # time slice configuration (currently unused for preemption)
        self.time_slice_ms = time_slice_ms
        self.verbose = verbose
        self._running = False

    def register_tenant(self, tenant_id: str) -> Tuple[any, any]:
        """Register a new tenant and return its job and result queues.

        If the tenant is already registered, the existing queues are
        returned.  A usage record is created for new tenants.
        """
        import queue
        if tenant_id not in self.job_queues:
            # Create new queues for this tenant
            job_q: queue.Queue = queue.Queue()
            res_q: queue.Queue = queue.Queue()
            self.job_queues[tenant_id] = job_q
            self.result_queues[tenant_id] = res_q
            self.usage[tenant_id] = UsageRecord()
            self.tenant_order.append(tenant_id)
        return self.job_queues[tenant_id], self.result_queues[tenant_id]

    def submit_job(self, tenant_id: str, kernel, args: Tuple = (), kwargs: Dict = None) -> int:
        """Submit a job for execution.

        Returns
        -------
        int
            The unique job identifier assigned by the scheduler.
        """
        if kwargs is None:
            kwargs = {}
        job_id = next(self._job_counter)
        # Ensure tenant is registered
        job_queue, result_queue = self.register_tenant(tenant_id)
        job = {
            'job_id': job_id,
            'tenant_id': tenant_id,
            'kernel': kernel,
            'args': args,
            'kwargs': kwargs,
            'result_queue': result_queue,
        }
        job_queue.put(job)
        return job_id

    def run(self) -> None:
        """Main scheduler loop.

        The scheduler repeatedly iterates over tenants in round‑robin order,
        executing the next available job for each tenant.  After a job
        completes the usage statistics are updated and, if `verbose` is
        enabled, a simple summary table is printed to the console.
        """
        self._running = True
        import queue
        try:
            while self._running:
                if not self.tenant_order:
                    time.sleep(0.01)
                    continue
                for tenant_id in list(self.tenant_order):
                    job_queue = self.job_queues.get(tenant_id)
                    if job_queue is None:
                        continue
                    try:
                        job = job_queue.get_nowait()
                    except queue.Empty:
                        continue
                    try:
                        # Execute the job and collect result
                        job_id, result, exec_time, mem_usage = execute(job)
                        # Update metrics
                        self.usage[job['tenant_id']].update(exec_time, mem_usage)
                        # Place the result on the client's result queue
                        result_queue = job['result_queue']
                        result_queue.put((job_id, result, exec_time, mem_usage))
                        if self.verbose:
                            print(
                                f"Job {job_id} from {tenant_id} finished in {exec_time:.3f}s,"
                                f" mem ~{mem_usage/1024/1024:.3f} MB"
                            )
                            print(format_usage_table(self.usage))
                    except Exception as exc:
                        print(f"Error executing job for tenant {tenant_id}: {exc}")
                    finally:
                        time.sleep(0.001)
        except KeyboardInterrupt:
            print("\nScheduler interrupted. Exiting...")
        except Exception as exc:
            # Catch unexpected exceptions at top level
            print(f"Scheduler encountered an error: {exc}")
        finally:
            self._running = False


def main(argv: List[str] | None = None) -> int:
    """Entry point for running the scheduler as a script."""
    parser = argparse.ArgumentParser(description="Run the vGPU‑Lite scheduler.")
    parser.add_argument(
        "--time-slice-ms",
        type=int,
        default=50,
        help="Approximate time slice in milliseconds to allocate to each job."
             " (Not used for preemption in this prototype).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose output (usage statistics will not be printed).",
    )
    args = parser.parse_args(argv)

    scheduler = Scheduler(time_slice_ms=args.time_slice_ms, verbose=not args.quiet)
    print("Starting vGPU‑Lite scheduler. Press Ctrl+C to exit.")
    scheduler.run()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())