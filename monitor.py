"""Monitoring utilities for vGPU‑Lite.

This module defines a simple `UsageRecord` data class used by the
scheduler to record per‑tenant resource consumption.  It also provides
functions to aggregate statistics across jobs and pretty‑print them.

In a full implementation this module could be extended to query
hardware metrics via NVIDIA's NVML library (pynvml) and expose a
Prometheus endpoint.  For the purposes of this demonstration we track
execution time and memory usage for each job and compute totals and
averages for each tenant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class UsageRecord:
    """Accumulate usage metrics for a single tenant."""

    total_exec_time: float = 0.0  # total seconds the tenant has consumed
    total_memory: int = 0  # total bytes of memory used across all jobs
    jobs_completed: int = 0  # number of jobs completed

    def update(self, exec_time: float, mem_usage: int) -> None:
        self.total_exec_time += exec_time
        self.total_memory += mem_usage
        self.jobs_completed += 1

    @property
    def avg_exec_time(self) -> float:
        return self.total_exec_time / self.jobs_completed if self.jobs_completed else 0.0

    @property
    def avg_memory(self) -> float:
        return self.total_memory / self.jobs_completed if self.jobs_completed else 0.0


def format_usage_table(usage: Dict[str, UsageRecord]) -> str:
    """Return a formatted table summarising usage per tenant.

    Parameters
    ----------
    usage: Dict[str, UsageRecord]
        Mapping from tenant ID to its usage record.

    Returns
    -------
    str
        A string containing a simple ASCII table with columns for tenant
        ID, jobs completed, total execution time, average execution
        time, total memory usage and average memory usage.
    """
    lines = [
        f"{'Tenant':10} {'Jobs':>5} {'Total Time (s)':>16} {'Avg Time (s)':>14}"
        f" {'Total Mem (MB)':>16} {'Avg Mem (MB)':>14}"
    ]
    for tenant_id, record in usage.items():
        total_mem_mb = record.total_memory / (1024 ** 2)
        avg_mem_mb = record.avg_memory / (1024 ** 2)
        lines.append(
            f"{tenant_id:10} {record.jobs_completed:5d} "
            f"{record.total_exec_time:16.3f} {record.avg_exec_time:14.3f} "
            f"{total_mem_mb:16.3f} {avg_mem_mb:14.3f}"
        )
    return "\n".join(lines)