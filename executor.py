"""GPU Executor
================

The executor is responsible for actually running submitted kernels.  In a
real implementation this module would invoke CUDA kernels via PyCUDA or
PyTorch and could enforce time slices by wrapping kernel launches with
CUDA events.  In this prototype the executor runs kernels as plain
Python callables on the CPU using NumPy to simulate GPU computation.

Each job is represented as a dictionary with at least the following
fields:

```
{
    'job_id': int,         # Unique identifier assigned by the scheduler
    'tenant_id': str,      # Tenant submitting the job
    'kernel': callable,    # Python function to execute
    'args': tuple,         # Positional arguments to the kernel
    'kwargs': dict,        # Keyword arguments to the kernel
    'result_queue': Queue  # Queue for returning results
}
```

The `execute` function will run the kernel, measure its execution time
and approximate memory usage by summing the `nbytes` attribute of any
NumPy arrays in the arguments.  The result is then put on the
`result_queue` as a tuple `(job_id, result, exec_time, mem_usage)`.

The memory usage estimation is naive but sufficient for illustrating
resource accounting in a scheduling context.
"""

from __future__ import annotations

import time
from typing import Any, Dict

import numpy as np


def _estimate_memory_usage(args: tuple, kwargs: Dict[str, Any]) -> int:
    """Estimate the total number of bytes in NumPy array arguments.

    This helper walks through positional and keyword arguments and
    accumulates the `nbytes` attribute of any NumPy arrays found.  If an
    argument does not provide `nbytes` (e.g. a Python list or scalar) it
    contributes zero to the total.
    """
    total = 0
    for value in list(args) + list(kwargs.values()):
        if isinstance(value, np.ndarray):
            total += int(value.nbytes)
        # handle nested lists or tuples of arrays
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, np.ndarray):
                    total += int(item.nbytes)
    return total


def execute(job: Dict[str, Any]) -> tuple:
    """Run a job and return its result along with timing and memory stats.

    Parameters
    ----------
    job: dict
        A job dictionary containing at least `job_id`, `kernel`, `args`
        and `kwargs`.

    Returns
    -------
    tuple
        `(job_id, result, exec_time, mem_usage)` where `exec_time` is the
        time taken in seconds and `mem_usage` is the estimated memory
        usage in bytes.
    """
    job_id = job.get('job_id')
    kernel = job.get('kernel')
    args = job.get('args', ())
    kwargs = job.get('kwargs', {})

    # Estimate memory usage before running the kernel
    mem_usage = _estimate_memory_usage(args, kwargs)

    start = time.perf_counter()
    try:
        result = kernel(*args, **kwargs)
    except Exception as exc:
        result = exc
    exec_time = time.perf_counter() - start

    return (job_id, result, exec_time, mem_usage)