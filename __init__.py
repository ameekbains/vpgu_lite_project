"""
vGPU‑Lite package.

This package implements a simple user‑space GPU multiplexer intended for
educational purposes.  The `VGPUClient` class defined in
`vgpu_lite.api` exposes a small API for allocating GPU memory,
submitting kernels and synchronising on results.  Under the hood it
communicates with a central `Scheduler` defined in
`vgpu_lite.scheduler` which serialises execution of jobs across
multiple tenants.

To start a scheduler from the command line run

```bash
python -m vgpu_lite.scheduler
```

Then run workload scripts that import `VGPUClient` to submit work.
See `examples/example_matmul.py` for a simple demo.
"""

from .api import VGPUClient  # noqa: F401