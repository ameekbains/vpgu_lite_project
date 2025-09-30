# vGPU‑Lite: A Python GPU Multiplexer

`vGPU‑Lite` is a teaching‑focused middleware that allows multiple independent
Python workloads to share a single physical GPU as if each had its own
"virtual GPU".  Unlike enterprise‑grade solutions such as NVIDIA vGPU or
SR‑IOV, vGPU‑Lite lives entirely in user space and concentrates on the core
concepts of virtualization: isolation, fair scheduling and resource
accounting.  It is intended as a hands‑on learning project for students
interested in GPU virtualization.

The high‑level architecture consists of three major pieces:

1. **Frontend API** – A thin Python wrapper that exposes familiar GPU APIs
   (`vgpu_malloc`, `vgpu_submit`, `vgpu_sync`) and forwards requests to a
   central scheduler rather than invoking CUDA directly.  Each client runs
   in its own process for isolation.

2. **Scheduler Core** – A single process that receives jobs from all
   tenants, maintains per‑tenant queues, and dispatches jobs in a round‑robin
   or weighted fashion.  By executing one job at a time it multiplexes
   workloads on the underlying device.  The scheduler also records
   per‑workload statistics such as execution time and simulated memory
   usage.

3. **GPU Executor** – A helper module that actually runs the submitted
   kernels.  In a real implementation this would invoke CUDA kernels via
   PyCUDA or PyTorch.  For portability in environments without GPUs we use
   NumPy to perform compute heavy work and treat the result as if it came
   from a GPU.

The scheduler process uses Python’s `multiprocessing` primitives to
communicate with tenant processes.  Tenants send jobs over a `Queue` and
receive results via a second queue.  Because only one job is executed at a
time, workloads cannot interfere with each other – a key virtualization
property.  The round‑robin scheduler ensures each tenant makes forward
progress and models time slicing as used in modern GPU sharing solutions.

Although this prototype runs on the CPU, it demonstrates many of the
important ideas behind full vGPU systems.  With a few modifications you
could replace the NumPy implementation with PyCUDA or PyTorch and add
quality‑of‑service policies similar to those available in NVIDIA’s
Multi‑Process Service (MPS), which allows multiple processes to submit
kernels concurrently to the same GPU and improves utilization.  
Advanced frameworks such as HAMi implement device
virtualization by allowing partial allocation of compute cores or memory and
imposing hard limits on streaming multiprocessors while requiring no
application changes.

## Getting Started

To run the examples you need Python 3.8 or later and NumPy installed.  No
other dependencies are required.  Start the scheduler in one terminal
window and then run the workload scripts in other terminals:

```bash
$ python -m vgpu_lite.scheduler
Waiting for jobs...

# In a separate terminal run a client workload
$ python vgpu_lite/examples/example_matmul.py

# And another client
$ python vgpu_lite/examples/example_inference.py
```

Each client will submit work to the scheduler and then wait for results.
The scheduler prints usage statistics after each job finishes.  See the
example scripts in the `examples/` directory for guidance on writing your
own workloads.

## Design Notes

- vGPU‑Lite uses per‑process isolation via Python’s `multiprocessing` module.
  Each client process communicates with the scheduler over `Queue` objects.
  This design follows the principle of separating tenants to prevent one
  workload from crashing another.

- The scheduler implements a simple round‑robin policy for fairness.  In
  production systems time‑sliced sharing is often used to interleave work
  from multiple oversubscribed pods【589767769532784†L80-L103】.  You can extend
  the scheduler to support weighted round‑robin by assigning different
  `weight` values to tenants.

- The executor measures execution time and simulates memory usage based on
  the size of the input arrays.  In future work this could be replaced with
  calls to `pynvml` for real GPU metrics or integrated with NVIDIA’s MPS
  which reduces context switching and improves concurrent utilisation.

## Limitations

This project is educational and not intended for production use.  It does
not provide true GPU isolation (memory is not partitioned) and cannot
preempt running kernels mid‑execution.  The scheduler simply executes one
job at a time.  However, it can serve as a base for exploring more
sophisticated virtualization techniques or integrating with external GPU
shares.