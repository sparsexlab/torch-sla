# Distributed sparse tensor examples

Multi-process distributed sparse linear algebra via `DSparseTensor` —
row-sharded matvec, Krylov solves, LOBPCG eigsh, persistence, connected
components, and nonlinear Newton solves.

## Quick start (single node)

```bash
chmod +x launch.sh
./launch.sh all 4          # run every example with 4 procs (picks a free local port)

# or one at a time (on CPU, also set GLOO_SOCKET_IFNAME=lo0 on macOS or lo on Linux)
GLOO_SOCKET_IFNAME=lo0 torchrun --master_addr=127.0.0.1 --master_port=29500 --nproc_per_node=4 distributed_matvec.py
GLOO_SOCKET_IFNAME=lo0 torchrun --master_addr=127.0.0.1 --master_port=29500 --nproc_per_node=4 distributed_solve.py
GLOO_SOCKET_IFNAME=lo0 torchrun --master_addr=127.0.0.1 --master_port=29500 --nproc_per_node=4 distributed_eigsh.py
GLOO_SOCKET_IFNAME=lo0 torchrun --master_addr=127.0.0.1 --master_port=29500 --nproc_per_node=4 distributed_persistence.py
GLOO_SOCKET_IFNAME=lo0 torchrun --master_addr=127.0.0.1 --master_port=29500 --nproc_per_node=4 distributed_connected_components.py
GLOO_SOCKET_IFNAME=lo0 torchrun --master_addr=127.0.0.1 --master_port=29500 --nproc_per_node=4 distributed_nonlinear_solve.py
```

Every script is **device-aware**: when CUDA is available, it pins one GPU per
`LOCAL_RANK` (`torch.cuda.set_device`) before `init_process_group(backend="nccl")`
and builds the `DeviceMesh` on `"cuda"`; otherwise it falls back to `gloo` on
CPU. If `LOCAL_WORLD_SIZE` exceeds the visible GPU count, the script raises a
`RuntimeError` immediately — pass `--nproc_per_node <= <ngpu>`, or set
`CUDA_VISIBLE_DEVICES=""` to force CPU execution on a GPU host.

## Multi-node template (untested)

The commands below follow the standard `torchrun` `c10d` rendezvous pattern
(see also `docs/source/distributed_scaling.rst` for NCCL cluster settings);
they are provided as an untested template — multi-node execution has not been
run or verified on a multi-node cluster. Run the **same** command on **every**
node with a reachable `HEAD_NODE_IP:29500`:

```bash
# Example NCCL settings for a multi-node cluster:
export NCCL_DEBUG=INFO          # print the transport NCCL selected
export NCCL_SOCKET_IFNAME=eth0  # pin the NIC if auto-detect picks wrong
export NCCL_IB_DISABLE=0        # keep InfiniBand on (1 forces TCP)

# on EVERY node (e.g. 2 nodes × 4 GPUs = world size 8):
torchrun \
    --nnodes=2 --nproc_per_node=4 \
    --rdzv-id=sla-matvec --rdzv-backend=c10d \
    --rdzv-endpoint=HEAD_NODE_IP:29500 \
    distributed_matvec.py
```

`launch.sh` exposes the same untested template when `RDZV_ENDPOINT` and
`NNODES` are set (giving each example a distinct `--rdzv-id` and omitting the
single-node loopback `GLOO_SOCKET_IFNAME` export):

```bash
# on each node (for persistence, set OUT_DIR to a shared filesystem path):
RDZV_ENDPOINT=HEAD_NODE_IP:29500 NNODES=2 ./launch.sh all 4
```

For `distributed_persistence.py`, each rank writes
`partition_<rank>.safetensors` and rank 0 writes `metadata.json` into `OUT_DIR`
(default `./distributed_save/`). Before writing, rank 0 creates `OUT_DIR`
(`exist_ok=True`) and removes only pre-existing `metadata.json` and
`partition_*.safetensors` files so stale shards from a run with a different
world size cannot linger; unrelated files and subdirectories in `OUT_DIR` are
left untouched. When running across nodes, set `OUT_DIR` to a directory on
shared storage (e.g. NFS / Lustre) visible to all nodes.

> **Single-node Gloo note (macOS / Linux):**
>
> - **Rendezvous & loopback interface:** `torchrun --standalone` passes
>   `socket.getfqdn()` to `c10d` and can hang on hosts whose FQDN does not
>   resolve to loopback; pass `--master_addr=127.0.0.1 --master_port=<port>`
>   for reliable single-machine launches (`./launch.sh` picks a free port
>   automatically). Likewise, `MASTER_ADDR=127.0.0.1` only governs the
>   rendezvous store: when `GLOO_SOCKET_IFNAME` is unset, Gloo binds the first
>   address returned by `getaddrinfo(socket.gethostname())`, which can be a
>   non-loopback interface whose order changes across network states. On macOS
>   with the Application Firewall enabled, incoming traffic on non-loopback
>   interfaces stalls after TCP connect for unsigned or ad-hoc-signed Python
>   builds (such as `uv`-managed Python). Set `GLOO_SOCKET_IFNAME=lo0` on macOS
>   or `GLOO_SOCKET_IFNAME=lo` on Linux (`./launch.sh` sets this when unset).
> - **Linux teardown note (`pytorch/pytorch#179238`):** On Linux with PyTorch
>   2.10–2.16 and Python < 3.14, a rank using `DTensor` over Gloo may
>   intermittently exit with `SIGABRT` (`-6`, `terminate called without an
>   active exception`) *after* a correct run completes. Upstream
>   `ProcessGroupGloo` does not stop its background `runLoop` threads in
>   `destroy_process_group()` (fix pending in `pytorch/pytorch#205282`) while
>   `DTensor` caches retain references to the process group into
>   `Py_FinalizeEx`. Calling `dist.barrier()` synchronises peers before
>   teardown; additionally dropping local distributed objects, calling
>   `dist.destroy_process_group()`, running `gc.collect()`, and briefly
>   yielding the GIL (`time.sleep(0.05)`) before exit reduces the chance of
>   this upstream abort (though it does not guarantee eliminating it).

## Examples

| File                                  | Operation                              | Key API                                                   |
|---------------------------------------|----------------------------------------|-----------------------------------------------------------|
| `distributed_matvec.py`               | `y = A @ x`                            | `DSparseTensor.partition` → `D.scatter` → `D @ x_dt`      |
| `distributed_solve.py`                | `A x = b` (CG + Jacobi)                | `solve(D, b_dt)` under `SolverConfig`                     |
| `distributed_eigsh.py`                | `A v = λ v` (LOBPCG)                   | `D.eigsh(k, which="SM")`                                  |
| `distributed_persistence.py`          | save → load → re-matvec                | `D.save(dir)` / `DSparseTensor.load(dir, mesh, device=…)` |
| `distributed_connected_components.py` | graph components                       | `D.connected_components()` → `(labels_owned, n_comp)`     |
| `distributed_nonlinear_solve.py`      | `A u − λ exp(u) = 0` (Newton)          | `D.nonlinear_solve(residual_fn, u0, jac_diag_fn=...)`     |

## API at a glance

```python
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch_sla import DSparseTensor, SparseTensor, solve, SolverConfig

dist.init_process_group(backend="gloo")
rank, world = dist.get_rank(), dist.get_world_size()

# Build (or load) a global SparseTensor on every rank.
A = SparseTensor(values, row, col, shape=(N, N))

# Row-shard across the device mesh.
mesh = init_device_mesh("cpu", (world,))
D = DSparseTensor.partition(A, mesh, partition_method="simple")  # or hilbert/metis/rcb

# Distributed ops:
y_dt   = D @ D.scatter(x_global)            # matvec, returns DTensor[Shard(0)]
x_dt   = solve(D, D.scatter(b))             # unified Krylov dispatch
λ, V   = D.eigsh(k=5, which="SM")           # distributed LOBPCG
labels_owned, n_comp = D.connected_components()
u_dt   = D.nonlinear_solve(residual_fn, D.scatter(u0), jac_diag_fn=jac_diag_fn)

# Tensor-mirror props:
D.shape, D.ndim, D.dtype, D.device, D.is_square, D.is_cuda
D.nnz                # local
D.global_nnz()       # all-rank reduce

# Reductions / math:
D.sum(); D.mean(); D.max(); D.min(); D.norm("fro")
(D + 1.5) * 2.0 / D.norm("fro")             # element-wise, returns DSparseTensor

# Persistence:
D.save("path/")                              # per-rank shard + metadata.json
D2 = DSparseTensor.load("path/", mesh, device=D.device)
```

## Architecture

```
Global A (N×N) partitioned across P ranks:

Rank 0:  [ owned rows 0..k_0    +  halo cols ]
Rank 1:  [ owned rows k_0..k_1  +  halo cols ]
Rank 2:  [ owned rows k_1..k_2  +  halo cols ]
…

Each rank holds only its own COO chunk in local coords + a Partition
struct (owned_nodes / halo_nodes / send_indices / recv_indices /
local_to_global). Communication:

* Halo exchange    — point-to-point with neighbour ranks (NCCL/gloo P2P)
* Global reductions— all_reduce for dot products, residual checks, eigsh RR
```

## Partition methods

* `"simple"`   — contiguous slices of row indices. Fast, no quality guarantees.
* `"rcb"`      — Recursive Coordinate Bisection (needs `coords`).
* `"hilbert"`  — Hilbert space-filling curve (needs 2-D / 3-D `coords`).
* `"metis"`    — METIS graph partitioner via `pymetis` (falls back to `"simple"`).

## See also

* `tests/test_distributed_*_multiprocess.py` — production-style multiproc tests.
* `docs/source/architecture.rst`             — full DSparseTensor architecture.
* `benchmarks/benchmark_distributed.py`      — 2× A100 NCCL scaling numbers.
