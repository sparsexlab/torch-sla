"""Shared multi-process Gloo test harness for ``torch_sla`` distributed tests.

Centralises four invariants that every single-machine distributed test needs:

1. **Loopback transport pinning.** ``MASTER_ADDR=127.0.0.1`` only governs the
   rendezvous store; Gloo resolves ``socket.gethostname()`` for its data-plane
   sockets unless ``GLOO_SOCKET_IFNAME`` is set. On macOS with the Application
   Firewall enabled (and an ad-hoc/unsigned Python binary such as ``uv`` or
   ``conda`` Python), incoming traffic on non-loopback interfaces (LAN, VPN,
   Tailscale) stalls after TCP connect, hanging ``init_process_group``
   indefinitely. Pinning ``GLOO_SOCKET_IFNAME`` to the host loopback interface
   (``lo0`` on macOS, ``lo`` on Linux) keeps all traffic on loopback.
2. **Per-run isolated rendezvous.** Each run uses a fresh ``FileStore`` inside
   its own :class:`tempfile.TemporaryDirectory`, eliminating hardcoded port
   clashes between tests and between concurrent pytest invocations.
3. **Hard timeout and guaranteed cleanup.** All spawned ranks share a single
   wall-clock deadline, fast-fail if any rank exits non-zero, and are always
   terminated and then SIGKILLed in ``finally`` (with queue join threads
   cancelled) so a failed rendezvous never hangs pytest or leaks orphans.
4. **Orderly Gloo teardown.** Runs the worker body in a nested frame so local
   ``DeviceMesh`` / ``DSparseTensor`` / ``DTensor`` references drop before
   teardown, synchronises peers with ``dist.barrier()``, waits for Gloo's
   ``runLoop`` thread to destroy its final ``AsyncWork`` (and captured Python
   context), destroys the process group, and yields the GIL briefly so
   ``pt_gloo_runloop`` threads cannot race with ``Py_FinalizeEx`` and trigger
   ``terminate called without an active exception`` / ``SIGABRT``
   (PyTorch issue #179238).
"""
from __future__ import annotations

import contextvars
import gc
import multiprocessing as mp
import os
import queue
import signal
import socket
import sys
import tempfile
import time
import traceback
import weakref
from datetime import timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch.distributed as dist


class _DrainToken:
    """Weakref-trackable sentinel bound into a fresh ContextVar for teardown."""


_DRAIN_CTX_VAR: contextvars.ContextVar[Optional[_DrainToken]] = (
    contextvars.ContextVar("_torch_sla_gloo_drain", default=None)
)


def loopback_interface() -> str:
    """Return this host's loopback network interface name (e.g. ``lo0``/``lo``)."""
    preferred = ("lo0", "lo") if sys.platform == "darwin" else ("lo", "lo0")
    try:
        names = [name for _, name in socket.if_nameindex()]
    except (AttributeError, OSError):
        names = []
    for cand in preferred:
        if cand in names:
            return cand
    for name in names:
        if name.startswith("lo"):
            return name
    return preferred[0]


def configure_loopback_env(*, overwrite: bool = False) -> str:
    """Pin single-machine Gloo transport and master address to loopback."""
    ifname = loopback_interface()
    if overwrite or not os.environ.get("GLOO_SOCKET_IFNAME"):
        os.environ["GLOO_SOCKET_IFNAME"] = ifname
    if overwrite or not os.environ.get("MASTER_ADDR"):
        os.environ["MASTER_ADDR"] = "127.0.0.1"
    return ifname


def destroy_process_group_cleanly(
    *,
    barrier: bool = True,
    drain_timeout: float = 2.0,
    settle_s: float = 0.05,
) -> None:
    """Tear down the active Gloo process group without racing interpreter exit.

    When ``barrier`` is True, all ranks synchronise inside a fresh
    :class:`contextvars.Context` carrying a weakref-tracked sentinel so we can
    observe Gloo's ``runLoop`` thread dropping the final ``AsyncWork`` before
    calling :func:`torch.distributed.destroy_process_group`.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return
    try:
        if barrier:
            tok = _DrainToken()
            w_tok = weakref.ref(tok)
            ctx = contextvars.copy_context()
            ctx.run(_DRAIN_CTX_VAR.set, tok)
            del tok
            try:
                ctx.run(dist.barrier)
            finally:
                del ctx
            deadline = time.monotonic() + drain_timeout
            while w_tok() is not None and time.monotonic() < deadline:
                time.sleep(0.002)
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        finally:
            gc.collect()
            if settle_s > 0:
                # Release the GIL briefly so any remaining pt_gloo_runloop
                # thread (Gloo uses 2 worker threads and ProcessGroupGloo does
                # not override Backend::shutdown() on PyTorch <= 2.16) finishes
                # its AsyncWork destructor and parks before Py_FinalizeEx.
                time.sleep(settle_s)


def _format_exitcode(code: Optional[int]) -> str:
    if code is None:
        return "None (still running)"
    if code < 0:
        try:
            sig = signal.Signals(-code).name
            return f"{code} (-{sig})"
        except ValueError:
            return str(code)
    return str(code)


def _rank_entrypoint(
    rank: int,
    world_size: int,
    store_path: str,
    init_timeout: float,
    fn: Callable[..., Any],
    args: tuple,
    out_queue: Any,
    env_overrides: Optional[Dict[str, Optional[str]]],
    pre_init: Optional[Callable[[int, int], None]],
) -> None:
    configure_loopback_env(overwrite=True)
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    succeeded = False
    payload: Any = None
    err_tb: Optional[str] = None
    try:
        if pre_init is not None:
            pre_init(rank, world_size)
        store = dist.FileStore(store_path, world_size)
        dist.init_process_group(
            backend="gloo",
            store=store,
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=init_timeout),
        )
        # Run worker body in its own frame so local DeviceMesh / DSparseTensor /
        # DTensor references drop as soon as fn returns.
        payload = fn(rank, world_size, *args)
        succeeded = True
    except BaseException:
        err_tb = traceback.format_exc()
    finally:
        # Clear any exception frame references before destroying the group.
        try:
            destroy_process_group_cleanly(barrier=succeeded)
        except BaseException:
            if err_tb is None:
                err_tb = traceback.format_exc()
                succeeded = False

    if succeeded:
        out_queue.put(("ok", rank, payload))
    else:
        try:
            out_queue.put(("err", rank, err_tb))
        except Exception:
            pass
        sys.exit(1)


def _terminate_and_kill(procs: Sequence[Any], grace: float = 3.0) -> None:
    """Terminate all live child processes, then SIGKILL any survivors."""
    alive = [p for p in procs if p.is_alive()]
    if not alive:
        return
    for p in alive:
        try:
            p.terminate()
        except Exception:
            pass
    deadline = time.monotonic() + grace
    for p in alive:
        rem = max(0.0, deadline - time.monotonic())
        p.join(timeout=rem)
    survivors = [p for p in alive if p.is_alive()]
    for p in survivors:
        try:
            p.kill()
        except Exception:
            pass
    for p in survivors:
        p.join(timeout=5.0)


def _drain_queue(out_queue: Any, results: Dict[int, Any], errors: Dict[int, str]) -> None:
    while True:
        try:
            tag, rank, data = out_queue.get_nowait()
        except queue.Empty:
            break
        except (EOFError, OSError, ValueError):
            break
        if tag == "ok":
            results[rank] = data
        else:
            errors[rank] = data


def run_multiprocess(
    fn: Callable[..., Any],
    *,
    world_size: int = 2,
    args: tuple = (),
    timeout: float = 120.0,
    init_timeout: Optional[float] = None,
    env_overrides: Optional[Dict[str, Optional[str]]] = None,
    pre_init: Optional[Callable[[int, int], None]] = None,
    pid_recorder: Optional[List[int]] = None,
) -> List[Any]:
    """Spawn ``world_size`` Gloo ranks, run ``fn(rank, world_size, *args)``,
    and return ``[result_rank_0, ..., result_rank_{world_size-1}]``.

    Guarantees:
    * Unique ``FileStore`` directory per call (safe for concurrent runs).
    * Loopback ``GLOO_SOCKET_IFNAME`` by default (no LAN/firewall hangs).
    * Single shared wall-clock ``timeout`` across all ranks with fast-fail if
      any rank exits non-zero.
    * Guaranteed ``terminate()`` -> ``kill()`` cleanup in ``finally`` so no
      child process can be orphaned.
    """
    if init_timeout is None:
        init_timeout = min(timeout, 60.0)

    ctx = mp.get_context("spawn")
    out_queue = ctx.Queue()
    procs: List[Any] = []
    results: Dict[int, Any] = {}
    errors: Dict[int, str] = {}
    timed_out = False
    first_fail_time: Optional[float] = None

    with tempfile.TemporaryDirectory(prefix="torch_sla_dist_") as tmpdir:
        store_path = os.path.join(tmpdir, "filestore")
        try:
            for rank in range(world_size):
                p = ctx.Process(
                    target=_rank_entrypoint,
                    args=(
                        rank,
                        world_size,
                        store_path,
                        init_timeout,
                        fn,
                        args,
                        out_queue,
                        env_overrides,
                        pre_init,
                    ),
                )
                p.start()
                procs.append(p)
                if pid_recorder is not None and p.pid is not None:
                    pid_recorder.append(p.pid)

            deadline = time.monotonic() + timeout
            while True:
                _drain_queue(out_queue, results, errors)
                if all(not p.is_alive() for p in procs):
                    break

                now = time.monotonic()
                # Fast-fail if any rank already exited with a non-zero status:
                # give siblings a brief window to finish or report their own
                # traceback, then tear everything down.
                if any((not p.is_alive()) and (p.exitcode not in (0, None)) for p in procs):
                    if first_fail_time is None:
                        first_fail_time = now
                    elif now - first_fail_time >= 1.0:
                        break

                if now >= deadline:
                    timed_out = True
                    break

                time.sleep(0.02)

            _drain_queue(out_queue, results, errors)
        finally:
            _terminate_and_kill(procs)
            _drain_queue(out_queue, results, errors)
            try:
                out_queue.close()
                out_queue.cancel_join_thread()
            except Exception:
                pass
            exitcodes = [p.exitcode for p in procs]
            for p in procs:
                if not p.is_alive():
                    try:
                        p.close()
                    except Exception:
                        pass

    if timed_out:
        stuck = [r for r, c in enumerate(exitcodes) if c != 0]
        detail = ""
        if errors:
            detail = "\n" + "\n".join(
                f"--- rank {r} traceback ---\n{tb}" for r, tb in sorted(errors.items())
            )
        raise TimeoutError(
            f"Distributed workers timed out after {timeout:.1f}s "
            f"(world_size={world_size}, exitcodes={[ _format_exitcode(c) for c in exitcodes ]}, "
            f"non-zero/stuck ranks={stuck}).{detail}"
        )

    bad = [(r, c) for r, c in enumerate(exitcodes) if c != 0]
    if bad:
        parts = [f"rank {r} exited with {_format_exitcode(c)}" for r, c in bad]
        detail = ""
        if errors:
            detail = "\n" + "\n".join(
                f"--- rank {r} traceback ---\n{tb}" for r, tb in sorted(errors.items())
            )
        raise AssertionError("; ".join(parts) + detail)

    missing = [r for r in range(world_size) if r not in results]
    assert not missing, (
        f"Missing results from ranks {missing} (world_size={world_size}, "
        f"exitcodes={exitcodes})"
    )
    return [results[r] for r in range(world_size)]
