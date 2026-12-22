"""Unit tests for the shared multi-process distributed test harness."""
from __future__ import annotations

import concurrent.futures
import os
import signal
import sys
import time

import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _mp_helpers import loopback_interface, run_multiprocess


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _allreduce_worker(rank: int, world_size: int, tag: int):
    x = torch.tensor([float(rank + 1 + tag)], dtype=torch.float64)
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return {"rank": rank, "tag": tag, "sum": float(x.item())}


def _stall_rank1_pre_init(rank: int, world_size: int) -> None:
    if rank == 1:
        time.sleep(60.0)


def _ignore_sigterm_pre_init(rank: int, world_size: int) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if rank == 1:
        time.sleep(60.0)


def _crash_rank0_worker(rank: int, world_size: int):
    if rank == 0:
        raise RuntimeError("intentional rank 0 failure")
    # Rank 1 enters a collective that would block until init_timeout if not
    # fast-failed and cleaned up by the parent.
    dist.barrier()
    return {"rank": rank}


@pytest.mark.skipif(
    not hasattr(dist, "is_available") or not dist.is_available(),
    reason="torch.distributed not available",
)
def test_loopback_interface_detected():
    ifname = loopback_interface()
    assert ifname.startswith("lo"), f"Expected loopback interface, got {ifname!r}"


@pytest.mark.skipif(
    not hasattr(dist, "is_available") or not dist.is_available(),
    reason="torch.distributed not available",
)
def test_concurrent_runs_do_not_interfere():
    """Three concurrent process groups started simultaneously must not collide."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = [
            pool.submit(
                run_multiprocess,
                _allreduce_worker,
                world_size=2,
                args=(tag,),
                timeout=30.0,
            )
            for tag in (10, 20, 30)
        ]
        for tag, fut in zip((10, 20, 30), futs):
            res = fut.result()
            expected = float((1 + tag) + (2 + tag))
            assert [r["rank"] for r in res] == [0, 1]
            for r in res:
                assert r["sum"] == pytest.approx(expected)


@pytest.mark.skipif(
    not hasattr(dist, "is_available") or not dist.is_available(),
    reason="torch.distributed not available",
)
def test_failed_rendezvous_times_out_fast_without_orphans():
    """A stalled rendezvous must raise TimeoutError quickly and leave zero
    orphaned child processes."""
    pids: list[int] = []
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        run_multiprocess(
            _allreduce_worker,
            world_size=2,
            args=(0,),
            timeout=2.5,
            init_timeout=30.0,
            pre_init=_stall_rank1_pre_init,
            pid_recorder=pids,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 12.0, f"Timed-out rendezvous took too long to abort: {elapsed:.1f}s"
    assert len(pids) == 2
    for pid in pids:
        assert not _pid_exists(pid), f"Orphaned child process still alive: pid={pid}"


@pytest.mark.skipif(
    not hasattr(dist, "is_available") or not dist.is_available(),
    reason="torch.distributed not available",
)
def test_rank_exception_fast_fails_without_orphans():
    """If one rank raises, the parent must fast-fail with the traceback and
    clean up sibling ranks without waiting for the full timeout."""
    pids: list[int] = []
    t0 = time.monotonic()
    with pytest.raises(AssertionError, match="intentional rank 0 failure"):
        run_multiprocess(
            _crash_rank0_worker,
            world_size=2,
            timeout=30.0,
            init_timeout=30.0,
            pid_recorder=pids,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 15.0, f"Fast-fail took too long: {elapsed:.1f}s"
    assert len(pids) == 2
    for pid in pids:
        assert not _pid_exists(pid), f"Orphaned child process still alive: pid={pid}"


@pytest.mark.skipif(
    not hasattr(dist, "is_available") or not dist.is_available(),
    reason="torch.distributed not available",
)
def test_sigterm_ignoring_stalled_rank_is_sigkilled_without_orphans():
    """Even if a child ignores SIGTERM during a hung rendezvous, cleanup must
    escalate to SIGKILL and leave zero orphaned processes."""
    pids: list[int] = []
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        run_multiprocess(
            _allreduce_worker,
            world_size=2,
            args=(0,),
            timeout=1.5,
            init_timeout=30.0,
            pre_init=_ignore_sigterm_pre_init,
            pid_recorder=pids,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 15.0, f"SIGKILL cleanup took too long: {elapsed:.1f}s"
    assert len(pids) == 2
    for pid in pids:
        assert not _pid_exists(pid), f"Orphaned child process still alive: pid={pid}"
