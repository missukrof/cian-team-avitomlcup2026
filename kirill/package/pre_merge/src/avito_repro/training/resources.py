"""Read container limits and sampled CPU use; never launch or signal a job."""

import json
import os
from pathlib import Path
import sys
import time

GIB = 1024**3


def controller_paths(root, membership, controller):
    """Mounted controller roots plus visible membership ancestors (v1/v2)."""
    unified = (root / "cgroup.controllers").exists()
    bases = (
        [root]
        if unified
        else [
            p for p in root.iterdir() if p.is_dir() and controller in p.name.split(",")
        ]
    )
    relative = ""
    for line in membership.splitlines():
        _, controllers, path = line.split(":", 2)
        if (unified and not controllers) or controller in controllers.split(","):
            relative = path.lstrip("/")
    result = set()
    for base in bases:
        result.add(base)
        current = base / relative
        if not current.resolve().is_relative_to(base.resolve()):
            continue
        while current != base:
            if current.is_dir():
                result.add(current)
            current = current.parent
    return sorted(result), unified


def limits(root=Path("/sys/fs/cgroup"), proc=Path("/proc")):
    """Find the tightest visible ancestor limits, not host-wide availability."""
    membership = (proc / "self/cgroup").read_text()
    cpu_paths, v2 = controller_paths(root, membership, "cpu")
    memory_paths, _ = controller_paths(root, membership, "memory")
    cpu = []
    for path in cpu_paths:
        if v2 and (path / "cpu.max").exists():
            quota, period = (path / "cpu.max").read_text().split()
            quota = -1 if quota == "max" else int(quota)
        elif (path / "cpu.cfs_quota_us").exists():
            quota = int((path / "cpu.cfs_quota_us").read_text())
            period = int((path / "cpu.cfs_period_us").read_text())
        else:
            continue
        if quota > 0:
            cpu.append((quota / int(period), path))
    memory = []
    for path in memory_paths:
        cap, used = (
            ("memory.max", "memory.current")
            if v2
            else ("memory.limit_in_bytes", "memory.usage_in_bytes")
        )
        if not (path / cap).exists() or not (path / used).exists():
            continue
        value = (path / cap).read_text().strip()
        if value == "max" or int(value) >= 2**60:
            continue
        memory.append(
            {
                "limit_bytes": int(value),
                "used_bytes": int((path / used).read_text()),
                "path": str(path),
            }
        )
    for row in memory:
        row["headroom_bytes"] = max(0, row["limit_bytes"] - row["used_bytes"])
    chosen = min(cpu, key=lambda row: row[0]) if cpu else None
    return {
        "version": 2 if v2 else 1,
        "cpu_quota_cores": chosen[0] if chosen else None,
        "cpu_path": str(chosen[1]) if chosen else None,
        "memory_constraints": memory,
        "memory_headroom_bytes": min(r["headroom_bytes"] for r in memory)
        if memory
        else None,
    }


def cpu_seconds(info):
    if info["cpu_path"] is None:
        return None
    path = Path(info["cpu_path"])
    if info["version"] == 2:
        values = dict(
            line.split() for line in (path / "cpu.stat").read_text().splitlines()
        )
        return int(values["usage_usec"]) / 1e6
    # v1 can mount cpu and cpuacct jointly or as separate sibling controllers.
    candidates = [path / "cpuacct.usage"]
    for parent in path.parents:
        if "cpu" in parent.name.split(","):
            candidates.append(
                parent.parent / "cpuacct" / path.relative_to(parent) / "cpuacct.usage"
            )
            break
    if path.name == "cpu":
        candidates.append(path.parent / "cpuacct/cpuacct.usage")
    for p in candidates:
        if p.exists():
            return int(p.read_text()) / 1e9
    return None


def assess(info, used_cores, affinity, requested_cores, memory_gib):
    capacity = (
        min(affinity, info["cpu_quota_cores"])
        if info["cpu_quota_cores"] is not None
        else affinity
    )
    spare = max(0.0, capacity - used_cores) if used_cores is not None else None
    blockers = []
    if spare is None:
        blockers.append("Container CPU usage could not be measured")
    elif spare < requested_cores + 0.5:
        blockers.append(
            "Insufficient sampled CPU headroom; leave existing jobs untouched"
        )
    memory = info["memory_headroom_bytes"]
    if memory is None:
        blockers.append("Container memory headroom could not be verified")
    elif memory < memory_gib * GIB:
        blockers.append(
            "Insufficient container memory headroom for the diagnostic allowance"
        )
    return dict(
        info,
        affinity_cpus=affinity,
        effective_cpu_capacity=capacity,
        sampled_used_cpu_cores=used_cores,
        sampled_spare_cpu_cores=spare,
        requested_cpu_cores=requested_cores,
        memory_allowance_gib=memory_gib,
        allowance_is_estimate=True,
        blockers=blockers,
        status="BLOCKED" if blockers else "BUDGET_CHECK_PASSED_NOT_RESERVED",
    )


def inspect_budget(requested_cores=2, memory_gib=8, interval=1.0):
    if sys.platform != "linux":
        raise RuntimeError("Container resource inspection requires Linux")
    first = limits()
    start = time.monotonic()
    before = cpu_seconds(first)
    time.sleep(interval)
    second = limits()
    after = cpu_seconds(second)
    duration = time.monotonic() - start
    used = None
    if (
        before is not None
        and after is not None
        and first["cpu_path"] == second["cpu_path"]
        and after >= before
    ):
        used = (after - before) / duration
    result = assess(
        second, used, len(os.sched_getaffinity(0)), requested_cores, memory_gib
    )
    result["sample_seconds"] = duration
    result["checked_unix"] = time.time()
    return result


def require_small_cpu_budget():
    result = inspect_budget()
    if result["blockers"]:
        raise RuntimeError(
            "Small CPU diagnostic not started: " + "; ".join(result["blockers"])
        )
    return result


if __name__ == "__main__":
    print(json.dumps(inspect_budget(), indent=2))
