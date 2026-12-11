#!/usr/bin/env python3
"""Run exactly one frozen, unscored timing qualification under GPU lock."""

import argparse
import csv
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time

SECOND = 10**9
CANCEL = 1000 * SECOND
TEARDOWN = 1050 * SECOND
WATCHDOG = TEARDOWN - 5 * SECOND
LIMIT = 1200 * SECOND
DISK_MIN = 10 * 1024**3
OWNER_PUBLICATION = 2 * SECOND
PACKAGE = Path("nvidia/x/cmd/internal/kernelfuzz/gate7")
ARTIFACTS = (
    "prelease.json", "protocol.json", "holder.json", "launcher.log",
    "launcher.json", "owner-initial.txt", "owner.txt", "before-device.csv", "before-apps.csv",
    "after-device.csv", "after-apps.csv", "build-artifacts.json",
    "timing-config.json", "timing-manifest.json", "holder.log",
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def record(path, value):
    save(path, (json.dumps(value, sort_keys=True, indent=2) + "\n").encode())


def load(path):
    return json.loads(path.read_bytes())


def checked_path(name, executable=False):
    p = Path(name)
    require(p.is_absolute(), f"path must be absolute: {name}")
    p = p.resolve(strict=True)
    require(not executable or (p.is_file() and os.access(p, os.X_OK)), f"not executable: {p}")
    return p


def capture(argv, cwd=None, timeout=30):
    return subprocess.check_output(argv, cwd=cwd, timeout=timeout, stderr=subprocess.PIPE)


def git(source, *args):
    return capture(["git", *args], cwd=source).strip()


def clean_source(source, head):
    require(re.fullmatch(r"[0-9a-f]{40}", head) is not None, "expected full signed source hash")
    require(git(source, "rev-parse", "HEAD").decode() == head, "source HEAD differs")
    require(not git(source, "status", "--porcelain", "--untracked-files=all"), "source checkout is dirty")
    capture(["git", "verify-commit", head], cwd=source)


def remaining(start, limit):
    left = (start + limit - time.monotonic_ns()) / SECOND
    require(left > 0, "timing lease deadline reached")
    return left


def runtime_env(plan, output, stage):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("GATE7_", "NVBITCOV_")) or key in (
            "LD_PRELOAD", "CUDA_INJECTION64_PATH", "CUDA_VISIBLE_DEVICES"
        ):
            env.pop(key)
    env.update({
        "GATE7_TIMING_SUPERVISOR": stage,
        "GATE7_TIMING_OUTPUT": str(output),
        "GATE7_TIMING_PROTOCOL_SHA256": plan["protocol_sha256"],
        "GATE7_TIMING_GO": plan["tools"]["go"]["path"],
        "GATE7_TIMING_CC": plan["tools"]["cc"]["path"],
        "GATE7_TIMING_CXX": plan["tools"]["cxx"]["path"],
        "GATE7_TIMING_NVCC": plan["tools"]["nvcc"]["path"],
        "NVBIT_PATH": plan["nvbit"],
        "GOCACHE": plan["go_cache"],
        "GOMODCACHE": plan["go_mod_cache"],
        "GOWORK": str(output / "go.work"),
        "GOTOOLCHAIN": "local",
    })
    return env


def verify_tools(plan, output):
    for spec in plan["tools"].values():
        require(digest(Path(spec["path"])) == spec["sha256"], "prelease tool changed")
    require(digest(Path(plan["nvbit"]) / "core/libnvbit.a") == plan["nvbit_sha256"],
            "prelease NVBit archive changed")
    require(digest(output / "timing.test") == plan["test_binary_sha256"], "prelease test binary changed")
    require(digest(output / "go.work") == plan["go_work_sha256"], "prelease workspace changed")


def owner_fields(raw):
    pairs = [field.split("=", 1) for field in raw.decode().split()]
    fields = dict(pairs)
    require(len(fields) == len(pairs), "duplicate lease owner field")
    return fields


def open_holder(owner_dir, label, entry_ns, wall_ns):
    path = owner_dir / "owner"
    initial = final = path.read_bytes()
    fields = owner_fields(initial)
    pid, epoch = int(fields["pid"]), int(fields["epoch"])
    require(pid > 1 and str(pid) == os.environ.get("GPU_LOCK_HELD"), "missing inherited owner PID")
    require(fields["label"] == label, "inherited owner label mismatch")
    os.kill(pid, 0)
    publication_deadline = time.monotonic_ns() + OWNER_PUBLICATION
    published = fields
    while "pgid" not in published:
        delay = (publication_deadline - time.monotonic_ns()) / SECOND
        require(delay > 0, "gpu-lock did not publish its holder process group")
        time.sleep(min(0.02, delay))
        final = path.read_bytes()
        published = owner_fields(final)
        require(all(published.get(k) == v for k, v in fields.items()),
                "inherited lease owner changed during process-group publication")
    pgid = int(published["pgid"])
    require(pgid > 1 and pgid == os.getpgrp(), "holder not in the published gpu-lock process group")
    # Charge the whole acquisition second, including work before publication.
    age = wall_ns - epoch * SECOND
    require(0 <= age < CANCEL, "inherited owner epoch outside lease budget")
    return initial, final, pid, epoch, pgid, entry_ns - age


def query_inventory(plan, output, phase, start):
    smi = plan["tools"]["nvidia_smi"]["path"]
    device = capture([smi, "--query-gpu=uuid,name,compute_cap,driver_version",
                      "--format=csv,noheader"], timeout=min(20, remaining(start, LIMIT)))
    save(output / f"{phase}-device.csv", device)
    apps = capture([smi, "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                    "--format=csv,noheader"], timeout=min(20, remaining(start, LIMIT)))
    save(output / f"{phase}-apps.csv", apps)
    return check_inventory(device, apps)


def lock_disabled(env=None):
    if env is None:
        env = os.environ
    if env.get("GPU_LOCK_REQUIRE") == "1":
        return False
    if env.get("GPU_LOCK_DISABLED") == "1" or env.get("CUDATEST_NO_LOCK") == "1":
        return True
    if env.get("SLURM_JOB_ID") or env.get("KUBERNETES_SERVICE_HOST"):
        return True
    return False


def default_lock_dir(env=None):
    if env is None:
        env = os.environ
    if env.get("GPU_LOCKDIR"):
        return env["GPU_LOCKDIR"]
    xdg = env.get("XDG_RUNTIME_DIR")
    if xdg:
        return str(Path(xdg) / "cuda-gpu-lock" / "lock")
    return str(Path(tempfile.gettempdir()) / f"cuda-gpu-lock-{os.getuid()}" / "lock")


def resolve_lock_tool(explicit=None, env=None):
    if env is None:
        env = os.environ
    cand = explicit or env.get("GPU_LOCK_BIN")
    if cand:
        p = checked_path(cand, executable=True)
        mode = "cudabin" if p.name == "cudabin" else "gpu-lock"
        return p, mode
    for name, mode in (("cudabin", "cudabin"), ("gpu-lock", "gpu-lock")):
        found = shutil.which(name)
        if found:
            return checked_path(found, executable=True), mode
    raise RuntimeError("no lock binary found (set --gpu-lock, GPU_LOCK_BIN, or install cudabin on PATH)")


def check_inventory(device, apps):
    rows = [[x.strip() for x in row] for row in csv.reader(io.StringIO(device.decode()))]
    require(len(rows) == 1 and len(rows[0]) == 4, "expected exactly one physical GPU")
    uuid, name, capability, driver = rows[0]
    require(re.fullmatch(r"GPU-[0-9a-fA-F-]+", uuid) is not None and bool(name)
            and re.fullmatch(r"\d+\.\d+", capability) is not None and bool(driver),
            "physical device inventory row is invalid")
    require(not apps.strip(), "compute-app inventory is not empty")
    return uuid


def become_subreaper():
    # Keep the runner in the gpu-lock group. If it dies during cleanup, the
    # kernel reparents only its orphan descendants to this dedicated holder.
    pr_set_child_subreaper = 36
    libc = ctypes.CDLL(None, use_errno=True)
    args = [ctypes.c_ulong(x) for x in (1, 0, 0, 0)]
    if libc.prctl(pr_set_child_subreaper, *args) != 0:
        raise OSError(ctypes.get_errno(), "set timing holder as child subreaper")


def adopted_children():
    children = set()
    for path in Path("/proc/self/task").glob("*/children"):
        children.update(int(pid) for pid in path.read_text().split())
    return children


def reap_runner(proc, start):
    killed = False
    if proc.poll() is None:
        proc.kill()
        killed = True
    proc.wait(timeout=remaining(start, TEARDOWN))
    while children := adopted_children():
        killed = True
        # The PIDs are this process's child IDs. Until reaped they cannot
        # be recycled, even if a descendant already became a zombie.
        for pid in children:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(pid, os.WNOHANG)
        time.sleep(min(0.01, remaining(start, TEARDOWN)))
    return killed


def stop_holder(signum, _frame):
    raise RuntimeError(f"timing holder interrupted by signal {signum}")


def run_holder(output, label):
    entry_ns, wall_ns = time.monotonic_ns(), time.time_ns()
    plan = load(output / "prelease.json")
    disabled = plan.get("lock_mode") == "disabled"
    if disabled:
        pid = os.getpid()
        epoch = wall_ns // SECOND
        pgid = os.getpgrp()
        start = entry_ns
        initial = owner = f"pid={pid} label={label} epoch={epoch} pgid={pgid} disabled=1\n".encode()
    else:
        initial, owner, pid, epoch, pgid, start = open_holder(Path(plan["lock_dir"]), label, entry_ns, wall_ns)
    save(output / "owner-initial.txt", initial)
    save(output / "owner.txt", owner)
    lease = f"{label}:{pid}:{epoch}"
    status = {
        "lease_id": lease, "owner_pid": pid, "epoch": epoch, "owner_pgid": pgid,
        "entry_monotonic_ns": entry_ns, "entry_wall_ns": wall_ns,
        "lease_start_monotonic_ns": start, "runner_exit": None,
    }
    try:
        fs = os.statvfs(output)
        status["free_bytes"] = fs.f_frsize * fs.f_bavail
        require(status["free_bytes"] >= DISK_MIN, "less than 10 GiB free inside lease")
        clean_source(Path(plan["source"]), plan["head"])
        verify_tools(plan, output)
        uuid = query_inventory(plan, output, "before", start)
        status["physical_uuid"] = uuid
        env = runtime_env(plan, output, "holder")
        env.update({
            "CUDA_VISIBLE_DEVICES": uuid,
            "GATE7_TIMING_LEASE_ID": lease,
            "GATE7_TIMING_LEASE_START_NS": str(start),
        })
        runner = [str(output / "timing.test"), "-test.run=^TestGate7TimingSupervisor$", "-test.v"]
        become_subreaper()
        signal.signal(signal.SIGTERM, stop_holder)
        with (output / "holder.log").open("xb") as log:
            proc = subprocess.Popen(runner, env=env, cwd=Path(plan["source"]) / PACKAGE,
                                    stdout=log, stderr=subprocess.STDOUT)
            status["runner_pid"] = proc.pid
            try:
                status["runner_exit"] = proc.wait(timeout=remaining(start, WATCHDOG))
            finally:
                status["runner_group_killed"] = reap_runner(proc, start)
        status["runner_end_monotonic_ns"] = time.monotonic_ns()
        require(query_inventory(plan, output, "after", start) == uuid, "physical GPU changed")
        if not disabled:
            require((Path(plan["lock_dir"]) / "owner").read_bytes() == owner, "lease owner changed")
        require(status["runner_exit"] == 0 and not status["runner_group_killed"]
                and status["runner_end_monotonic_ns"] - start <= TEARDOWN, "timing runner failed closure")
        return 0
    finally:
        if "physical_uuid" in status and not (output / "after-device.csv").exists():
            try:
                query_inventory(plan, output, "after", start)
            except (OSError, RuntimeError, subprocess.SubprocessError) as err:
                status["post_inventory_error"] = str(err)
        status["post_monotonic_ns"] = time.monotonic_ns()
        record(output / "holder.json", status)


def check_lock_log(raw, label):
    lines = raw.decode().splitlines()
    acquire = re.compile(r"gpu-lock: acquired \(label=" + re.escape(label)
                         + r" lane=[a-z-]+ limit=1200s\) — running: .+")
    acquired = [i for i, line in enumerate(lines) if acquire.fullmatch(line)]
    released = [i for i, line in enumerate(lines)
                if line == f"gpu-lock: released (label={label}, rc=0)"]
    require(len(acquired) == len(released) == 1 and acquired[0] < released[0],
            "missing ordered gpu-lock acquisition and release records")
    require(sum(line.startswith("gpu-lock: acquired") for line in lines) == 1
            and sum(line.startswith("gpu-lock: released") for line in lines) == 1,
            "unexpected gpu-lock acquire or release record")


def authenticate(output):
    plan, launch, holder = (load(output / name) for name in
                            ("prelease.json", "launcher.json", "holder.json"))
    label, pid, epoch = plan["label"], holder["owner_pid"], holder["epoch"]
    lease = f"{label}:{pid}:{epoch}"
    initial = owner_fields((output / "owner-initial.txt").read_bytes())
    owner = owner_fields((output / "owner.txt").read_bytes())
    require(owner.get("pid") == str(pid) and owner.get("label") == label and owner.get("epoch") == str(epoch)
            and owner.get("pgid") == str(holder["owner_pgid"]) and holder["owner_pgid"] > 1
            and all(owner.get(k) == v for k, v in initial.items())
            and pid == launch["pid"] and holder["lease_id"] == lease,
            "launcher, owner, and holder identities disagree")
    require(launch["exit"] == holder["runner_exit"] == 0 and not holder["runner_group_killed"],
            "launcher or runner returned failure")
    start = holder["lease_start_monotonic_ns"]
    require(launch["before_monotonic_ns"] <= start + SECOND
            and start == holder["entry_monotonic_ns"] - (holder["entry_wall_ns"] - epoch * SECOND)
            and start <= holder["entry_monotonic_ns"] <= holder["runner_end_monotonic_ns"]
            <= holder["post_monotonic_ns"] <= launch["after_monotonic_ns"]
            and holder["runner_end_monotonic_ns"] - start <= TEARDOWN
            and launch["after_monotonic_ns"] - start <= LIMIT,
            "observed lease exceeded its monotonic bounds")
    require(holder["free_bytes"] >= DISK_MIN, "insufficient in-lease disk")
    if plan.get("lock_mode", "gpu-lock") == "gpu-lock":
        check_lock_log((output / "launcher.log").read_bytes(), label)
    def inventory(phase):
        return check_inventory((output / f"{phase}-device.csv").read_bytes(),
                               (output / f"{phase}-apps.csv").read_bytes())
    require(inventory("before") == inventory("after") == holder["physical_uuid"],
            "physical GPU inventory mismatch")
    require((output / "before-device.csv").read_bytes() == (output / "after-device.csv").read_bytes(),
            "physical GPU details changed")
    require(digest(output / "protocol.json") == plan["protocol_sha256"], "protocol pin changed")
    manifest = load(output / "timing-manifest.json")
    require(manifest["LeaseID"] == lease, "arm manifest belongs to a different lease")
    arms = {a["Spec"]["Instance"]: bytes(a["Receipt"]["Artifacts"]).hex() for a in manifest["Attempts"]}
    require(len(arms) == len(manifest["Attempts"]) == 10, "incomplete or repeated arm manifest")
    return {
        "lease_id": lease, "protocol_sha256": plan["protocol_sha256"],
        "launcher_exit": launch["exit"], "released": True, "inventory_verified": True,
        "cap_ns": LIMIT, "observed_lease_ns": launch["after_monotonic_ns"] - start,
        "files": {name: digest(output / name) for name in ARTIFACTS}, "arms": arms,
    }


def build_test(source, output, tools, go_cache, go_mod_cache):
    go = tools["go"]["path"]
    work = output / "go.work"
    modules = ["nvidia/x/cmd", "nvidia", "ebpfhost", "egraphcore", "gguf"]
    args = "\n".join(f'    "{source / name}"' for name in modules)
    replaces = "\n".join(f'    github.com/tmc/lib/{m} v0.1.0 => "{source / m}"' for m in modules[1:])
    save(work, f"go 1.27.0\nuse (\n{args}\n)\nreplace (\n{replaces}\n)\n".encode())
    env = {k: os.environ[k] for k in ("HOME", "TMPDIR") if k in os.environ}
    env.update({
        "PATH": "/usr/bin:/bin", "GOWORK": str(work), "GOTOOLCHAIN": "local",
        "GOCACHE": str(go_cache), "GOMODCACHE": str(go_mod_cache), "GOENV": "off",
        "CC": tools["cc"]["path"], "CXX": tools["cxx"]["path"], "GOPROXY": "off", "GOSUMDB": "off",
    })
    start = time.monotonic_ns()
    with (output / "build-test.log").open("xb") as log:
        subprocess.run([go, "test", "-c", "-o", str(output / "timing.test"), "./internal/kernelfuzz/gate7"],
                       cwd=source / "nvidia/x/cmd", env=env, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=600)
    return time.monotonic_ns() - start


def supervise(args):
    require(platform.system() == "Linux", "native timing supervisor requires Linux")
    source, output = checked_path(args.source), Path(args.output)
    require(output.is_absolute() and not output.resolve().is_relative_to(source),
            "output must be a fresh absolute path outside source")
    require(Path(__file__).resolve() == source / PACKAGE / "timing_supervisor.py",
            "run the exact supervisor from its signed source")
    clean_source(source, args.head)
    protocol = source / PACKAGE / "gate7timing/protocol.json"
    require(digest(protocol) == args.protocol_sha256, "frozen protocol does not match signed preregistration")
    tools = {}
    for name in ("go", "cc", "cxx", "nvcc", "nvidia_smi"):
        p = checked_path(getattr(args, name), executable=True)
        tools[name] = {"path": str(p), "sha256": digest(p)}
        if name in ("go", "cc", "cxx", "nvcc"):
            version = ["version"] if name == "go" else ["--version"]
            tools[name]["version"] = capture([p, *version]).decode()
    disabled = lock_disabled()
    lock_mode = "disabled"
    lock_dir = args.lock_dir or default_lock_dir()
    if not disabled:
        lock_path, lock_mode = resolve_lock_tool(args.gpu_lock)
        tools["gpu_lock"] = {"path": str(lock_path), "sha256": digest(lock_path)}
        if args.gpu_lock_sha256:
            require(tools["gpu_lock"]["sha256"] == args.gpu_lock_sha256,
                    "gpu-lock binary does not match --gpu-lock-sha256")
        require(Path(lock_dir).is_absolute(), "lock directory must be an absolute path")
    nvbit = checked_path(args.nvbit)
    go_cache, go_mod_cache = checked_path(args.go_cache), checked_path(args.go_mod_cache)
    label = "gate7-timing-" + secrets.token_hex(8)
    output.mkdir(mode=0o700)
    save(output / "protocol.json", protocol.read_bytes())
    elapsed = build_test(source, output, tools, go_cache, go_mod_cache)
    clean_source(source, args.head)
    plan = {
        "label": label, "source": str(source), "head": args.head, "protocol_sha256": args.protocol_sha256,
        "tools": tools, "nvbit": str(nvbit), "nvbit_sha256": digest(nvbit / "core/libnvbit.a"),
        "go_cache": str(go_cache), "go_mod_cache": str(go_mod_cache),
        "lock_mode": lock_mode, "lock_dir": str(Path(lock_dir).resolve()), "build_test_binary_ns": elapsed,
        "test_binary_sha256": digest(output / "timing.test"), "go_work_sha256": digest(output / "go.work"),
    }
    record(output / "prelease.json", plan)
    verify_tools(plan, output)
    env = dict(os.environ, GPU_LOCKDIR=plan["lock_dir"], GPU_LOCK_LABEL=label, GPU_LOCK_LIMIT="1200")
    env.pop("GPU_LOCK_HELD", None)
    start = time.monotonic_ns()
    holder = [sys.executable, str(Path(__file__).resolve()), "_holder", str(output), label]
    if disabled:
        launch_argv = holder
    elif lock_mode == "cudabin":
        launch_argv = [
            tools["gpu_lock"]["path"], "lock",
            "-dir", plan["lock_dir"], "-label", label, "-max-hold", "20m", "--", *holder,
        ]
    else:
        launch_argv = [tools["gpu_lock"]["path"], *holder]
    with (output / "launcher.log").open("xb") as log:
        proc = subprocess.Popen(launch_argv, env=env, stdout=log, stderr=subprocess.STDOUT)
        status = proc.wait()
    record(output / "launcher.json", {"pid": proc.pid, "exit": status, "before_monotonic_ns": start,
                                       "after_monotonic_ns": time.monotonic_ns()})
    require(status == 0, f"gpu-lock returned {status}")
    evidence = authenticate(output)
    record(output / "closure.json", evidence)
    # Replay with the same trusted binary after release. Device and lock tools
    # are not invoked by the verifier. The verifier reopens the raw arms.
    verify_tools(plan, output)
    verify = runtime_env(plan, output, "verify")
    verify.pop("GPU_LOCK_HELD", None)
    with (output / "verify.log").open("xb") as log:
        result = subprocess.run([str(output / "timing.test"), "-test.run=^TestGate7TimingSupervisor$",
                                 "-test.v", "-test.timeout=0"], env=verify, cwd=source / PACKAGE,
                                stdout=log, stderr=subprocess.STDOUT)
    record(output / "verification.json", {"exit": result.returncode, "sha256": digest(output / "closure.json")})
    require(result.returncode == 0, "retained timing evidence failed independent replay")


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "_holder":
        # Keep all holder/test/tool output out of the gpu-lock stream. Only
        # the trusted lock executable can supply its acquire/release markers.
        try:
            return run_holder(Path(sys.argv[2]), sys.argv[3])
        except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as err:
            save(Path(sys.argv[2]) / "holder-error.txt", str(err).encode())
            return 1
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "head", "protocol-sha256", "output", "go", "cc", "cxx", "nvcc", "nvbit",
                 "go-cache", "go-mod-cache", "nvidia-smi"):
        parser.add_argument("--" + name, required=True)
    for name in ("gpu-lock", "gpu-lock-sha256", "lock-dir"):
        parser.add_argument("--" + name, default="")
    try:
        supervise(parser.parse_args())
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as err:
        print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
