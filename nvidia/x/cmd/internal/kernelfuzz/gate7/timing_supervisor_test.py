"""Host controls for the outer timing supervisor. No lock or device calls."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import timing_supervisor as runner


class ClosureTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.output = Path(scratch.name)
        self.label = "gate7-timing-0123456789abcdef"
        self.lease = self.label + ":100:100"
        self.plan = {
            "label": self.label,
            "protocol_sha256": hashlib.sha256(b"frozen").hexdigest(),
        }
        self.start = 100 * runner.SECOND
        self.holder = {
            "lease_id": self.lease, "owner_pid": 100, "epoch": 100, "owner_pgid": 500,
            "entry_monotonic_ns": self.start + runner.SECOND,
            "entry_wall_ns": self.start + runner.SECOND,
            "lease_start_monotonic_ns": self.start,
            "runner_end_monotonic_ns": self.start + 6 * runner.SECOND,
            "post_monotonic_ns": self.start + 7 * runner.SECOND,
            "runner_exit": 0, "runner_group_killed": False,
            "physical_uuid": "GPU-a1b2", "free_bytes": runner.DISK_MIN,
        }
        self.launcher = {
            "pid": 100, "exit": 0,
            "before_monotonic_ns": self.start - runner.SECOND,
            "after_monotonic_ns": self.start + 8 * runner.SECOND,
        }
        self.write("prelease.json", self.plan)
        self.write("holder.json", self.holder)
        self.write("launcher.json", self.launcher)
        self.write("timing-manifest.json", {
            "LeaseID": self.lease,
            "Attempts": [{"Spec": {"Instance": str(i)}, "Receipt": {"Artifacts": [i] * 32}} for i in range(10)],
        })
        raw_owner = f"pid=100 host=gb10 label={self.label} epoch=100 at=2000-01-01"
        (self.output / "owner-initial.txt").write_text(raw_owner + "\n")
        (self.output / "owner.txt").write_text(raw_owner + " pgid=500\n")
        (self.output / "protocol.json").write_bytes(b"frozen")
        (self.output / "launcher.log").write_text(
            f"gpu-lock: acquired (label={self.label} lane=batch limit=1200s) — running: holder\n"
            f"gpu-lock: released (label={self.label}, rc=0)\n")
        for phase in ("before", "after"):
            (self.output / f"{phase}-device.csv").write_text("GPU-a1b2, NVIDIA GB10, 12.1, 580.173.02\n")
            (self.output / f"{phase}-apps.csv").touch()
        for path in ("build-artifacts.json", "timing-config.json", "holder.log"):
            (self.output / path).touch()

    def write(self, name, value):
        path = self.output / name
        if path.exists():
            path.unlink()
        runner.record(path, value)

    def test_complete_evidence(self):
        got = runner.authenticate(self.output)
        self.assertEqual(got["lease_id"], self.lease)
        self.assertEqual(got["observed_lease_ns"], 8 * runner.SECOND)
        self.assertEqual(got["files"]["protocol.json"], self.plan["protocol_sha256"])
        self.assertEqual(len(got["arms"]), 10)

    def test_timeout_ignores_successful_launch_output(self):
        self.launcher["after_monotonic_ns"] = self.start + runner.LIMIT + 1
        self.write("launcher.json", self.launcher)
        with self.assertRaisesRegex(RuntimeError, "monotonic bounds"):
            runner.authenticate(self.output)

    def test_release_required(self):
        path = self.output / "launcher.log"
        path.write_text(path.read_text().splitlines()[0] + "\n")
        with self.assertRaisesRegex(RuntimeError, "acquisition and release"):
            runner.authenticate(self.output)

    def test_wrong_owner(self):
        self.launcher["pid"] = 101
        self.write("launcher.json", self.launcher)
        with self.assertRaisesRegex(RuntimeError, "identities disagree"):
            runner.authenticate(self.output)

    def test_post_inventory_dirty(self):
        (self.output / "after-apps.csv").write_text("GPU-a1b2, 123, stale, 33 MiB\n")
        with self.assertRaisesRegex(RuntimeError, "inventory is not empty"):
            runner.authenticate(self.output)


class OwnerPublicationTest(unittest.TestCase):
    def test_waits_for_bound_process_group(self):
        initial = b"pid=100 host=gb10 label=gate7-timing-test epoch=10 at=t"
        final = initial + b" pgid=500"
        with (
            mock.patch.object(Path, "read_bytes", side_effect=[initial, final]),
            mock.patch.dict(runner.os.environ, {"GPU_LOCK_HELD": "100"}),
            mock.patch.object(runner.os, "kill"),
            mock.patch.object(runner.os, "getpgrp", return_value=500),
            mock.patch.object(runner.time, "sleep"),
        ):
            self.assertEqual(runner.open_holder(Path("/unused"), "gate7-timing-test",
                                              100 * runner.SECOND, 11 * runner.SECOND),
                             (initial, final, 100, 10, 500, 99 * runner.SECOND))

    def test_refuses_different_owner_while_waiting(self):
        initial = b"pid=100 host=gb10 label=gate7-timing-test epoch=10 at=t"
        final = b"pid=101 host=gb10 label=gate7-timing-test epoch=10 at=t pgid=500"
        with (
            mock.patch.object(Path, "read_bytes", side_effect=[initial, final]),
            mock.patch.dict(runner.os.environ, {"GPU_LOCK_HELD": "100"}),
            mock.patch.object(runner.os, "kill"),
            mock.patch.object(runner.os, "getpgrp", return_value=500),
            mock.patch.object(runner.time, "sleep"),
        ):
            with self.assertRaisesRegex(RuntimeError, "owner changed"):
                runner.open_holder(Path("/unused"), "gate7-timing-test", 100 * runner.SECOND, 11 * runner.SECOND)

    def test_refuses_different_process_group(self):
        raw = b"pid=100 host=gb10 label=gate7-timing-test epoch=10 at=t pgid=501"
        with (
            mock.patch.object(Path, "read_bytes", return_value=raw),
            mock.patch.dict(runner.os.environ, {"GPU_LOCK_HELD": "100"}),
            mock.patch.object(runner.os, "kill"),
            mock.patch.object(runner.os, "getpgrp", return_value=500),
        ):
            with self.assertRaisesRegex(RuntimeError, "published gpu-lock process group"):
                runner.open_holder(Path("/unused"), "gate7-timing-test", 100 * runner.SECOND, 11 * runner.SECOND)


if __name__ == "__main__":
    unittest.main()
