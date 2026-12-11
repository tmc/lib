package replayartifact

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCustody(t *testing.T) {
	const leaseA = "pid=71 host=gb300 label=run-a epoch=1795730000 at=2026-11-26T15:00:00-08:00 pgid=72"
	const leaseB = "pid=73 host=gb300 label=run-b epoch=1795730001 at=2026-11-26T15:00:01-08:00 pgid=74"
	uuid := DeviceUUID([16]byte{0xff})
	if uuid != "GPU-ff000000-0000-0000-0000-000000000000" {
		t.Fatal(uuid)
	}
	run := func(lease, pgid string, early bool) Custody {
		t.Helper()
		dir := t.TempDir()
		owner := strings.Replace(lease, " epoch=", " token=<redacted> epoch=", 1) + " lane=batch expect=60 limit=80\n"
		if early {
			owner = strings.Replace(owner, " pgid="+pgid, "", 1)
		}
		writeCustodyFile(t, dir, "owner.txt", owner)
		writeCustodyFile(t, dir, "job-pgid.txt", pgid+"\n")
		writeCustodyFile(t, dir, "device-before-lock.csv", uuid+", NVIDIA GB300, 10.3, 580.1, 100 MiB, 100 MiB\n")
		c, err := ReadCustody(filepath.Join(dir, "ptx"), "sm_103a")
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	a, b := run(leaseA, "72", false), run(leaseB, "74", true)
	for _, test := range []struct {
		name     string
		custody  Custody
		lease    string
		device   string
		executed bool
		want     string
	}{
		{"run A", a, leaseA, uuid, true, ""},
		{"run B", b, leaseB, uuid, true, ""},
		// Run B's internally consistent cases can be resealed under run A.
		{"resealed foreign PTX", a, leaseB, uuid, true, "lease"},
		{"resealed foreign Tile IR", a, leaseB, uuid, true, "lease"},
		{"resealed foreign device", a, leaseA, DeviceUUID([16]byte{1}), true, "device"},
		{"missing executed UUID", a, leaseA, "", true, "device"},
		{"unsupported", a, leaseA, "", false, ""},
		{"foreign unsupported", a, leaseB, "", false, "lease"},
		{"unexpected unsupported UUID", a, leaseA, uuid, false, "device"},
		{"duplicate owner field", a, leaseA + " pgid=72", uuid, true, "lease"},
	} {
		t.Run(test.name, func(t *testing.T) {
			err := test.custody.Check(test.lease, test.device, test.executed)
			if test.want == "" && err != nil || test.want != "" && (err == nil || !strings.Contains(err.Error(), test.want)) {
				t.Fatalf("Check = %v, want %q", err, test.want)
			}
		})
	}
}

func TestCustodyRejectsRawCredential(t *testing.T) {
	dir := t.TempDir()
	const secret = "example-private-credential"
	writeCustodyFile(t, dir, "owner.txt", "pid=71 host=host label=run token="+secret+" epoch=1795730000 at=2026-11-26T15:00:00-08:00")
	_, err := ReadCustody(filepath.Join(dir, "ptx"), "sm_103a")
	if err == nil || strings.Contains(err.Error(), secret) {
		t.Fatal("unredacted credential accepted or exposed")
	}
}

func writeCustodyFile(t *testing.T, dir, name, text string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0600); err != nil {
		t.Fatal(err)
	}
}

func TestLegacyCustody(t *testing.T) {
	t.Setenv("GPU_LOCK_DISABLED", "")
	const original = "pid=71 host=example label=run epoch=1795730000 at=2026-11-26T15:00:00-08:00"
	const group = " pgid=72"
	uuid := DeviceUUID([16]byte{1})
	for _, row := range []struct {
		name, target string
	}{
		{"ptx", "sm_121a"},
		{"tile", "sm_121"},
	} {
		t.Run(row.name, func(t *testing.T) {
			for _, tc := range []struct {
				name             string
				owner, caseOwner string
				change, value    string
				want             string
			}{
				{name: "legacy case", owner: original, caseOwner: original},
				{name: "explicit case in legacy row", owner: original, caseOwner: original + group},
				{name: "modern case", owner: original + group, caseOwner: original + group},
				{name: "omission downgrade", owner: original + group, caseOwner: original, want: "receipt lease"},
				{name: "explicit zero case", owner: original, caseOwner: original + " pgid=0", want: "receipt lease"},
				{name: "explicit malformed case", owner: original, caseOwner: original + " pgid=text", want: "receipt lease"},
				{name: "explicit zero original", owner: original + " pgid=0", caseOwner: original, want: "owner.txt"},
				{name: "wrong explicit group", owner: original, caseOwner: original + " pgid=73", want: "receipt lease"},
				{name: "wrong owner", owner: original, caseOwner: strings.Replace(original, "pid=71", "pid=73", 1), want: "receipt lease"},
				{name: "wrong recorded job PGID", owner: original + group, caseOwner: original, change: "job-pgid.txt", value: "73", want: "process group"},
				{name: "zero recorded job PGID", owner: original, caseOwner: original, change: "job-pgid.txt", value: "0", want: "process group"},
				{name: "nonzero exit", owner: original, caseOwner: original, change: "gpu-lock-exit.txt", value: "7", want: "GPU lease exit"},
				{name: "foreign release", owner: original, caseOwner: original, change: "native.lease.log", value: "gpu-lock: released (label=elsewhere, rc=0)", want: "GPU lease release"},
				{name: "live group", owner: original, caseOwner: original, change: "group-survivors.txt", value: "72 73", want: "process closure"},
				{name: "missing closure", owner: original, caseOwner: original, change: "compute-after-release.csv", want: "process closure"},
			} {
				t.Run(tc.name, func(t *testing.T) {
					run := t.TempDir()
					files := map[string]string{
						"owner.txt":              tc.owner + " token=<redacted>\n",
						"job-pgid.txt":           "72\n",
						"device-before-lock.csv": uuid + ", NVIDIA GB10, 12.1, 580.1, 100 MiB, 100 MiB\n",
						"gpu-lock-exit.txt":      "0\n",
						"native.lease.log":       "gpu-lock: released (label=run, rc=0)\n",
						"survivors.txt":          "", "group-survivors.txt": "",
						"compute-before-release.csv": "", "compute-after-release.csv": "",
					}
					if tc.change != "" {
						if tc.value == "" {
							delete(files, tc.change)
						} else {
							files[tc.change] = tc.value
						}
					}
					for name, data := range files {
						writeCustodyFile(t, run, name, data)
					}
					c, err := ReadCustody(filepath.Join(run, row.name), row.target)
					if err == nil {
						err = c.Check(tc.caseOwner, uuid, true)
					}
					if tc.want == "" && err != nil || tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)) {
						t.Fatalf("custody = %v, want %q", err, tc.want)
					}
				})
			}
		})
	}
}

func TestCustodyTargets(t *testing.T) {
	const lease = "pid=71 host=node0 label=run-t epoch=1795730000 at=2026-11-26T15:00:00-08:00 pgid=72"
	uuid := DeviceUUID([16]byte{0x42})

	for _, tc := range []struct {
		target string
		cc     string
	}{
		{"sm_75", "7.5"},
		{"sm_80", "8.0"},
		{"sm_86", "8.6"},
		{"sm_89", "8.9"},
		{"sm_90", "9.0"},
		{"sm_90a", "9.0"},
		{"sm_100", "10.0"},
		{"sm_100a", "10.0"},
		{"sm_100f", "10.0"},
		{"sm_103", "10.3"},
		{"sm_103a", "10.3"},
		{"sm_103f", "10.3"},
		{"sm_120", "12.0"},
		{"sm_120a", "12.0"},
		{"sm_120f", "12.0"},
		{"sm_121", "12.1"},
		{"sm_121a", "12.1"},
	} {
		t.Run(tc.target, func(t *testing.T) {
			run := t.TempDir()
			writeCustodyFile(t, run, "owner.txt", lease+" token=<redacted>\n")
			writeCustodyFile(t, run, "job-pgid.txt", "72\n")
			writeCustodyFile(t, run, "device-before-lock.csv", uuid+", NVIDIA GPU, "+tc.cc+", 580.1, 100 MiB, 100 MiB\n")
			c, err := ReadCustody(filepath.Join(run, "case"), tc.target)
			if err != nil {
				t.Fatalf("ReadCustody(%q): %v", tc.target, err)
			}
			if err := c.Check(lease, uuid, true); err != nil {
				t.Fatalf("Check(%q): %v", tc.target, err)
			}
		})
	}

	for _, bad := range []string{"", "sm_", "sm_9", "sm_09", "sm_121b", "compute_90", "sm_90 ", "9.0"} {
		t.Run("reject_"+bad, func(t *testing.T) {
			run := t.TempDir()
			if _, err := ReadCustody(filepath.Join(run, "case"), bad); err == nil {
				t.Fatalf("ReadCustody(%q) unexpectedly succeeded", bad)
			}
		})
	}
}

func TestCustodyMultiGPU(t *testing.T) {
	const lease = "pid=71 host=dgx-h100 label=multi epoch=1795730000 at=2026-11-26T15:00:00-08:00 pgid=72"
	gpu0 := DeviceUUID([16]byte{0x10})
	gpu1 := DeviceUUID([16]byte{0x11})
	gpuOther := DeviceUUID([16]byte{0x99})

	t.Run("homogeneous_multi_gpu", func(t *testing.T) {
		run := t.TempDir()
		writeCustodyFile(t, run, "owner.txt", lease+" token=<redacted>\n")
		writeCustodyFile(t, run, "job-pgid.txt", "72\n")
		csvData := gpu0 + ", NVIDIA H100, 9.0, 580.1, 80000 MiB, 80000 MiB\n" +
			gpu1 + ", NVIDIA H100, 9.0, 580.1, 80000 MiB, 80000 MiB\n"
		writeCustodyFile(t, run, "device-before-lock.csv", csvData)

		c, err := ReadCustody(filepath.Join(run, "case"), "sm_90a")
		if err != nil {
			t.Fatalf("ReadCustody: %v", err)
		}
		if err := c.Check(lease, gpu0, true); err != nil {
			t.Errorf("Check(gpu0): %v", err)
		}
		if err := c.Check(lease, gpu1, true); err != nil {
			t.Errorf("Check(gpu1): %v", err)
		}
		if err := c.Check(lease, gpuOther, true); err == nil {
			t.Error("Check(unrecorded gpu) unexpectedly succeeded")
		}
	})

	t.Run("heterogeneous_multi_gpu", func(t *testing.T) {
		run := t.TempDir()
		writeCustodyFile(t, run, "owner.txt", lease+" token=<redacted>\n")
		writeCustodyFile(t, run, "job-pgid.txt", "72\n")
		csvData := gpu0 + ", NVIDIA L40S, 8.9, 580.1, 46068 MiB, 46068 MiB\n" +
			gpu1 + ", NVIDIA RTX 5090, 12.0, 580.1, 32607 MiB, 32607 MiB\n"
		writeCustodyFile(t, run, "device-before-lock.csv", csvData)

		c, err := ReadCustody(filepath.Join(run, "case"), "sm_120a")
		if err != nil {
			t.Fatalf("ReadCustody: %v", err)
		}
		if err := c.Check(lease, gpu1, true); err != nil {
			t.Errorf("Check(matching gpu1): %v", err)
		}
		if err := c.Check(lease, gpu0, true); err == nil {
			t.Error("Check(wrong-capability gpu0) unexpectedly succeeded")
		}
	})

	t.Run("malformed_row_rejected", func(t *testing.T) {
		run := t.TempDir()
		writeCustodyFile(t, run, "owner.txt", lease+" token=<redacted>\n")
		writeCustodyFile(t, run, "job-pgid.txt", "72\n")
		csvData := gpu0 + ", NVIDIA H100, 9.0, 580.1, 80000 MiB, 80000 MiB\n" +
			"not-a-uuid, NVIDIA H100, 9.0, 580.1, 80000 MiB, 80000 MiB\n"
		writeCustodyFile(t, run, "device-before-lock.csv", csvData)

		if _, err := ReadCustody(filepath.Join(run, "case"), "sm_90"); err == nil {
			t.Fatal("ReadCustody unexpectedly accepted malformed UUID row")
		}
	})
}

func TestCustodyStructuredLeaseMetadata(t *testing.T) {
	t.Setenv("GPU_LOCK_DISABLED", "")
	const owner = "pid=71 host=example label=run epoch=1795730000 at=2026-11-26T15:00:00-08:00"
	uuid := DeviceUUID([16]byte{0x22})

	for _, tc := range []struct {
		name      string
		leaseJSON string
		extraFile string
		extraData string
		wantErr   string
	}{
		{
			name:      "valid_released",
			leaseJSON: `{"label":"run","released":true,"exit_code":0}`,
		},
		{
			name:      "disabled_flag",
			leaseJSON: `{"disabled":true}`,
		},
		{
			name:      "nonzero_exit",
			leaseJSON: `{"label":"run","released":true,"exit_code":2}`,
			wantErr:   "nonzero GPU lease exit",
		},
		{
			name:      "not_released",
			leaseJSON: `{"label":"run","released":false,"exit_code":0}`,
			wantErr:   "matching GPU lease release",
		},
		{
			name:      "wrong_label",
			leaseJSON: `{"label":"other","released":true,"exit_code":0}`,
			wantErr:   "matching GPU lease release",
		},
		{
			name:      "invalid_json",
			leaseJSON: `{not json`,
			wantErr:   "invalid lease.json",
		},
		{
			name:      "nonempty_survivors_rejected",
			leaseJSON: `{"label":"run","released":true,"exit_code":0}`,
			extraFile: "group-survivors.txt",
			extraData: "72\n",
			wantErr:   "process closure",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			run := t.TempDir()
			writeCustodyFile(t, run, "owner.txt", owner+" token=<redacted>\n")
			writeCustodyFile(t, run, "job-pgid.txt", "72\n")
			writeCustodyFile(t, run, "device-before-lock.csv", uuid+", NVIDIA H100, 9.0, 580.1, 80000 MiB, 80000 MiB\n")
			writeCustodyFile(t, run, "lease.json", tc.leaseJSON)
			if tc.extraFile != "" {
				writeCustodyFile(t, run, tc.extraFile, tc.extraData)
			}
			c, err := ReadCustody(filepath.Join(run, "case"), "sm_90a")
			if err != nil {
				t.Fatalf("ReadCustody: %v", err)
			}
			err = c.Check(owner, uuid, true)
			if tc.wantErr == "" && err != nil {
				t.Fatalf("Check = %v, want nil", err)
			}
			if tc.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tc.wantErr)) {
				t.Fatalf("Check = %v, want substring %q", err, tc.wantErr)
			}
		})
	}
}

func TestCustodyLockDisabledEnv(t *testing.T) {
	t.Setenv("GPU_LOCK_DISABLED", "1")
	const owner = "pid=71 host=example label=run epoch=1795730000 at=2026-11-26T15:00:00-08:00"
	uuid := DeviceUUID([16]byte{0x33})

	run := t.TempDir()
	writeCustodyFile(t, run, "owner.txt", owner+" token=<redacted>\n")
	writeCustodyFile(t, run, "job-pgid.txt", "72\n")
	writeCustodyFile(t, run, "device-before-lock.csv", uuid+", NVIDIA A100, 8.0, 580.1, 80000 MiB, 80000 MiB\n")

	c, err := ReadCustody(filepath.Join(run, "case"), "sm_80")
	if err != nil {
		t.Fatalf("ReadCustody: %v", err)
	}
	if err := c.Check(owner, uuid, true); err != nil {
		t.Fatalf("Check with GPU_LOCK_DISABLED=1: %v", err)
	}
}
