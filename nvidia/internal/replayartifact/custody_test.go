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
