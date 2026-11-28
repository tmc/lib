package main

import (
	"bytes"
	"errors"
	"io"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

type fakeDevice struct {
	uuid         driver.Uuid
	major, minor int
	record       func(string) error
}

func (d fakeDevice) Uuid() (driver.Uuid, error) { return d.uuid, d.record("uuid") }
func (d fakeDevice) ComputeCapability() (int, int, error) {
	return d.major, d.minor, d.record("capability")
}
func (d fakeDevice) PrimaryCtxRetain() (driver.Context, error) {
	return driver.Context(17), d.record("retain")
}
func (d fakeDevice) PrimaryCtxRelease() error { return d.record("release") }

func TestCapacity(t *testing.T) {
	const uuid = "GPU-12000000-0000-0000-0000-000000000000"
	const valid = "lease open uuid capability lease current retain push memory pop release lease"
	for _, tt := range []struct {
		name, fail, calls, want string
	}{
		{"success", "", valid, ""},
		{"args", "args", "", "require -uuid"},
		{"visibility", "visibility", "", "CUDA_VISIBLE_DEVICES"},
		{"no lease", "lease", "lease", "injected"},
		{"wrong UUID", "wrong UUID", "lease open uuid", "UUID"},
		{"wrong capability", "wrong capability", "lease open uuid capability", "capability"},
		{"lease changed before context", "second lease", "lease open uuid capability lease", "lease changed"},
		{"preexisting context", "preexisting context", "lease open uuid capability lease current", "already has"},
		{"retain fails", "retain", "lease open uuid capability lease current retain", "retain CUDA"},
		{"push fails", "push", "lease open uuid capability lease current retain push release", "push CUDA"},
		{"query fails", "memory", strings.TrimSuffix(valid, " lease"), "query CUDA"},
		{"pop fails", "pop", strings.TrimSuffix(valid, " lease"), "pop CUDA"},
		{"wrong popped context", "wrong popped context", strings.TrimSuffix(valid, " lease"), "differs"},
		{"release fails", "release", strings.TrimSuffix(valid, " lease"), "release CUDA"},
		{"lease changed after context", "third lease", valid, "lease changed"},
		{"nonsensical memory", "bad memory", valid, "invalid memory"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var calls []string
			record := func(name string) error {
				calls = append(calls, name)
				if tt.fail == name {
					return errors.New("injected")
				}
				return nil
			}
			var out bytes.Buffer
			owner := lock.Owner{PID: 5, PGID: 6, Host: "testhost", Label: "test", Epoch: 10, At: time.Unix(10, 0)}
			callsToLease := 0
			lease := func() (lock.Owner, error) {
				callsToLease++
				o := owner
				if (tt.fail == "second lease" && callsToLease == 2) ||
					(tt.fail == "third lease" && callsToLease == 3) {
					o.PID++
				}
				return o, record("lease")
			}
			open := func() (capacityDevice, error) {
				d := fakeDevice{uuid: driver.Uuid{Bytes: [16]byte{0x12}}, major: 12, minor: 1, record: record}
				if tt.fail == "wrong UUID" {
					d.uuid.Bytes[0] = 0x13
				}
				if tt.fail == "wrong capability" {
					d.major = 10
					d.minor = 3
				}
				return d, record("open")
			}
			args := []string{"-uuid", uuid, "-capability", "12.1"}
			if tt.fail == "args" {
				args = append(args, "unexpected")
			}
			visibility := func(string) string {
				if tt.fail == "visibility" {
					return uuid + ",1"
				}
				return uuid
			}
			err := run(args, visibility, &out, io.Discard, lease, open, contextOps{
				current: func() (driver.Context, error) {
					if tt.fail == "preexisting context" {
						return 19, record("current")
					}
					return 0, record("current")
				},
				push: func(got driver.Context) error {
					if got != 17 {
						t.Fatalf("push context %v, want 17", got)
					}
					return record("push")
				},
				pop: func() (driver.Context, error) {
					if tt.fail == "wrong popped context" {
						return 19, record("pop")
					}
					return 17, record("pop")
				},
				memory: func() (uint, uint, error) {
					if tt.fail == "bad memory" {
						return 1024, 256, record("memory")
					}
					return 256, 1024, record("memory")
				},
			})
			if tt.want == "" {
				if err != nil || out.String() != "256 1024\n" {
					t.Fatalf("run = %q, %v", &out, err)
				}
			} else if err == nil || !strings.Contains(err.Error(), tt.want) || out.Len() != 0 {
				t.Fatalf("run = %q, %v; want error containing %q with no output", &out, err, tt.want)
			}
			if strings.Join(calls, " ") != tt.calls {
				t.Fatalf("calls = %v, want %v", calls, tt.calls)
			}
		})
	}
}

func TestProcessGroup(t *testing.T) {
	for _, tc := range []struct {
		name   string
		pgid   int
		change func(map[int]process)
		want   bool
	}{
		{"Bash legacy job control", 0, nil, true},
		{"explicit same group", 12, nil, true},
		{"explicit wrong group", 8, nil, false},
		{"legacy wrong group", 0, func(p map[int]process) { p[18] = process{parent: 12, group: 18, session: 3} }, false},
		{"legacy nonleader child", 0, func(p map[int]process) {
			p[14] = process{parent: 6, group: 12, session: 3}
			p[18] = process{parent: 14, group: 12, session: 3}
		}, false},
		{"legacy unrelated group leader", 0, func(p map[int]process) { p[12] = process{parent: 7, group: 12, session: 3} }, false},
		{"legacy different session", 0, func(p map[int]process) { p[6] = process{parent: 3, group: 6, session: 2} }, false},
		{"legacy holder in job group", 0, func(p map[int]process) { p[6] = process{parent: 3, group: 12, session: 3} }, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tree := map[int]process{
				18: {parent: 12, group: 12, session: 3},
				12: {parent: 6, group: 12, session: 3},
				6:  {parent: 3, group: 6, session: 3},
			}
			if tc.change != nil {
				tc.change(tree)
			}
			read := func(pid int) (process, error) {
				if p, ok := tree[pid]; ok {
					return p, nil
				}
				return process{}, errors.New("process not found")
			}
			_, got := checkProcessGroup(lock.Owner{PID: 6, PGID: tc.pgid}, 18, 12, read)
			if (got == nil) != tc.want {
				t.Fatalf("checkProcessGroup = %v, want success %v", got, tc.want)
			}
		})
	}
}

func TestProcessStat(t *testing.T) {
	p, err := parseProcess([]byte("18 (worker name) (wrapped)) S 12 12 3"+strings.Repeat(" 0", 15)+" 123"), 18)
	if err != nil || p != (process{parent: 12, group: 12, session: 3, started: 123}) {
		t.Fatalf("parseProcess = %+v, %v", p, err)
	}
	if _, err := lock.ParseOwner([]byte("pid=6 pgid=0")); err == nil {
		t.Fatal("explicit zero group treated as missing")
	}
}

func TestBashJobControlLayout(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("requires Linux process stat")
	}
	if holderText := os.Getenv("CUDACAPACITY_TEST_HOLDER"); holderText != "" {
		holder, err := strconv.Atoi(holderText)
		if err != nil {
			t.Fatal(err)
		}
		group, err := syscall.Getpgid(0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := checkProcessGroup(lock.Owner{PID: holder}, os.Getpid(), group, readProcess); err != nil {
			t.Fatal(err)
		}
		return
	}
	// Reproduce the installed canonical lock's direct command child and
	// Bash job control, using no lock or CUDA.
	cmd := exec.CommandContext(t.Context(), "/bin/bash", "-c", `
export CUDACAPACITY_TEST_HOLDER=$$
set -m
/bin/bash -c '"$1" -test.run "^TestBashJobControlLayout$"; status=$?; exit "$status"' bash "$1" &
child=$!
set +m
wait "$child"
`, "bash", os.Args[0])
	if output, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("Bash job-control layout: %v\n%s", err, output)
	}
}

func TestOwnerDigest(t *testing.T) {
	const legacy = "pid=6 host=test label=one token=credential epoch=10 at=2026-11-27T17:00:00Z"
	owner, err := lock.ParseOwner([]byte(legacy))
	if err != nil {
		t.Fatal(err)
	}
	before, err := ownerDigest([]byte(legacy), owner)
	if err != nil {
		t.Fatal(err)
	}
	after, err := ownerDigest([]byte(strings.Replace(legacy, "credential", "rotated", 1)), owner)
	if err != nil || before == after {
		t.Fatal("same parsed owner with changed credentials retained the old pin")
	}
	for _, extra := range []string{" pgid=0", " orphan-of=5"} {
		if _, err := ownerDigest([]byte(legacy+extra), owner); err == nil || strings.Contains(err.Error(), "credential") {
			t.Fatalf("invalid owner accepted or exposed: %v", err)
		}
	}
}
