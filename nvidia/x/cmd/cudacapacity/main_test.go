package main

import (
	"bytes"
	"errors"
	"io"
	"strings"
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

func TestAncestry(t *testing.T) {
	tree := map[int]int{9: 8, 8: 5, 5: 1, 4: 1}
	parent := func(pid int) int { return tree[pid] }
	if !descendsFrom(9, 5, parent) || !descendsFrom(5, 5, parent) {
		t.Fatal("rejected inherited owner")
	}
	if descendsFrom(9, 4, parent) || descendsFrom(1, 1, parent) {
		t.Fatal("accepted unrelated or system owner")
	}
}
