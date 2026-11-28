package gpulease

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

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

func TestOwnerDigestFile(t *testing.T) {
	dir := t.TempDir()
	target, path := filepath.Join(dir, "record"), filepath.Join(dir, "owner")
	body := []byte("pid=6 host=test label=one epoch=10 at=2026-11-27T17:00:00Z")
	owner, err := lock.ParseOwner(body)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(target, body, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target, path); err != nil {
		t.Fatal(err)
	}
	want, err := ownerDigest(body, owner)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := readOwnerDigest(path, owner); err != nil || got != want {
		t.Fatalf("regular owner target: %x, %v", got, err)
	}
	if err := os.Remove(target); err != nil {
		t.Fatal(err)
	}
	if err := syscall.Mkfifo(target, 0600); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() {
		_, err := readOwnerDigest(path, owner)
		done <- err
	}()
	select {
	case err := <-done:
		if err == nil || !strings.Contains(err.Error(), "bounded regular file") {
			t.Fatalf("replaced owner: %v", err)
		}
	case <-time.After(5 * time.Second):
		if fd, err := syscall.Open(target, syscall.O_RDWR|syscall.O_NONBLOCK, 0); err == nil {
			defer syscall.Close(fd)
			select {
			case <-done:
			case <-time.After(time.Second):
			}
		}
		t.Fatal("reread waited for a writer on the replacement owner FIFO")
	}
}
