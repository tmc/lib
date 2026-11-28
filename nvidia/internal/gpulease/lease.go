// Package gpulease checks inherited Linux GPU lease process custody.
package gpulease

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// Identity binds the raw owner record and process generations.
type Identity struct {
	holder, leader process
	leaderPID      int
	ownerDigest    [sha256.Size]byte
}

// Observe checks the current process is in the inherited GPU lease job.
func Observe() (lock.Owner, Identity, error) {
	if runtime.GOOS != "linux" {
		return lock.Owner{}, Identity{}, errors.New("requires an inherited Linux GPU lease")
	}
	owner, err := lock.Inherited(os.Getenv)
	if err != nil {
		return lock.Owner{}, Identity{}, errors.New("cannot establish inherited GPU lease")
	}
	group, err := syscall.Getpgid(0)
	if err != nil {
		return lock.Owner{}, Identity{}, fmt.Errorf("read GPU lease process group: %w", err)
	}
	ownerDigest, err := readOwnerDigest(filepath.Join(lock.DefaultDir(), "owner"), owner)
	if err != nil {
		return lock.Owner{}, Identity{}, err
	}
	current, err := checkProcessGroup(owner, os.Getpid(), group, readProcess)
	if err != nil {
		return lock.Owner{}, Identity{}, err
	}
	if again, err := readOwnerDigest(filepath.Join(lock.DefaultDir(), "owner"), owner); err != nil || again != ownerDigest {
		return lock.Owner{}, Identity{}, errors.New("GPU lease owner record changed while checking ancestry")
	}
	current.ownerDigest = ownerDigest
	return owner, current, nil
}

func readOwnerDigest(path string, expected lock.Owner) ([sha256.Size]byte, error) {
	var zero [sha256.Size]byte
	// Owner paths can change after lock.Inherited. Do not wait for a
	// replacement FIFO, but preserve symlinks to regular owner records.
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		return zero, errors.New("cannot reread GPU lease owner")
	}
	defer f.Close()
	const maxOwner = 64 << 10
	fi, err := f.Stat()
	if err != nil || !fi.Mode().IsRegular() || fi.Size() < 1 || fi.Size() > maxOwner {
		return zero, errors.New("GPU lease owner is not a bounded regular file")
	}
	body, err := io.ReadAll(io.LimitReader(f, maxOwner+1))
	if err != nil || int64(len(body)) != fi.Size() || len(body) > maxOwner {
		return zero, errors.New("cannot reread GPU lease owner")
	}
	return ownerDigest(body, expected)
}

func ownerDigest(body []byte, expected lock.Owner) ([sha256.Size]byte, error) {
	owner, err := lock.ParseOwner(body)
	if err != nil || owner.String() != expected.String() {
		return [sha256.Size]byte{}, errors.New("GPU lease owner differs from inherited owner")
	}
	for _, field := range strings.Fields(string(body)) {
		if strings.HasPrefix(field, "orphan-of=") {
			return [sha256.Size]byte{}, errors.New("GPU lease owner records an orphaned command")
		}
	}
	return sha256.Sum256(body), nil
}

type process struct {
	parent  int
	group   int
	session int
	started uint64
}

// checkProcessGroup permits a legacy owner without pgid only if the actual
// lease-holder child is a process-group leader in the same session. The old
// Bash lock uses job control and does not start a new session with setsid.
func checkProcessGroup(owner lock.Owner, pid, group int, read func(int) (process, error)) (Identity, error) {
	if group <= 1 || (owner.PGID != 0 && owner.PGID != group) {
		return Identity{}, errors.New("GPU lease process group differs from the current process")
	}
	probe, err := read(pid)
	if err != nil || probe.group != group {
		return Identity{}, errors.New("cannot establish current process group")
	}
	holder, err := read(owner.PID)
	if err != nil {
		return Identity{}, errors.New("cannot establish GPU lease holder generation")
	}
	childPID, child := pid, probe
	for range 128 {
		if owner.PGID == 0 && (child.group != group || child.session != probe.session) {
			return Identity{}, errors.New("legacy process ancestry leaves the command process group")
		}
		if child.parent == owner.PID {
			if owner.PGID == 0 && (holder.group == group || childPID != group || holder.session != probe.session) {
				return Identity{}, errors.New("legacy GPU lease has no matching direct command group leader")
			}
			again, err := read(owner.PID)
			if err != nil || again != holder {
				return Identity{}, errors.New("GPU lease holder changed while checking ancestry")
			}
			again, err = read(childPID)
			if err != nil || again != child {
				return Identity{}, errors.New("GPU lease command changed while checking ancestry")
			}
			return Identity{holder: holder, leader: child, leaderPID: childPID}, nil
		}
		if child.parent <= 1 || child.parent == childPID {
			break
		}
		childPID = child.parent
		child, err = read(childPID)
		if err != nil {
			break
		}
	}
	return Identity{}, errors.New("GPU lease holder is not an ancestor of the current process")
}

func readProcess(pid int) (process, error) {
	data, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "stat"))
	if err != nil {
		return process{}, err
	}
	return parseProcess(data, pid)
}

func parseProcess(data []byte, pid int) (process, error) {
	line := string(data)
	nameEnd := strings.LastIndexByte(line, ')')
	if nameEnd < 0 || !strings.HasPrefix(line, strconv.Itoa(pid)+" (") {
		return process{}, errors.New("invalid process stat")
	}
	// The comm field may itself contain spaces and parentheses. After its
	// terminator, stat begins with state, parent PID, group and session.
	fields := strings.Fields(line[nameEnd+1:])
	if len(fields) < 20 || fields[0] == "Z" || fields[0] == "X" {
		return process{}, errors.New("missing live process stat")
	}
	var p process
	for i, dst := range []*int{&p.parent, &p.group, &p.session} {
		n, err := strconv.Atoi(fields[i+1])
		if err != nil || n < 0 || (i > 0 && n == 0) {
			return process{}, errors.New("invalid process stat identity")
		}
		*dst = n
	}
	started, err := strconv.ParseUint(fields[19], 10, 64)
	if err != nil || started == 0 {
		return process{}, errors.New("invalid process start time")
	}
	p.started = started
	return p, nil
}
