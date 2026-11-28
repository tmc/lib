package lock

import (
	"crypto/sha256"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// JobIdentity binds the raw owner record and process generations.
type JobIdentity struct {
	holder, leader process
	leaderPID      int
	ownerDigest    [sha256.Size]byte
}

func readOwnerDigest(path string, expected Owner) ([sha256.Size]byte, error) {
	var zero [sha256.Size]byte
	body, err := readHeldOwner(path)
	if err != nil {
		return zero, errors.New("cannot reread bounded regular file for GPU lease owner")
	}
	return ownerDigest(body, expected)
}

func ownerDigest(body []byte, expected Owner) ([sha256.Size]byte, error) {
	owner, err := ParseOwner(body)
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
func checkProcessGroup(owner Owner, pid, group int, read func(int) (process, error)) (JobIdentity, error) {
	if group <= 1 || (owner.PGID != 0 && owner.PGID != group) {
		return JobIdentity{}, errors.New("GPU lease process group differs from the current process")
	}
	probe, err := read(pid)
	if err != nil || probe.group != group {
		return JobIdentity{}, errors.New("cannot establish current process group")
	}
	holder, err := read(owner.PID)
	if err != nil {
		return JobIdentity{}, errors.New("cannot establish GPU lease holder generation")
	}
	childPID, child := pid, probe
	for range 128 {
		if owner.PGID == 0 && (child.group != group || child.session != probe.session) {
			return JobIdentity{}, errors.New("legacy process ancestry leaves the command process group")
		}
		if child.parent == owner.PID {
			if owner.PGID == 0 && (holder.group == group || childPID != group || holder.session != probe.session) {
				return JobIdentity{}, errors.New("legacy GPU lease has no matching direct command group leader")
			}
			again, err := read(owner.PID)
			if err != nil || again != holder {
				return JobIdentity{}, errors.New("GPU lease holder changed while checking ancestry")
			}
			again, err = read(childPID)
			if err != nil || again != child {
				return JobIdentity{}, errors.New("GPU lease command changed while checking ancestry")
			}
			return JobIdentity{holder: holder, leader: child, leaderPID: childPID}, nil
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
	return JobIdentity{}, errors.New("GPU lease holder is not an ancestor of the current process")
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
