// Cudacapacity reports ordinary free and total GPU memory under an inherited lease.
package main

import (
	"crypto/sha256"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"syscall"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

var gpuUUID = regexp.MustCompile(`^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)

type capacityDevice interface {
	Uuid() (driver.Uuid, error)
	ComputeCapability() (int, int, error)
	PrimaryCtxRetain() (driver.Context, error)
	PrimaryCtxRelease() error
}

type contextOps struct {
	current func() (driver.Context, error)
	push    func(driver.Context) error
	pop     func() (driver.Context, error)
	memory  func() (uint, uint, error)
}

func main() {
	if err := run(os.Args[1:], os.Getenv, os.Stdout, os.Stderr, leaseCheck(), openDevice, contextOps{
		current: driver.CtxGetCurrent,
		push:    driver.Context.PushCurrent,
		pop:     driver.CtxPopCurrent,
		memory:  driver.MemGetInfo,
	}); err != nil && !errors.Is(err, flag.ErrHelp) {
		fmt.Fprintln(os.Stderr, "cudacapacity:", err)
		os.Exit(1)
	}
}

func run(args []string, getenv func(string) string, out, diagnostic io.Writer,
	lease func() (lock.Owner, error), open func() (capacityDevice, error), ops contextOps) error {
	fs := flag.NewFlagSet("cudacapacity", flag.ContinueOnError)
	fs.SetOutput(diagnostic)
	uuid := fs.String("uuid", "", "assigned physical GPU UUID")
	capability := fs.String("capability", "", "assigned CUDA compute capability (for example 12.1)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 || !gpuUUID.MatchString(*uuid) || (*capability != "12.1" && *capability != "10.3") {
		return errors.New("require -uuid GPU-… and -capability 12.1 or 10.3")
	}
	if getenv("CUDA_VISIBLE_DEVICES") != *uuid {
		return errors.New("CUDA_VISIBLE_DEVICES must contain only the assigned UUID")
	}
	owner, err := lease()
	if err != nil {
		return err
	}
	sameLease := func() error {
		got, err := lease()
		if err != nil {
			return err
		}
		if got.String() != owner.String() {
			return errors.New("inherited GPU lease changed")
		}
		return nil
	}
	d, err := open()
	if err != nil {
		return err
	}
	id, err := d.Uuid()
	if err != nil {
		return fmt.Errorf("read CUDA device UUID: %w", err)
	}
	b := id.Bytes
	if got := fmt.Sprintf("GPU-%x-%x-%x-%x-%x", b[:4], b[4:6], b[6:8], b[8:10], b[10:]); got != *uuid {
		return fmt.Errorf("CUDA ordinal 0 UUID %s differs from assignment", got)
	}
	major, minor, err := d.ComputeCapability()
	if err != nil {
		return fmt.Errorf("read CUDA compute capability: %w", err)
	}
	if got := fmt.Sprintf("%d.%d", major, minor); got != *capability {
		return fmt.Errorf("CUDA ordinal 0 capability %s differs from assignment", got)
	}
	if err := sameLease(); err != nil {
		return err
	}
	free, total, err := memoryInfo(d, ops)
	if err != nil {
		return err
	}
	if err := sameLease(); err != nil {
		return err
	}
	if total == 0 || free > total {
		return errors.New("CUDA returned invalid memory sizes")
	}
	_, err = fmt.Fprintf(out, "%d %d\n", free, total)
	return err
}

func openDevice() (capacityDevice, error) {
	if err := driver.Load(""); err != nil {
		return nil, fmt.Errorf("load CUDA driver: %w", err)
	}
	if err := driver.Init(0); err != nil {
		return nil, fmt.Errorf("initialize CUDA driver: %w", err)
	}
	n, err := driver.DeviceGetCount()
	if err != nil {
		return nil, fmt.Errorf("count visible CUDA devices: %w", err)
	}
	if n != 1 {
		return nil, fmt.Errorf("expected one visible CUDA device, got %d", n)
	}
	d, err := driver.DeviceGet(0)
	if err != nil {
		return nil, fmt.Errorf("open CUDA ordinal 0: %w", err)
	}
	return d, nil
}

func memoryInfo(d capacityDevice, ops contextOps) (free, total uint, err error) {
	runtime.LockOSThread()
	safe := true
	defer func() {
		// Keep a thread locked if we cannot prove it is free of a CUDA
		// context. The standalone probe exits on this failure.
		if safe {
			runtime.UnlockOSThread()
		}
	}()
	current, err := ops.current()
	if err != nil {
		return 0, 0, fmt.Errorf("get current CUDA context: %w", err)
	}
	if current != 0 {
		return 0, 0, errors.New("CUDA thread already has a current context")
	}
	ctx, err := d.PrimaryCtxRetain()
	if err != nil {
		return 0, 0, fmt.Errorf("retain CUDA primary context: %w", err)
	}
	defer func() {
		if release := d.PrimaryCtxRelease(); release != nil {
			err = errors.Join(err, fmt.Errorf("release CUDA primary context: %w", release))
		}
	}()
	safe = false
	if err := ops.push(ctx); err != nil {
		return 0, 0, fmt.Errorf("push CUDA primary context: %w", err)
	}
	free, total, err = ops.memory()
	if err != nil {
		err = fmt.Errorf("query CUDA memory: %w", err)
	}
	popped, popErr := ops.pop()
	switch {
	case popErr != nil:
		err = errors.Join(err, fmt.Errorf("pop CUDA primary context: %w", popErr))
	case popped != ctx:
		err = errors.Join(err, errors.New("popped CUDA context differs from the retained context"))
	default:
		safe = true
	}
	return free, total, err
}

func leaseCheck() func() (lock.Owner, error) {
	var initial leaseProcesses
	return func() (lock.Owner, error) {
		owner, current, err := inherited()
		if err != nil {
			return lock.Owner{}, err
		}
		if initial != (leaseProcesses{}) && current != initial {
			return lock.Owner{}, errors.New("GPU lease process generation changed")
		}
		initial = current
		return owner, nil
	}
}

type leaseProcesses struct {
	holder, leader process
	leaderPID      int
	ownerDigest    [sha256.Size]byte
}

func inherited() (lock.Owner, leaseProcesses, error) {
	if runtime.GOOS != "linux" {
		return lock.Owner{}, leaseProcesses{}, errors.New("capacity probe requires an inherited Linux GPU lease")
	}
	owner, err := lock.Inherited(os.Getenv)
	if err != nil {
		return lock.Owner{}, leaseProcesses{}, errors.New("cannot establish inherited GPU lease")
	}
	group, err := syscall.Getpgid(0)
	if err != nil {
		return lock.Owner{}, leaseProcesses{}, fmt.Errorf("read probe process group: %w", err)
	}
	ownerDigest, err := readOwnerDigest(owner)
	if err != nil {
		return lock.Owner{}, leaseProcesses{}, err
	}
	current, err := checkProcessGroup(owner, os.Getpid(), group, readProcess)
	if err != nil {
		return lock.Owner{}, leaseProcesses{}, err
	}
	if again, err := readOwnerDigest(owner); err != nil || again != ownerDigest {
		return lock.Owner{}, leaseProcesses{}, errors.New("GPU lease owner record changed while checking ancestry")
	}
	current.ownerDigest = ownerDigest
	return owner, current, nil
}

func readOwnerDigest(expected lock.Owner) ([sha256.Size]byte, error) {
	body, err := os.ReadFile(filepath.Join(lock.DefaultDir(), "owner"))
	if err != nil {
		return [sha256.Size]byte{}, errors.New("cannot reread GPU lease owner")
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
func checkProcessGroup(owner lock.Owner, pid, group int, read func(int) (process, error)) (leaseProcesses, error) {
	if group <= 1 || (owner.PGID != 0 && owner.PGID != group) {
		return leaseProcesses{}, errors.New("GPU lease process group differs from the probe")
	}
	probe, err := read(pid)
	if err != nil || probe.group != group {
		return leaseProcesses{}, errors.New("cannot establish probe process group")
	}
	holder, err := read(owner.PID)
	if err != nil {
		return leaseProcesses{}, errors.New("cannot establish GPU lease holder generation")
	}
	childPID, child := pid, probe
	for range 128 {
		if owner.PGID == 0 && (child.group != group || child.session != probe.session) {
			return leaseProcesses{}, errors.New("legacy probe ancestry leaves the command process group")
		}
		if child.parent == owner.PID {
			if owner.PGID == 0 && (holder.group == group || childPID != group || holder.session != probe.session) {
				return leaseProcesses{}, errors.New("legacy GPU lease has no matching direct command group leader")
			}
			again, err := read(owner.PID)
			if err != nil || again != holder {
				return leaseProcesses{}, errors.New("GPU lease holder changed while checking ancestry")
			}
			again, err = read(childPID)
			if err != nil || again != child {
				return leaseProcesses{}, errors.New("GPU lease command changed while checking ancestry")
			}
			return leaseProcesses{holder: holder, leader: child, leaderPID: childPID}, nil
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
	return leaseProcesses{}, errors.New("GPU lease holder is not an ancestor of the probe")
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
