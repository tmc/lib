package handoff

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"golang.org/x/sys/unix"
)

const defaultUpgradeTimeout = 30 * time.Second

// Options configures an [Upgrader].
type Options struct {
	// UpgradeTimeout bounds how long [Upgrader.Upgrade] waits for the child
	// process to signal [Upgrader.Ready]. Defaults to 30s when <= 0.
	UpgradeTimeout time.Duration

	// ExecPath is the binary executed on [Upgrader.Upgrade]. Defaults to
	// [os.Executable] when empty.
	ExecPath string

	// Args are the command-line arguments passed to the child process
	// (excluding argv[0]). Defaults to os.Args[1:] when nil.
	Args []string

	// Env is the environment passed to the child process. Defaults to
	// [os.Environ] when nil. Handoff control variables are always stamped.
	Env []string

	// RunID identifies a logical server instance across upgrade generations.
	// Generated randomly on a fresh parent if empty.
	RunID string

	// VMM provides CUDA Virtual Memory Management operations. Defaults to
	// [DefaultVMM] when nil.
	VMM VMM

	// ControlFD optionally overrides [EnvControlFD] when > 0, allowing
	// in-process socketpair handoff without exec.
	ControlFD int

	// ExpectedParentPID optionally overrides [EnvParentPID] when ControlFD > 0.
	// When 0 and ControlFD > 0, parent PID verification is skipped.
	ExpectedParentPID int

	// ControlSocketPath optionally binds an AF_UNIX listener with 0600
	// permissions. When empty (the default), Upgrade uses an anonymous
	// socketpair inherited across exec.
	ControlSocketPath string
}

type registeredListener struct {
	name      string
	network   string
	addr      string
	boundAddr string
	ln        net.Listener
}

type adoptedListener struct {
	spec    ListenerSpec
	ln      net.Listener
	claimed bool
}

type registeredSlab struct {
	spec SlabSpec
	fd   int // owned dup'd FD with FD_CLOEXEC
}

// Upgrader manages listener and CUDA VMM slab handoff across graceful binary
// upgrades.
type Upgrader struct {
	opts Options
	vmm  VMM

	isChild      bool
	runID        string
	generationID uint64

	ctrlConn *net.UnixConn // child -> parent status channel, closed after Ready or error

	mu              sync.Mutex
	listeners       []*registeredListener
	adoptedListens  []*adoptedListener
	registeredSlabs map[string]*registeredSlab
	slabOrder       []string
	adoptedSlabs    map[string]*MappedSlab
	adoptedOrder    []string

	readyDone bool
	upgrading bool
	closed    bool

	exitOnce sync.Once
	exitCh   chan struct{}
}

// New creates an [Upgrader]. If the process was spawned by a parent's
// [Upgrader.Upgrade] (detected via [EnvControlFD] or [Options.ControlFD]),
// New receives the manifest and SCM_RIGHTS FDs, validates every listener and
// VMM slab, and maps all slabs before returning.
//
// If any adoption step fails, New rolls back all partial mappings and closes
// all received FDs, sends the error to the parent, and returns a non-nil error.
func New(opts Options) (*Upgrader, error) {
	if opts.UpgradeTimeout <= 0 {
		opts.UpgradeTimeout = defaultUpgradeTimeout
	}
	vmm := opts.VMM
	if vmm == nil {
		vmm = DefaultVMM()
	}

	u := &Upgrader{
		opts:            opts,
		vmm:             vmm,
		registeredSlabs: make(map[string]*registeredSlab),
		adoptedSlabs:    make(map[string]*MappedSlab),
		exitCh:          make(chan struct{}),
	}

	ctrlFD, expectedPPID, isChild, err := detectControlFD(opts)
	if err != nil {
		return nil, err
	}
	if !isChild {
		u.runID = opts.RunID
		if u.runID == "" {
			u.runID = newRunID()
		}
		return u, nil
	}

	u.isChild = true
	if err := u.adoptFromControlFD(ctrlFD, expectedPPID); err != nil {
		return nil, err
	}
	return u, nil
}

func detectControlFD(opts Options) (fd int, expectedPPID int, isChild bool, err error) {
	if opts.ControlFD > 0 {
		return opts.ControlFD, opts.ExpectedParentPID, true, nil
	}
	rawFD := os.Getenv(EnvControlFD)
	if rawFD == "" {
		return -1, 0, false, nil
	}
	parsedFD, err := strconv.Atoi(rawFD)
	if err != nil || parsedFD < 0 {
		return -1, 0, false, fmt.Errorf("handoff: invalid %s=%q", EnvControlFD, rawFD)
	}
	if rawPPID := os.Getenv(EnvParentPID); rawPPID != "" {
		p, err := strconv.Atoi(rawPPID)
		if err != nil || p <= 0 {
			unix.Close(parsedFD)
			return -1, 0, false, fmt.Errorf("handoff: invalid %s=%q", EnvParentPID, rawPPID)
		}
		expectedPPID = p
	}
	return parsedFD, expectedPPID, true, nil
}

func (u *Upgrader) adoptFromControlFD(ctrlFD int, expectedPPID int) error {
	uc, err := unixConnFromFD(ctrlFD)
	if err != nil {
		return err
	}

	fail := func(cause error) error {
		_ = sendStatus(uc, handoffStatus{OK: false, Error: cause.Error()})
		_ = uc.Close()
		return cause
	}

	if err := uc.SetReadDeadline(time.Now().Add(u.opts.UpgradeTimeout)); err != nil {
		return fail(fmt.Errorf("handoff: set adoption deadline: %w", err))
	}

	manifest, fds, err := recvManifestAndFDs(uc)
	if err != nil {
		return fail(err)
	}
	// Clear read deadline for subsequent lifecycle.
	_ = uc.SetReadDeadline(time.Time{})

	// Track remaining unowned FDs so rollback closes every single one.
	fdConsumed := make([]bool, len(fds))
	closeUnconsumed := func() {
		for i, fd := range fds {
			if !fdConsumed[i] && fd >= 0 {
				unix.Close(fd)
				fdConsumed[i] = true
			}
		}
	}

	if expectedPPID > 0 && manifest.ParentPID != expectedPPID {
		closeUnconsumed()
		return fail(fmt.Errorf("%w: manifest parent pid %d != expected %d",
			ErrInvalidManifest, manifest.ParentPID, expectedPPID))
	}

	u.runID = manifest.RunID
	u.generationID = manifest.GenerationID

	rollback := func() {
		for _, al := range u.adoptedListens {
			if al.ln != nil {
				_ = al.ln.Close()
			}
		}
		u.adoptedListens = nil
		for _, name := range u.adoptedOrder {
			if s, ok := u.adoptedSlabs[name]; ok {
				_ = s.Close()
			}
		}
		u.adoptedSlabs = make(map[string]*MappedSlab)
		u.adoptedOrder = nil
		closeUnconsumed()
	}

	// 1. Adopt listeners.
	for i, spec := range manifest.Listeners {
		fd := fds[i]
		fdConsumed[i] = true
		f := os.NewFile(uintptr(fd), "handoff-listener-"+spec.Name)
		ln, err := net.FileListener(f)
		closeErr := f.Close()
		if err != nil {
			rollback()
			return fail(fmt.Errorf("handoff: adopt listener %q (%s %s): %w", spec.Name, spec.Network, spec.Addr, err))
		}
		if closeErr != nil {
			_ = ln.Close()
			rollback()
			return fail(fmt.Errorf("handoff: close temp listener fd %q: %w", spec.Name, closeErr))
		}
		spec.FD = -1
		u.adoptedListens = append(u.adoptedListens, &adoptedListener{
			spec: spec,
			ln:   ln,
		})
	}

	// 2. Adopt and map VMM slabs (fail-closed on any validation or mapping error).
	slabBaseIdx := len(manifest.Listeners)
	for i, spec := range manifest.Slabs {
		fdIdx := slabBaseIdx + i
		fd := fds[fdIdx]
		fdConsumed[fdIdx] = true

		if spec.Name == "" {
			unix.Close(fd)
			rollback()
			return fail(fmt.Errorf("%w: slab[%d] has empty name", ErrInvalidManifest, i))
		}
		if _, dup := u.adoptedSlabs[spec.Name]; dup {
			unix.Close(fd)
			rollback()
			return fail(fmt.Errorf("%w: duplicate slab name %q", ErrInvalidManifest, spec.Name))
		}

		mapped, err := u.adoptOneSlab(spec, fd)
		if err != nil {
			rollback()
			return fail(err)
		}
		u.adoptedSlabs[spec.Name] = mapped
		u.adoptedOrder = append(u.adoptedOrder, spec.Name)
	}

	u.ctrlConn = uc
	return nil
}

// adoptOneSlab validates, imports, reserves, maps, and protects a single VMM
// slab. On error, it cleans up all partial VMM state and closes fd.
func (u *Upgrader) adoptOneSlab(spec SlabSpec, fd int) (*MappedSlab, error) {
	// Validate device UUID.
	gotUUID, err := u.vmm.DeviceUUID(spec.DeviceOrdinal)
	if err != nil {
		unix.Close(fd)
		return nil, fmt.Errorf("%w: slab %q device %d: %v", ErrDeviceMismatch, spec.Name, spec.DeviceOrdinal, err)
	}
	if spec.DeviceUUID != "" && gotUUID != spec.DeviceUUID {
		unix.Close(fd)
		return nil, fmt.Errorf("%w: slab %q device %d uuid %q != manifest %q",
			ErrDeviceMismatch, spec.Name, spec.DeviceOrdinal, gotUUID, spec.DeviceUUID)
	}

	// Validate granularity and size alignment.
	devGran, err := u.vmm.Granularity(spec.DeviceOrdinal)
	if err != nil {
		unix.Close(fd)
		return nil, fmt.Errorf("%w: slab %q query granularity: %v", ErrGranularityMismatch, spec.Name, err)
	}
	if spec.Size == 0 || spec.Granularity == 0 || devGran == 0 ||
		spec.Granularity != devGran || spec.Size%devGran != 0 {
		unix.Close(fd)
		return nil, fmt.Errorf("%w: slab %q size=%d manifest_gran=%d device_gran=%d",
			ErrGranularityMismatch, spec.Name, spec.Size, spec.Granularity, devGran)
	}

	// Import POSIX FD into CUDA VMM handle.
	handle, err := u.vmm.ImportPOSIXFD(fd)
	if err != nil {
		unix.Close(fd)
		return nil, fmt.Errorf("handoff: import slab %q: %w", spec.Name, err)
	}

	// Reserve virtual address range.
	var va uint64
	switch spec.Mode {
	case RequireSameVA:
		if spec.BaseVA == 0 {
			_ = u.vmm.ReleaseHandle(handle)
			unix.Close(fd)
			return nil, fmt.Errorf("%w: slab %q RequireSameVA with zero BaseVA", ErrVACollision, spec.Name)
		}
		va, err = u.vmm.AddressReserve(spec.Size, spec.Granularity, spec.BaseVA)
		if err != nil {
			_ = u.vmm.ReleaseHandle(handle)
			unix.Close(fd)
			if errors.Is(err, ErrVACollision) {
				return nil, fmt.Errorf("handoff: slab %q: %w", spec.Name, err)
			}
			return nil, fmt.Errorf("handoff: slab %q reserve VA %#x: %w", spec.Name, spec.BaseVA, err)
		}
		if va != spec.BaseVA {
			_ = u.vmm.AddressFree(va, spec.Size)
			_ = u.vmm.ReleaseHandle(handle)
			unix.Close(fd)
			return nil, fmt.Errorf("%w: slab %q requested %#x, got %#x", ErrVACollision, spec.Name, spec.BaseVA, va)
		}
	case AllowRelocate:
		va, err = u.vmm.AddressReserve(spec.Size, spec.Granularity, spec.BaseVA)
		if err != nil && errors.Is(err, ErrVACollision) && spec.BaseVA != 0 {
			va, err = u.vmm.AddressReserve(spec.Size, spec.Granularity, 0)
		}
		if err != nil {
			_ = u.vmm.ReleaseHandle(handle)
			unix.Close(fd)
			return nil, fmt.Errorf("handoff: slab %q reserve VA: %w", spec.Name, err)
		}
	default:
		_ = u.vmm.ReleaseHandle(handle)
		unix.Close(fd)
		return nil, fmt.Errorf("%w: slab %q unknown mode %v", ErrInvalidManifest, spec.Name, spec.Mode)
	}

	// Map physical allocation into the reserved VA range.
	if err := u.vmm.Map(va, spec.Size, handle); err != nil {
		_ = u.vmm.AddressFree(va, spec.Size)
		_ = u.vmm.ReleaseHandle(handle)
		unix.Close(fd)
		return nil, fmt.Errorf("handoff: map slab %q at %#x: %w", spec.Name, va, err)
	}

	// Apply requested access protection (PROT_READ or PROT_READ|PROT_WRITE).
	if err := u.vmm.SetAccess(va, spec.Size, spec.DeviceOrdinal, spec.Access); err != nil {
		_ = u.vmm.Unmap(va, spec.Size)
		_ = u.vmm.AddressFree(va, spec.Size)
		_ = u.vmm.ReleaseHandle(handle)
		unix.Close(fd)
		return nil, fmt.Errorf("handoff: set access %s on slab %q: %w", spec.Access, spec.Name, err)
	}

	// Release imported handle immediately; the active mapping retains a
	// reference to the underlying physical pages.
	if err := u.vmm.ReleaseHandle(handle); err != nil {
		_ = u.vmm.Unmap(va, spec.Size)
		_ = u.vmm.AddressFree(va, spec.Size)
		unix.Close(fd)
		return nil, fmt.Errorf("handoff: release handle for slab %q: %w", spec.Name, err)
	}

	return &MappedSlab{
		Name:          spec.Name,
		DeviceOrdinal: spec.DeviceOrdinal,
		DeviceUUID:    gotUUID,
		BaseVA:        va,
		RequestedVA:   spec.BaseVA,
		Size:          spec.Size,
		Granularity:   spec.Granularity,
		Mode:          spec.Mode,
		Access:        spec.Access,
		SHA256:        spec.SHA256,
		FD:            fd,
		vmm:           u.vmm,
	}, nil
}

// IsChild reports whether this Upgrader adopted state from a parent process.
func (u *Upgrader) IsChild() bool { return u.isChild }

// RunID returns the stable identifier for this server across generations.
func (u *Upgrader) RunID() string { return u.runID }

// GenerationID returns the zero-based upgrade generation (0 for a fresh parent).
func (u *Upgrader) GenerationID() uint64 { return u.generationID }

// Listen returns a handed-off listener matching (network, addr) if one was
// adopted from the parent, or binds a fresh listener otherwise. The returned
// listener is automatically registered for subsequent upgrades.
func (u *Upgrader) Listen(network, addr string) (net.Listener, error) {
	u.mu.Lock()
	defer u.mu.Unlock()

	if u.closed {
		return nil, ErrClosed
	}

	// Check for an unclaimed adopted listener matching (network, addr).
	for _, al := range u.adoptedListens {
		if al.claimed {
			continue
		}
		if al.spec.Network == network && (al.spec.Addr == addr || al.ln.Addr().String() == addr) {
			al.claimed = true
			u.listeners = append(u.listeners, &registeredListener{
				name:      al.spec.Name,
				network:   network,
				addr:      addr,
				boundAddr: al.ln.Addr().String(),
				ln:        al.ln,
			})
			return al.ln, nil
		}
	}

	ln, err := net.Listen(network, addr)
	if err != nil {
		return nil, err
	}
	u.listeners = append(u.listeners, &registeredListener{
		name:      fmt.Sprintf("%s:%s", network, ln.Addr().String()),
		network:   network,
		addr:      addr,
		boundAddr: ln.Addr().String(),
		ln:        ln,
	})
	return ln, nil
}

// RegisterSlab registers a resident VMM slab and its exported POSIX FD to be
// handed off during [Upgrader.Upgrade]. The Upgrader duplicates exportFD with
// FD_CLOEXEC so the caller retains independent ownership of exportFD.
func (u *Upgrader) RegisterSlab(spec SlabSpec, exportFD int) error {
	if spec.Name == "" {
		return fmt.Errorf("%w: empty slab name", ErrInvalidManifest)
	}
	if spec.Size == 0 || spec.Granularity == 0 || spec.Size%spec.Granularity != 0 {
		return fmt.Errorf("%w: slab %q size %d not aligned to granularity %d",
			ErrGranularityMismatch, spec.Name, spec.Size, spec.Granularity)
	}
	if exportFD < 0 {
		return fmt.Errorf("handoff: slab %q invalid export fd %d", spec.Name, exportFD)
	}

	dupFD, err := dupCloexec(exportFD)
	if err != nil {
		return fmt.Errorf("handoff: register slab %q: %w", spec.Name, err)
	}

	u.mu.Lock()
	defer u.mu.Unlock()

	if u.closed {
		unix.Close(dupFD)
		return ErrClosed
	}
	if _, exists := u.registeredSlabs[spec.Name]; exists {
		unix.Close(dupFD)
		return fmt.Errorf("handoff: slab %q already registered", spec.Name)
	}

	spec.FD = dupFD
	u.registeredSlabs[spec.Name] = &registeredSlab{
		spec: spec,
		fd:   dupFD,
	}
	u.slabOrder = append(u.slabOrder, spec.Name)
	return nil
}

// AdoptedSlab returns the mapped VMM slab adopted during [New] under name.
func (u *Upgrader) AdoptedSlab(name string) (*MappedSlab, bool) {
	u.mu.Lock()
	defer u.mu.Unlock()
	s, ok := u.adoptedSlabs[name]
	return s, ok
}

// Ready signals the parent process that this child has adopted all listeners
// and VMM slabs and passed startup/parity checks. Calling Ready on a fresh
// parent is a no-op.
func (u *Upgrader) Ready() error {
	u.mu.Lock()
	if u.closed {
		u.mu.Unlock()
		return ErrClosed
	}
	if u.readyDone {
		u.mu.Unlock()
		return ErrAlreadyReady
	}
	u.readyDone = true
	uc := u.ctrlConn
	u.ctrlConn = nil
	// Close any unclaimed adopted listeners so they do not leak.
	for _, al := range u.adoptedListens {
		if !al.claimed && al.ln != nil {
			_ = al.ln.Close()
			al.claimed = true
		}
	}
	u.mu.Unlock()

	if uc == nil {
		return nil
	}
	err := sendStatus(uc, handoffStatus{OK: true})
	closeErr := uc.Close()
	if err != nil {
		return err
	}
	return closeErr
}

// Upgrade spawns a replacement child binary, transfers the manifest, listener
// FDs, and VMM POSIX_FD handles via SCM_RIGHTS, and waits for the child to
// call [Upgrader.Ready].
//
// On success, Upgrade closes [Upgrader.Exit] and returns nil. If the child
// fails validation, crashes, or exceeds UpgradeTimeout/ctx before Ready,
// Upgrade aborts cleanly and returns an error while leaving this parent live
// and able to retry later.
func (u *Upgrader) Upgrade(ctx context.Context) error {
	u.mu.Lock()
	if u.closed {
		u.mu.Unlock()
		return ErrClosed
	}
	if u.upgrading {
		u.mu.Unlock()
		return ErrUpgradeInProgress
	}
	u.upgrading = true
	u.mu.Unlock()

	defer func() {
		u.mu.Lock()
		u.upgrading = false
		u.mu.Unlock()
	}()

	execPath := u.opts.ExecPath
	if execPath == "" {
		var err error
		execPath, err = os.Executable()
		if err != nil {
			return fmt.Errorf("handoff: resolve executable: %w", err)
		}
	}
	args := u.opts.Args
	if args == nil && len(os.Args) > 1 {
		args = os.Args[1:]
	}

	parentFD, childFD, err := socketPair()
	if err != nil {
		return err
	}

	childFile := os.NewFile(uintptr(childFD), "cuda-handoff-child-ctrl")
	cmd := exec.Command(execPath, args...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.ExtraFiles = []*os.File{childFile}
	cmd.Env = buildChildEnv(u.opts.Env, 3, os.Getpid())

	if err := cmd.Start(); err != nil {
		_ = childFile.Close()
		_ = unix.Close(parentFD)
		return fmt.Errorf("handoff: start child %s: %w", execPath, err)
	}
	// Parent no longer needs the child end of the socketpair.
	_ = childFile.Close()

	child := &childWait{done: make(chan struct{})}
	go func() {
		child.err = cmd.Wait()
		close(child.done)
	}()

	err = u.transferAndAwaitReady(ctx, parentFD, child)
	if err != nil {
		// Ensure child is terminated and reaped on failure so no zombie lingers.
		select {
		case <-child.done:
		default:
			if cmd.Process != nil {
				_ = cmd.Process.Kill()
			}
			<-child.done
		}
		return err
	}

	u.signalExit()
	return nil
}

// childWait reports the exit of a child process. done is closed after err is
// set, so any number of readers observe the result.
type childWait struct {
	done chan struct{}
	err  error
}

// waitDone returns done, or a nil channel (never ready) if c is nil.
func (c *childWait) waitDone() <-chan struct{} {
	if c == nil {
		return nil
	}
	return c.done
}

// upgradeOverFD performs the parent half of a handoff over an already-created
// control socket FD (used by in-process tests without exec).
func (u *Upgrader) upgradeOverFD(ctx context.Context, parentFD int) error {
	u.mu.Lock()
	if u.closed {
		u.mu.Unlock()
		unix.Close(parentFD)
		return ErrClosed
	}
	if u.upgrading {
		u.mu.Unlock()
		unix.Close(parentFD)
		return ErrUpgradeInProgress
	}
	u.upgrading = true
	u.mu.Unlock()

	defer func() {
		u.mu.Lock()
		u.upgrading = false
		u.mu.Unlock()
	}()

	if err := u.transferAndAwaitReady(ctx, parentFD, nil); err != nil {
		return err
	}
	u.signalExit()
	return nil
}

func (u *Upgrader) transferAndAwaitReady(ctx context.Context, parentFD int, child *childWait) error {
	uc, err := unixConnFromFD(parentFD)
	if err != nil {
		return err
	}
	defer uc.Close()

	manifest, sendFDs, err := u.snapshotForHandoff()
	if err != nil {
		return err
	}
	defer func() {
		for _, fd := range sendFDs {
			unix.Close(fd)
		}
	}()

	deadline := time.Now().Add(u.opts.UpgradeTimeout)
	if ctxDeadline, ok := ctx.Deadline(); ok && ctxDeadline.Before(deadline) {
		deadline = ctxDeadline
	}
	_ = uc.SetWriteDeadline(deadline)

	if err := sendManifestAndFDs(uc, manifest, sendFDs); err != nil {
		return fmt.Errorf("handoff: send manifest and fds: %w", err)
	}

	// Wait for child Ready/error status, racing against ctx cancellation and
	// child process exit.
	type statusResult struct {
		st  handoffStatus
		err error
	}
	statusCh := make(chan statusResult, 1)
	// Set the deadline before starting the reader so the later deadline
	// changes below cannot be overwritten by a late-starting goroutine.
	if err := uc.SetReadDeadline(deadline); err != nil {
		return fmt.Errorf("handoff: set read deadline: %w", err)
	}
	go func() {
		st, err := recvStatus(uc, time.Time{})
		statusCh <- statusResult{st: st, err: err}
	}()

	select {
	case res := <-statusCh:
		if res.err != nil {
			// Check if child exited with an error.
			if child != nil {
				select {
				case <-child.done:
					return fmt.Errorf("%w: %v (read status: %v)", ErrChildExited, child.err, res.err)
				default:
				}
			}
			return fmt.Errorf("handoff: await child ready: %w", res.err)
		}
		if !res.st.OK {
			return fmt.Errorf("handoff: child rejected upgrade: %s", res.st.Error)
		}
		return nil

	case <-ctx.Done():
		_ = uc.SetReadDeadline(time.Now())
		<-statusCh
		return fmt.Errorf("handoff: upgrade canceled: %w", ctx.Err())

	case <-child.waitDone():
		werr := child.err
		// Child exited; give statusCh a brief moment in case it wrote an error
		// status right before exiting.
		_ = uc.SetReadDeadline(time.Now().Add(50 * time.Millisecond))
		res := <-statusCh
		if res.err == nil && !res.st.OK {
			return fmt.Errorf("handoff: child rejected upgrade: %s", res.st.Error)
		}
		return fmt.Errorf("%w: %v", ErrChildExited, werr)
	}
}

// snapshotForHandoff builds the Manifest and duplicates all listener and slab
// FDs under lock so the caller owns the returned slice of FDs.
func (u *Upgrader) snapshotForHandoff() (Manifest, []int, error) {
	u.mu.Lock()
	defer u.mu.Unlock()

	m := Manifest{
		Version:      ManifestVersion,
		RunID:        u.runID,
		GenerationID: u.generationID + 1,
		ParentPID:    os.Getpid(),
	}

	var fds []int
	cleanup := func() {
		for _, fd := range fds {
			unix.Close(fd)
		}
	}

	for _, rl := range u.listeners {
		fd, err := dupListenerFD(rl.ln)
		if err != nil {
			cleanup()
			return Manifest{}, nil, fmt.Errorf("handoff: dup listener %q: %w", rl.name, err)
		}
		fds = append(fds, fd)
		m.Listeners = append(m.Listeners, ListenerSpec{
			Name:    rl.name,
			Network: rl.network,
			Addr:    rl.boundAddr,
		})
	}

	seenSlabs := make(map[string]bool)
	for _, name := range u.slabOrder {
		rs := u.registeredSlabs[name]
		if rs == nil {
			continue
		}
		dupFD, err := dupCloexec(rs.fd)
		if err != nil {
			cleanup()
			return Manifest{}, nil, fmt.Errorf("handoff: dup slab %q: %w", name, err)
		}
		fds = append(fds, dupFD)
		m.Slabs = append(m.Slabs, rs.spec)
		seenSlabs[name] = true
	}

	// Also propagate any still-open adopted slabs not explicitly re-registered.
	for _, name := range u.adoptedOrder {
		if seenSlabs[name] {
			continue
		}
		ms := u.adoptedSlabs[name]
		if ms == nil {
			continue
		}
		ms.mu.Lock()
		if ms.closed || ms.FD < 0 {
			ms.mu.Unlock()
			continue
		}
		dupFD, err := dupCloexec(ms.FD)
		ms.mu.Unlock()
		if err != nil {
			cleanup()
			return Manifest{}, nil, fmt.Errorf("handoff: dup adopted slab %q: %w", name, err)
		}
		fds = append(fds, dupFD)
		m.Slabs = append(m.Slabs, SlabSpec{
			Name:          ms.Name,
			DeviceOrdinal: ms.DeviceOrdinal,
			DeviceUUID:    ms.DeviceUUID,
			BaseVA:        ms.BaseVA,
			Size:          ms.Size,
			Granularity:   ms.Granularity,
			Mode:          ms.Mode,
			Access:        ms.Access,
			SHA256:        ms.SHA256,
		})
	}

	return m, fds, nil
}

func dupListenerFD(ln net.Listener) (int, error) {
	if sc, ok := ln.(syscall.Conn); ok {
		raw, err := sc.SyscallConn()
		if err != nil {
			return -1, err
		}
		var dupFD int
		var dupErr error
		if err := raw.Control(func(fd uintptr) {
			dupFD, dupErr = dupCloexec(int(fd))
		}); err != nil {
			return -1, err
		}
		return dupFD, dupErr
	}
	type filer interface {
		File() (*os.File, error)
	}
	if fl, ok := ln.(filer); ok {
		f, err := fl.File()
		if err != nil {
			return -1, err
		}
		defer f.Close()
		return dupCloexec(int(f.Fd()))
	}
	return -1, fmt.Errorf("handoff: listener %T does not expose a file descriptor", ln)
}

func buildChildEnv(base []string, fd int, parentPID int) []string {
	if base == nil {
		base = os.Environ()
	}
	out := make([]string, 0, len(base)+2)
	for _, kv := range base {
		if strings.HasPrefix(kv, EnvControlFD+"=") || strings.HasPrefix(kv, EnvParentPID+"=") {
			continue
		}
		out = append(out, kv)
	}
	out = append(out,
		fmt.Sprintf("%s=%d", EnvControlFD, fd),
		fmt.Sprintf("%s=%d", EnvParentPID, parentPID),
	)
	return out
}

// Exit returns a channel that is closed when a replacement child signals
// [Upgrader.Ready] or when [Upgrader.Stop] / [Upgrader.Close] is called.
func (u *Upgrader) Exit() <-chan struct{} {
	return u.exitCh
}

func (u *Upgrader) signalExit() {
	u.exitOnce.Do(func() {
		close(u.exitCh)
	})
}

// Stop signals the process to stop accepting new work and drain.
func (u *Upgrader) Stop() {
	u.signalExit()
}

// Close releases all resources owned by the Upgrader, including duplicated
// slab export FDs, unclaimed adopted listeners, and any unclosed adopted slabs.
// Close is nil-safe and idempotent.
func (u *Upgrader) Close() error {
	if u == nil {
		return nil
	}
	u.signalExit()

	u.mu.Lock()
	if u.closed {
		u.mu.Unlock()
		return nil
	}
	u.closed = true
	uc := u.ctrlConn
	u.ctrlConn = nil
	regSlabs := u.registeredSlabs
	u.registeredSlabs = nil
	u.slabOrder = nil
	adoptedSlabs := u.adoptedSlabs
	u.adoptedSlabs = nil
	u.adoptedOrder = nil
	adoptedListens := u.adoptedListens
	u.adoptedListens = nil
	u.mu.Unlock()

	var errs []error
	if uc != nil {
		if err := uc.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	for _, rs := range regSlabs {
		if rs.fd >= 0 {
			if err := unix.Close(rs.fd); err != nil {
				errs = append(errs, err)
			}
		}
	}
	for _, ms := range adoptedSlabs {
		if err := ms.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	for _, al := range adoptedListens {
		if !al.claimed && al.ln != nil {
			if err := al.ln.Close(); err != nil {
				errs = append(errs, err)
			}
		}
	}
	return errors.Join(errs...)
}

func newRunID() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("run-%d-%d", os.Getpid(), time.Now().UnixNano())
	}
	return hex.EncodeToString(b[:])
}
