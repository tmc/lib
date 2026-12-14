package lock

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	// DefaultMaxHold is the fallback threshold for evaluating dead lock holders.
	DefaultMaxHold = 3600 * time.Second
	// DefaultPollInterval is the delay between acquisition attempts.
	DefaultPollInterval = 250 * time.Millisecond

	// emptyOwnerGrace is the threshold before reclaiming empty or unparsable owner files.
	emptyOwnerGrace = 15 * time.Second
)

var (
	// ErrTimeout is returned when lock acquisition exceeds maximum wait duration.
	ErrTimeout = errors.New("cudalock: timed out waiting for lock")
	// ErrParentUnwritable is returned when the parent directory of the lock is missing or unwritable.
	ErrParentUnwritable = errors.New("cudalock: lock parent directory missing or unwritable")
)

// Process-wide reentrancy tracking per directory.
type dirHold struct {
	count        int
	holderPID    int
	inherited    bool
	owner        Owner
	namespace    *namespace
	ownerData    string
	retired      string
	retiredInfo  os.FileInfo
	ownerRemoved bool
	cleanupOnly  bool

	// priorHeld is the GPU_LOCK_HELD value a root acquisition replaced
	// when it exported its own, restored on release.
	priorHeld string

	// leaseFile holds an exclusive flock(2) on <dir>.lease for the entire
	// lifetime of a root hold so contenders can distinguish live Go holders
	// from SIGKILL'd holders immediately without PID-reuse or 15s grace hazards.
	leaseFile *os.File
	scope     *scopeLease
}

var (
	processMu    sync.Mutex
	processHolds = make(map[string]*dirHold)
	reclaimHook  func()             // testing hook for deterministic TOCTOU race simulation
	restoreHook  func(aside string) // testing hook for deterministic restore failure simulation
)

// DefaultDir returns the default host-wide lock directory:
//
//  1. $GPU_LOCKDIR when non-empty,
//  2. $XDG_RUNTIME_DIR/cuda-gpu-lock/lock when XDG_RUNTIME_DIR is set,
//  3. <os.TempDir()>/cuda-gpu-lock-<uid>/lock otherwise.
func DefaultDir() string {
	return defaultDir(os.Getenv)
}

// IsDefaultDir reports whether dir, a canonical path as returned by
// [Handle.Dir], names one of the current default lock directories (including
// per-device directories resolved from CUDA_VISIBLE_DEVICES).
// The comparison resolves symbolic links in each default directory's parent,
// as [Acquire] does.
func IsDefaultDir(dir string) bool {
	return isDefaultDir(dir)
}

func tempBaseDir(env func(string) string) string {
	tmp := ""
	if env != nil {
		tmp = env("TMPDIR")
	}
	if tmp == "" {
		tmp = os.TempDir()
	}
	return filepath.Join(tmp, fmt.Sprintf("cuda-gpu-lock-%d", os.Getuid()))
}

func defaultDir(env func(string) string) string {
	if env != nil {
		if dir := env("GPU_LOCKDIR"); dir != "" {
			return dir
		}
		if xdg := env("XDG_RUNTIME_DIR"); xdg != "" {
			return filepath.Join(xdg, "cuda-gpu-lock", "lock")
		}
	}
	return filepath.Join(tempBaseDir(env), "lock")
}

// defaultDirs returns the canonical list of default lock directories for env.
// When CUDA_VISIBLE_DEVICES names a concrete device list, it returns one sorted
// per-device directory per unique device under filepath.Dir(defaultDir(env)).
// Otherwise it returns the single host-wide defaultDir(env).
func defaultDirs(env func(string) string) []string {
	hostDir := defaultDir(env)
	if env != nil {
		if devs := parseCUDAVisibleDevices(env("CUDA_VISIBLE_DEVICES")); len(devs) > 0 {
			return deviceLockDirs(filepath.Dir(hostDir), devs)
		}
	}
	return []string{hostDir}
}

func ensureTempBaseDir(base string) error {
	fi, err := os.Lstat(base)
	if errors.Is(err, os.ErrNotExist) {
		if err := os.MkdirAll(base, 0700); err != nil {
			return err
		}
		fi, err = os.Lstat(base)
	}
	if err != nil {
		return err
	}
	if fi.Mode()&os.ModeSymlink != 0 || !fi.IsDir() {
		return fmt.Errorf("cudalock: temp base %s is not a physical directory", base)
	}
	if !dirOwnedByCurrentUser(fi) {
		return fmt.Errorf("cudalock: temp base %s is not owned by uid %d", base, os.Getuid())
	}
	return nil
}

func prepareParent(dir string) error {
	perm := os.FileMode(0755)
	if isTempFallbackPath(dir, os.Getenv) {
		perm = 0700
		if err := ensureTempBaseDir(tempBaseDir(os.Getenv)); err != nil {
			return fmt.Errorf("%w: %v", ErrParentUnwritable, err)
		}
	}
	if err := os.MkdirAll(filepath.Dir(dir), perm); err != nil {
		return fmt.Errorf("%w: %v", ErrParentUnwritable, err)
	}
	return nil
}

func isTempFallbackPath(dir string, env func(string) string) bool {
	base := filepath.Clean(tempBaseDir(env))
	clean := filepath.Clean(dir)
	return clean == base || strings.HasPrefix(clean, base+string(filepath.Separator))
}

func parseCUDAVisibleDevices(raw string) []string {
	raw = strings.TrimSpace(raw)
	if raw == "" || strings.EqualFold(raw, "all") || raw == "-1" || strings.EqualFold(raw, "NoDevFiles") {
		return nil
	}
	var out []string
	for _, part := range strings.Split(raw, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		if part == "-1" || strings.EqualFold(part, "NoDevFiles") {
			break
		}
		if strings.EqualFold(part, "all") {
			return nil
		}
		if s := sanitizeDeviceID(part); s != "" {
			out = append(out, s)
		}
	}
	return sortUnique(out)
}

func normalizeDevices(ids []string) []string {
	var out []string
	for _, raw := range ids {
		for _, part := range strings.Split(raw, ",") {
			part = strings.TrimSpace(part)
			if part == "" {
				continue
			}
			if s := sanitizeDeviceID(part); s != "" {
				out = append(out, s)
			}
		}
	}
	return sortUnique(out)
}

func sanitizeDeviceID(id string) string {
	var b strings.Builder
	b.Grow(len(id))
	for i := 0; i < len(id); i++ {
		c := id[i]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-' {
			b.WriteByte(c)
		} else {
			b.WriteByte('_')
		}
	}
	return b.String()
}

func sortUnique(in []string) []string {
	if len(in) == 0 {
		return nil
	}
	sort.Strings(in)
	w := 1
	for i := 1; i < len(in); i++ {
		if in[i] != in[w-1] {
			in[w] = in[i]
			w++
		}
	}
	return in[:w]
}

func deviceLockDirs(base string, devs []string) []string {
	dirs := make([]string, 0, len(devs))
	for _, d := range devs {
		dirs = append(dirs, filepath.Join(base, "dev-"+d, "lock"))
	}
	return dirs
}

// Disabled reports whether cooperative host locking is bypassed:
//  1. GPU_LOCK_REQUIRE=1 forces enabled (returns false),
//  2. GPU_LOCK_DISABLED=1 or CUDATEST_NO_LOCK=1 bypasses (returns true),
//  3. SLURM_JOB_ID != "" or KUBERNETES_SERVICE_HOST != "" bypasses (returns true),
//  4. otherwise enabled (returns false).
func Disabled(env func(string) string) bool {
	if env == nil {
		return false
	}
	if strings.TrimSpace(env("GPU_LOCK_REQUIRE")) == "1" {
		return false
	}
	if strings.TrimSpace(env("GPU_LOCK_DISABLED")) == "1" || strings.TrimSpace(env("CUDATEST_NO_LOCK")) == "1" {
		return true
	}
	if strings.TrimSpace(env("SLURM_JOB_ID")) != "" || strings.TrimSpace(env("KUBERNETES_SERVICE_HOST")) != "" {
		return true
	}
	return false
}

// Ensure returns a live lease: a no-op Handle when [Disabled](os.Getenv) is
// true, otherwise [Acquire](ctx, opts...) (reusing an inherited GPU_LOCK_HELD
// lease if present, or acquiring a Go-native lock and exporting GPU_LOCK_HELD
// to child processes).
func Ensure(ctx context.Context, opts ...Option) (*Handle, error) {
	if Disabled(os.Getenv) {
		return &Handle{noop: true}, nil
	}
	return Acquire(ctx, opts...)
}

// Option configures lock acquisition.
type Option func(*config)

type config struct {
	dir           string
	devices       []string
	hostExclusive bool
	label         string
	pollInterval  time.Duration
	maxHold       time.Duration
	noReclaim     bool
	deviceScope   *scopeLease
}

// WithDir sets the target lock directory verbatim, taking precedence over
// [WithHostExclusive], [WithDevices], and CUDA_VISIBLE_DEVICES.
func WithDir(dir string) Option {
	return func(c *config) {
		c.dir = dir
	}
}

// WithDevices scopes acquisition to the named GPU identifiers (for example
// UUIDs or CUDA_VISIBLE_DEVICES tokens). Multiple devices are sorted,
// deduplicated, and acquired in canonical order to prevent deadlocks, and
// released in reverse order. Use consistent identifiers across clients.
// An ordinal and a UUID for the same device are distinct lock names.
func WithDevices(ids ...string) Option {
	return func(c *config) {
		c.devices = normalizeDevices(ids)
	}
}

// WithHostExclusive acquires the host-wide exclusive lock (for full-host
// benchmarks, power/thermal/NVLink sweeps, or regression runners), taking
// precedence over [WithDevices] and CUDA_VISIBLE_DEVICES. This excludes all
// device-scoped leases using the same physical [DefaultDir] and scope protocol.
func WithHostExclusive() Option {
	return func(c *config) {
		c.hostExclusive = true
	}
}

func resolveDirs(cfg config, env func(string) string) []string {
	if cfg.dir != "" {
		return []string{cfg.dir}
	}
	if cfg.hostExclusive {
		return []string{defaultDir(env)}
	}
	if len(cfg.devices) > 0 {
		return deviceLockDirs(filepath.Dir(defaultDir(env)), cfg.devices)
	}
	return defaultDirs(env)
}

// WithLabel sets a descriptive human label for the lock holder.
func WithLabel(label string) Option {
	return func(c *config) {
		c.label = label
	}
}

// WithPollInterval sets the interval between acquisition retries. If d is
// shorter than DefaultPollInterval, the returned handle's Release also waits
// for the namespace guard at interval d.
func WithPollInterval(d time.Duration) Option {
	return func(c *config) {
		c.pollInterval = d
	}
}

// WithMaxHold sets the grace threshold for evaluating stale dead holders.
func WithMaxHold(d time.Duration) Option {
	return func(c *config) {
		c.maxHold = d
	}
}

// WithNoReclaim refuses to remove or replace a contended lock, including dead,
// malformed and ownerless locks. Acquisition waits until the caller's context
// expires or the lock is released. The owner is published after exclusive
// directory creation; no work should start before [Inherited] verifies it.
// Publication failure leaves the owned directory in place for inspection.
func WithNoReclaim() Option { return func(c *config) { c.noReclaim = true } }

// A Handle represents an acquired GPU lock (or a no-op lease from [Ensure]
// when locking is disabled).
type Handle struct {
	mu       sync.Mutex
	dir      string
	owner    Owner
	released bool
	isNested bool
	noop     bool
	hold     *dirHold
	children []*Handle
	// A nested device handle may reuse a directory acquired through
	// WithDir or inherited from another process. Neither supplies a
	// local shared lease for this request.
	nestedScope *scopeLease
	// poll is the Acquire poll interval. Release waits for the guard at the
	// shorter of poll and DefaultPollInterval, so that contenders polling
	// faster than the default cannot starve it.
	poll time.Duration
}

// Dir returns the primary (first) directory path of the acquired lock, with
// symbolic links in its parent resolved. It returns "" for a nil or no-op
// handle.
func (h *Handle) Dir() string {
	if h == nil {
		return ""
	}
	return h.dir
}

// Dirs returns all lock directory paths held by this handle, in canonical
// acquisition order. It returns nil for a nil or no-op handle.
func (h *Handle) Dirs() []string {
	if h == nil || h.noop {
		return nil
	}
	if len(h.children) > 0 {
		dirs := make([]string, len(h.children))
		for i, c := range h.children {
			dirs[i] = c.dir
		}
		return dirs
	}
	if h.dir == "" {
		return nil
	}
	return []string{h.dir}
}

// Owner returns the owner information recorded for this lock hold.
func (h *Handle) Owner() Owner {
	if h == nil {
		return Owner{}
	}
	return h.owner
}

// IsNested returns true if this handle was acquired re-entrantly within the
// same process or inherited from an ancestor process holding GPU_LOCK_HELD.
func (h *Handle) IsNested() bool {
	if h == nil {
		return false
	}
	return h.isNested
}

// Release releases the lock. A failed content removal restores the original
// canonical owner when its exact snapshot remains intact. If restoration is
// impossible, the handle retains only pending retirement cleanup and cannot
// authorize another acquisition. Release may be retried; it never removes a
// newer canonical owner while cleaning an earlier retirement.
// Close releases the GPU lock lease. It is safe on a nil Handle and
// idempotent on repeat calls.
func (h *Handle) Close() error {
	return h.Release()
}

func (h *Handle) Release() (retErr error) {
	if h == nil {
		return nil
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.released {
		return nil
	}
	defer h.releaseNestedScope()
	if h.noop {
		h.released = true
		return nil
	}
	if len(h.children) > 0 {
		for i := len(h.children) - 1; i >= 0; i-- {
			retErr = errors.Join(retErr, h.children[i].Release())
		}
		if retErr == nil {
			h.released = true
		}
		return retErr
	}
	processMu.Lock()
	hold := processHolds[h.dir]
	if hold == nil || hold != h.hold || hold.count <= 0 {
		h.released = true
		processMu.Unlock()
		return nil
	}
	if hold.retired == "" && (hold.count > 1 || hold.inherited) {
		hold.count--
		h.released = true
		if hold.count == 0 {
			delete(processHolds, h.dir)
		}
		processMu.Unlock()
		return nil
	}
	processMu.Unlock()

	g, err := openNamespace(h.dir)
	if err != nil {
		return err
	}
	defer func() { retErr = errors.Join(retErr, g.file.Close()) }()
	poll := DefaultPollInterval
	if h.poll > 0 && h.poll < poll {
		poll = h.poll
	}
	if err := g.lock(context.Background(), poll); err != nil {
		return err
	}
	defer func() { retErr = errors.Join(retErr, guardUnlock(g.file)) }()
	processMu.Lock()
	defer processMu.Unlock()
	hold = processHolds[h.dir]
	if hold == nil || hold != h.hold || hold.count <= 0 {
		h.released = true
		return nil
	}
	if !g.matches(hold.namespace) {
		return errors.New("cudalock: root retirement guard identity changed")
	}
	if hold.retired == "" && hold.count > 1 {
		hold.count--
		h.released = true
		return nil
	}
	return h.releaseRoot(g, hold, os.Remove)
}

// releaseRoot runs under h.mu, the namespace guard and processMu. removeDir is
// the final, empty-directory removal; the ordinary path uses os.Remove.
func (h *Handle) releaseRoot(g *namespaceGuard, hold *dirHold, removeDir func(string) error) error {
	if hold.retired == "" {
		data, err := os.ReadFile(filepath.Join(h.dir, "owner"))
		if err != nil {
			return fmt.Errorf("cudalock: release aborted: owner unreadable: %w", err)
		}
		if string(data) != hold.ownerData {
			return errors.New("cudalock: release aborted: lock owner displaced")
		}
		info, err := os.Lstat(h.dir)
		if err != nil {
			return fmt.Errorf("cudalock: inspect retiring lock: %w", err)
		}
		if err := g.check(); err != nil {
			return err
		}
		aside, err := os.MkdirTemp(g.parent, ".gpu-lock-released.*")
		if err != nil {
			return fmt.Errorf("cudalock: reserve retirement: %w", err)
		}
		if err := os.Remove(aside); err != nil {
			return fmt.Errorf("cudalock: prepare retirement: %w", err)
		}
		if err := os.Rename(h.dir, aside); err != nil {
			return fmt.Errorf("cudalock: move retiring lock: %w", err)
		}
		hold.retired, hold.retiredInfo = aside, info
	}
	if err := removeRetired(hold, removeDir); err != nil {
		primary := fmt.Errorf("cudalock: remove retired lock: %w", err)
		if restoreErr := restoreRetired(g, hold); restoreErr != nil {
			hold.dropLeases(h.dir)
			return errors.Join(primary, fmt.Errorf("cudalock: no canonical ownership; cleanup pending at %s: %w", hold.retired, restoreErr))
		}
		return primary
	}
	hold.dropLeases(h.dir)
	delete(processHolds, h.dir)
	hold.count = 0
	h.released = true
	// A canceled admission never exported authority. Its cleanup must leave
	// any preexisting or subsequently changed environment value intact.
	// A released root restores the value its acquisition replaced.
	if !hold.cleanupOnly {
		restoreAdmissionAuthority(h)
	}
	return nil
}

// releaseNestedScope runs under h.mu after release or admission rollback.
func (h *Handle) releaseNestedScope() {
	if h.released && h.nestedScope != nil {
		h.nestedScope.release()
		h.nestedScope = nil
	}
}

func (hold *dirHold) dropLeases(dir string) {
	if hold.leaseFile != nil {
		_ = os.Remove(leasePath(dir))
		_ = closeLeaseFile(hold.leaseFile)
		hold.leaseFile = nil
	}
	if hold.scope != nil {
		hold.scope.release()
		hold.scope = nil
	}
}

// Preserve owner until all other contents have been removed, so an ordinary
// content-removal error can restore its exact original owner. A later failure
// after owner removal has explicit pending-retirement state instead.
func removeRetired(hold *dirHold, removeDir func(string) error) error {
	info, err := os.Lstat(hold.retired)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil || !os.SameFile(info, hold.retiredInfo) {
		return errors.New("retired directory identity changed")
	}
	ownerPath := filepath.Join(hold.retired, "owner")
	data, ownerErr := os.ReadFile(ownerPath)
	if hold.ownerRemoved {
		if !errors.Is(ownerErr, os.ErrNotExist) {
			return errors.New("owner appeared after retirement")
		}
	} else {
		if ownerErr != nil || string(data) != hold.ownerData {
			return errors.New("retired owner identity changed")
		}
		entries, err := os.ReadDir(hold.retired)
		if err != nil {
			return err
		}
		for _, entry := range entries {
			if entry.Name() != "owner" {
				if err := os.RemoveAll(filepath.Join(hold.retired, entry.Name())); err != nil {
					return err
				}
			}
		}
		if err := os.Remove(ownerPath); err != nil {
			return err
		}
		hold.ownerRemoved = true
	}
	return removeDir(hold.retired)
}

func restoreRetired(g *namespaceGuard, hold *dirHold) error {
	if hold.ownerRemoved {
		return errors.New("original owner was already removed")
	}
	if err := g.check(); err != nil {
		return err
	}
	info, err := os.Lstat(hold.retired)
	if err != nil || !os.SameFile(info, hold.retiredInfo) {
		return errors.New("cannot restore changed retired directory")
	}
	data, err := os.ReadFile(filepath.Join(hold.retired, "owner"))
	if err != nil || string(data) != hold.ownerData {
		return errors.New("cannot restore changed retired owner")
	}
	if _, err := os.Lstat(g.dir); !errors.Is(err, os.ErrNotExist) {
		return errors.New("cannot restore over occupied canonical path")
	}
	if err := os.Rename(hold.retired, g.dir); err != nil {
		return err
	}
	hold.retired, hold.retiredInfo = "", nil
	return nil
}

// Acquire acquires exclusive GPU access via the atomic directory mutex.
// It blocks until the lock is acquired, the context is canceled, or an unrecoverable
// preflight error occurs. Cancellation after root publication retires that exact
// publication before returning. If retirement or guard cleanup fails after
// admission, the returned error preserves its causes and implements io.Closer
// for retrying cleanup; it does not authorize work. A caller can obtain it with
// errors.As. Cleanup retries refuse a busy or displaced namespace guard.
func Acquire(ctx context.Context, opts ...Option) (*Handle, error) {
	return acquire(ctx, acquireGuardOps{guardUnlock, (*os.File).Close}, opts...)
}

// acquireGuardOps keeps guard cleanup faults local to one admission and its
// cleanup owner. The public entry point always uses the actual guard and file.
type acquireGuardOps struct {
	unlock func(*os.File) error
	close  func(*os.File) error
}

func acquireMulti(ctx context.Context, ops acquireGuardOps, cfg config, dirs []string) (*Handle, error) {
	acquired := make([]*Handle, 0, len(dirs))
	for _, dir := range dirs {
		h, err := acquire(ctx, ops, func(c *config) {
			*c = cfg
			c.dir = dir
		})
		if err != nil {
			return nil, rollbackDevices(acquired, ops, err)
		}
		acquired = append(acquired, h)
	}
	allNested := true
	for _, h := range acquired {
		if !h.isNested {
			allNested = false
			break
		}
	}
	return &Handle{
		dir:      acquired[0].dir,
		owner:    acquired[0].owner,
		isNested: allNested,
		children: acquired,
		poll:     cfg.pollInterval,
	}, nil
}

// Roll back in reverse order using the same bounded, exact-generation cleanup
// as a canceled admission. An earlier device may fail to retire independently
// of the device that failed to acquire. Return one owner for all pending work.
func rollbackDevices(acquired []*Handle, ops acquireGuardOps, cause error) error {
	var rollback deviceCleanupError
	var failed *acquireCleanupError
	if errors.As(cause, &failed) {
		rollback.pending = append(rollback.pending, failed)
	}
	for i := len(acquired) - 1; i >= 0; i-- {
		h := acquired[i]
		// These admissions succeeded and may have exported authority.
		cleanup := &acquireCleanupError{handle: h, ops: ops, clearAuthority: true}
		if err := cleanup.Close(); err != nil {
			// A busy or displaced guard may have prevented Close from
			// reaching the ownership check. Refuse new work in that case.
			processMu.Lock()
			if hold := processHolds[h.dir]; hold == h.hold && hold.count == 1 && !hold.inherited {
				hold.cleanupOnly = true
			}
			processMu.Unlock()
			cleanup.err = err
			rollback.err = errors.Join(rollback.err, err)
			rollback.pending = append(rollback.pending, cleanup)
		}
	}
	if rollback.err == nil {
		return cause
	}
	rollback.err = errors.Join(cause, rollback.err)
	return &rollback
}

type deviceCleanupError struct {
	err     error
	pending []*acquireCleanupError
}

func (e *deviceCleanupError) Error() string { return e.err.Error() }
func (e *deviceCleanupError) Unwrap() error { return e.err }

func (e *deviceCleanupError) Close() error {
	var err error
	for _, cleanup := range e.pending {
		err = errors.Join(err, cleanup.Close())
	}
	return err
}

func acquire(ctx context.Context, ops acquireGuardOps, opts ...Option) (handle *Handle, retErr error) {
	cfg := config{
		label:        os.Getenv("GPU_LOCK_LABEL"),
		pollInterval: DefaultPollInterval,
		maxHold:      DefaultMaxHold,
	}
	for _, opt := range opts {
		opt(&cfg)
	}
	if cfg.label == "" {
		cfg.label = strconv.Itoa(os.Getpid())
	}
	if cfg.pollInterval <= 0 {
		cfg.pollInterval = DefaultPollInterval
	}

	dirs := resolveDirs(cfg, os.Getenv)
	hostDir := defaultDir(os.Getenv)
	if cfg.dir == "" && (len(dirs) != 1 || dirs[0] != hostDir) {
		if err := prepareParent(hostDir); err != nil {
			return nil, err
		}
		scope, err := acquireDeviceScope(ctx, hostDir, cfg.pollInterval)
		if err != nil {
			return nil, err
		}
		if scope == nil {
			// A verified host owner covers all requested devices. The
			// normal guarded admission revalidates it before nesting.
			dirs = []string{hostDir}
		} else {
			defer scope.release()
			cfg.deviceScope = scope
		}
	}
	if len(dirs) > 1 {
		return acquireMulti(ctx, ops, cfg, dirs)
	}
	cfg.dir = dirs[0]
	if err := prepareParent(cfg.dir); err != nil {
		return nil, err
	}
	g, err := openNamespace(cfg.dir)
	if err != nil {
		return nil, err
	}
	var owned *Handle
	clearAuthority := false
	guardFailed := false
	finalizingRoot := false
	defer func() {
		if finalizingRoot {
			defer processMu.Unlock()
		}
		// Close may consume the descriptor even when it reports an error.
		// Never retain it for retry or attempt Close a second time.
		if err := ops.close(g.file); err != nil {
			guardFailed = true
			retErr = errors.Join(retErr, fmt.Errorf("cudalock: close guard: %w", err))
		}
		if owned != nil && retErr != nil {
			if finalizingRoot {
				if hold := processHolds[owned.dir]; hold == owned.hold {
					hold.cleanupOnly = true
				}
			}
			if guardFailed || !owned.released {
				retErr = &acquireCleanupError{err: retErr, handle: owned, ops: ops, clearAuthority: clearAuthority}
			}
			handle = nil
		}
		if handle != nil && handle.isNested && cfg.deviceScope != nil {
			handle.nestedScope = cfg.deviceScope.retain()
		}
		// Environment authority must not escape before BOTH guard operations
		// succeed. A failed root admission retains only cleanup custody.
		if handle != nil && !handle.isNested && isDefaultDir(handle.dir) {
			handle.hold.priorHeld = os.Getenv("GPU_LOCK_HELD")
			_ = os.Setenv("GPU_LOCK_HELD", strconv.Itoa(handle.owner.PID))
		}
	}()
	cfg.dir = g.dir

	ticker := time.NewTicker(cfg.pollInterval)
	defer ticker.Stop()
	for {
		if err := g.lock(ctx, cfg.pollInterval); err != nil {
			return nil, err
		}
		h, acquireErr := acquireGuarded(ctx, cfg, g)
		owned = h
		if h != nil {
			h.poll = cfg.pollInterval
			if err := ctx.Err(); err != nil {
				cancelErr := cancelAdmission(h, g, err, os.Remove)
				// The finalizer installs one owner with this call's guard ops.
				if cleanup, ok := cancelErr.(*acquireCleanupError); ok {
					clearAuthority = cleanup.clearAuthority
					cancelErr = cleanup.err
				}
				acquireErr = errors.Join(acquireErr, cancelErr)
				h = nil
			}
		}
		if owned != nil && !owned.isNested {
			// Keep this publication unavailable to other local admissions
			// until guard cleanup has decided whether it authorizes work.
			// Acquire processMu while still holding the namespace guard,
			// after cancelAdmission has released its own processMu lock.
			processMu.Lock()
			finalizingRoot = true
		}
		unlockErr := ops.unlock(g.file)
		guardFailed = unlockErr != nil
		if err := errors.Join(acquireErr, unlockErr); err != nil {
			return nil, err
		}
		if h != nil {
			return h, nil
		}
		select {
		case <-ctx.Done():
			return nil, fmt.Errorf("cudalock: %w", ctx.Err())
		case <-ticker.C:
		}
	}
}

func acquireGuarded(ctx context.Context, cfg config, g *namespaceGuard) (*Handle, error) {
	cleanDir := cfg.dir
	parent := filepath.Dir(cfg.dir)
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("cudalock: %w", err)
	}
	// Every admission, including process-local and inherited references, reads
	// the current owner while holding the same namespace guard.
	processMu.Lock()
	if err := ctx.Err(); err != nil {
		processMu.Unlock()
		return nil, fmt.Errorf("cudalock: %w", err)
	}
	if hold := processHolds[cleanDir]; hold != nil && hold.count > 0 {
		if hold.retired != "" || hold.cleanupOnly {
			processMu.Unlock()
			return nil, errors.New("cudalock: prior retirement cleanup pending; no work admission")
		}
		if !g.matches(hold.namespace) {
			processMu.Unlock()
			return nil, errors.New("cudalock: held guard identity changed")
		}
		_, data, err := ownerHeldBy(cfg.dir, hold.owner.PID)
		if err != nil || data != hold.ownerData || !isAlive(hold.owner.PID) {
			processMu.Unlock()
			return nil, errors.New("cudalock: retained owner is no longer verified")
		}
		if err := ctx.Err(); err != nil {
			processMu.Unlock()
			return nil, fmt.Errorf("cudalock: %w", err)
		}
		hold.count++
		processMu.Unlock()
		return &Handle{dir: cfg.dir, owner: hold.owner, isNested: true, hold: hold}, nil
	}
	if envHeld := os.Getenv("GPU_LOCK_HELD"); envHeld != "" && isDefaultDir(cleanDir) {
		if pid, err := strconv.Atoi(strings.TrimSpace(envHeld)); err == nil && pid > 0 {
			if owner, data, err := ownerHeldBy(cfg.dir, pid); err == nil && isAlive(pid) {
				if owner.Label == "" {
					owner.Label = cfg.label
				}
				if err := ctx.Err(); err != nil {
					processMu.Unlock()
					return nil, fmt.Errorf("cudalock: %w", err)
				}
				hold := &dirHold{count: 1, holderPID: pid, inherited: true, owner: owner, namespace: &g.namespace, ownerData: data}
				processHolds[cleanDir] = hold
				processMu.Unlock()
				return &Handle{dir: cfg.dir, owner: owner, isNested: true, hold: hold}, nil
			}
		}
	}
	processMu.Unlock()

	scope := cfg.deviceScope
	if scope == nil {
		// Never wait for devices under the host namespace guard. A
		// busy scope retries after the guard is dropped.
		var err error
		scope, err = tryScope(cfg.dir, guardLock)
		if err != nil || scope == nil {
			return nil, err
		}
		defer scope.release()
	}
	myHost := shortHostname()
	myPID := os.Getpid()

	for {
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("cudalock: %w", err)
		}
		if err := g.check(); err != nil {
			return nil, err
		}
		if cfg.noReclaim {
			// An unlocked .lease means a Go owner died. Never create
			// that evidence next to a live legacy owner's directory.
			if _, err := os.Lstat(cfg.dir); err == nil {
				return nil, nil
			} else if !errors.Is(err, os.ErrNotExist) {
				return nil, fmt.Errorf("cudalock: inspect lock: %w", err)
			}
			if err := ctx.Err(); err != nil {
				return nil, fmt.Errorf("cudalock: %w", err)
			}
			leaseFile, leaseErr := acquireLeaseFile(cfg.dir)
			if leaseErr != nil {
				if guardBusy(leaseErr) {
					return nil, nil
				}
				return nil, fmt.Errorf("cudalock: acquire lease: %w", leaseErr)
			}
			if mkdirErr := os.Mkdir(cfg.dir, 0755); mkdirErr == nil {
				owner := Owner{PID: myPID, Host: myHost, Label: cfg.label, Epoch: time.Now().Unix(), At: time.Now()}
				f, err := os.OpenFile(filepath.Join(cfg.dir, "owner"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
				if err != nil {
					_ = closeLeaseFile(leaseFile)
					return nil, fmt.Errorf("cudalock: owner publication failed, directory retained: %w", err)
				}
				_, writeErr := f.WriteString(owner.String())
				syncErr := f.Sync()
				closeErr := f.Close()
				if err := errors.Join(writeErr, syncErr, closeErr); err != nil {
					_ = closeLeaseFile(leaseFile)
					return nil, fmt.Errorf("cudalock: owner publication failed, directory retained: %w", err)
				}
				processMu.Lock()
				hold := &dirHold{
					count: 1, holderPID: myPID, owner: owner,
					namespace: &g.namespace, ownerData: owner.String(),
					leaseFile: leaseFile, scope: scope.retain(),
				}
				processHolds[cleanDir] = hold
				processMu.Unlock()
				return &Handle{dir: cfg.dir, owner: owner, hold: hold}, nil
			} else {
				_ = closeLeaseFile(leaseFile)
				if !errors.Is(mkdirErr, os.ErrExist) {
					return nil, fmt.Errorf("cudalock: create lock directory: %w", mkdirErr)
				}
			}
		} else {
			if _, err := os.Lstat(cfg.dir); errors.Is(err, os.ErrNotExist) {
				// Attempt atomic acquisition via staging directory rename
				staging, stagingErr := os.MkdirTemp(parent, ".gpu-lock-acquire.*")
				if stagingErr == nil {
					owner := Owner{
						PID:   myPID,
						Host:  myHost,
						Label: cfg.label,
						Epoch: time.Now().Unix(),
						At:    time.Now(),
					}
					ownerFile := filepath.Join(staging, "owner")
					if writeErr := os.WriteFile(ownerFile, []byte(owner.String()), 0644); writeErr == nil {
						if err := g.check(); err != nil {
							_ = os.RemoveAll(staging)
							return nil, err
						}
						if err := ctx.Err(); err != nil {
							_ = os.RemoveAll(staging)
							return nil, fmt.Errorf("cudalock: %w", err)
						}
						leaseFile, leaseErr := acquireLeaseFile(cfg.dir)
						if leaseErr != nil {
							_ = os.RemoveAll(staging)
							if guardBusy(leaseErr) {
								return nil, nil
							}
							return nil, fmt.Errorf("cudalock: acquire lease: %w", leaseErr)
						}
						if renameErr := os.Rename(staging, cfg.dir); renameErr == nil {
							// Successfully acquired directory mutex
							processMu.Lock()
							hold := &dirHold{
								count:     1,
								holderPID: myPID,
								inherited: false,
								owner:     owner,
								namespace: &g.namespace,
								ownerData: owner.String(),
								leaseFile: leaseFile,
								scope:     scope.retain(),
							}
							processHolds[cleanDir] = hold
							processMu.Unlock()

							return &Handle{
								dir:   cfg.dir,
								owner: owner,
								hold:  hold,
							}, nil
						}
						_ = closeLeaseFile(leaseFile)
					}
					_ = os.RemoveAll(staging)
				}
			} else if err != nil {
				return nil, fmt.Errorf("cudalock: inspect lock: %w", err)
			}

			// Mutex directory already exists: check owner record
			ownerFile := filepath.Join(cfg.dir, "owner")
			data, readErr := os.ReadFile(ownerFile)
			var existingOwner Owner
			var parseErr error
			if readErr == nil {
				existingOwner, parseErr = ParseOwner(data)
				if parseErr == nil {
					// Safety check 1: Foreign host locks are NEVER reclaimed.
					if existingOwner.Host != "" && existingOwner.Host != myHost {
						return nil, nil
					}
				}
			}

			// Hybrid <dir>.lease flock(2) liveness check:
			//   - EWOULDBLOCK (leaseHeld) => live Go holder (even across PID namespaces).
			//   - LOCK_EX acquired (leaseDead) => previous Go holder SIGKILL'd => reclaim
			//     immediately with zero 15s grace wait, immune to PID reuse.
			//   - ENOENT (leaseAbsent) => legacy gpu-lock.sh fallback below.
			switch probeLeaseFile(cfg.dir) {
			case leaseHeld:
				return nil, nil
			case leaseDead:
				var expectedData []byte
				if readErr == nil {
					expectedData = data
				}
				reclaimed, reclaimErr := reclaimChecked(cfg.dir, expectedData, g.check)
				if reclaimErr != nil {
					return nil, reclaimErr
				}
				if reclaimed {
					_ = os.Remove(leasePath(cfg.dir))
					continue
				}
				return nil, nil
			}

			if readErr == nil {
				if parseErr == nil {
					// Safety check 2: Process liveness check (legacy gpu-lock.sh fallback).
					// If the process or its recorded process group is alive,
					// never reclaim regardless of age!
					if holderAlive(existingOwner) {
						return nil, nil
					}

					// Safety check 3: Process and group are confirmed dead on our host.
					// Reclaim the abandoned lock directory atomically.
					reclaimed, reclaimErr := reclaimChecked(cfg.dir, data, g.check)
					if reclaimErr != nil {
						return nil, reclaimErr
					}
					if reclaimed {
						continue
					}
				} else {
					// Owner file exists but is empty or unparsable.
					// Treat an empty or unparsable owner file like a missing one:
					// reclaim it once it has been older than the grace period,
					// measured from the owner file's mtime.
					if fi, statErr := os.Stat(ownerFile); statErr == nil {
						if time.Since(fi.ModTime()) > emptyOwnerGrace {
							reclaimed, reclaimErr := reclaimChecked(cfg.dir, data, g.check)
							if reclaimErr != nil {
								return nil, reclaimErr
							}
							if reclaimed {
								continue
							}
						}
					}
				}
			} else if errors.Is(readErr, os.ErrNotExist) {
				// Lock directory exists but has no owner file.
				// Could be left by a crashed older creator.
				if fi, statErr := os.Stat(cfg.dir); statErr == nil {
					if time.Since(fi.ModTime()) > emptyOwnerGrace {
						// Directory abandoned for > grace period with no owner file: reclaim.
						reclaimed, reclaimErr := reclaimChecked(cfg.dir, nil, g.check)
						if reclaimErr != nil {
							return nil, reclaimErr
						}
						if reclaimed {
							continue
						}
					}
				}
			}

		}

		return nil, nil
	}
}

// cancelAdmission runs with the namespace guard held, before h escapes Acquire.
// A root reference is cleanup custody until the final context check admits it.
func cancelAdmission(h *Handle, g *namespaceGuard, cause error, removeDir func(string) error) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	processMu.Lock()
	defer processMu.Unlock()
	primary := fmt.Errorf("cudalock: %w", cause)
	hold := processHolds[h.dir]
	if hold == nil || hold != h.hold || hold.count <= 0 {
		return &acquireCleanupError{err: errors.Join(primary, errors.New("cudalock: canceled admission ownership changed")), handle: h, ops: acquireGuardOps{guardUnlock, (*os.File).Close}}
	}
	if hold.retired == "" && (hold.count > 1 || hold.inherited) {
		hold.count--
		if hold.count == 0 {
			delete(processHolds, h.dir)
		}
		h.released = true
		return primary
	}
	// A final nested reference may carry authority exported by its parent.
	// A new root admission has never exported any authority of its own.
	clearAuthority := h.isNested && !hold.cleanupOnly
	hold.cleanupOnly = true
	if err := h.releaseRoot(g, hold, removeDir); err != nil {
		return &acquireCleanupError{err: errors.Join(primary, err), handle: h, ops: acquireGuardOps{guardUnlock, (*os.File).Close}, clearAuthority: clearAuthority}
	}
	if clearAuthority {
		restoreAdmissionAuthority(h)
	}
	return primary
}

// acquireCleanupError owns only the reference created by one failed admission.
// It never calls Release: that method may wait indefinitely on the old guard.
type acquireCleanupError struct {
	mu             sync.Mutex
	err            error
	handle         *Handle
	ops            acquireGuardOps
	done           bool
	clearAuthority bool
}

func (e *acquireCleanupError) Error() string { return e.err.Error() }
func (e *acquireCleanupError) Unwrap() error { return e.err }

func (e *acquireCleanupError) Close() (retErr error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.done {
		return nil
	}
	h := e.handle
	g, err := openNamespace(h.dir)
	if err != nil {
		return err
	}
	// Every fresh descriptor gets exactly one Close, including refusal paths.
	defer func() {
		retErr = errors.Join(retErr, e.ops.close(g.file))
		if retErr == nil {
			e.done = true
		}
	}()
	if !g.matches(h.hold.namespace) {
		return errors.New("cudalock: admission cleanup guard identity changed")
	}
	if err := g.tryLock(); err != nil {
		return err
	}
	defer func() { retErr = errors.Join(retErr, e.ops.unlock(g.file)) }()
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.released {
		return nil
	}
	defer h.releaseNestedScope()
	processMu.Lock()
	defer processMu.Unlock()
	hold := processHolds[h.dir]
	if hold == nil || hold != h.hold || hold.count <= 0 {
		return errors.New("cudalock: admission cleanup ownership changed")
	}
	if hold.retired == "" && (hold.count > 1 || hold.inherited) {
		// Preserve every other live reference and an inherited publication.
		hold.count--
		if hold.count == 0 {
			delete(processHolds, h.dir)
		}
		h.released = true
		return nil
	}
	e.clearAuthority = e.clearAuthority || (h.isNested && !hold.cleanupOnly)
	hold.cleanupOnly = true
	if err := h.releaseRoot(g, hold, os.Remove); err != nil {
		return err
	}
	if e.clearAuthority {
		restoreAdmissionAuthority(h)
		// Consume this obligation even if the current environment differs.
		// A later guard-only retry must not clear a successor's authority.
		e.clearAuthority = false
	}
	return nil
}

func restoreAdmissionAuthority(h *Handle) {
	if h.released && isDefaultDir(h.dir) && os.Getenv("GPU_LOCK_HELD") == strconv.Itoa(h.owner.PID) {
		if h.hold.priorHeld != "" {
			_ = os.Setenv("GPU_LOCK_HELD", h.hold.priorHeld)
		} else {
			_ = os.Unsetenv("GPU_LOCK_HELD")
		}
	}
}

func isDefaultDir(dir string) bool {
	if canonicalLockDir(defaultDir(os.Getenv)) == dir {
		return true
	}
	for _, d := range defaultDirs(os.Getenv) {
		if canonicalLockDir(d) == dir {
			return true
		}
	}
	return false
}

func canonicalLockDir(dir string) string {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return ""
	}
	parent, err := filepath.EvalSymlinks(filepath.Dir(abs))
	if err != nil {
		return ""
	}
	return filepath.Join(parent, filepath.Base(abs))
}

// reclaim atomically moves staleDir aside, verifies that its owner file still
// matches expectedData, and removes it. The caller must hold the permanent
// namespace guard from its original owner inspection through root publication.
// If an uncoordinated client changed the owner or another reclaimer
// intervened, the displaced directory is moved back intact.
func reclaim(dir string, expectedData []byte) (bool, error) {
	return reclaimChecked(dir, expectedData, nil)
}

func reclaimChecked(dir string, expectedData []byte, check func() error) (bool, error) {
	if reclaimHook != nil {
		reclaimHook()
	}
	parent := filepath.Dir(dir)
	aside, err := os.MkdirTemp(parent, ".gpu-lock-stale.*")
	if err != nil {
		return false, nil
	}
	_ = os.Remove(aside)

	if check != nil {
		if err := check(); err != nil {
			return false, err
		}
	}

	// Atomically move dir aside
	if err := os.Rename(dir, aside); err != nil {
		return false, nil
	}

	ownerFile := filepath.Join(aside, "owner")
	newData, readErr := os.ReadFile(ownerFile)

	matches := false
	if expectedData == nil {
		if errors.Is(readErr, os.ErrNotExist) {
			matches = true
		}
	} else {
		if readErr == nil && bytes.Equal(newData, expectedData) {
			matches = true
		}
	}

	if matches {
		_ = os.RemoveAll(aside)
		return true, nil
	}

	// Not the lock we diagnosed: a concurrent reclaimer or new holder won.
	// Put it back exactly as we found it.
	if restoreHook != nil {
		restoreHook(aside)
	}
	if err := os.Rename(aside, dir); err != nil {
		return false, fmt.Errorf("cudalock: could not restore live lock displaced during reclaim: %s: %w", aside, err)
	}
	return false, nil
}

// WithLock runs fn while holding exclusive GPU access.
func WithLock(ctx context.Context, fn func() error, opts ...Option) error {
	handle, err := Acquire(ctx, opts...)
	if err != nil {
		return err
	}
	defer handle.Release()
	return fn()
}

// ownerHeldBy reports whether dir is a lock directory whose owner file names
// pid and belongs to the current host.
func ownerHeldBy(dir string, pid int) (Owner, string, error) {
	data, err := readHeldOwner(filepath.Join(dir, "owner"))
	if err != nil {
		return Owner{}, "", fmt.Errorf("reading owner in %s: %w", dir, err)
	}
	owner, err := ParseOwner(data)
	if err != nil {
		return Owner{}, "", fmt.Errorf("parsing owner in %s: %w", dir, err)
	}
	if owner.PID != pid {
		return Owner{}, "", fmt.Errorf("owner record in %s names pid %d, want %d", dir, owner.PID, pid)
	}
	if owner.Host != "" && owner.Host != shortHostname() {
		return Owner{}, "", fmt.Errorf("owner host %q differs from current host %q", owner.Host, shortHostname())
	}
	return owner, string(data), nil
}

// runEnv returns base with any existing GPU_LOCK_HELD (and, when setDir is
// true, GPU_LOCKDIR) entries removed, then appends the new values.
func runEnv(base []string, pid int, dir string, setDir bool) []string {
	env := make([]string, 0, len(base)+2)
	for _, kv := range base {
		if strings.HasPrefix(kv, "GPU_LOCK_HELD=") {
			continue
		}
		if setDir && strings.HasPrefix(kv, "GPU_LOCKDIR=") {
			continue
		}
		env = append(env, kv)
	}
	env = append(env, fmt.Sprintf("GPU_LOCK_HELD=%d", pid))
	if setDir {
		env = append(env, fmt.Sprintf("GPU_LOCKDIR=%s", dir))
	}
	return env
}

// Run executes command args under the GPU lock, exporting GPU_LOCK_HELD.
func Run(ctx context.Context, args []string, opts ...Option) (exitCode int, runErr error) {
	if len(args) == 0 {
		return 2, errors.New("cudalock: no command given")
	}

	handle, err := Acquire(ctx, opts...)
	if err != nil {
		return 1, err
	}
	defer func() {
		if rerr := handle.Release(); rerr != nil {
			runErr = errors.Join(runErr, rerr)
			if exitCode == 0 {
				exitCode = 1
			}
		}
	}()

	cmd := exec.CommandContext(ctx, args[0], args[1:]...)
	configureRunCmd(cmd)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.Env = runEnv(os.Environ(), handle.Owner().PID, handle.dir, !isDefaultDir(handle.dir))

	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return 1, ctx.Err()
		}
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			return exitErr.ExitCode(), nil
		}
		return 1, err
	}
	return 0, nil
}
