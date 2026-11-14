package bpfprobe

import (
	"errors"
	"fmt"
	"sync"
	"syscall"
)

// SystemConfig requests system-wide attachment on explicit CPUs. Hotplug is
// not followed. MaxAttachments bounds perf descriptors, including additions.
type SystemConfig struct {
	// Lifecycle attaches owned sched_process_exec/exit tracepoints. Records
	// contain only tracked task identities; CUDA remains global unless selected.
	// Last-group exit atomically clears its admission cookie, making
	// ProcessAllowed false even when the final record is dropped.
	Lifecycle bool
	// Lifecycle tags must be distinct, nonzero and disjoint from Add tags.
	LifecycleExecTag, LifecycleExitTag uint64
	// SelectedProcesses restricts capture in BPF to pidfd-authorized TGID
	// leaders before any argument or user-memory observation. It requires task
	// storage helpers for KPROBE programs (upstream Linux 5.13 or later).
	// Kernel refusals remain errors even on newer versions.
	SelectedProcesses bool
	// MaxProcesses bounds admitted pidfd handles; tracking zero uses 4096.
	MaxProcesses   int
	CPUs           []int
	Capacity       int
	MaxAttachments int
}

// SystemGroup owns one ring and shared bounded correlation maps. Its zero
// value is not usable. All attachments acquire the kernel TGID leader
// generation; kernel BTF must describe group_leader as a task_struct pointer.
// Each attachment change is a coverage boundary: target
// tasks are not stopped during Add or Remove. Read requires one consumer.
type SystemGroup struct {
	*Probe
	mu               sync.Mutex
	config           SystemConfig
	backend          systemBackend
	images           map[string][]systemAttachment
	lifecycle        []systemAttachment
	pairs            map[string][]uint64
	usedPairs        map[uint64]bool
	processes        map[int]uint64
	epoch            uint64
	count            int
	disabled, closed bool
	closeErr         error
}

type systemAttachment interface {
	Disable() error
	Close() error
}
type systemBackend interface {
	attach(Config, int) (systemAttachment, error)
	attachLifecycle(uint64, bool, int) (systemAttachment, error)
	close() error
	forgetTask(uint64, uint64, uint64) (int, error)
	allowProcess(int, uint64) error
	removeProcess(int, uint64) error
	processCookie(int) (uint64, error)
}

func validateSystemConfig(c SystemConfig) (SystemConfig, error) {
	if len(c.CPUs) == 0 || len(c.CPUs) > 4096 {
		return c, errors.New("bpf probe: explicit CPU set outside 1..4096")
	}
	seen := make(map[int]bool)
	for _, cpu := range c.CPUs {
		if cpu < 0 || cpu > 1<<20 || seen[cpu] {
			return c, errors.New("bpf probe: invalid or duplicate CPU")
		}
		seen[cpu] = true
	}
	c.CPUs = append([]int(nil), c.CPUs...)
	if c.Capacity == 0 {
		c.Capacity = 1 << 20
	}
	if c.Capacity < 4096 || c.Capacity > 64<<20 || c.Capacity&(c.Capacity-1) != 0 {
		return c, errors.New("bpf probe: invalid system ring capacity")
	}
	if c.MaxAttachments < 1 || c.MaxAttachments > 65536 {
		return c, errors.New("bpf probe: maximum attachments outside 1..65536")
	}
	if c.SelectedProcesses || c.Lifecycle {
		if c.MaxProcesses == 0 {
			c.MaxProcesses = 4096
		}
		if c.MaxProcesses < 1 || c.MaxProcesses > 4096 {
			return c, errors.New("bpf probe: maximum processes outside 1..4096")
		}
	} else if c.MaxProcesses != 0 {
		return c, errors.New("bpf probe: process limit requires tracking")
	}
	if c.Lifecycle {
		if c.LifecycleExecTag == 0 || c.LifecycleExitTag == 0 || c.LifecycleExecTag == c.LifecycleExitTag {
			return c, errors.New("bpf probe: distinct nonzero lifecycle tags required")
		}
		if len(c.CPUs) > c.MaxAttachments/2 {
			return c, errors.New("bpf probe: lifecycle attachment budget exceeded")
		}
	} else if c.LifecycleExecTag != 0 || c.LifecycleExitTag != 0 {
		return c, errors.New("bpf probe: lifecycle tags require lifecycle capture")
	}
	return c, nil
}

// AttachSystemGroup creates an empty owner on Linux amd64 or arm64. Kernel
// privileges and readable BTF are required. Unlike Attach, Add requires PID=0
// and opens perf events with pid=-1 on each explicitly configured CPU.
//
// The kernel runs every such event's program on each hit, whatever CPU the
// event was opened for, so each program first compares
// bpf_get_smp_processor_id with its own CPU and returns on a mismatch. Each
// hit is then recorded once, by the event for the CPU it ran on. Upstream
// Linux 6.6 and later could instead attach one uprobe_multi link per image;
// the per-CPU form is kept because it works on older kernels.
func AttachSystemGroup(config SystemConfig) (*SystemGroup, error) {
	return attachSystemGroup(config, newSystemBackend)
}

func attachSystemGroup(config SystemConfig, create func(SystemConfig) (*Probe, systemBackend, error)) (*SystemGroup, error) {
	c, err := validateSystemConfig(config)
	if err != nil {
		return nil, err
	}
	p, b, err := create(c)
	if err != nil {
		return nil, err
	}
	g := &SystemGroup{Probe: p, config: c, backend: b, images: make(map[string][]systemAttachment), pairs: make(map[string][]uint64), usedPairs: make(map[uint64]bool), processes: make(map[int]uint64)}
	if err := g.installLifecycle(); err != nil {
		return nil, errors.Join(err, g.Close())
	}
	return g, nil
}

// Add attaches configs on all owner CPUs under a unique image id. Failure
// closes every descriptor created by this call. Entry/return memory pairs
// must be added together with identical read configuration and unique nonzero
// CorrelationTags. Tags cannot be reused during the owner lifetime, including
// after failed additions; the historical set is bounded by MaxAttachments.
// Path names the mapped inode, for example /proc/PID/map_files.
// PID, TGID, inheritance and user stacks are refused in system mode.
func (g *SystemGroup) Add(id string, configs []Config) error {
	if g == nil {
		return errors.New("bpf probe: nil system group")
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed || g.disabled || g.backend == nil || len(g.config.CPUs) == 0 {
		return errors.New("bpf probe: system group inactive")
	}
	if id == "" || len(configs) == 0 {
		return errors.New("bpf probe: empty image or probe set")
	}
	if _, ok := g.images[id]; ok {
		return errors.New("bpf probe: duplicate image")
	}
	if len(configs) > (g.config.MaxAttachments-g.count)/len(g.config.CPUs) {
		return errors.New("bpf probe: attachment limit exceeded")
	}
	type pair struct {
		entry, ret int
		read       Config
	}
	pairs := make(map[uint64]*pair)
	validated := make([]Config, len(configs))
	for i, c := range configs {
		if g.config.Lifecycle && (c.Tag == g.config.LifecycleExecTag || c.Tag == g.config.LifecycleExitTag) {
			return errors.New("bpf probe: reserved lifecycle tag")
		}

		if c.PID != 0 || c.TGID != 0 || c.InheritThreads || c.UserStack {
			return errors.New("bpf probe: system config must omit task filters, inheritance and stacks")
		}
		if c.Capacity != 0 && c.Capacity != g.config.Capacity {
			return errors.New("bpf probe: inconsistent system ring capacity")
		}
		c.PID = 1
		c.Capacity = g.config.Capacity
		v, err := validateConfig(c)
		if err != nil {
			return err
		}
		v.PID = 0
		validated[i] = v
		if usesOutputMaps(v) {
			p := pairs[v.CorrelationTag]
			if p == nil {
				p = &pair{read: v}
				pairs[v.CorrelationTag] = p
			}
			if !sameRead(p.read, v) {
				return errors.New("bpf probe: conflicting correlation read")
			}
			if v.Return {
				p.ret++
			} else {
				p.entry++
			}
		}
	}
	for tag, p := range pairs {
		if p.entry != 1 || p.ret != 1 {
			return errors.New("bpf probe: incomplete or duplicate correlation pair")
		}
		if g.usedPairs[tag] {
			return errors.New("bpf probe: correlation tag previously attached")
		}

	}
	if len(pairs) > g.config.MaxAttachments-len(g.usedPairs) {
		return errors.New("bpf probe: correlation lifetime limit exceeded")
	}
	// Even a failed addition can emit a partial prefix before rollback.
	g.epoch++
	for tag := range pairs {
		g.usedPairs[tag] = true
	}
	var added []systemAttachment
	for _, c := range validated {
		for _, cpu := range g.config.CPUs {
			a, err := g.backend.attach(c, cpu)
			if err != nil {
				errs := []error{fmt.Errorf("bpf probe: add image %q CPU %d: %w", id, cpu, err)}
				for _, a := range added {
					errs = append(errs, a.Close())
				}
				return errors.Join(errs...)
			}
			added = append(added, a)
		}
	}
	g.images[id] = added
	for tag := range pairs {
		g.pairs[id] = append(g.pairs[id], tag)
	}
	g.count += len(added)
	return nil
}
func sameRead(a, b Config) bool {
	if argumentMask(a) != argumentMask(b) || a.Path != b.Path || a.Offset != b.Offset || a.OutputPointer != b.OutputPointer || a.OutputArgument != b.OutputArgument {
		return false
	}
	if a.MemoryRead == nil || b.MemoryRead == nil {
		return a.MemoryRead == nil && b.MemoryRead == nil
	}
	return *a.MemoryRead == *b.MemoryRead
}

// Remove closes only id's attachments. Queued events and bounded correlation
// state may remain. Invalidate pending accounting at the new epoch.
func (g *SystemGroup) Remove(id string) error {
	if g == nil {
		return errors.New("bpf probe: nil system group")
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed {
		return errors.New("bpf probe: system group closed")
	}
	a, ok := g.images[id]
	if !ok {
		return errors.New("bpf probe: unknown image")
	}
	var errs []error
	for _, p := range a {
		errs = append(errs, p.Close())
	}
	delete(g.images, id)
	delete(g.pairs, id)
	g.count -= len(a)
	g.epoch++
	return errors.Join(errs...)
}

// Epoch reports attachment changes and attempts, not a device clock.
func (g *SystemGroup) Epoch() uint64 {
	if g == nil {
		return 0
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.epoch
}

// AttachmentCount reports owned perf descriptors.
func (g *SystemGroup) AttachmentCount() int {
	if g == nil {
		return 0
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.count
}

// Disable stops capture and refuses additions. The ring remains readable and
// counts remain available until Close, permitting a bounded final drain.
func (g *SystemGroup) Disable() error {
	if g == nil {
		return nil
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed {
		return errors.New("bpf probe: system group closed")
	}
	g.disabled = true
	var errs []error
	for _, p := range g.lifecycle {
		errs = append(errs, p.Disable())
	}
	for _, a := range g.images {
		for _, p := range a {
			errs = append(errs, p.Disable())
		}
	}
	return errors.Join(errs...)
}

// Close stops attachments before freeing shared maps and ring. It is idempotent.
func (g *SystemGroup) Close() error {
	if g == nil {
		return nil
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed {
		return g.closeErr
	}
	g.closed = true
	var errs []error
	for _, p := range g.lifecycle {
		errs = append(errs, p.Close())
	}
	g.lifecycle = nil
	for _, a := range g.images {
		for _, p := range a {
			errs = append(errs, p.Close())
		}
	}
	if g.backend != nil {
		errs = append(errs, g.backend.close())
	}
	g.images = nil
	g.processes = nil
	g.pairs = nil
	g.count = 0
	g.epoch++
	g.closeErr = errors.Join(errs...)
	return g.closeErr
}

// ForgetTask removes bounded pending entry/return state for an exact observed
// task identity. The caller must establish that this task generation has
// exited or been exec-replaced; calling it for a live task loses correlation.
// It does not remove events already queued in the ring or infer PID identity.
func (g *SystemGroup) ForgetTask(pidtgid, generation, exec uint64) (int, error) {
	if g == nil {
		return 0, errors.New("bpf probe: nil system group")
	}
	if pidtgid == 0 || generation == 0 {
		return 0, errors.New("bpf probe: complete task identity required")
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed || g.backend == nil {
		return 0, errors.New("bpf probe: system group inactive")
	}
	return g.backend.forgetTask(pidtgid, generation, exec)
}

// AllowProcess admits the TGID leader referenced by pidfd with a nonzero
// cookie. Pass a process pidfd, not a thread pidfd. The caller retains its
// descriptor, which must remain stable during this call. The group owns a
// duplicate until RemoveProcess or Close, so
// caller descriptor reuse cannot retarget revocation. No child process is
// admitted implicitly. An unsupported kernel returns an error, never a
// numeric-PID fallback. A duplicate task entry is refused.
func (g *SystemGroup) AllowProcess(pidfd int, cookie uint64) error {
	if g == nil {
		return errors.New("bpf probe: nil system group")
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed || g.disabled || g.backend == nil || !(g.config.SelectedProcesses || g.config.Lifecycle) {
		return errors.New("bpf probe: tracked group required")
	}
	if pidfd < 0 || uint64(pidfd) > 1<<31-1 || cookie == 0 {
		return errors.New("bpf probe: invalid process authorization")
	}
	if _, ok := g.processes[pidfd]; ok {
		return errors.New("bpf probe: pidfd handle already admitted")
	}
	if len(g.processes) >= g.config.MaxProcesses {
		return errors.New("bpf probe: process limit exceeded")
	}
	g.epoch++
	if err := g.backend.allowProcess(pidfd, cookie); err != nil {
		return err
	}
	if g.processes == nil {
		g.processes = make(map[int]uint64)
	}
	g.processes[pidfd] = cookie
	return nil
}

// RemoveProcess revokes only the admission owned under the original caller
// pidfd handle. It uses the group's duplicate, so a reused caller fd number
// cannot select a different task. If task storage has a different cookie,
// only this admission and its duplicate are released; replacement storage is
// preserved. Lookup failure retains ownership and returns an error.
// Existing queued records remain readable;
// callers must retain this coverage boundary in their accounting.
func (g *SystemGroup) RemoveProcess(pidfd int) error {
	if g == nil {
		return errors.New("bpf probe: nil system group")
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed || g.backend == nil || !(g.config.SelectedProcesses || g.config.Lifecycle) {
		return errors.New("bpf probe: tracked group required")
	}
	expected, ok := g.processes[pidfd]
	if !ok {
		return errors.New("bpf probe: unknown pidfd handle")
	}
	g.epoch++
	if err := g.backend.removeProcess(pidfd, expected); err != nil {
		return err
	}
	delete(g.processes, pidfd)
	return nil
}

// ProcessAllowed checks the original admitted handle against its private
// duplicate and expected cookie. It does not read process memory, reopen a
// PID or admit a replacement leader. Missing task storage, including a leader
// replaced by nonleader exec, returns false. Unknown handles and lookup
// failures return errors. Caller descriptor reuse cannot retarget the query.
// The check remains valid after Disable until Close. It is a snapshot;
// admission may change after this method returns.
func (g *SystemGroup) ProcessAllowed(pidfd int) (bool, error) {
	if g == nil {
		return false, errors.New("bpf probe: nil system group")
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed || g.backend == nil || !(g.config.SelectedProcesses || g.config.Lifecycle) {
		return false, errors.New("bpf probe: tracked group required")
	}
	if g.config.MaxProcesses < 1 || g.config.MaxProcesses > 4096 || len(g.processes) > g.config.MaxProcesses {
		return false, errors.New("bpf probe: process budget invalid")
	}
	expected, ok := g.processes[pidfd]
	if !ok || expected == 0 {
		return false, errors.New("bpf probe: unknown pidfd handle")
	}
	cookie, err := g.backend.processCookie(pidfd)
	if errors.Is(err, syscall.ENOENT) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return cookie != 0 && cookie == expected, nil
}

func (g *SystemGroup) installLifecycle() error {
	if !g.config.Lifecycle {
		return nil
	}
	for _, event := range []struct {
		tag  uint64
		exit bool
	}{{g.config.LifecycleExecTag, false}, {g.config.LifecycleExitTag, true}} {
		for _, cpu := range g.config.CPUs {
			p, err := g.backend.attachLifecycle(event.tag, event.exit, cpu)
			if err != nil {
				return fmt.Errorf("bpf probe: lifecycle CPU %d: %w", cpu, err)
			}
			g.lifecycle = append(g.lifecycle, p)
			g.count++
		}
	}
	g.epoch++
	return nil
}

func systemProbeConfig(c Config, p *Probe, scope SystemConfig, selectionFD int) Config {
	c.generationOffset = p.TaskStartOffset
	c.ProcessGeneration = true
	c.processLeaderOffset = p.TaskGroupLeaderOffset
	c.execOffset = p.TaskExecOffset
	c.execSize = p.TaskExecSize
	c.selectedProcesses = scope.SelectedProcesses
	c.selectionFD = selectionFD
	return c
}
