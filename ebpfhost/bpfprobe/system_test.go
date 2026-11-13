package bpfprobe

import (
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"sort"
	"syscall"
	"testing"
)

type fakeSystemAttachment struct{ closed, disabled int }

func (a *fakeSystemAttachment) Close() error   { a.closed++; return nil }
func (a *fakeSystemAttachment) Disable() error { a.disabled++; return nil }

type fakeSystemBackend struct {
	removeCookie uint64
	removeErr    error
	queryCookie  uint64
	queryErr     error
	queryHandle  int
	attachments  []*fakeSystemAttachment
	cpus         []int
	failAt       int
	closed       int
}

func (b *fakeSystemBackend) attach(c Config, cpu int) (systemAttachment, error) {
	if c.PID != 0 {
		panic("system config passed a task PID")
	}
	if b.failAt > 0 && len(b.attachments)+1 == b.failAt {
		return nil, errors.New("injected attach failure")
	}
	a := &fakeSystemAttachment{}
	b.attachments = append(b.attachments, a)
	b.cpus = append(b.cpus, cpu)
	return a, nil
}
func (b *fakeSystemBackend) attachLifecycle(tag uint64, exit bool, cpu int) (systemAttachment, error) {
	return b.attach(Config{Tag: tag}, cpu)
}
func (b *fakeSystemBackend) close() error { b.closed++; return nil }
func (b *fakeSystemBackend) allowProcess(_ int, cookie uint64) error {
	b.queryCookie = cookie
	return nil
}
func (b *fakeSystemBackend) removeProcess(_ int, cookie uint64) error {
	b.removeCookie = cookie
	return b.removeErr
}
func (b *fakeSystemBackend) forgetTask(uint64, uint64, uint64) (int, error) { return 2, nil }
func (b *fakeSystemBackend) processCookie(pidfd int) (uint64, error) {
	b.queryHandle = pidfd
	return b.queryCookie, b.queryErr
}
func fakeSystem(t *testing.T, max int) (*SystemGroup, *fakeSystemBackend, string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "image.so")
	if err := os.WriteFile(path, []byte{1, 2, 3}, 0600); err != nil {
		t.Fatal(err)
	}
	b := &fakeSystemBackend{}
	c, err := validateSystemConfig(SystemConfig{CPUs: []int{1, 3}, MaxAttachments: max})
	if err != nil {
		t.Fatal(err)
	}
	return &SystemGroup{Probe: &Probe{}, config: c, backend: b, images: make(map[string][]systemAttachment), pairs: make(map[string][]uint64), usedPairs: make(map[uint64]bool)}, b, path
}
func TestSystemOwnership(t *testing.T) {
	g, b, path := fakeSystem(t, 8)
	pair := []Config{{Path: path, OutputPointer: true, CorrelationTag: 1}, {Path: path, OutputPointer: true, CorrelationTag: 1, Return: true}}
	if err := g.Add("one", pair); err != nil {
		t.Fatal(err)
	}
	if g.AttachmentCount() != 4 || g.Epoch() != 1 {
		t.Fatal("wrong initial ownership")
	}
	if got := b.cpus; len(got) != 4 || got[0] != 1 || got[1] != 3 || got[2] != 1 || got[3] != 3 {
		t.Fatal(got)
	}
	if err := g.Add("two", pair); err == nil {
		t.Fatal("accepted shared correlation tag")
	}
	if err := g.Remove("foreign"); err == nil {
		t.Fatal("removed foreign image")
	}
	if err := g.Remove("one"); err != nil {
		t.Fatal(err)
	}
	for _, a := range b.attachments {
		if a.closed != 1 {
			t.Fatal("not closed exactly once")
		}
	}
	if err := g.Add("one", pair); err == nil {
		t.Fatal("reused stale correlation tag")
	}
	if g.Epoch() != 2 || g.AttachmentCount() != 0 {
		t.Fatal("invalid removal counters")
	}
	if n, err := g.ForgetTask(1<<32|2, 123, 7); err != nil || n != 2 {
		t.Fatal(n, err)
	}
	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
	if b.closed != 1 {
		t.Fatal("shared owner closed twice")
	}
}
func TestSystemRollback(t *testing.T) {
	g, b, path := fakeSystem(t, 4)
	b.failAt = 2
	if err := g.Add("one", []Config{{Path: path}}); err == nil {
		t.Fatal("accepted failed addition")
	}
	if len(b.attachments) != 1 || b.attachments[0].closed != 1 || g.AttachmentCount() != 0 || g.Epoch() != 1 {
		t.Fatal("failed rollback ownership/epoch")
	}
	b.failAt = 0
	if err := g.Add("one", []Config{{Path: path}}); err != nil {
		t.Fatal(err)
	}
	if err := g.Disable(); err != nil {
		t.Fatal(err)
	}
	if err := g.Add("two", []Config{{Path: path}}); err == nil {
		t.Fatal("added after disable")
	}
	for _, a := range b.attachments[1:] {
		if a.disabled != 1 {
			t.Fatal("not disabled")
		}
	}
	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
}
func TestSystemValidation(t *testing.T) {
	for _, c := range []SystemConfig{{}, {CPUs: []int{-1}, MaxAttachments: 1}, {CPUs: []int{1, 1}, MaxAttachments: 2}, {CPUs: []int{1}, MaxAttachments: 0}, {CPUs: []int{1}, MaxAttachments: 1, Capacity: 8193}} {
		if _, err := validateSystemConfig(c); err == nil {
			t.Fatalf("accepted %+v", c)
		}
	}
	g, _, path := fakeSystem(t, 4)
	for _, c := range []Config{{Path: path, PID: 1}, {Path: path, TGID: 1}, {Path: path, InheritThreads: true}, {Path: path, UserStack: true}, {Path: path, OutputPointer: true, CorrelationTag: 1}, {Path: path, MemoryRead: &MemoryRead{Size: 129}}, {Path: path, MemoryRead: &MemoryRead{Size: 1, Offset: 4097}}, {Path: path, MemoryRead: &MemoryRead{Size: 1, Argument: 11}}, {Path: path, MemoryRead: &MemoryRead{Size: 1, SuccessOnly: true}}} {
		if err := g.Add("invalid", []Config{c}); err == nil {
			t.Fatalf("accepted %+v", c)
		}
	}
	var zero SystemGroup
	if err := zero.Add("one", []Config{{Path: path}}); err == nil {
		t.Fatal("zero group accepted addition")
	}
	if _, err := g.ForgetTask(1, 0, 0); err == nil {
		t.Fatal("accepted incomplete identity")
	}
	if _, err := validateConfig(Config{Path: path, PID: -1}); err == nil {
		t.Fatal("ordinary attach accepted system mode")
	}
}

type fakeTaskMap struct {
	keys    map[string]bool
	deletes []string
}

func (m *fakeTaskMap) NextKey(key, next []byte) error {
	var keys []string
	for k := range m.keys {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		if key == nil || k > string(key) {
			copy(next, k)
			return nil
		}
	}
	return syscall.ENOENT
}
func (m *fakeTaskMap) Delete(key []byte) error {
	if !m.keys[string(key)] {
		return syscall.ENOENT
	}
	delete(m.keys, string(key))
	m.deletes = append(m.deletes, string(key))
	return nil
}
func TestForgetExactTask(t *testing.T) {
	m := &fakeTaskMap{keys: make(map[string]bool)}
	for _, identity := range [][3]uint64{{1, 2, 3}, {1, 2, 4}, {1, 3, 3}, {2, 2, 3}} {
		key := make([]byte, 40)
		for i, x := range identity {
			binary.LittleEndian.PutUint64(key[i*8:], x)
		}
		m.keys[string(key)] = true
	}
	n, err := forgetTaskMap(m, 40, 1, 2, 3)
	if err != nil || n != 1 || len(m.keys) != 3 {
		t.Fatal(n, err, len(m.keys))
	}
}

func TestSystemProcessAdmission(t *testing.T) {
	g, _, _ := fakeSystem(t, 4)
	g.config.SelectedProcesses = true
	g.config.MaxProcesses = 1
	if err := g.AllowProcess(11, 123); err != nil {
		t.Fatal(err)
	}
	if g.Epoch() != 1 || len(g.processes) != 1 {
		t.Fatal("admission boundary missing")
	}
	if err := g.AllowProcess(11, 456); err == nil {
		t.Fatal("duplicate caller handle accepted")
	}
	if err := g.AllowProcess(12, 456); err == nil {
		t.Fatal("process limit ignored")
	}
	if err := g.RemoveProcess(12); err == nil {
		t.Fatal("foreign admission removed")
	}
	if err := g.RemoveProcess(11); err != nil {
		t.Fatal(err)
	}
	if g.Epoch() != 2 || len(g.processes) != 0 {
		t.Fatal("revocation boundary missing")
	}
	if err := g.AllowProcess(12, 0); err == nil {
		t.Fatal("zero cookie accepted")
	}
	if err := g.Disable(); err != nil {
		t.Fatal(err)
	}
	if err := g.AllowProcess(12, 123); err == nil {
		t.Fatal("admission after disable")
	}
	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
	if err := g.RemoveProcess(11); err == nil {
		t.Fatal("revocation on closed owner")
	}
	all, _, _ := fakeSystem(t, 4)
	if err := all.AllowProcess(11, 123); err == nil {
		t.Fatal("all-node owner admitted process")
	}
}

func TestSystemSelectorConfiguration(t *testing.T) {
	config := SystemConfig{CPUs: []int{0}, MaxAttachments: 4, SelectedProcesses: true}
	validated, err := validateSystemConfig(config)
	if err != nil || validated.MaxProcesses != 4096 {
		t.Fatal(validated, err)
	}
	for _, limit := range []int{-1, 4097} {
		config.MaxProcesses = limit
		if _, err := validateSystemConfig(config); err == nil {
			t.Fatal("accepted process bound", limit)
		}
	}
	config.SelectedProcesses = false
	config.MaxProcesses = 1
	if _, err := validateSystemConfig(config); err == nil {
		t.Fatal("accepted process bound without selector")
	}
}

func TestSystemProcessAllowed(t *testing.T) {
	g, b, _ := fakeSystem(t, 4)
	g.config.SelectedProcesses = true
	g.config.MaxProcesses = 1
	if _, err := g.ProcessAllowed(11); err == nil {
		t.Fatal("queried unowned process")
	}
	if err := g.AllowProcess(11, 123); err != nil {
		t.Fatal(err)
	}
	epoch := g.Epoch()
	allowed, err := g.ProcessAllowed(11)
	if err != nil || !allowed || b.queryHandle != 11 {
		t.Fatal(allowed, err, b.queryHandle)
	}
	for _, cookie := range []uint64{0, 124} {
		b.queryCookie = cookie
		allowed, err := g.ProcessAllowed(11)
		if err != nil || allowed {
			t.Fatal("accepted missing/wrong cookie", cookie, allowed, err)
		}
	}
	b.queryCookie = 123
	b.queryErr = syscall.ENOENT
	if allowed, err := g.ProcessAllowed(11); err != nil || allowed {
		t.Fatal("missing new leader was allowed", allowed, err)
	}
	b.queryErr = syscall.EBADF
	if allowed, err := g.ProcessAllowed(11); !errors.Is(err, syscall.EBADF) || allowed {
		t.Fatal("lookup failure became authority", allowed, err)
	}
	b.queryErr = nil
	if g.Epoch() != epoch || len(g.processes) != 1 {
		t.Fatal("query changed admissions")
	}
	g.config.MaxProcesses = 0
	if _, err := g.ProcessAllowed(11); err == nil {
		t.Fatal("queried outside process budget")
	}
	g.config.MaxProcesses = 1
	if err := g.Disable(); err != nil {
		t.Fatal(err)
	}
	if allowed, err := g.ProcessAllowed(11); err != nil || !allowed {
		t.Fatal("query after disable", allowed, err)
	}
	if err := g.RemoveProcess(11); err != nil {
		t.Fatal("cleanup after disable", err)
	}
	if _, err := g.ProcessAllowed(11); err == nil {
		t.Fatal("query after revocation")
	}
	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := g.ProcessAllowed(11); err == nil {
		t.Fatal("queried closed group")
	}
	all, _, _ := fakeSystem(t, 4)
	if _, err := all.ProcessAllowed(11); err == nil {
		t.Fatal("queried unselected group")
	}
}

func TestSystemRemovePreservesExpectedCookie(t *testing.T) {
	g, b, _ := fakeSystem(t, 4)
	g.config.SelectedProcesses = true
	g.config.MaxProcesses = 1
	if err := g.AllowProcess(11, 123); err != nil {
		t.Fatal(err)
	}
	b.queryCookie = 456 // The canonical pidfd now resolves a separately admitted leader.
	b.removeErr = syscall.EPERM
	if err := g.RemoveProcess(11); !errors.Is(err, syscall.EPERM) {
		t.Fatal("lost revocation error", err)
	}
	if b.removeCookie != 123 || g.processes[11] != 123 {
		t.Fatal("failed revocation lost original cookie/ownership", b.removeCookie, g.processes)
	}
	b.removeErr = nil
	if err := g.RemoveProcess(11); err != nil {
		t.Fatal(err)
	}
	if b.removeCookie != 123 || len(g.processes) != 0 {
		t.Fatal("revocation used replacement cookie", b.removeCookie, g.processes)
	}
	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
}

type selectorSystemBackend struct {
	*fakeSystemBackend
	selector *processSelector
}

func (b *selectorSystemBackend) allowProcess(fd int, cookie uint64) error {
	return b.selector.allow(fd, cookie)
}
func (b *selectorSystemBackend) removeProcess(fd int, cookie uint64) error {
	return b.selector.remove(fd, cookie)
}
func (b *selectorSystemBackend) processCookie(fd int) (uint64, error) { return b.selector.cookie(fd) }
func (b *selectorSystemBackend) close() error {
	return errors.Join(b.selector.close(), b.fakeSystemBackend.close())
}

func TestSystemReplacementAdmissionSurvivesOldRemoval(t *testing.T) {
	g, base, _ := fakeSystem(t, 4)
	g.config.SelectedProcesses = true
	g.config.MaxProcesses = 2
	storage := &fakeTaskAuthorization{}
	old := &fakeProcessHandle{fd: 71}
	replacement := &fakeProcessHandle{fd: 72}
	selector := &processSelector{storage: storage, duplicate: func(fd int) (processHandle, error) {
		if fd == 11 {
			return old, nil
		}
		return replacement, nil
	}}
	g.backend = &selectorSystemBackend{fakeSystemBackend: base, selector: selector}
	if err := g.AllowProcess(11, 123); err != nil {
		t.Fatal(err)
	}
	storage.cookie = 0 // Nonleader exec replaces the task; its old storage is gone.
	if err := g.AllowProcess(22, 456); err != nil {
		t.Fatal(err)
	}
	if allowed, err := g.ProcessAllowed(11); err != nil || allowed {
		t.Fatal("old admission remained current", allowed, err)
	}
	if err := g.RemoveProcess(11); err != nil {
		t.Fatal(err)
	}
	if old.closed != 1 || replacement.closed != 0 || storage.deleteCalls != 0 {
		t.Fatal("old removal affected replacement")
	}
	if allowed, err := g.ProcessAllowed(22); err != nil || !allowed {
		t.Fatal("replacement authorization lost", allowed, err)
	}
	if len(g.processes) != 1 || g.processes[22] != 456 {
		t.Fatal("replacement ledger lost", g.processes)
	}
	if err := g.RemoveProcess(22); err != nil {
		t.Fatal(err)
	}
	if replacement.closed != 1 || storage.deleteCalls != 1 || storage.cookie != 0 {
		t.Fatal("replacement did not revoke its own entry")
	}
	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestSystemRemovalLookupFailureRetainsOwnership(t *testing.T) {
	g, base, _ := fakeSystem(t, 4)
	g.config.SelectedProcesses = true
	g.config.MaxProcesses = 1
	storage := &fakeTaskAuthorization{}
	handle := &fakeProcessHandle{fd: 71}
	selector := &processSelector{storage: storage, duplicate: func(int) (processHandle, error) { return handle, nil }}
	g.backend = &selectorSystemBackend{fakeSystemBackend: base, selector: selector}
	if err := g.AllowProcess(11, 123); err != nil {
		t.Fatal(err)
	}
	storage.lookupErr = syscall.EPERM
	if err := g.RemoveProcess(11); !errors.Is(err, syscall.EPERM) {
		t.Fatal("lookup refusal lost", err)
	}
	if g.processes[11] != 123 || len(selector.handles) != 1 || handle.closed != 0 || storage.deleteCalls != 0 {
		t.Fatal("uncertain lookup discarded ownership")
	}
	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
	if handle.closed != 1 {
		t.Fatal("close did not retain duplicate cleanup")
	}
}

func TestSystemLifecycleOwnership(t *testing.T) {
	g, b, path := fakeSystem(t, 6)
	g.config.Lifecycle = true
	g.config.LifecycleExecTag = 1001
	g.config.LifecycleExitTag = 1002
	g.config.MaxProcesses = 2
	if err := g.installLifecycle(); err != nil {
		t.Fatal(err)
	}
	if g.AttachmentCount() != 4 || len(b.attachments) != 4 {
		t.Fatal("wrong lifecycle per-CPU ownership")
	}
	if err := g.AllowProcess(11, 123); err != nil {
		t.Fatal("node lifecycle tracking refused", err)
	}
	if allowed, err := g.ProcessAllowed(11); err != nil || !allowed {
		t.Fatal(allowed, err)
	}
	if err := g.Add("image", []Config{{Path: path, Tag: 1}}); err != nil {
		t.Fatal(err)
	}
	if g.AttachmentCount() != 6 {
		t.Fatal("lifecycle descriptors escaped budget")
	}
	if err := g.Add("overflow", []Config{{Path: path, Tag: 2}}); err == nil {
		t.Fatal("ignored shared attachment budget")
	}
	if err := g.Remove("image"); err != nil {
		t.Fatal(err)
	}
	if g.AttachmentCount() != 4 {
		t.Fatal("image removal removed lifecycle probes")
	}
	if err := g.Add("collision", []Config{{Path: path, Tag: 1001}}); err == nil {
		t.Fatal("accepted reserved lifecycle tag")
	}
	if err := g.Disable(); err != nil {
		t.Fatal(err)
	}
	for _, a := range b.attachments[:4] {
		if a.disabled != 1 {
			t.Fatal("lifecycle attachment not disabled")
		}
	}
	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
	for _, a := range b.attachments {
		if a.closed != 1 {
			t.Fatal("lifecycle/image attachment not closed exactly once")
		}
	}
}
func TestSystemLifecycleRollback(t *testing.T) {
	g, b, _ := fakeSystem(t, 6)
	g.config.Lifecycle = true
	g.config.LifecycleExecTag = 1001
	g.config.LifecycleExitTag = 1002
	b.failAt = 3
	if err := g.installLifecycle(); err == nil {
		t.Fatal("accepted failed tracepoint setup")
	}
	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
	if b.closed != 1 || g.AttachmentCount() != 0 || len(b.attachments) != 2 {
		t.Fatal("partial lifecycle owner not closed")
	}
	for _, a := range b.attachments {
		if a.closed != 1 {
			t.Fatal("partial tracepoint leaked")
		}
	}
}
func TestSystemLifecycleConfig(t *testing.T) {
	c := SystemConfig{CPUs: []int{0, 1}, MaxAttachments: 4, Lifecycle: true, LifecycleExecTag: 1001, LifecycleExitTag: 1002}
	v, err := validateSystemConfig(c)
	if err != nil || v.MaxProcesses != 4096 {
		t.Fatal(v, err)
	}
	bad := c
	bad.MaxAttachments = 3
	if _, err := validateSystemConfig(bad); err == nil {
		t.Fatal("startup lifecycle budget ignored")
	}
	bad = c
	bad.LifecycleExitTag = 1001
	if _, err := validateSystemConfig(bad); err == nil {
		t.Fatal("duplicate lifecycle tags")
	}
	bad = c
	bad.Lifecycle = false
	if _, err := validateSystemConfig(bad); err == nil {
		t.Fatal("unused lifecycle tags accepted")
	}
}

func TestSystemLifecycleConstructorRollback(t *testing.T) {
	backend := &fakeSystemBackend{failAt: 3}
	called := 0
	create := func(SystemConfig) (*Probe, systemBackend, error) { called++; return &Probe{}, backend, nil }
	config := SystemConfig{CPUs: []int{1, 3}, MaxAttachments: 4, Lifecycle: true, LifecycleExecTag: 1001, LifecycleExitTag: 1002}
	group, err := attachSystemGroup(config, create)
	if err == nil || group != nil || backend.closed != 1 || called != 1 || len(backend.attachments) != 2 {
		t.Fatal("constructor did not roll back partial tracepoint setup", group, err, called, backend.closed)
	}
	for _, attachment := range backend.attachments {
		if attachment.closed != 1 {
			t.Fatal("constructor leaked tracepoint")
		}
	}
	called = 0
	config.MaxAttachments = 3
	if _, err := attachSystemGroup(config, create); err == nil || called != 0 {
		t.Fatal("invalid lifecycle budget reached native factory")
	}
}
