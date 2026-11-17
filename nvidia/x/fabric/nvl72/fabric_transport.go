package nvl72

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvjitlink"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// Transport moves bytes between the buffers supplied at construction. Reduce
// adds local uint32 elements to the remote buffer modulo 2^32. Operations are
// synchronous; Wait returns the most recent operation's error. Fabric operations accept at most 32768 bytes per call. Close releases
// compiled kernels, never the caller's buffers, contexts, or endpoint.
type Transport interface {
	Put(bytes int) error
	Get(bytes int) error
	Reduce(bytes int) error
	Wait() error
	Close() error
}

// Config supplies caller-owned memory and contexts. The local context must be
// current on a locked OS thread for construction, each operation, and Close.
// The remote endpoint must be ready and bound to Remote at Offset. Fabric
// endpoint lifetime and cross-process synchronization remain the caller's job.
type FabricConfig struct {
	Device                      driver.Device
	Local, Remote               driver.DevicePtr
	LocalContext, RemoteContext driver.Context
	Capacity                    int
	Endpoint                    *Endpoint
	Offset                      uint64
	// Observe is called synchronously after each operation. Duration is host
	// wall time including compilation and synchronization, not device timing.
	// Observe must not call methods on this transport.
	Observe func(Transfer)
}

// Transfer is one completed operation, including failed attempts.
type Transfer struct {
	Operation    Operation
	Backend      string
	Device       driver.Device
	RemoteDevice driver.Device
	Endpoint     driver.LogicalEndpointId
	Bytes        int
	Start, End   time.Time
	Err          error
}

type transport struct {
	mu           sync.Mutex
	cfg          FabricConfig
	fabric       bool
	target       string
	id           driver.LogicalEndpointId
	modules      map[FabricPlan]driver.Module
	last         error
	closed       bool
	remoteDevice driver.Device
}

// NewTransport probes Device and selects fabric when available, otherwise peer
// copies with a GPU uint32 reduction. A missing endpoint on a supported fabric
// device is an error. A query failure without an observed unsupported condition
// is returned rather than silently selecting a fallback.
func NewTransport(cfg FabricConfig) (_ Transport, err error) {
	defer func() {
		if err != nil {
			err = fmt.Errorf("cudafabric: new transport: %w", err)
		}
	}()
	if cfg.Local == 0 || cfg.Remote == 0 || cfg.LocalContext == 0 || cfg.RemoteContext == 0 || cfg.Capacity <= 0 {
		return nil, fmt.Errorf("cudafabric: buffers, contexts and positive capacity are required")
	}
	current, err := driver.CtxGetCurrent()
	if err != nil {
		return nil, err
	}
	if current != cfg.LocalContext {
		return nil, fmt.Errorf("cudafabric: local context is not current")
	}
	dev, err := driver.CtxGetDevice()
	if err != nil {
		return nil, err
	}
	if dev != cfg.Device {
		return nil, fmt.Errorf("cudafabric: local device does not match current context")
	}
	if err = cfg.RemoteContext.PushCurrent(); err != nil {
		return nil, err
	}
	remote, queryErr := driver.CtxGetDevice()
	_, popErr := driver.CtxPopCurrent()
	if err = errors.Join(queryErr, popErr); err != nil {
		return nil, err
	}
	c, err := Probe(cfg.Device)
	if err != nil && !errors.Is(err, cuda.ErrUnsupported) {
		return nil, err
	}
	t := &transport{cfg: cfg, modules: make(map[FabricPlan]driver.Module), remoteDevice: remote}
	if err == nil {
		if cfg.Endpoint == nil {
			return nil, fmt.Errorf("cudafabric: fabric transport requires a ready endpoint")
		}
		ready, e := cfg.Endpoint.Ready()
		if e != nil {
			return nil, e
		}
		if !ready {
			return nil, fmt.Errorf("cudafabric: endpoint not ready")
		}
		t.id, e = cfg.Endpoint.ID()
		if e != nil {
			return nil, e
		}
		t.fabric = true
		// Match exact architecture-specific targets; numeric family similarity
		// does not establish binary compatibility.
		switch {
		case c.Major == 10 && c.Minor == 0:
			t.target = "sm_100a"
		case c.Major == 12 && c.Minor == 1:
			t.target = "sm_121a"
		default:
			return nil, fmt.Errorf("cudafabric: no emitted kernel target for sm_%d%d: %w", c.Major, c.Minor, cuda.ErrUnsupported)
		}
	}
	return t, nil
}
func (t *transport) Put(n int) error    { return t.run(Put, n) }
func (t *transport) Get(n int) error    { return t.run(Get, n) }
func (t *transport) Reduce(n int) error { return t.run(Reduce, n) }
func (t *transport) Wait() error        { t.mu.Lock(); defer t.mu.Unlock(); return t.last }
func (t *transport) run(op Operation, n int) (err error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	start := time.Now()
	backend := "peer"
	if t.fabric {
		backend = "fabric"
	}
	defer func() {
		if err != nil {
			if t.fabric {
				err = fmt.Errorf("cudafabric: %s fabric endpoint %d: %w", op, t.id, err)
			} else {
				err = fmt.Errorf("cudafabric: %s peer: %w", op, err)
			}
		}
		t.last = err
		if t.cfg.Observe != nil {
			t.cfg.Observe(Transfer{Operation: op, Backend: backend, Device: t.cfg.Device, RemoteDevice: t.remoteDevice, Endpoint: t.id, Bytes: n, Start: start, End: time.Now(), Err: err})
		}
	}()
	if t.closed {
		return fmt.Errorf("transport is closed")
	}
	if n <= 0 || n > t.cfg.Capacity || n%16 != 0 || uint64(n) > uint64(^uint32(0))*4 {
		return fmt.Errorf("bytes %d must be aligned to 16 and within capacity %d", n, t.cfg.Capacity)
	}
	if t.fabric && n > 32768 {
		return fmt.Errorf("fabric bytes %d exceeds limit 32768", n)
	}
	current, e := driver.CtxGetCurrent()
	if e != nil {
		return e
	}
	if current != t.cfg.LocalContext {
		return fmt.Errorf("local context is not current")
	}
	if t.fabric {
		if uint64(t.cfg.Local)%16 != 0 || t.cfg.Offset%16 != 0 {
			return fmt.Errorf("fabric buffer and offset must be aligned to 16")
		}
		return t.fabricTransfer(op, n)
	}
	switch op {
	case Put:
		return t.cfg.Remote.CopyFromPeer(t.cfg.RemoteContext, t.cfg.Local, t.cfg.LocalContext, uint(n))
	case Get:
		return t.cfg.Local.CopyFromPeer(t.cfg.LocalContext, t.cfg.Remote, t.cfg.RemoteContext, uint(n))
	case Reduce:
		return t.peerReduce(n)
	}
	return fmt.Errorf("unknown operation %q", op)
}
func (t *transport) kernel(p FabricPlan) (driver.Function, error) {
	m, ok := t.modules[p]
	if !ok {
		src, err := p.EmitPTX()
		if err != nil {
			return 0, err
		}
		cubin, _, err := nvjitlink.CompilePTX([]byte(src), p.Target)
		if err != nil {
			return 0, fmt.Errorf("compile fabric: %w", err)
		}
		m, err = driver.ModuleLoadData(cubin)
		if err != nil {
			return 0, err
		}
		t.modules[p] = m
	}
	return m.Function("fabric_transfer")
}
func (t *transport) fabricTransfer(op Operation, n int) (err error) {
	f, err := t.kernel(FabricPlan{op, n, t.target})
	if err != nil {
		return err
	}
	status, err := driver.MemAllocBytes(8)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, status.Free()) }()
	words := []uint32{0xffffffff, 0xffffffff}
	if err = status.CopyFromHost(words); err != nil {
		return err
	}
	ptr, id, off, out := t.cfg.Local, t.id, t.cfg.Offset, status
	args := []unsafe.Pointer{unsafe.Pointer(&ptr), unsafe.Pointer(&id), unsafe.Pointer(&off), unsafe.Pointer(&out)}
	if err = f.LaunchKernel(driver.Dim3{X: 1, Y: 1, Z: 1}, driver.Dim3{X: 32, Y: 1, Z: 1}, 0, 0, args); err != nil {
		return err
	}
	runtime.KeepAlive(args)
	if err = driver.CtxSynchronize(); err != nil {
		return err
	}
	if err = status.CopyToHost(words); err != nil {
		return err
	}
	if words[0] != 0 {
		return &completionError{words[0], uint8(words[1])}
	}
	return nil
}
func (t *transport) peerReduce(n int) (err error) {
	if err = t.cfg.RemoteContext.PushCurrent(); err != nil {
		return err
	}
	defer func() { _, e := driver.CtxPopCurrent(); err = errors.Join(err, e) }()
	tmp, err := driver.MemAllocBytes(uint(n))
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, tmp.Free()) }()
	if err = tmp.CopyFromPeer(t.cfg.RemoteContext, t.cfg.Local, t.cfg.LocalContext, uint(n)); err != nil {
		return err
	}
	m, err := driver.ModuleLoadData(append([]byte(peerReducePTX), 0))
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, m.Close()) }()
	f, err := m.Function("add_u32")
	if err != nil {
		return err
	}
	dst, src, count := t.cfg.Remote, tmp, uint32(n/4)
	args := []unsafe.Pointer{unsafe.Pointer(&dst), unsafe.Pointer(&src), unsafe.Pointer(&count)}
	if err = f.LaunchKernel(driver.Dim3{X: 1, Y: 1, Z: 1}, driver.Dim3{X: 128, Y: 1, Z: 1}, 0, 0, args); err != nil {
		return err
	}
	runtime.KeepAlive(args)
	return driver.CtxSynchronize()
}
func (t *transport) Close() error {
	t.mu.Lock()
	defer t.mu.Unlock()
	var errs []error
	for p, m := range t.modules {
		if err := m.Close(); err != nil {
			errs = append(errs, err)
		} else {
			delete(t.modules, p)
		}
	}
	if len(errs) == 0 {
		t.closed = true
	}
	return errors.Join(errs...)
}

const peerReducePTX = `.version 8.0
.target sm_80
.address_size 64
.visible .entry add_u32(.param .u64 dst,.param .u64 src,.param .u32 n) {
 .reg .pred %p;
 .reg .u32 %i,%n,%a,%b;
 .reg .u64 %d,%s,%o,%dp,%sp;
 ld.param.u64 %d,[dst]; ld.param.u64 %s,[src]; ld.param.u32 %n,[n];
 mov.u32 %i,%tid.x;
LOOP:
 setp.ge.u32 %p,%i,%n; @%p bra END;
 mul.wide.u32 %o,%i,4; add.u64 %dp,%d,%o; add.u64 %sp,%s,%o;
 ld.global.u32 %a,[%dp]; ld.global.u32 %b,[%sp]; add.u32 %a,%a,%b; st.global.u32 [%dp],%a;
 add.u32 %i,%i,128; bra LOOP;
END: ret;
}
`

// Span converts the observation to a schema-admitted host-wall transfer span.
// The caller supplies a distinct operation ID and trace parenting.
func (r Transfer) Span(traceID, parentID, id string) (cudaprof.Span, error) {
	src, dst := int(r.Device), int(r.RemoteDevice)
	if r.Operation == Get {
		src, dst = dst, src
	}
	var failed *completionError
	report := uint8(0)
	if errors.As(r.Err, &failed) {
		report = failed.report
	}
	message := ""
	if r.Err != nil {
		message = r.Err.Error()
	}
	return cudaprof.TransferSpan(traceID, parentID, cudaprof.Transfer{ID: id, Operation: string(r.Operation), Backend: r.Backend, SourceDevice: src, DestinationDevice: dst, Endpoint: uint32(r.Endpoint), Bytes: uint64(max(r.Bytes, 0)), StartNs: uint64(r.Start.UnixNano()), EndNs: uint64(r.End.UnixNano()), Failed: r.Err != nil, Report: report, Message: message})
}

type completionError struct {
	predicate uint32
	report    uint8
}

func (e *completionError) Error() string {
	return fmt.Sprintf("fabric failure predicate=%d report=0x%02x", e.predicate, e.report)
}
