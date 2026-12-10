package graph

import (
	"errors"
	"fmt"
	"runtime"
	"sort"
	"sync"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// Graph represents an uninstantiated CUDA execution graph DAG.
type Graph struct {
	raw    driver.Graph
	device *cuda.Device

	// mu guards retained and kernelNodes, which own the kernel argument storage and module
	// references that graph nodes reach only through an untraced uintptr.
	// See AddLaunch.
	mu          sync.Mutex
	retained    []*launchArgs
	kernelNodes map[driver.GraphNode]kernelNodeState

	// body says the graph is a conditional node's body, which the node
	// owns; bodies are the bodies of g's conditional nodes, whose
	// argument storage g's executables keep. See AddConditional.
	body   bool
	bodies []*Graph
}

// New creates an empty CUDA graph.
// A non-nil graph must be destroyed even when an error is returned, including
// an error restoring the previous context after successful creation.
func New(dev ...*cuda.Device) (*Graph, error) {
	var d *cuda.Device
	if len(dev) > 0 {
		d = dev[0]
	}
	run := func(fn func() error) error { return fn() }
	if d != nil {
		run = d.WithContext
	}
	return newGraph(d, run, func() (driver.Graph, error) { return driver.NewGraph(0) })
}

func newGraph(d *cuda.Device, run func(func() error) error, create func() (driver.Graph, error)) (*Graph, error) {
	var raw driver.Graph
	err := run(func() error {
		var err error
		raw, err = create()
		return err
	})
	var g *Graph
	if raw != 0 {
		g = &Graph{raw: raw, device: d}
	}
	if err != nil {
		return g, fmt.Errorf("cudagraph: create graph: %w", err)
	}
	return g, nil
}

// Capture executes fn on stream while recording all enqueued operations into a Graph.
// The caller must not destroy stream until Capture returns.
// A non-nil graph must be destroyed even when an error is returned.
func Capture(s *cuda.Stream, fn func()) (*Graph, error) {
	return CaptureWithMode(s, driver.StreamCaptureModeGlobal, fn)
}

// CaptureWithMode records fn using mode. ThreadLocal restricts the unsafe-API
// checks to the capturing thread; it does not make unsafe calls on that thread
// valid. Independent captures must also avoid implicit legacy-stream ordering.
// Begin, fn, and end run on one OS thread. A non-nil graph must be destroyed
// even when an error is returned.
func CaptureWithMode(s *cuda.Stream, mode driver.StreamCaptureMode, fn func()) (*Graph, error) {
	if s == nil {
		return nil, errors.New("cudagraph: nil stream passed to Capture")
	}
	if fn == nil {
		return nil, errors.New("cudagraph: nil capture function")
	}

	// Begin and end must run on the same OS thread. Keep both and fn inside
	// one context entry so restoration cannot interrupt an active capture.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	begin := func(m driver.StreamCaptureMode) error {
		return s.WithHandle(func(raw driver.Stream) error {
			return raw.BeginCapture(m)
		})
	}
	end := func() (driver.Graph, error) {
		var rawGraph driver.Graph
		err := s.WithHandle(func(raw driver.Stream) error {
			var err error
			rawGraph, err = raw.EndCapture()
			return err
		})
		return rawGraph, err
	}

	return captureGraphWithMode(s.Device(), s.Device().WithContext, mode,
		begin, end, fn)
}

func captureGraphWithMode(dev *cuda.Device, run func(func() error) error, mode driver.StreamCaptureMode, begin func(driver.StreamCaptureMode) error, end func() (driver.Graph, error), fn func()) (*Graph, error) {
	switch mode {
	case driver.StreamCaptureModeGlobal, driver.StreamCaptureModeThreadLocal, driver.StreamCaptureModeRelaxed:
	default:
		return nil, fmt.Errorf("cudagraph: invalid capture mode %d", mode)
	}
	return captureGraphWithDestroy(dev, run, func() error { return begin(mode) }, end, driver.Graph.Destroy, fn)
}

func captureGraph(dev *cuda.Device, run func(func() error) error, begin func() error, end func() (driver.Graph, error), fn func()) (*Graph, error) {
	return captureGraphWithDestroy(dev, run, begin, end, nil, fn)
}

func captureGraphWithDestroy(dev *cuda.Device, run func(func() error) error, begin func() error, end func() (driver.Graph, error), destroy func(driver.Graph) error, fn func()) (*Graph, error) {
	var rawGraph driver.Graph
	err := run(func() error {
		if err := begin(); err != nil {
			return fmt.Errorf("cudagraph: begin capture: %w", err)
		}
		capturing := true
		defer func() {
			if capturing {
				if g, err := end(); err == nil && g != 0 && destroy != nil {
					_ = destroy(g)
				}
			}
		}()
		fn()
		capturing = false
		var err error
		rawGraph, err = end()
		if err != nil {
			return fmt.Errorf("cudagraph: end capture: %w", err)
		}
		return nil
	})
	var graph *Graph
	if rawGraph != 0 {
		graph = &Graph{raw: rawGraph, device: dev}
	}
	if err != nil {
		return graph, fmt.Errorf("cudagraph: capture: %w", err)
	}
	return graph, nil
}

// Instantiate validates and instantiates the graph for execution on the GPU.
// A non-nil executable must be destroyed even when an error is returned.
func (g *Graph) Instantiate() (*Exec, error) {
	return g.InstantiateWithOptions(InstantiateOptions{})
}

// InstantiateOptions controls graph instantiation. The zero value preserves
// ordinary host-launch behavior. DeviceLaunch enables device-side launch; it
// does not upload the graph or supply a device-side launcher. CUDA validates
// graph contents and device support during instantiation.
type InstantiateOptions struct {
	// AutoFreeOnLaunch frees allocations left by a previous graph launch.
	// It cannot be combined with DeviceLaunch.
	AutoFreeOnLaunch bool
	DeviceLaunch     bool
	// UseNodePriority uses kernel-node priorities instead of stream priority.
	UseNodePriority bool
	// RetainKernelOrder records native symbols only when completion dependencies
	// prove a unique kernel order. Unsupported nodes or parallel kernels fail
	// before instantiation. A driver before CUDA 12.3, which cannot name a
	// kernel, fails with an error wrapping [errors.ErrUnsupported].
	RetainKernelOrder bool
}

func (o InstantiateOptions) flags() (uint64, error) {
	if o.AutoFreeOnLaunch && o.DeviceLaunch {
		return 0, errors.New("cudagraph: auto-free and device launch are incompatible")
	}
	var flags uint64
	if o.AutoFreeOnLaunch {
		flags |= uint64(driver.GraphInstantiateFlagAutoFreeOnLaunch)
	}
	if o.DeviceLaunch {
		flags |= uint64(driver.GraphInstantiateFlagDeviceLaunch)
	}
	if o.UseNodePriority {
		flags |= uint64(driver.GraphInstantiateFlagUseNodePriority)
	}
	return flags, nil
}

// InstantiateWithOptions validates options and instantiates the graph. It
// includes the driver's detailed failure result when available. Upload
// is separate because the native upload-on-instantiation flag requires the
// parameter-based API and an upload stream, not cuGraphInstantiateWithFlags.
// A non-nil executable must be destroyed even when an error is returned.
func (g *Graph) InstantiateWithOptions(options InstantiateOptions) (*Exec, error) {
	if g == nil || g.raw == 0 {
		return nil, errors.New("cudagraph: graph is closed")
	}
	if g.body {
		return nil, errors.New("cudagraph: a conditional node's body cannot be instantiated alone")
	}
	flags, err := options.flags()
	if err != nil {
		return nil, err
	}
	var order []string
	if options.RetainKernelOrder {
		if options.DeviceLaunch {
			return nil, errors.New("cudagraph: kernel order does not support device launch")
		}
		err = g.withContext(func() error {
			var err error
			order, err = snapshotKernelOrder(g.raw)
			return err
		})
		if err != nil {
			return nil, fmt.Errorf("cudagraph: retain kernel order: %w", err)
		}
	}
	if driver.HasGraphInstantiateWithParams() {
		return g.instantiate(order, g.withContext, func() (driver.GraphExec, error) {
			params := driver.GraphInstantiateParams{Flags: flags}
			exec, err := g.raw.InstantiateWithParams(&params)
			if err != nil && (params.ResultOut != driver.GraphInstantiateSuccess || params.HErrNodeOut != 0) {
				err = fmt.Errorf("%s (node %#x): %w", params.ResultOut, uintptr(params.HErrNodeOut), err)
			}
			return exec, err
		})
	}
	return g.instantiate(order, g.withContext, func() (driver.GraphExec, error) { return g.raw.Instantiate(driver.GraphinstantiateFlags(flags)) })
}

func (g *Graph) instantiate(order []string, run func(func() error) error, create func() (driver.GraphExec, error)) (*Exec, error) {
	var rawExec driver.GraphExec
	err := run(func() error {
		var err error
		rawExec, err = create()
		return err
	})
	var exec *Exec
	if rawExec != 0 {
		exec = &Exec{raw: rawExec, device: g.device, kernelOrder: order, retained: g.launchStorage(), kernelNodes: g.kernelStorage(), kernelOrigins: kernelOrigins(g.kernelStorage())}
	}
	if err != nil {
		return exec, fmt.Errorf("cudagraph: instantiate graph: %w", err)
	}
	return exec, nil
}

// Raw returns the underlying driver.Graph handle.
func (g *Graph) Raw() driver.Graph {
	if g == nil {
		return 0
	}
	return g.raw
}

// Close closes the uninstantiated graph. The body of a conditional
// node belongs to the node: its Close does nothing.
func (g *Graph) Close() error {
	if g == nil || g.raw == 0 || g.body {
		return nil
	}
	return g.destroy(g.withContext, g.raw.Destroy)
}

func (g *Graph) destroy(run func(func() error) error, destroy func() error) error {
	if g == nil || g.raw == 0 {
		return nil
	}
	if err := run(func() error {
		if err := destroy(); err != nil {
			return err
		}
		// Context restoration can fail after destruction succeeds.
		g.raw = 0
		return nil
	}); err != nil {
		return fmt.Errorf("cudagraph: destroy graph: %w", err)
	}
	return nil
}

// Exec represents an instantiated, executable CUDA graph.
type Exec struct {
	raw         driver.GraphExec
	device      *cuda.Device
	kernelOrder []string

	// retained holds the argument storage of the graph this Exec executes,
	// so an Exec stays valid after the graph is destroyed. See AddLaunch.
	//
	// Update replaces it: after updating, the Exec executes the new graph's
	// parameters, which point into the new graph's storage. Any future
	// operation that makes an Exec execute nodes from another graph, such as a
	// wrapper for cuGraphAddChildGraphNode or cuGraphClone, takes on the same
	// obligation. Neither is wrapped here today.
	retained      []*launchArgs
	kernelNodes   map[driver.GraphNode]kernelNodeState
	kernelOrigins map[driver.GraphNode]struct{}
}

// Launch enqueues execution of the instantiated graph on stream.
func (e *Exec) Launch(s *cuda.Stream) error {
	if e == nil || e.raw == 0 {
		return errors.New("cudagraph: executable graph is closed")
	}
	launch := func(stream driver.Stream) error { return e.raw.Launch(stream) }
	var err error
	if s == nil {
		err = e.withContext(func() error { return launch(0) })
	} else {
		dev := s.Device()
		err = s.WithHandle(func(stream driver.Stream) error {
			return dev.WithContext(func() error { return launch(stream) })
		})
	}
	if err != nil {
		return fmt.Errorf("cudagraph: launch graph: %w", err)
	}
	return nil
}

// Update updates this executable graph from a topologically identical graph.
// CUDA checks the graph topology, but does not check that kernel nodes use the
// same kernel function, parameters, or shared-memory size. Callers must ensure
// those properties themselves.
//
// A successful update transfers argument ownership: the Exec then holds g's
// argument storage and modules and releases the previous graph's, so g may be
// destroyed while this Exec remains valid. A driver-rejected update changes nothing,
// including ownership. A context restoration error after native success still
// commits ownership. Per-node convenience updates are invalidated because this
// wrapper cannot establish CUDA's topological matching; SetKernelNodeParams
// still accepts complete parameters for a node of the original graph.
// Callers must ensure no launch is in flight before updating: this wrapper
// releases previous argument and module owners after a successful update.
func (e *Exec) Update(g *Graph) error {
	return e.updateGraph(g, e.withContext, func(result *driver.GraphExecUpdateResultInfo) error { return e.raw.Update(g.raw, result) })
}

func (e *Exec) updateGraph(g *Graph, run func(func() error) error, update func(*driver.GraphExecUpdateResultInfo) error) error {
	if e == nil || e.raw == 0 {
		return errors.New("cudagraph: executable graph is closed")
	}
	if g == nil {
		return errors.New("cudagraph: nil graph passed to Update")
	}
	if g.raw == 0 {
		return errors.New("cudagraph: graph is closed")
	}
	var result driver.GraphExecUpdateResultInfo
	if err := run(func() error {
		if err := update(&result); err != nil {
			return err
		}
		e.adoptStorage(g)
		e.kernelOrder = nil
		return nil
	}); err != nil {
		return fmt.Errorf("cudagraph: update graph (result=%v%s): %w", result.Result, updateErrorNodes(result), err)
	}
	return nil
}

// adoptStorage takes ownership of g's kernel argument storage and modules, and
// releases what this Exec held before. The driver reads kernel parameters
// through an untraced uintptr, so nothing but this reference keeps the storage
// the Exec now executes alive. It is called only after an operation that makes
// the Exec execute g's nodes has succeeded.
func (e *Exec) adoptStorage(g *Graph) {
	e.retained = g.launchStorage()
	// Exec setters continue to identify nodes from the original instantiated
	// graph. Topological matching performed by CUDA supplies no wrapper mapping
	// from replacement handles to those identities, so partial helpers must
	// refuse until a caller supplies complete parameters for an original node.
	if e.kernelOrigins == nil {
		e.kernelOrigins = kernelOrigins(e.kernelNodes)
	}
	e.kernelNodes = nil
}

// updateErrorNodes formats the nodes a failed update blamed, for appending to
// the error. The driver leaves them zero when the failure is not a node's, as a
// topology change is not, so they are named only when it set them.
//
// The handles are printed because they are matchable: [Node.Raw] returns the
// same value, so a caller can tell which of the nodes it added was rejected.
func updateErrorNodes(info driver.GraphExecUpdateResultInfo) string {
	switch {
	case info.ErrorNode == 0 && info.ErrorFromNode == 0:
		return ""
	case info.ErrorFromNode == 0:
		return fmt.Sprintf(", node=%#x", uintptr(info.ErrorNode))
	case info.ErrorNode == 0:
		return fmt.Sprintf(", from node=%#x", uintptr(info.ErrorFromNode))
	}
	return fmt.Sprintf(", node=%#x, from node=%#x", uintptr(info.ErrorNode), uintptr(info.ErrorFromNode))
}

// Close closes the executable graph.
func (e *Exec) Close() error {
	if e == nil || e.raw == 0 {
		return nil
	}
	return e.destroy(e.withContext, e.raw.Close)
}

func (e *Exec) destroy(run func(func() error) error, destroy func() error) error {
	if e == nil || e.raw == 0 {
		return nil
	}
	if err := run(func() error {
		if err := destroy(); err != nil {
			return err
		}
		e.raw = 0
		e.kernelOrder = nil
		e.retained = nil
		e.kernelNodes = nil
		e.kernelOrigins = nil
		return nil
	}); err != nil {
		return fmt.Errorf("cudagraph: destroy exec graph: %w", err)
	}
	return nil
}

func (g *Graph) withContext(fn func() error) error {
	if g.device == nil {
		return fn()
	}
	return g.device.WithContext(fn)
}

func (e *Exec) withContext(fn func() error) error {
	if e.device == nil {
		return fn()
	}
	return e.device.WithContext(fn)
}

// BucketManager manages a discrete lattice of instantiated graphs for dynamic tensor dimensions,
// avoiding expensive runtime recaptures and topology change errors.
type BucketManager struct {
	mu       sync.Mutex
	buckets  []int
	builder  func(s *cuda.Stream, dim int) (*Graph, error)
	execs    map[int]*Exec
	builds   map[int]*bucketBuild
	err      error
	closed   bool
	close    chan struct{}
	closeErr error
}

type bucketBuild struct {
	done chan struct{}
	exec *Exec
	err  error
}

// NewBucketManager creates a new manager caching instantiated graphs across discrete dimension buckets.
func NewBucketManager(buckets []int, builder func(s *cuda.Stream, dim int) (*Graph, error)) *BucketManager {
	sortedBuckets := make([]int, len(buckets))
	copy(sortedBuckets, buckets)
	sort.Ints(sortedBuckets)

	bm := &BucketManager{
		buckets: sortedBuckets,
		builder: builder,
		execs:   make(map[int]*Exec),
		builds:  make(map[int]*bucketBuild),
		close:   make(chan struct{}),
	}
	switch {
	case len(sortedBuckets) == 0:
		bm.err = errors.New("cudagraph: no buckets configured")
	case builder == nil:
		bm.err = errors.New("cudagraph: nil bucket builder")
	}
	for i, bucket := range sortedBuckets {
		if bucket <= 0 {
			bm.err = fmt.Errorf("cudagraph: invalid bucket %d", bucket)
			break
		}
		if i > 0 && bucket == sortedBuckets[i-1] {
			bm.err = fmt.Errorf("cudagraph: duplicate bucket %d", bucket)
			break
		}
	}
	return bm
}

// GetExec returns the executable graph matching the smallest bucket that accommodates dim.
func (bm *BucketManager) GetExec(s *cuda.Stream, dim int) (*Exec, int, error) {
	if bm == nil {
		return nil, 0, errors.New("cudagraph: nil bucket manager")
	}
	bm.mu.Lock()
	if bm.err != nil {
		bm.mu.Unlock()
		return nil, 0, bm.err
	}
	if dim <= 0 {
		bm.mu.Unlock()
		return nil, 0, fmt.Errorf("cudagraph: invalid dimension %d", dim)
	}
	if bm.closed {
		bm.mu.Unlock()
		return nil, 0, errors.New("cudagraph: bucket manager closed")
	}

	targetBucket := -1
	for _, b := range bm.buckets {
		if b >= dim {
			targetBucket = b
			break
		}
	}
	if targetBucket == -1 {
		bm.mu.Unlock()
		return nil, 0, fmt.Errorf("cudagraph: dim %d exceeds maximum configured bucket %d", dim, bm.buckets[len(bm.buckets)-1])
	}

	if exec, exists := bm.execs[targetBucket]; exists {
		bm.mu.Unlock()
		return exec, targetBucket, nil
	}
	if build := bm.builds[targetBucket]; build != nil {
		bm.mu.Unlock()
		<-build.done
		return build.exec, targetBucket, build.err
	}
	build := &bucketBuild{done: make(chan struct{})}
	bm.builds[targetBucket] = build
	bm.mu.Unlock()

	// If the builder panics or calls runtime.Goexit, remove the build and
	// release waiters, which would otherwise block on build.done forever.
	finished := false
	defer func() {
		if finished {
			return
		}
		bm.mu.Lock()
		build.err = fmt.Errorf("cudagraph: build graph for bucket %d did not complete", targetBucket)
		delete(bm.builds, targetBucket)
		close(build.done)
		bm.mu.Unlock()
	}()

	g, err := bm.builder(s, targetBucket)
	if err != nil {
		err = fmt.Errorf("cudagraph: build graph for bucket %d: %w", targetBucket, err)
	} else if g == nil {
		err = fmt.Errorf("cudagraph: builder returned nil graph for bucket %d", targetBucket)
	}
	var exec *Exec
	if err == nil {
		exec, err = g.Instantiate()
		if err != nil {
			err = fmt.Errorf("cudagraph: instantiate bucket %d: %w", targetBucket, err)
		}
		if destroyErr := g.Close(); destroyErr != nil {
			if exec != nil {
				_ = exec.Close()
				exec = nil
			}
			err = errors.Join(err, fmt.Errorf("cudagraph: destroy source graph for bucket %d: %w", targetBucket, destroyErr))
		}
	}

	bm.mu.Lock()
	if bm.closed && err == nil {
		err = errors.New("cudagraph: bucket manager closed")
	}
	if err == nil {
		bm.execs[targetBucket] = exec
	}
	build.exec, build.err = exec, err
	bm.mu.Unlock()
	if err != nil && exec != nil {
		_ = exec.Close()
		build.exec = nil
	}
	bm.mu.Lock()
	delete(bm.builds, targetBucket)
	finished = true
	close(build.done)
	bm.mu.Unlock()
	return build.exec, targetBucket, build.err
}

// Close destroys all cached instantiated graphs.
func (bm *BucketManager) Close() error {
	if bm == nil {
		return nil
	}
	bm.mu.Lock()
	if bm.closed {
		done := bm.close
		bm.mu.Unlock()
		<-done
		return bm.closeErr
	}
	bm.closed = true
	builds := make([]<-chan struct{}, 0, len(bm.builds))
	for _, build := range bm.builds {
		builds = append(builds, build.done)
	}
	execs := bm.execs
	bm.execs = make(map[int]*Exec)
	bm.mu.Unlock()

	for _, done := range builds {
		<-done
	}

	var errs []error
	for _, exec := range execs {
		if err := exec.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	err := errors.Join(errs...)
	bm.mu.Lock()
	bm.closeErr = err
	close(bm.close)
	bm.mu.Unlock()
	return err
}

func kernelOrigins(nodes map[driver.GraphNode]kernelNodeState) map[driver.GraphNode]struct{} {
	if len(nodes) == 0 {
		return nil
	}
	out := make(map[driver.GraphNode]struct{}, len(nodes))
	for node := range nodes {
		out[node] = struct{}{}
	}
	return out
}
