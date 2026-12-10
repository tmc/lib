package graph

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// A ConditionalHandle names the condition value of a conditional node. A
// kernel in the graph sets it with the device runtime's
// cudaGraphSetConditional, passing the handle as a kernel argument of type
// unsigned long long (cudaGraphConditionalHandle):
//
//	extern "C" __global__ void step(unsigned long long h, int* n, int limit) {
//		if (threadIdx.x == 0 && blockIdx.x == 0)
//			cudaGraphSetConditional(h, ++*n < limit);
//	}
//
// Only one thread of the graph may set a handle at a time: concurrent
// calls are undefined. The handle belongs to the graph it was created in
// and to the context current at creation, which must be the kernels'.
type ConditionalHandle uint64

// A ConditionalType is the kind of a conditional node.
type ConditionalType = driver.GraphConditionalNodeType

// The kinds of conditional nodes.
const (
	// ConditionalIf runs its first body once if the condition is not
	// zero, and its second, if it has two, otherwise.
	ConditionalIf = driver.GraphCondTypeIf

	// ConditionalWhile runs its one body while the condition is not
	// zero, testing it when the node starts and after each run of the
	// body.
	ConditionalWhile = driver.GraphCondTypeWhile

	// ConditionalSwitch runs body n once, n being the condition, or none
	// if n is not less than the number of bodies.
	ConditionalSwitch = driver.GraphCondTypeSwitch
)

// ConditionalHandle creates a condition value in g. If assignDefault is
// set, each launch of the executable graph starts with the value set to
// defaultValue; otherwise the value persists from launch to launch and
// starts at zero. A WHILE node whose default is 1 is a do-while loop: its
// body runs at least once.
//
// A handle not used by a conditional node of g or of one of its bodies
// makes instantiation fail. Conditional nodes need CUDA 12.4 (WHILE and IF
// with one body) or 12.8 (IF with two bodies, SWITCH).
func (g *Graph) ConditionalHandle(defaultValue uint32, assignDefault bool) (ConditionalHandle, error) {
	if g == nil || g.raw == 0 {
		return 0, errors.New("cudagraph: graph is closed")
	}
	var flags uint32
	if assignDefault {
		flags = driver.GraphCondAssignDefault
	}
	var h uint64
	err := g.withContext(func() error {
		ctx, err := driver.CtxGetCurrent()
		if err != nil {
			return err
		}
		h, err = g.raw.ConditionalHandleCreate(ctx, defaultValue, flags)
		return err
	})
	if err != nil {
		return 0, fmt.Errorf("cudagraph: create conditional handle: %w", err)
	}
	return ConditionalHandle(h), nil
}

// AddConditional adds a conditional node of kind typ on handle h, after
// dependencies, and returns it with its bodies: size of them, which must
// be 1 for a WHILE node, 1 or 2 for an IF node and at least 1 for a
// SWITCH node. The bodies are empty graphs that the caller fills with
// nodes, by the graph API or by [CaptureTo], before g is instantiated.
//
// The bodies belong to the node: their Destroy does nothing, and they
// cannot be instantiated alone. Launch arguments added to a body with
// [Graph.AddLaunch] are kept by g's executables, as g's own are.
//
// A graph that holds a conditional node cannot be cloned or used as a
// child graph, and may have only one executable at a time. A body may hold
// kernel, empty, memset, memcpy, child graph and conditional nodes, all in
// g's context; its kernels cannot use dynamic parallelism or device graph
// launch, and cooperative launches are refused. CUDA does not document a
// restriction on programmatic edges between a body's kernels, nor a
// promise that they overlap there: see the package documentation.
func (g *Graph) AddConditional(typ ConditionalType, h ConditionalHandle, size int, dependencies ...*Node) (*Node, []*Graph, error) {
	if g == nil || g.raw == 0 {
		return nil, nil, errors.New("cudagraph: graph is closed")
	}
	if err := checkConditional(typ, size); err != nil {
		return nil, nil, err
	}
	deps, err := rawNodes(dependencies)
	if err != nil {
		return nil, nil, err
	}
	var node driver.GraphNode
	var bodies []driver.Graph
	err = g.withContext(func() error {
		ctx, err := driver.CtxGetCurrent()
		if err != nil {
			return err
		}
		params := conditionalParams(typ, h, size, ctx)
		var depPtr *driver.GraphNode
		if len(deps) > 0 {
			depPtr = &deps[0]
		}
		var pin runtime.Pinner
		pin.Pin(&params)
		if depPtr != nil {
			pin.Pin(depPtr)
		}
		defer pin.Unpin()
		node, err = g.raw.AddNode(depPtr, nil, uint(len(deps)), &params)
		if err != nil {
			return err
		}
		bodies = conditionalBodies(&params)
		return nil
	})
	if err != nil {
		return nil, nil, fmt.Errorf("cudagraph: add conditional node: %w", err)
	}
	if len(bodies) != size {
		return nil, nil, fmt.Errorf("cudagraph: conditional node returned %d bodies, want %d", len(bodies), size)
	}
	out := make([]*Graph, size)
	for i, b := range bodies {
		out[i] = &Graph{raw: b, device: g.device, body: true}
	}
	g.mu.Lock()
	g.bodies = append(g.bodies, out...)
	g.mu.Unlock()
	return &Node{raw: node, graph: g}, out, nil
}

// AddWhile adds a WHILE node on handle h after dependencies, and returns
// it and its body. See [Graph.AddConditional].
func (g *Graph) AddWhile(h ConditionalHandle, dependencies ...*Node) (*Node, *Graph, error) {
	n, bodies, err := g.AddConditional(ConditionalWhile, h, 1, dependencies...)
	if err != nil {
		return nil, nil, err
	}
	return n, bodies[0], nil
}

// CaptureTo records the work fn queues on s into g, an existing graph
// such as a conditional node's body. The first captured nodes are roots:
// they do not depend on nodes g held before. Kernels launched with
// programmatic stream serialization record programmatic edges, as in
// [Capture]. It needs cuStreamBeginCaptureToGraph (CUDA 12.3).
//
// Begin, fn and end run on one OS thread, in mode; the caller handles the
// errors of what fn queues, as with [Capture].
func CaptureTo(s *cuda.Stream, g *Graph, mode driver.StreamCaptureMode, fn func()) error {
	if s == nil {
		return errors.New("cudagraph: nil stream passed to CaptureTo")
	}
	if g == nil || g.raw == 0 {
		return errors.New("cudagraph: graph is closed")
	}
	if fn == nil {
		return errors.New("cudagraph: nil capture function")
	}
	switch mode {
	case driver.StreamCaptureModeGlobal, driver.StreamCaptureModeThreadLocal, driver.StreamCaptureModeRelaxed:
	default:
		return fmt.Errorf("cudagraph: invalid capture mode %d", mode)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return captureTo(s.Device().WithContext, g.raw,
		func() error {
			return s.WithHandle(func(raw driver.Stream) error {
				return raw.BeginCaptureToGraph(g.raw, nil, nil, 0, mode)
			})
		},
		func() (driver.Graph, error) {
			var got driver.Graph
			err := s.WithHandle(func(raw driver.Stream) error {
				var err error
				got, err = raw.EndCapture()
				return err
			})
			return got, err
		}, fn)
}

func captureTo(run func(func() error) error, into driver.Graph, begin func() error, end func() (driver.Graph, error), fn func()) error {
	err := run(func() error {
		if err := begin(); err != nil {
			return fmt.Errorf("begin capture: %w", err)
		}
		capturing := true
		// Abort the capture if fn panics or calls runtime.Goexit, so the
		// stream is not left in capture mode.
		defer func() {
			if capturing {
				_, _ = end()
			}
		}()
		fn()
		capturing = false
		got, err := end()
		if err != nil {
			return fmt.Errorf("end capture: %w", err)
		}
		if got != into {
			return fmt.Errorf("end capture returned graph %#x, not %#x", uintptr(got), uintptr(into))
		}
		return nil
	})
	if err != nil {
		return fmt.Errorf("cudagraph: capture to graph: %w", err)
	}
	return nil
}

// checkConditional reports whether a conditional node of kind typ may
// have size bodies.
func checkConditional(typ ConditionalType, size int) error {
	switch typ {
	case ConditionalWhile:
		if size != 1 {
			return fmt.Errorf("cudagraph: a WHILE node has 1 body, not %d", size)
		}
	case ConditionalIf:
		if size != 1 && size != 2 {
			return fmt.Errorf("cudagraph: an IF node has 1 or 2 bodies, not %d", size)
		}
	case ConditionalSwitch:
		if size < 1 {
			return fmt.Errorf("cudagraph: a SWITCH node has at least 1 body, not %d", size)
		}
	default:
		return fmt.Errorf("cudagraph: unknown conditional node type %d", typ)
	}
	return nil
}

// conditionalParams returns the parameters of cuGraphAddNode for a
// conditional node, every byte past the conditional member zero.
func conditionalParams(typ ConditionalType, h ConditionalHandle, size int, ctx driver.Context) driver.GraphNodeParams {
	var p driver.GraphNodeParams
	p.Type = driver.GraphNodeTypeConditional
	c := p.Conditional()
	c.Handle = uint64(h)
	c.Type = typ
	c.Size = uint32(size)
	c.Ctx = ctx
	return p
}

// conditionalBodies returns the bodies cuGraphAddNode stored in p: its
// phGraph_out points to an array of Size graphs that the driver owns for
// as long as the node exists.
func conditionalBodies(p *driver.GraphNodeParams) []driver.Graph {
	c := p.Conditional()
	ptr := *(*unsafe.Pointer)(unsafe.Pointer(&c.PhGraphOut))
	if ptr == nil || c.Size == 0 {
		return nil
	}
	return append([]driver.Graph(nil), unsafe.Slice((*driver.Graph)(ptr), c.Size)...)
}

// rawNodes returns the handles of nodes, which must be live.
func rawNodes(nodes []*Node) ([]driver.GraphNode, error) {
	out := make([]driver.GraphNode, len(nodes))
	for i, n := range nodes {
		if n == nil || n.raw == 0 {
			return nil, errors.New("cudagraph: nil dependency node")
		}
		out[i] = n.raw
	}
	return out, nil
}
