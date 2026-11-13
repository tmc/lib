package cudagraph

import (
	"errors"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
)

func TestCheckConditional(t *testing.T) {
	for _, tt := range []struct {
		name string
		typ  ConditionalType
		size int
		ok   bool
	}{
		{"while", ConditionalWhile, 1, true},
		{"while two", ConditionalWhile, 2, false},
		{"while none", ConditionalWhile, 0, false},
		{"if", ConditionalIf, 1, true},
		{"if else", ConditionalIf, 2, true},
		{"if three", ConditionalIf, 3, false},
		{"switch", ConditionalSwitch, 5, true},
		{"switch none", ConditionalSwitch, 0, false},
		{"unknown", ConditionalType(9), 1, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if err := checkConditional(tt.typ, tt.size); (err == nil) != tt.ok {
				t.Errorf("checkConditional(%v, %d) = %v, want ok %v", tt.typ, tt.size, err, tt.ok)
			}
		})
	}
}

// TestConditionalParamsLayout checks the conditional member of
// CUgraphNodeParams against CUDA_CONDITIONAL_NODE_PARAMS: handle, type,
// size, phGraph_out, ctx; 32 bytes after the node type and its reserved
// words.
func TestConditionalParamsLayout(t *testing.T) {
	var c driver.ConditionalNodeParams
	for _, f := range []struct {
		name      string
		off, want uintptr
	}{
		{"handle", unsafe.Offsetof(c.Handle), 0},
		{"type", unsafe.Offsetof(c.Type), 8},
		{"size", unsafe.Offsetof(c.Size), 12},
		{"phGraph_out", unsafe.Offsetof(c.PhGraphOut), 16},
		{"ctx", unsafe.Offsetof(c.Ctx), 24},
	} {
		if f.off != f.want {
			t.Errorf("offset of %s = %d, want %d", f.name, f.off, f.want)
		}
	}
	if s := unsafe.Sizeof(c); s != 32 {
		t.Errorf("CUDA_CONDITIONAL_NODE_PARAMS is %d bytes, want 32", s)
	}
	var p driver.GraphNodeParams
	if off := uintptr(unsafe.Pointer(p.Conditional())) - uintptr(unsafe.Pointer(&p)); off != 16 {
		t.Errorf("the union of CUgraphNodeParams is at byte %d, want 16", off)
	}
}

func TestConditionalParams(t *testing.T) {
	p := conditionalParams(ConditionalWhile, 0xabc, 1, driver.Context(0x1234))
	if p.Type != driver.GraphNodeTypeConditional {
		t.Errorf("node type %v, want conditional", p.Type)
	}
	c := p.Conditional()
	if c.Handle != 0xabc || c.Type != ConditionalWhile || c.Size != 1 || c.Ctx != 0x1234 || c.PhGraphOut != 0 {
		t.Errorf("conditional params = %+v", *c)
	}
	// Every byte past the conditional member is zero, as cuGraphAddNode
	// requires.
	raw := unsafe.Slice((*byte)(unsafe.Pointer(&p)), unsafe.Sizeof(p))
	for i := 16 + 32; i < len(raw); i++ {
		if raw[i] != 0 {
			t.Fatalf("byte %d of the node params is %#x, want 0", i, raw[i])
		}
	}
}

// TestConditionalBodies reads the bodies through phGraph_out as the
// driver leaves it: a pointer to its own array of graphs.
func TestConditionalBodies(t *testing.T) {
	owned := []driver.Graph{0x10, 0x20}
	p := conditionalParams(ConditionalIf, 1, 2, 0)
	c := p.Conditional()
	*(*unsafe.Pointer)(unsafe.Pointer(&c.PhGraphOut)) = unsafe.Pointer(&owned[0])
	got := conditionalBodies(&p)
	if len(got) != 2 || got[0] != 0x10 || got[1] != 0x20 {
		t.Fatalf("conditionalBodies = %v, want [0x10 0x20]", got)
	}
	owned[0] = 0x30 // the result is a copy
	if got[0] != 0x10 {
		t.Error("conditionalBodies aliases the driver's array")
	}
	empty := conditionalParams(ConditionalWhile, 1, 1, 0)
	if got := conditionalBodies(&empty); got != nil {
		t.Errorf("conditionalBodies with no array = %v, want nil", got)
	}
}

func TestConditionalClosedGraph(t *testing.T) {
	var g *Graph
	if _, err := g.ConditionalHandle(1, true); err == nil {
		t.Error("ConditionalHandle on a nil graph returned no error")
	}
	if _, _, err := g.AddWhile(1); err == nil {
		t.Error("AddWhile on a nil graph returned no error")
	}
	if err := CaptureTo(nil, &Graph{raw: 1}, driver.StreamCaptureModeGlobal, func() {}); err == nil {
		t.Error("CaptureTo with a nil stream returned no error")
	}
	live := &Graph{raw: 1}
	if _, _, err := live.AddConditional(ConditionalWhile, 1, 2); err == nil || !strings.Contains(err.Error(), "WHILE") {
		t.Errorf("AddConditional of a WHILE node with 2 bodies: %v", err)
	}
	if _, _, err := live.AddWhile(1, nil); err == nil {
		t.Error("AddWhile with a nil dependency returned no error")
	}
}

// TestBodyOwnership checks that a body is the node's: Destroy leaves it,
// Instantiate refuses it, and its parent's executables keep its launch
// arguments.
func TestBodyOwnership(t *testing.T) {
	body := &Graph{raw: 7, body: true}
	if err := body.Destroy(); err != nil || body.raw != 7 {
		t.Errorf("Destroy of a body = %v, raw %#x; want nil and the body kept", err, body.raw)
	}
	// Without the check, Instantiate fails in the driver, or on a host
	// with none in loading it: the error must name the body.
	if _, err := body.Instantiate(); err == nil || !strings.Contains(err.Error(), "body cannot be instantiated") {
		t.Errorf("Instantiate of a body = %v, want the body refused", err)
	}
	a, b := &launchArgs{}, &launchArgs{}
	body.retained = []*launchArgs{b}
	nested := &Graph{raw: 8, body: true, retained: []*launchArgs{a}}
	body.bodies = []*Graph{nested}
	parent := &Graph{raw: 9, bodies: []*Graph{body}}
	got := parent.launchStorage()
	if len(got) != 2 || got[0] != b || got[1] != a {
		t.Errorf("launchStorage = %v, want the body's then the nested body's", got)
	}
}

func TestCaptureTo(t *testing.T) {
	run := func(fn func() error) error { return fn() }
	var calls []string
	begin := func() error { calls = append(calls, "begin"); return nil }
	fn := func() { calls = append(calls, "fn") }
	if err := captureTo(run, 5, begin, func() (driver.Graph, error) { calls = append(calls, "end"); return 5, nil }, fn); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(calls, " "); got != "begin fn end" {
		t.Errorf("calls = %q", got)
	}
	err := captureTo(run, 5, begin, func() (driver.Graph, error) { return 6, nil }, fn)
	if err == nil || !strings.Contains(err.Error(), "not 0x5") {
		t.Errorf("capture ending in another graph: %v", err)
	}
	failed := errors.New("boom")
	err = captureTo(run, 5, func() error { return failed }, nil, fn)
	if !errors.Is(err, failed) {
		t.Errorf("failed begin: %v", err)
	}
}
