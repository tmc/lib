package hotswap

import (
	"context"
	"errors"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

// pointClause is registered once with kernel.Default. It records the
// admission points it sees and refuses a subject when refuse says to.
var pointClause struct {
	once   sync.Once
	mu     sync.Mutex
	seen   []string
	refuse atomic.Pointer[func(kernel.Subject) bool]
}

func registerPointClause(t *testing.T, refuse func(kernel.Subject) bool) {
	t.Helper()
	pointClause.once.Do(func() {
		err := kernel.Register(kernel.Func{Name: "test-points", Fn: func(s kernel.Subject) error {
			if f := pointClause.refuse.Load(); f != nil {
				pointClause.mu.Lock()
				pointClause.seen = append(pointClause.seen, string(s.Point))
				pointClause.mu.Unlock()
				if (*f)(s) {
					return &kernel.Refusal{Kernel: s.Kernel, Kind: "test-points", Param: -1, Reason: "refused at " + string(s.Point)}
				}
			}
			return nil
		}})
		if err != nil {
			t.Fatal(err)
		}
	})
	pointClause.mu.Lock()
	pointClause.seen = nil
	pointClause.mu.Unlock()
	pointClause.refuse.Store(&refuse)
	t.Cleanup(func() { pointClause.refuse.Store(nil) })
}

// TestRegisteredClauseRunsAtEveryPoint registers one clause with
// kernel.Default and requires it to run when a kernel is registered
// (load), bound to a graph (bind), and pushed over that binding (load and
// swap), and a refusal at any of them to stop the operation before the
// module loads or the graph changes.
func TestRegisteredClauseRunsAtEveryPoint(t *testing.T) {
	isCandidate := func(s kernel.Subject) bool { return strings.Contains(string(s.Image), "ld.global.nc.v4") }
	tests := []struct {
		name   string
		refuse func(kernel.Subject) bool
		fails  string // the step refused, or "" if none is
	}{
		{"admit everywhere", func(kernel.Subject) bool { return false }, ""},
		{"refuse register load", func(s kernel.Subject) bool { return s.Point == kernel.Load && !isCandidate(s) }, "register"},
		{"refuse bind", func(s kernel.Subject) bool { return s.Point == kernel.Bind }, "bind"},
		{"refuse push load", func(s kernel.Subject) bool { return s.Point == kernel.Load && isCandidate(s) }, "push"},
		{"refuse swap", func(s kernel.Subject) bool { return s.Point == kernel.Swap }, "push"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			registerPointClause(t, tt.refuse)
			ptx := scalarPTX
			l := &serviceLoader{kernel: &serviceKernel{raw: 1}}
			l.compile = func(context.Context, Source) (*Compilation, error) {
				return &Compilation{Entry: "entry", PTX: ptx}, nil
			}
			s, _ := testService(t, l)
			defer func() {
				if err := s.Close(context.Background()); err != nil {
					t.Fatal(err)
				}
			}()
			refused := func(step string, err error) bool {
				t.Helper()
				var ref *kernel.Refusal
				if tt.fails != step {
					if err != nil {
						t.Fatalf("%s: %v", step, err)
					}
					return false
				}
				if !errors.As(err, &ref) || ref.Kind != "test-points" {
					t.Fatalf("%s = %v, want the registered clause's refusal", step, err)
				}
				return true
			}
			loads := l.loads
			_, err := s.Register(context.Background(), "kernel", Source{Code: "scalar", Entry: "entry"}, "original")
			if refused("register", err) {
				if l.loads != loads {
					t.Fatalf("refused kernel loaded")
				}
				return
			}
			if _, err := s.SetCheck("kernel", CheckConfig{Checker: func(context.Context, State) error { return nil }}, "check"); err != nil {
				t.Fatal(err)
			}
			var installed []driver.Function
			s.graphs.ops.patch = func(_ *graph.Exec, _ *graph.Node, fn driver.Function, _ driver.Dim3, _ []any) error {
				installed = append(installed, fn)
				return nil
			}
			args := []any{contractSlice{allocation, 512}, contractSlice{output, 1024}, uint32(512)}
			_, err = s.RegisterGraph(context.Background(), "kernel", new(graph.Exec), new(graph.Node), new(cuda.Stream), driver.Dims(1, 1, 1), args...)
			if refused("bind", err) {
				if len(installed) != 0 {
					t.Fatalf("refused binding patched the graph: %v", installed)
				}
				return
			}
			ptx = vectorPTX
			l.kernel = &serviceKernel{raw: 2}
			loads = l.loads
			result, err := s.Push(context.Background(), "kernel", Source{Code: "vectorized", Entry: "entry"}, "v4")
			if refused("push", err) {
				if result.Published || result.Report.Outcome != OutcomeContractViolation || l.loads != loads || !slices.Equal(installed, []driver.Function{1}) {
					t.Fatalf("refused push: published=%v outcome=%s loads+%d installed=%v", result.Published, result.Report.Outcome, l.loads-loads, installed)
				}
				return
			}
			if !result.Published || !slices.Equal(installed, []driver.Function{1, 2}) {
				t.Fatalf("push: published=%v installed=%v", result.Published, installed)
			}
			pointClause.mu.Lock()
			seen := slices.Compact(slices.Clone(pointClause.seen))
			pointClause.mu.Unlock()
			if want := []string{"load", "bind", "load", "swap"}; !slices.Equal(seen, want) {
				t.Errorf("clause saw points %q, want %q", seen, want)
			}
		})
	}
}
