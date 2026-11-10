package cudahotswap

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
	"github.com/tmc/lib/nvidia/x/cudaadmit"
	"github.com/tmc/lib/nvidia/x/cudagraph"
)

// pointClause is registered once with cudaadmit.Default. It records the
// admission points it sees and refuses a subject when refuse says to.
var pointClause struct {
	once   sync.Once
	mu     sync.Mutex
	seen   []string
	refuse atomic.Pointer[func(cudaadmit.Subject) bool]
}

func registerPointClause(t *testing.T, refuse func(cudaadmit.Subject) bool) {
	t.Helper()
	pointClause.once.Do(func() {
		err := cudaadmit.Register(cudaadmit.Func{Name: "test-points", Fn: func(s cudaadmit.Subject) error {
			if f := pointClause.refuse.Load(); f != nil {
				pointClause.mu.Lock()
				pointClause.seen = append(pointClause.seen, string(s.Point))
				pointClause.mu.Unlock()
				if (*f)(s) {
					return &cudaadmit.Refusal{Kernel: s.Kernel, Kind: "test-points", Param: -1, Reason: "refused at " + string(s.Point)}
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
// cudaadmit.Default and requires it to run when a kernel is registered
// (load), bound to a graph (bind), and pushed over that binding (load and
// swap), and a refusal at any of them to stop the operation before the
// module loads or the graph changes.
func TestRegisteredClauseRunsAtEveryPoint(t *testing.T) {
	isCandidate := func(s cudaadmit.Subject) bool { return strings.Contains(string(s.Image), "ld.global.nc.v4") }
	tests := []struct {
		name   string
		refuse func(cudaadmit.Subject) bool
		fails  string // the step refused, or "" if none is
	}{
		{"admit everywhere", func(cudaadmit.Subject) bool { return false }, ""},
		{"refuse register load", func(s cudaadmit.Subject) bool { return s.Point == cudaadmit.Load && !isCandidate(s) }, "register"},
		{"refuse bind", func(s cudaadmit.Subject) bool { return s.Point == cudaadmit.Bind }, "bind"},
		{"refuse push load", func(s cudaadmit.Subject) bool { return s.Point == cudaadmit.Load && isCandidate(s) }, "push"},
		{"refuse swap", func(s cudaadmit.Subject) bool { return s.Point == cudaadmit.Swap }, "push"},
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
				var ref *cudaadmit.Refusal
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
			s.graphs.ops.patch = func(_ *cudagraph.Exec, _ *cudagraph.Node, fn driver.Function, _ driver.Dim3, _ []any) error {
				installed = append(installed, fn)
				return nil
			}
			args := []any{contractSlice{allocation, 512}, contractSlice{output, 1024}, uint32(512)}
			_, err = s.RegisterGraph(context.Background(), "kernel", new(cudagraph.Exec), new(cudagraph.Node), new(cuda.Stream), driver.Dims(1, 1, 1), args...)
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
