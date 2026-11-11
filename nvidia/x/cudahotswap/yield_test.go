package cudahotswap

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaadmit"
	"github.com/tmc/lib/nvidia/x/cudaptx"
)

// yieldPTX returns the background tile kernels of cudaptx's yield.cu
// fixture, compiled by nvcc 13.5 for sm_121a. Each takes (out, pad,
// progress, yield); the flag is parameter 3.
func yieldPTX(t *testing.T) string {
	t.Helper()
	data, err := os.ReadFile("../cudaptx/testdata/yield.sm121a.ptx")
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func TestDeriveYield(t *testing.T) {
	ptx := yieldPTX(t)
	for _, tt := range []struct {
		kernel string
		flag   int
		stops  int
		maxRun int64 // 0: refused with ErrUnboundedRun
	}{
		{"tile_counted", 3, 1, 10015},
		{"tile_two_stops", 3, 2, 5012},
		{"tile_no_flag", 3, 0, 0},
		// The flag is read with a weak load, hoisted out of the loop.
		{"tile_weak_flag", 3, 0, 0},
		{"tile_runtime", 3, 0, 0},
		// The loop polls a ready word until a %globaltimer deadline: the
		// stepwait shape, bounded in time but not in instructions.
		{"tile_clock_wait", 3, 0, 0},
		// Parameter 0 is written, never read: no stop points, and the
		// tile loop never ends a run.
		{"tile_counted", 0, 0, 0},
	} {
		t.Run(tt.kernel, func(t *testing.T) {
			y, err := DeriveYield(ptx, tt.kernel, tt.flag)
			if tt.maxRun == 0 {
				if !errors.Is(err, cudaptx.ErrUnboundedRun) {
					t.Fatalf("DeriveYield = %+v, %v; want ErrUnboundedRun", y, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			want := YieldClause{Param: tt.flag, StopPoints: tt.stops, MaxRun: tt.maxRun, Derived: true}
			if y != want {
				t.Fatalf("DeriveYield = %+v, want %+v", y, want)
			}
		})
	}
	if _, err := DeriveYield(ptx, "tile_counted", 4); err == nil || errors.Is(err, cudaptx.ErrUnboundedRun) {
		t.Fatalf("DeriveYield with no parameter 4 = %v, want a setup error", err)
	}
}

func TestRequireYield(t *testing.T) {
	ptx := yieldPTX(t)
	c := Contract{Kernel: "tile_counted"}
	for _, tt := range []struct {
		name string
		want *YieldClause
		ok   bool
	}{
		{"none", nil, true},
		{"within bound", &YieldClause{Param: 3, MaxRun: 20000}, true},
		{"exact bound", &YieldClause{Param: 3, MaxRun: 10015, StopPoints: 1}, true},
		{"bound too tight", &YieldClause{Param: 3, MaxRun: 10014}, false},
		{"too few stops", &YieldClause{Param: 3, StopPoints: 2}, false},
		{"wrong flag", &YieldClause{Param: 1}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := c.requireYield(ptx, tt.want)
			if !tt.ok {
				var r *cudaadmit.Refusal
				if !errors.As(err, &r) || r.Kind != "yield" || r.Param != tt.want.Param {
					t.Fatalf("requireYield = %v, want a yield refusal", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if tt.want == nil {
				if got.Yield != nil {
					t.Fatalf("Yield = %+v with nothing declared", got.Yield)
				}
				return
			}
			if got.Yield == nil || !got.Yield.Derived || got.Yield.MaxRun != 10015 {
				t.Fatalf("Yield = %+v, want the derived clause", got.Yield)
			}
		})
	}
}

// TestPushRefusesUnboundedYield pushes background tiles under a declared
// yield bound. A candidate that dropped its flag read is refused before
// it is loaded; one that reads the flag more often is published.
func TestPushRefusesUnboundedYield(t *testing.T) {
	ptx := yieldPTX(t)
	declared := Contract{Yield: &YieldClause{Param: 3, MaxRun: 20000}}
	for _, tt := range []struct {
		entry  string
		ok     bool
		reason string
	}{
		{"tile_two_stops", true, ""},
		{"tile_no_flag", false, "not bounded"},
		// The weak flag load is hoisted: the tile loop reads no flag.
		{"tile_weak_flag", false, "no proven trip count"},
	} {
		t.Run(tt.entry, func(t *testing.T) {
			entry := "tile_counted"
			l := &serviceLoader{kernel: &serviceKernel{raw: 1}}
			l.compile = func(context.Context, Source) (*Compilation, error) {
				return &Compilation{Entry: entry, PTX: ptx}, nil
			}
			s, leases := testService(t, l)
			if _, err := s.Register(context.Background(), "tile", Source{Code: "original", Entry: entry, Contract: declared}, "original"); err != nil {
				t.Fatal(err)
			}
			if _, err := s.SetCheck("tile", CheckConfig{Checker: func(context.Context, State) error { return nil }}, "check"); err != nil {
				t.Fatal(err)
			}
			entry = tt.entry
			l.kernel = &serviceKernel{raw: 2}
			loads, held := l.loads, len(*leases)
			result, err := s.Push(context.Background(), "tile", Source{Code: "candidate", Entry: entry, Contract: declared}, "candidate")
			if tt.ok {
				if err != nil || !result.Published {
					t.Fatalf("push: %+v, %v", result, err)
				}
			} else {
				var r *cudaadmit.Refusal
				if !errors.As(err, &r) || r.Kind != "yield" || !strings.Contains(r.Reason, tt.reason) || result.Published ||
					result.Report.Outcome != OutcomeContractViolation || l.loads != loads || len(*leases) != held {
					t.Fatalf("push = %v, outcome %s, loads +%d; want a yield refusal before load", err, result.Report.Outcome, l.loads-loads)
				}
			}
			if err := s.Close(context.Background()); err != nil {
				t.Fatal(err)
			}
		})
	}
}

// TestDeriveYieldWeakLoad checks that a weak load of the flag is not a stop
// point even inside the loop: nvcc hoists one (tile_weak_flag), and nothing
// stops another compiler or a hand-written kernel from caching it.
func TestDeriveYieldWeakLoad(t *testing.T) {
	const tmpl = `.version 9.5
.target sm_121a
.address_size 64
.visible .entry tile(.param .u64 tile_param_0)
{
	.reg .pred %p<3>;
	.reg .b32 %r<4>;
	.reg .b64 %rd<3>;
	ld.param.u64 %rd1, [tile_param_0];
	cvta.to.global.u64 %rd2, %rd1;
TILE:
	LOAD %r2, [%rd2];
	setp.eq.s32 %p2, %r2, 0;
	@%p2 bra TILE;
	ret;
}`
	for _, tt := range []struct {
		load string
		ok   bool
	}{
		{"ld.volatile.global.u32", true},
		{"ld.relaxed.gpu.global.u32", true},
		{"ld.acquire.gpu.global.u32", true},
		{"ld.global.u32", false},
		{"ld.global.nc.u32", false},
	} {
		t.Run(tt.load, func(t *testing.T) {
			ptx := strings.Replace(tmpl, "LOAD", tt.load, 1)
			y, err := DeriveYield(ptx, "tile", 0)
			if tt.ok {
				if err != nil || y.StopPoints != 1 || y.MaxRun != 3 {
					t.Fatalf("DeriveYield = %+v, %v; want 1 stop point, runs of 3 (ld.param, cvta, the read; or setp, bra, the read)", y, err)
				}
				return
			}
			if !errors.Is(err, cudaptx.ErrUnboundedRun) {
				t.Fatalf("DeriveYield = %+v, %v; want ErrUnboundedRun", y, err)
			}
		})
	}
}

// TestRegisterRefusesUnboundedYield checks the declared yield bound on the
// original kernel too, not only on candidates.
func TestRegisterRefusesUnboundedYield(t *testing.T) {
	ptx := yieldPTX(t)
	l := &serviceLoader{kernel: &serviceKernel{raw: 1}}
	l.compile = func(context.Context, Source) (*Compilation, error) {
		return &Compilation{Entry: "tile_no_flag", PTX: ptx}, nil
	}
	s, _ := testService(t, l)
	declared := Contract{Yield: &YieldClause{Param: 3}}
	_, err := s.Register(context.Background(), "tile", Source{Code: "original", Entry: "tile_no_flag", Contract: declared}, "original")
	var r *cudaadmit.Refusal
	if !errors.As(err, &r) || r.Kind != "yield" || l.loads != 0 {
		t.Fatalf("Register = %v, loads %d; want a yield refusal before load", err, l.loads)
	}
	if err := s.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
}
