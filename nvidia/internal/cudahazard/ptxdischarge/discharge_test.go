package ptxdischarge

import (
	"context"
	"math"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
	"github.com/tmc/lib/nvidia/x/host/equiv"
)

// z3 returns the solver for tests. Without z3 the tests skip, unless
// PTXDISCHARGE_Z3 names a binary, in which case its absence fails them.
func z3(t *testing.T) equiv.Solver {
	t.Helper()
	path := os.Getenv("PTXDISCHARGE_Z3")
	if path == "" {
		var err error
		if path, err = exec.LookPath("z3"); err != nil {
			t.Skip("z3 not found; set PTXDISCHARGE_Z3 or put z3 on PATH")
		}
	} else if _, err := os.Stat(path); err != nil {
		t.Fatalf("PTXDISCHARGE_Z3: %v", err)
	}
	return &equiv.Z3{Path: path, Timeout: 30 * time.Second}
}

// The fixtures index a 64-bit base with a 32-bit product that a zero
// extension carries to the address, so the limit is 2^32-1.
const header = ".version 8.3\n.target sm_90\n.address_size 64\n"

// pack is ctaid.y*64*mn, after DeepGEMM #490's pack kernel.
const pack = `.visible .entry pack(.param .u64 pack_param_0, .param .u32 pack_param_1) {
.reg .b32 %r<6>;
.reg .b64 %rd<4>;
ld.param.u64 %rd0, [pack_param_0];
ld.param.u32 %r0, [pack_param_1];
mov.u32 %r1, %ctaid.y;
shl.b32 %r2, %r1, 6;
mul.lo.s32 %r3, %r2, %r0;
cvt.u64.u32 %rd1, %r3;
shl.b64 %rd1, %rd1, 2;
add.s64 %rd2, %rd0, %rd1;
ld.global.u32 %r4, [%rd2];
ret;
}
`

// row is ctaid.x*n: its bound rounds ctaid.x up to nctaid.x.
const row = `.visible .entry row(.param .u64 row_param_0, .param .u32 row_param_1) {
.reg .b32 %r<6>;
.reg .b64 %rd<4>;
ld.param.u64 %rd0, [row_param_0];
ld.param.u32 %r0, [row_param_1];
mov.u32 %r1, %ctaid.x;
mul.lo.s32 %r3, %r1, %r0;
cvt.u64.u32 %rd1, %r3;
add.s64 %rd2, %rd0, %rd1;
ld.global.u8 %r4, [%rd2];
ret;
}
`

// below is (ctaid.x-1000)*n, carried by a signed widening: with few
// blocks it is never above the limit, but it can be far below -2^31.
const below = `.visible .entry below(.param .u64 below_param_0, .param .u32 below_param_1) {
.reg .b32 %r<6>;
.reg .b64 %rd<4>;
ld.param.u64 %rd0, [below_param_0];
ld.param.u32 %r0, [below_param_1];
mov.u32 %r1, %ctaid.x;
add.s32 %r2, %r1, -1000;
mul.lo.s32 %r3, %r2, %r0;
cvt.s64.s32 %rd1, %r3;
add.s64 %rd2, %rd0, %rd1;
ld.global.u8 %r4, [%rd2];
ret;
}
`

// loaded multiplies by a value loaded from global memory.
const loaded = `.visible .entry loaded(.param .u64 loaded_param_0) {
.reg .b32 %r<6>;
.reg .b64 %rd<4>;
ld.param.u64 %rd0, [loaded_param_0];
ld.global.u32 %r0, [%rd0];
mov.u32 %r1, %ctaid.x;
mul.lo.s32 %r3, %r1, %r0;
cvt.u64.u32 %rd1, %r3;
add.s64 %rd2, %rd0, %rd1;
ld.global.u8 %r4, [%rd2];
ret;
}
`

// wide is pack fixed as DeepGEMM fixed it: a 64-bit product.
const wide = `.visible .entry wide(.param .u64 wide_param_0, .param .u32 wide_param_1) {
.reg .b32 %r<6>;
.reg .b64 %rd<4>;
ld.param.u64 %rd0, [wide_param_0];
ld.param.u32 %r0, [wide_param_1];
mov.u32 %r1, %ctaid.y;
shl.b32 %r2, %r1, 6;
mul.wide.u32 %rd1, %r2, %r0;
shl.b64 %rd1, %rd1, 2;
add.s64 %rd2, %rd0, %rd1;
ld.global.u32 %r4, [%rd2];
ret;
}
`

func contract(params map[string]ptxhazard.Interval, gridX, gridY ptxhazard.Interval, products ...ptxhazard.Product) *ptxhazard.Contract {
	k := ptxhazard.DefaultContract()
	k.Params = params
	if gridX.Hi != 0 {
		k.Grid[0] = gridX
	}
	if gridY.Hi != 0 {
		k.Grid[1] = gridY
	}
	k.Products = products
	return k
}

func TestCheck(t *testing.T) {
	s := z3(t)
	const mn = "p1"
	small := ptxhazard.Interval{Lo: 1, Hi: 1 << 16}
	for _, tt := range []struct {
		name   string
		src    string
		k      *ptxhazard.Contract
		want   Verdict
		reason string // substring of the site's reason
	}{
		{"pack/default", pack, nil, Counterexample, ""},
		{"pack/bounded", pack, contract(map[string]ptxhazard.Interval{mn: small}, ptxhazard.Interval{}, ptxhazard.Interval{Lo: 1, Hi: 64}), Proved, ""},
		{"pack/product", pack, contract(nil, ptxhazard.Interval{}, ptxhazard.Interval{},
			ptxhazard.Product{Terms: []string{"nctaid.y", mn}, Max: 1 << 20}), Proved, ""},
		{"pack/unsat-contract", pack, contract(map[string]ptxhazard.Interval{mn: small}, ptxhazard.Interval{}, ptxhazard.Interval{},
			ptxhazard.Product{Terms: []string{"nctaid.y", mn}, Max: 0}), Unknown, "contract unsat"},
		// nctaid.x*n <= 2^32 holds, so the bound breaks only at
		// nctaid.x*n = 2^32, where the largest index (nctaid.x-1)*n
		// still fits: the counterexample does not replay.
		{"row/spurious", row, contract(map[string]ptxhazard.Interval{mn: {Lo: 1, Hi: 1 << 17}}, ptxhazard.Interval{Lo: 1, Hi: 1 << 17}, ptxhazard.Interval{},
			ptxhazard.Product{Terms: []string{"nctaid.x", mn}, Max: 1 << 32}), Unknown, "spurious"},
		{"below", below, contract(nil, ptxhazard.Interval{Lo: 1, Hi: 1000}, ptxhazard.Interval{}), Unknown, "lower bound"},
		{"loaded", loaded, nil, Unknown, "unranged"},
		{"wide", wide, nil, NoSites, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c := &Checker{Solver: s, Contract: func(string) *ptxhazard.Contract { return tt.k }}
			krs, err := c.Check(context.Background(), []byte(header+tt.src), nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(krs) != 1 {
				t.Fatalf("got %d kernels, want 1", len(krs))
			}
			kr := krs[0]
			if kr.Verdict != tt.want {
				t.Fatalf("verdict %v, want %v; sites %+v", kr.Verdict, tt.want, kr.Sites)
			}
			if tt.want == NoSites {
				return
			}
			if len(kr.Sites) != 1 {
				t.Fatalf("got %d sites, want 1", len(kr.Sites))
			}
			r := kr.Sites[0]
			if !strings.Contains(r.Reason, tt.reason) {
				t.Errorf("reason %q, want %q", r.Reason, tt.reason)
			}
			if r.Verdict == Counterexample {
				// The counterexample replays: pinned to the model,
				// the range pass's range passes the limit.
				if r.Replay.Hi <= r.Site.Bound || r.Value <= r.Site.Bound {
					t.Errorf("counterexample %v: bound %d, replay %v, limit %d", r.Model, r.Value, r.Replay, r.Site.Bound)
				}
				f, err := ptxhazard.CheckRangesEntry([]byte(header+tt.src), kr.Function, Pin(kr.Contract, r.Model))
				if err != nil {
					t.Fatal(err)
				}
				if f.Sites[0].Range.Hi <= math.MaxUint32 {
					t.Errorf("replay at %v gives %v, within 2^32", r.Model, f.Sites[0].Range)
				}
			}
		})
	}
}

// TestContractMutation drops each bound of a contract that proves pack
// and checks that the proof no longer stands without the bounds it
// needs: either the parameter bound or the grid bound, but not both, may
// go.
func TestContractMutation(t *testing.T) {
	s := z3(t)
	full := func() *ptxhazard.Contract {
		return contract(map[string]ptxhazard.Interval{"p1": {Lo: 1, Hi: 1 << 16}}, ptxhazard.Interval{}, ptxhazard.Interval{Lo: 1, Hi: 64})
	}
	verdict := func(k *ptxhazard.Contract) Verdict {
		c := &Checker{Solver: s, Contract: func(string) *ptxhazard.Contract { return k }}
		krs, err := c.Check(context.Background(), []byte(header+pack), nil)
		if err != nil {
			t.Fatal(err)
		}
		return krs[0].Verdict
	}
	if v := verdict(full()); v != Proved {
		t.Fatalf("full contract: %v, want PROVED", v)
	}
	noParam := full()
	delete(noParam.Params, "p1")
	noGrid := full()
	noGrid.Grid[1] = ptxhazard.DefaultContract().Grid[1]
	for name, k := range map[string]*ptxhazard.Contract{"drop p1": noParam, "drop nctaid.y": noGrid} {
		if v := verdict(k); v != Counterexample {
			t.Errorf("%s: %v, want COUNTEREXAMPLE", name, v)
		}
	}
}

// saturating answers the first satisfiable query with a model whose every
// value is 2^31-1, which drives the range pass to saturation on replay,
// and passes the rest to z3.
type saturating struct {
	equiv.Solver
	done bool
}

func (s *saturating) Solve(ctx context.Context, q *equiv.Query) (*equiv.Result, error) {
	res, err := s.Solver.Solve(ctx, q)
	if err != nil || s.done || res.Status != equiv.Sat || len(q.Values) == 0 {
		return res, err
	}
	s.done = true
	vals := make([]uint64, len(q.Values))
	for i := range vals {
		vals[i] = math.MaxInt32
	}
	return &equiv.Result{Status: equiv.Sat, Values: vals}, nil
}

// TestSaturatedReplay checks that a model which saturates the range pass
// on replay is replaced by one with a small bound, so the counterexample
// still stands.
func TestSaturatedReplay(t *testing.T) {
	c := &Checker{Solver: &saturating{Solver: z3(t)}, Contract: func(string) *ptxhazard.Contract { return nil }}
	krs, err := c.Check(context.Background(), []byte(header+pack), nil)
	if err != nil {
		t.Fatal(err)
	}
	r := krs[0].Sites[0]
	if r.Verdict != Counterexample {
		t.Fatalf("verdict %v (%s), want COUNTEREXAMPLE", r.Verdict, r.Reason)
	}
	if r.Value > smallCex {
		t.Errorf("bound %d at %v, want at most %d", r.Value, r.Model, smallCex)
	}
}

// scaled is p1*65536 carried to the address by a zero extension: it fits
// in 2^32-1 exactly when p1 <= 65535.
const scaled = `.visible .entry scaled(.param .u64 scaled_param_0, .param .u32 scaled_param_1) {
.reg .b32 %r<6>;
.reg .b64 %rd<4>;
ld.param.u64 %rd0, [scaled_param_0];
ld.param.u32 %r0, [scaled_param_1];
mul.lo.s32 %r3, %r0, 65536;
cvt.u64.u32 %rd1, %r3;
add.s64 %rd2, %rd0, %rd1;
ld.global.u8 %r4, [%rd2];
ret;
}
`

// TestContractEdge holds scaled to p1 <= Hi on both sides of the edge:
// PROVED at Hi = 65535 and COUNTEREXAMPLE at 65536, with p1 = 65536 and
// a replay past the limit. The solver must see the contract's interval
// exactly: a narrower one proves the unsafe contract, a wider one refutes
// the safe one.
func TestContractEdge(t *testing.T) {
	s := z3(t)
	for _, tt := range []struct {
		hi   int64
		want Verdict
	}{
		{65535, Proved},
		{65536, Counterexample},
	} {
		k := contract(map[string]ptxhazard.Interval{"p1": {Lo: 0, Hi: tt.hi}}, ptxhazard.Interval{}, ptxhazard.Interval{})
		c := &Checker{Solver: s, Contract: func(string) *ptxhazard.Contract { return k }}
		krs, err := c.Check(context.Background(), []byte(header+scaled), nil)
		if err != nil {
			t.Fatal(err)
		}
		if len(krs) != 1 || len(krs[0].Sites) != 1 {
			t.Fatalf("p1 <= %d: got %+v, want one kernel with one site", tt.hi, krs)
		}
		r := krs[0].Sites[0]
		if r.Verdict != tt.want || krs[0].Verdict != tt.want {
			t.Fatalf("p1 <= %d: site %v, kernel %v (%s), want %v", tt.hi, r.Verdict, krs[0].Verdict, r.Reason, tt.want)
		}
		if tt.want != Counterexample {
			continue
		}
		if r.Model["p1"] != tt.hi {
			t.Errorf("p1 <= %d: model %v, want p1 = %d", tt.hi, r.Model, tt.hi)
		}
		if r.Replay.Hi <= math.MaxUint32 {
			t.Errorf("p1 <= %d: replay %v, want past %d", tt.hi, r.Replay, uint64(math.MaxUint32))
		}
	}
}
