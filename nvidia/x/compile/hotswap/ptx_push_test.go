package hotswap

import (
	"context"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/ptxcubin"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/sasslint"
)

const testSwigluDivPTX = `.version 9.0
.target sm_121a
.address_size 64

.visible .entry swiglu_f32(
	.param .u64 act_ptr,
	.param .u64 gate_ptr,
	.param .u64 up_ptr,
	.param .u32 n
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<5>;
	.reg .b64 %rd<12>;
	.reg .f32 %f<10>;

	ld.param.u64 %rd1, [act_ptr];
	ld.param.u64 %rd2, [gate_ptr];
	ld.param.u64 %rd3, [up_ptr];
	ld.param.u32 %r1, [n];

	mov.u32 %r2, %ctaid.x;
	mov.u32 %r3, %ntid.x;
	mov.u32 %r4, %tid.x;
	mad.lo.u32 %r2, %r2, %r3, %r4;
	setp.ge.u32 %p1, %r2, %r1;
	@%p1 bra DONE;

	cvta.to.global.u64 %rd9, %rd1;
	cvta.to.global.u64 %rd10, %rd2;
	cvta.to.global.u64 %rd11, %rd3;
	mul.wide.u32 %rd5, %r2, 4;
	add.s64 %rd6, %rd10, %rd5;
	add.s64 %rd7, %rd11, %rd5;
	add.s64 %rd8, %rd9, %rd5;

	ld.global.f32 %f1, [%rd6];
	ld.global.f32 %f2, [%rd7];
	mul.f32 %f3, %f1, 0fBFB8AA3B;
	ex2.approx.ftz.f32 %f4, %f3;
	add.f32 %f5, %f4, 0f3F800000;
	div.rn.f32 %f6, 0f3F800000, %f5;
	mul.f32 %f7, %f1, %f6;
	mul.f32 %f8, %f7, %f2;
	st.global.f32 [%rd8], %f8;
DONE:
	ret;
}
`

var testSwigluRcpPTX = strings.Replace(
	testSwigluDivPTX,
	"div.rn.f32 %f6, 0f3F800000, %f5;",
	"rcp.approx.ftz.f32 %f6, %f5;",
	1,
)

const testSwigluVec2PTX = `.version 9.0
.target sm_121a
.address_size 64

.visible .entry swiglu_f32(
	.param .u64 act_ptr,
	.param .u64 gate_ptr,
	.param .u64 up_ptr,
	.param .u32 n
)
{
	.reg .b64 %rd<7>;
	.reg .f32 %f<4>;

	ld.param.u64 %rd1, [act_ptr];
	ld.param.u64 %rd2, [gate_ptr];
	ld.param.u64 %rd3, [up_ptr];
	cvta.to.global.u64 %rd4, %rd1;
	cvta.to.global.u64 %rd5, %rd2;
	cvta.to.global.u64 %rd6, %rd3;
	ld.global.v2.f32 {%f0, %f1}, [%rd5];
	ld.global.v2.f32 {%f2, %f3}, [%rd6];
	st.global.v2.f32 [%rd4], {%f0, %f1};
	ret;
}
`

const testSwigluVec4PTX = `.version 9.0
.target sm_121a
.address_size 64

.visible .entry swiglu_f32(
	.param .u64 act_ptr,
	.param .u64 gate_ptr,
	.param .u64 up_ptr,
	.param .u32 n
)
{
	.reg .b64 %rd<7>;
	.reg .f32 %f<8>;

	ld.param.u64 %rd1, [act_ptr];
	ld.param.u64 %rd2, [gate_ptr];
	ld.param.u64 %rd3, [up_ptr];
	cvta.to.global.u64 %rd4, %rd1;
	cvta.to.global.u64 %rd5, %rd2;
	cvta.to.global.u64 %rd6, %rd3;
	ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd5];
	ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd6];
	st.global.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};
	ret;
}
`

const testSwigluBadABIPTX = `.version 9.0
.target sm_121a
.address_size 64

.visible .entry swiglu_f32(
	.param .u64 act_ptr,
	.param .u64 gate_ptr,
	.param .u64 up_ptr,
	.param .f32 scale
)
{
	ret;
}
`

const testYieldUnboundedPTX = `.version 9.0
.target sm_121a
.address_size 64

.visible .entry yield_kernel(
	.param .u64 out_ptr,
	.param .u64 flag_ptr
)
{
	.reg .pred %p1;
	.reg .b32 %r1;
	.reg .b64 %rd1;

	ld.param.u64 %rd1, [flag_ptr];
LOOP:
	ld.global.u32 %r1, [%rd1];
	setp.eq.u32 %p1, %r1, 0;
	@%p1 bra LOOP;
	ret;
}
`

const testYieldBoundedPTX = `.version 9.0
.target sm_121a
.address_size 64

.visible .entry yield_kernel(
	.param .u64 out_ptr,
	.param .u64 flag_ptr
)
{
	.reg .pred %p1;
	.reg .b32 %r1;
	.reg .b64 %rd1;

	ld.param.u64 %rd1, [flag_ptr];
LOOP:
	ld.volatile.global.u32 %r1, [%rd1];
	setp.eq.u32 %p1, %r1, 0;
	@%p1 bra LOOP;
	ret;
}
`

type fakePTXLoader struct {
	nextFn   atomic.Uint64
	compiles atomic.Int32
	loads    atomic.Int32
	compileF func(ctx context.Context, ptx []byte, opt ptxcubin.Options) (*ptxcubin.Result, error)
}

func (l *fakePTXLoader) CompilePTX(ctx context.Context, ptx []byte, opt ptxcubin.Options) (*ptxcubin.Result, error) {
	l.compiles.Add(1)
	if l.compileF != nil {
		return l.compileF(ctx, ptx, opt)
	}
	arch := opt.Arch
	if arch == "" {
		arch = "sm_121a"
	}
	return &ptxcubin.Result{
		CUBIN: append([]byte("SYNTHETIC_CUBIN:"), ptx...),
		Arch:  arch,
		Tool:  ptxcubin.PTXAS,
	}, nil
}

func (l *fakePTXLoader) Compile(ctx context.Context, source Source) (*Compilation, error) {
	cand, err := CandidateFromPTX(ctx, PTXSource{
		PTX:      source.Code,
		Entry:    source.Entry,
		Arch:     "sm_121a",
		Contract: source.Contract,
	}, l)
	if err != nil {
		return nil, err
	}
	return cand.Compilation, nil
}

func (l *fakePTXLoader) Load(_ context.Context, c *Compilation) (Kernel, error) {
	if _, err := c.CUBIN(); err != nil {
		return nil, err
	}
	l.loads.Add(1)
	fn := driver.Function(l.nextFn.Add(1))
	return &fakePTXKernel{fn: fn}, nil
}

type fakePTXKernel struct {
	fn     driver.Function
	closed atomic.Bool
}

func (k *fakePTXKernel) Raw() driver.Function                     { return k.fn }
func (k *fakePTXKernel) Launch(cuda.Config, ...any) error         { return nil }
func (k *fakePTXKernel) Wait(context.Context, *cuda.Stream) error { return nil }
func (k *fakePTXKernel) Close() error                             { k.closed.Store(true); return nil }

func newTestPTXService(t *testing.T) (*Service, *fakePTXLoader, *atomic.Int32) {
	t.Helper()
	loader := &fakePTXLoader{}
	s, err := NewService(loader)
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	var leases atomic.Int32
	s.rawAcquire = func(context.Context, string) (io.Closer, error) {
		leases.Add(1)
		return io.NopCloser(strings.NewReader("")), nil
	}
	ConfigureCubinVet(s, CubinVetConfig{Skip: true})
	t.Cleanup(func() {
		if err := s.Close(context.Background()); err != nil {
			t.Errorf("service Close: %v", err)
		}
	})
	return s, loader, &leases
}

func TestCandidateFromPTX(t *testing.T) {
	ctx := context.Background()
	compiler := PTXCompileFunc(func(_ context.Context, ptx []byte, opt ptxcubin.Options) (*ptxcubin.Result, error) {
		return &ptxcubin.Result{
			CUBIN: append([]byte("ELF_SYNTH:"), ptx...),
			Arch:  opt.Arch,
			Tool:  ptxcubin.PTXAS,
		}, nil
	})

	cand, err := CandidateFromPTX(ctx, PTXSource{
		PTX:   testSwigluVec2PTX,
		Entry: "swiglu_f32",
		Arch:  "sm_121a",
		Contract: Contract{
			Identity: ConfigIdentity{Model: "qwen3", DType: "f32", Bucket: "b1"},
		},
	}, compiler)
	if err != nil {
		t.Fatalf("CandidateFromPTX: %v", err)
	}
	if cand.Arch != "sm_121a" {
		t.Fatalf("Arch = %q, want sm_121a", cand.Arch)
	}
	if len(cand.Signature.Params) != 4 {
		t.Fatalf("Signature params = %d, want 4", len(cand.Signature.Params))
	}
	var got8 int
	for _, cl := range cand.Contract.Alignment {
		if cl.Derived && cl.Bytes == 8 {
			got8++
		}
	}
	if got8 != 3 {
		t.Fatalf("derived 8-byte alignment clauses = %d, want 3 (act, gate, up); clauses=%+v", got8, cand.Contract.Alignment)
	}
	if cand.Contract.Identity.Model != "qwen3" {
		t.Fatalf("Identity = %+v, want Model=qwen3", cand.Contract.Identity)
	}
	if cubin, err := cand.Compilation.CUBIN(); err != nil || len(cubin) == 0 {
		t.Fatalf("Compilation.CUBIN() = (%d bytes, %v), want non-empty", len(cubin), err)
	}

	// Unproved 16-byte v4.f32 register access is caught by static PTX check.
	if _, err := CandidateFromPTX(ctx, PTXSource{
		PTX:   testSwigluVec4PTX,
		Entry: "swiglu_f32",
		Arch:  "sm_121a",
	}, compiler); err == nil || !strings.Contains(err.Error(), "16-byte alignment") {
		t.Fatalf("unproved v4.f32 error = %v, want 16-byte alignment static check refusal", err)
	}

	// Bounded yield succeeds; unbounded yield is refused.
	yCand, err := CandidateFromPTX(ctx, PTXSource{
		PTX:   testYieldBoundedPTX,
		Entry: "yield_kernel",
		Arch:  "sm_121a",
		Contract: Contract{
			Yield: &YieldClause{Param: 1, StopPoints: 1, MaxRun: 16},
		},
	}, compiler)
	if err != nil {
		t.Fatalf("CandidateFromPTX bounded yield: %v", err)
	}
	if yCand.Contract.Yield == nil || !yCand.Contract.Yield.Derived || yCand.Contract.Yield.StopPoints < 1 {
		t.Fatalf("derived Yield = %+v, want Derived=true StopPoints>=1", yCand.Contract.Yield)
	}

	_, err = CandidateFromPTX(ctx, PTXSource{
		PTX:   testYieldUnboundedPTX,
		Entry: "yield_kernel",
		Arch:  "sm_121a",
		Contract: Contract{
			Yield: &YieldClause{Param: 1, StopPoints: 1, MaxRun: 16},
		},
	}, compiler)
	var ref *kernel.Refusal
	if !errors.As(err, &ref) || ref.Kind != "yield" {
		t.Fatalf("unbounded yield error = %v, want *kernel.Refusal(Kind=yield)", err)
	}
}

func TestPushPTXHappyPath(t *testing.T) {
	ctx := context.Background()
	s, _, leases := newTestPTXService(t)

	reg, err := s.Register(ctx, "swiglu", Source{Code: testSwigluDivPTX, Entry: "swiglu_f32"}, "baseline-div")
	if err != nil {
		t.Fatalf("Register: %v", err)
	}
	if _, err := s.SetCheck("swiglu", CheckConfig{
		Checker: func(context.Context, State) error { return nil },
	}, "enable-check"); err != nil {
		t.Fatalf("SetCheck: %v", err)
	}

	beforeLeases := leases.Load()
	res, err := s.PushPTX(ctx, "swiglu", PTXSource{
		PTX:   testSwigluRcpPTX,
		Entry: "swiglu_f32",
		Arch:  "sm_121a",
	}, "patch-rcp")
	if err != nil {
		t.Fatalf("PushPTX: %v", err)
	}
	if !res.Published || res.RolledBack {
		t.Fatalf("PushResult Published=%v RolledBack=%v, want true/false", res.Published, res.RolledBack)
	}
	if res.State.Generation != reg.Generation+1 {
		t.Fatalf("Generation = %d, want %d", res.State.Generation, reg.Generation+1)
	}
	if leases.Load() != beforeLeases+1 {
		t.Fatalf("leases acquired = %d, want +1", leases.Load()-beforeLeases)
	}
}

func TestPushPTXRejectsBadABI(t *testing.T) {
	ctx := context.Background()
	s, _, leases := newTestPTXService(t)

	reg, err := s.Register(ctx, "swiglu", Source{Code: testSwigluDivPTX, Entry: "swiglu_f32"}, "baseline-div")
	if err != nil {
		t.Fatalf("Register: %v", err)
	}
	if _, err := s.SetCheck("swiglu", CheckConfig{
		Checker: func(context.Context, State) error { return nil },
	}, "enable-check"); err != nil {
		t.Fatalf("SetCheck: %v", err)
	}

	beforeLeases := leases.Load()
	res, err := s.PushPTX(ctx, "swiglu", PTXSource{
		PTX:   testSwigluBadABIPTX,
		Entry: "swiglu_f32",
		Arch:  "sm_121a",
	}, "bad-abi")
	var abiErr *ABIError
	if !errors.As(err, &abiErr) {
		t.Fatalf("PushPTX bad ABI err = %v, want *ABIError", err)
	}
	if res == nil || res.Published {
		t.Fatalf("bad ABI candidate was published: %+v", res)
	}
	if leases.Load() != beforeLeases {
		t.Fatalf("bad ABI acquired GPU lease: before=%d after=%d", beforeLeases, leases.Load())
	}
	cur, err := s.Status("swiglu")
	if err != nil || cur.Generation != reg.Generation || cur.Version != reg.Version {
		t.Fatalf("active generation disturbed: got %+v (err=%v), want gen=%d ver=%d", cur, err, reg.Generation, reg.Version)
	}
}

func TestPushPTXRejectsMisalignedVectorContract(t *testing.T) {
	ctx := context.Background()
	s, _, leases := newTestPTXService(t)
	s.graphs.ops.patch = func(*graph.Exec, *graph.Node, driver.Function, driver.Dim3, []any) error { return nil }
	s.graphs.ops.launch = func(*graph.Exec, *cuda.Stream) error { return nil }
	s.graphs.ops.wait = func(context.Context, *cuda.Stream) error { return nil }

	reg, err := s.Register(ctx, "swiglu", Source{Code: testSwigluDivPTX, Entry: "swiglu_f32"}, "baseline-div")
	if err != nil {
		t.Fatalf("Register: %v", err)
	}
	if _, err := s.SetCheck("swiglu", CheckConfig{
		Checker: func(context.Context, State) error { return nil },
	}, "enable-check"); err != nil {
		t.Fatalf("SetCheck: %v", err)
	}

	// Bind a graph with 4-byte-aligned (non-16-byte-aligned) gate pointer.
	cfg := GraphLaunchConfig{Grid: driver.Dims(1, 1, 1), Block: driver.Dims(32, 1, 1)}
	if _, err := RegisterGraphWithConfig(
		ctx, s, "swiglu", new(graph.Exec), new(graph.Node), new(cuda.Stream), cfg,
		driver.DevicePtr(0x1000), driver.DevicePtr(0x2004), driver.DevicePtr(0x3000), uint32(16),
	); err != nil {
		t.Fatalf("RegisterGraphWithConfig: %v", err)
	}

	beforeLeases := leases.Load()
	res, err := s.PushPTX(ctx, "swiglu", PTXSource{
		PTX:   testSwigluVec2PTX,
		Entry: "swiglu_f32",
		Arch:  "sm_121a",
	}, "vec2-misaligned")
	var ref *kernel.Refusal
	if !errors.As(err, &ref) || ref.Kind != "alignment" {
		t.Fatalf("PushPTX misaligned vector err = %v, want *kernel.Refusal(Kind=alignment)", err)
	}
	if res == nil || res.Published {
		t.Fatalf("misaligned vector candidate was published: %+v", res)
	}
	if leases.Load() != beforeLeases {
		t.Fatalf("misaligned vector candidate acquired GPU lease: before=%d after=%d", beforeLeases, leases.Load())
	}
	cur, err := s.Status("swiglu")
	if err != nil || cur.Generation != reg.Generation {
		t.Fatalf("active generation disturbed: got %+v (err=%v), want gen=%d", cur, err, reg.Generation)
	}
}

func TestPushPTXRejectsSASSLintSmells(t *testing.T) {
	ctx := context.Background()
	s, _, leases := newTestPTXService(t)

	reg, err := s.Register(ctx, "swiglu", Source{Code: testSwigluDivPTX, Entry: "swiglu_f32"}, "baseline-div")
	if err != nil {
		t.Fatalf("Register: %v", err)
	}
	if _, err := s.SetCheck("swiglu", CheckConfig{
		Checker: func(context.Context, State) error { return nil },
	}, "enable-check"); err != nil {
		t.Fatalf("SetCheck: %v", err)
	}

	smells := []struct {
		name    string
		finding SASSLintFinding
	}{
		{
			name: "call_rel_noinc",
			finding: SASSLintFinding{
				Rule:     "slowpath-call",
				Severity: "error",
				Kernel:   "swiglu_f32",
				Message:  "CALL.REL.NOINC slowpath emitted for div.rn.f32",
			},
		},
		{
			name: "register_spill",
			finding: SASSLintFinding{
				Rule:     "local-spill",
				Severity: "error",
				Kernel:   "swiglu_f32",
				Message:  "non-zero local stack frame / STL spill store detected",
			},
		},
		{
			name: "reg_129_cliff",
			finding: SASSLintFinding{
				Rule:     "reg-occupancy-cliff",
				Severity: "error",
				Kernel:   "swiglu_f32",
				Message:  "129 registers/thread crosses 128-reg occupancy cliff",
			},
		},
	}

	for _, tc := range smells {
		t.Run(tc.name, func(t *testing.T) {
			beforeLeases := leases.Load()
			admit := SASSLintAdmission(func(_ context.Context, _ string, _ []byte) ([]SASSLintFinding, error) {
				return []SASSLintFinding{tc.finding}, nil
			}, false)

			res, err := s.PushPTXWithAdmission(ctx, "swiglu", PTXSource{
				PTX:   testSwigluRcpPTX,
				Entry: "swiglu_f32",
				Arch:  "sm_121a",
			}, "smell-"+tc.name, admit)
			if !errors.Is(err, ErrAdmission) {
				t.Fatalf("err = %v, want wrapping ErrAdmission", err)
			}
			var lintErr *SASSLintError
			if !errors.As(err, &lintErr) || len(lintErr.Findings) != 1 || lintErr.Findings[0].Rule != tc.finding.Rule {
				t.Fatalf("err = %v, want *SASSLintError with rule %q", err, tc.finding.Rule)
			}
			if res == nil || res.Published {
				t.Fatalf("smell candidate was published: %+v", res)
			}
			if leases.Load() != beforeLeases {
				t.Fatalf("sasslint-rejected candidate acquired GPU lease: before=%d after=%d", beforeLeases, leases.Load())
			}
			cur, err := s.Status("swiglu")
			if err != nil || cur.Generation != reg.Generation {
				t.Fatalf("active generation disturbed: got %+v (err=%v), want gen=%d", cur, err, reg.Generation)
			}
		})
	}

	// Clean lint pass admits and publishes with a valid SHA-256 receipt.
	cleanAdmit := SASSLintAdmission(func(_ context.Context, _ string, _ []byte) ([]SASSLintFinding, error) {
		return []SASSLintFinding{{Rule: "note", Severity: "info", Message: "clean"}}, nil
	}, false)
	res, err := s.PushPTXWithAdmission(ctx, "swiglu", PTXSource{
		PTX:   testSwigluRcpPTX,
		Entry: "swiglu_f32",
		Arch:  "sm_121a",
	}, "clean-rcp", cleanAdmit)
	if err != nil {
		t.Fatalf("clean PushPTXWithAdmission: %v", err)
	}
	if !res.Published || res.State.Generation != reg.Generation+1 || res.State.ReceiptSHA256 == "" {
		t.Fatalf("unexpected clean result: %+v", res)
	}
}

func TestPushPTXRejectsCubinVetFailure(t *testing.T) {
	ctx := context.Background()
	s, _, leases := newTestPTXService(t)

	reg, err := s.Register(ctx, "swiglu", Source{Code: testSwigluDivPTX, Entry: "swiglu_f32"}, "baseline-div")
	if err != nil {
		t.Fatalf("Register: %v", err)
	}
	if _, err := s.SetCheck("swiglu", CheckConfig{
		Checker: func(context.Context, State) error { return nil },
	}, "enable-check"); err != nil {
		t.Fatalf("SetCheck: %v", err)
	}

	ConfigureCubinVet(s, CubinVetConfig{
		Vetter: CubinVetFunc(func(_ context.Context, _ []byte, checks []string) (*CubinVetReceipt, error) {
			rec := &CubinVetReceipt{
				Status: "failed",
				Checks: checks,
				Findings: []CubinVetFinding{{
					Check:    "resources",
					Severity: "error",
					Kernel:   "swiglu_f32",
					Message:  "excessive register count",
				}},
			}
			return rec, &CubinVetError{Receipt: rec, Err: errors.New("1 blocking finding")}
		}),
	})

	beforeLeases := leases.Load()
	res, err := s.PushPTX(ctx, "swiglu", PTXSource{
		PTX:   testSwigluRcpPTX,
		Entry: "swiglu_f32",
		Arch:  "sm_121a",
	}, "vet-fail")
	var vetErr *CubinVetError
	if !errors.As(err, &vetErr) {
		t.Fatalf("PushPTX cubin_vet err = %v, want *CubinVetError", err)
	}
	if res == nil || res.Published || res.Report.CubinVet == nil {
		t.Fatalf("expected unpublished result with CubinVet receipt, got %+v", res)
	}
	if leases.Load() != beforeLeases {
		t.Fatalf("cubin_vet-rejected candidate acquired GPU lease")
	}
	cur, err := s.Status("swiglu")
	if err != nil || cur.Generation != reg.Generation {
		t.Fatalf("active generation disturbed: got %+v (err=%v), want gen=%d", cur, err, reg.Generation)
	}
}

func TestPushPTXPostPublishCheckerRollback(t *testing.T) {
	ctx := context.Background()
	s, _, _ := newTestPTXService(t)

	reg, err := s.Register(ctx, "swiglu", Source{Code: testSwigluDivPTX, Entry: "swiglu_f32"}, "baseline-div")
	if err != nil {
		t.Fatalf("Register: %v", err)
	}
	checkErr := fmt.Errorf("post-publish parity drift")
	if _, err := s.SetCheck("swiglu", CheckConfig{
		Checker: func(context.Context, State) error { return checkErr },
	}, "failing-check"); err != nil {
		t.Fatalf("SetCheck: %v", err)
	}

	res, err := s.PushPTX(ctx, "swiglu", PTXSource{
		PTX:   testSwigluRcpPTX,
		Entry: "swiglu_f32",
		Arch:  "sm_121a",
	}, "patch-rcp")
	if !errors.Is(err, checkErr) {
		t.Fatalf("err = %v, want %v", err, checkErr)
	}
	if !res.RolledBack {
		t.Fatalf("RolledBack = false, want true")
	}
	if res.Selected.Version != reg.Version {
		t.Fatalf("Selected.Version = %d, want prior version %d", res.Selected.Version, reg.Version)
	}
}

func TestPushPTXSASSLintTextAdmission(t *testing.T) {
	ctx := context.Background()
	s, _, leases := newTestPTXService(t)

	reg, err := s.Register(ctx, "swiglu", Source{Code: testSwigluDivPTX, Entry: "swiglu_f32"}, "baseline-div")
	if err != nil {
		t.Fatalf("Register: %v", err)
	}
	if _, err := s.SetCheck("swiglu", CheckConfig{
		Checker: func(context.Context, State) error { return nil },
	}, "enable-check"); err != nil {
		t.Fatalf("SetCheck: %v", err)
	}

	// Minimal synthetic ptxas/SASS snippets exercising sasslint.LintText directly.
	cases := []struct {
		name      string
		ptxasText string
		sassText  string
		wantRule  string
	}{
		{
			name: "hot_call_slowpath",
			ptxasText: `ptxas info    : Compiling entry function 'swiglu_f32' for 'sm_121a'
ptxas info    : Function properties for swiglu_f32
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 16 registers, used 0 barriers`,
			sassText: `	Function : swiglu_f32
	/*0010*/ CALL.REL.NOINC slowpath ;
	/*0020*/ EXIT ;`,
			wantRule: string(sasslint.RuleHotCallSlowpath),
		},
		{
			name: "local_spill",
			ptxasText: `ptxas info    : Compiling entry function 'swiglu_f32' for 'sm_121a'
ptxas info    : Function properties for swiglu_f32
    168 bytes stack frame, 168 bytes spill stores, 168 bytes spill loads
ptxas info    : Used 128 registers, used 0 barriers`,
			sassText: `	Function : swiglu_f32
	/*0010*/ FMUL R4, R4, R5 ;
	/*0020*/ EXIT ;`,
			wantRule: "local_spill",
		},
		{
			name: "occupancy_reg_cliff",
			ptxasText: `ptxas info    : Compiling entry function 'swiglu_f32' for 'sm_121a'
ptxas info    : Function properties for swiglu_f32
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 129 registers, used 0 barriers`,
			sassText: `	Function : swiglu_f32
	/*0010*/ FMUL R4, R4, R5 ;
	/*0020*/ EXIT ;`,
			wantRule: string(sasslint.RuleOccupancyRegCliff),
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			beforeLeases := leases.Load()
			admit := SASSLintTextAdmission("sm_121a", func(context.Context, string, []byte) (string, string, error) {
				return tc.ptxasText, tc.sassText, nil
			}, true, sasslint.WithBlockThreads(256))

			res, err := s.PushPTXWithAdmission(ctx, "swiglu", PTXSource{
				PTX:   testSwigluRcpPTX,
				Entry: "swiglu_f32",
				Arch:  "sm_121a",
			}, "lint-"+tc.name, admit)
			if !errors.Is(err, ErrAdmission) {
				t.Fatalf("err = %v, want wrapping ErrAdmission", err)
			}
			var lintErr *SASSLintError
			if !errors.As(err, &lintErr) {
				t.Fatalf("err = %v, want *SASSLintError", err)
			}
			found := false
			for _, f := range lintErr.Findings {
				if f.Rule == tc.wantRule {
					found = true
					break
				}
			}
			if !found {
				t.Fatalf("findings = %+v, want rule %q", lintErr.Findings, tc.wantRule)
			}
			if res == nil || res.Published {
				t.Fatalf("rejected candidate was published: %+v", res)
			}
			if leases.Load() != beforeLeases {
				t.Fatalf("rejected candidate acquired GPU lease")
			}
			cur, err := s.Status("swiglu")
			if err != nil || cur.Generation != reg.Generation {
				t.Fatalf("active generation disturbed: got %+v (err=%v), want gen=%d", cur, err, reg.Generation)
			}
		})
	}

	// Clean synthetic ptxas/SASS passes sasslint.LintText and publishes Gen 2.
	cleanAdmit := SASSLintTextAdmission("sm_121a", func(context.Context, string, []byte) (string, string, error) {
		return `ptxas info    : Compiling entry function 'swiglu_f32' for 'sm_121a'
ptxas info    : Function properties for swiglu_f32
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 12 registers, used 0 barriers`, `	Function : swiglu_f32
	/*0010*/ MUFU.RCP R9, R8 ;
	/*0020*/ EXIT ;`, nil
	}, true, sasslint.WithBlockThreads(256))

	res, err := s.PushPTXWithAdmission(ctx, "swiglu", PTXSource{
		PTX:   testSwigluRcpPTX,
		Entry: "swiglu_f32",
		Arch:  "sm_121a",
	}, "clean-sasslint", cleanAdmit)
	if err != nil {
		t.Fatalf("clean SASSLintTextAdmission: %v", err)
	}
	if !res.Published || res.State.Generation != reg.Generation+1 {
		t.Fatalf("unexpected clean result: %+v", res)
	}
}

func TestPushPTXSASSLintTextAdmissionFailsClosedOnEmptyOrMismatchedEntry(t *testing.T) {
	ctx := context.Background()
	s, _, leases := newTestPTXService(t)

	reg, err := s.Register(ctx, "swiglu", Source{Code: testSwigluDivPTX, Entry: "swiglu_f32"}, "baseline-div")
	if err != nil {
		t.Fatalf("Register: %v", err)
	}
	if _, err := s.SetCheck("swiglu", CheckConfig{
		Checker: func(context.Context, State) error { return nil },
	}, "enable-check"); err != nil {
		t.Fatalf("SetCheck: %v", err)
	}

	cases := []struct {
		name      string
		ptxasText string
		sassText  string
		wantSub   string
	}{
		{
			name:      "empty_output",
			ptxasText: "",
			sassText:  "",
			wantSub:   "no kernels parsed",
		},
		{
			name:      "unparseable_garbage",
			ptxasText: "unrelated log output without kernel headers",
			sassText:  "no function header here",
			wantSub:   "no sasslint report matched entry",
		},
		{
			name: "mismatched_kernel_name",
			ptxasText: `ptxas info    : Compiling entry function 'other_kernel' for 'sm_121a'
ptxas info    : Function properties for other_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 12 registers, used 0 barriers`,
			sassText: `	Function : other_kernel
	/*0010*/ CALL.REL.NOINC slowpath ;
	/*0020*/ EXIT ;`,
			wantSub: "no sasslint report matched entry",
		},
		{
			name: "mangled_kernel_name",
			ptxasText: `ptxas info    : Compiling entry function '_Z10swiglu_f32PfPKfS1_j' for 'sm_121a'
ptxas info    : Function properties for _Z10swiglu_f32PfPKfS1_j
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 129 registers, used 0 barriers`,
			sassText: `	Function : _Z10swiglu_f32PfPKfS1_j
	/*0010*/ CALL.REL.NOINC slowpath ;
	/*0020*/ EXIT ;`,
			wantSub: "no sasslint report matched entry",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			beforeLeases := leases.Load()
			admit := SASSLintTextAdmission("sm_121a", func(context.Context, string, []byte) (string, string, error) {
				return tc.ptxasText, tc.sassText, nil
			}, true, sasslint.WithBlockThreads(256))

			res, err := s.PushPTXWithAdmission(ctx, "swiglu", PTXSource{
				PTX:   testSwigluRcpPTX,
				Entry: "swiglu_f32",
				Arch:  "sm_121a",
			}, "failclosed-"+tc.name, admit)
			if !errors.Is(err, ErrAdmission) {
				t.Fatalf("err = %v, want wrapping ErrAdmission", err)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("err = %q, want substring %q", err.Error(), tc.wantSub)
			}
			if res == nil || res.Published {
				t.Fatalf("unmatched/empty candidate was published: %+v", res)
			}
			if leases.Load() != beforeLeases {
				t.Fatalf("unmatched/empty candidate acquired GPU lease: before=%d after=%d", beforeLeases, leases.Load())
			}
			cur, err := s.Status("swiglu")
			if err != nil || cur.Generation != reg.Generation {
				t.Fatalf("active generation disturbed: got %+v (err=%v), want gen=%d", cur, err, reg.Generation)
			}
		})
	}
}

func TestModulePushRunsDeriveContractAndCubinVet(t *testing.T) {
	ctx := context.Background()
	loader := &moduleTestLoader{}
	s, err := NewService(loader)
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	var leases atomic.Int32
	s.rawAcquire = func(context.Context, string) (io.Closer, error) {
		leases.Add(1)
		return io.NopCloser(strings.NewReader("")), nil
	}
	t.Cleanup(func() {
		if err := s.Close(context.Background()); err != nil {
			t.Errorf("service Close: %v", err)
		}
	})

	baseSrc := ModuleSource{
		Files:   []ModuleFile{{Name: "unit.cu", Code: "tag 1\nkernel a u64 u32\nkernel b u64\n"}},
		Entries: []string{"a", "b"},
	}
	m, err := RegisterModule(ctx, s, "mod", baseSrc, "baseline")
	if err != nil {
		t.Fatalf("RegisterModule: %v", err)
	}
	if _, err := m.SetCheck(ModuleCheck{
		Step: func(context.Context, *Step) error { return nil },
	}, "enable-step"); err != nil {
		t.Fatalf("SetCheck: %v", err)
	}

	// RED: failing cubin_vet rejects Module.Push before acquiring a GPU lease.
	ConfigureCubinVet(s, CubinVetConfig{
		Vetter: CubinVetFunc(func(_ context.Context, _ []byte, checks []string) (*CubinVetReceipt, error) {
			rec := &CubinVetReceipt{
				Status: "failed",
				Checks: checks,
				Findings: []CubinVetFinding{{
					Check:    "resources",
					Severity: "error",
					Kernel:   "a",
					Message:  "module candidate exceeds register budget",
				}},
			}
			return rec, &CubinVetError{Receipt: rec, Err: errors.New("1 blocking finding")}
		}),
	})
	beforeLeases := leases.Load()
	res, err := m.Push(ctx, ModuleSource{
		Files: []ModuleFile{{Name: "unit.cu", Code: "tag 2\nkernel a u64 u32\nkernel b u64\n"}},
	}, "vet-fail")
	var vetErr *CubinVetError
	if !errors.As(err, &vetErr) {
		t.Fatalf("Module.Push cubin_vet err = %v, want *CubinVetError", err)
	}
	if res == nil || res.Published || res.Report.CubinVet == nil {
		t.Fatalf("expected unpublished result with CubinVet receipt, got %+v", res)
	}
	if leases.Load() != beforeLeases {
		t.Fatalf("cubin_vet-rejected Module.Push acquired GPU lease: before=%d after=%d", beforeLeases, leases.Load())
	}

	// Clean cubin_vet passes and populates Report.CubinVet.
	ConfigureCubinVet(s, CubinVetConfig{
		Vetter: CubinVetFunc(func(_ context.Context, _ []byte, checks []string) (*CubinVetReceipt, error) {
			return &CubinVetReceipt{Status: "passed", Checks: checks}, nil
		}),
	})
	res, err = m.Push(ctx, ModuleSource{
		Files: []ModuleFile{{Name: "unit.cu", Code: "tag 2\nkernel a u64 u32\nkernel b u64\n"}},
	}, "vet-pass")
	if err != nil {
		t.Fatalf("Module.Push clean vet: %v", err)
	}
	if !res.Published || res.Report.CubinVet == nil || res.Report.CubinVet.Status != "passed" {
		t.Fatalf("expected published result with passed CubinVet receipt, got %+v", res)
	}
}
