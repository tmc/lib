package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/ptxcubin"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestProposeSwigluCandidates(t *testing.T) {
	cands := ProposeSwigluCandidates("sm_121a")
	if len(cands) < 8 || len(cands) > 12 {
		t.Fatalf("len(candidates) = %d, want 8..12", len(cands))
	}

	seenRegs := make(map[int]bool)
	seenOpts := make(map[int]bool)
	var hasDiv, hasRcp, hasSlowCall, hasBroken bool

	for _, c := range cands {
		if c.Kernel != "swiglu_f32" {
			t.Errorf("%s: kernel = %q, want swiglu_f32", c.ID, c.Kernel)
		}
		sig, err := cuda.SignatureFromPTX(c.PTX, c.Kernel)
		if err != nil {
			t.Errorf("%s: SignatureFromPTX failed: %v", c.ID, err)
			continue
		}
		if len(sig.Params) != 4 {
			t.Errorf("%s: param count = %d, want 4", c.ID, len(sig.Params))
		}
		if c.MaxRegisters > 0 {
			seenRegs[c.MaxRegisters] = true
		}
		if c.OptLevel > 0 {
			seenOpts[c.OptLevel] = true
		}
		if strings.Contains(c.PTX, "div.rn.f32") {
			hasDiv = true
		}
		if strings.Contains(c.PTX, "rcp.approx.ftz.f32") {
			hasRcp = true
		}
		if strings.Contains(c.PTX, "call.uni") {
			hasSlowCall = true
		}
		if strings.Contains(c.Mutation, "broken_parity") {
			hasBroken = true
		}
	}

	for _, r := range []int{16, 24, 32, 64, 128} {
		if !seenRegs[r] {
			t.Errorf("missing --maxrregcount=%d candidate", r)
		}
	}
	for _, o := range []int{1, 2, 3} {
		if !seenOpts[o] {
			t.Errorf("missing --opt-level=%d candidate", o)
		}
	}
	if !hasDiv || !hasRcp || !hasSlowCall || !hasBroken {
		t.Errorf("missing expected mutation families: div=%v rcp=%v slowCall=%v broken=%v",
			hasDiv, hasRcp, hasSlowCall, hasBroken)
	}
}

func TestNormalizeClockUS(t *testing.T) {
	tests := []struct {
		name  string
		raw   float64
		clock float64
		ref   float64
		want  float64
	}{
		{name: "at_reference", raw: 100, clock: 2418, ref: 2418, want: 100},
		{name: "half_clock", raw: 200, clock: 1209, ref: 2418, want: 100},
		{name: "zero_clock_passthrough", raw: 123.5, clock: 0, ref: 2418, want: 123.5},
		{name: "zero_ref_passthrough", raw: 123.5, clock: 2000, ref: 0, want: 123.5},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := NormalizeClockUS(tc.raw, tc.clock, tc.ref)
			if math.Abs(got-tc.want) > 1e-9 {
				t.Fatalf("NormalizeClockUS(%g, %g, %g) = %g, want %g", tc.raw, tc.clock, tc.ref, got, tc.want)
			}
		})
	}
}

func TestComputePareto(t *testing.T) {
	recs := []LedgerRecord{
		{ID: "base", HotswapStatus: "baseline", ClockNormUS: 200, Registers: 32},
		{ID: "fast_hi_reg", HotswapStatus: "accepted", ClockNormUS: 100, Registers: 64},
		{ID: "mid_low_reg", HotswapStatus: "accepted", ClockNormUS: 120, Registers: 24},
		{ID: "dominated", HotswapStatus: "accepted", ClockNormUS: 150, Registers: 32},
		{ID: "rejected_faster", HotswapStatus: "rejected_tier0", ClockNormUS: 50, Registers: 16},
		{ID: "rolled_back", HotswapStatus: "rolled_back", ClockNormUS: 40, Registers: 16},
	}
	ComputePareto(recs)

	want := map[string]bool{
		"base":            false,
		"fast_hi_reg":     true,
		"mid_low_reg":     true,
		"dominated":       false,
		"rejected_faster": false,
		"rolled_back":     false,
	}
	for _, r := range recs {
		if r.ParetoOptimal != want[r.ID] {
			t.Errorf("%s: ParetoOptimal = %v, want %v", r.ID, r.ParetoOptimal, want[r.ID])
		}
	}
}

// --- Fake host harness for full closed-loop tests without a GPU ---

type fakeKernel struct {
	entry string
	sig   cuda.Signature
	raw   driver.Function
	tag   string
}

func (k *fakeKernel) Entry() string             { return k.entry }
func (k *fakeKernel) Signature() cuda.Signature { return k.sig }
func (k *fakeKernel) Raw() driver.Function      { return k.raw }
func (k *fakeKernel) Launch(cuda.Config, ...any) error {
	return nil
}
func (k *fakeKernel) Wait(context.Context, *cuda.Stream) error { return nil }
func (k *fakeKernel) Close() error                             { return nil }

type fakeLoader struct {
	cache     *artifactCache
	nextRaw   atomic.Uintptr
	loadCalls atomic.Int32
	loaded    map[driver.Function]string
}

func newFakeLoader(cache *artifactCache) *fakeLoader {
	return &fakeLoader{
		cache:  cache,
		loaded: make(map[driver.Function]string),
	}
}

func (l *fakeLoader) CompilePTX(ctx context.Context, ptx []byte, opt ptxcubin.Options) (*ptxcubin.Result, error) {
	return l.cache.CompilePTX(ctx, ptx, opt)
}

func (l *fakeLoader) Compile(ctx context.Context, src hotswap.Source) (*hotswap.Compilation, error) {
	res, err := l.cache.CompilePTX(ctx, []byte(src.Code), ptxcubin.Options{Arch: "sm_121a"})
	if err != nil {
		return nil, err
	}
	return hotswap.NewCompilationWithCUBIN(src.Code, "fake:"+src.Entry, src.Entry, res.CUBIN), nil
}

func (l *fakeLoader) Load(_ context.Context, c *hotswap.Compilation) (hotswap.Kernel, error) {
	l.loadCalls.Add(1)
	sig, err := cuda.SignatureFromPTX(c.PTX, c.Entry)
	if err != nil {
		return nil, err
	}
	cubin, err := c.CUBIN()
	if err != nil {
		return nil, err
	}
	raw := driver.Function(l.nextRaw.Add(1))
	l.loaded[raw] = string(cubin)
	return &fakeKernel{
		entry: c.Entry,
		sig:   sig,
		raw:   raw,
		tag:   string(cubin),
	}, nil
}

type fakeTier0Compiler struct{}

func (f *fakeTier0Compiler) CompileAndDisasm(_ context.Context, req CompileRequest) (*CompileArtifact, error) {
	switch {
	case strings.Contains(req.PTX, "call.uni"):
		return &CompileArtifact{
			CUBIN:    []byte("FAKE_CUBIN_SLOWCALL"),
			PTXASLog: "ptxas info    : Compiling entry function 'swiglu_f32' for 'sm_121a'\nptxas info    : Used 32 registers, 0 bytes smem\n",
			SASSText: "// .text.swiglu_f32\n/*0010*/ CALL.REL.NOINC `slow_rcp_f32` ;\n/*0020*/ EXIT ;\n",
			Arch:     req.Arch,
			Tool:     ptxcubin.PTXAS,
		}, nil
	case req.MaxRegisters == 16:
		// Simulate register spill when capped at 16 regs.
		return &CompileArtifact{
			CUBIN:    []byte("FAKE_CUBIN_SPILL"),
			PTXASLog: "ptxas info    : Compiling entry function 'swiglu_f32' for 'sm_121a'\nptxas info    : Function properties for swiglu_f32\n    16 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\nptxas info    : Used 16 registers, 0 bytes smem\n",
			SASSText: "// .text.swiglu_f32\n/*0010*/ FMUL R2, R4, R5 ;\n/*0020*/ EXIT ;\n",
			Arch:     req.Arch,
			Tool:     ptxcubin.PTXAS,
		}, nil
	case req.MaxRegisters == 129:
		// Simulate 1-reg occupancy cliff over 128 on sm_121a.
		return &CompileArtifact{
			CUBIN:    []byte("FAKE_CUBIN_CLIFF"),
			PTXASLog: "ptxas info    : Compiling entry function 'swiglu_f32' for 'sm_121a'\nptxas info    : Used 129 registers, 0 bytes smem\n",
			SASSText: "// .text.swiglu_f32\n/*0010*/ FMUL R2, R4, R5 ;\n/*0020*/ EXIT ;\n",
			Arch:     req.Arch,
			Tool:     ptxcubin.PTXAS,
		}, nil
	case strings.Contains(req.PTX, "add.f32 %f8, %f7, %f2;"):
		return &CompileArtifact{
			CUBIN:    []byte("FAKE_CUBIN_BROKEN_PARITY"),
			PTXASLog: "ptxas info    : Compiling entry function 'swiglu_f32' for 'sm_121a'\nptxas info    : Used 24 registers, 0 bytes smem\n",
			SASSText: "// .text.swiglu_f32\n/*0010*/ FADD R2, R4, R5 ;\n/*0020*/ EXIT ;\n",
			Arch:     req.Arch,
			Tool:     ptxcubin.PTXAS,
		}, nil
	case strings.Contains(req.PTX, "[%rd6+12]"):
		return &CompileArtifact{
			CUBIN:    []byte("FAKE_CUBIN_UNROLL4_FAST"),
			PTXASLog: "ptxas info    : Compiling entry function 'swiglu_f32' for 'sm_121a'\nptxas info    : Used 32 registers, 0 bytes smem\n",
			SASSText: "// .text.swiglu_f32\n/*0010*/ LDG.E R4, [R2] ;\n/*0020*/ MUFU.RCP R8, R4 ;\n/*0030*/ STG.E [R6], R8 ;\n/*0040*/ EXIT ;\n",
			Arch:     req.Arch,
			Tool:     ptxcubin.PTXAS,
		}, nil
	case strings.Contains(req.PTX, "rcp.approx.ftz.f32"):
		regs := 24
		if req.MaxRegisters > 0 {
			regs = req.MaxRegisters
		}
		return &CompileArtifact{
			CUBIN:    []byte(fmt.Sprintf("FAKE_CUBIN_RCP_R%d", regs)),
			PTXASLog: fmt.Sprintf("ptxas info    : Compiling entry function 'swiglu_f32' for 'sm_121a'\nptxas info    : Used %d registers, 0 bytes smem\n", regs),
			SASSText: "// .text.swiglu_f32\n/*0010*/ MUFU.RCP R8, R4 ;\n/*0020*/ EXIT ;\n",
			Arch:     req.Arch,
			Tool:     ptxcubin.PTXAS,
		}, nil
	default:
		return &CompileArtifact{
			CUBIN:       []byte("FAKE_CUBIN_BASELINE_DIV"),
			PTXASLog:    "ptxas info    : Compiling entry function 'swiglu_f32' for 'sm_121a'\nptxas info    : Used 32 registers, 0 bytes smem\n",
			SASSText:    "// .text.swiglu_f32\n/*0010*/ FMUL R2, R4, R5 ;\n/*0020*/ EXIT ;\n",
			Arch:        req.Arch,
			Tool:        ptxcubin.PTXAS,
			CompileWall: time.Millisecond,
		}, nil
	}
}

type fakeEvaluator struct {
	loader *fakeLoader
}

func (e *fakeEvaluator) activeTag(svc *hotswap.Service, slot string) string {
	st, err := svc.Status(slot)
	if err != nil {
		return ""
	}
	return st.Label
}

func (e *fakeEvaluator) CheckParity(_ context.Context, svc *hotswap.Service, slot string) (float64, error) {
	label := e.activeTag(svc, slot)
	if strings.Contains(label, "broken-parity") {
		return 3.75, nil // deliberate parity failure
	}
	if strings.Contains(label, "rcp") {
		return 1.2e-5, nil
	}
	return 1e-6, nil
}

func (e *fakeEvaluator) MeasureUS(_ context.Context, svc *hotswap.Service, slot string, _, _ int) (float64, error) {
	label := e.activeTag(svc, slot)
	switch {
	case strings.Contains(label, "unroll4"):
		return 140.0, nil
	case strings.Contains(label, "rcp"):
		return 210.0, nil
	default:
		return 320.0, nil
	}
}

type fakeClock struct {
	mhz float64
}

func (c fakeClock) SMClockMHz(context.Context) (float64, string, error) {
	return c.mhz, "fake", nil
}
func (c fakeClock) Close() error { return nil }

func TestClosedLoopFakeLoader(t *testing.T) {
	ctx := context.Background()
	outDir := t.TempDir()

	cache := newArtifactCache()
	loader := newFakeLoader(cache)
	svc, err := hotswap.NewService(loader)
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	hotswap.ConfigureCubinVet(svc, hotswap.CubinVetConfig{Skip: true})
	defer svc.Close(ctx)

	cands := []Candidate{
		{ID: "c0-base", Label: "baseline-div", Kernel: "swiglu_f32", PTX: swigluDivPTX, OptLevel: 3, Mutation: "baseline", IsBaseline: true},
		{ID: "c1-slowcall", Label: "slowcall-mutant", Kernel: "swiglu_f32", PTX: swigluSlowCallPTX, OptLevel: 3, Mutation: "call_rel_noinc"},
		{ID: "c2-spill", Label: "rcp-r16", Kernel: "swiglu_f32", PTX: swigluRcpPTX, MaxRegisters: 16, OptLevel: 3, Mutation: "spill"},
		{ID: "c3-cliff", Label: "rcp-r129", Kernel: "swiglu_f32", PTX: swigluRcpPTX, MaxRegisters: 129, OptLevel: 3, Mutation: "reg_cliff"},
		{ID: "c4-rcp", Label: "rcp-r24", Kernel: "swiglu_f32", PTX: swigluRcpPTX, MaxRegisters: 24, OptLevel: 3, Mutation: "rcp"},
		{ID: "c5-broken", Label: "broken-parity-mutant", Kernel: "swiglu_f32", PTX: swigluBrokenParityPTX, OptLevel: 3, Mutation: "broken_parity"},
		{ID: "c6-unroll4", Label: "rcp-unroll4-r32", Kernel: "swiglu_f32", PTX: swigluUnroll4RcpPTX, MaxRegisters: 32, OptLevel: 3, Mutation: "unroll4"},
	}

	runner := &Runner{
		Config: Config{
			Arch:         "sm_121a",
			SMLimit:      8,
			BlockThreads: 256,
			ParityTol:    5e-4,
			RefClockMHz:  2418.0,
			OutDir:       outDir,
		},
		Compiler: &fakeTier0Compiler{},
		Cache:    cache,
		Service:  svc,
		Eval:     &fakeEvaluator{loader: loader},
		Clock:    fakeClock{mhz: 2418.0},
		Device:   "FakeGB10",
		Compute:  "sm_121",
	}

	summary, err := runner.Run(ctx, cands)
	if err != nil {
		t.Fatalf("Runner.Run: %v", err)
	}

	// Verify Tier 0 rejected all 3 bad SASS/ptxas candidates BEFORE calling Load.
	if summary.Tier0Rejected != 3 {
		for _, r := range summary.Records {
			t.Logf("%s: sasslint=%s hotswap=%s err=%q", r.ID, r.SASSLintStatus, r.HotswapStatus, r.Error)
		}
		t.Fatalf("Tier0Rejected = %d, want 3", summary.Tier0Rejected)
	}
	// Load should be called for: c0-base, c4-rcp, c5-broken (before rollback), c6-vec4 = 4 times total.
	if got := loader.loadCalls.Load(); got != 4 {
		t.Fatalf("loader.Load calls = %d, want 4 (Tier 0 rejects must never reach GPU Load)", got)
	}
	if summary.RolledBack != 1 {
		t.Fatalf("RolledBack = %d, want 1", summary.RolledBack)
	}
	if summary.Accepted != 3 {
		t.Fatalf("Accepted = %d, want 3 (base + rcp + vec4)", summary.Accepted)
	}
	if summary.WinnerID != "c6-unroll4" {
		t.Fatalf("WinnerID = %q, want c6-unroll4", summary.WinnerID)
	}
	if summary.WinnerSpeedup <= 2.0 {
		t.Fatalf("WinnerSpeedup = %.3f, want > 2.0", summary.WinnerSpeedup)
	}

	// Both c4-rcp (24 regs, 210us) and c6-unroll4 (32 regs, 140us) should be Pareto-optimal.
	wantPareto := map[string]bool{"c4-rcp": true, "c6-unroll4": true}
	if len(summary.ParetoIDs) != len(wantPareto) {
		t.Fatalf("ParetoIDs = %v, want [c4-rcp c6-unroll4]", summary.ParetoIDs)
	}
	for _, id := range summary.ParetoIDs {
		if !wantPareto[id] {
			t.Errorf("unexpected Pareto ID %q", id)
		}
	}

	// Verify artifacts written to outDir.
	f, err := os.Open(filepath.Join(outDir, "candidates.jsonl"))
	if err != nil {
		t.Fatalf("open candidates.jsonl: %v", err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	lines := 0
	for sc.Scan() {
		var rec LedgerRecord
		if err := json.Unmarshal(sc.Bytes(), &rec); err != nil {
			t.Fatalf("unmarshal jsonl line %d: %v", lines, err)
		}
		lines++
	}
	if lines != len(cands) {
		t.Fatalf("candidates.jsonl lines = %d, want %d", lines, len(cands))
	}
	if _, err := os.Stat(filepath.Join(outDir, "pareto.txt")); err != nil {
		t.Fatalf("pareto.txt missing: %v", err)
	}
	if _, err := os.Stat(filepath.Join(outDir, "summary.json")); err != nil {
		t.Fatalf("summary.json missing: %v", err)
	}
}
