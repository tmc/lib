package cudacallgraph

import (
	"bytes"
	"flag"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestReadJSONRoundTripAndValidation(t *testing.T) {
	src := `
__device__ float helper(float x) { return x * 2.0f; }
__global__ void scale(float *x) { x[0] = helper(x[0]); }
void host_run(float *x) {
	scale<<<4, 256, 4096>>>(x);
}
`
	g, err := Read("scale.cu", strings.NewReader(src))
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := g.WriteJSON(&buf); err != nil {
		t.Fatal(err)
	}
	got, err := ReadJSON(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Kernels) != 2 || len(got.Launches) != 1 || len(got.Edges) != 2 {
		t.Fatalf("decoded graph = %d kernels, %d launches, %d edges; want 2, 1, 2", len(got.Kernels), len(got.Launches), len(got.Edges))
	}

	for _, bad := range []struct {
		name, json string
	}{
		{"empty", ""},
		{"array", "[]"},
		{"null", "null"},
		{"trailing", `{}{}`},
		{"no_kernel_id", `{"kernels":[{"name":"k"}]}`},
	} {
		t.Run(bad.name, func(t *testing.T) {
			if _, err := ReadJSON(strings.NewReader(bad.json)); err == nil {
				t.Fatalf("ReadJSON(%q) succeeded, want error", bad.json)
			}
		})
	}
}

func TestReachIndexProvenanceAndMultiLaunchAggregation(t *testing.T) {
	const shaA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	const shaB = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"

	p := &profile.Profile{
		SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
		Sample: []*profile.Sample{
			{
				Value: []int64{10},
				Label: map[string][]string{
					"subtype":       {"kernel"},
					"name":          {"attn_decode"},
					"module_sha256": {shaA},
					"block":         {"256,1,1"},
					"grid":          {"32,1,1"},
					"smem":          {"16384"},
				},
			},
			{
				Value: []int64{10},
				Label: map[string][]string{
					"subtype":       {"kernel"},
					"name":          {"attn_decode"},
					"module_sha256": {shaA},
					"block":         {"256,1,1"},
					"grid":          {"64,1,1"},
					"smem":          {"32768"},
				},
			},
			{
				Value: []int64{10},
				Label: map[string][]string{
					"subtype":       {"kernel"},
					"name":          {"multi_block"},
					"module_sha256": {shaA},
					"block":         {"128,1,1"},
					"smem":          {"4096"},
				},
			},
			{
				Value: []int64{10},
				Label: map[string][]string{
					"subtype":       {"kernel"},
					"name":          {"multi_block"},
					"module_sha256": {shaA},
					"block":         {"512,1,1"},
				}, // second launch has unknown smem
			},
			{
				Value: []int64{10},
				Label: map[string][]string{
					"subtype":       {"kernel"},
					"name":          {"other_mod_only"},
					"module_sha256": {shaB},
					"block":         {"64,1,1"},
					"smem":          {"0"},
				},
			},
		},
	}

	dir := t.TempDir()
	pprofPath := filepath.Join(dir, "capture.pprof")
	var raw bytes.Buffer
	cap := &cudaprof.Capture{
		Profile:         p,
		CodeUnavailable: map[string]string{"source": "unavailable", "ptx": "unavailable", "cubin": "unavailable", "sass": "unavailable"},
		Files:           map[string][]byte{"fixture.txt": []byte("fixture")},
	}
	if err := cudaprof.Write(&raw, cap); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(pprofPath, raw.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}

	idx, err := LoadReachIndex(ReachOptions{ActiveFrom: pprofPath})
	if err != nil {
		t.Fatal(err)
	}

	// Exact (shaA, attn_decode) join: agreed block 256,1,1; DynSmemMin=16384, DynSmemMax=32768.
	kc := idx.Lookup(shaA, "attn_decode")
	if kc.Status != ReachActive || kc.Evidence != "pprof:sha256" || kc.LaunchCount != 2 {
		t.Fatalf("attn_decode context = %+v", kc)
	}
	wantBlock := [3]ConstInt{{256, true}, {1, true}, {1, true}}
	if kc.Block != wantBlock || kc.BlockMax != [3]int{256, 1, 1} {
		t.Fatalf("attn_decode block = %+v max=%v, want %+v", kc.Block, kc.BlockMax, wantBlock)
	}
	if kc.DynSmemMin != (ConstInt{16384, true}) || kc.DynSmemMax != (ConstInt{32768, true}) {
		t.Fatalf("attn_decode smem min=%+v max=%+v, want 16384..32768", kc.DynSmemMin, kc.DynSmemMax)
	}

	// Disagreeing block shapes (128 vs 512) and partial-unknown smem:
	// Block stays unknown with BlockMax=[512,1,1]; DynSmemMin stays unknown while DynSmemMax=4096.
	mb := idx.Lookup(shaA, "multi_block")
	if mb.Status != ReachActive || mb.Block[0].Known || mb.BlockMax != [3]int{512, 1, 1} {
		t.Fatalf("multi_block block = %+v max=%v, want unknown with BlockMax [512 1 1]", mb.Block, mb.BlockMax)
	}
	if mb.DynSmemMin.Known || mb.DynSmemMax != (ConstInt{4096, true}) {
		t.Fatalf("multi_block smem min=%+v max=%+v, want unknown min and 4096 max", mb.DynSmemMin, mb.DynSmemMax)
	}

	// Same symbol name launched in shaB must NOT mark shaA's kernel active.
	if other := idx.Lookup(shaA, "other_mod_only"); other.Status != ReachLinkedOnly {
		t.Fatalf("other_mod_only in shaA = %+v, want linked-only", other)
	}
	if otherB := idx.Lookup(shaB, "other_mod_only"); otherB.Status != ReachActive {
		t.Fatalf("other_mod_only in shaB = %+v, want active", otherB)
	}

	// Standalone .sass listing lookup (empty cubin SHA) matches by symbol.
	if sassKC := idx.Lookup("", "attn_decode"); sassKC.Status != ReachActive || sassKC.DynSmemMin != (ConstInt{16384, true}) {
		t.Fatalf("standalone .sass lookup = %+v, want active with smem 16384", sassKC)
	}
}

func TestReachIndexDemangledAndAmbiguousTemplates(t *testing.T) {
	const sha = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
	cuSrc := `
template<typename T> __global__ void templ(T *x) { x[0] = 0; }
__global__ void scale(float *dst, const float *src, float a) { dst[0] = src[0] * a; }
void run(float *p, int *q) {
	scale<<<8, 128, 2048>>>(p, p, 2.0f);
	templ<<<4, 64>>>(q);
}
`
	dir := t.TempDir()
	cuPath := filepath.Join(dir, "kernels.cu")
	if err := os.WriteFile(cuPath, []byte(cuSrc), 0o600); err != nil {
		t.Fatal(err)
	}

	idx, err := LoadReachIndex(ReachOptions{Callgraph: cuPath})
	if err != nil {
		t.Fatal(err)
	}
	// Cubin has one mangled scale symbol and TWO mangled templ<T> instantiations.
	idx.ObserveModule(sha, []string{
		"_Z5scalePfPKff",
		"_Z5templIiEvPT_",
		"_Z5templIfEvPT_",
		"_Z6unusedPf",
	})

	scaleKC := idx.Lookup(sha, "_Z5scalePfPKff")
	if scaleKC.Status != ReachActive || scaleKC.Evidence != "source:demangled" {
		t.Fatalf("scale = %+v, want active source:demangled", scaleKC)
	}
	if scaleKC.Block != ([3]ConstInt{{128, true}, {1, true}, {1, true}}) || scaleKC.DynSmemMin != (ConstInt{2048, true}) {
		t.Fatalf("scale launch geometry = %+v", scaleKC)
	}

	// Ambiguous template instantiations without runtime profile -> ReachUnknown.
	for _, sym := range []string{"_Z5templIiEvPT_", "_Z5templIfEvPT_"} {
		kc := idx.Lookup(sha, sym)
		if kc.Status != ReachUnknown {
			t.Fatalf("%s = %+v, want ReachUnknown", sym, kc)
		}
	}
	if unused := idx.Lookup(sha, "_Z6unusedPf"); unused.Status != ReachLinkedOnly {
		t.Fatalf("unused = %+v, want ReachLinkedOnly", unused)
	}

	// Adding a runtime profile that observed templ<int> disambiguates both!
	p := &profile.Profile{
		SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
		Sample: []*profile.Sample{{
			Value: []int64{1},
			Label: map[string][]string{
				"subtype":       {"kernel"},
				"name":          {"_Z5templIiEvPT_"},
				"module_sha256": {sha},
				"block":         {"64,1,1"},
				"smem":          {"0"},
			},
		}},
	}
	var pbuf bytes.Buffer
	if err := cudaprof.Write(&pbuf, &cudaprof.Capture{
		Profile:         p,
		CodeUnavailable: map[string]string{"source": "unavailable", "ptx": "unavailable", "cubin": "unavailable", "sass": "unavailable"},
		Files:           map[string][]byte{"fixture.txt": []byte("fixture")},
	}); err != nil {
		t.Fatal(err)
	}
	pprofPath := filepath.Join(dir, "disambig.pprof")
	if err := os.WriteFile(pprofPath, pbuf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}

	bothIdx, err := LoadReachIndex(ReachOptions{ActiveFrom: pprofPath, Callgraph: cuPath})
	if err != nil {
		t.Fatal(err)
	}
	bothIdx.ObserveModule(sha, []string{"_Z5templIiEvPT_", "_Z5templIfEvPT_"})
	if got := bothIdx.Lookup(sha, "_Z5templIiEvPT_"); got.Status != ReachActive || got.Evidence != "pprof:sha256" {
		t.Fatalf("disambiguated templ<int> = %+v, want active pprof:sha256", got)
	}
	if got := bothIdx.Lookup(sha, "_Z5templIfEvPT_"); got.Status != ReachLinkedOnly {
		t.Fatalf("disambiguated templ<float> = %+v, want linked-only", got)
	}
}

func TestReachIndexEntryBFS(t *testing.T) {
	const sha = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
	g := &Graph{
		Kernels: []*Kernel{
			{ID: "cubin:" + sha + ":k_prefill", Name: "k_prefill", Entry: true},
			{ID: "cubin:" + sha + ":k_decode", Name: "k_decode", Entry: true},
			{ID: "cubin:" + sha + ":k_helper", Name: "k_helper", Entry: false},
			{ID: "cubin:" + sha + ":k_dead", Name: "k_dead", Entry: true},
		},
		Launches: []*LaunchSite{
			{
				ID:          "L1",
				Caller:      "engine::prefill()",
				NVTX:        []string{"prefill"},
				KernelID:    "cubin:" + sha + ":k_prefill",
				KernelName:  "k_prefill",
				Block:       [3]ConstInt{{512, true}, {1, true}, {1, true}},
				DynamicSmem: ConstInt{65536, true},
			},
			{
				ID:          "L2",
				Caller:      "engine::prefill()",
				NVTX:        []string{"prefill"},
				KernelID:    "cubin:" + sha + ":k_decode",
				KernelName:  "k_decode",
				Block:       [3]ConstInt{{512, true}, {1, true}, {1, true}},
				DynamicSmem: ConstInt{65536, true},
			},
			{
				ID:          "L3",
				Caller:      "engine::decode_step()",
				NVTX:        []string{"decode", "step"},
				KernelID:    "cubin:" + sha + ":k_decode",
				KernelName:  "k_decode",
				Block:       [3]ConstInt{{256, true}, {1, true}, {1, true}},
				DynamicSmem: ConstInt{8192, true},
			},
		},
		Edges: []Edge{
			{From: "L1", To: "cubin:" + sha + ":k_prefill", Kind: "launch"},
			{From: "L2", To: "cubin:" + sha + ":k_decode", Kind: "launch"},
			{From: "L3", To: "cubin:" + sha + ":k_decode", Kind: "launch"},
			{From: "cubin:" + sha + ":k_decode", To: "cubin:" + sha + ":k_helper", Kind: "device-call"},
		},
	}

	dir := t.TempDir()
	jsonPath := filepath.Join(dir, "graph.json")
	var buf bytes.Buffer
	if err := g.WriteJSON(&buf); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(jsonPath, buf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}

	idx, err := LoadReachIndex(ReachOptions{
		Callgraph: jsonPath,
		Entries:   []string{"decode_step"},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Only L3 is active under -entry decode_step, so k_decode has block=256 and smem=8192 (not 512/65536 from L2).
	dec := idx.Lookup(sha, "k_decode")
	if dec.Status != ReachActive || dec.Evidence != "callgraph:entry" || dec.LaunchCount != 1 {
		t.Fatalf("k_decode = %+v", dec)
	}
	if dec.Block[0] != (ConstInt{256, true}) || dec.DynSmemMin != (ConstInt{8192, true}) {
		t.Fatalf("k_decode geometry polluted by inactive caller: %+v", dec)
	}
	// k_helper is reachable via device-call from k_decode.
	if helper := idx.Lookup(sha, "k_helper"); helper.Status != ReachActive || helper.Evidence != "callgraph:entry" {
		t.Fatalf("k_helper = %+v, want active via device-call BFS", helper)
	}
	if pre := idx.Lookup(sha, "k_prefill"); pre.Status != ReachLinkedOnly {
		t.Fatalf("k_prefill = %+v, want linked-only", pre)
	}
	if dead := idx.Lookup(sha, "k_dead"); dead.Status != ReachLinkedOnly {
		t.Fatalf("k_dead = %+v, want linked-only", dead)
	}
}

func TestCUDAHostLaunchExtraction(t *testing.T) {
	cuSrc := `
#define WARPS 8
constexpr int THREADS = WARPS * 32;
enum { TILE_FLOATS = 1024 };

__global__ void chevron_k(float *x) { x[0] = 1.0f; }
__global__ void runtime_api_k(float *x) { x[0] = 2.0f; }
__global__ void optin_k(float *x) { x[0] = 3.0f; }
__global__ void dyn_unknown_k(float *x) { x[0] = 4.0f; }

void launch_all(float *x, int dyn_grid, int dyn_block, size_t dyn_smem, CUmodule mod, CUstream s) {
	dim3 blk(THREADS, 1, 1);
	chevron_k<<<dyn_grid, blk, sizeof(float) * TILE_FLOATS>>>(x);

	void *args[] = { &x };
	cudaLaunchKernel((const void*)runtime_api_k, dim3(16, 1, 1), dim3(128, 2, 1), args, 48 * 1024, 0);

	cudaFuncSetAttribute(optin_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
	optin_k<<<8, 256, dyn_smem>>>(x);

	CUfunction drvFn;
	cuModuleGetFunction(&drvFn, mod, "driver_loaded_k");
	cuLaunchKernel(drvFn, 4, 1, 1, 64, 1, 1, 8192, s, args, nullptr);

	dyn_unknown_k<<<dyn_grid, dyn_block, dyn_smem>>>(x);
}
`
	g, err := Read("launches.cu", strings.NewReader(cuSrc))
	if err != nil {
		t.Fatal(err)
	}
	if len(g.Launches) != 5 {
		t.Fatalf("got %d launches, want 5: %+v", len(g.Launches), g.Launches)
	}

	// 0: chevron_k<<<dyn_grid, blk, sizeof(float)*TILE_FLOATS>>>
	l0 := g.Launches[0]
	if l0.Kind != "cuda-chevron" || l0.KernelName != "chevron_k" || l0.KernelID == "" {
		t.Fatalf("l0 = %+v", l0)
	}
	if l0.Block != ([3]ConstInt{{256, true}, {1, true}, {1, true}}) || l0.DynamicSmem != (ConstInt{4096, true}) {
		t.Fatalf("l0 geometry = block %+v smem %+v", l0.Block, l0.DynamicSmem)
	}

	// 1: cudaLaunchKernel(..., dim3(128, 2, 1), ..., 48*1024, 0)
	l1 := g.Launches[1]
	if l1.Kind != "cudaLaunchKernel" || l1.KernelName != "runtime_api_k" {
		t.Fatalf("l1 = %+v", l1)
	}
	if l1.Block != ([3]ConstInt{{128, true}, {2, true}, {1, true}}) || l1.DynamicSmem != (ConstInt{49152, true}) {
		t.Fatalf("l1 geometry = block %+v smem %+v", l1.Block, l1.DynamicSmem)
	}

	// 2: cudaFuncSetAttribute opt-in hint propagates 64*1024 to optin_k's runtime smem argument.
	l2 := g.Launches[2]
	if l2.KernelName != "optin_k" || l2.Block[0] != (ConstInt{256, true}) || l2.DynamicSmem != (ConstInt{65536, true}) {
		t.Fatalf("l2 opt-in propagation = %+v", l2)
	}

	// 3: cuModuleGetFunction + cuLaunchKernel.
	l3 := g.Launches[3]
	if l3.Kind != "cuLaunchKernel" || l3.KernelName != "driver_loaded_k" ||
		l3.Block != ([3]ConstInt{{64, true}, {1, true}, {1, true}}) || l3.DynamicSmem != (ConstInt{8192, true}) {
		t.Fatalf("l3 cuLaunchKernel = %+v", l3)
	}

	// 4: Runtime expressions stay Known: false and record Unknown entries.
	l4 := g.Launches[4]
	if l4.Block[0].Known || l4.DynamicSmem.Known {
		t.Fatalf("l4 runtime expressions unexpectedly marked known: %+v", l4)
	}
	var unknownSubjects int
	for _, u := range g.Unknowns {
		if u.Subject == l4.ID {
			unknownSubjects++
		}
	}
	if unknownSubjects < 2 {
		t.Fatalf("expected block + smem Unknown records for %s, got %+v", l4.ID, g.Unknowns)
	}
}

func TestGoLauncherFactExtraction(t *testing.T) {
	dir := t.TempDir()
	goSrc := `package sample

import (
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

type Kernels struct {
	Fast driver.Function ` + "`cuda:\"fast_k\"`" + `
	Dyn  driver.Function ` + "`cuda:\"dyn_k\"`" + `
}

func RunDecode(k Kernels, gridX uint32, dynBlock uint32, dynSmem uint32) error {
	smem := 32 * 1024
	if err := cuda.RawKernel(k.Fast).Grid(gridX, 1, 1).Block(256, 1, 1).SharedMem(uint32(smem)).Launch(); err != nil {
		return err
	}
	return cuda.RawKernel(k.Dyn).Grid(gridX, 1, 1).Block(dynBlock, 1, 1).SharedMem(dynSmem).Launch()
}
`
	goFile := filepath.Join(dir, "sample.go")
	if err := os.WriteFile(goFile, []byte(goSrc), 0o600); err != nil {
		t.Fatal(err)
	}

	idx, err := LoadReachIndex(ReachOptions{Callgraph: dir})
	if err != nil {
		t.Fatal(err)
	}

	fast := idx.Lookup("eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee", "fast_k")
	if fast.Status != ReachActive || fast.Block != ([3]ConstInt{{256, true}, {1, true}, {1, true}}) || fast.DynSmemMin != (ConstInt{32768, true}) {
		t.Fatalf("fast_k from Go Launcher = %+v", fast)
	}

	dyn := idx.Lookup("eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee", "dyn_k")
	if dyn.Status != ReachActive || dyn.Block[0].Known || dyn.DynSmemMin.Known || dyn.DynSmemMax.Known {
		t.Fatalf("dyn_k runtime exprs = %+v, want active with unknown block/smem", dyn)
	}
}

func TestRegisterReachFlagsAndValidation(t *testing.T) {
	var opts ReachOptions
	fs := flag.NewFlagSet("test", flag.ContinueOnError)
	RegisterReachFlags(fs, &opts)
	if err := fs.Parse([]string{"--active-from", "a.pprof", "-entry", "decode,prefill", "-entry", "verify", "--active-only"}); err != nil {
		t.Fatal(err)
	}
	if opts.ActiveFrom != "a.pprof" || !opts.ActiveOnly || len(opts.Entries) != 3 {
		t.Fatalf("parsed opts = %+v", opts)
	}

	if idx, err := LoadReachIndex(ReachOptions{}); err != nil || idx != nil {
		t.Fatalf("empty ReachOptions = (%v, %v), want (nil, nil)", idx, err)
	}
	if _, err := LoadReachIndex(ReachOptions{ActiveOnly: true}); err == nil {
		t.Fatal("expected error when -active-only is set without -active-from or -callgraph")
	}
	if _, err := LoadReachIndex(ReachOptions{Entries: []string{"main"}}); err == nil {
		t.Fatal("expected error when -entry is set without -active-from or -callgraph")
	}
}
