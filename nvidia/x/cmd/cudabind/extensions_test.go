package main

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
)

func TestTemplateInstantiation_EndToEnd(t *testing.T) {
	libPath := testLibclangPath(t)
	baseWork := cmdwork.WorkspaceFile(t)

	dir := t.TempDir()
	header := `#pragma once
typedef unsigned int uint32_t;

enum QuantType {
	QTYPE_Q8_0 = 8,
	QTYPE_Q2_K = 10,
};

struct LaunchCfg {
	uint32_t rows;
	float eps;
};

// rms_norm_weight_kernel normalizes rows.
// cudabind: len(out) >= rows * n
// cudabind: len(x) >= rows * n
// cudabind: len(w) >= n
template <bool BF16 = false>
__global__ static void rms_norm_weight_kernel(float* out, const float* x, const float* w, uint32_t n, uint32_t rows, float eps) {
	(void)out; (void)x; (void)w; (void)n; (void)rows; (void)eps;
}

template <QuantType qtype, int mmq_x, bool need_check>
static __global__ void mul_mat_q(const char* __restrict__ x, float* __restrict__ dst, uint3 blocks, LaunchCfg cfg, int ncols) {
	extern __shared__ int ids_shared[];
	(void)x; (void)dst; (void)blocks; (void)cfg; (void)ncols; (void)ids_shared;
}

namespace ns {
template <typename T, int TileN>
__global__ void scale_tile(T* out, T factor, int n) {
	(void)out; (void)factor; (void)n;
}
} // namespace ns

template <typename T, int Lanes>
__device__ static void dev_axpy(T* y, const T* x, T alpha, int n) {
	(void)y; (void)x; (void)alpha; (void)n;
}

// unused_ambient should be skipped when -kernels=none is used.
extern "C" __global__ void unused_ambient(int* p) { (void)p; }
`
	shim := `#include "upstream.cuh"

// MulMatQQ808 launches mul_mat_q for Q8_0 width 8 without bounds check.
// cudabind: len(dst) >= ncols
// cudabind: sharedBytes >= 32
// cudabind:shared
// cudabind:instantiate MulMatQQ808 = mul_mat_q<QTYPE_Q8_0, 8, false>
`
	if err := os.WriteFile(filepath.Join(dir, "upstream.cuh"), []byte(header), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "shim.cu"), []byte(shim), 0o600); err != nil {
		t.Fatal(err)
	}

	t.Chdir(dir)
	t.Setenv("GOPACKAGE", "tmplgen")
	cfg, err := newConfig([]string{
		"-libclang", libPath,
		"-type", "TmplMod",
		"-std", "c++17",
		"-kernels", "none",
		"-instantiate", "rms_norm_f32=rms_norm_weight_kernel<false>",
		"-instantiate", "RmsNormBF16=rms_norm_weight_kernel<true>",
		"-instantiate", "ns_scale_f32_32=ns::scale_tile<float, (1 << 5)>",
		"-instantiate", "dev_axpy_f32_4=dev_axpy<float, 4>",
		"shim.cu",
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := run(cfg); err != nil {
		t.Fatal(err)
	}

	genBytes, err := os.ReadFile(filepath.Join(dir, "shim.cu.gen.go"))
	if err != nil {
		t.Fatal(err)
	}
	genStr := string(genBytes)
	if strings.Contains(genStr, "UnusedAmbient") || strings.Contains(genStr, "unused_ambient") {
		t.Fatalf("-kernels=none leaked ambient kernel into generated output:\n%s", genStr)
	}
	for _, want := range []string{
		`{"mul_mat_q<QTYPE_Q8_0, 8, false>", true}`,
		`{"rms_norm_weight_kernel<false>", true}`,
		`{"rms_norm_weight_kernel<true>", true}`,
		`{"ns::scale_tile<float, (1 << 5)>", true}`,
		`{"dev_axpy_f32_4", false}`,
		`extern \"C\" __global__ void dev_axpy_f32_4(`,
		`dev_axpy<float, 4>(__cb_a0, __cb_a1, __cb_a2, __cb_a3);`,
	} {
		if !strings.Contains(genStr, want) {
			t.Fatalf("generated code missing %q:\n%s", want, genStr)
		}
	}

	probe := `package tmplgen

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestInstantiatedMethodsAndContracts(t *testing.T) {
	var m TmplMod

	// Verify typed signatures and inherited template launch contracts on rms_norm_weight_kernel<false>.
	if err := m.RmsNormF32(nil, [3]uint32{1, 1, 1}, [3]uint32{32, 1, 1},
		cuda.Slice[float32]{}, cuda.Slice[float32]{}, cuda.Slice[float32]{}, 16, 4, 1e-5); err == nil || !strings.Contains(err.Error(), "len(out) >= rows * n") {
		t.Fatalf("RmsNormF32 contract error = %v", err)
	}
	if err := m.RmsNormBF16(nil, [3]uint32{1, 1, 1}, [3]uint32{32, 1, 1},
		cuda.Slice[float32]{}, cuda.Slice[float32]{}, cuda.Slice[float32]{}, 8, 2, 1e-5); err == nil || !strings.Contains(err.Error(), "len(out) >= rows * n") {
		t.Fatalf("RmsNormBF16 contract error = %v", err)
	}

	// Verify directive-instantiated MulMatQQ808 has sharedBytes uint32, [3]uint32 for uint3, and LaunchCfg mirror.
	if err := m.MulMatQQ808(nil, [3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, 16,
		cuda.Slice[int8]{}, cuda.Slice[float32]{}, [3]uint32{1, 1, 1}, LaunchCfg{Rows: 4, Eps: 1e-5}, 0); err == nil || !strings.Contains(err.Error(), "sharedBytes >= 32") {
		t.Fatalf("MulMatQQ808 sharedBytes contract error = %v", err)
	}

	// Verify namespaced template and synthesized __device__ wrapper signatures compile and check extents.
	if err := m.NsScaleF3232(nil, [3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, cuda.Slice[float32]{}, 2.5, 32); err == nil || !strings.Contains(err.Error(), "out has 0 elements") {
		t.Fatalf("NsScaleF3232 extent error = %v", err)
	}
	if err := m.DevAxpyF324(nil, [3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, cuda.Slice[float32]{}, cuda.Slice[float32]{}, 0.5, 16); err == nil || !strings.Contains(err.Error(), "y has 0 elements") {
		t.Fatalf("DevAxpyF324 extent error = %v", err)
	}
}
`
	if err := os.WriteFile(filepath.Join(dir, "inst_probe_test.go"), []byte(probe), 0o600); err != nil {
		t.Fatal(err)
	}
	compileAndTestGenerated(t, baseWork, dir)
}

func TestTemplateInstantiation_Refusals(t *testing.T) {
	for _, tc := range []struct {
		name, spec, want string
	}{
		{"empty", "", "empty template instantiation"},
		{"no_angles", "foo=bar", "missing template arguments"},
		{"empty_angles", "foo=bar<>", "empty template argument list"},
		{"unbalanced_open", "foo=bar<int, 4", "unbalanced"},
		{"unbalanced_close", "foo=bar<int>>", "unbalanced"},
		{"trailing_tokens", "foo=bar<int> baz", "trailing"},
		{"bad_alias_digit", "1bad=bar<int>", "invalid alias"},
		{"bad_alias_space", "bad alias=bar<int>", "invalid alias"},
		{"empty_alias", "=bar<int>", "invalid alias"},
		{"semicolon", "foo=bar<int>;", "unexpected ';'"},
		{"brace", "foo=bar<int>{}", "unexpected '{'"},
		{"nul", "foo=bar<int>\x00", "contains NUL"},
	} {
		t.Run("syntax_"+tc.name, func(t *testing.T) {
			_, err := parseInstantiateSpec(tc.spec)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("parseInstantiateSpec(%q) = %v, want substring %q", tc.spec, err, tc.want)
			}
		})
	}

	libPath := testLibclangPath(t)
	cu := `
template <typename T>
void host_only_tmpl(T* x) { (void)x; }

template <typename T>
__device__ int nonvoid_dev_tmpl(T* x) { (void)x; return 0; }

template <typename T>
__global__ void ok_tmpl(T* x) { (void)x; }
`
	for _, tc := range []struct {
		name string
		args []string
		want string
	}{
		{
			name: "missing_template",
			args: []string{"-instantiate", "a=does_not_exist<float>"},
			want: "does_not_exist",
		},
		{
			name: "host_only_template",
			args: []string{"-instantiate", "a=host_only_tmpl<float>"},
			want: "neither a __global__ nor a __device__ function template",
		},
		{
			name: "nonvoid_return",
			args: []string{"-instantiate", "a=nonvoid_dev_tmpl<float>"},
			want: "is not void",
		},
		{
			name: "duplicate_alias",
			args: []string{"-instantiate", "a=ok_tmpl<float>", "-instantiate", "a=ok_tmpl<double>"},
			want: "duplicate template instantiation alias",
		},
		{
			name: "kernels_none_without_instantiate",
			args: []string{"-kernels", "none"},
			want: "no kernel none",
		},
		{
			name: "reserved_method_collision",
			args: []string{"-instantiate", "ModuleHash=ok_tmpl<float>"},
			want: "conflicts with generated method ModuleHash",
		},
	} {
		t.Run("semantic_"+tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "bad.cu"), []byte(cu), 0o600); err != nil {
				t.Fatal(err)
			}
			t.Chdir(dir)
			t.Setenv("GOPACKAGE", "badpkg")
			fullArgs := append([]string{"-libclang", libPath, "-type", "BadMod", "-std", "c++17"}, tc.args...)
			fullArgs = append(fullArgs, "bad.cu")
			cfg, err := newConfig(fullArgs)
			if err == nil {
				err = run(cfg)
			}
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want substring %q", err, tc.want)
			}
		})
	}
}

func TestDynamicSharedOptInCacheAndSelectionModes(t *testing.T) {
	libPath := testLibclangPath(t)
	baseWork := cmdwork.WorkspaceFile(t)

	// 1. Unit-test detectExternSharedKernels directly against tricky C++ constructs.
	detected := detectExternSharedKernels(`
// extern __shared__ int fake_in_comment[];
extern "C" __global__ void proto_only(float* x);
__global__ static void __launch_bounds__(256, 2) dyn_kern(float* x) {
	extern __shared__ __align__(16) unsigned char smem[];
	x[0] = (float)smem[0];
}
extern "C" __global__ void static_smem_only(float* x) {
	__shared__ float tile[64];
	const char* msg = "extern __shared__ float fake_in_string[];";
	(void)tile; (void)msg; (void)x;
}
`)
	if !detected["dyn_kern"] || detected["proto_only"] || detected["static_smem_only"] || len(detected) != 1 {
		t.Fatalf("detectExternSharedKernels = %v, want only dyn_kern", detected)
	}

	// 2. End-to-end generation with -shared=auto + // cudabind:shared + template -shared,
	// plus runtime verification of high-water-mark caching and 0 extra driver calls.
	dir := t.TempDir()
	cu := `
extern "C" __global__ void auto_dyn(float* x, int n) {
	extern __shared__ float s[];
	if (threadIdx.x < n) x[threadIdx.x] = s[threadIdx.x];
}

extern "C" __global__ void no_dyn(float* x, int n) {
	__shared__ float fixed_s[32];
	if (threadIdx.x < n) x[threadIdx.x] = fixed_s[0];
}

// dir_dyn uses // cudabind:shared even when extern __shared__ is inside a helper.
// cudabind:shared
extern "C" __global__ void dir_dyn(float* x, int n) {
	(void)x; (void)n;
}
`
	if err := os.WriteFile(filepath.Join(dir, "smem.cu"), []byte(cu), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Chdir(dir)
	t.Setenv("GOPACKAGE", "smempkg")
	cfg, err := newConfig([]string{"-libclang", libPath, "-type", "SmemMod", "-std", "c++17", "-shared", "auto", "smem.cu"})
	if err != nil {
		t.Fatal(err)
	}
	if err := run(cfg); err != nil {
		t.Fatal(err)
	}
	genSrc, err := os.ReadFile(filepath.Join(dir, "smem.cu.gen.go"))
	if err != nil {
		t.Fatal(err)
	}
	for name, wantShared := range map[string]bool{
		"AutoDyn": true,
		"NoDyn":   false,
		"DirDyn":  true,
	} {
		fn := findFuncDecl(t, genSrc, name)
		if fn == nil {
			t.Fatalf("missing method %s", name)
		}
		hasSharedParam := strings.Contains(strings.Join(paramNames(fn), ","), "sharedBytes")
		if hasSharedParam != wantShared {
			t.Fatalf("%s hasSharedParam = %v, want %v (params: %v)", name, hasSharedParam, wantShared, paramNames(fn))
		}
	}

	// Also verify -shared=* marks all SIMT kernels as shared.
	cfgAll, err := newConfig([]string{"-libclang", libPath, "-type", "SmemAllMod", "-o", "smem_all.gen.go", "-std", "c++17", "-shared", "*", "smem.cu"})
	if err != nil {
		t.Fatal(err)
	}
	if err := run(cfgAll); err != nil {
		t.Fatal(err)
	}
	genAllSrc, err := os.ReadFile(filepath.Join(dir, "smem_all.gen.go"))
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"AutoDyn", "NoDyn", "DirDyn"} {
		fn := findFuncDecl(t, genAllSrc, name)
		if fn == nil || !strings.Contains(strings.Join(paramNames(fn), ","), "sharedBytes") {
			t.Fatalf("-shared=* missed %s", name)
		}
	}

	cacheProbe := `package smempkg

import (
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

func TestDynamicSharedHighWaterMarkZeroExtraDriverCalls(t *testing.T) {
	var mu sync.Mutex
	var highWater atomic.Uint32

	var devCalls, getCalls, setCalls atomic.Int64
	var configuredDyn atomic.Int64
	configuredDyn.Store(49152) // 48 KiB default
	const optinLimit = 101376
	const staticBytes = 2048
	var failNextSet atomic.Bool

	devAttr := func(a driver.DeviceAttribute) (int, error) {
		devCalls.Add(1)
		if a == driver.DevAttrMaxSharedMemoryPerBlockOptin {
			return optinLimit, nil
		}
		return 0, errors.New("unexpected device attr")
	}
	kernAttr := func(a driver.FunctionAttribute) (int, error) {
		getCalls.Add(1)
		switch a {
		case driver.FuncAttributeSharedSizeBytes:
			return staticBytes, nil
		case driver.FuncAttributeMaxDynamicSharedSizeBytes:
			return int(configuredDyn.Load()), nil
		}
		return 0, errors.New("unexpected kernel attr")
	}
	setKernAttr := func(a driver.FunctionAttribute, val int) error {
		setCalls.Add(1)
		if a != driver.FuncAttributeMaxDynamicSharedSizeBytes {
			return errors.New("unexpected set attribute kind")
		}
		if failNextSet.Load() {
			return errors.New("injected driver SetAttribute failure")
		}
		configuredDyn.Store(int64(val))
		return nil
	}

	// 1. Zero dynamic smem makes 0 driver calls.
	if err := SmemModDynamicShared(&mu, &highWater, 0, devAttr, kernAttr, setKernAttr); err != nil {
		t.Fatal(err)
	}
	if devCalls.Load() != 0 || getCalls.Load() != 0 || setCalls.Load() != 0 {
		t.Fatalf("0-byte shared launch made driver calls: dev=%d get=%d set=%d", devCalls.Load(), getCalls.Load(), setCalls.Load())
	}

	// 2. Sub-48KiB launch queries current default once, makes 0 SetAttribute calls,
	// and caches 49152 so subsequent <=48KiB launches make 0 driver calls.
	if err := SmemModDynamicShared(&mu, &highWater, 16384, devAttr, kernAttr, setKernAttr); err != nil {
		t.Fatal(err)
	}
	if setCalls.Load() != 0 || highWater.Load() != 49152 {
		t.Fatalf("sub-48KiB launch: setCalls=%d highWater=%d, want 0 and 49152", setCalls.Load(), highWater.Load())
	}
	prevDev, prevGet := devCalls.Load(), getCalls.Load()
	for range 100 {
		if err := SmemModDynamicShared(&mu, &highWater, 32768, devAttr, kernAttr, setKernAttr); err != nil {
			t.Fatal(err)
		}
	}
	if devCalls.Load() != prevDev || getCalls.Load() != prevGet || setCalls.Load() != 0 {
		t.Fatalf("repeated <=48KiB launches made extra driver calls: dev=%d->%d get=%d->%d set=%d",
			prevDev, devCalls.Load(), prevGet, getCalls.Load(), setCalls.Load())
	}

	// 3. Injected SetAttribute error must not advance highWater.
	failNextSet.Store(true)
	if err := SmemModDynamicShared(&mu, &highWater, 65536, devAttr, kernAttr, setKernAttr); err == nil {
		t.Fatal("expected injected SetAttribute error")
	}
	if highWater.Load() != 49152 {
		t.Fatalf("failed SetAttribute poisoned highWater = %d", highWater.Load())
	}
	failNextSet.Store(false)

	// 4. First 64 KiB launch calls SetAttribute once; 100 subsequent decode launches make 0 extra driver calls.
	setCalls.Store(0)
	if err := SmemModDynamicShared(&mu, &highWater, 65536, devAttr, kernAttr, setKernAttr); err != nil {
		t.Fatal(err)
	}
	if setCalls.Load() != 1 || configuredDyn.Load() != 65536 || highWater.Load() != 65536 {
		t.Fatalf("64KiB opt-in: setCalls=%d configured=%d highWater=%d", setCalls.Load(), configuredDyn.Load(), highWater.Load())
	}
	prevDev, prevGet = devCalls.Load(), getCalls.Load()
	for range 100 {
		if err := SmemModDynamicShared(&mu, &highWater, 65536, devAttr, kernAttr, setKernAttr); err != nil {
			t.Fatal(err)
		}
	}
	if devCalls.Load() != prevDev || getCalls.Load() != prevGet || setCalls.Load() != 1 {
		t.Fatalf("repeated 64KiB decode launches incurred extra driver calls: dev=%d->%d get=%d->%d set=%d",
			prevDev, devCalls.Load(), prevGet, getCalls.Load(), setCalls.Load())
	}

	// 5. Over-opt-in (99329 + 2048 = 101377 > 101376) fails loudly without calling SetAttribute.
	err := SmemModDynamicShared(&mu, &highWater, 99329, devAttr, kernAttr, setKernAttr)
	if err == nil || !strings.Contains(err.Error(), "99329") || !strings.Contains(err.Error(), "101376") {
		t.Fatalf("over-optin error = %v", err)
	}
	if setCalls.Load() != 1 || highWater.Load() != 65536 {
		t.Fatalf("over-optin altered state: setCalls=%d highWater=%d", setCalls.Load(), highWater.Load())
	}

	// 6. Concurrent monotonic raise to exact max (99328 + 2048 == 101376) under -race.
	var wg sync.WaitGroup
	for _, req := range []uint32{70000, 80000, 90000, 99328, 65536, 85000} {
		wg.Add(1)
		go func(sz uint32) {
			defer wg.Done()
			if err := SmemModDynamicShared(&mu, &highWater, sz, devAttr, kernAttr, setKernAttr); err != nil {
				t.Errorf("concurrent DynamicShared(%d): %v", sz, err)
			}
		}(req)
	}
	wg.Wait()
	if highWater.Load() != 99328 || configuredDyn.Load() != 99328 {
		t.Fatalf("after concurrent raises: highWater=%d configured=%d, want 99328", highWater.Load(), configuredDyn.Load())
	}
}
`
	if err := os.WriteFile(filepath.Join(dir, "smem_cache_test.go"), []byte(cacheProbe), 0o600); err != nil {
		t.Fatal(err)
	}
	compileAndTestGenerated(t, baseWork, dir)
}

func TestNVRTCFlagsAndProvenance(t *testing.T) {
	// 1. Bad -nvrtc-flag refusals.
	for _, tc := range []struct {
		flag, want string
	}{
		{"", "cannot be empty"},
		{"   ", "cannot be empty"},
		{" --use_fast_math", "whitespace"},
		{"--use_fast_math\x00", "NUL"},
		{"--gpu-architecture=sm_90", "target architecture"},
		{"-arch=sm_80", "target architecture"},
		{"-arch", "target architecture"},
		{"-DFOO=1", "use -D"},
		{"--define-macro=FOO=1", "use -D"},
		{"-Ishim", "use -I"},
		{"--include-path=shim", "use -I"},
		{"-std=c++17", "use -std"},
		{"--std=c++20", "use -std"},
	} {
		if err := validateNVRTCFlag(tc.flag); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("validateNVRTCFlag(%q) = %v, want substring %q", tc.flag, err, tc.want)
		}
	}

	// 2. Deterministic ModuleHash across directories + sensitivity to every compile input.
	libPath := testLibclangPath(t)
	baseWork := cmdwork.WorkspaceFile(t)

	type buildSpec struct {
		hdr       string
		flags     []string
		defines   []string
		std       string
		inst      string
		extraTest bool
	}
	buildOnce := func(spec buildSpec) string {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "cfg.cuh"), []byte(spec.hdr), 0o600); err != nil {
			t.Fatal(err)
		}
		cu := `#include "cfg.cuh"
template <int TileN>
__global__ void k_tmpl(float* out, int n) { (void)out; (void)n; }
`
		if err := os.WriteFile(filepath.Join(dir, "mod.cu"), []byte(cu), 0o600); err != nil {
			t.Fatal(err)
		}
		t.Chdir(dir)
		t.Setenv("GOPACKAGE", "provpkg")
		args := []string{"-libclang", libPath, "-type", "ProvMod", "-std", spec.std, "-instantiate", spec.inst}
		for _, d := range spec.defines {
			args = append(args, "-D", d)
		}
		for _, f := range spec.flags {
			args = append(args, "-nvrtc-flag", f)
		}
		args = append(args, "mod.cu")
		cfg, err := newConfig(args)
		if err != nil {
			t.Fatal(err)
		}
		if err := run(cfg); err != nil {
			t.Fatal(err)
		}
		genBytes, err := os.ReadFile(filepath.Join(dir, "mod.cu.gen.go"))
		if err != nil {
			t.Fatal(err)
		}
		genStr := string(genBytes)
		for _, f := range spec.flags {
			if !strings.Contains(genStr, `nvrtc.WithFlag("`+f+`")`) {
				t.Fatalf("missing WithFlag(%q) in:\n%s", f, genStr)
			}
		}
		if spec.extraTest {
			compileAndTestGenerated(t, baseWork, dir)
		}
		// Extract const ProvModModuleSHA256 = "..."
		const prefix = `const ProvModModuleSHA256 = "`
		idx := strings.Index(genStr, prefix)
		if idx < 0 {
			t.Fatalf("missing ProvModModuleSHA256 in:\n%s", genStr)
		}
		rest := genStr[idx+len(prefix):]
		end := strings.IndexByte(rest, '"')
		if end != 64 {
			t.Fatalf("unexpected hash length %d in %q", end, rest)
		}
		return rest[:end]
	}

	base := buildSpec{
		hdr:       "#define BLOCK_SCALE 1\n",
		flags:     []string{"--use_fast_math", "--ftz=true", "--prec-div=false", "--prec-sqrt=false", "--fmad=true"},
		defines:   []string{"DS4_A=1", "DS4_B=2"},
		std:       "c++17",
		inst:      "run_k=k_tmpl<32>",
		extraTest: true,
	}
	h1 := buildOnce(base)
	baseCopy := base
	baseCopy.extraTest = false
	h2 := buildOnce(baseCopy)
	if h1 != h2 {
		t.Fatalf("ModuleHash is not deterministic across directories: %s != %s", h1, h2)
	}

	variants := []struct {
		name string
		mod  func(*buildSpec)
	}{
		{"reordered_nvrtc_flags", func(s *buildSpec) {
			s.flags = []string{"--ftz=true", "--use_fast_math", "--prec-div=false", "--prec-sqrt=false", "--fmad=true"}
		}},
		{"added_nvrtc_flag", func(s *buildSpec) {
			s.flags = append(append([]string(nil), s.flags...), "-lineinfo")
		}},
		{"reordered_defines", func(s *buildSpec) {
			s.defines = []string{"DS4_B=2", "DS4_A=1"}
		}},
		{"changed_std", func(s *buildSpec) {
			s.std = "c++20"
		}},
		{"changed_header_bytes", func(s *buildSpec) {
			s.hdr = "#define BLOCK_SCALE 2\n"
		}},
		{"changed_template_arg", func(s *buildSpec) {
			s.inst = "run_k=k_tmpl<64>"
		}},
	}
	for _, v := range variants {
		t.Run(v.name, func(t *testing.T) {
			cand := baseCopy
			v.mod(&cand)
			got := buildOnce(cand)
			if got == h1 {
				t.Fatalf("ModuleHash unchanged (%s) under %s", got, v.name)
			}
		})
	}
}

func TestGeneratedCubinVetAndSASSDeterminism_HostControls(t *testing.T) {
	libPath := testLibclangPath(t)
	baseWork := cmdwork.WorkspaceFile(t)

	dir := t.TempDir()
	cu := `
extern "C" __global__ void clean_kern(float* out, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) out[i] = (float)i;
}

extern "C" __global__ void allow_kern(float* out, int n) {
	(void)out; (void)n;
}
`
	if err := os.WriteFile(filepath.Join(dir, "vet.cu"), []byte(cu), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Chdir(dir)
	t.Setenv("GOPACKAGE", "vetpkg")
	cfg, err := newConfig([]string{
		"-libclang", libPath,
		"-type", "VetMod",
		"-std", "c++17",
		"-allow-fp-atomic", "allow_kern",
		"vet.cu",
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := run(cfg); err != nil {
		t.Fatal(err)
	}

	controls := `package vetpkg

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"fmt"
	"strings"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

type synthKernelSpec struct {
	name        string
	params      []int
	sharedBytes int
	regs        int
	reqNTID     [3]int
}

func buildTestCubin(sm uint32, kernels []synthKernelSpec) []byte {
	type sec struct {
		name string
		typ  elf.SectionType
		data []byte
	}
	strtab := []byte{0}
	symtab := make([]byte, 24) // null symbol
	var nvinfo bytes.Buffer

	secs := []sec{
		{typ: elf.SHT_NULL},
		{name: ".shstrtab", typ: elf.SHT_STRTAB},
		{name: ".strtab", typ: elf.SHT_STRTAB},
		{name: ".symtab", typ: elf.SHT_SYMTAB},
	}

	for idx, k := range kernels {
		symIdx := uint32(idx + 1)
		namePos := uint32(len(strtab))
		strtab = append(strtab, []byte(k.name)...)
		strtab = append(strtab, 0)
		sym := make([]byte, 24)
		binary.LittleEndian.PutUint32(sym[0:4], namePos)
		sym[4] = byte(elf.STT_FUNC)
		binary.LittleEndian.PutUint16(sym[6:], uint16(len(secs)))
		binary.LittleEndian.PutUint64(sym[16:], 16)
		symtab = append(symtab, sym...)

		var nvinfoK bytes.Buffer
		off := 0
		for ord, sz := range k.params {
			rec := make([]byte, 16)
			rec[0] = elfinspect.FormatSVal
			rec[1] = elfinspect.AttrKParamInfo
			binary.LittleEndian.PutUint16(rec[2:4], 12)
			binary.LittleEndian.PutUint16(rec[8:10], uint16(ord))
			binary.LittleEndian.PutUint16(rec[10:12], uint16(off))
			binary.LittleEndian.PutUint32(rec[12:16], uint32(sz)<<18)
			nvinfoK.Write(rec)
			off += sz
		}
		bank := []byte{elfinspect.FormatSVal, elfinspect.AttrParamCBank, 8, 0, 0, 0, 0, 0, 0x60, 1, 0, 0}
		binary.LittleEndian.PutUint16(bank[10:], uint16(off))
		nvinfoK.Write(bank)
		cbank := make([]byte, 4)
		cbank[0] = elfinspect.FormatHVal
		cbank[1] = elfinspect.AttrCBankParamSize
		binary.LittleEndian.PutUint16(cbank[2:4], uint16(off))
		nvinfoK.Write(cbank)

		if k.reqNTID != ([3]int{}) {
			req := make([]byte, 16)
			req[0] = elfinspect.FormatSVal
			req[1] = cudasass.AttrReqNTID
			binary.LittleEndian.PutUint16(req[2:4], 12)
			binary.LittleEndian.PutUint32(req[4:8], uint32(k.reqNTID[0]))
			binary.LittleEndian.PutUint32(req[8:12], uint32(k.reqNTID[1]))
			binary.LittleEndian.PutUint32(req[12:16], uint32(k.reqNTID[2]))
			nvinfoK.Write(req)
		}

		regRec := make([]byte, 12)
		regRec[0] = elfinspect.FormatSVal
		regRec[1] = elfinspect.AttrRegCount
		binary.LittleEndian.PutUint16(regRec[2:4], 8)
		binary.LittleEndian.PutUint32(regRec[4:8], symIdx)
		binary.LittleEndian.PutUint32(regRec[8:12], uint32(k.regs))
		nvinfo.Write(regRec)

		secs = append(secs,
			sec{name: ".text." + k.name, typ: elf.SHT_PROGBITS, data: []byte{0x4d, 0x79, 0, 0, 0, 0, 0, 0, 0, 0, 0x80, 3, 0, 0xea, 0x0f, 0}}, // EXIT
			sec{name: ".nv.shared." + k.name, typ: elf.SHT_PROGBITS, data: make([]byte, k.sharedBytes)},
			sec{name: ".nv.info." + k.name, typ: elf.SHT_PROGBITS, data: nvinfoK.Bytes()},
		)
	}
	secs = append(secs, sec{name: ".nv.info", typ: elf.SHT_PROGBITS, data: nvinfo.Bytes()})
	// A tkinfo descriptor with version 2 and the -arch option at blob offset 0.
	note := make([]byte, 48)
	copy(note[12:], "NVIDIA Corp")
	note = append(note, fmt.Sprintf("-arch sm_%d\x00", sm)...)
	binary.LittleEndian.PutUint32(note[0:], 12)
	binary.LittleEndian.PutUint32(note[4:], uint32(len(note)-24))
	binary.LittleEndian.PutUint32(note[8:], 2000)
	binary.LittleEndian.PutUint32(note[24:], 2)
	secs = append(secs, sec{name: ".note.nv.tkinfo", typ: elf.SHT_NOTE, data: note})
	secs[2].data = strtab
	secs[3].data = symtab

	var shstr bytes.Buffer
	shstr.WriteByte(0)
	nameOff := make([]uint32, len(secs))
	for i := 1; i < len(secs); i++ {
		nameOff[i] = uint32(shstr.Len())
		shstr.WriteString(secs[i].name + "\x00")
	}
	secs[1].data = shstr.Bytes()

	b := make([]byte, 64)
	copy(b, elf.ELFMAG)
	b[elf.EI_CLASS] = byte(elf.ELFCLASS64)
	b[elf.EI_DATA] = byte(elf.ELFDATA2LSB)
	b[elf.EI_VERSION] = byte(elf.EV_CURRENT)
	b[elf.EI_OSABI] = 0x33
	b[elf.EI_ABIVERSION] = 7
	binary.LittleEndian.PutUint16(b[16:18], uint16(elf.ET_EXEC))
	binary.LittleEndian.PutUint16(b[18:20], 190) // EM_CUDA
	binary.LittleEndian.PutUint32(b[20:24], 1)
	// ELF e_flags stores SM version in low/high bits (sm << 16 | sm for CUDA 7+ ABI).
	eflags := (sm << 16) | sm
	binary.LittleEndian.PutUint32(b[48:52], eflags)
	binary.LittleEndian.PutUint16(b[52:54], 64)
	binary.LittleEndian.PutUint16(b[58:60], 64)
	binary.LittleEndian.PutUint16(b[60:62], uint16(len(secs)))
	binary.LittleEndian.PutUint16(b[62:64], 1)

	off := make([]uint64, len(secs))
	for i := range secs {
		if len(secs[i].data) > 0 {
			off[i] = uint64(len(b))
			b = append(b, secs[i].data...)
		}
	}
	binary.LittleEndian.PutUint64(b[40:48], uint64(len(b)))
	for i, s := range secs {
		h := make([]byte, 64)
		binary.LittleEndian.PutUint32(h[0:4], nameOff[i])
		binary.LittleEndian.PutUint32(h[4:8], uint32(s.typ))
		binary.LittleEndian.PutUint64(h[24:32], off[i])
		binary.LittleEndian.PutUint64(h[32:40], uint64(len(s.data)))
		if s.typ == elf.SHT_SYMTAB {
			binary.LittleEndian.PutUint32(h[40:44], 2) // link to .strtab
			binary.LittleEndian.PutUint32(h[44:48], 1)
			binary.LittleEndian.PutUint64(h[56:64], 24)
		}
		b = append(b, h...)
	}
	return b
}

func TestCubinVetHostControls(t *testing.T) {
	syms := []string{"clean_kern", "allow_kern"}

	// Positive control: valid SM 90 CUBIN with exact [8, 4] parameter sizes for both kernels.
	valid := buildTestCubin(90, []synthKernelSpec{
		{name: "clean_kern", params: []int{8, 4}, regs: 32, reqNTID: [3]int{128, 1, 1}},
		{name: "allow_kern", params: []int{8, 4}, regs: 32, reqNTID: [3]int{128, 1, 1}},
	})
	coverage, err := VetModCheckCubin(valid, 9, 0, syms)
	// A host build may lack both ISA tables and nvdisasm. Metadata
	// must still be checked, but that alone cannot pass qualification.
	for _, name := range []string{"target", "abi", "static-headroom"} {
		c := coverage[name]
		if c.Requested != 2 || c.Checked != 2 || c.Failed != 0 || c.Unavailable != 0 {
			t.Fatalf("%s coverage = %+v, err = %v", name, c, err)
		}
	}
	if (coverage["decode"].Unavailable != 0) != (err != nil) {
		t.Fatalf("decode coverage = %+v, err = %v", coverage, err)
	}
	// A missing text section leaves the metadata intact but blocks the audit.
	noCode := bytes.Replace(valid, []byte(".text.clean_kern"), []byte(".gone.clean_kern"), 1)
	coverage, err = VetModCheckCubin(noCode, 9, 0, syms)
	if err == nil || coverage["decode"].Unavailable < 1 || coverage["resources"].Checked > 1 {
		t.Fatalf("missing code: coverage = %+v, err = %v", coverage, err)
	}

	// Negative control 1: malformed cubin.
	if _, err := VetModCheckCubin([]byte("not-an-elf"), 9, 0, syms); err == nil {
		t.Fatal("malformed cubin accepted")
	}

	// Negative control 2: wrong target SM (sm_90 cubin on 8.0 device).
	if _, err := VetModCheckCubin(valid, 8, 0, syms); err == nil || !strings.Contains(err.Error(), "does not run on") {
		t.Fatalf("incompatible target accepted: %v", err)
	}

	// Negative control 3: missing kernel in cubin.
	missing := buildTestCubin(90, []synthKernelSpec{
		{name: "clean_kern", params: []int{8, 4}, regs: 32},
	})
	if _, err := VetModCheckCubin(missing, 9, 0, syms); err == nil || !strings.Contains(err.Error(), "allow_kern") {
		t.Fatalf("missing kernel accepted: %v", err)
	}

	// Negative control 4: wrong .nv.info parameter byte size (8 instead of 4 for int n).
	badParam := buildTestCubin(90, []synthKernelSpec{
		{name: "clean_kern", params: []int{8, 8}, regs: 32},
		{name: "allow_kern", params: []int{8, 4}, regs: 32},
	})
	if _, err := VetModCheckCubin(badParam, 9, 0, syms); err == nil || !strings.Contains(err.Error(), "EIATTR_KPARAM_INFO") {
		t.Fatalf("wrong parameter width accepted: %v", err)
	}

	// Negative control 5: register file headroom overflow (255 regs * 512 threads > 65536).
	badRegs := buildTestCubin(90, []synthKernelSpec{
		{name: "clean_kern", params: []int{8, 4}, regs: 255, reqNTID: [3]int{512, 1, 1}},
		{name: "allow_kern", params: []int{8, 4}, regs: 32},
	})
	if _, err := VetModCheckCubin(badRegs, 9, 0, syms); err == nil || !strings.Contains(err.Error(), "register file") {
		t.Fatalf("register file overflow accepted: %v", err)
	}
}

func TestSASSDeterminismHostControls(t *testing.T) {
	syms := []string{"clean_kern", "allow_kern"}

	// Positive + Adjacent controls: SR_CTAID.X (blockIdx, untainted), ATOMS.ADD.F32 (shared atomic,
	// deterministic within CTA barrier), ATOMG.E.ADD.U32 (integer atomic), and allowlisted REDG.E.ADD.F32.RN on allow_kern.
	cleanAndAllowlisted := ` + "`" + `
		Function : clean_kern
	.headerflags	@"EF_CUDA_SM90"
        /*0000*/                   S2R R0, SR_CTAID.X ;
        /*0010*/                   S2R R1, SR_TID.X ;
        /*0020*/                   ATOMS.ADD.F32 RZ, [R1], R0 ;
        /*0030*/                   ATOMG.E.ADD.U32 RZ, [R2.64], R1 ;
        /*0040*/                   FADD R3, R0, R1 ;
        /*0050*/                   EXIT ;

		Function : allow_kern
	.headerflags	@"EF_CUDA_SM90"
        /*0000*/                   REDG.E.ADD.F32.RN [R2.64], R4 ;
        /*0010*/                   EXIT ;
` + "`" + `
	dis, err := cudasass.ParseString(cleanAndAllowlisted)
	if err != nil {
		t.Fatal(err)
	}
	decode := func(d *cudasass.Disassembly) func(string) (*cudasass.Function, error) {
		return func(sym string) (*cudasass.Function, error) { return d.Function(sym), nil }
	}
	r := VetModCheckSASSDeterminism(syms, decode(dis))
	if len(r.Findings) != 0 || r.Checked != 2 || r.AllowlistedFPAtomics != 1 || r.ActiveFPAtomics != 0 {
		t.Fatalf("clean + allowlisted SASS failed: %+v", r)
	}

	// Planted defect 1: active global FP atomic on non-allowlisted clean_kern MUST fail.
	plantedFPAtomic := ` + "`" + `
		Function : clean_kern
	.headerflags	@"EF_CUDA_SM90"
        /*0000*/                   REDG.E.ADD.F32.RN [R2.64], R4 ;
        /*0010*/                   EXIT ;

		Function : allow_kern
	.headerflags	@"EF_CUDA_SM90"
        /*0000*/                   EXIT ;
` + "`" + `
	disAtomic, err := cudasass.ParseString(plantedFPAtomic)
	if err != nil {
		t.Fatal(err)
	}
	r = VetModCheckSASSDeterminism(syms, decode(disAtomic))
	if r.ActiveFPAtomics != 1 || len(r.Findings) != 1 || !strings.Contains(r.Findings[0], "clean_kern") || !strings.Contains(r.Findings[0], "fp-atomic") {
		t.Fatalf("active FP atomic on non-allowlisted kernel accepted: %+v", r)
	}

	// Planted defect 2: SR_NCTAID grid-tainted FP reduction MUST fail even on allow_kern.
	plantedTaint := ` + "`" + `
		Function : clean_kern
	.headerflags	@"EF_CUDA_SM90"
        /*0000*/                   EXIT ;

		Function : allow_kern
	.headerflags	@"EF_CUDA_SM90"
        /*0000*/                   S2R R2, SR_NCTAID.X ;
        /*0010*/                   FADD R4, R4, R2 ;
        /*0020*/                   EXIT ;
` + "`" + `
	disTaint, err := cudasass.ParseString(plantedTaint)
	if err != nil {
		t.Fatal(err)
	}
	r = VetModCheckSASSDeterminism(syms, decode(disTaint))
	if len(r.Findings) != 1 || !strings.Contains(r.Findings[0], "grid-tainted-reduction") {
		t.Fatalf("grid-tainted reduction accepted: %+v", r)
	}

	// A finding or decode failure in the first kernel must not hide the second.
	for _, first := range []*cudasass.Function{disAtomic.Function(syms[0]), nil} {
		r = VetModCheckSASSDeterminism(syms, func(sym string) (*cudasass.Function, error) {
			if sym == syms[0] {
				if first == nil { return nil, fmt.Errorf("decode unavailable") }
				return first, nil
			}
			return disTaint.Function(sym), nil
		})
		if len(r.Findings) != 2 || !strings.Contains(r.Findings[1], "grid-tainted-reduction") {
			t.Fatalf("incomplete audit: %+v", r)
		}
		if first == nil && (r.Checked != 1 || !strings.Contains(r.Findings[0], "decode unavailable")) {
			t.Fatalf("decode failure hidden: %+v", r)
		}
	}
}
`
	if err := os.WriteFile(filepath.Join(dir, "vet_controls_test.go"), []byte(controls), 0o600); err != nil {
		t.Fatal(err)
	}
	compileAndTestGenerated(t, baseWork, dir)
}

func TestDeviceOnlyAndCXXGlobals_UpstreamAndSynthetic(t *testing.T) {
	libPath := testLibclangPath(t)
	baseWork := cmdwork.WorkspaceFile(t)

	// 1. Self-contained mixed host + device + C++ static/namespaced globals fixture.
	dir := t.TempDir()
	mixedHdr := `#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <pthread.h>
#include <cublas_v2.h>

#define MIXED_MAGIC 77

struct HostCatalogRecord {
	std::string name;
	std::vector<uint64_t> spans;
	virtual ~HostCatalogRecord() = default;
};

struct HostScopeGuard {
	bool active;
	HostScopeGuard(bool on) : active(on) {}
	~HostScopeGuard() { active = false; }
};

struct DeviceTileCfg {
	uint32_t width;
	uint32_t rows;
};

struct BlockWithAnonUnion {
	__extension__ union {
		float d4[4];
		__half2 ds4[4];
	};
	int8_t qs[32];
};

#ifdef __APPLE__
enum { APPLE_ONLY_LOOKAHEAD = 4 };
#endif

constexpr uint32_t align16_helper(uint32_t x) {
	return (x + 15u) & ~15u;
}

static int g_host_counter = 0;
static const void *g_model_host_base;
static const char *g_model_device_base;
static const void *g_support_host_base = nullptr;
static const int kDeviceBlock = 256;

static const __device__ uint8_t ksigns_table[4] = {1, 2, 4, 8};

namespace tbl {
__device__ __constant__ uint32_t iq_grid[2] = {0x11223344u, 0x55667788u};
}

bool host_open_catalog(const char* path, HostCatalogRecord* out);
`
	mixedCU := `#include "mixed.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <unistd.h>

static bool host_helper(const char* env_name) {
	static int cached = -1;
	if (cached < 0) cached = (env_name != nullptr) ? 1 : 0;
	return cached != 0;
}

__device__ static float scale_elem(float x, uint32_t idx) {
	return x * (float)ksigns_table[idx & 3u] + (float)(tbl::iq_grid[idx & 1u] & 0xffu);
}

__global__ static void repack_static_kernel(__half* dq, const float* src, const BlockWithAnonUnion* blk, DeviceTileCfg cfg) {
	uint32_t i = blockIdx.x * (uint32_t)kDeviceBlock + threadIdx.x;
	if (i < align16_helper(cfg.width * cfg.rows)) {
		(void)dq; (void)blk;
		(void)scale_elem(src[i], i);
	}
}

template <bool Scale2>
__global__ static void norm_tmpl_kernel(float* out, const float* x, uint32_t n) {
	uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) out[i] = Scale2 ? x[i] * 2.0f : x[i];
}

extern "C" int host_launch_repack(__half* dq, const float* src, uint32_t w, uint32_t r) {
	HostScopeGuard g(host_helper("DS4_TEST"));
	g_host_counter++;
	DeviceTileCfg cfg{w, r};
	repack_static_kernel<<<(w * r + 255u) / 256u, 256>>>(dq, src, nullptr, cfg);
	norm_tmpl_kernel<true><<<(w + 255u) / 256u, 256>>>(nullptr, src, w);
	return g.active ? 1 : 0;
}
`
	hdrPath := filepath.Join(dir, "mixed.cuh")
	cuPath := filepath.Join(dir, "mixed.cu")
	if err := os.WriteFile(hdrPath, []byte(mixedHdr), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cuPath, []byte(mixedCU), 0o600); err != nil {
		t.Fatal(err)
	}
	wantCUSum := sha256.Sum256([]byte(mixedCU))
	wantCUSHA := hex.EncodeToString(wantCUSum[:])

	t.Chdir(dir)
	t.Setenv("GOPACKAGE", "devonlypkg")
	cfg, err := newConfig([]string{
		"-libclang", libPath,
		"-type", "DevOnlyMod",
		"-std", "c++17",
		"-device-only",
		"-instantiate", "norm_scaled=norm_tmpl_kernel<true>",
		"mixed.cu",
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := run(cfg); err != nil {
		t.Fatal(err)
	}

	// Verify -globals=none and -macros=none suppress globals and macros cleanly.
	cfgNone, err := newConfig([]string{
		"-libclang", libPath,
		"-type", "DevOnlyNoneMod",
		"-prefix", "None",
		"-o", "mixed_none.gen.go",
		"-std", "c++17",
		"-device-only",
		"-globals", "none",
		"-macros", "none",
		"-instantiate", "norm_scaled=norm_tmpl_kernel<false>",
		"mixed.cu",
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := run(cfgNone); err != nil {
		t.Fatal(err)
	}
	noneBytes, err := os.ReadFile(filepath.Join(dir, "mixed_none.gen.go"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(noneBytes), "MixedMagic") || strings.Contains(string(noneBytes), "KsignsTable") {
		t.Fatalf("-globals=none / -macros=none leaked globals or macros:\n%s", noneBytes)
	}
	mainGenBytes, err := os.ReadFile(filepath.Join(dir, "mixed.cu.gen.go"))
	if err != nil {
		t.Fatal(err)
	}
	mainTestBytes, err := os.ReadFile(filepath.Join(dir, "mixed.cu.gen_test.go"))
	if err != nil {
		t.Fatal(err)
	}
	// Gate A 5a: #ifdef __APPLE__ enum must not be bound on macOS host.
	if strings.Contains(string(mainGenBytes), "AppleOnlyLookahead") || strings.Contains(string(mainTestBytes), "APPLE_ONLY_LOOKAHEAD") {
		t.Fatalf("#ifdef __APPLE__ enum leaked into generated output")
	}
	// Gate A 5b: struct with anonymous union of __half2 must be opaque [N]byte without default-ctor layout guard.
	if !strings.Contains(string(mainGenBytes), "type BlockWithAnonUnion [48]byte") {
		t.Fatalf("expected opaque BlockWithAnonUnion [48]byte in:\n%s", mainGenBytes)
	}
	if strings.Contains(string(mainTestBytes), "__is_trivially_constructible(BlockWithAnonUnion)") {
		t.Fatalf("opaque union-bearing struct emitted trivial-constructibility static_assert:\n%s", mainTestBytes)
	}
	// Gate A 3 & 4: DeviceOnlyPreamble defines __extension__ under __CUDACC_RTC__, and DeviceOnlyHeaders guards #pragma once by content hash.
	if !strings.Contains(string(mainGenBytes), "#define __extension__") || !strings.Contains(string(mainGenBytes), "__CUDABIND_ONCE_") {
		t.Fatalf("missing __extension__ NVRTC guard or #pragma once content guard in:\n%s", mainGenBytes)
	}

	probe := `package devonlypkg

import (
	"strings"
	"testing"
)

func TestDeviceOnlyVerbatimProvenanceAndFilter(t *testing.T) {
	var m *DevOnlyMod
	p := m.Provenance()
	if !p.DeviceOnly {
		t.Fatal("Provenance().DeviceOnly = false, want true")
	}
	foundCU := false
	for _, f := range p.Files {
		if f.Path == "mixed.cu" {
			foundCU = true
			if f.SHA256 != "` + wantCUSHA + `" {
				t.Fatalf("mixed.cu SHA256 = %s, want verbatim %s", f.SHA256, "` + wantCUSHA + `")
			}
		}
	}
	if !foundCU {
		t.Fatal("mixed.cu missing from Provenance().Files")
	}

	rawCU, err := DevOnlyModFiles.ReadFile("mixed.cu")
	if err != nil {
		t.Fatal(err)
	}
	filteredCU, err := DevOnlyModDeviceOnly("mixed.cu", rawCU)
    if err != nil { t.Fatal(err) }
    if filteredCU != ` + strconv.Quote(deviceOnlyCUDA(mixedCU)) + ` { t.Fatal("projected source differs from clang input") }
    hdr, err := DevOnlyModFiles.ReadFile("mixed.cuh")
    if err != nil { t.Fatal(err) }
    filteredHdr, err := DevOnlyModDeviceOnly("mixed.cuh", hdr)
    if err != nil { t.Fatal(err) }
    if filteredHdr != ` + strconv.Quote(deviceOnlyCUDA(mixedHdr)) + ` { t.Fatal("projected header differs from clang input") }
    if _, err := DevOnlyModDeviceOnly("mixed.cu", nil); err == nil { t.Fatal("accepted truncated source") }
	if strings.Count(filteredCU, "\n") != strings.Count(string(rawCU), "\n") {
		t.Fatalf("DeviceOnly changed line count: got %d, want %d", strings.Count(filteredCU, "\n"), strings.Count(string(rawCU), "\n"))
	}
	if strings.Contains(filteredCU, "<<<") || strings.Contains(filteredCU, "host_launch_repack") || strings.Contains(filteredCU, "host_helper") {
		t.Fatalf("DeviceOnly leaked host function or <<< launch:\n%s", filteredCU)
	}
	if !strings.Contains(filteredCU, "repack_static_kernel") || !strings.Contains(filteredCU, "norm_tmpl_kernel") {
		t.Fatalf("DeviceOnly dropped device kernel:\n%s", filteredCU)
	}
	if strings.Count(filteredHdr, "\n") != strings.Count(string(hdr), "\n") {
		t.Fatalf("DeviceOnly changed mixed.cuh line count: got %d, want %d", strings.Count(filteredHdr, "\n"), strings.Count(string(hdr), "\n"))
	}
	// Gate A 1: static const <ptr> *g_... host pointer globals must be elided, while static const int kDeviceBlock = 256 stays.
	for _, hostPtrGlobal := range []string{"g_model_host_base", "g_model_device_base", "g_support_host_base"} {
		if strings.Contains(filteredHdr, hostPtrGlobal) {
			t.Fatalf("DeviceOnly leaked host pointer global %s:\n%s", hostPtrGlobal, filteredHdr)
		}
	}
	if !strings.Contains(filteredHdr, "kDeviceBlock = 256") {
		t.Fatalf("DeviceOnly dropped scalar const kDeviceBlock:\n%s", filteredHdr)
	}
	// Gate A 2: unannotated constexpr function must receive __host__ __device__ execution-space annotation.
	if !strings.Contains(filteredHdr, "__host__ __device__ constexpr uint32_t align16_helper") {
		t.Fatalf("DeviceOnly did not annotate constexpr function with __host__ __device__:\n%s", filteredHdr)
	}

	// Verify C++ globals (ksigns_table and tbl::iq_grid) generated typed getters.
	var zeroMod DevOnlyMod
	if got := zeroMod.globalSym(0); got != "ksigns_table" {
		t.Fatalf("globalSym(0) = %q, want ksigns_table", got)
	}
	if got := zeroMod.globalSym(1); got != "tbl::iq_grid" {
		t.Fatalf("globalSym(1) = %q, want tbl::iq_grid", got)
	}
}
`
	if err := os.WriteFile(filepath.Join(dir, "devonly_probe_test.go"), []byte(probe), 0o600); err != nil {
		t.Fatal(err)
	}
	compileAndTestGenerated(t, baseWork, dir)

	// 2. If verbatim upstream DS4 tree is staged on this workstation, verify
	// deviceOnlyCUDA across real upstream files and run end-to-end cudabind
	// generation + Go compilation on verbatim cuda/mmq/ds4_repack.{cu,h}.
	t.Run("DS4", func(t *testing.T) {
		upstreamRoot := os.Getenv("CUDABIND_DS4_ROOT")
		if upstreamRoot == "" {
			t.Skip("set CUDABIND_DS4_ROOT to an absolute path to a ds4 checkout")
		}
		if !filepath.IsAbs(upstreamRoot) {
			t.Fatal("CUDABIND_DS4_ROOT must be absolute")
		}
		globalRe := regexp.MustCompile(`\b__global__\b`)
		for _, rel := range []string{
			"cuda/mmq/ds4_repack.cu",
			"cuda/mmq/quantize.cu",
			"cuda/mmq/ds4_mmq_d2r.cu",
			"cuda/mmq/ds4_mmq.cu",
			"cuda/mmq/common.cuh",
			"cuda/mmq/mmq.cuh",
			"ds4_deepseek41_cuda.cuh",
			"ds4_cuda.cu",
		} {
			rawBytes, rerr := os.ReadFile(filepath.Join(upstreamRoot, filepath.FromSlash(rel)))
			if rerr != nil {
				t.Fatalf("read upstream %s: %v", rel, rerr)
			}
			raw := string(rawBytes)
			filtered := deviceOnlyCUDA(raw)
			checkProjection(t, raw, filtered)
			if gotNL, wantNL := strings.Count(filtered, "\n"), strings.Count(raw, "\n"); gotNL != wantNL {
				t.Fatalf("upstream %s line count = %d, want %d", rel, gotNL, wantNL)
			}
			cleanedFiltered := string(doFilter_clean(filtered))
			if strings.Contains(cleanedFiltered, "<<<") {
				t.Fatalf("upstream %s still contains host <<< launch after deviceOnlyCUDA", rel)
			}
			wantGlobals := len(globalRe.FindAllStringIndex(string(doFilter_clean(raw)), -1))
			gotGlobals := len(globalRe.FindAllStringIndex(cleanedFiltered, -1))
			if gotGlobals != wantGlobals {
				t.Fatalf("upstream %s __global__ count after deviceOnlyCUDA = %d, want %d", rel, gotGlobals, wantGlobals)
			}
			if rel == "ds4_cuda.cu" {
				for _, hostPtrGlobal := range []string{
					"g_model_host_base", "g_model_device_base", "g_model_fd_host_base",
					"g_derived_replace_map", "g_mx_tp_split_map", "g_dspark_tp_split_map", "g_support_host_base",
				} {
					if strings.Contains(cleanedFiltered, hostPtrGlobal) {
						t.Fatalf("upstream ds4_cuda.cu still contains host pointer global %s after deviceOnlyCUDA", hostPtrGlobal)
					}
				}
				if !strings.Contains(cleanedFiltered, "__host__ __device__ constexpr size_t tt_align16_const") {
					t.Fatalf("upstream ds4_cuda.cu tt_align16_const missing __host__ __device__ constexpr annotation")
				}
			}
			if rel == "cuda/mmq/common.cuh" {
				if !strings.Contains(cleanedFiltered, "__host__ __device__ constexpr bool ggml_cuda_has_arch(") ||
					!strings.Contains(cleanedFiltered, "__host__ __device__ constexpr int ggml_cuda_highest_compiled_arch(") {
					t.Fatalf("upstream common.cuh constexpr helpers missing __host__ __device__ annotation")
				}
			}
		}

		repackDir := t.TempDir()
		for _, base := range []string{"ds4_repack.cu", "ds4_repack.h"} {
			b, rerr := os.ReadFile(filepath.Join(upstreamRoot, "cuda", "mmq", base))
			if rerr != nil {
				t.Fatal(rerr)
			}
			if werr := os.WriteFile(filepath.Join(repackDir, base), b, 0o600); werr != nil {
				t.Fatal(werr)
			}
		}
		t.Chdir(repackDir)
		t.Setenv("GOPACKAGE", "repackprobe")
		repackCfg, cerr := newConfig([]string{
			"-libclang", libPath,
			"-type", "RepackMod",
			"-std", "c++17",
			"-device-only",
			"-globals", "none",
			"-macros", "none",
			"ds4_repack.cu",
		})
		if cerr != nil {
			t.Fatal(cerr)
		}
		if rerr := run(repackCfg); rerr != nil {
			t.Fatalf("cudabind on verbatim upstream ds4_repack.cu failed: %v", rerr)
		}
		compileAndTestGenerated(t, baseWork, repackDir)

		// Also verify parse+generate on verbatim quantize.cu (template instantiation
		// + C++ static const __device__ tables in ggml-common.h) and ds4_mmq_d2r.cu
		// (anonymous+nested namespace dq8::dense_q8_d2r_kernel + -shared=auto + template).
		mmqDir := t.TempDir()
		mmqUpstream := filepath.Join(upstreamRoot, "cuda", "mmq")
		if err := filepath.WalkDir(mmqUpstream, func(p string, d os.DirEntry, werr error) error {
			if werr != nil {
				return werr
			}
			rel, rerr := filepath.Rel(mmqUpstream, p)
			if rerr != nil {
				return rerr
			}
			if d.IsDir() {
				if rel == "test" {
					return filepath.SkipDir
				}
				return os.MkdirAll(filepath.Join(mmqDir, rel), 0o700)
			}
			b, rerr := os.ReadFile(p)
			if rerr != nil {
				return rerr
			}
			return os.WriteFile(filepath.Join(mmqDir, rel), b, 0o600)
		}); err != nil {
			t.Fatal(err)
		}
		t.Chdir(mmqDir)
		t.Setenv("GOPACKAGE", "mmqprobe")
		qCfg, qerr := newConfig([]string{
			"-libclang", libPath,
			"-type", "QuantMod",
			"-prefix", "Q",
			"-std", "c++17",
			"-arch", "sm_121a",
			"-D", "DS4_CUDA_HAVE_MXF4=1",
			"-device-only",
			"-macros", "none",
			"-instantiate", "quantize_d4=quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4>",
			"quantize.cu",
		})
		if qerr != nil {
			t.Fatal(qerr)
		}
		if rerr := run(qCfg); rerr != nil {
			t.Fatalf("cudabind on verbatim upstream quantize.cu failed: %v", rerr)
		}

		d2rCfg, derr := newConfig([]string{
			"-libclang", libPath,
			"-type", "D2RMod",
			"-prefix", "D2R",
			"-std", "c++17",
			"-arch", "sm_121a",
			"-D", "DS4_CUDA_HAVE_MXF4=1",
			"-device-only",
			"-globals", "none",
			"-macros", "none",
			"-shared", "auto",
			"-instantiate", "build_worklist64=d2r_build_worklist_kernel<64>",
			"ds4_mmq_d2r.cu",
		})
		if derr != nil {
			t.Fatal(derr)
		}
		if rerr := run(d2rCfg); rerr != nil {
			t.Fatalf("cudabind on verbatim upstream ds4_mmq_d2r.cu failed: %v", rerr)
		}
		d2rGen, rerr := os.ReadFile(filepath.Join(mmqDir, "ds4_mmq_d2r.cu.gen.go"))
		if rerr != nil {
			t.Fatal(rerr)
		}
		fn := findFuncDecl(t, d2rGen, "DenseQ8D2rKernel")
		if fn == nil || !strings.Contains(strings.Join(paramNames(fn), ","), "sharedBytes") {
			t.Fatalf("expected DenseQ8D2rKernel with auto-detected sharedBytes in ds4_mmq_d2r.cu.gen.go")
		}
		if !strings.Contains(string(d2rGen), "type D2RBlockQ81Mmq [144]byte") {
			t.Fatalf("expected opaque D2RBlockQ81Mmq [144]byte in ds4_mmq_d2r.cu.gen.go")
		}
		d2rTest, rerr := os.ReadFile(filepath.Join(mmqDir, "ds4_mmq_d2r.cu.gen_test.go"))
		if rerr != nil {
			t.Fatal(rerr)
		}
		if strings.Contains(string(d2rTest), "__is_trivially_constructible(block_q8_1_mmq)") {
			t.Fatalf("ds4_mmq_d2r.cu.gen_test.go emitted __is_trivially_constructible(block_q8_1_mmq)")
		}
		compileAndTestGenerated(t, baseWork, mmqDir)
	})
}
