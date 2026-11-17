package lower

import (
	"encoding/json"
	"flag"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudatool"
	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

var update = flag.Bool("update", false, "rewrite testdata/golden files")

// checkGolden compares got with testdata/golden/name, or rewrites it with -update.
// The goldens are the CUDA that nvcc compile checks (TestGoldensCompile) read.
func checkGolden(t *testing.T, name, got string) {
	t.Helper()
	path := filepath.Join("../../tile/mega/testdata/cudalower_golden", name)
	if *update {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(got), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("%v (run go test -update)", err)
	}
	if string(want) != got {
		t.Errorf("%s differs from emitted source (run go test -update to accept)", path)
	}
}

func relL2(got, want []float32) float64 {
	var num, den float64
	for i := range want {
		d := float64(got[i]) - float64(want[i])
		num += d * d
		den += float64(want[i]) * float64(want[i])
	}
	if den == 0 {
		return math.Sqrt(num)
	}
	return math.Sqrt(num / den)
}

// closeTo reports whether every got[i] is within rel·|want[i]| + abs of want[i].
func closeTo(got, want []float32, rel, abs float64) (int, bool) {
	for i := range want {
		if d := math.Abs(float64(got[i]) - float64(want[i])); d > rel*math.Abs(float64(want[i]))+abs || math.IsNaN(float64(got[i])) {
			return i, false
		}
	}
	return 0, true
}

// TestGoldensCompile compiles every golden translation unit for sm_90a.
//
// With CUDACOMPILECHECK set to a cudacompilecheck binary
// (github.com/tmc/lib/nvidia/x/cmd/cudacompilecheck) it compiles through
// that. It fails unless ptxas reports at least one entry function, and if
// any function spills or ptxas serializes a function's wgmma instructions
// (C7512, C7513, C7519). To compile on another host, such as a Lima VM with
// the toolkit, also set CUDACOMPILECHECK_EXEC to its -exec prefix and
// CUDACOMPILECHECK_NVCC to nvcc's path there:
//
//	CUDACOMPILECHECK=$(go env GOPATH)/bin/cudacompilecheck \
//	CUDACOMPILECHECK_EXEC='limactl shell --workdir / okcnvcc --' \
//	CUDACOMPILECHECK_NVCC=/home/me.linux/venv/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc \
//	go test -run GoldensCompile
//
// Otherwise it runs nvcc from PATH (verified against CUDA 12.8 and CUDA 13.5,
// where -arch=sm_90a also compiles a generic compute_90 pass that the
// __CUDA_ARCH_FEAT_SM90_ALL guards keep free of arch-conditional wgmma and
// setmaxnreg instructions), and skips if there is none.
func TestGoldensCompile(t *testing.T) {
	const (
		wantPreludeWGMMA = `EG_DEV void eg_wgmma_fence() {
#if defined(EG_HOST_EMU)
    eg_emu_wgmma_fence();
#elif defined(__CUDA_ARCH_FEAT_SM90_ALL) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 900))
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#else
    __trap();
#endif
}

EG_DEV void eg_wgmma_commit() {
#if defined(EG_HOST_EMU)
    eg_emu_wgmma_commit();
#elif defined(__CUDA_ARCH_FEAT_SM90_ALL) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 900))
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#else
    __trap();
#endif
}

// eg_wgmma_wait waits until at most n wgmma groups are pending.
template <int n> EG_DEV void eg_wgmma_wait() {
#if defined(EG_HOST_EMU)
    eg_emu_wgmma_wait(n);
#elif defined(__CUDA_ARCH_FEAT_SM90_ALL) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 900))
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(n) : "memory");
#else
    __trap();
#endif
}`
		wantWGMMAGuard      = "#elif defined(__CUDA_ARCH_FEAT_SM90_ALL)\n    asm volatile(\n        \"{\\n.reg .pred p;\\nsetp.ne.b32 p,"
		wantWGMMAError      = "#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 900)\n#error \"wgmma requires sm_90a\"\n#else\n"
		wantWGMMATrap       = "    __trap();\n#endif\n"
		wantSetMaxNRegGuard = "#if !defined(EG_HOST_EMU) && (defined(__CUDA_ARCH_FEAT_SM90_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH__ >= 900)))\n    asm volatile(\"setmaxnreg."
	)
	forEachHelper := func(src string, fn func(helper string)) {
		rest := src
		for {
			i := strings.Index(rest, "EG_DEV ")
			if i < 0 {
				return
			}
			rest = rest[i:]
			end := strings.Index(rest, "\n}")
			if end < 0 {
				fn(rest)
				return
			}
			fn(rest[:end+2])
			rest = rest[end+2:]
		}
	}
	guardErrors := func(name, src string, checkPrelude bool) []string {
		var errs []string
		if checkPrelude && !strings.Contains(src, wantPreludeWGMMA) {
			errs = append(errs, name+" missing exact sm_90a/compute_90 guard on eg_wgmma_fence/commit/wait")
		}
		totalWGMMA := strings.Count(src, "\"wgmma.mma_async.")
		helperWGMMA := 0
		forEachHelper(src, func(helper string) {
			if n := strings.Count(helper, "\"wgmma.mma_async."); n > 0 {
				helperWGMMA += n
				if got := strings.Count(helper, wantWGMMAGuard); got != n {
					errs = append(errs, name+" helper has wgmma.mma_async without exact FEAT_SM90_ALL guard")
				}
				if got := strings.Count(helper, wantWGMMAError); got != n {
					errs = append(errs, name+" helper has wgmma.mma_async without non-Hopper #error guard")
				}
				if got := strings.Count(helper, wantWGMMATrap); got != n {
					errs = append(errs, name+" helper has wgmma.mma_async without compute_90 __trap() fallback")
				}
			}
			if n := strings.Count(helper, "\"wgmma.fence.") + strings.Count(helper, "\"wgmma.commit_group.") + strings.Count(helper, "\"wgmma.wait_group."); n > 0 {
				if got := strings.Count(helper, wantWGMMATrap); got != n {
					errs = append(errs, name+" wgmma fence/commit/wait helper missing compute_90 __trap() fallback")
				}
			}
		})
		if helperWGMMA != totalWGMMA {
			errs = append(errs, name+" has wgmma.mma_async outside EG_DEV helper")
		}
		if n := strings.Count(src, "setmaxnreg."); n > 0 {
			if got := strings.Count(src, wantSetMaxNRegGuard); got != n {
				errs = append(errs, name+" has setmaxnreg instruction without exact feature guard")
			}
		}
		return errs
	}
	checkGuards := func(name, src string, checkPrelude bool) {
		for _, msg := range guardErrors(name, src, checkPrelude) {
			t.Error(msg)
		}
	}
	checkGuards("Prelude", Prelude, true)
	checkGuards("wgmmaFunc", wgmmaFunc("test_wgmma", 64), false)
	checkGuards("wgmmaE4M3Func", wgmmaE4M3Func("test_wgmma_e4m3", 64), false)
	checkGuards("wgmmaRSFunc", wgmmaRSFunc("test_wgmma_rs", 64), false)
	checkGuards("warpSpecHelpers", warpSpecHelpers, false)
	checkGuards("multiarchSM90A", emitArchHardwareDispatchHelper(ArchDispatchPlan{Target: TargetSM90A}), false)
	// Verify that Prelude's three __trap() calls cannot mask a missing __trap() in a wgmma helper.
	if errs := guardErrors("mutant_missing_helper_trap", Prelude+"\n"+strings.Replace(wgmmaFunc("test_wgmma", 64), "    __trap();\n", "", 1), true); len(errs) == 0 {
		t.Fatal("guardErrors accepted a wgmma helper with missing __trap() when combined with Prelude")
	}

	files, err := filepath.Glob(filepath.Join("../../tile/mega/testdata/cudalower_golden", "*.cu"))
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		checkGuards(f, string(b), true)
	}
	nonHopperTargets := []string{"sm_89", "sm_100a", "sm_120"}
	preludeGolden := filepath.Join("../../tile/mega/testdata/cudalower_golden", "rms_norm_gate.cu")
	wgmmaGolden := filepath.Join("../../tile/mega/testdata/cudalower_golden", "moe8_prefill_qkv_wgmma.cu")
	if check := os.Getenv("CUDACOMPILECHECK"); check != "" {
		baseArgs := []string{"-std", "c++20", "-flags", "-O3", "-json", "-no-spill", "-no-wgmma-serial"}
		if x := os.Getenv("CUDACOMPILECHECK_EXEC"); x != "" {
			baseArgs = append(baseArgs, "-exec", x)
		}
		if nvcc := os.Getenv("CUDACOMPILECHECK_NVCC"); nvcc != "" {
			baseArgs = append(baseArgs, "-nvcc", nvcc)
		}
		args := append([]string{"-arch", "sm_90a"}, baseArgs...)
		for _, f := range files {
			t.Run(filepath.Base(f), func(t *testing.T) {
				ctx := testdeadline.Context(t)
				out, err := testdeadline.Command(ctx, check, append(args, f)...).Output()
				if err != nil {
					var stderr []byte
					if ee, ok := err.(*exec.ExitError); ok {
						stderr = ee.Stderr
					}
					t.Fatalf("cudacompilecheck %s: %v\n%s%s", f, testdeadline.Err(ctx, err), out, stderr)
				}
				var reports []struct{ Functions []struct{ Entry bool } }
				if err := json.Unmarshal(out, &reports); err != nil {
					t.Fatalf("cudacompilecheck %s: %v\n%s", f, err, out)
				}
				entries := 0
				for _, r := range reports {
					for _, fn := range r.Functions {
						if fn.Entry {
							entries++
						}
					}
				}
				if entries == 0 {
					t.Errorf("%s: ptxas reported no entry functions", f)
				}
			})
		}
		for _, arch := range nonHopperTargets {
			t.Run("non_hopper/"+arch+"/"+filepath.Base(preludeGolden), func(t *testing.T) {
				archArgs := append([]string{"-arch", arch}, baseArgs...)
				ctx := testdeadline.Context(t)
				out, err := testdeadline.Command(ctx, check, append(archArgs, preludeGolden)...).CombinedOutput()
				if err != nil {
					t.Fatalf("cudacompilecheck -arch %s %s: %v\n%s", arch, preludeGolden, testdeadline.Err(ctx, err), out)
				}
			})
			t.Run("non_hopper/"+arch+"/"+filepath.Base(wgmmaGolden)+"_reject", func(t *testing.T) {
				archArgs := append([]string{"-arch", arch}, baseArgs...)
				ctx := testdeadline.Context(t)
				out, err := testdeadline.Command(ctx, check, append(archArgs, wgmmaGolden)...).CombinedOutput()
				if ctx.Err() != nil {
					t.Fatalf("cudacompilecheck -arch %s %s: %v\n%s", arch, wgmmaGolden, testdeadline.Err(ctx, err), out)
				}
				if err == nil {
					t.Fatalf("cudacompilecheck -arch %s %s succeeded, want #error refusal", arch, wgmmaGolden)
				}
				if !strings.Contains(string(out), "wgmma requires sm_90a") {
					t.Fatalf("cudacompilecheck -arch %s %s failed without expected #error message:\n%s", arch, wgmmaGolden, out)
				}
			})
		}
		return
	}
	nvcc, err := cudatool.LookTool("nvcc", os.Getenv("CUDACOMPILECHECK_NVCC"))
	if err != nil {
		t.Skip("nvcc not found and CUDACOMPILECHECK not set; goldens not compiled")
	}
	if ver, err := testdeadline.Command(testdeadline.Context(t), nvcc, "--version").CombinedOutput(); err == nil {
		t.Logf("nvcc --version:\n%s", strings.TrimSpace(string(ver)))
	}
	for _, f := range files {
		t.Run(filepath.Base(f), func(t *testing.T) {
			obj := filepath.Join(t.TempDir(), "k.o")
			ctx := testdeadline.Context(t)
			out, err := testdeadline.Command(ctx, nvcc, "-std=c++20", "-arch=sm_90a", "-O3", "-c", "-o", obj, f).CombinedOutput()
			if err != nil {
				t.Fatalf("nvcc %s: %v\n%s", f, testdeadline.Err(ctx, err), out)
			}
		})
	}
	for _, arch := range nonHopperTargets {
		t.Run("non_hopper/"+arch+"/"+filepath.Base(preludeGolden), func(t *testing.T) {
			obj := filepath.Join(t.TempDir(), "k.o")
			ctx := testdeadline.Context(t)
			out, err := testdeadline.Command(ctx, nvcc, "-std=c++20", "-arch="+arch, "-O3", "-c", "-o", obj, preludeGolden).CombinedOutput()
			if err != nil {
				t.Fatalf("nvcc -arch=%s %s: %v\n%s", arch, preludeGolden, testdeadline.Err(ctx, err), out)
			}
		})
		t.Run("non_hopper/"+arch+"/"+filepath.Base(wgmmaGolden)+"_reject", func(t *testing.T) {
			obj := filepath.Join(t.TempDir(), "k.o")
			ctx := testdeadline.Context(t)
			out, err := testdeadline.Command(ctx, nvcc, "-std=c++20", "-arch="+arch, "-O3", "-c", "-o", obj, wgmmaGolden).CombinedOutput()
			if ctx.Err() != nil {
				t.Fatalf("nvcc -arch=%s %s: %v\n%s", arch, wgmmaGolden, testdeadline.Err(ctx, err), out)
			}
			if err == nil {
				t.Fatalf("nvcc -arch=%s %s succeeded, want #error refusal", arch, wgmmaGolden)
			}
			if !strings.Contains(string(out), "wgmma requires sm_90a") {
				t.Fatalf("nvcc -arch=%s %s failed without expected #error message:\n%s", arch, wgmmaGolden, out)
			}
		})
	}
	t.Run("multiarch_sm90a", func(t *testing.T) {
		mk := MultiArchMegakernel{
			Name:         "eg_multiarch_megakernel",
			Hidden:       16,
			Intermediate: 32,
			NumHeads:     2,
			HeadDim:      8,
			Target:       TargetSM90A,
		}
		src, err := mk.CUDA()
		if err != nil {
			t.Fatal(err)
		}
		dir := t.TempDir()
		cu := filepath.Join(dir, "mk_sm90a.cu")
		if err := os.WriteFile(cu, []byte(Prelude+"\n"+src), 0o644); err != nil {
			t.Fatal(err)
		}
		ctx := testdeadline.Context(t)
		if out, err := testdeadline.Command(ctx, nvcc, "-std=c++20", "-arch=sm_90a", "-O3", "-c", "-o", filepath.Join(dir, "mk.o"), cu).CombinedOutput(); err != nil {
			t.Fatalf("nvcc -arch=sm_90a multiarch: %v\n%s", testdeadline.Err(ctx, err), out)
		}
		out, err := testdeadline.Command(ctx, nvcc, "-std=c++20", "-arch=sm_89", "-O3", "-c", "-o", filepath.Join(dir, "mk89.o"), cu).CombinedOutput()
		if ctx.Err() != nil {
			t.Fatalf("nvcc -arch=sm_89 multiarch: %v\n%s", testdeadline.Err(ctx, err), out)
		}
		if err == nil {
			t.Fatal("nvcc -arch=sm_89 multiarch sm_90a succeeded, want #error refusal")
		}
		if !strings.Contains(string(out), "wgmma requires sm_90a") {
			t.Fatalf("nvcc -arch=sm_89 multiarch sm_90a failed without expected #error message:\n%s", out)
		}
	})
}
