package cudalower

import (
	"encoding/json"
	"flag"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

var update = flag.Bool("update", false, "rewrite testdata/golden files")

// checkGolden compares got with testdata/golden/name, or rewrites it with -update.
// The goldens are the CUDA that nvcc compile checks (TestGoldensCompile) read.
func checkGolden(t *testing.T, name, got string) {
	t.Helper()
	path := filepath.Join("testdata", "golden", name)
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
		wantWGMMATrap       = "    __trap();\n#endif\n}"
		wantSetMaxNRegGuard = "#if !defined(EG_HOST_EMU) && (defined(__CUDA_ARCH_FEAT_SM90_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH__ >= 900)))\n    asm volatile(\"setmaxnreg."
	)
	checkGuards := func(name, src string, checkPrelude bool) {
		if checkPrelude && !strings.Contains(src, wantPreludeWGMMA) {
			t.Errorf("%s missing exact sm_90a/compute_90 guard on eg_wgmma_fence/commit/wait", name)
		}
		if n := strings.Count(src, "wgmma.mma_async."); n > 0 {
			if got := strings.Count(src, wantWGMMAGuard); got != n {
				t.Errorf("%s has %d wgmma.mma_async instructions but %d exact FEAT_SM90_ALL guards", name, n, got)
			}
			if got := strings.Count(src, wantWGMMAError); got != n {
				t.Errorf("%s has %d wgmma.mma_async instructions but %d non-Hopper #error guards", name, n, got)
			}
			if got := strings.Count(src, wantWGMMATrap); got < n {
				t.Errorf("%s has %d wgmma.mma_async instructions but %d compute_90 __trap() fallbacks", name, n, got)
			}
		}
		if n := strings.Count(src, "setmaxnreg."); n > 0 {
			if got := strings.Count(src, wantSetMaxNRegGuard); got != n {
				t.Errorf("%s has %d setmaxnreg instructions but %d exact feature guards", name, n, got)
			}
		}
	}
	checkGuards("Prelude", Prelude, true)
	checkGuards("wgmmaFunc", wgmmaFunc("test_wgmma", 64), false)
	checkGuards("wgmmaE4M3Func", wgmmaE4M3Func("test_wgmma_e4m3", 64), false)
	checkGuards("wgmmaRSFunc", wgmmaRSFunc("test_wgmma_rs", 64), false)
	checkGuards("warpSpecHelpers", warpSpecHelpers, false)

	files, err := filepath.Glob(filepath.Join("testdata", "golden", "*.cu"))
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
	if check := os.Getenv("CUDACOMPILECHECK"); check != "" {
		args := []string{"-arch", "sm_90a", "-std", "c++20", "-flags", "-O3", "-json", "-no-spill", "-no-wgmma-serial"}
		if x := os.Getenv("CUDACOMPILECHECK_EXEC"); x != "" {
			args = append(args, "-exec", x)
		}
		if nvcc := os.Getenv("CUDACOMPILECHECK_NVCC"); nvcc != "" {
			args = append(args, "-nvcc", nvcc)
		}
		for _, f := range files {
			t.Run(filepath.Base(f), func(t *testing.T) {
				out, err := exec.Command(check, append(args, f)...).Output()
				if err != nil {
					var stderr []byte
					if ee, ok := err.(*exec.ExitError); ok {
						stderr = ee.Stderr
					}
					t.Fatalf("cudacompilecheck %s: %v\n%s%s", f, err, out, stderr)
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
		return
	}
	nvcc, err := exec.LookPath("nvcc")
	if err != nil {
		t.Skip("nvcc not on PATH and CUDACOMPILECHECK not set; goldens not compiled")
	}
	if ver, err := exec.Command(nvcc, "--version").CombinedOutput(); err == nil {
		t.Logf("nvcc --version:\n%s", strings.TrimSpace(string(ver)))
	}
	for _, f := range files {
		t.Run(filepath.Base(f), func(t *testing.T) {
			obj := filepath.Join(t.TempDir(), "k.o")
			out, err := exec.Command(nvcc, "-std=c++20", "-arch=sm_90a", "-O3", "-c", "-o", obj, f).CombinedOutput()
			if err != nil {
				t.Fatalf("nvcc %s: %v\n%s", f, err, out)
			}
		})
	}
}
