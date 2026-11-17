//go:build darwin || linux

package nvtx

import (
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/ebitengine/purego"
	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

func TestOpenDynamicLibrary(t *testing.T) {
	cc, err := exec.LookPath("cc")
	if err != nil {
		t.Skip("native loader test requires cc")
	}
	for _, test := range []struct {
		name       string
		unresolved bool
	}{
		{"valid", false},
		{"unresolved", true},
	} {
		t.Run(test.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "provider.so")
			args := []string{"-shared", "-fPIC"}
			if runtime.GOOS == "darwin" {
				args = []string{"-dynamiclib", "-Wl,-undefined,dynamic_lookup"}
			}
			if test.unresolved {
				args = append(args, "-DUNRESOLVED")
			}
			args = append(args, "-x", "c", "-", "-o", path)
			ctx := testdeadline.Context(t)
			cmd := testdeadline.Command(ctx, cc, args...)
			cmd.Stdin = strings.NewReader(`
int nvtx_loader_test_value(void) { return 42; }
#ifdef UNRESOLVED
extern int nvtx_loader_test_missing_dependency(void);
int nvtx_loader_test_unused(void) { return nvtx_loader_test_missing_dependency(); }
#endif
`)
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("compile provider: %v\n%s", testdeadline.Err(ctx, err), out)
			}
			h, err := openDynamicLibrary(path)
			if h != 0 {
				t.Cleanup(func() {
					if err := purego.Dlclose(h); err != nil {
						t.Errorf("close provider: %v", err)
					}
				})
			}
			if test.unresolved {
				if err == nil || h != 0 {
					t.Fatalf("open unresolved provider = %#x, %v, want zero handle and error", h, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			sym, err := lookupLibrarySymbol(h, "nvtx_loader_test_value")
			if err != nil {
				t.Fatal(err)
			}
			if got, _, _ := purego.SyscallN(sym); got != 42 {
				t.Fatalf("provider value = %d, want 42", got)
			}
			global, err := purego.Dlsym(purego.RTLD_DEFAULT, "nvtx_loader_test_value")
			if err != nil || global != sym {
				t.Fatalf("global symbol = %#x, %v, want %#x", global, err, sym)
			}
		})
	}
}

func TestCUDADriverInjectionFallback(t *testing.T) {
	cc, err := exec.LookPath("cc")
	if err != nil {
		t.Skip("CUDA driver injection fallback test requires cc")
	}

	buildStub := func(t *testing.T, name, cSource string) string {
		t.Helper()
		path := filepath.Join(t.TempDir(), name)
		args := []string{"-shared", "-fPIC"}
		if runtime.GOOS == "darwin" {
			args = []string{"-dynamiclib", "-Wl,-undefined,dynamic_lookup"}
		}
		args = append(args, "-x", "c", "-", "-o", path)
		ctx := testdeadline.Context(t)
		cmd := testdeadline.Command(ctx, cc, args...)
		cmd.Stdin = strings.NewReader(cSource)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("compile %s: %v\n%s", name, testdeadline.Err(ctx, err), out)
		}
		return path
	}

	withSymbolLib := buildStub(t, "libcuda_with_nvtx.so", `
#include <stdint.h>

typedef const void* (*GetExportTableFn)(uint32_t id);
typedef int (*GetModuleFunctionTableFn)(int32_t mod, uintptr_t** outTable, uint32_t* outSize);

typedef struct {
	uintptr_t structSize;
	GetModuleFunctionTableFn getModuleFunctionTable;
} ExportTableCallbacks;

static int pushCount = 0;
static int popCount = 0;

static int fakeRangePushA(const char* msg) {
	(void)msg;
	pushCount++;
	return 1;
}

static int fakeRangePop(void) {
	popCount++;
	return 0;
}

int fakeDriverPushCount(void) { return pushCount; }
int fakeDriverPopCount(void) { return popCount; }

static int fakeInitializeInjectionNvtx2(GetExportTableFn getExportTable) {
	if (!getExportTable) {
		return 0;
	}
	const ExportTableCallbacks* cb = (const ExportTableCallbacks*)getExportTable(1);
	if (!cb || !cb->getModuleFunctionTable) {
		return 0;
	}
	uintptr_t* table = 0;
	uint32_t size = 0;
	if (cb->getModuleFunctionTable(1, &table, &size) != 1 || !table || size < 12) {
		return 0;
	}
	*(uintptr_t*)table[9] = (uintptr_t)&fakeRangePushA;
	*(uintptr_t*)table[11] = (uintptr_t)&fakeRangePop;
	return 1;
}

int cuNvtxGetInjectionInitializer(int kind, void** initializer) {
	if (kind != 1 || !initializer) {
		return 1;
	}
	*initializer = (void*)&fakeInitializeInjectionNvtx2;
	return 0;
}
`)

	withoutSymbolLib := buildStub(t, "libcuda_without_nvtx.so", `
int cuDriverDummyExport(void) { return 0; }
`)

	saveAndReset := func(t *testing.T) {
		t.Helper()
		origEnabled := enabled
		origPushA := fnRangePushA
		origPop := fnRangePop
		origLib := cudaDriverLibraryPath
		origMarkers := cudaDriverMarkerPaths
		t.Cleanup(func() {
			enabled = origEnabled
			fnRangePushA = origPushA
			fnRangePop = origPop
			cudaDriverLibraryPath = origLib
			cudaDriverMarkerPaths = origMarkers
		})
		enabled = false
		fnRangePushA = 0
		fnRangePop = 0
	}

	t.Run("control_without_symbol_stays_disabled", func(t *testing.T) {
		saveAndReset(t)
		xdgDir := t.TempDir()
		marker := filepath.Join(xdgDir, "nvidia", "nvtx", "nvtx-cuda.yaml")
		if err := os.MkdirAll(filepath.Dir(marker), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(marker, []byte("version: 1\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Setenv("NVTX_INJECTION64_PATH", "")
		t.Setenv("NVTX_INJECTION32_PATH", "")
		t.Setenv("XDG_RUNTIME_DIR", xdgDir)
		cudaDriverMarkerPaths = []string{marker}
		cudaDriverLibraryPath = withoutSymbolLib

		initInjection()
		if enabled {
			t.Fatal("initInjection enabled NVTX on fake libcuda without cuNvtxGetInjectionInitializer")
		}
		if got := RangePush("ignored"); got != 0 {
			t.Fatalf("RangePush = %d, want 0 when disabled", got)
		}
	})

	t.Run("control_missing_marker_stays_disabled", func(t *testing.T) {
		saveAndReset(t)
		t.Setenv("NVTX_INJECTION64_PATH", "")
		t.Setenv("NVTX_INJECTION32_PATH", "")
		t.Setenv("XDG_RUNTIME_DIR", t.TempDir())
		cudaDriverMarkerPaths = []string{filepath.Join(t.TempDir(), "nonexistent", "nvtx-cuda.yaml")}
		cudaDriverLibraryPath = withSymbolLib

		initInjection()
		if enabled {
			t.Fatal("initInjection enabled NVTX when nvtx-cuda.yaml marker was absent")
		}
	})

	t.Run("control_dot_slash_dot_sentinel_disables_fallback", func(t *testing.T) {
		saveAndReset(t)
		xdgDir := t.TempDir()
		marker := filepath.Join(xdgDir, "nvidia", "nvtx", "nvtx-cuda.yaml")
		if err := os.MkdirAll(filepath.Dir(marker), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(marker, []byte("version: 1\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Setenv("NVTX_INJECTION64_PATH", "./.")
		t.Setenv("NVTX_INJECTION32_PATH", "")
		t.Setenv("XDG_RUNTIME_DIR", xdgDir)
		cudaDriverMarkerPaths = []string{marker}
		cudaDriverLibraryPath = withSymbolLib

		initInjection()
		if enabled {
			t.Fatal("initInjection enabled NVTX despite NVTX_INJECTION64_PATH=./. sentinel")
		}
	})

	t.Run("driver_symbol_attaches_and_dispatches", func(t *testing.T) {
		saveAndReset(t)
		xdgDir := t.TempDir()
		marker := filepath.Join(xdgDir, "nvidia", "nvtx", "nvtx-cuda.yaml")
		if err := os.MkdirAll(filepath.Dir(marker), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(marker, []byte("version: 1\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Setenv("NVTX_INJECTION64_PATH", "")
		t.Setenv("NVTX_INJECTION32_PATH", "")
		t.Setenv("XDG_RUNTIME_DIR", xdgDir)
		cudaDriverMarkerPaths = []string{marker}
		cudaDriverLibraryPath = withSymbolLib

		initInjection()
		if !enabled {
			t.Fatal("initInjection did not enable NVTX with marker + cuNvtxGetInjectionInitializer")
		}
		if got := RangePush("step"); got != 1 {
			t.Fatalf("RangePush = %d, want 1", got)
		}
		if got := RangePop(); got != 0 {
			t.Fatalf("RangePop = %d, want 0", got)
		}

		h, err := openDynamicLibrary(withSymbolLib)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = closeDynamicLibrary(h) }()
		pushSym, err := lookupLibrarySymbol(h, "fakeDriverPushCount")
		if err != nil {
			t.Fatal(err)
		}
		popSym, err := lookupLibrarySymbol(h, "fakeDriverPopCount")
		if err != nil {
			t.Fatal(err)
		}
		pushes, _, _ := purego.SyscallN(pushSym)
		pops, _, _ := purego.SyscallN(popSym)
		if pushes != 1 || pops != 1 {
			t.Fatalf("driver callback counts: push=%d pop=%d, want 1, 1", pushes, pops)
		}
	})
}
