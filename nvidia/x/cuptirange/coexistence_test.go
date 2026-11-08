package cuptirange

import (
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func ExampleCheckNsightPerfCoexistence() {
	origGetenv := nsightPerfGetenv
	origGlobals := nsightPerfGlobalRuntimeDirs
	defer func() {
		nsightPerfGetenv = origGetenv
		nsightPerfGlobalRuntimeDirs = origGlobals
	}()
	nsightPerfGlobalRuntimeDirs = []string{}
	nsightPerfGetenv = func(string) string { return "" }

	fmt.Println(CheckNsightPerfCoexistence())
	// Output:
	// <nil>
}

func TestCheckNsightPerfCoexistence(t *testing.T) {
	TestNsightPerfCoexistencePreflight(t)
}

func TestNsightPerfCoexistencePreflight(t *testing.T) {
	origGetenv := nsightPerfGetenv
	origGlobals := nsightPerfGlobalRuntimeDirs
	t.Cleanup(func() {
		nsightPerfGetenv = origGetenv
		nsightPerfGlobalRuntimeDirs = origGlobals
	})

	t.Run("PositiveUnixDomainSocketAndEnvOverride", func(t *testing.T) {
		sockDir, err := os.MkdirTemp("", "nsight-sock")
		if err != nil {
			t.Fatal(err)
		}
		defer os.RemoveAll(sockDir)
		sockPath := filepath.Join(sockDir, ".sock")
		ln, err := net.Listen("unix", sockPath)
		if err != nil {
			t.Fatal(err)
		}
		defer ln.Close()

		nsightPerfGlobalRuntimeDirs = nil
		nsightPerfGetenv = func(k string) string {
			if k == "NVIDIA_NSIGHT_PERF_OBSERVER_SOCKET" {
				return sockPath
			}
			return ""
		}

		if err := CheckNsightPerfCoexistence(); !errors.Is(err, ErrCountersOwnedByNsightPerf) {
			t.Fatalf("CheckNsightPerfCoexistence() = %v, want ErrCountersOwnedByNsightPerf", err)
		}
		var p Plan
		if _, err := p.Capture(&cuda.Device{}, Limits{MaxPasses: 1, MaxRanges: 1, MaxRangeTreeNodes: 1, MaxCounterBytes: 64}, func(uint) error { return nil }); !errors.Is(err, ErrCountersOwnedByNsightPerf) {
			t.Fatalf("Plan.Capture() = %v, want ErrCountersOwnedByNsightPerf", err)
		}
		if _, err := CounterAvailability(&cuda.Device{}, 64); !errors.Is(err, ErrCountersOwnedByNsightPerf) {
			t.Fatalf("CounterAvailability() = %v, want ErrCountersOwnedByNsightPerf", err)
		}
	})

	t.Run("ControlNoSocket", func(t *testing.T) {
		tmp := t.TempDir()
		xdg := filepath.Join(tmp, "xdg")
		globalDir := filepath.Join(tmp, "run", "nvidia", "nsight-perf")
		if err := os.MkdirAll(filepath.Join(xdg, "nvidia", "nsight-perf", "router.observer"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(globalDir, 0o755); err != nil {
			t.Fatal(err)
		}

		nsightPerfGlobalRuntimeDirs = []string{globalDir}
		nsightPerfGetenv = func(k string) string {
			if k == "XDG_RUNTIME_DIR" {
				return xdg
			}
			return ""
		}

		if err := CheckNsightPerfCoexistence(); err != nil {
			t.Fatalf("CheckNsightPerfCoexistence() = %v, want nil when router.observer/.sock is absent", err)
		}
	})

	t.Run("PositiveXDGRouterObserverDotSock", func(t *testing.T) {
		tmp := t.TempDir()
		xdg := filepath.Join(tmp, "xdg")
		sockDir := filepath.Join(xdg, "nvidia", "nsight-perf", "router.observer")
		if err := os.MkdirAll(sockDir, 0o755); err != nil {
			t.Fatal(err)
		}
		sockPath := filepath.Join(sockDir, ".sock")
		if err := os.WriteFile(sockPath, nil, 0o600); err != nil {
			t.Fatal(err)
		}

		nsightPerfGlobalRuntimeDirs = []string{filepath.Join(tmp, "nonexistent")}
		nsightPerfGetenv = func(k string) string {
			if k == "XDG_RUNTIME_DIR" {
				return xdg
			}
			return ""
		}

		err := CheckNsightPerfCoexistence()
		if !errors.Is(err, ErrCountersOwnedByNsightPerf) {
			t.Fatalf("CheckNsightPerfCoexistence() = %v, want errors.Is(_, ErrCountersOwnedByNsightPerf)", err)
		}
		if !strings.Contains(err.Error(), "counters owned by nvidia-nsight-perf") {
			t.Fatalf("error %q missing required message substring", err.Error())
		}
		if !strings.Contains(err.Error(), sockPath) {
			t.Fatalf("error %q missing detected socket path %q", err.Error(), sockPath)
		}

		// Verify newCounterStore, Capture, and CounterAvailability fail before calling CUPTI.
		profilerCalled := false
		_, storeErr := newCounterStore(1, []string{"sm__cycles_elapsed.avg"}, 1, 1, 64, counterAPI{
			profiler: func(*cupti.ProfilerInitializeParams) error {
				profilerCalled = true
				return nil
			},
		})
		if !errors.Is(storeErr, ErrCountersOwnedByNsightPerf) {
			t.Fatalf("newCounterStore() = %v, want ErrCountersOwnedByNsightPerf", storeErr)
		}
		if profilerCalled {
			t.Fatal("newCounterStore() invoked native CUPTI profiler initialize despite active router.observer socket")
		}

		var p Plan
		_, capErr := p.Capture(&cuda.Device{}, Limits{MaxPasses: 1, MaxRanges: 1, MaxRangeTreeNodes: 1, MaxCounterBytes: 64}, func(uint) error { return nil })
		if !errors.Is(capErr, ErrCountersOwnedByNsightPerf) {
			t.Fatalf("Plan.Capture() = %v, want ErrCountersOwnedByNsightPerf", capErr)
		}
		_, availErr := CounterAvailability(&cuda.Device{}, 64)
		if !errors.Is(availErr, ErrCountersOwnedByNsightPerf) {
			t.Fatalf("CounterAvailability() = %v, want ErrCountersOwnedByNsightPerf", availErr)
		}
	})

	t.Run("PositiveGlobalRouterObserverDotSockAndCollect", func(t *testing.T) {
		tmp := t.TempDir()
		globalDir := filepath.Join(tmp, "run", "nvidia", "nsight-perf")
		if err := os.MkdirAll(filepath.Join(globalDir, "router.observer"), 0o755); err != nil {
			t.Fatal(err)
		}

		nsightPerfGlobalRuntimeDirs = []string{globalDir}
		nsightPerfGetenv = func(string) string { return "" }

		store, err := newCounterStore(1, []string{"sm__cycles_elapsed.avg"}, 1, 1, 64, counterAPI{
			profiler: func(*cupti.ProfilerInitializeParams) error { return nil },
			enable: func(p *cupti.RangeProfilerEnableParams) error {
				p.PRangeProfilerObject = 99
				return nil
			},
			disable: func(*cupti.RangeProfilerDisableParams) error { return nil },
			size: func(p *cupti.RangeProfilerGetCounterDataSizeParams) error {
				p.CounterDataSize = 16
				return nil
			},
			initialize: func(*cupti.RangeProfilerCounterDataImageInitializeParams) error { return nil },
		})
		if err != nil {
			t.Fatalf("newCounterStore before daemon start: %v", err)
		}
		defer func() {
			_ = os.Remove(filepath.Join(globalDir, "router.observer", ".sock"))
			_ = store.close()
		}()

		// Simulate nvidia-nsight-perf binding /run/nvidia/nsight-perf/router.observer/.sock before collect.
		sockPath := filepath.Join(globalDir, "router.observer", ".sock")
		if err := os.WriteFile(sockPath, nil, 0o600); err != nil {
			t.Fatal(err)
		}

		configCalled := false
		_, collectErr := store.collect([]byte{1, 2, 3}, 1, 1, func(uint) error { return nil }, collectionAPI{
			config: func(*cupti.RangeProfilerSetConfigParams) error {
				configCalled = true
				return nil
			},
		})
		if !errors.Is(collectErr, ErrCountersOwnedByNsightPerf) {
			t.Fatalf("store.collect() = %v, want ErrCountersOwnedByNsightPerf", collectErr)
		}
		if configCalled {
			t.Fatal("store.collect() invoked native CUPTI RangeProfilerSetConfig despite active router.observer socket")
		}
	})
}
