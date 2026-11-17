package cuptix

import (
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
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
		if _, err := NewPMSamplingSession(pmMockSessionConfig()); !errors.Is(err, ErrCountersOwnedByNsightPerf) {
			t.Fatalf("NewSession() = %v, want ErrCountersOwnedByNsightPerf", err)
		}
		if _, err := PMSamplingCounterAvailability(0); !errors.Is(err, ErrCountersOwnedByNsightPerf) {
			t.Fatalf("CounterAvailability() = %v, want ErrCountersOwnedByNsightPerf", err)
		}
	})

	t.Run("ControlNoSocket", func(t *testing.T) {
		tmp := t.TempDir()
		xdg := filepath.Join(tmp, "xdg")
		globalDir := filepath.Join(tmp, "run", "nvidia", "nsight-perf")
		// Parent directories and even an empty router.observer directory exist,
		// but no router.observer/.sock or non-directory router.observer exists.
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

		// Verify NewSession and CounterAvailability fail immediately before touching CUPTI.
		_, sessErr := NewPMSamplingSession(pmMockSessionConfig())
		if !errors.Is(sessErr, ErrCountersOwnedByNsightPerf) {
			t.Fatalf("NewSession() = %v, want ErrCountersOwnedByNsightPerf", sessErr)
		}
		_, availErr := PMSamplingCounterAvailability(0)
		if !errors.Is(availErr, ErrCountersOwnedByNsightPerf) {
			t.Fatalf("CounterAvailability() = %v, want ErrCountersOwnedByNsightPerf", availErr)
		}
	})

	t.Run("PositiveGlobalRouterObserverDotSockAndSessionStart", func(t *testing.T) {
		tmp := t.TempDir()
		globalDir := filepath.Join(tmp, "run", "nvidia", "nsight-perf")
		if err := os.MkdirAll(filepath.Join(globalDir, "router.observer"), 0o755); err != nil {
			t.Fatal(err)
		}

		nsightPerfGlobalRuntimeDirs = []string{globalDir}
		nsightPerfGetenv = func(string) string { return "" }

		// Create session while no socket exists.
		api := pmMockSessionAPI()
		startCalled := false
		api.start = func(*cupti.PmSamplingStartParams) error {
			startCalled = true
			return nil
		}
		sess, err := newPMSession(pmMockSessionConfig(), api)
		if err != nil {
			t.Fatalf("newSession before daemon start: %v", err)
		}
		defer func() {
			_ = os.Remove(filepath.Join(globalDir, "router.observer", ".sock"))
			_ = sess.Close()
		}()

		// Now simulate nvidia-nsight-perf binding /run/nvidia/nsight-perf/router.observer/.sock before Start().
		sockPath := filepath.Join(globalDir, "router.observer", ".sock")
		if err := os.WriteFile(sockPath, nil, 0o600); err != nil {
			t.Fatal(err)
		}
		startErr := sess.Start()
		if !errors.Is(startErr, ErrCountersOwnedByNsightPerf) {
			t.Fatalf("sess.Start() = %v, want ErrCountersOwnedByNsightPerf", startErr)
		}
		if startCalled {
			t.Fatal("sess.Start() invoked native CUPTI start despite active router.observer socket")
		}
	})
}
