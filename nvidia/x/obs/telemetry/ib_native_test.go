package telemetry

import (
	"os"
	"runtime"
	"testing"
)

func TestIBPortSamplerNative(t *testing.T) {
	if os.Getenv("LIB_NVIDIA_NATIVE_TELEMETRY") != "1" {
		t.Skip("set LIB_NVIDIA_NATIVE_TELEMETRY=1 on a Linux host with InfiniBand/RoCE hardware")
	}
	if runtime.GOOS != "linux" {
		t.Fatalf("LIB_NVIDIA_NATIVE_TELEMETRY=1 requires Linux, running on %s", runtime.GOOS)
	}
	entries, err := os.ReadDir(ibDefaultSysfsRoot)
	if err != nil {
		t.Fatalf("read %s: %v", ibDefaultSysfsRoot, err)
	}
	if len(entries) == 0 {
		t.Fatalf("no InfiniBand devices found under %s", ibDefaultSysfsRoot)
	}
	dev := entries[0].Name()
	s, err := NewIBPortSampler(dev, 1)
	if err != nil {
		t.Fatalf("NewIBPortSampler(%q, 1): %v", dev, err)
	}
	if _, _, err := s.Sample(); err != nil {
		t.Fatalf("baseline Sample(%q, 1): %v", dev, err)
	}
}
