package systeminfo

import (
	"errors"
	"runtime"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/hoststate"
)

func TestReadLoadAvg(t *testing.T) {
	if runtime.GOOS != "darwin" && runtime.GOOS != "linux" {
		t.Skip("no load average on " + runtime.GOOS)
	}
	// A running test keeps the host's load above zero, so all zeros means
	// the read failed.
	got, err := ReadLoadAvg()
	if err != nil || got == [3]float64{} {
		t.Fatalf("ReadLoadAvg = %v, %v", got, err)
	}
}

func TestReadLoadAvgRecordsFailure(t *testing.T) {
	defer func(f func() (hoststate.State, error)) { sampleHost = f }(sampleHost)
	sampleHost = func() (hoststate.State, error) {
		return hoststate.State{Load1: 9}, errors.New("no sysctl")
	}
	if la, err := ReadLoadAvg(); err == nil || la != [3]float64{} {
		t.Fatalf("ReadLoadAvg = %v, %v; want zeros and an error", la, err)
	}
	var info SystemInfo
	info.readLoadAvg(&info.HostLoadAvgStart)
	if info.HostLoadAvgError != "no sysctl" {
		t.Fatalf("HostLoadAvgError = %q", info.HostLoadAvgError)
	}
	if err := info.Validate(); err == nil || !strings.Contains(err.Error(), "HostLoadAvg (no sysctl)") {
		t.Fatalf("Validate = %v, want it to name the unread host load", err)
	}
}
