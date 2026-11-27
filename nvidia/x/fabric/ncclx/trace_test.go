package ncclx

import (
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// This deliberately incomplete two-device group fails context selection before
// a driver call, exercising the observer's actual Launch failure path on hosts.
func failingGroup() *Group {
	return &Group{devs: []*cuda.Device{new(cuda.Device), new(cuda.Device)}, streams: make([]driver.Stream, 2)}
}

func TestLaunchObserverFailure(t *testing.T) {
	g := failingGroup()
	var got Submission
	calls := 0
	g.SetObserver(func(s Submission) { got = s; calls++ })
	err := g.Launch(0, driver.Function(0), [3]uint32{}, [3]uint32{}, 0)
	if err == nil || calls != 1 || got.Err != err || got.Transport != TransportCUDAKernel || got.Rank != 0 || got.Device != 0 || got.Start.IsZero() || !got.End.After(got.Start) {
		t.Fatalf("observer calls=%d got=%+v err=%v", calls, got, err)
	}
	g.SetObserver(nil)
	if err := g.Launch(0, driver.Function(0), [3]uint32{}, [3]uint32{}, 0); err == nil || calls != 1 {
		t.Fatal("disabled observer invoked")
	}
}

func ExampleGroup_SetObserver() {
	group := failingGroup()
	group.SetObserver(func(s Submission) { fmt.Println(s.Rank, s.Err != nil, s.End.After(s.Start)) })
	_ = group.Launch(0, driver.Function(0), [3]uint32{}, [3]uint32{}, 0)
	// Output: 0 true true
}

func TestPeerLaunchObserverFailure(t *testing.T) {
	g := failingGroup()
	var got Submission
	g.SetObserver(func(s Submission) { got = s })
	err := g.launch(1, TransportCUDAPeer, AllReduceResidual, driver.Function(0), [3]uint32{}, [3]uint32{}, 0)
	if err == nil || got.Err != err || got.Rank != 1 || got.Transport != TransportCUDAPeer ||
		got.Operation != AllReduceResidual || got.Start.IsZero() || got.End.Before(got.Start) {
		t.Fatalf("peer launch observation %+v, error %v", got, err)
	}
}

func TestLibNCCLSubmissionObservation(t *testing.T) {
	g := failingGroup()
	var got Submission
	g.SetObserver(func(s Submission) { got = s })
	finish := g.beginSubmission(1, TransportLibNCCL, AllReduce)
	if finish == nil || !got.End.IsZero() {
		t.Fatal("submission emitted before the host call returned")
	}
	err := fmt.Errorf("fixture API error")
	finish(err)
	if got.Err != err || got.Rank != 1 || got.Transport != TransportLibNCCL || got.Operation != AllReduce ||
		got.Start.IsZero() || got.End.Before(got.Start) {
		t.Fatalf("libNCCL call observation %+v", got)
	}
}

func TestDeviceCollectiveTransportSameOrdinal(t *testing.T) {
	// Distinct handles to the same ordinal still submit a local kernel.
	if got := deviceCollectiveTransport(failingGroup()); got != TransportCUDAKernel {
		t.Fatalf("same-device collective transport = %s", got)
	}
}
