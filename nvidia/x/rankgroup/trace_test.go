package rankgroup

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
	if err == nil || calls != 1 || got.Err != err || got.Rank != 0 || got.Device != 0 || got.Start.IsZero() || !got.End.After(got.Start) {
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
