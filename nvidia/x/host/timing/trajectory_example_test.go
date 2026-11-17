package timing_test

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

func ExampleBottleneckFamily_Valid() {
	fmt.Println(timing.MemoryBandwidthLimited.Valid())
	// Output: true
}

func ExampleObserveTrajectory() {
	r, err := timing.ObserveTrajectory(nil, timing.TrajectoryReceipt{}, timing.Receipt{}, timing.Receipt{})
	fmt.Println(r.PendingHardware, errors.Is(err, timing.ErrUnqualifiedOutcome))
	// Output: true true
}

func ExampleTrajectoryReceipt_Validate() {
	r := timing.TrajectoryReceipt{PendingHardware: true}
	fmt.Println(errors.Is(r.Validate(), timing.ErrUnqualifiedOutcome))
	// Output: true
}

func ExampleTrajectoryReceipt_HardwareObserved() {
	fmt.Println((timing.TrajectoryReceipt{}).HardwareObserved())
	// Output: false
}

func ExampleTrajectoryMemory_ImportTrusted() {
	m, _ := timing.NewTrajectoryMemory(32)
	// Explicit trust does not make an incomplete declaration valid.
	err := m.ImportTrusted(timing.TrajectoryReceipt{PendingHardware: true})
	fmt.Println(errors.Is(err, timing.ErrUnqualifiedOutcome))
	// Output: true
}

func ExampleNewTrajectoryMemory() {
	m, err := timing.NewTrajectoryMemory(32)
	fmt.Println(m != nil, err)
	// Output: true <nil>
}

func ExampleTrajectoryMemory_Record() {
	m, _ := timing.NewTrajectoryMemory(32)
	err := m.Record(timing.TrajectoryReceipt{PendingHardware: true})
	fmt.Println(errors.Is(err, timing.ErrUnqualifiedOutcome))
	// Output: true
}

func ExampleTrajectoryMemory_Rank() {
	m, _ := timing.NewTrajectoryMemory(32)
	fmt.Println(len(m.Rank("compatibility-digest", timing.MemoryBandwidthLimited, "sm_121")))
	// Output: 0
}

func ExampleTrajectoryMemory_Replay() {
	m, _ := timing.NewTrajectoryMemory(32)
	snapshot := m.Replay("compatibility-digest", timing.MemoryBandwidthLimited, "sm_121")
	fmt.Println(len(snapshot.ReceiptIDs), len(snapshot.Rewards))
	// Output: 0 0
}
