package racedet_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/racedet"
)

func ExampleRace_String() {
	r := racedet.Race{
		Conflict: racedet.WAW,
		Space:    "shared",
		Offset:   12,
		Size:     4,
		Thread:   32,
		Peer:     0,
		SiteA:    racedet.Site{PTXLine: 30},
		SiteB:    racedet.Site{PTXLine: 31},
		Engine:   racedet.EngineDevice,
	}
	fmt.Print(r)
	// Output:
	// ==================
	// WARNING: DATA RACE (write-after-write, shared memory)
	// Write at offset 12 (4 bytes) by thread 32 of CTA 0:
	//   PTX line 31
	// Previous write by thread 0 of CTA 0:
	//   PTX line 30
	// Engine: device
	// ==================
}

func ExampleDecode() {
	tr := &racedet.Trace{
		Grid:  racedet.Dim3{X: 1, Y: 1, Z: 1},
		Block: racedet.Dim3{X: 64, Y: 1, Z: 1},
		Events: []racedet.Event{
			{Kind: racedet.Store, Thread: 0, Offset: 12, Size: 4, PTXLine: 30},
			{Kind: racedet.Bar, Thread: 0, PTXLine: 31},
		},
	}
	b, err := tr.Encode()
	if err != nil {
		panic(err)
	}
	got, err := racedet.Decode(b)
	if err != nil {
		panic(err)
	}
	fmt.Println(len(b), "bytes")
	for _, e := range got.Events {
		fmt.Printf("%s thread %d offset %d size %d line %d\n", e.Kind, e.Thread, e.Offset, e.Size, e.PTXLine)
	}

	tr.Dropped = 1
	b, _ = tr.Encode()
	_, err = racedet.Decode(b)
	fmt.Println(err)
	// Output:
	// 96 bytes
	// store thread 0 offset 12 size 4 line 30
	// bar thread 0 offset 0 size 0 line 31
	// decode trace: trace dropped events: 1
}
