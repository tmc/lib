package rackemu_test

import (
	"context"
	"fmt"
	"log"
	"time"

	"github.com/tmc/lib/nvidia/x/rackemu"
	"github.com/tmc/lib/nvidia/x/racktopology"
)

func Example() {
	// Two trays of a GB300 NVL72; the second tray's network hop takes
	// 100 us longer.
	c := rackemu.Config{
		Ranks:    8,
		Topology: racktopology.GB300NVL72,
		Steps:    3,
		Period:   200 * time.Millisecond,
		Deadline: 190 * time.Millisecond,
		Hop1: func(tray, step int) time.Duration {
			return time.Duration(tray) * 100 * time.Microsecond
		},
	}
	r, err := rackemu.Run(context.Background(), c)
	if err != nil {
		log.Fatal(err)
	}
	for tray := range c.Trays() {
		s := r.Summary(c.TrayRanks(tray), nil)
		fmt.Printf("tray %d: ranks %v read %d of %d steps\n", tray, c.TrayRanks(tray), s.N-s.Missed, s.N)
	}
	// No rank of tray 1 can read a step before its leader has it.
	fmt.Println(r.Summary(c.TrayRanks(1), nil).Min >= 100*time.Microsecond)
	// Output:
	// tray 0: ranks [0 1 2 3] read 12 of 12 steps
	// tray 1: ranks [4 5 6 7] read 12 of 12 steps
	// true
}
