package rankgroup_test

import (
	"errors"
	"fmt"
	"log"
	"time"

	"github.com/tmc/lib/nvidia/x/rankgroup"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

func ExampleFanout() {
	// Eight ranks in two trays; rank 5 hangs in its wait at step 2.
	f, err := rankgroup.NewFanout(rankgroup.FanoutConfig{
		Ranks:        8,
		RanksPerTray: 4,
		Epoch:        1,
		Deadline:     50 * time.Millisecond,
		Stall:        func(rank int, step uint64) bool { return rank == 5 && step == 2 },
	})
	if err != nil {
		log.Fatal(err)
	}
	var h stepdesc.Header
	for r := range 8 {
		h.SetActive(r, 0)
	}
	for step := range 3 {
		res, err := f.Step(h)
		if errors.Is(err, rankgroup.ErrAborted) {
			fmt.Printf("step %d: %s; rank 5: %s\n", step, stepdesc.AbortName(res.Cause), stepdesc.AbortName(res.Ranks[5].Cause))
			break
		}
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("step %d: acknowledged\n", step)
	}
	stops, err := f.Stop(time.Second)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("rank 0 stopped:", stepdesc.AbortName(stops[0].Cause))
	// Output:
	// step 0: acknowledged
	// step 1: acknowledged
	// step 2: deadline; rank 5: deadline
	// rank 0 stopped: deadline
}
