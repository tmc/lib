package nvl72_test

import (
	"errors"
	"fmt"
	"log"
	"time"

	"github.com/tmc/lib/nvidia/x/fabric/nvl72"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func ExampleFanout() {
	// Eight ranks in two trays; rank 5 still runs under membership epoch
	// 1 after the group moved to epoch 2. The clock is stopped, so no
	// deadline passes and the result does not depend on the host.
	f, err := nvl72.NewFanout(nvl72.FanoutConfig{
		Ranks:    8,
		Topology: nvl72.GB300NVL72,
		Epoch:    2,
		Deadline: time.Millisecond,
		RankEpoch: func(rank int) uint64 {
			if rank == 5 {
				return 1
			}
			return 2
		},
		Clock: func() time.Duration { return 0 },
	})
	if err != nil {
		log.Fatal(err)
	}
	var h mega.Header
	for r := range 8 {
		h.SetActive(r, 0)
	}
	res, err := f.Step(h)
	if !errors.Is(err, nvl72.ErrAborted) {
		log.Fatal(err)
	}
	fmt.Printf("step 0: %s; rank 5: %s; rank 4: %s\n",
		mega.AbortName(res.Cause), mega.AbortName(res.Ranks[5].Cause), mega.AbortName(res.Ranks[4].Cause))
	stops, err := f.Stop(time.Minute)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("rank 0 stopped:", mega.AbortName(stops[0].Cause))
	// Output:
	// step 0: stale epoch; rank 5: stale epoch; rank 4: none
	// rank 0 stopped: stale epoch
}
