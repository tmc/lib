package ncclx_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
)

func ExampleJoin() {
	r := ncclx.Record{
		Header:     ncclx.Header{ID: "comm", Rank: 0, Ranks: 2, Nodes: 1},
		Metadata:   ncclx.Metadata{Version: "v4.1", Mechanism: "ring", Hostname: "host", PID: 42, TimestampMicros: 100},
		Collective: &ncclx.Collective{Name: "AllReduce", Sequence: 7, Micros: 20},
	}
	result, err := ncclx.Join([]ncclx.Capture{{ID: "dump", Records: []ncclx.Record{r}}}, ncclx.JoinOptions{Scope: ncclx.Scope{Capture: "selected", Job: "job", Epoch: "epoch"}})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(result.Collectives[0].Present, result.Collectives[0].Unobserved)
	// Output: [0] [1]
}
