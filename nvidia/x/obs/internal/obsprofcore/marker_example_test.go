package obsprofcore_test

import (
	"fmt"
	"runtime"

	"github.com/tmc/lib/nvidia/x/cuda/nvtx"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func Example_marker() {
	message, err := obsprofcore.Encode(obsprofcore.Metadata{Phase: "decode", Operation: "gemv"})
	if err != nil {
		panic(err)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	nvtx.RangePush(message)
	// Submit the operation on this thread.
	nvtx.RangePop()
	fmt.Println(message)
	// Output: cudaprof:v1 {"phase":"decode","operation":"gemv"}
}

func ExampleMetadata() {
	token := 0
	m := obsprofcore.Metadata{Phase: "decode", Token: &token}
	fmt.Println(m.Phase, *m.Token, m.Layer == nil)
	// Output: decode 0 true
}

func ExampleEncode() {
	message, err := obsprofcore.Encode(obsprofcore.Metadata{Phase: "prefill"})
	fmt.Println(message, err)
	// Output: cudaprof:v1 {"phase":"prefill"} <nil>
}

func ExampleParseMarker() {
	m, err := obsprofcore.ParseMarker(`cudaprof:v1 {"phase":"decode","token":3}`)
	fmt.Println(m.Phase, *m.Token, err)
	// Output: decode 3 <nil>
}

func ExampleParseRange() {
	m, err := obsprofcore.ParseRange(`inference/cudaprof:v1 {"phase":"decode"}`)
	fmt.Println(m.Phase, err)
	// Output: decode <nil>
}

func ExampleEncode_request() {
	executions := 32
	message, err := obsprofcore.Encode(obsprofcore.Metadata{Version: 2, RequestID: "request-1", Role: "measured", Phase: "cleanup", Event: "request_end", Boundary: "completion", ExecutionUnit: "logical_forward", Executions: &executions})
	fmt.Println(err)
	m, _ := obsprofcore.ParseMarker(message)
	fmt.Println(m.RequestID, m.Role, m.Phase, *m.Executions)
	// Output:
	// <nil>
	// request-1 measured cleanup 32
}
