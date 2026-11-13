package cudaprof_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"strings"
)

func Example_isolation() {
	result := cudaprof.Evaluate(nil, "", cudaprof.Binding{})
	fmt.Println(result.State)
	// Output: unchecked
}

func ExampleReadIsolation() {
	receipt, hash, err := cudaprof.ReadIsolation(strings.NewReader(`{"version":1}`))
	fmt.Println(receipt.Version, len(hash), err)
	// Output: 1 64 <nil>
}

func ExampleEvaluate() {
	result := cudaprof.Evaluate(nil, "", cudaprof.Binding{})
	fmt.Println(result.State, result.Reasons[0])
	// Output: unchecked no bound observation receipt
}

func ExampleRequire() {
	result := cudaprof.Evaluate(nil, "", cudaprof.Binding{})
	fmt.Println(cudaprof.Require(result, false))
	fmt.Println(cudaprof.Require(result, true))
	// Output:
	// <nil>
	// gpu isolation: unchecked
}

func ExampleReadManifest() {
	hash := strings.Repeat("0", 64)
	raw := fmt.Sprintf(`{"version":1,"role":"gpu-isolation-binding","binding":{},"sources":[{"attachment":"receipt.json","sha256":"%s"}],"hops":[{"input_capture_sha256":"%s","added_receipt_sha256":"%s"}],"consumer":"example"}`, hash, hash, hash)
	manifest, _, err := cudaprof.ReadManifest(strings.NewReader(raw))
	fmt.Println(manifest.Version, len(manifest.Sources), err)
	// Output: 1 1 <nil>
}

func ExampleCotenants_Overlapping() {
	c := cudaprof.Cotenants{
		State:  cudaprof.CotenantsPresent,
		Window: cudaprof.IsolationWindow{Domain: "CLOCK_MONOTONIC", Start: 0, End: 1000},
		Processes: []cudaprof.Cotenant{
			{Process: cudaprof.Process{PID: 4242}, GPU: "GPU-a", First: 100, Last: 400, Samples: 2},
		},
	}
	fmt.Println(len(c.Overlapping(0, 50)), len(c.Overlapping(300, 600)))
	// Output: 0 1
}

func ExampleEvaluate_cotenants() {
	result := cudaprof.Evaluate(nil, "", cudaprof.Binding{})
	fmt.Println(result.Cotenants.State, result.Cotenants.Reasons[0])
	// Output: unknown no bound observation receipt
}
