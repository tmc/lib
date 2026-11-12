package syncprobe_test

import (
	"os"

	"github.com/tmc/lib/nvidia/x/cudaprobe/syncprobe"
)

func ExampleSummarize() {
	samples := []syncprobe.Sample{
		{Arm: "empty/idle/4096", NS: 10, Unit: "ns"},
		{Arm: "empty/idle/4096", NS: 12, Unit: "ns"},
		{Arm: "empty/idle/4096", NS: 11, Unit: "ns", Null: true},
		{Arm: "threadfence/idle/4096", NS: 400, Unit: "ns"},
		{Arm: "threadfence/idle/4096", NS: 420, Unit: "ns"},
		{Arm: "ld.weak/idle/4096", NS: 12, Unit: "ns"},
		{Arm: "ld.weak/idle/4096", NS: 12, Unit: "ns"},
	}
	syncprobe.Fprint(os.Stdout, syncprobe.Summarize(samples, syncprobe.Control))
	// Output:
	// arm                    n  median  min    max    cv     control          ratio  verdict     unit
	// empty/idle/4096        2  11.0    10.0   12.0   0.129  empty/idle/4096  1.00   control     ns
	// threadfence/idle/4096  2  410.0   400.0  420.0  0.034  empty/idle/4096  37.27  resolved    ns
	// ld.weak/idle/4096      2  12.0    12.0   12.0   0.000  empty/idle/4096  1.09   unresolved  ns
}
