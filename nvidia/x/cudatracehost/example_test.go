package cudatracehost_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/cudatracehost"
)

func ExampleParse() {
	o, err := cudatracehost.Parse(" app-42 [000] .... 1.000001: cuda0_in: a0=0x123")
	fmt.Println(o.TID, o.Timestamp, o.Args[0], err)
	// Output: 42 1000001000 291 <nil>
}

func ExampleParseScheduler() {
	e, err := cudatracehost.ParseScheduler(" app-42 [003] .... 1.25: sched_wakeup: comm=app pid=42 prio=120 target_cpu=003")
	fmt.Println(e.Kind, e.WakeTID, e.CPU, e.Clock, err)
	// Output: sched_wakeup 42 3 linux_monotonic <nil>
}

func ExampleDefaultSymbols() {
	syms := cudatracehost.DefaultSymbols("driver")
	fmt.Println(syms)
	fmt.Println(cudatracehost.ThreadBudget(len(syms)), "threads")
	// Output:
	// [cuLaunchKernel cuLaunchKernelEx cuGraphLaunch cuMemcpyHtoDAsync_v2 cuMemcpyDtoHAsync_v2 cuStreamSynchronize cuCtxSynchronize cuEventRecord]
	// 16 threads
}

func ExampleCheckBudget() {
	// A Go server with 40 threads cannot take the 8-symbol default set.
	fmt.Println(cudatracehost.CheckBudget(40, 8))
	fmt.Println(cudatracehost.CheckBudget(40, cudatracehost.SymbolBudget(40)))
	// Output:
	// cudatracehost: 40 threads x 8 symbols x 2 probes = 640 attachments exceeds 256; 16 threads fit 8 symbols, 3 symbols fit 40 threads; select threads or probe fewer symbols
	// <nil>
}

func ExampleSymbolSet() {
	syms := cudatracehost.SymbolSet("driver", "graph-sync")
	fmt.Println(syms, cudatracehost.ThreadBudget(len(syms)), "threads")
	// Output: [cuGraphLaunch cuStreamSynchronize cuCtxSynchronize] 42 threads
}
