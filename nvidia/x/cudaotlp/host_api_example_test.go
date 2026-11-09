package cudaotlp_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func ExampleHostAPISpans() {
	// The serving path's calibration maps %globaltimer to host
	// CLOCK_MONOTONIC; its step spans are already mapped, so the host
	// timestamps join them in host_mono.
	cal := iket.ClockCalibration{HostBaseNs: 5_000, DeviceBaseNs: 1_000_000, Scale: 1, UncertaintyNs: 200}
	clock, err := cudaotlp.NewHostClock(cal, cudaotlp.ClockHostMono)
	if err != nil {
		fmt.Println(err)
		return
	}
	calls := []cudaotlp.HostAPICall{
		{API: "cuGraphLaunch", Layer: "driver", PID: 40, TID: 41, EntryNs: 10_100, ReturnNs: 10_400, ReturnKnown: true},
		{API: "cuStreamSynchronize", Layer: "driver", PID: 40, TID: 41, EntryNs: 10_500, ReturnNs: 19_000, ReturnKnown: true},
	}
	steps := []cudaotlp.HostStepWindow{{Index: 3, SpanID: "00000000000000a3", Start: 10_000, End: 20_000}}
	capture := cudaotlp.HostAPICapture{Backend: "bpf", PID: 40, Threads: []uint32{41}, LossStatus: "measured", Submitted: 4, Delivered: 4}
	spans, err := cudaotlp.HostAPISpans(calls, capture, cudaotlp.HostAPIOptions{TraceID: "0123456789abcdef0123456789abcdef", Clock: clock, Steps: steps})
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, s := range spans {
		fmt.Println(s.Name, s.Attrs["span_kind"], s.Attrs["clock.calibrated"], s.ParentID == steps[0].SpanID)
	}
	sum := spans[len(spans)-1].Attrs
	fmt.Println(sum["host.step.launch_ns"], sum["host.step.sync_wait_ns"], sum["host.step.gap_ns"], sum["host.step.dominant"])
	// Output:
	// host.cuda_capture host.cuda_capture true false
	// cuGraphLaunch host.cuda_api true true
	// cuStreamSynchronize host.cuda_api true true
	// host.cuda_step host.cuda_step true true
	// 300 8500 1200 sync_wait
}
