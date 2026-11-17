package cuptix_test

import (
	"bytes"
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func Example_pcsampling() {
	_, err := cuptix.StallReasons(0, 128)
	fmt.Println(err)
	// Output: cuptipcsampling: invalid reason inventory request
}

func ExampleStallReasons() {
	_, err := cuptix.StallReasons(0, 128)
	fmt.Println(err)
	// Output: cuptipcsampling: invalid reason inventory request
}

func ExampleStallReason() {
	r := cuptix.StallReason{Index: 7, Name: "native_reason"}
	fmt.Println(r.Index, r.Name)
	// Output: 7 native_reason
}

func ExampleReasonInventory() {
	r := cuptix.ReasonInventory{CUPTIVersion: 28}
	fmt.Println(r.CUPTIVersion, len(r.Reasons))
	// Output: 28 0
}

func ExampleIdentifyCubin() {
	_, err := cuptix.IdentifyCubin(nil, 1024)
	fmt.Println(err)
	// Output: cuptipcsampling: invalid cubin size or limit
}

func ExampleCubinIdentity() {
	var identity cuptix.CubinIdentity
	fmt.Println(identity.CUPTIVersion)
	// Output: 0
}

func ExamplePCSamplingConfig() {
	// Period is an exponent: the native sampling period is 2^Period cycles.
	// MaxOutputBytes covers both output buffers, so each receives half.
	c := cuptix.PCSamplingConfig{Period: 10, MaxOutputBytes: 304}
	fmt.Println(uint64(1)<<c.Period, c.MaxOutputBytes/2)
	// Output: 1024 152
}

func ExampleStartPCSampling() {
	// Start validates every budget before it makes a native call, so an
	// unowned context is rejected without touching the collector.
	config := cuptix.PCSamplingConfig{
		Period: 10, WorkerSleepMS: 1,
		ReasonIDs: []uint32{7}, MaxReasons: 8,
		ScratchBytes: 1 << 20, HardwareBytes: 1 << 20, MaxNativeBytes: 1 << 21,
		PCsPerBuffer: 1, MaxOutputBytes: 304, MaxReads: 2,
		MaxNames: 4, MaxNameBytes: 20, MaxTotalNameBytes: 80,
	}
	_, err := cuptix.StartPCSampling(0, config)
	fmt.Println(err)
	// Output: cuptipcsampling: invalid sampling configuration or limits
}

func ExamplePCSamplingSession_Read() {
	// A zero Session owns nothing; only a Session from Start can read.
	var s *cuptix.PCSamplingSession
	_, err := s.Read()
	fmt.Println(err)
	// Output: cuptipcsampling: invalid session
}

func ExamplePCSamplingSession_Stop() {
	var s *cuptix.PCSamplingSession
	fmt.Println(s.Stop())
	// Output: cuptipcsampling: invalid session
}

func ExamplePCSamplingSession_Close() {
	var s *cuptix.PCSamplingSession
	fmt.Println(s.Close())
	// Output: cuptipcsampling: invalid session
}

func ExamplePCSamplingSession_Final() {
	// Final reports availability, not capture success, and is unavailable
	// until a successful native disable and local finalization.
	var s *cuptix.PCSamplingSession
	_, ok := s.Final()
	fmt.Println(ok)
	// Output: false
}

func ExamplePCSamplingSession_Info() {
	var s *cuptix.PCSamplingSession
	info := s.Info()
	fmt.Println(info.CUPTIVersion, info.Verified, info.Closed)
	// Output: 0 false false
}

func ExampleStallSamples() {
	s := cuptix.StallSamples{Index: 7, Samples: 128}
	fmt.Println(s.Index, s.Samples)
	// Output: 7 128
}

func ExamplePC() {
	pc := cuptix.PC{
		CRC: 0x1234, Offset: 0x40, FunctionIndex: 3, Name: "kernel",
		Reasons: []cuptix.StallSamples{{Index: 7, Samples: 2}},
	}
	fmt.Println(pc.Name, pc.Offset, pc.Reasons[0].Samples)
	// Output: kernel 64 2
}

func ExampleBatch() {
	// Valid reports decoder validity. Loss is reported separately and a valid
	// batch may still be incomplete.
	b := cuptix.Batch{Valid: true, TotalSamples: 10, DroppedSamples: 4}
	fmt.Println(b.Valid, b.TotalSamples, b.DroppedSamples)
	// Output: true 10 4
}

func ExampleInfo() {
	// Effective attributes stay diagnostic while Verified is false, and Failed
	// remains set even after a cleanup retry succeeds.
	var info cuptix.Info
	fmt.Println(info.Verified, info.Failed, info.Reads)
	// Output: false false 0
}

func ExampleProfileBridge() {
	var buf bytes.Buffer
	prof := obsprofcore.NewSession(&buf)

	bridge := &cuptix.ProfileBridge{
		Session: prof,
		Inventory: cuptix.ReasonInventory{
			Reasons: []cuptix.StallReason{
				{Index: 1, Name: "stall_math_pipe_throttle"},
			},
		},
	}

	batch := cuptix.Batch{
		Valid: true,
		PCs: []cuptix.PC{
			{
				Name:   "compute_kernel",
				Offset: 0x40,
				Reasons: []cuptix.StallSamples{
					{Index: 1, Samples: 16},
				},
			},
		},
	}

	err := bridge.RecordBatch(context.Background(), batch)
	fmt.Println("Recorded:", err == nil)
	// Output:
	// Recorded: true
}

func ExampleCaptureResolver() {
	resolver := cuptix.NewCaptureResolver(nil, 0)
	loc := resolver.ResolvePC(cuptix.ModuleID{}, "compute", 0)
	fmt.Println(loc.KernelName, loc.Resolved)
	// Output:
	// compute false
}

func ExampleClassifyPipelineStall() {
	canonical, cat, desc, _ := cuptix.ClassifyPipelineStall("smsp__pcsamp_warps_issue_stalled_long_scoreboard")
	fmt.Printf("%s [%s]: %s\n", canonical, cat, desc[:22])
	// Output:
	// long_scoreboard [memory]: Waiting on scoreboard
}

func ExampleReasonInventory_DecodeSASSMetric() {
	inv := cuptix.ReasonInventory{
		Reasons: []cuptix.StallReason{
			{Index: 0, Name: "selected"},
			{Index: 1, Name: "long_scoreboard"},
		},
	}
	pc := cuptix.PC{
		Offset: 0x200,
		Name:   "gemm",
		Reasons: []cuptix.StallSamples{
			{Index: 0, Samples: 50},
			{Index: 1, Samples: 150},
		},
	}
	metric := inv.DecodeSASSMetric(pc)
	fmt.Printf("PC=0x%x Total=%d Dominant=%s (%.1f%%)\n",
		metric.PC, metric.TotalSamples, metric.DominantReason(), metric.Dominant.Percent)
	// Output:
	// PC=0x200 Total=200 Dominant=long_scoreboard (100.0%)
}

func ExampleAttributePCSamples() {
	records := []cuptix.ActivityRecord{
		{
			Kind:     cupti.ActivityKindConcurrentKernel,
			Name:     "vec_add",
			Start:    1000,
			End:      3000,
			Complete: true,
		},
	}
	metrics := []cuptix.SASSMetric{
		{
			PC:           0x10,
			KernelName:   "vec_add",
			TotalSamples: 100,
			Selected:     20,
			StallSamples: 80,
			Stalls: []cuptix.PipelineStall{
				{Name: "long_scoreboard", Samples: 80, Percent: 100.0},
			},
		},
	}
	attributed := cuptix.AttributePCSamples(records, metrics)
	if len(attributed) > 0 {
		ak := attributed[0]
		fmt.Printf("%s: %dns dominant=%s (%.1f%%)\n",
			ak.KernelName, ak.DurationNs, ak.DominantStall, ak.DominantPct)
	}
	// Output:
	// vec_add: 2000ns dominant=long_scoreboard (100.0%)
}

func ExampleCapturePhase() {
	// CapturePhase executes a workload under bounded PC sampling with explicit limits,
	// device synchronization, final draining, and cleanup.
	cfg := cuptix.PhaseConfig{
		Limits: cuptix.PhaseLimits{
			MaxBatches:   2,
			DrainTimeout: 100,
		},
	}
	// Invalid zero context is rejected before any native calls.
	_, err := cuptix.CapturePhase(context.Background(), 0, cfg, nil, nil)
	fmt.Println(err)
	// Output:
	// cuptipcsampling: invalid context
}
