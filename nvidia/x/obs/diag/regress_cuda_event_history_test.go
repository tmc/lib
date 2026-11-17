package diag_test

import (
	"context"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func TestCUDAEventReplayHistoryCompare(t *testing.T) {
	inc := validAdmittedIncident()
	inc.ObservedEnvironment.Domain = "test-domain"
	const digest = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{
		Oracle:         diag.CorrectnessOracle{Method: "digest-exact", ExpectedDigest: digest},
		Rounds:         3,
		ExecutionScope: diag.TimingScope{Channel: timing.TimingCUDAEvent},
		StoppingRules:  diag.RegressStoppingRules{RelativeThreshold: 0.1, MinSamples: 3},
	})
	if err != nil {
		t.Fatal(err)
	}
	artifact, err := kernel.NewArtifact(kernel.KindPTX, []byte(".version 8.0\n.target sm_121a\n.address_size 64\n.visible .entry matmul() { ret; }\n"), "matmul", kernel.Schema{}, "sm_121a")
	if err != nil {
		t.Fatal(err)
	}
	link := diag.HistoryLinkOptions{CompilerInputKey: "test-source", Artifact: artifact, Compiler: nvrtc.CacheCompilerIdentity{NVRTCVersion: "12.8", DriverSONAME: "libcuda.so.1", TargetArch: "sm_121a"}, Workload: nvrtc.WorkloadIdentity{ProgramID: "gemm_repro", NumericalMode: "fp32", ShapeDims: []int{128, 128}}, Entry: "matmul", Qualified: true}
	makeRecord := func(candidate time.Duration) cudaprof.HistoryRecord {
		t.Helper()
		runner := diag.ReplayFunc(func(ctx context.Context, name string, round int) (timing.Receipt, []float64, error) {
			d := 100 * time.Nanosecond
			if name == "candidate" {
				d = candidate
			}
			r := timing.Receipt{Name: name, Round: round, Complete: true, Digest: digest}
			if err := r.RecordTiming(timing.TimingCUDAEvent, d); err != nil {
				return r, nil, err
			}
			return r, nil, nil
		})
		exec, comparison, err := diag.Replay(context.Background(), plan, runner, diag.ReplayOptions{CurrentEnvironment: inc.ObservedEnvironment})
		if err != nil {
			t.Fatal(err)
		}
		record, err := diag.LinkToProfileHistory(plan, exec, comparison, link)
		if err != nil {
			t.Fatal(err)
		}
		if len(record.Facts) != 1 || record.Facts[0].Name != string(timing.TimingCUDAEvent) {
			t.Fatalf("facts = %+v", record.Facts)
		}
		return record
	}
	before, after := makeRecord(100*time.Nanosecond), makeRecord(130*time.Nanosecond)
	policy := cudaprof.Policy{Timing: string(timing.TimingCUDAEvent), RelativeThreshold: 0.1, MinSamples: 3}
	comparison, err := cudaprof.CompareHistory(before, after, policy)
	if err != nil || comparison.Performance != cudaprof.Fail {
		t.Fatalf("event history compare = %+v, %v", comparison, err)
	}
	policy.Timing = string(timing.TimingGPUBusy)
	comparison, err = cudaprof.CompareHistory(before, after, policy)
	if err != nil || comparison.Performance != cudaprof.Unknown {
		t.Fatalf("missing busy compare = %+v, %v", comparison, err)
	}
	policy.Timing = "unknown"
	if _, err := cudaprof.CompareHistory(before, after, policy); err == nil {
		t.Fatal("unknown channel accepted")
	}
}
