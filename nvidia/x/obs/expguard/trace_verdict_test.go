package expguard

import (
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
)

func TestEvaluateTraceVerdicts(t *testing.T) {
	validCounters := []MemoryCounterSpec{
		{
			Source:     MemorySourceNVMLProcess,
			Scope:      MemoryScopeDeviceOnly,
			LowerBound: true,
			Status:     diff.StatusMeasured,
			Bytes:      4 << 30,
			Label:      "nvml_used_gpu_mem",
		},
		{
			Source:     MemorySourceCgroup,
			Scope:      MemoryScopeHostPlusDevice,
			LowerBound: false,
			Status:     diff.StatusMeasured,
			Bytes:      18 << 30,
			Label:      "cgroup_memory_current",
		},
		{
			Source:     MemorySourceCuMemGetInfo,
			Scope:      MemoryScopeDeviceOnly,
			LowerBound: false,
			Status:     diff.StatusMeasured,
			Bytes:      6 << 30,
			Label:      "cu_mem_delta",
		},
		{
			Source:     MemorySourceProcMemInfo,
			Scope:      MemoryScopeHostOnly,
			LowerBound: true,
			Status:     diff.StatusMeasured,
			Bytes:      96 << 30,
			Label:      "proc_mem_available",
		},
	}

	cases := []struct {
		name         string
		in           TraceVerdictInput
		wantCoverage string
		wantTiming   string
	}{
		{
			name: "clean_coverage_and_timing_pass",
			in: TraceVerdictInput{
				ExecutionMode:          ExecModeEager,
				ProfilerStoppedCleanly: true,
				LostRows:               0,
				ExpectedActivities:     128,
				ObservedActivities:     128,
				SerialOverlaps:         0,
				MemoryCounters:         validCounters,
			},
			wantCoverage: TraceVerdictPass,
			wantTiming:   TraceVerdictPass,
		},
		{
			name: "coverage_pass_with_serial_overlaps_holds_timing_only",
			in: TraceVerdictInput{
				ExecutionMode:          ExecModeCompiled,
				ProfilerStoppedCleanly: true,
				LostRows:               0,
				ExpectedActivities:     256,
				ObservedActivities:     260,
				SerialOverlaps:         3,
				MemoryCounters:         validCounters,
			},
			wantCoverage: TraceVerdictPass,
			wantTiming:   TraceVerdictHold,
		},
		{
			name: "unclean_stop_holds_both",
			in: TraceVerdictInput{
				ExecutionMode:          ExecModeGraphReplay,
				GraphReplay:            true,
				ProfilerStoppedCleanly: false,
				LostRows:               0,
				ExpectedActivities:     64,
				ObservedActivities:     64,
				SerialOverlaps:         0,
			},
			wantCoverage: TraceVerdictHold,
			wantTiming:   TraceVerdictHold,
		},
		{
			name: "lost_rows_holds_both_even_with_zero_overlaps",
			in: TraceVerdictInput{
				ExecutionMode:          ExecModeEager,
				ProfilerStoppedCleanly: true,
				LostRows:               5,
				ExpectedActivities:     100,
				ObservedActivities:     100,
				SerialOverlaps:         0,
			},
			wantCoverage: TraceVerdictHold,
			wantTiming:   TraceVerdictHold,
		},
		{
			name: "short_observed_activities_holds_both",
			in: TraceVerdictInput{
				ExecutionMode:          ExecModeCompiled,
				ProfilerStoppedCleanly: true,
				LostRows:               0,
				ExpectedActivities:     100,
				ObservedActivities:     99,
				SerialOverlaps:         0,
			},
			wantCoverage: TraceVerdictHold,
			wantTiming:   TraceVerdictHold,
		},
		{
			name:         "zero_value_fails_closed",
			in:           TraceVerdictInput{},
			wantCoverage: TraceVerdictHold,
			wantTiming:   TraceVerdictHold,
		},
		{
			name: "negative_serial_overlaps_holds_timing",
			in: TraceVerdictInput{
				ProfilerStoppedCleanly: true,
				LostRows:               0,
				ExpectedActivities:     10,
				ObservedActivities:     10,
				SerialOverlaps:         -1,
			},
			wantCoverage: TraceVerdictPass,
			wantTiming:   TraceVerdictHold,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rep := EvaluateTraceVerdicts(tc.in)
			if rep.CoverageVerdict != tc.wantCoverage {
				t.Fatalf("CoverageVerdict = %q, want %q (reasons=%v)", rep.CoverageVerdict, tc.wantCoverage, rep.CoverageReasons)
			}
			if rep.TimingVerdict != tc.wantTiming {
				t.Fatalf("TimingVerdict = %q, want %q (reasons=%v)", rep.TimingVerdict, tc.wantTiming, rep.TimingReasons)
			}
			if len(rep.InvalidCounters) != 0 {
				t.Fatalf("unexpected InvalidCounters: %v", rep.InvalidCounters)
			}
		})
	}

	t.Run("memory_counters_preserved_and_validated", func(t *testing.T) {
		in := TraceVerdictInput{
			ExecutionMode:          ExecModeGraphReplay,
			ProfilerStoppedCleanly: true,
			ExpectedActivities:     32,
			ObservedActivities:     32,
			MemoryCounters: append(slices.Clone(validCounters), MemoryCounterSpec{
				Source: "bogus_source",
				Scope:  "bogus_scope",
			}),
		}
		rep := EvaluateTraceVerdicts(in)
		if !rep.GraphReplay || rep.ExecutionMode != ExecModeGraphReplay {
			t.Fatalf("graph replay mode not preserved: mode=%q replay=%v", rep.ExecutionMode, rep.GraphReplay)
		}
		if len(rep.MemoryCounters) != 5 {
			t.Fatalf("MemoryCounters len = %d, want 5", len(rep.MemoryCounters))
		}
		if !rep.MemoryCounters[0].Valid() || !rep.MemoryCounters[0].LowerBound {
			t.Fatalf("counter[0] expected valid LowerBound: %+v", rep.MemoryCounters[0])
		}
		if rep.MemoryCounters[4].Valid() {
			t.Fatalf("bogus counter unexpectedly valid: %+v", rep.MemoryCounters[4])
		}
		if len(rep.InvalidCounters) != 2 {
			t.Fatalf("InvalidCounters = %v, want 2 errors (source + scope)", rep.InvalidCounters)
		}
		// Mutating input slice must not mutate report.
		in.MemoryCounters[0].Bytes = 0
		if rep.MemoryCounters[0].Bytes != 4<<30 {
			t.Fatalf("report MemoryCounters aliased input slice")
		}
	})
}
