package limiter

import (
	"slices"
	"testing"
)

// gb10 returns metrics for a 1 ms GB10 launch: dram, l2, issue and tensor
// as fractions of peak, occupancy and smActive as fractions.
func gb10(dram, l2, issue, tensor, occupancy float64) map[string]float64 {
	const ns = 1e6
	m := map[string]float64{
		"gpu__time_duration.sum": ns,
		l2MissMetric:             dram * 239.6 * ns / 32,
		"lts__t_sectors.avg.pct_of_peak_sustained_elapsed":    100 * l2,
		"smsp__issue_active.avg.pct_of_peak_sustained_active": 100 * issue,
		occupancyMetric: 100 * occupancy,
	}
	if tensor >= 0 {
		m[tensorMetrics[0]] = 100 * tensor
	}
	return m
}

func TestDiagnose(t *testing.T) {
	latencyStalls := map[string]uint64{"smsp__pcsamp_warps_issue_stalled_long_scoreboard": 800, "smsp__pcsamp_warps_issue_stalled_selected": 100}
	barrierStalls := map[string]uint64{"barrier": 600, "long_scoreboard": 100, "selected": 50}
	tests := []struct {
		name   string
		in     Input
		want   Limiter
		action string
	}{
		{"memory", Input{Metrics: gb10(0.9, 0.5, 0.2, -1, 0.8), Stalls: latencyStalls}, MemoryBandwidth, "reduce-bytes"},
		{"memory below ceiling", Input{Metrics: gb10(0.7, 0.4, 0.2, -1, 0.8), Stalls: latencyStalls}, MemoryBandwidth, "more-bytes-in-flight"},
		{"l2", Input{Metrics: gb10(0.2, 0.85, 0.3, -1, 0.8), Stalls: latencyStalls}, L2, "reuse-on-chip"},
		{"issue", Input{Metrics: gb10(0.01, 0.02, 0.92, -1, 0.9)}, Issue, "fewer-instructions"},
		{"tensor", Input{Metrics: gb10(0.01, 0.05, 0.4, 0.9, 0.5)}, TensorPipe, "narrower-mma"},
		{"latency", Input{Metrics: gb10(0.3, 0.2, 0.1, -1, 0.7), Stalls: latencyStalls}, Latency, "more-memory-parallelism"},
		{"occupancy small grid", Input{Metrics: gb10(0.01, 0.01, 0.2, -1, 0.5), Stalls: latencyStalls,
			Launch: Launch{Grid: [3]int{16, 1, 1}, Block: [3]int{128, 1, 1}, SMs: 48}}, Occupancy, "more-ctas"},
		{"occupancy few warps", Input{Metrics: gb10(0.05, 0.05, 0.1, -1, 0.08), Stalls: latencyStalls}, Occupancy, "raise-occupancy"},
		{"barrier", Input{Metrics: gb10(0.01, 0.01, 0.1, -1, 0.9), Stalls: barrierStalls}, Barrier, "balance-warps"},
		{"no throughput or stalls", Input{Metrics: map[string]float64{"gpu__time_duration.sum": 1e6}}, Unknown, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tt.in.Kernel = "k"
			tt.in.Device = "NVIDIA GB10"
			tt.in.Residency = "device"
			v, err := Diagnose(tt.in)
			if err != nil {
				t.Fatal(err)
			}
			if v.Limiter != tt.want {
				t.Fatalf("limiter = %s, want %s (scores %v)", v.Limiter, tt.want, v.Scores)
			}
			if v.Confidence < 0 || v.Confidence > 1 {
				t.Errorf("confidence %v outside [0, 1]", v.Confidence)
			}
			if tt.action == "" {
				if len(v.Actions) != 0 {
					t.Errorf("actions = %v, want none", v.Actions)
				}
				return
			}
			if len(v.Actions) == 0 || v.Actions[0].ID != tt.action {
				t.Errorf("first action = %v, want %s", v.Actions, tt.action)
			}
			for _, a := range v.Actions {
				if a.Relieves != v.Limiter {
					t.Errorf("action %s relieves %s, verdict names %s", a.ID, a.Relieves, v.Limiter)
				}
			}
		})
	}
}

func TestDiagnoseConfidence(t *testing.T) {
	conf := func(in Input) float64 {
		in.Kernel, in.Device, in.Residency = "k", "NVIDIA GB10", "device"
		v, err := Diagnose(in)
		if err != nil {
			t.Fatal(err)
		}
		return v.Confidence
	}
	stalls := map[string]uint64{"long_scoreboard": 10}
	clear := conf(Input{Metrics: gb10(0.95, 0.3, 0.1, -1, 0.8), Stalls: stalls})
	colimited := conf(Input{Metrics: gb10(0.95, 0.88, 0.1, -1, 0.8), Stalls: stalls})
	borderline := conf(Input{Metrics: gb10(0.62, 0.3, 0.1, -1, 0.8), Stalls: stalls})
	partial := conf(Input{Metrics: map[string]float64{"gpu__time_duration.sum": 1e6, l2MissMetric: 0.95 * 239.6 * 1e6 / 32}})
	if !(clear > colimited && clear > borderline && clear > partial) {
		t.Errorf("confidence clear %v, co-limited %v, borderline %v, partial evidence %v: want clear highest", clear, colimited, borderline, partial)
	}
}

func TestDiagnoseUnknownResidency(t *testing.T) {
	v, err := Diagnose(Input{Kernel: "k", Device: "NVIDIA GB10", Metrics: gb10(0.9, 0.1, 0.1, -1, 0.8)})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.ContainsFunc(v.Notes, func(n string) bool {
		return n == "residency unknown: memory bandwidth judged against the device-resident ceiling"
	}) {
		t.Errorf("notes = %q, want the residency note", v.Notes)
	}
}

func TestDiagnoseErrors(t *testing.T) {
	for _, in := range []Input{{Metrics: map[string]float64{"x": 1}}, {Kernel: "k"}} {
		if _, err := Diagnose(in); err == nil {
			t.Errorf("Diagnose(%+v) succeeded, want error", in)
		}
	}
}

func TestReasonName(t *testing.T) {
	tests := []struct {
		native string
		want   string
		ok     bool
	}{
		{"smsp__pcsamp_warps_issue_stalled_long_scoreboard", "long_scoreboard", true},
		{"smsp__pcsamp_warps_issue_stalled_long_scoreboard_not_issued", "long_scoreboard_not_issued", false},
		{"stall_barrier", "barrier", true},
		{"smsp__pcsamp_warps_issue_stalled_selected", "selected", true},
		{"not_selected", "not_selected", true},
	}
	for _, tt := range tests {
		got, ok := ReasonName(tt.native)
		if got != tt.want || ok != tt.ok {
			t.Errorf("ReasonName(%q) = %q, %v; want %q, %v", tt.native, got, ok, tt.want, tt.ok)
		}
	}
}
