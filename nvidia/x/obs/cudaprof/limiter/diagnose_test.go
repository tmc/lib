package limiter

import (
	"slices"
	"strings"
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

// TestDiagnoseL2Resident checks that L2-miss traffic above the measured
// memory ceiling is not read as memory bandwidth, and that below it it is,
// with a note that it is an upper bound.
func TestDiagnoseL2Resident(t *testing.T) {
	tests := []struct {
		name     string
		dram     float64
		want     Limiter
		evidence string
		note     string
	}{
		// 280.4 GB/s at a 12 MB working set, measured by cudaharness.
		{"above ceiling", 280.4 / 239.6, Latency, "l2_miss_bandwidth", "some were served without reaching memory"},
		{"below ceiling", 0.9, MemoryBandwidth, "dram_bandwidth", "an upper bound on memory traffic"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in := Input{Kernel: "k", Device: "NVIDIA GB10", Residency: "device",
				Metrics: gb10(tt.dram, 0.3, 0.2, -1, 0.8),
				Stalls:  map[string]uint64{"long_scoreboard": 800, "selected": 100}}
			v, err := Diagnose(in)
			if err != nil {
				t.Fatal(err)
			}
			if v.Limiter != tt.want {
				t.Errorf("limiter = %s, want %s", v.Limiter, tt.want)
			}
			if !slices.ContainsFunc(v.Evidence, func(e Evidence) bool { return e.Name == tt.evidence }) {
				t.Errorf("no %s evidence in %v", tt.evidence, v.Evidence)
			}
			if !slices.ContainsFunc(v.Notes, func(n string) bool { return strings.Contains(n, tt.note) }) {
				t.Errorf("no note containing %q in %q", tt.note, v.Notes)
			}
		})
	}
}

// TestDiagnoseL2ResidentReadWrite checks that the l2MissReadWrite fallback
// applies the same overCeiling guard and upper-bound note as l2MissMetric.
func TestDiagnoseL2ResidentReadWrite(t *testing.T) {
	const ns = 1e6
	tests := []struct {
		name            string
		dram            float64
		want            Limiter
		evidence        string
		note            string
		wantUnavailable bool
	}{
		{"above ceiling", 280.4 / 239.6, Latency, "l2_miss_bandwidth", "some were served without reaching memory", true},
		{"below ceiling", 0.9, MemoryBandwidth, "dram_bandwidth", "an upper bound on memory traffic", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			totalSectors := tt.dram * 239.6 * ns / 32
			m := map[string]float64{
				"gpu__time_duration.sum": ns,
				l2MissReadWrite[0]:       0.6 * totalSectors,
				l2MissReadWrite[1]:       0.4 * totalSectors,
				"lts__t_sectors.avg.pct_of_peak_sustained_elapsed":    30,
				"smsp__issue_active.avg.pct_of_peak_sustained_active": 20,
				occupancyMetric: 80,
			}
			v, err := Diagnose(Input{
				Kernel:    "k",
				Device:    "NVIDIA GB10",
				Residency: "device",
				Metrics:   m,
				Stalls:    map[string]uint64{"long_scoreboard": 800, "selected": 100},
			})
			if err != nil {
				t.Fatal(err)
			}
			if v.Limiter != tt.want {
				t.Errorf("limiter = %s, want %s", v.Limiter, tt.want)
			}
			if !slices.ContainsFunc(v.Evidence, func(e Evidence) bool { return e.Name == tt.evidence }) {
				t.Errorf("no %s evidence in %v", tt.evidence, v.Evidence)
			}
			if !slices.ContainsFunc(v.Notes, func(n string) bool { return strings.Contains(n, tt.note) }) {
				t.Errorf("no note containing %q in %q", tt.note, v.Notes)
			}
			gotUnavail := slices.Contains(v.Unavailable, "dram_bandwidth")
			if gotUnavail != tt.wantUnavailable {
				t.Errorf("dram_bandwidth in Unavailable = %v, want %v (unavailable=%v)", gotUnavail, tt.wantUnavailable, v.Unavailable)
			}
		})
	}
}

// TestDiagnoseRefusesOverPeak checks that a percent-of-peak reading far
// above 100, such as 356% achieved occupancy, is refused, not used.
func TestDiagnoseRefusesOverPeak(t *testing.T) {
	m := gb10(0.1, 0.1, 0.1, -1, 3.561)
	v, err := Diagnose(Input{Kernel: "k", Device: "NVIDIA GB10", Residency: "device", Metrics: m})
	if err != nil {
		t.Fatal(err)
	}
	if slices.ContainsFunc(v.Evidence, func(e Evidence) bool { return e.Name == "achieved_occupancy" }) {
		t.Errorf("achieved_occupancy of 356%% used as evidence: %v", v.Evidence)
	}
	if !slices.Contains(v.Unavailable, "achieved_occupancy") {
		t.Errorf("unavailable = %v, want achieved_occupancy", v.Unavailable)
	}
	if !slices.ContainsFunc(v.Notes, func(n string) bool { return strings.Contains(n, "refused") }) {
		t.Errorf("no refusal note in %q", v.Notes)
	}
}

func TestEvidenceString(t *testing.T) {
	tests := []struct {
		e    Evidence
		want string
	}{
		{Evidence{Name: "dram_bandwidth", Value: 215.3, Unit: "GB/s", Fraction: 0.8986, Ceiling: 239.6, Basis: BasisMeasured},
			"dram_bandwidth = 215.3 GB/s (90% of 239.6 GB/s, measured)"},
		{Evidence{Name: "issue_active", Value: 92, Unit: "%", Fraction: 0.92, Basis: BasisCounterPeak},
			"issue_active = 92 % (counter-peak)"},
		{Evidence{Name: "ctas_per_sm", Value: 2, Unit: "ctas", Basis: BasisLaunch}, "ctas_per_sm = 2 ctas (launch)"},
		{Evidence{Name: "x", Value: 1, Unit: "ns"}, "x = 1 ns"},
	}
	for _, tt := range tests {
		if got := tt.e.String(); got != tt.want {
			t.Errorf("String() = %q, want %q", got, tt.want)
		}
		if strings.Contains(tt.e.String(), "of 0") {
			t.Errorf("%q divides by zero", tt.e.String())
		}
	}
}
