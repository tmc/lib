package limiter

import "testing"

func verdicts(t *testing.T, inputs ...Input) []*Verdict {
	t.Helper()
	var vs []*Verdict
	for _, in := range inputs {
		in.Kernel, in.Device, in.Residency = "k", "NVIDIA GB10", "device"
		v, err := Diagnose(in)
		if err != nil {
			t.Fatal(err)
		}
		vs = append(vs, v)
	}
	return vs
}

// withDuration sets the duration of gb10's 1 ms metrics, keeping their
// bandwidth.
func withDuration(m map[string]float64, ns float64) map[string]float64 {
	m[l2MissMetric] *= ns / m["gpu__time_duration.sum"]
	m["gpu__time_duration.sum"] = ns
	return m
}

func TestCompare(t *testing.T) {
	small := Launch{Grid: [3]int{1, 1, 1}, Block: [3]int{1024, 1, 1}, SMs: 48}
	big := Launch{Grid: [3]int{96, 1, 1}, Block: [3]int{256, 1, 1}, SMs: 48}
	stalls := map[string]uint64{"long_scoreboard": 900, "selected": 100}
	starved := func(ns float64) Input {
		return Input{Launch: small, Stalls: stalls, Metrics: withDuration(gb10(0.02, 0.01, 0.01, -1, 0.02), ns)}
	}
	spread := func(ns float64) Input {
		return Input{Launch: big, Stalls: stalls, Metrics: withDuration(gb10(0.3, 0.2, 0.1, -1, 0.5), ns)}
	}
	tests := []struct {
		name          string
		base, cand    []Input
		wantBase      Limiter
		wantCand      Limiter
		durationMoved bool
	}{
		{"relieved", []Input{starved(20e3), starved(20.4e3), starved(19.8e3)}, []Input{spread(4e3), spread(4.1e3), spread(3.9e3)}, Occupancy, Latency, true},
		{"within noise", []Input{starved(20e3), starved(22e3)}, []Input{starved(21e3), starved(20.5e3)}, Occupancy, Occupancy, false},
		{"single verdicts", []Input{starved(20e3)}, []Input{spread(4e3)}, Occupancy, Latency, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, err := Compare(verdicts(t, tt.base...), verdicts(t, tt.cand...))
			if err != nil {
				t.Fatal(err)
			}
			if c.Base != tt.wantBase || c.Candidate != tt.wantCand || c.LimiterChanged != (tt.wantBase != tt.wantCand) {
				t.Errorf("limiters %s -> %s (changed %t), want %s -> %s", c.Base, c.Candidate, c.LimiterChanged, tt.wantBase, tt.wantCand)
			}
			if c.Duration.Moved != tt.durationMoved {
				t.Errorf("duration %+v: moved %t, want %t", c.Duration, c.Duration.Moved, tt.durationMoved)
			}
			if c.BaseLimiter.Name != "score."+string(tt.wantBase) {
				t.Errorf("base limiter change %+v", c.BaseLimiter)
			}
		})
	}
}

func TestCompareErrors(t *testing.T) {
	v := verdicts(t, Input{Metrics: gb10(0.9, 0.1, 0.1, -1, 0.5)})
	for _, tt := range [][2][]*Verdict{{nil, v}, {v, nil}, {{nil}, v}} {
		if _, err := Compare(tt[0], tt[1]); err == nil {
			t.Errorf("Compare(%v, %v) succeeded, want error", tt[0], tt[1])
		}
	}
}
