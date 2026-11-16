package peerprobe

import (
	"strings"
	"testing"
)

func TestSource(t *testing.T) {
	for _, want := range []string{
		`extern "C" __global__ void ` + PingKernel + "(",
		`extern "C" __global__ void ` + PongKernel + "(",
		"%%globaltimer",
		"st.release.sys.global.u64",
		"ld.acquire.sys.global.u64",
		"i < limit", // the bounded poll
	} {
		if !strings.Contains(Source, want) {
			t.Errorf("Source does not contain %q", want)
		}
	}
	// The kernels index state by the exported word numbers.
	for _, want := range []string{"state[0] = r", "state[1] = r", "state[2] = peerprobe_now() - start"} {
		if !strings.Contains(Source, want) {
			t.Errorf("Source does not contain %q", want)
		}
	}
	if StatePingTimeout != 0 || StatePongTimeout != 1 || StateSpanNs != 2 || StateWords != 3 {
		t.Errorf("state words moved; update Source")
	}
}

func seq(n int) []uint64 {
	s := make([]uint64, n)
	for i := range s {
		s[i] = uint64(i + 1)
	}
	return s
}

func with(s []uint64, i int, v uint64) []uint64 {
	s[i] = v
	return s
}

func TestCheck(t *testing.T) {
	ok := []uint64{0, 0, 1000}
	tests := []struct {
		name       string
		rounds     int
		state      []uint64
		ping, pong []uint64
		err        string
	}{
		{"good", 4, ok, seq(4), seq(4), ""},
		{"ping timeout", 4, []uint64{3, 0, 0}, seq(4), seq(4), "ping gave up waiting for round 3"},
		{"pong timeout", 4, []uint64{1, 1, 0}, seq(4), seq(4), "pong gave up waiting for round 1"},
		{"stale ping value", 4, ok, with(seq(4), 2, 2), seq(4), "ping received 2 in round 3"},
		{"stale pong value", 4, ok, seq(4), with(seq(4), 0, 0), "pong received 0 in round 1"},
		{"last value wrong", 4, ok, with(seq(4), 3, 5), seq(4), "ping received 5 in round 4"},
		{"short log", 4, ok, seq(3), seq(4), "ping log holds 3 values"},
		{"short pong log", 4, ok, seq(4), seq(5), "pong log holds 5 values"},
		{"short state", 4, []uint64{0, 0}, seq(4), seq(4), "state holds 2 words"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := Check(tt.rounds, tt.state, tt.ping, tt.pong)
			if tt.err == "" {
				if err != nil {
					t.Fatalf("Check = %v, want nil", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Fatalf("Check = %v, want error containing %q", err, tt.err)
			}
		})
	}
}

func TestSummarize(t *testing.T) {
	tests := []struct {
		name   string
		times  []uint64
		warmup int
		span   uint64
		want   Summary
		err    bool
	}{
		{"odd", []uint64{900, 30, 10, 20}, 1, 1000, Summary{Rounds: 3, MedianNs: 20, MinNs: 10, MaxNs: 30, MeanNs: 250, OneWayNs: 10}, false},
		{"even", []uint64{40, 10, 20, 30}, 0, 400, Summary{Rounds: 4, MedianNs: 25, MinNs: 10, MaxNs: 40, MeanNs: 100, OneWayNs: 12.5}, false},
		{"one left", []uint64{5, 7}, 1, 14, Summary{Rounds: 1, MedianNs: 7, MinNs: 7, MaxNs: 7, MeanNs: 7, OneWayNs: 3.5}, false},
		{"all warmup", []uint64{5, 7}, 2, 14, Summary{}, true},
		{"empty", nil, 0, 14, Summary{}, true},
		{"negative warmup", []uint64{5}, -1, 5, Summary{}, true},
		{"zero span", []uint64{5}, 0, 0, Summary{}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			orig := append([]uint64(nil), tt.times...)
			got, err := Summarize(tt.times, tt.warmup, tt.span)
			if (err != nil) != tt.err {
				t.Fatalf("Summarize error = %v, want error %v", err, tt.err)
			}
			if got != tt.want {
				t.Errorf("Summarize = %+v, want %+v", got, tt.want)
			}
			for i := range orig {
				if orig[i] != tt.times[i] {
					t.Fatalf("Summarize reordered its input")
				}
			}
		})
	}
}
