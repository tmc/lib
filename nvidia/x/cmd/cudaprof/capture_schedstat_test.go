package main

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

func TestParseSchedstat(t *testing.T) {
	tests := []struct {
		name   string
		input  string
		want   schedstatSample
		wantOK bool
	}{
		{
			name:   "valid standard line",
			input:  "123456789 987654 42\n",
			want:   schedstatSample{CPUNs: 123456789, RunqueueWaitNs: 987654, Timeslices: 42},
			wantOK: true,
		},
		{
			name:   "valid zeros with extra spaces",
			input:  "  0   0\t0  \n",
			want:   schedstatSample{},
			wantOK: true,
		},
		{
			name:   "missing field",
			input:  "123 456\n",
			wantOK: false,
		},
		{
			name:   "empty",
			input:  "",
			wantOK: false,
		},
		{
			name:   "negative value",
			input:  "100 -5 1\n",
			wantOK: false,
		},
		{
			name:   "non-numeric",
			input:  "100 abc 1\n",
			wantOK: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := parseSchedstat([]byte(tt.input))
			if ok != tt.wantOK {
				t.Fatalf("parseSchedstat(%q) ok = %v, want %v", tt.input, ok, tt.wantOK)
			}
			if ok && got != tt.want {
				t.Errorf("parseSchedstat(%q) = %+v, want %+v", tt.input, got, tt.want)
			}
		})
	}
}

func TestDiffSchedstat(t *testing.T) {
	tests := []struct {
		name       string
		start, end schedstatSample
		want       processSchedstat
	}{
		{
			name:  "normal delta",
			start: schedstatSample{CPUNs: 1_000_000, RunqueueWaitNs: 200_000, Timeslices: 10},
			end:   schedstatSample{CPUNs: 4_500_000, RunqueueWaitNs: 950_000, Timeslices: 27},
			want:  processSchedstat{CPUNs: 3_500_000, RunqueueWaitNs: 750_000, Timeslices: 17},
		},
		{
			name:  "equal samples yield zero delta",
			start: schedstatSample{CPUNs: 500, RunqueueWaitNs: 50, Timeslices: 3},
			end:   schedstatSample{CPUNs: 500, RunqueueWaitNs: 50, Timeslices: 3},
			want:  processSchedstat{},
		},
		{
			name:  "backwards counter clamps to zero",
			start: schedstatSample{CPUNs: 900, RunqueueWaitNs: 300, Timeslices: 9},
			end:   schedstatSample{CPUNs: 100, RunqueueWaitNs: 400, Timeslices: 2},
			want:  processSchedstat{CPUNs: 0, RunqueueWaitNs: 100, Timeslices: 0},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := diffSchedstat(tt.start, tt.end)
			if got == nil || *got != tt.want {
				t.Errorf("diffSchedstat(%+v, %+v) = %+v, want %+v", tt.start, tt.end, got, tt.want)
			}
		})
	}
}

func TestSessionWatchSchedstatDeltaAndProcessCompleteness(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "process-101-1"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "process-202-1"), 0700); err != nil {
		t.Fatal(err)
	}

	var mu sync.Mutex
	phase := 0
	fakeStarted := func(pid int) string {
		mu.Lock()
		defer mu.Unlock()
		if pid == 202 && phase > 0 {
			// Simulate PID 202 reused by another process before stop().
			return "reused-start-tick"
		}
		return "orig-start-tick"
	}
	fakeSchedstat := func(pid int) (schedstatSample, bool) {
		mu.Lock()
		defer mu.Unlock()
		switch pid {
		case 101:
			if phase == 0 {
				return schedstatSample{CPUNs: 10_000, RunqueueWaitNs: 1_000, Timeslices: 5}, true
			}
			return schedstatSample{CPUNs: 55_000, RunqueueWaitNs: 9_500, Timeslices: 17}, true
		case 202:
			if phase == 0 {
				return schedstatSample{CPUNs: 20_000, RunqueueWaitNs: 2_000, Timeslices: 8}, true
			}
			// Must be ignored because PID 202 start time changed.
			return schedstatSample{CPUNs: 999_999, RunqueueWaitNs: 888_888, Timeslices: 777}, true
		}
		return schedstatSample{}, false
	}

	w := &sessionWatch{
		dir:        dir,
		commands:   true,
		log:        io.Discard,
		stopc:      make(chan struct{}),
		done:       make(chan struct{}),
		seen:       make(map[string]bool),
		command:    make(map[[2]uint64]string),
		first:      make(map[[2]uint64]string),
		start:      make(map[[2]uint64]string),
		schedStart: make(map[[2]uint64]schedstatSample),
		schedLast:  make(map[[2]uint64]schedstatSample),
		cmdline:    func(int) string { return "sglang::scheduler_TP0" },
		started:    fakeStarted,
		schedstat:  fakeSchedstat,
	}

	// Discovery pass.
	w.poll("")

	// Advance counters and simulate PID 202 reuse before stop.
	mu.Lock()
	phase = 1
	mu.Unlock()

	close(w.done)
	w.stop()

	deltas := w.schedstats()
	got101 := deltas[[2]uint64{101, 1}]
	if got101 == nil {
		t.Fatalf("missing schedstat delta for pid 101")
	}
	want101 := processSchedstat{CPUNs: 45_000, RunqueueWaitNs: 8_500, Timeslices: 12}
	if *got101 != want101 {
		t.Errorf("pid 101 schedstat = %+v, want %+v", *got101, want101)
	}
	got202 := deltas[[2]uint64{202, 1}]
	if got202 == nil {
		t.Fatalf("missing schedstat delta for pid 202")
	}
	if got202.RunqueueWaitNs != 0 || got202.CPUNs != 0 {
		t.Errorf("pid 202 reused PID leaked into schedstat delta: %+v", *got202)
	}

	// Verify capture-status.json serialization through buildProcessCompleteness.
	res := captureResult{
		TargetPID: 101,
		targetGeneration: captureWorker{
			Process:     101,
			Generation:  1,
			Disposition: "finalized",
			Finalized:   true,
			Command:     "sglang::scheduler_TP0",
			Schedstat:   got101,
		},
	}
	pc := buildProcessCompleteness(res)
	raw, err := json.Marshal(pc)
	if err != nil {
		t.Fatalf("marshal processCompleteness: %v", err)
	}
	var decoded struct {
		Generations []struct {
			Process   uint64            `json:"process"`
			Schedstat *processSchedstat `json:"schedstat"`
		} `json:"generations"`
	}
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("unmarshal processCompleteness: %v", err)
	}
	if len(decoded.Generations) != 1 || decoded.Generations[0].Schedstat == nil {
		t.Fatalf("missing schedstat in JSON: %s", raw)
	}
	if *decoded.Generations[0].Schedstat != want101 {
		t.Errorf("decoded schedstat = %+v, want %+v", *decoded.Generations[0].Schedstat, want101)
	}
}
