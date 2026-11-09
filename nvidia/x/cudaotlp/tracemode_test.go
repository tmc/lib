package cudaotlp

import (
	"flag"
	"testing"
	"time"
)

func TestParseTraceMode(t *testing.T) {
	for _, tt := range []struct {
		in      string
		want    TraceMode
		wantErr bool
	}{
		{"off", TraceModeOff, false},
		{"telemetry", TraceModeTelemetry, false},
		{"step", TraceModeStep, false},
		{"host", TraceModeHost, false},
		{"kernel-timestamps", TraceModeKernelTimestamps, false},
		{"iket-kernel", TraceModeIKETKernel, false},
		{"iket-stage", TraceModeIKETStage, false},
		{"iket-warps", TraceModeIKETWarps, false},
		{"", 0, true},
		{"IKET-STAGE", 0, true},
		{"iket", 0, true},
		{"kernel", 0, true},
	} {
		got, err := ParseTraceMode(tt.in)
		if (err != nil) != tt.wantErr || got != tt.want {
			t.Errorf("ParseTraceMode(%q) = %v, %v; want %v, error %v", tt.in, got, err, tt.want, tt.wantErr)
		}
	}
}

func TestTraceModeRoundTrip(t *testing.T) {
	modes := TraceModes()
	if len(modes) != 8 {
		t.Fatalf("%d modes, want 8", len(modes))
	}
	for i, m := range modes {
		if i > 0 && modes[i-1] >= m {
			t.Errorf("modes not ordered: %v before %v", modes[i-1], m)
		}
		got, err := ParseTraceMode(m.String())
		if err != nil || got != m {
			t.Errorf("ParseTraceMode(%v.String()) = %v, %v", m, got, err)
		}
	}
	if s := TraceMode(99).String(); s != "TraceMode(99)" {
		t.Errorf("TraceMode(99).String() = %q", s)
	}
}

func TestTraceModeProperties(t *testing.T) {
	for _, tt := range []struct {
		m               TraceMode
		iket, telemetry bool
	}{
		{TraceModeOff, false, false},
		{TraceModeTelemetry, false, true},
		{TraceModeStep, false, true},
		{TraceModeHost, false, true},
		{TraceModeKernelTimestamps, false, true},
		{TraceModeIKETKernel, true, true},
		{TraceModeIKETStage, true, true},
		{TraceModeIKETWarps, true, true},
	} {
		if got := tt.m.IKET(); got != tt.iket {
			t.Errorf("%v.IKET() = %v, want %v", tt.m, got, tt.iket)
		}
		if got := tt.m.Telemetry(); got != tt.telemetry {
			t.Errorf("%v.Telemetry() = %v, want %v", tt.m, got, tt.telemetry)
		}
	}
}

func TestTraceModeFlag(t *testing.T) {
	fs := flag.NewFlagSet("x", flag.ContinueOnError)
	fs.SetOutput(new(nopWriter))
	var m TraceMode
	var s TraceSample
	fs.Var(&m, "trace-mode", "")
	fs.Var(&s, "trace-sample", "")
	if err := fs.Parse([]string{"-trace-mode=iket-kernel", "-trace-sample=every:8"}); err != nil {
		t.Fatal(err)
	}
	if m != TraceModeIKETKernel || s != (TraceSample{Kind: SampleEvery, N: 8}) {
		t.Errorf("parsed %v %v", m, s)
	}
	if err := fs.Parse([]string{"-trace-mode=bogus"}); err == nil {
		t.Error("-trace-mode=bogus: no error")
	}
	if err := fs.Parse([]string{"-trace-sample=every:0"}); err == nil {
		t.Error("-trace-sample=every:0: no error")
	}
}

type nopWriter struct{}

func (*nopWriter) Write(p []byte) (int, error) { return len(p), nil }

func TestParseTraceSample(t *testing.T) {
	for _, tt := range []struct {
		in      string
		want    TraceSample
		str     string
		wantErr bool
	}{
		{"", TraceSample{}, "all", false},
		{"all", TraceSample{}, "all", false},
		{"every:1", TraceSample{Kind: SampleEvery, N: 1}, "every:1", false},
		{"every:16", TraceSample{Kind: SampleEvery, N: 16}, "every:16", false},
		{"request", TraceSample{Kind: SampleRequest}, "request", false},
		{"tail:50ms", TraceSample{Kind: SampleTail, Threshold: 50 * time.Millisecond}, "tail:50ms", false},
		{"tail:1.5s", TraceSample{Kind: SampleTail, Threshold: 1500 * time.Millisecond}, "tail:1.5s", false},
		{"every:0", TraceSample{}, "", true},
		{"every:-2", TraceSample{}, "", true},
		{"every:x", TraceSample{}, "", true},
		{"every:", TraceSample{}, "", true},
		{"tail:", TraceSample{}, "", true},
		{"tail:0s", TraceSample{}, "", true},
		{"tail:50", TraceSample{}, "", true},
		{"tail", TraceSample{}, "", true},
		{"every", TraceSample{}, "", true},
		{"Request", TraceSample{}, "", true},
	} {
		got, err := ParseTraceSample(tt.in)
		if (err != nil) != tt.wantErr || got != tt.want {
			t.Errorf("ParseTraceSample(%q) = %+v, %v; want %+v, error %v", tt.in, got, err, tt.want, tt.wantErr)
			continue
		}
		if err == nil && got.String() != tt.str {
			t.Errorf("ParseTraceSample(%q).String() = %q, want %q", tt.in, got.String(), tt.str)
		}
	}
}

func TestTraceSampleKeep(t *testing.T) {
	for _, tt := range []struct {
		s    TraceSample
		rate int
		kept int // of 12 steps
	}{
		{TraceSample{}, 1, 12},
		{TraceSample{Kind: SampleEvery, N: 1}, 1, 12},
		{TraceSample{Kind: SampleEvery, N: 4}, 4, 3},
		{TraceSample{Kind: SampleEvery, N: 5}, 5, 3},
		{TraceSample{Kind: SampleRequest}, 0, 0},
		{TraceSample{Kind: SampleTail, Threshold: time.Millisecond}, 0, 0},
	} {
		kept := 0
		for i := range 12 {
			if tt.s.Keep(i) {
				kept++
			}
		}
		if kept != tt.kept {
			t.Errorf("%v: kept %d of 12 steps, want %d", tt.s, kept, tt.kept)
		}
		if got := tt.s.SampleRate(); got != tt.rate {
			t.Errorf("%v.SampleRate() = %d, want %d", tt.s, got, tt.rate)
		}
	}
	if !(TraceSample{Kind: SampleEvery, N: 4}).Keep(0) {
		t.Error("every:4 does not keep step 0")
	}
}
