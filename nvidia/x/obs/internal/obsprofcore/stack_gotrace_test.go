package obsprofcore

import (
	"bytes"
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"runtime/trace"
	"strings"
	"testing"
	"time"
)

const goDebugFixture = `M=-1 P=-1 G=-1 Sync Time=90 N=1 Trace=100 Mono=110 Wall=now
M=12 P=0 G=7 StackSample Time=150
Stack=
	main.leaf @ 0x123
		/work.go:7
	main.main @ 0x100
		/main.go:2

M=-1 P=-1 G=-1 Sync Time=190 N=2 Trace=200 Mono=210 Wall=now
`

func TestGoTraceDebug(t *testing.T) {
	identity := StackRecord{Process: "p", PID: 1, Generation: 2, Session: "s"}
	const size = int64(len(goDebugFixture))
	got, err := ReadGoTraceDebug(strings.NewReader(goDebugFixture), identity, StackLimits{Bytes: size})
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Samples) != 1 || got.Samples[0].TraceTime != 150 || got.Samples[0].Time != 150 || got.Samples[0].Frames[0].Function != "main.leaf" || got.ClockStatus != "unavailable" {
		t.Fatalf("got %+v", got)
	}
	if err := QualifyGoMonotonic(got, "linux", "go1.27.1"); err != nil {
		t.Fatal(err)
	}
	if got.ClockStatus != "linux_monotonic" || got.ClockUncertaintyNs != 64 || got.Samples[0].Time != 150 {
		t.Fatal("invalid clock qualification")
	}
	for _, tc := range []struct {
		name, input string
		limits      StackLimits
	}{
		{"missing frame", strings.Replace(goDebugFixture, "\t\t/main.go:2", "", 1), StackLimits{}},
		{"bad line", strings.Replace(goDebugFixture, "work.go:7", "work.go:x", 1), StackLimits{}},
		{"bytes", goDebugFixture, StackLimits{Bytes: 20}},
		{"one byte over", goDebugFixture, StackLimits{Bytes: size - 1}},
		{"frames", goDebugFixture, StackLimits{Frames: 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := ReadGoTraceDebug(strings.NewReader(tc.input), identity, tc.limits); err == nil {
				t.Fatal("accepted malformed sample")
			}
		})
	}
	got, err = ReadGoTraceDebug(strings.NewReader(strings.Replace(goDebugFixture, "Mono=210", "Mono=211", 1)), identity, StackLimits{})
	if err != nil {
		t.Fatal(err)
	}
	if got.ClockStatus != "unavailable" || got.Samples[0].Clock != "go_trace" {
		t.Fatal("invented constant offset")
	}
}

func TestQualifyGoMonotonic(t *testing.T) {
	identity := StackRecord{Process: "ds4-min", PID: 42, Generation: 3, Session: "s1"}
	tests := []struct {
		name      string
		goos      string
		version   string
		snapshots []ClockSnapshot
		nilTrace  bool
		wantErr   string
		wantSkew  uint64
	}{
		{
			name:      "linux go1.27.4",
			goos:      "linux",
			version:   "go1.27.4",
			snapshots: []ClockSnapshot{{Trace: 1000, Monotonic: 1012}, {Trace: 2000, Monotonic: 1995}},
			wantSkew:  12,
		},
		{
			name:      "linux go1.27.1",
			goos:      "linux",
			version:   "go1.27.1",
			snapshots: []ClockSnapshot{{Trace: 100, Monotonic: 110}},
			wantSkew:  10,
		},
		{
			name:      "linux go1.27.0",
			goos:      "linux",
			version:   "go1.27.0",
			snapshots: []ClockSnapshot{{Trace: 500, Monotonic: 500}},
			wantSkew:  0,
		},
		{
			name:      "linux go1.27",
			goos:      "linux",
			version:   "go1.27",
			snapshots: []ClockSnapshot{{Trace: 500, Monotonic: 505}},
			wantSkew:  5,
		},
		{
			name:      "darwin go1.27.4 rejected",
			goos:      "darwin",
			version:   "go1.27.4",
			snapshots: []ClockSnapshot{{Trace: 100, Monotonic: 110}},
			wantErr:   "unsupported Go trace producer clock",
		},
		{
			name:      "darwin go1.27.2 rejected",
			goos:      "darwin",
			version:   "go1.27.2",
			snapshots: []ClockSnapshot{{Trace: 100, Monotonic: 110}},
			wantErr:   "unsupported Go trace producer clock",
		},
		{
			name:      "windows go1.27.4 rejected",
			goos:      "windows",
			version:   "go1.27.4",
			snapshots: []ClockSnapshot{{Trace: 100, Monotonic: 110}},
			wantErr:   "unsupported Go trace producer clock",
		},
		{
			name:      "linux go1.26.4 rejected",
			goos:      "linux",
			version:   "go1.26.4",
			snapshots: []ClockSnapshot{{Trace: 100, Monotonic: 110}},
			wantErr:   "unsupported Go trace producer clock",
		},
		{
			name:      "linux go1.28.0 rejected",
			goos:      "linux",
			version:   "go1.28.0",
			snapshots: []ClockSnapshot{{Trace: 100, Monotonic: 110}},
			wantErr:   "unsupported Go trace producer clock",
		},
		{
			name:      "linux prerelease rejected",
			goos:      "linux",
			version:   "go1.27rc1",
			snapshots: []ClockSnapshot{{Trace: 100, Monotonic: 110}},
			wantErr:   "unsupported Go trace producer clock",
		},
		{
			name:      "missing clock snapshots rejected",
			goos:      "linux",
			version:   "go1.27.4",
			snapshots: nil,
			wantErr:   "go trace clock snapshot unavailable",
		},
		{
			name:      "zero trace timestamp rejected",
			goos:      "linux",
			version:   "go1.27.4",
			snapshots: []ClockSnapshot{{Trace: 0, Monotonic: 110}},
			wantErr:   "invalid Go trace clock snapshot",
		},
		{
			name:      "zero monotonic timestamp rejected",
			goos:      "linux",
			version:   "go1.27.4",
			snapshots: []ClockSnapshot{{Trace: 100, Monotonic: 0}},
			wantErr:   "invalid Go trace clock snapshot",
		},
		{
			name:     "nil trace rejected",
			goos:     "linux",
			version:  "go1.27.4",
			nilTrace: true,
			wantErr:  "go trace is nil",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if tc.nilTrace {
				err := QualifyGoMonotonic(nil, tc.goos, tc.version)
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("QualifyGoMonotonic(nil) = %v, want %q", err, tc.wantErr)
				}
				return
			}
			got, err := ReadGoTraceDebug(strings.NewReader(goDebugFixture), identity, StackLimits{})
			if err != nil {
				t.Fatal(err)
			}
			got.ClockSnapshots = tc.snapshots
			err = QualifyGoMonotonic(got, tc.goos, tc.version)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("QualifyGoMonotonic = %v, want %q", err, tc.wantErr)
				}
				if got.ClockStatus != "unavailable" || got.Samples[0].Clock != "go_trace" {
					t.Errorf("unqualified trace mutated: status=%q sample.clock=%q", got.ClockStatus, got.Samples[0].Clock)
				}
				return
			}
			if err != nil {
				t.Fatalf("QualifyGoMonotonic unexpected err: %v", err)
			}
			if got.ClockStatus != "linux_monotonic" || got.ClockUncertaintyNs != 64 || got.SnapshotReadSkewNs != tc.wantSkew {
				t.Errorf("got status=%q unc=%d skew=%d, want linux_monotonic/64/%d", got.ClockStatus, got.ClockUncertaintyNs, got.SnapshotReadSkewNs, tc.wantSkew)
			}
			if got.Samples[0].Clock != "monotonic" || got.Samples[0].Status != "native_clock_verification_required" {
				t.Errorf("sample clock=%q status=%q", got.Samples[0].Clock, got.Samples[0].Status)
			}
		})
	}
}

func TestReadGoTraceDebugSpans(t *testing.T) {
	identity := StackRecord{Process: "ds4-min", PID: 10, Generation: 1, Session: "sess"}
	tests := []struct {
		name        string
		input       string
		wantRegions []GoTraceSpan
		wantTasks   []GoTraceSpan
		wantGC      []GoTraceSpan
		wantStalls  []GoTraceSpan
	}{
		{
			name: "regions and GC ranges",
			input: strings.Join([]string{
				`M=-1 P=-1 G=-1 Sync Time=100 N=1 Trace=100 Mono=105 Wall=now`,
				`M=1 P=0 G=7 RangeBegin Time=1000 Name="stop-the-world (GC sweep termination)" Scope=Goroutine(7)`,
				`M=1 P=0 G=7 RangeEnd Time=1500 Name="stop-the-world (GC sweep termination)" Scope=Goroutine(7) Attributes=[]`,
				`M=1 P=0 G=7 RangeBegin Time=2000 Name="GC concurrent mark phase" Scope=None`,
				`M=2 P=1 G=8 RangeEnd Time=5000 Name="GC concurrent mark phase" Scope=None Attributes=[]`,
				`M=1 P=0 G=7 RegionBegin Time=2100 Task=3 Type="dspark:jit"`,
				`M=1 P=0 G=7 RegionEnd Time=4100 Task=3 Type="dspark:jit"`,
				`M=1 P=0 G=9 RangeBegin Time=3000 Name="custom:range" Scope=Goroutine(9)`,
				`M=1 P=0 G=9 RangeEnd Time=3600 Name="custom:range" Scope=Goroutine(9) Attributes=[]`,
				// Unmatched begin should not emit a span.
				`M=1 P=0 G=9 RegionBegin Time=9000 Task=0 Type="unclosed"`,
			}, "\n") + "\n",
			wantGC: []GoTraceSpan{
				{Kind: "gc", Name: "stop-the-world (GC sweep termination)", Start: 1000, End: 1500, Goroutine: 7, Scope: "Goroutine(7)"},
				{Kind: "gc", Name: "GC concurrent mark phase", Start: 2000, End: 5000, Goroutine: 7, Scope: "None"},
			},
			wantRegions: []GoTraceSpan{
				{Kind: "region", Name: "dspark:jit", Start: 2100, End: 4100, Goroutine: 7, TaskID: 3},
				{Kind: "region", Name: "custom:range", Start: 3000, End: 3600, Goroutine: 9, Scope: "Goroutine(9)"},
			},
		},
		{
			name: "tasks with background and nested parent",
			input: strings.Join([]string{
				`M=-1 P=-1 G=-1 Sync Time=100 N=1 Trace=100 Mono=105 Wall=now`,
				`M=1 P=0 G=1 TaskBegin Time=1000 ID=1 Parent=18446744073709551615 Type="decode-step"`,
				`M=1 P=0 G=1 TaskBegin Time=1200 ID=2 Parent=1 Type="draft \"inner\""`,
				`M=1 P=0 G=1 TaskEnd Time=1800 ID=2 Parent=1 Type="draft \"inner\""`,
				`M=2 P=1 G=1 TaskEnd Time=2500 ID=1 Parent=18446744073709551615 Type="decode-step"`,
				`M=2 P=1 G=1 TaskBegin Time=3000 ID=3 Parent=18446744073709551615 Type="unclosed-task"`,
			}, "\n") + "\n",
			wantTasks: []GoTraceSpan{
				{Kind: "task", Name: `draft "inner"`, Start: 1200, End: 1800, Goroutine: 1, TaskID: 2, ParentID: 1},
				{Kind: "task", Name: "decode-step", Start: 1000, End: 2500, Goroutine: 1, TaskID: 1, ParentID: 0},
			},
		},
		{
			name: "goroutine stalls >= 1ms threshold and filtering",
			input: strings.Join([]string{
				`M=-1 P=-1 G=-1 Sync Time=100 N=1 Trace=100 Mono=105 Wall=now`,
				// Proc transitions must be ignored.
				`M=1 P=-1 G=-1 StateTransition Time=1000 ProcID=0 Running->Idle Reason=""`,
				`M=1 P=-1 G=-1 StateTransition Time=9000000 ProcID=0 Idle->Running Reason=""`,
				// Sub-1ms wait (999,999 ns) must be filtered out.
				`M=1 P=0 G=10 StateTransition Time=1000000 GoID=10 Running->Waiting Reason="chan receive"`,
				`M=1 P=0 G=10 StateTransition Time=1999999 GoID=10 Waiting->Runnable Reason=""`,
				// Exact 1ms wait (1,000,000 ns) must be retained.
				`M=1 P=0 G=11 StateTransition Time=2000000 GoID=11 Running->Waiting Reason="sync.Mutex.Lock"`,
				`Stack=`,
				`	sync.(*Mutex).Lock @ 0x10`,
				`		/usr/local/go/src/sync/mutex.go:90`,
				`M=1 P=0 G=-1 StateTransition Time=3000000 GoID=11 Waiting->Runnable Reason=""`,
				// 2.5ms Syscall with empty reason must be retained with Name="Syscall".
				`M=2 P=1 G=12 StateTransition Time=4000000 GoID=12 Running->Syscall Reason=""`,
				`M=2 P=1 G=12 StateTransition Time=6500000 GoID=12 Syscall->Running Reason=""`,
				// Older Resource=Goroutine(13) field ordering must also parse.
				`M=3 P=2 G=13 StateTransition Time=7000000 Resource=Goroutine(13) Reason="GC assist wait" GoID=13 Running->Waiting`,
				`M=3 P=2 G=-1 StateTransition Time=8500000 Resource=Goroutine(13) Reason="" GoID=13 Waiting->Runnable`,
				// Unclosed wait must not be emitted.
				`M=3 P=2 G=14 StateTransition Time=9000000 GoID=14 Running->Waiting Reason="sleep"`,
			}, "\n") + "\n",
			wantStalls: []GoTraceSpan{
				{Kind: "stall", Name: "sync.Mutex.Lock", Start: 2000000, End: 3000000, Goroutine: 11, State: "Waiting", Reason: "sync.Mutex.Lock"},
				{Kind: "stall", Name: "Syscall", Start: 4000000, End: 6500000, Goroutine: 12, State: "Syscall", Reason: ""},
				{Kind: "stall", Name: "GC assist wait", Start: 7000000, End: 8500000, Goroutine: 13, State: "Waiting", Reason: "GC assist wait"},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ReadGoTraceDebug(strings.NewReader(tc.input), identity, StackLimits{})
			if err != nil {
				t.Fatalf("ReadGoTraceDebug: %v", err)
			}
			if !reflect.DeepEqual(got.Regions, tc.wantRegions) {
				t.Errorf("Regions:\n got  %+v\n want %+v", got.Regions, tc.wantRegions)
			}
			if !reflect.DeepEqual(got.Tasks, tc.wantTasks) {
				t.Errorf("Tasks:\n got  %+v\n want %+v", got.Tasks, tc.wantTasks)
			}
			if !reflect.DeepEqual(got.GCPauses, tc.wantGC) {
				t.Errorf("GCPauses:\n got  %+v\n want %+v", got.GCPauses, tc.wantGC)
			}
			if !reflect.DeepEqual(got.GoroutineStalls, tc.wantStalls) {
				t.Errorf("GoroutineStalls:\n got  %+v\n want %+v", got.GoroutineStalls, tc.wantStalls)
			}
		})
	}
}

// TestGoTraceDecoderGo127Live verifies end-to-end decoding of a real runtime
// trace with the local Go 1.27 cmd/trace binary and an asserted linux/arm64
// go1.27.4 producer, including span extraction and QualifyGoMonotonic.
func TestGoTraceDecoderGo127Live(t *testing.T) {
	if !isSupportedGo127Version(runtime.Version()) {
		t.Skipf("requires go1.27.x toolchain, have %s", runtime.Version())
	}
	// Trace a fresh process with one P and synchronous sweeping. While
	// waiting for a concurrent sweeper, runtime.GC can call Gosched in a
	// loop. Each yield expands to a stack in cmd/trace -d=parsed and can
	// exhaust the decoder's stdout budget on a busy host.
	const toolEnv = "CUDAPROF_TEST_GO_TRACE_TOOL"
	tool := os.Getenv(toolEnv)
	if tool == "" {
		tool = filepath.Join(t.TempDir(), "trace")
		if out, err := exec.CommandContext(t.Context(), "go", "build", "-o", tool, "cmd/trace").CombinedOutput(); err != nil {
			t.Skipf("build cmd/trace: %v: %s", err, out)
		}
		cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^"+t.Name()+"$", "-test.v")
		cmd.Env = append(os.Environ(), toolEnv+"="+tool, "GOMAXPROCS=1", "GODEBUG=gcstoptheworld=2")
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("live trace: %v\n%s", err, out)
		}
		t.Logf("%s", out)
		return
	}

	var buf bytes.Buffer
	if err := trace.Start(&buf); err != nil {
		t.Fatal(err)
	}
	ctx, task := trace.NewTask(context.Background(), "live-decode-task")
	trace.WithRegion(ctx, "live-region", func() {
		time.Sleep(3 * time.Millisecond)
		runtime.GC()
	})
	task.End()
	trace.Stop()

	scratch := t.TempDir()
	if err := os.Chmod(scratch, 0o700); err != nil {
		t.Fatal(err)
	}
	dec := &GoTraceDecoder{Tool: tool, Scratch: scratch}
	producer := GoProducer{GoVersion: "go1.27.4", GOOS: "linux", GOARCH: "arm64"}
	t.Logf("live trace: %d bytes, GOMAXPROCS=%d, %d goroutines", buf.Len(), runtime.GOMAXPROCS(0), runtime.NumGoroutine())
	got, err := dec.Analyze(t.Context(), buf.Bytes(), producer, StackRecord{Process: "ds4-min", PID: 99, Generation: 1, Session: "s"}, StackLimits{})
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	if got.Decoder == nil || got.Decoder.Header != 26 || got.Decoder.Producer != producer {
		t.Fatalf("unexpected decoder receipt: %+v", got.Decoder)
	}
	t.Logf("decoder stdout: %d bytes", got.Decoder.OutputBytes)
	if got.ClockStatus != "unavailable" {
		t.Fatalf("clock status before qualification = %q, want unavailable", got.ClockStatus)
	}
	if err := QualifyGoMonotonic(got, "linux", "go1.27.4"); err != nil {
		t.Fatalf("QualifyGoMonotonic(linux, go1.27.4): %v", err)
	}
	if got.ClockStatus != "linux_monotonic" {
		t.Fatalf("clock status after qualification = %q, want linux_monotonic", got.ClockStatus)
	}
	var foundTask, foundRegion, foundGC, foundStall bool
	for _, s := range got.Tasks {
		if s.Name == "live-decode-task" && s.End > s.Start {
			foundTask = true
		}
	}
	for _, s := range got.Regions {
		if s.Name == "live-region" && s.End > s.Start {
			foundRegion = true
		}
	}
	for _, s := range got.GCPauses {
		if s.End >= s.Start {
			foundGC = true
		}
	}
	for _, s := range got.GoroutineStalls {
		if s.End-s.Start >= MinGoGoroutineStallNs {
			foundStall = true
		}
	}
	if !foundTask || !foundRegion || !foundGC || !foundStall {
		t.Errorf("missing expected spans: task=%v region=%v gc=%v stall=%v (tasks=%d regions=%d gc=%d stalls=%d)",
			foundTask, foundRegion, foundGC, foundStall, len(got.Tasks), len(got.Regions), len(got.GCPauses), len(got.GoroutineStalls))
	}
}
