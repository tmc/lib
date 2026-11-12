package main

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaevidence"
)

// TestCaptureAPICallbacksEndToEnd runs the stub agent's api-callbacks
// scenario under capture --api-callbacks all: cudaGetDevice (601) has an
// activity API record, cuCtxGetCurrent (602) has none, cuLaunchKernel (603)
// has one, and the agent's own cuStreamIsCapturing (9001) has one too. With
// every API record kept, 601 and 603 join, 602 is the cbid the activity API
// did not report, and 9001 is the agent's on both sides. With the default,
// referenced, cudaGetDevice's activity record is only counted, so it joins
// nothing but is not callback-only either. The capture is diagnostic.
func TestCaptureAPICallbacksEndToEnd(t *testing.T) {
	target := stubAgentTarget(t)
	tests := []struct {
		apiRecords string
		joined     uint64
		agentAct   uint64
		cbids      []captureAPICallbackCBID
	}{
		{"all", 2, 1, []captureAPICallbackCBID{
			{Domain: "driver", CBID: 304, Name: "cuCtxGetCurrent", Callbacks: 1},
			{Domain: "driver", CBID: 307, Name: "cudaprof_control_api", Callbacks: 1, Joined: 1, Records: 1},
			{Domain: "runtime", CBID: 17, Name: "cudaGetDevice_v3020", Callbacks: 1, Joined: 1, Records: 1},
		}},
		{"", 1, 0, []captureAPICallbackCBID{
			{Domain: "driver", CBID: 304, Name: "cuCtxGetCurrent", Callbacks: 1},
			{Domain: "driver", CBID: 307, Name: "cudaprof_control_api", Callbacks: 1, Joined: 1, Records: 1},
			{Domain: "runtime", CBID: 17, Name: "cudaGetDevice_v3020", Callbacks: 1, Counted: 1},
		}},
	}
	for _, tt := range tests {
		t.Run("api-records="+tt.apiRecords, func(t *testing.T) {
			result, err := runCapture(t.Context(), captureOptions{
				command:      []string{target, "api-callbacks"},
				Env:          []string{"PATH=" + os.Getenv("PATH")},
				NoInject:     true,
				Args:         true,
				APIRecords:   tt.apiRecords,
				APICallbacks: "all",
				Stdout:       io.Discard,
				DrainTimeout: time.Second,
			})
			if err != nil {
				t.Fatal(err)
			}
			j := result.APICallbacks
			if j == nil {
				t.Fatalf("capture with --api-callbacks all reports no api_callbacks (capture error %q)", result.CaptureError)
			}
			if j.App != 3 || j.Agent != 1 || j.Joined != tt.joined || j.AgentActivity != tt.agentAct || j.Dropped != 0 || j.Incomplete {
				t.Errorf("api_callbacks %+v, want 3 app, 1 agent, %d joined, %d agent activity, nothing lost", j, tt.joined, tt.agentAct)
			}
			if !reflect.DeepEqual(j.CBIDs, tt.cbids) {
				t.Errorf("cbids\n%+v\nwant\n%+v", j.CBIDs, tt.cbids)
			}
			if want := []string{"driver cuCtxGetCurrent (304)"}; !slices.Equal(j.CallbackOnly, want) || len(j.ActivityShort) != 0 {
				t.Errorf("callback_only %q, activity_short %q; want %q and none", j.CallbackOnly, j.ActivityShort, want)
			}
			wantTotals := captureAPICallbackTotals{Mode: "all", App: captureDomainPair{Runtime: 1, Driver: 2}, Agent: captureDomainPair{Driver: 1}}
			if j.Producer == nil || *j.Producer != wantTotals {
				t.Errorf("producer %+v, want %+v", j.Producer, wantTotals)
			}
			if !result.Diagnostic || len(result.DiagnosticKnobs) != 1 || !strings.HasPrefix(result.DiagnosticKnobs[0], "CUDAPROF_API_CALLBACKS ") {
				t.Errorf("diagnostic %v %q, want the capture labelled by CUDAPROF_API_CALLBACKS", result.Diagnostic, result.DiagnosticKnobs)
			}
			if len(result.NativeKnobMismatch) != 0 {
				t.Errorf("native_knob_mismatch %q", result.NativeKnobMismatch)
			}
			if note := projectionNotes(result); !strings.Contains(note, "diagnostic configuration (CUDAPROF_API_CALLBACKS=all)") {
				t.Errorf("headline notes do not say the capture is diagnostic:\n%s", note)
			}
		})
	}
}

// TestCaptureAPICallbacksOffEndToEnd: without the flag the capture
// exports off, the agent records nothing, and nothing is diagnostic.
func TestCaptureAPICallbacksOffEndToEnd(t *testing.T) {
	result, err := runCapture(t.Context(), captureOptions{
		command:      []string{stubAgentTarget(t), "api-callbacks"},
		Env:          []string{"PATH=" + os.Getenv("PATH")},
		NoInject:     true,
		Args:         true,
		Stdout:       io.Discard,
		DrainTimeout: time.Second,
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.APICallbacks != nil || result.Diagnostic || len(result.DiagnosticKnobs) != 0 {
		t.Errorf("api_callbacks %+v, diagnostic %v %q; want none", result.APICallbacks, result.Diagnostic, result.DiagnosticKnobs)
	}
	if k := result.NativeKnobs["CUDAPROF_API_CALLBACKS"]; k.Value != "off" || k.Source != "launcher" || k.Policy != "pin" {
		t.Errorf("receipt %+v, want off pinned by the launcher", k)
	}
}

// TestCaptureAPICallbacksBehindTheLauncher: a command that sets
// CUDAPROF_API_CALLBACKS=all through env after capture exported off gets
// the diagnostic, and the capture says both that the agent took a switch
// it was not given and that it is diagnostic.
func TestCaptureAPICallbacksBehindTheLauncher(t *testing.T) {
	result, err := runCapture(t.Context(), captureOptions{
		command:      []string{"/usr/bin/env", "CUDAPROF_API_CALLBACKS=all", stubAgentTarget(t), "api-callbacks"},
		Env:          []string{"PATH=" + os.Getenv("PATH")},
		NoInject:     true,
		Stdout:       io.Discard,
		DrainTimeout: time.Second,
	})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{`CUDAPROF_API_CALLBACKS: exported "off", agent reports api_callback_mode "all"`}
	if !slices.Equal(result.NativeKnobMismatch, want) {
		t.Errorf("native_knob_mismatch %q, want %q", result.NativeKnobMismatch, want)
	}
	if !result.Diagnostic {
		t.Errorf("capture whose agent recorded every API call is not labelled diagnostic")
	}
}

// TestJoinAPICallbacksAccounting: the join counts records the ring dropped
// and says when the journal holds another number than the agent's count
// leaves, and a merge across processes sums every count.
func TestJoinAPICallbacksAccounting(t *testing.T) {
	recs := apiCallbackRecords{
		{Kind: "api_callback", Domain: "runtime", CBID: 17, Name: "cudaGetDevice", Correlation: 1},
		{Kind: "api_callback", Domain: "runtime", CBID: 17, Name: "cudaGetDevice", Correlation: 2},
	}
	totals := &captureAPICallbackTotals{Mode: "all", App: captureDomainPair{Runtime: 5}}
	apis := []captureAPI{{Domain: "runtime", CallbackID: 17, Correlation: 1}}
	tests := []struct {
		name       string
		dropped    uint64
		incomplete bool
	}{
		{"every record accounted for", 3, false},
		{"a record missing", 2, true},
		{"more dropped than recorded", 6, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			j := joinAPICallbacks(recs, apis, nil, totals, tt.dropped)
			if j.App != 2 || j.Joined != 1 || j.Dropped != tt.dropped || j.Incomplete != tt.incomplete {
				t.Errorf("join %+v, want 2 app, 1 joined, %d dropped, incomplete %v", j, tt.dropped, tt.incomplete)
			}
			if want := []string{"runtime cudaGetDevice (17)"}; !slices.Equal(j.ActivityShort, want) || len(j.CallbackOnly) != 0 {
				t.Errorf("activity_short %q callback_only %q, want %q", j.ActivityShort, j.CallbackOnly, want)
			}
		})
	}
	var m captureAPICallbacks
	a := joinAPICallbacks(recs, apis, nil, totals, 3)
	m.add(&a)
	m.add(&a)
	if m.App != 4 || m.Joined != 2 || m.Dropped != 6 || m.Producer.App.Runtime != 10 || len(m.CBIDs) != 1 || m.CBIDs[0].Callbacks != 4 || m.CBIDs[0].Records != 2 {
		t.Errorf("merged %+v (producer %+v), want every count doubled", m, m.Producer)
	}
}

// TestCampaignDiagnosticArm: -target-capture-flags "--api-callbacks all"
// makes the target arm diagnostic. Every run passes and both overheads are
// measured and reported, and the verdict is UNQUALIFIED, naming the arm and
// the switch both as exported and as the agent reports it; the base arm is
// not diagnostic.
func TestCampaignDiagnosticArm(t *testing.T) {
	o, _ := stubCampaign(t, nil, nil)
	o.blocks = 6
	o.armFlags[1] = []string{"--api-callbacks", "all"}
	var stderr strings.Builder
	if err := runCampaign(o, &strings.Builder{}, &stderr); err == nil {
		t.Fatalf("campaign with a diagnostic arm returned success\n%s", stderr.String())
	}
	r := readCampaignReport(t, o)
	if r.Verdict == nil || r.Verdict.Verdict != cudaevidence.Unqualified {
		// The campaign's own account says which run errored and on what.
		t.Fatalf("verdict %+v, want UNQUALIFIED\ncampaign stderr:\n%s", r.Verdict, stderr.String())
	}
	for _, a := range r.Verdict.Arms {
		if a.Got != a.Expected {
			t.Errorf("arm %+v, want every run passed", a)
		}
	}
	if !slices.ContainsFunc(r.Verdict.Reasons, func(s string) bool {
		return strings.HasPrefix(s, "diagnostic configuration (target: CUDAPROF_API_CALLBACKS=all (exported), CUDAPROF_API_CALLBACKS (agent reports")
	}) {
		t.Errorf("reasons %q, want one naming the target's diagnostic switch", r.Verdict.Reasons)
	}
	if !r.Diagnostic || len(r.DiagnosticArms) != 1 || len(r.DiagnosticArms["target"]) != 2 {
		t.Errorf("diagnostic %v arms %q, want the target alone, exported and reported", r.Diagnostic, r.DiagnosticArms)
	}
	for _, arm := range []string{"base", "target"} {
		if s := r.Overhead[arm]; s.Status != cudaevidence.StatusMeasured || s.Median == nil {
			t.Errorf("%s overhead %+v, want it measured and reported", arm, s)
		}
	}
	for _, b := range r.Blocks {
		for _, run := range b.Runs {
			if run.Profiled && (len(run.Diagnostic) > 0) != (run.Arm[0] == 'G') {
				t.Errorf("block %d %s: diagnostic %q", b.Number, run.Arm, run.Diagnostic)
			}
		}
	}
}

// TestDiagnosticArmsNeverComplete: a diagnostic arm leaves every other
// verdict as it is and turns COMPLETE into UNQUALIFIED.
func TestDiagnosticArmsNeverComplete(t *testing.T) {
	d := diagnosticArms{}
	if j := d.unqualify(cudaevidence.Judgment{Verdict: cudaevidence.Complete}); j.Verdict != cudaevidence.Complete || len(j.Reasons) != 0 {
		t.Errorf("no diagnostic arm: %+v, want COMPLETE unchanged", j)
	}
	d.add("target", []string{"CUDAPROF_API_CALLBACKS=all (exported)"})
	d.add("target", []string{"CUDAPROF_API_CALLBACKS=all (exported)"})
	for v, want := range map[cudaevidence.Verdict]cudaevidence.Verdict{
		cudaevidence.Complete:    cudaevidence.Unqualified,
		cudaevidence.Unqualified: cudaevidence.Unqualified,
		cudaevidence.Incomplete:  cudaevidence.Incomplete,
		cudaevidence.Fail:        cudaevidence.Fail,
	} {
		j := d.unqualify(cudaevidence.Judgment{Verdict: v})
		if j.Verdict != want || !slices.Equal(j.Reasons, []string{"diagnostic configuration (target: CUDAPROF_API_CALLBACKS=all (exported)); its numbers are reported, not qualified"}) {
			t.Errorf("%s: %+v, want %s", v, j, want)
		}
	}
}

// TestAPICallbacksFlags: capture --api-callbacks and record and stream
// -api-callbacks export all when given it and off otherwise, over an
// inherited value either way.
func TestAPICallbacksFlags(t *testing.T) {
	inherited := []string{"CUDAPROF_API_CALLBACKS=all"}
	endpoint := map[string][]string{"record": {"-dir", "/out"}, "stream": {"-socket", "/s"}}
	for _, mode := range []string{"all", "off", ""} {
		want, flag := mode, []string{"--api-callbacks", mode}
		if mode == "" {
			want, flag = "off", nil
		}
		o, err := parseCaptureArgs(slices.Concat(flag, []string{"-o", "x", "--", "target"}))
		if err != nil {
			t.Fatal(err)
		}
		o.Env = inherited
		if got := lookupEnv(captureEnvironment(o, "session", "dir"), "CUDAPROF_API_CALLBACKS"); got != want {
			t.Errorf("capture %q: CUDAPROF_API_CALLBACKS=%q, want %q", mode, got, want)
		}
		for kind, ep := range endpoint {
			r, err := parseRawArgs(kind, slices.Concat(ep, flag, []string{"--inject", "/agent", "--", "target"}))
			if err != nil {
				t.Fatalf("%s %q: %v", kind, mode, err)
			}
			l, err := r.launch(inherited, "/out", "/agent")
			if err != nil {
				t.Fatalf("%s %q: %v", kind, mode, err)
			}
			if got := lookupEnv(l.env, "CUDAPROF_API_CALLBACKS"); got != want || l.knobs["CUDAPROF_API_CALLBACKS"].Value != want {
				t.Errorf("%s %q: CUDAPROF_API_CALLBACKS=%q, receipt %+v; want %q", kind, mode, got, l.knobs["CUDAPROF_API_CALLBACKS"], want)
			}
		}
	}
	if _, err := parseCaptureArgs([]string{"--api-callbacks", "on", "-o", "x", "--", "target"}); err == nil {
		t.Error("capture accepted --api-callbacks on")
	}
}

// TestRunABDiagnosticArm: an A/B whose target is captured with
// --api-callbacks all still measures every arm and reports its deltas, and
// its verdict is UNQUALIFIED, naming the target alone.
func TestRunABDiagnosticArm(t *testing.T) {
	dir := t.TempDir()
	var seen []string
	opts := testABOptions(t, "-o", dir, "-base", "spin 1000 2522 50", "-target", "spin 1000 2522 50", "-control", "-target-capture-flags", "--api-callbacks all")
	opts.capture = fakeABCapture(t, &seen)
	if err := runAB(opts, &strings.Builder{}, &strings.Builder{}); err == nil || !strings.Contains(err.Error(), "VERDICT UNQUALIFIED") {
		t.Fatalf("runAB = %v, want VERDICT UNQUALIFIED", err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "ab.json"))
	if err != nil {
		t.Fatal(err)
	}
	var rep abReport
	if err := json.Unmarshal(data, &rep); err != nil {
		t.Fatal(err)
	}
	if rep.Verdict == nil || rep.Verdict.Verdict != cudaevidence.Unqualified {
		t.Fatalf("verdict %+v, want UNQUALIFIED", rep.Verdict)
	}
	if want := []string{"CUDAPROF_API_CALLBACKS=all (exported)"}; !rep.Diagnostic || len(rep.DiagnosticArms) != 1 || !slices.Equal(rep.DiagnosticArms["target"], want) {
		t.Errorf("diagnostic %v arms %q, want the target alone with %q", rep.Diagnostic, rep.DiagnosticArms, want)
	}
	if rep.Target == nil || rep.Control == nil {
		t.Errorf("target %v control %v, want both deltas reported", rep.Target, rep.Control)
	}
}
