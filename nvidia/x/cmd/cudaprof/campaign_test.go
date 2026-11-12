package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cudaevidence"
	"github.com/tmc/lib/nvidia/x/cudaprof/marker"
	"github.com/tmc/lib/nvidia/x/cudaprof/timeline"
)

// testRevision is the source revision test manifests and agents name.
const testRevision = "5c338c245aaaabbbbccccddddeeeeffff0000111"

// testHarness writes a manifest of files, each hashed now, naming
// testRevision, and returns a harness whose linker check finds nothing
// undefined and whose agents report testRevision's first nine digits.
func testHarness(t *testing.T, files ...string) harness {
	t.Helper()
	m := runManifest{Revision: testRevision, SHA256: map[string]string{}}
	for _, f := range files {
		if p, err := exec.LookPath(f); err == nil {
			f = p
		}
		f, err := filepath.EvalSymlinks(f)
		if err != nil {
			t.Fatal(err)
		}
		if m.SHA256[f], err = campaignHash(f); err != nil {
			t.Fatal(err)
		}
	}
	data, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "manifest.json")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	return harness{
		manifest:      path,
		ldd:           func(string, []string) ([]string, bool, error) { return nil, false, nil },
		agentRevision: func(string) (string, error) { return testRevision[:9], nil },
	}
}

func testCampaignOptions(t *testing.T) *campaignOptions {
	t.Helper()
	root := t.TempDir()
	stamp := filepath.Join(root, "stamp")
	if err := os.WriteFile(stamp, []byte("expected\n"), 0600); err != nil {
		t.Fatal(err)
	}
	agent, self := filepath.Join(root, "agent.so"), filepath.Join(root, "cudaprof")
	for _, f := range []string{agent, self} {
		if err := os.WriteFile(f, []byte(f), 0700); err != nil {
			t.Fatal(err)
		}
	}
	// Each launch gets what the test's deadline leaves, at most the
	// -timeout flag's hour. A fixed second errored the first profiled
	// launch of a campaign on a loaded host.
	timeout := time.Hour
	if dl, ok := testdeadline.Context(t).Deadline(); ok {
		timeout = min(timeout, time.Until(dl))
	}
	o := &campaignOptions{domain: "driver", shapeGate: "nvtx", dir: filepath.Join(root, "runs"), commands: [2][]string{{"true"}, {"true"}}, blocks: 6, timeout: timeout, marker: regexp.MustCompile("boundary"), expect: [2]int{3, 3}, skip: 0, expected: stamp, stamps: map[string]string{"source": stamp, "input": stamp},
		agent: agent, self: self, flags: []string{"--inject", agent}}
	o.harness = testHarness(t, agent, self, "true")
	o.manifest = o.harness.manifest
	o.checkCapture = func(string, string) error { return nil }
	o.run = func(ctx context.Context, job campaignJob) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := os.WriteFile(job.Stderr, nil, 0600); err != nil {
			return err
		}
		return os.WriteFile(job.Stdout, []byte("expected\n"), 0600)
	}
	o.measure = func(_ string, arm int) (campaignMeasurement, error) {
		return campaignMeasurement{WindowNanos: int64(100 + 10*arm)}, nil
	}
	o.shape = func(a, b timeline.Records) error { return nil }
	return o
}

func TestCampaignOrder(t *testing.T) {
	o := testCampaignOptions(t)
	var order []bool
	run := o.run
	o.run = func(ctx context.Context, j campaignJob) error {
		order = append(order, j.Capture != "")
		return run(ctx, j)
	}
	var out bytes.Buffer
	if err := runCampaign(o, &out, io.Discard); err != nil {
		t.Fatal(err)
	}
	want := []bool{false, true, false, true, true, false, true, false}
	for i := 0; i < 6; i++ {
		if !reflect.DeepEqual(order[i*8:(i+1)*8], want) {
			t.Fatalf("order = %v", order)
		}
	}
	var r campaignReport
	if err := json.Unmarshal(out.Bytes(), &r); err != nil {
		t.Fatal(err)
	}
	if r.Interval == nil || r.Interval.Blocks != 6 || r.Interval.Median != 10 {
		t.Fatalf("interval = %+v", r.Interval)
	}
	if r.Verdict == nil || r.Verdict.Verdict != cudaevidence.Complete || r.Effect == nil || r.Effect.Median == nil || *r.Effect.Median != 10 || r.Overhead["target"].Status != cudaevidence.StatusMeasured {
		t.Fatalf("verdict %+v, effect %+v, overhead %+v", r.Verdict, r.Effect, r.Overhead)
	}
	for _, a := range r.Verdict.Arms {
		if a.Expected != 12 || a.Got != 12 {
			t.Errorf("arm %+v, want 12 of 12", a)
		}
	}
	if r.Preflight == nil || r.Preflight.Revision != testRevision || len(r.Preflight.Files) != 4 || r.Postflight == nil || len(r.Postflight.Changed) != 0 {
		t.Fatalf("preflight %+v, postflight %+v", r.Preflight, r.Postflight)
	}
	if k := r.NativeKnobs["target"]["CUDAPROF_ARGS"]; k.Value != "0" || k.Policy != "pin" {
		t.Errorf("receipt CUDAPROF_ARGS = %+v", k)
	}
	if r.Blocks[0].DeviceWindowEffectPct == nil || *r.Blocks[0].DeviceWindowEffectPct != 10 || len(r.Blocks[0].OverheadPct) != 2 {
		t.Fatalf("qualified block effects = %+v", r.Blocks[0])
	}
	if len(r.Blocks[0].Runs) != 8 || r.EnvironmentSHA256 == "" || r.ArtifactSHA256["base_binary"] == "" {
		t.Fatalf("receipt = %+v", r)
	}
	if _, err := os.Stat(filepath.Join(o.dir, "campaign.json")); err != nil {
		t.Fatal(err)
	}
}

func TestCampaignExclusions(t *testing.T) {
	verdicts := map[string]cudaevidence.Verdict{"output": cudaevidence.Fail, "process": cudaevidence.Incomplete, "iteration": cudaevidence.Fail, "shape": cudaevidence.Fail, "stamp": cudaevidence.Fail}
	for _, reason := range []string{"output", "process", "iteration", "shape", "stamp"} {
		t.Run(reason, func(t *testing.T) {
			o := testCampaignOptions(t)
			run := o.run
			o.run = func(ctx context.Context, j campaignJob) error {
				if err := run(ctx, j); err != nil {
					return err
				}
				switch reason {
				case "output":
					return os.WriteFile(j.Stdout, []byte("wrong"), 0600)
				case "process":
					return errors.New("target crashed")
				case "stamp":
					return os.WriteFile(o.stamps["source"], []byte("changed"), 0600)
				}
				return nil
			}
			if reason == "iteration" {
				o.measure = func(string, int) (campaignMeasurement, error) {
					return campaignMeasurement{}, failedCheck("iteration gate", errors.New("3 markers, want 4"))
				}
			}
			if reason == "shape" {
				o.shape = func(timeline.Records, timeline.Records) error { return errors.New("missing shape") }
			}
			var out bytes.Buffer
			if err := runCampaign(o, &out, io.Discard); err == nil {
				t.Fatal("expected refusal")
			}
			var r campaignReport
			if err := json.Unmarshal(out.Bytes(), &r); err != nil {
				t.Fatal(err)
			}
			if r.Interval != nil || len(r.Blocks) != 6 || len(r.Blocks[0].Excluded) == 0 || r.Blocks[0].DeviceWindowEffectPct != nil || r.Blocks[0].OverheadPct != nil {
				t.Fatalf("receipt = %+v", r)
			}
			if r.Verdict == nil || r.Verdict.Verdict != verdicts[reason] {
				t.Fatalf("verdict %+v, want %s", r.Verdict, verdicts[reason])
			}
			if r.Effect == nil || r.Effect.Status != cudaevidence.StatusUnmeasured || r.Effect.Median != nil {
				t.Fatalf("effect %+v, want UNMEASURED with no number", r.Effect)
			}
		})
	}
}

func TestCampaignBootstrap(t *testing.T) {
	a := campaignBootstrap([]float64{1, 2, 9, 12})
	b := campaignBootstrap([]float64{1, 2, 9, 12})
	if a != b || a.Blocks != 4 || a.Median != 5.5 || a.Lower < 1 || a.Upper > 12 || a.Assumption == "" {
		t.Fatalf("bootstrap = %+v, %+v", a, b)
	}
}

func TestCampaignRequiredPreflight(t *testing.T) {
	for _, args := range [][]string{nil, {"-blocks=101"}, {"-timeout=2h"}, {"-domain=automatic"}, {"-stamp-file=source=x", "-stamp-file=source=y"}} {
		if _, err := parseCampaignArgs(args, &bytes.Buffer{}); err == nil {
			t.Fatalf("accepted %v", args)
		}
	}
}

func TestCampaignOrdinaryOutput(t *testing.T) {
	dir := t.TempDir()
	j := campaignJob{Command: []string{"sh", "-c", "printf expected; printf warning >&2"}, Stdout: filepath.Join(dir, "stdout"), Stderr: filepath.Join(dir, "stderr")}
	if err := runCampaignJob(context.Background(), j); err != nil {
		t.Fatal(err)
	}
	out, err := os.ReadFile(j.Stdout)
	if err != nil {
		t.Fatal(err)
	}
	stderr, err := os.ReadFile(j.Stderr)
	if err != nil {
		t.Fatal(err)
	}
	if string(out) != "expected" || string(stderr) != "warning" {
		t.Fatalf("stdout/stderr = %q/%q", out, stderr)
	}
}

func TestCampaignSteadyBoundaries(t *testing.T) {
	tests := []struct {
		name       string
		start, end int64
		wantErr    bool
	}{
		{"contained", 100, 200, false},
		{"crosses start", 90, 150, true},
		{"crosses end", 150, 210, true},
		{"spans window", 90, 210, true},
		{"touches start", 50, 100, false},
		{"touches end", 200, 250, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			records := timeline.Records{Activities: []timeline.Activity{{Journal: "generation", Start: 100, End: 200}, {Journal: "generation", Start: tt.start, End: tt.end}}}
			got, err := campaignSteadyRecords(records, 100, 200)
			if (err != nil) != tt.wantErr {
				t.Fatalf("window = %+v, %v; want error %v", got, err, tt.wantErr)
			}
			if !tt.wantErr && len(got.Activities) == 0 {
				t.Fatal("contained work omitted")
			}
		})
	}
}

func TestCampaignAPIDomain(t *testing.T) {
	o := testCampaignOptions(t)
	args := []string{"-o", filepath.Join(t.TempDir(), "run"), "-manifest", o.manifest, "-base", "true", "-target", "true", "-expected-output", o.expected, "-stamp-file", "source=" + o.expected, "-stamp-file", "input=" + o.expected, "-iteration-marker", "boundary", "-base-expect-markers", "3", "-target-expect-markers", "3", "-skip-iterations", "0", "-domain", "runtime", "--", "--inject", o.expected}
	parsed, err := parseCampaignArgs(args, &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	if parsed.domain != "runtime" {
		t.Fatalf("domain = %q", parsed.domain)
	}
	for i, arg := range args {
		if arg == "runtime" {
			args[i] = "automatic"
		}
	}
	if _, err := parseCampaignArgs(args, &bytes.Buffer{}); err == nil {
		t.Fatal("accepted invalid API domain")
	}
}

// shapeRecords is a steady window of n launches of kernel k with grid
// grid, each with its driver submission and, when annotated, inside an
// NVTX application range naming its token.
func shapeRecords(t *testing.T, n, grid int, annotated bool) timeline.Records {
	t.Helper()
	var r timeline.Records
	for i := range n {
		c := uint32(i + 1)
		at := int64(100 * i)
		r.Activities = append(r.Activities, timeline.Activity{Journal: "j", Name: "k", Start: at + 50, End: at + 60, Correlation: c, Grid: [3]int{grid, 1, 1}, Block: [3]int{32, 1, 1}})
		r.Calls = append(r.Calls, timeline.Call{Journal: "j", Process: 1, Thread: 2, Domain: "driver", Correlation: c, Start: at + 10, End: at + 20})
		if annotated {
			token, dtype, cache := i, "float32", 32
			text, err := marker.Encode(marker.Metadata{Phase: "decode", Token: &token, Operation: "attention", DType: &dtype, CacheLength: &cache})
			if err != nil {
				t.Fatal(err)
			}
			r.Ranges = append(r.Ranges, timeline.Range{Journal: "j", Process: 1, Thread: 2, Name: text, Start: at + 5, End: at + 30})
		}
	}
	return r
}

// TestCampaignShapeGate: a workload whose kernels carry no NVTX
// application metadata, like the GB10 train loop, stops after its first
// clean block as UNQUALIFIED instead of failing every block after all of
// them ran; one whose kernels carry it is gated as before, and
// -shape-gate=none measures every block and is UNQUALIFIED, never
// COMPLETE.
func TestCampaignShapeGate(t *testing.T) {
	tests := []struct {
		name      string
		gate      string
		annotated bool
		grid      [2]int // base, target
		errorRun  int    // a run, from 1, that errors; 0 for none
		blocks    int
		launches  int
		want      cudaevidence.Verdict
		measured  bool
	}{
		{"unannotated", "nvtx", false, [2]int{2, 2}, 0, 1, 8, cudaevidence.Unqualified, false},
		{"unannotated after an errored block", "nvtx", false, [2]int{2, 2}, 2, 2, 16, cudaevidence.Incomplete, false},
		{"annotated", "nvtx", true, [2]int{2, 2}, 0, 6, 48, cudaevidence.Complete, true},
		{"annotated, shapes differ", "nvtx", true, [2]int{2, 4}, 0, 6, 48, cudaevidence.Fail, false},
		{"declared off", "none", false, [2]int{2, 2}, 0, 6, 48, cudaevidence.Unqualified, true},
		{"declared off, annotated", "none", true, [2]int{2, 4}, 0, 6, 48, cudaevidence.Unqualified, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			o := testCampaignOptions(t)
			o.shapeGate = tt.gate
			o.shape = campaignShape(o.domain)
			o.measure = func(_ string, arm int) (campaignMeasurement, error) {
				return campaignMeasurement{Records: shapeRecords(t, 3, tt.grid[arm], tt.annotated), WindowNanos: int64(100 + 10*arm)}, nil
			}
			launches := 0
			run := o.run
			o.run = func(ctx context.Context, j campaignJob) error {
				launches++
				if launches == tt.errorRun {
					return errors.New("target crashed")
				}
				return run(ctx, j)
			}
			err := runCampaign(o, io.Discard, io.Discard)
			r := readCampaignReport(t, o)
			if r.Verdict == nil || r.Verdict.Verdict != tt.want {
				t.Fatalf("verdict %+v, want %s", r.Verdict, tt.want)
			}
			if (err == nil) != (tt.want == cudaevidence.Complete) {
				t.Errorf("err = %v with verdict %s", err, r.Verdict.Verdict)
			}
			if len(r.Blocks) != tt.blocks || launches != tt.launches {
				t.Errorf("%d blocks and %d launches, want %d and %d", len(r.Blocks), launches, tt.blocks, tt.launches)
			}
			if stopped := tt.blocks < 6; stopped != (r.Stopped != "") || stopped && !strings.Contains(r.Stopped, "NVTX application metadata") {
				t.Errorf("stopped %q", r.Stopped)
			}
			for _, a := range r.Verdict.Arms {
				if a.Expected != 2*tt.blocks || a.Missing != 0 {
					t.Errorf("arm %+v, want %d planned and none missing", a, 2*tt.blocks)
				}
			}
			reasons := strings.Join(r.Verdict.Reasons, "\n")
			if tt.want == cudaevidence.Unqualified && !strings.Contains(reasons, "shape gate") {
				t.Errorf("reasons %q do not name the shape gate", reasons)
			}
			if tt.want != cudaevidence.Fail && strings.Contains(reasons, "shape gate: ") {
				t.Errorf("an unevaluated gate reported as a failure: %q", reasons)
			}
			if measured := r.Effect.Status == cudaevidence.StatusMeasured; measured != tt.measured {
				t.Errorf("effect %+v, measured %v", r.Effect, tt.measured)
			}
			if r.ShapeGate != tt.gate {
				t.Errorf("receipt shape_gate %q, want %q", r.ShapeGate, tt.gate)
			}
		})
	}
}
