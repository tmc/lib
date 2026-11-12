package kernelrank_test

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// corpusSHA256 pins testdata/l4-planted.jsonl. Every tally in this
// package was counted on that file.
const corpusSHA256 = "15afb330ad741834e77f59f17f2951c0ee4dc433444ef16d2e1589beb5b4e118"

func TestCorpus(t *testing.T) {
	ds := readCorpus(t)
	var candidates, samples, fit, held int
	experiments := make(map[string]bool)
	for _, d := range ds {
		experiments[d.Experiment] = true
		for _, c := range d.Candidates {
			candidates++
			samples += len(c.Samples)
			if c.Split == kernelrank.Fit {
				fit++
			} else {
				held++
			}
		}
		if d.Floor() <= 0 {
			t.Errorf("%s: no noise floor: nothing was repeated", d.ID)
		}
		if d.Device.Product != l4 {
			t.Errorf("%s: device %q", d.ID, d.Device.Product)
		}
	}
	got := []int{len(ds), len(experiments), candidates, fit, held, samples}
	want := []int{12, 11, 62, 36, 26, 186}
	t.Logf("decisions %d, experiments %d, candidates %d (fit %d, held out %d), samples %d", len(ds), len(experiments), candidates, fit, held, samples)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("corpus shape %v, want %v", got, want)
		}
	}
	// The corpus must hold both outcomes and some ties, or a ranker that
	// always says one thing scores well.
	orders := make(map[kernelrank.Order]int)
	for _, d := range ds {
		for i, a := range d.Candidates {
			for _, b := range d.Candidates[i+1:] {
				o, _ := d.Truth(a, b)
				orders[o]++
			}
		}
	}
	t.Logf("measured pairs: first faster %d, second faster %d, tie %d, unresolved %d",
		orders[kernelrank.FirstFaster], orders[kernelrank.SecondFaster], orders[kernelrank.Tie], orders[kernelrank.Unresolved])
	if orders[kernelrank.FirstFaster] == 0 || orders[kernelrank.SecondFaster] == 0 || orders[kernelrank.Tie] == 0 || orders[kernelrank.Unresolved] != 0 {
		t.Errorf("measured orders %v: want both orders and ties, nothing unresolved", orders)
	}
	b, err := os.ReadFile("testdata/l4-planted.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprintf("%x", sha256.Sum256(b)); got != corpusSHA256 {
		t.Errorf("corpus digest %s, want %s: regenerate with cmd/kernelrankcorpus and re-pin every tally", got, corpusSHA256)
	}
	for _, o := range kernelrank.Owed {
		if experiments[o.Experiment] {
			t.Errorf("experiment %s has records and is still listed as owed", o.Experiment)
		}
		t.Logf("owed: %s (0 records)", o.Experiment)
	}
}

// TestCorpusSource ties every sample to the retained advisecheck corpus in
// this repository: the capture digest must be the manifest's, and where the
// committed advise report states a kernel's device time, the sample must
// equal it.
func TestCorpusSource(t *testing.T) {
	dir := filepath.Join("..", "..", "cudaprof", "advise", "advisecheck", "testdata", "g2_l4")
	var manifest struct {
		Cases []struct {
			ID     string `json:"id"`
			SHA    string `json:"capture_sha256"`
			Report string `json:"report"`
		} `json:"cases"`
	}
	readJSON(t, filepath.Join(dir, "manifest.json"), &manifest)
	sha, report := make(map[string]string), make(map[string]string)
	for _, c := range manifest.Cases {
		sha[c.ID], report[c.ID] = c.SHA, c.Report
	}
	var digests, times int
	for _, d := range readCorpus(t) {
		for _, c := range d.Candidates {
			for _, s := range c.Samples {
				if sha[s.Capture] == "" || sha[s.Capture] != s.CaptureSHA256 {
					t.Errorf("%s/%s: capture %s digest %s is not the manifest's %q", d.ID, c.Name, s.Capture, s.CaptureSHA256, sha[s.Capture])
					continue
				}
				digests++
				if d.Boundary.Kind != kernelrank.KernelSum || len(c.Launches) != 1 {
					continue
				}
				var rep struct {
					Items []struct {
						Rule     string `json:"rule"`
						Location struct {
							Kernel string `json:"kernel"`
						} `json:"location"`
						Ns int64 `json:"device_time_nanos"`
					} `json:"items"`
				}
				readJSON(t, filepath.Join(dir, report[s.Capture]), &rep)
				for _, it := range rep.Items {
					if it.Rule != "family-dominance" || it.Location.Kernel != c.Launches[0].Kernel {
						continue
					}
					times++
					if it.Ns != s.Ns {
						t.Errorf("%s/%s: capture %s: sample %d ns, committed report says %d", d.ID, c.Name, s.Capture, s.Ns, it.Ns)
					}
				}
			}
		}
	}
	t.Logf("%d sample digests match the manifest; %d sample times match a committed report", digests, times)
	if digests != 186 || times < 100 {
		t.Errorf("checked %d digests and %d times; want 186 and at least 100", digests, times)
	}
}

func readJSON(t *testing.T, path string, v any) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, v); err != nil {
		t.Fatalf("%s: %v", path, err)
	}
}

func TestReadRejects(t *testing.T) {
	b, err := os.ReadFile("testdata/l4-planted.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	line, _, _ := strings.Cut(string(b), "\n")
	if _, err := kernelrank.Read(strings.NewReader(line)); err != nil {
		t.Fatalf("unmodified record: %v", err)
	}
	source := func(s string) func(d map[string]any) {
		return func(d map[string]any) {
			d["device"].(map[string]any)["facts"].(map[string]any)["launch_ns:graph_pdl"] = map[string]any{
				"value": 448, "basis": "measured", "note": "x", "source": s, "source_sha256": strings.Repeat("0", 64)}
		}
	}
	control := func(candidate string) func(d map[string]any) {
		return func(d map[string]any) {
			d["control"] = map[string]any{"kernel": "k", "candidate": candidate, "ns": []any{100, 101, 102}}
		}
	}
	edit := func(f func(d map[string]any)) string {
		var d map[string]any
		if err := json.Unmarshal([]byte(line), &d); err != nil {
			t.Fatal(err)
		}
		f(d)
		out, err := json.Marshal(d)
		if err != nil {
			t.Fatal(err)
		}
		return string(out)
	}
	cand := func(d map[string]any, i int) map[string]any { return d["candidates"].([]any)[i].(map[string]any) }
	sample := func(d map[string]any) map[string]any { return cand(d, 1)["samples"].([]any)[0].(map[string]any) }
	prov := func(d map[string]any) map[string]any { return d["provenance"].(map[string]any) }
	for _, in := range []string{
		edit(func(d map[string]any) { control(cand(d, 0)["name"].(string))(d) }),
		edit(func(d map[string]any) { d["boundary"].(map[string]any)["kind"] = kernelrank.KernelSpan }),
		edit(func(d map[string]any) {
			// A package path, a 9-digit commit and an 8-digit number
			// are not a session name.
			source("nvidia/x/cudaprobe/launchprobe at 85100abd9, run 20261112, arm gap:gpdl-late")(d)
			cand(d, 0)["launches"].([]any)[0].(map[string]any)["follows"] = kernelrank.GraphPDL
		}),
	} {
		if _, err := kernelrank.Read(strings.NewReader(in)); err != nil {
			t.Errorf("valid edit rejected: %v", err)
		}
	}
	for _, tt := range []struct {
		name, in, want string
	}{
		{"unknown field", edit(func(d map[string]any) { d["speedup"] = 2 }), "unknown field"},
		{"unknown nested field", edit(func(d map[string]any) { cand(d, 0)["winner"] = true }), "unknown field"},
		{"trailing data", line + " {}", "trailing data"},
		{"duplicate id", line + "\n" + line, "duplicate decision"},
		{"schema", edit(func(d map[string]any) { d["schema"] = 1 }), "schema"},
		{"later schema", edit(func(d map[string]any) { d["schema"] = 3 }), "schema"},
		{"winner only", edit(func(d map[string]any) { d["candidates"] = d["candidates"].([]any)[:1] }), "at least 2"},
		{"no retained capture", edit(func(d map[string]any) { sample(d)["capture_sha256"] = "" }), "capture sha256"},
		{"sample without a marking", edit(func(d map[string]any) { delete(sample(d), "marking") }), "marking"},
		{"sample of unknown origin", edit(func(d map[string]any) { sample(d)["marking"] = "unknown" }), "marking"},
		{"synthetic sample passed off as held", edit(func(d map[string]any) { sample(d)["marking"] = "synthetic" }), "synthetic"},
		{"held samples passed off as synthetic", edit(func(d map[string]any) { prov(d)["custody"] = "synthetic" }), "synthetic"},
		{"no custody", edit(func(d map[string]any) { delete(prov(d), "custody") }), "custody"},
		{"relayed without a source digest", edit(func(d map[string]any) { prov(d)["custody"] = "relayed" }), "sha256 of the document"},
		{"device without a marking", edit(func(d map[string]any) { delete(d["device"].(map[string]any), "marking") }), "marking"},
		{"boundary without a marking", edit(func(d map[string]any) { delete(d["boundary"].(map[string]any), "marking") }), "marking"},
		{"shortfall not waived", edit(func(d map[string]any) { prov(d)["waived"] = []any{} }), "falls short"},
		{"waiver of something met", edit(func(d map[string]any) { prov(d)["waived"] = append([]any{"repeats"}, prov(d)["waived"].([]any)...) }), "falls short"},
		{"two samples, repeats not waived", edit(func(d map[string]any) { cand(d, 1)["samples"] = cand(d, 1)["samples"].([]any)[:2] }), "falls short"},
		{"candidate that did not run, with samples", edit(func(d map[string]any) { cand(d, 1)["outcome"] = "not_run" }), "did not run and has samples"},
		{"unknown outcome", edit(func(d map[string]any) { cand(d, 1)["outcome"] = "skipped" }), "outcome"},
		{"noise without a marking", edit(func(d map[string]any) { d["noise"] = map[string]any{"relative": 0.01, "note": "x"} }), "stated noise"},
		{"no sample", edit(func(d map[string]any) { cand(d, 1)["samples"] = []any{} }), "needs a launch and a sample"},
		{"device by architecture only", edit(func(d map[string]any) { d["device"].(map[string]any)["product"] = "" }), "product name"},
		{"no toolchain", edit(func(d map[string]any) { d["toolchain"].(map[string]any)["compiler"] = "" }), "compiler"},
		{"unmeasured boundary", edit(func(d map[string]any) { d["boundary"].(map[string]any)["method"] = "" }), "how it was measured"},
		{"unknown boundary", edit(func(d map[string]any) { d["boundary"].(map[string]any)["kind"] = "tokens" }), "boundary kind"},
		{"no split", edit(func(d map[string]any) { cand(d, 0)["split"] = "" }), "split"},
		{"tensor work without a precision", edit(func(d map[string]any) {
			w := cand(d, 0)["work"].(map[string]any)
			w["tensor_flops"] = 1e9
		}), "operand precision"},
		{"underived work", edit(func(d map[string]any) { cand(d, 0)["work"].(map[string]any)["derivation"] = "" }), "derivation"},
		{"fact without basis", edit(func(d map[string]any) {
			d["device"].(map[string]any)["facts"].(map[string]any)["l2_bytes"].(map[string]any)["basis"] = "datasheet"
		}), "basis"},
		{"measured fact without its rows", edit(func(d map[string]any) {
			d["device"].(map[string]any)["facts"].(map[string]any)["l2_bytes"].(map[string]any)["basis"] = "measured"
		}), "needs its source"},
		{"fact sourced from a home path", edit(source("~/run1/rows.jsonl")), "not a producer"},
		{"fact sourced from an absolute path", edit(source("/home/someone/run1/rows.jsonl")), "not a producer"},
		{"fact sourced from a message directory", edit(source("notes/agent" + "-collab/x/rows.jsonl")), "not a producer"},
		{"fact sourced from a session", edit(source("probe run by 0A1B2C3D")), "not a producer"},
		{"SM count that is not a count", edit(func(d map[string]any) {
			d["device"].(map[string]any)["facts"].(map[string]any)["sm_count"] = map[string]any{"value": 57.5, "basis": "probed", "note": "x"}
		}), "not a count"},
		{"SM count of zero", edit(func(d map[string]any) {
			d["device"].(map[string]any)["facts"].(map[string]any)["sm_count"] = map[string]any{"value": 0, "basis": "probed", "note": "x"}
		}), "not a count"},
		{"launch fact of no known kind", edit(func(d map[string]any) {
			d["device"].(map[string]any)["facts"].(map[string]any)["launch_ns:teleport"] = map[string]any{"value": 1, "basis": "unverified", "note": "x"}
		}), "unknown launch boundary"},
		{"launch of no known kind", edit(func(d map[string]any) {
			cand(d, 0)["launches"].([]any)[0].(map[string]any)["follows"] = "teleport"
		}), "unknown launch boundary"},
		{"control repeating no candidate", edit(control("nobody")), "not a candidate"},
		{"no provenance", edit(func(d map[string]any) { d["provenance"].(map[string]any)["contention"] = "" }), "provenance"},
	} {
		_, err := kernelrank.Read(strings.NewReader(tt.in))
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: err = %v, want one containing %q", tt.name, err, tt.want)
		}
	}
}

// TestChecksBeforeRanking shows that legality, memory and missing records
// are settled before any estimate: none of these pairs gets a ratio.
func TestChecksBeforeRanking(t *testing.T) {
	ds := readCorpus(t)
	m := kernelrank.Calibrate(l4, ds, true)
	var d kernelrank.Decision
	for _, x := range ds {
		if x.ID == "l4-planted/l2-thrash/kernel-sum" {
			d = x
		}
	}
	a, b := d.Candidates[0], d.Candidates[4]
	if v := m.Rank(d, a, b); v.Call != kernelrank.PickFirst {
		t.Fatalf("unmodified pair: %v (%s), want pick first", v.Call, v.Reason)
	}
	mutate := func(f func(d *kernelrank.Decision, c *kernelrank.Candidate)) (kernelrank.Decision, kernelrank.Candidate) {
		dd, c := d, b
		c.Launches = append([]kernelrank.Launch(nil), b.Launches...)
		dd.Device.Facts = map[string]kernelrank.Fact{}
		for k, v := range d.Device.Facts {
			dd.Device.Facts[k] = v
		}
		f(&dd, &c)
		return dd, c
	}
	huge := 1 << 20
	for _, tt := range []struct {
		name string
		f    func(d *kernelrank.Decision, c *kernelrank.Candidate)
		want kernelrank.Call
		why  string
	}{
		{"block too large", func(_ *kernelrank.Decision, c *kernelrank.Candidate) { c.Launches[0].Block = [3]uint32{2048, 1, 1} }, kernelrank.Illegal, "threads per block"},
		{"shared memory does not fit", func(_ *kernelrank.Decision, c *kernelrank.Candidate) { c.Launches[0].StaticShared = &huge }, kernelrank.Illegal, "no block fits"},
		{"working set exceeds device memory", func(d *kernelrank.Decision, _ *kernelrank.Candidate) {
			d.Device.Facts[kernelrank.FactMemoryBytes] = kernelrank.Fact{Value: 64 << 20, Basis: kernelrank.Measured, Note: "test"}
		}, kernelrank.Illegal, "device memory"},
		{"geometry not recorded", func(_ *kernelrank.Decision, c *kernelrank.Candidate) {
			c.Launches[0].Grid, c.Launches[0].Block = [3]uint32{}, [3]uint32{}
		}, kernelrank.Unknown, "geometry not recorded"},
		{"registers not recorded", func(_ *kernelrank.Decision, c *kernelrank.Candidate) { c.Launches[0].Registers = nil }, kernelrank.Unknown, "not recorded"},
		{"no L2 capacity", func(d *kernelrank.Decision, _ *kernelrank.Candidate) { delete(d.Device.Facts, kernelrank.FactL2Bytes) }, kernelrank.Unknown, "L2 capacity"},
		{"another device", func(d *kernelrank.Decision, _ *kernelrank.Candidate) { d.Device.Product = "NVIDIA GB10" }, kernelrank.Unknown, "calibrated for"},
	} {
		dd, c := mutate(tt.f)
		v := m.Rank(dd, a, c)
		if v.Call != tt.want || !strings.Contains(v.Reason, tt.why) || v.Ratio != 0 {
			t.Errorf("%s: %v ratio %g (%s); want %v with no ratio, reason containing %q", tt.name, v.Call, v.Ratio, v.Reason, tt.want, tt.why)
		}
	}
	// The same FLOPs at two operand precisions are not the same work, and
	// a precision with no measured rate is not priced at another's.
	fp16, bf16 := a, a
	fp16.Work.TensorFLOPs, fp16.Work.TensorPrecision = 1e12, cudaroofline.FP16Tensor
	bf16.Work.TensorFLOPs, bf16.Work.TensorPrecision = 1e12, cudaroofline.BF16Tensor
	if v := m.Rank(d, fp16, bf16); v.Call != kernelrank.Unknown || !strings.Contains(v.Reason, "no fp16_tensor rate") {
		t.Errorf("fp16 against bf16 tensor work: %v (%s), want unknown for want of an fp16 rate", v.Call, v.Reason)
	}
	if v := m.Rank(d, bf16, bf16); v.Call != kernelrank.Benchmark {
		t.Errorf("bf16 tensor work against itself: %v (%s), want benchmark", v.Call, v.Reason)
	}
	// A rate nothing calibrated is unknown, not zero.
	noL2 := *m
	noL2.L2 = kernelrank.Rate{}
	if v := noL2.Rank(d, a, b); v.Call != kernelrank.Unknown || !strings.Contains(v.Reason, "no L2 rate") {
		t.Errorf("model without an L2 rate: %v (%s), want unknown", v.Call, v.Reason)
	}
	dev := kernelrank.LookupDeviceFacts(kernelrank.Device{Product: "NVIDIA RTX 4090", Arch: "sm_89"})
	if dev.DRAM.Basis != "" || len(dev.Tensor) != 0 {
		t.Errorf("an sm_89 product with no measured ceiling got rates %+v %+v", dev.DRAM, dev.Tensor)
	}
	if _, err := kernelrank.Extract(kernelrank.LookupDeviceFacts(d.Device), a, false); !errors.Is(err, kernelrank.ErrUnknown) {
		t.Errorf("Extract with probed capacities only on an L4: %v, want ErrUnknown", err)
	}
	// Each unverified capacity is refused on its own.
	facts := kernelrank.LookupDeviceFacts(d.Device)
	probedLimits, probedSMs := facts, facts
	probedLimits.LimitsBasis = kernelrank.Probed
	probedSMs.SMs.Basis = kernelrank.Probed
	for name, f := range map[string]kernelrank.DeviceFacts{"SM count": probedLimits, "residency limits": probedSMs} {
		if _, err := kernelrank.Extract(f, a, false); !errors.Is(err, kernelrank.ErrUnknown) || !strings.Contains(err.Error(), name) {
			t.Errorf("Extract with an unverified %s: %v, want ErrUnknown naming it", name, err)
		}
	}

	// A grid that reaches one SM is priced over one SM. It also leaves
	// that SM with fewer warps, which the class records. No fit pair
	// differs in work, coverage and depth, so the pair has no band.
	base := m.Rank(d, a, b)
	dd, c := mutate(func(_ *kernelrank.Decision, c *kernelrank.Candidate) { c.Launches[0].Grid = [3]uint32{1, 1, 1} })
	v := m.Rank(dd, a, c)
	if want := base.Ratio / facts.SMs.Value; v.Call != kernelrank.Unknown || !strings.HasSuffix(v.Class, "|coverage|depth") || math.Abs(v.Ratio/want-1) > 1e-9 {
		t.Errorf("one-block grid: %v class %q ratio %g; want unknown, a coverage and depth class and ratio %g", v.Call, v.Class, v.Ratio, want)
	}
}

func TestTruth(t *testing.T) {
	sample := func(ns ...int64) []kernelrank.Sample {
		var out []kernelrank.Sample
		for _, n := range ns {
			out = append(out, kernelrank.Sample{Ns: n})
		}
		return out
	}
	a := kernelrank.Candidate{Name: "a", Samples: sample(100, 101, 102)}
	for _, tt := range []struct {
		name string
		b    []int64
		want kernelrank.Order
	}{
		{"inside the floor", []int64{102, 103, 103}, kernelrank.Tie},
		{"slower", []int64{110, 111, 112}, kernelrank.SecondFaster - 1},
		{"faster", []int64{90, 91, 92}, kernelrank.SecondFaster},
	} {
		d := kernelrank.Decision{Candidates: []kernelrank.Candidate{a, {Name: "b", Samples: sample(tt.b...)}}}
		if got, _ := d.Truth(d.Candidates[0], d.Candidates[1]); got != tt.want {
			t.Errorf("%s: %v, want %v", tt.name, got, tt.want)
		}
	}
	d := kernelrank.Decision{Candidates: []kernelrank.Candidate{{Samples: sample(100)}, {Samples: sample(200)}}}
	if got, _ := d.Truth(d.Candidates[0], d.Candidates[1]); got != kernelrank.Unresolved {
		t.Errorf("single samples: %v, want unresolved", got)
	}
	// A floor the source stated stands in for repeats it did not make.
	d.Noise = &kernelrank.Noise{Relative: 0.01, Marking: kernelrank.Quoted, Note: "test"}
	if got, _ := d.Truth(d.Candidates[0], d.Candidates[1]); got != kernelrank.FirstFaster {
		t.Errorf("single samples with a stated floor: %v, want first faster", got)
	}
	// Exact repeats have no spread of their own: only the stated floor
	// can make this a tie.
	d.Candidates[1].Samples = sample(1000)
	d.Candidates[0].Samples = sample(1005, 1005)
	d.Noise.Relative = 0.02
	if got, _ := d.Truth(d.Candidates[0], d.Candidates[1]); got != kernelrank.Tie {
		t.Errorf("0.5%% apart under a stated 2%% floor: %v, want tie", got)
	}
	// A candidate that did not run has no order with anything.
	d.Candidates[1].Samples = nil
	if got, _ := d.Truth(d.Candidates[0], d.Candidates[1]); got != kernelrank.Unresolved {
		t.Errorf("against a candidate with no samples: %v, want unresolved", got)
	}
}

// TestScoreHidesSamples checks that a ranker never sees a timing, and that
// leave-one-out never trains on the experiment it scores.
func TestScoreHidesSamples(t *testing.T) {
	ds := readCorpus(t)
	peek := func(d kernelrank.Decision, a, b kernelrank.Candidate) kernelrank.Verdict {
		if len(a.Samples)+len(b.Samples)+len(d.Candidates) > 0 || d.Control != nil {
			t.Fatalf("%s: ranker was handed samples, sibling candidates or the control", d.ID)
		}
		return kernelrank.Verdict{}
	}
	if tally, _ := kernelrank.Score(ds, peek, nil); tally.Pairs != 130 {
		t.Errorf("scored %d pairs, want 130", tally.Pairs)
	}
	// A ranker that answers by position must do no better than a coin.
	first := func(kernelrank.Decision, kernelrank.Candidate, kernelrank.Candidate) kernelrank.Verdict {
		return kernelrank.Verdict{Call: kernelrank.PickFirst}
	}
	byPosition, _ := kernelrank.Score(ds, first, nil)
	t.Logf("always picks first: %v", byPosition)
	if ordered := byPosition.Correct + byPosition.Backwards; 3*byPosition.Correct > 2*ordered || 3*byPosition.Backwards > 2*ordered {
		t.Errorf("always picking first is right on %d of %d ordered pairs: position leaks the measured order", byPosition.Correct, ordered)
	}
	folds := 0
	kernelrank.LeaveOneOut(ds, func(train []kernelrank.Decision) kernelrank.Ranker {
		folds++
		in := make(map[string]bool)
		for _, d := range train {
			in[d.Experiment] = true
		}
		return func(d kernelrank.Decision, _, _ kernelrank.Candidate) kernelrank.Verdict {
			if in[d.Experiment] {
				t.Fatalf("%s: scored on an experiment in its own training set", d.ID)
			}
			return kernelrank.Verdict{}
		}
	})
	if folds != 11 {
		t.Errorf("%d folds, want 11", folds)
	}
}

func TestDifferences(t *testing.T) {
	n := func(i int) *int { return &i }
	yes, no := true, false
	launch := func(count int) []kernelrank.Launch {
		return []kernelrank.Launch{{Kernel: "k", Count: count, Grid: [3]uint32{8, 1, 1}, Block: [3]uint32{64, 1, 1}}}
	}
	base := kernelrank.Candidate{Launches: launch(4), Structure: &kernelrank.Structure{BarrierRounds: n(6), StagingCopy: &no, Prologue: kernelrank.PrologueEveryBlock}}
	for _, tt := range []struct {
		name string
		b    kernelrank.Candidate
		want string
	}{
		{"same", base, ""},
		{"more launches", kernelrank.Candidate{Launches: launch(5), Structure: base.Structure}, "launch_count"},
		{"fewer barriers, copy", kernelrank.Candidate{Launches: launch(4), Structure: &kernelrank.Structure{BarrierRounds: n(3), StagingCopy: &yes, Prologue: kernelrank.PrologueEveryBlock}}, "barrier_rounds staging_copy"},
		{"prologue moved", kernelrank.Candidate{Launches: launch(4), Structure: &kernelrank.Structure{BarrierRounds: n(6), StagingCopy: &no, Prologue: kernelrank.PrologueOwnLaunch}}, "prologue_site"},
		// A field only one record states is not a known difference.
		{"other record silent", kernelrank.Candidate{Launches: launch(4), Structure: &kernelrank.Structure{}}, ""},
		{"no structure", kernelrank.Candidate{Launches: launch(4)}, ""},
		{"wider block", kernelrank.Candidate{Launches: []kernelrank.Launch{{Kernel: "k", Count: 4, Grid: [3]uint32{8, 1, 1}, Block: [3]uint32{128, 1, 1}}}, Structure: base.Structure}, "geometry"},
	} {
		if got := strings.Join(kernelrank.Differences(kernelrank.DeviceFacts{}, base, tt.b), " "); got != tt.want {
			t.Errorf("%s: %q, want %q", tt.name, got, tt.want)
		}
	}
}

// TestFloors checks the noise floor against the two ways a range-based
// floor fails: one slow sample must not set it, and more samples must not
// widen it.
func TestFloors(t *testing.T) {
	sample := func(ns ...int64) []kernelrank.Sample {
		var out []kernelrank.Sample
		for _, n := range ns {
			out = append(out, kernelrank.Sample{Ns: n})
		}
		return out
	}
	pair := func(a, b []int64) kernelrank.Decision {
		return kernelrank.Decision{Candidates: []kernelrank.Candidate{{Name: "a", Samples: sample(a...)}, {Name: "b", Samples: sample(b...)}}}
	}
	order := func(d kernelrank.Decision) kernelrank.Order {
		o, _ := d.Truth(d.Candidates[0], d.Candidates[1])
		return o
	}

	// b is 10% slower than a. One sample of a taking half again as long
	// leaves that a clear order; a range floor would call it a tie.
	d := pair([]int64{1000, 1001, 1002, 1003, 1500}, []int64{1100, 1101, 1102, 1103, 1104})
	f := d.Floors()
	if got := order(d); got != kernelrank.FirstFaster || f.Floor > 0.01 || f.Range < 0.49 || !f.Repeated {
		t.Errorf("one slow sample: %v, floors %+v; want first faster, a floor under 1%% and a range near 50%%", got, f)
	}

	// The same spread sampled 4 and 40 times gives the same floor within
	// the small-sample factor; the range of the longer run is no smaller.
	var short, long []int64
	for i := range 40 {
		v := int64(1000 + (i*7)%10)
		if long = append(long, v); i < 4 {
			short = append(short, v)
		}
	}
	fs, fl := pair(short, short).Floors(), pair(long, long).Floors()
	if fl.Floor > 2*fs.Floor || fl.Floor <= 0 || fl.Range < fs.Range {
		t.Errorf("4 samples: %+v; 40 samples: %+v; the floor must not grow with the sample count", fs, fl)
	}

	// Exact hand value: deviations from the median 1010 are 10, 0, 10,
	// so the floor is 1.4826 * 1.495 * 10 / 1010.
	if got, want := pair([]int64{1000, 1010, 1020}, []int64{1010}).Floor(), 1.4826*1.495*10/1010; math.Abs(got-want) > 1e-12 {
		t.Errorf("three samples: floor %g, want %g", got, want)
	}

	// Ten samples: deviations from the median 1004.5 have median 2.5,
	// and the factor is 1.4826 * 10 / 9.2.
	if got, want := pair([]int64{1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009}, []int64{1004}).Floor(), 1.4826*10/9.2*2.5/1004.5; math.Abs(got-want) > 1e-12 {
		t.Errorf("ten samples: floor %g, want %g", got, want)
	}

	// Samples that repeat exactly give a floor of 0, which is still a
	// floor: any difference is an order.
	d = pair([]int64{1000, 1000, 1000}, []int64{1001, 1001, 1001})
	if f := d.Floors(); f.Floor != 0 || !f.Repeated || order(d) != kernelrank.FirstFaster {
		t.Errorf("exact repeats: floors %+v, order %v; want a zero floor and first faster", f, order(d))
	}
	if f := pair([]int64{1000}, []int64{1001}).Floors(); f.Repeated || f.Floor != 0 {
		t.Errorf("single samples: floors %+v, want none", f)
	}

	// A control that repeats a candidate adds the gap between their
	// medians, a difference measured with nothing changed.
	d = pair([]int64{1000, 1000, 1000}, []int64{1020, 1020, 1020})
	d.Control = &kernelrank.Control{Kernel: "k", Candidate: "a", Ns: []int64{1030, 1030, 1030}}
	if f := d.Floors(); f.AA != 0.03 || f.Floor != 0.03 || order(d) != kernelrank.Tie {
		t.Errorf("A/A gap of 3%%: floors %+v, order %v; want a 3%% floor and a tie", f, order(d))
	}
	d.Control.Candidate = ""
	if f := d.Floors(); f.AA != 0 || order(d) != kernelrank.FirstFaster {
		t.Errorf("control repeating no candidate: floors %+v, order %v", f, order(d))
	}

	// Two groups of samples: the median describes neither, so the arm
	// is named and no order is called for it.
	two := []int64{1000, 1001, 1002, 1300, 1301, 1302}
	d = pair(two, []int64{2000, 2001, 2002, 2003, 2004, 2005})
	d.Candidates = append(d.Candidates, kernelrank.Candidate{Name: "c", Samples: sample(3000, 3001, 3002)})
	if f := d.Floors(); !slices.Equal(f.Bimodal, []string{"a"}) || f.BimodalControl || order(d) != kernelrank.Unresolved {
		t.Errorf("bimodal candidate: floors %+v, order %v; want a named and unresolved", f, order(d))
	}
	if o, _ := d.Truth(d.Candidates[1], d.Candidates[0]); o != kernelrank.Unresolved {
		t.Errorf("bimodal candidate second: %v, want unresolved", o)
	}
	if o, _ := d.Truth(d.Candidates[1], d.Candidates[2]); o != kernelrank.FirstFaster {
		t.Errorf("pair beside a bimodal candidate: %v, want first faster", o)
	}
	// The bimodal arm adds nothing to the floor: its two groups are
	// 26% of its median apart, and the pair beside it is still judged against the
	// spread of the unimodal arms alone.
	if f := d.Floors(); f.Floor > 0.002 || f.Range < 0.25 {
		t.Errorf("floor beside a bimodal candidate: %+v; want the floor of the other arms, under 0.2%%", f)
	}
	// Nor does a gap to a bimodal control, or from a bimodal candidate
	// to its control, count as a difference measured with no change.
	aa := d
	aa.Control = &kernelrank.Control{Kernel: "k", Candidate: "a", Ns: []int64{1000, 1001, 1002}}
	if f := aa.Floors(); f.AA != 0 || f.Floor > 0.003 {
		t.Errorf("control repeating a bimodal candidate: %+v; want no A/A gap", f)
	}
	d.Control = &kernelrank.Control{Kernel: "k", Ns: two}
	if o, _ := d.Truth(d.Candidates[1], d.Candidates[2]); o != kernelrank.Unresolved || !d.Floors().BimodalControl {
		t.Errorf("bimodal control: %v, want every pair unresolved", o)
	}
	for name, ns := range map[string][]int64{
		"one slow sample":       {1000, 1001, 1002, 1003, 1004, 1500},
		"five samples":          {1000, 1001, 1300, 1301, 1302},
		"groups 0.5% apart":     {1000, 1000, 1000, 1005, 1005, 1005},
		"wide groups":           {1000, 1050, 1100, 1300, 1350, 1400},
		"evenly spread samples": {1000, 1100, 1200, 1300, 1400, 1500},
	} {
		if f := pair(ns, ns).Floors(); len(f.Bimodal) != 0 {
			t.Errorf("%s: called bimodal", name)
		}
	}
}

// TestDepth checks the warps resident per SM and the class it gives a
// pair. The candidates are hand-built: features come from the launch and
// the device record, and no timing is involved.
func TestDepth(t *testing.T) {
	dev := kernelrank.Device{Product: "NVIDIA GB10", Arch: "sm_121"}
	facts := kernelrank.LookupDeviceFacts(dev)
	if facts.SMs.Value != 48 {
		t.Fatalf("GB10 SM count %v, want 48", facts.SMs.Value)
	}
	zero := 0
	grid := func(blocks, threads uint32) kernelrank.Candidate {
		return kernelrank.Candidate{
			Launches: []kernelrank.Launch{{Kernel: "k", Count: 1, Grid: [3]uint32{blocks, 1, 1}, Block: [3]uint32{threads, 1, 1},
				Registers: &zero, StaticShared: &zero, FrameBytes: &zero}},
			Work: kernelrank.Work{ScalarFLOPs: 1e9, Derivation: "test"},
		}
	}
	resident := 0
	for _, tt := range []struct {
		blocks, threads uint32
		coverage, depth float64
	}{
		{12, 128, 0.25, 4}, // one block of four warps on each of 12 SMs
		{48, 128, 1, 4},
		{96, 128, 1, 8}, // a second block on every SM
		{72, 128, 1, 6},
		{48, 100, 1, 4}, // a partial warp is a warp
		{48, 1024, 1, 32},
		{1 << 20, 128, 1, -1}, // more blocks than fit: what an SM holds at once
	} {
		f, err := kernelrank.Extract(facts, grid(tt.blocks, tt.threads), true)
		if err != nil {
			t.Fatalf("grid %d: %v", tt.blocks, err)
		}
		want := tt.depth
		if want < 0 {
			resident = f.Launches[0].ResidentBlocks
			want = float64(4 * resident)
		}
		if f.Coverage != tt.coverage || f.Depth != want || f.Launches[0].Depth != want {
			t.Errorf("grid %d of %d threads: coverage %g depth %g, want %g and %g", tt.blocks, tt.threads, f.Coverage, f.Depth, tt.coverage, want)
		}
	}
	if resident < 2 {
		t.Fatalf("an SM holds %d blocks of 128 threads; the cap was not exercised", resident)
	}
	// Two launches of different depth have no common depth.
	mixed := grid(48, 128)
	mixed.Launches = append(mixed.Launches, grid(96, 128).Launches[0])
	if f, err := kernelrank.Extract(facts, mixed, true); err != nil || f.Depth != 0 {
		t.Errorf("launches of depth 4 and 8: depth %g, %v; want 0", f.Depth, err)
	}

	d := kernelrank.Decision{Device: dev}
	m := &kernelrank.Model{Product: dev.Product, AllowUnverified: true}
	for _, tt := range []struct {
		a, b  uint32
		class string
		ratio float64
	}{
		{48, 48, "identical", 1},
		{12, 48, "coverage", 4},
		{48, 96, "depth", 2},
		{96, 48, "depth", 0.5},
		{12, 96, "coverage|depth", 8},
	} {
		v := m.Rank(d, grid(tt.a, 128), grid(tt.b, 128))
		if v.Class != tt.class || v.Ratio != tt.ratio {
			t.Errorf("grid %d vs %d: class %q ratio %g, want %q and %g", tt.a, tt.b, v.Class, v.Ratio, tt.class, tt.ratio)
		}
		if tt.class != "identical" && v.Call != kernelrank.Unknown {
			t.Errorf("grid %d vs %d: %v with no band", tt.a, tt.b, v.Call)
		}
	}
	// A candidate with no common depth gets no ratio from depth.
	uniform := grid(48, 128)
	uniform.Launches = append(uniform.Launches, uniform.Launches[0])
	if v := m.Rank(d, uniform, mixed); v.Class != "depth" || v.Ratio != 1 {
		t.Errorf("uniform against mixed depth: class %q ratio %g, want depth and 1", v.Class, v.Ratio)
	}
	// With a band learned from pairs that differ the same way, twice the
	// warps is a call; a band as wide as the ratio is not.
	m.Bands = map[string]kernelrank.Band{"depth": {Pairs: 2, Log: math.Log(1.3)}}
	if v := m.Rank(d, grid(48, 128), grid(96, 128)); v.Call != kernelrank.PickSecond {
		t.Errorf("grid 48 vs 96 under a x1.3 band: %v, want pick second", v.Call)
	}
	m.Bands["depth"] = kernelrank.Band{Pairs: 2, Log: math.Log(2.5)}
	if v := m.Rank(d, grid(48, 128), grid(96, 128)); v.Call != kernelrank.Benchmark {
		t.Errorf("grid 48 vs 96 under a x2.5 band: %v, want benchmark", v.Call)
	}
	// Work that differs is priced without depth; the class still says so.
	more := grid(96, 128)
	more.Work.ScalarFLOPs = 2e9
	m.Scalar = kernelrank.Rate{NsPerUnit: 1e-4, Basis: kernelrank.CorpusFit, Note: "test"}
	if v := m.Rank(d, grid(48, 128), more); v.Class != "scalar|scalar|depth" || v.Ratio != 0.5 {
		t.Errorf("different work and depth: class %q ratio %g, want scalar|scalar|depth and 0.5", v.Class, v.Ratio)
	}
}
