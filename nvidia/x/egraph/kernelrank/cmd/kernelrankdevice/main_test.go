package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

const planted = "../../testdata/l4-planted.jsonl"

func readCorpus(t *testing.T, name string) []kernelrank.Decision {
	t.Helper()
	f, err := os.Open(name)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	ds, err := kernelrank.Read(f)
	if err != nil {
		t.Fatal(err)
	}
	return ds
}

// TestStockForms pins the stock forms to the tallies package kernelrank's
// own tests count for the same arithmetic on the planted L4 corpus. The
// forms are written out twice, there and here; this is what keeps the
// two copies in step.
func TestStockForms(t *testing.T) {
	ds := readCorpus(t, planted)
	want := map[string]kernelrank.Tally{
		"stepplan form":  {Pairs: 130, Correct: 67, Backwards: 3, Tied: 35, TieAgreed: 13, Overclaim: 12},
		"cudalower form": {Pairs: 130, Correct: 64, Backwards: 3, Tied: 38, TieAgreed: 13, Overclaim: 12},
	}
	for _, m := range stockModels(ds) {
		w, ok := want[m.name]
		if !ok {
			continue
		}
		delete(want, m.name)
		if got, _ := kernelrank.Score(ds, m.rank, nil); got != w {
			t.Errorf("%s:\n got %v\nwant %v", m.name, got, w)
		}
	}
	if len(want) != 0 {
		t.Errorf("stock models lack %v", want)
	}
}

// TestCudalowerFormDeclines checks that a device without a ceiling is a
// refusal, not a default.
func TestCudalowerFormDeclines(t *testing.T) {
	d := kernelrank.Decision{Device: kernelrank.Device{Product: "no such product"}}
	if ns, err := cudalowerForm(d, kernelrank.Candidate{}); !errors.Is(err, kernelrank.ErrUnknown) || ns != 0 {
		t.Errorf("unknown product priced at %v ns, error %v", ns, err)
	}
}

func TestSuite(t *testing.T) {
	for _, sms := range []int{48, 58, 1} {
		ids := make(map[string]bool)
		es := suite(sms)
		if len(es) < 4 {
			t.Errorf("%d SMs: %d experiments, want at least 4", sms, len(es))
		}
		for _, e := range es {
			if ids[e.id] || e.label == "" || len(e.arms) < 2 {
				t.Errorf("%d SMs: experiment %q repeated, unlabelled or with %d arms", sms, e.id, len(e.arms))
			}
			ids[e.id] = true
			names := make(map[string]bool)
			for _, a := range e.arms {
				switch {
				case names[a.name]:
					t.Errorf("%s: arm %s repeated", e.id, a.name)
				case a.grid == 0 || a.block == 0 || a.block > 1024 || a.block%32 != 0:
					t.Errorf("%s/%s: grid %d, block %d", e.id, a.name, a.grid, a.block)
				case a.count < 1 || a.count > maxLaunches || (a.count > 1 && !e.span):
					t.Errorf("%s/%s: %d launches", e.id, a.name, a.count)
				case a.work.Derivation == "" || a.work.ReadBytes <= 0 || a.work.WorkingSetBytes <= 0 || a.work.ScalarFLOPs <= 0:
					t.Errorf("%s/%s: work %+v", e.id, a.name, a.work)
				case !strings.Contains(unitSource(max(1, a.unroll)), "__global__ void "+a.kernel+"("):
					t.Errorf("%s/%s: no kernel %s in kernels.cu", e.id, a.name, a.kernel)
				case a.args == nil || a.out == nil || a.want <= 0:
					t.Errorf("%s/%s: no arguments or no check", e.id, a.name)
				}
				names[a.name] = true
			}
		}
	}
}

// TestSuiteWork recomputes the work of a few arms on 48 SMs by hand.
func TestSuiteWork(t *testing.T) {
	arms := make(map[string]arm)
	for _, e := range suite(48) {
		for _, a := range e.arms {
			arms[e.id+"/"+a.name] = a
		}
	}
	for _, tt := range []struct {
		arm              string
		grid, block      uint32
		read, write, set int64
		flops            float64
	}{
		// 8 Mi elements, 2 passes: 16 B read and 8 B written per element; 3 FLOPs per pass.
		{"stream-mix/reps=0,passes=2", 192, 256, 134217728, 67108864, 100663296, 50331648},
		// 3 passes at 3 + 2*64 FLOPs.
		{"stream-mix/reps=64,passes=3", 192, 256, 201326592, 100663296, 100663296, 3296722944},
		// 49152 threads in 1536 warps, 4096 lines of 128 B each.
		{"working-set/working-set-mib=24", 192, 256, 805306368, 196608, 25362432, 402653184},
		// 5760 chunks of 128 threads; 256 reps of 4 multiply-adds and an add.
		{"grid-shape/grid=6", 6, 128, 2949120, 0, 2949120, 1510686720},
		{"block-size/block=1024", 48, 1024, 134217728, 67108864, 100663296, 184549376},
		// 49152 rows by 512 columns.
		{"unroll/unroll=4", 192, 256, 201326592, 196608, 100859904, 50331648},
		{"launch-split/launches=16", 192, 256, 134217728, 67108864, 201326592, 50331648},
	} {
		a, ok := arms[tt.arm]
		if !ok {
			t.Errorf("no arm %s", tt.arm)
			continue
		}
		w := a.work
		if a.grid != tt.grid || a.block != tt.block || w.ReadBytes != tt.read || w.WriteBytes != tt.write || w.WorkingSetBytes != tt.set || w.ScalarFLOPs != tt.flops {
			t.Errorf("%s: grid %d block %d, read %d write %d set %d flops %.0f; want %d %d, %d %d %d %.0f",
				tt.arm, a.grid, a.block, w.ReadBytes, w.WriteBytes, w.WorkingSetBytes, w.ScalarFLOPs,
				tt.grid, tt.block, tt.read, tt.write, tt.set, tt.flops)
		}
	}
}

func TestUnitSource(t *testing.T) {
	for _, u := range []int{1, 8} {
		src := unitSource(u)
		if strings.Contains(src, "UNROLL\n") || !strings.Contains(src, fmt.Sprintf("#pragma unroll %d\n", u)) {
			t.Errorf("unroll=%d: source keeps the placeholder or lacks the pragma", u)
		}
	}
}

// fakeRecord returns a record as a device run would fill it, for a
// device the tree has records of.
func fakeRecord(t *testing.T) record {
	t.Helper()
	r := record{
		dev:      kernelrank.Device{Product: "NVIDIA GB10", Arch: "sm_121", Driver: "1.2; cuda driver api 13000", Marking: kernelrank.Retained},
		compiler: "NVRTC 13.0", flags: "-arch=sm_121", units: make(map[int]*unit),
		opt: options{id: "t", samples: 10, contention: "none", rawName: "dir/t.raw.jsonl"},
	}
	for _, u := range []int{1, 2, 4, 8} {
		r.units[u] = &unit{sourceSHA: strings.Repeat(fmt.Sprint(u), 64), info: make(map[string]cudaoccupancy.KernelResourceInfo)}
		for _, k := range []string{"stream", "spread", "gather", "gemv"} {
			r.units[u].info[k] = cudaoccupancy.KernelResourceInfo{Name: k, RegisterAllocation: cudaoccupancy.RegisterAllocationPresent, Registers: 16}
		}
	}
	return r
}

// fakeTimes returns ten timings per arm of e and of its null arm: arm i
// takes 1000*(i+1) ns give or take 1%, the null arm what arm 0 takes.
func fakeTimes(e experiment) [][]timing {
	times := make([][]timing, len(e.arms)+1)
	for i := range times {
		base := int64(1000 * (i%len(e.arms) + 1))
		for s := range 10 {
			ns := base + base*int64(s%3-1)/100
			times[i] = append(times[i], timing{sum: ns, span: 2 * ns, capture: fmt.Sprintf("t.raw.jsonl:%d", 1+s), sha: strings.Repeat("a", 64)})
		}
	}
	return times
}

// TestDecision builds every decision of the suite from invented timings
// and checks that the records are complete, say what they lack and
// survive the corpus reader.
func TestDecision(t *testing.T) {
	r := fakeRecord(t)
	var buf bytes.Buffer
	var n int
	for _, e := range suite(48) {
		kinds := []string{kernelrank.KernelSum}
		if e.span {
			kinds = append(kinds, kernelrank.DeviceSpan)
		}
		for _, kind := range kinds {
			d, err := r.decision(e, kind, fakeTimes(e))
			if err != nil {
				t.Fatalf("%s %s: %v", e.id, kind, err)
			}
			n++
			if want := []string{kernelrank.NeedResidency, kernelrank.NeedStalls}; !slices.Equal(d.Provenance.Waived, want) {
				t.Errorf("%s: waives %v, want %v", d.ID, d.Provenance.Waived, want)
			}
			// The null arm repeats arm 0 with a 2% spread, and every
			// arm has the same: that is the floor.
			if f := d.Floor(); f < 0.019 || f > 0.021 {
				t.Errorf("%s: floor %v, want 0.02", d.ID, f)
			}
			if d.Boundary.SubmitGaps != (kind == kernelrank.DeviceSpan) || d.Boundary.Kind != kind {
				t.Errorf("%s: boundary %+v", d.ID, d.Boundary)
			}
			want := int64(1000)
			if kind == kernelrank.DeviceSpan {
				want = 2000
			}
			if got := d.Candidates[0].MedianNs(); got != float64(want) || len(d.Control.Ns) != 10 {
				t.Errorf("%s: first candidate median %v, want %d; %d control samples", d.ID, got, want, len(d.Control.Ns))
			}
			for i, c := range d.Candidates {
				if (c.Split == kernelrank.HeldOut) != (i%2 == 1) || len(c.Samples) != 10 {
					t.Errorf("%s/%s: split %s, %d samples", d.ID, c.Name, c.Split, len(c.Samples))
				}
			}
			if strings.Contains(d.Provenance.Source, "dir/") {
				t.Errorf("%s: provenance names a directory: %s", d.ID, d.Provenance.Source)
			}
			if err := json.NewEncoder(&buf).Encode(d); err != nil {
				t.Fatal(err)
			}
		}
	}
	ds, err := kernelrank.Read(&buf)
	if err != nil || len(ds) != n || n != 7 {
		t.Fatalf("read back %d of %d decisions: %v", len(ds), n, err)
	}
	var out bytes.Buffer
	report(&out, ds, true)
	for _, want := range []string{"stepplan form", "cudalower form", "noise floor 2.00%", "all pairs: pairs 66:", "held out:  pairs 47:",
		"RAW PAIRS, NOT YET SUMMARIZED", "structural model: computes a time but exposes only the ratio of two; no pairs",
		"t/stream-mix/kernel-sum/reps=0,passes=2 fit: measured 3000 ns, predicted "} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("report lacks %q", want)
		}
	}
}

// TestDecisionRefusesMissingResources checks that a kernel whose cubin
// states no register count is an error, not a record with a zero.
func TestDecisionRefusesMissingResources(t *testing.T) {
	r := fakeRecord(t)
	delete(r.units[1].info, "stream")
	e := suite(48)[0]
	if _, err := r.decision(e, kernelrank.KernelSum, fakeTimes(e)); err == nil {
		t.Error("decision built without compiled resources")
	}
}

// TestCollectDevice runs the suite on a CUDA device and checks the
// corpus it returns. Without a device it does not pass: it skips.
func TestCollectDevice(t *testing.T) {
	dir := t.TempDir()
	raw, err := os.Create(filepath.Join(dir, "c.raw.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	ds, err := collect(raw, options{id: "test", samples: 10, contention: "not stated", rawName: raw.Name()})
	if errors.Is(err, errNoDevice) {
		t.Skipf("NOT RUN: %v; nothing was measured", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if err := writeCorpus(filepath.Join(dir, "c.jsonl"), ds); err != nil {
		t.Fatal(err)
	}
	back := readCorpus(t, filepath.Join(dir, "c.jsonl"))
	if len(back) != len(ds) || len(ds) < 4 {
		t.Fatalf("collected %d decisions, read back %d", len(ds), len(back))
	}
	for _, d := range ds {
		if d.Floor() <= 0 || d.Control == nil || len(d.Control.Ns) < 10 {
			t.Errorf("%s: no null arm or no floor", d.ID)
		}
	}
}
