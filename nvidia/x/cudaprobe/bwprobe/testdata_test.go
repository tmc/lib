package bwprobe_test

import (
	"crypto/sha256"
	"fmt"
	"os"
	"reflect"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprobe/bwprobe"
)

// TestGB10Record checks the committed record: it decodes, it names the
// kernel source this package holds now, and its A/A control is tighter
// than the effects it reports as interference.
func TestGB10Record(t *testing.T) {
	data, err := os.ReadFile("testdata/gb10.json")
	if err != nil {
		t.Fatal(err)
	}
	r, err := bwprobe.DecodeRecord(data)
	if err != nil {
		t.Fatal(err)
	}
	if r.Provenance.SourceSHA256 != bwprobe.SourceSHA256() {
		t.Errorf("record measured kernel source %s, package holds %s: run the probe again", r.Provenance.SourceSHA256, bwprobe.SourceSHA256())
	}
	if _, ok := r.Lookup(bwprobe.WorkDRAM, bwprobe.ByGrid, r.Device.SMs); !ok {
		t.Error("no DRAM copy alone on every SM")
	}
	t.Logf("testdata/gb10.json sha256 %x", sha256.Sum256(data))
}

func ExampleDecodeRecord() {
	data, err := os.ReadFile("testdata/gb10.json")
	if err != nil {
		panic(err)
	}
	r, err := bwprobe.DecodeRecord(data)
	if err != nil {
		panic(err)
	}
	fmt.Println(r.Device.Name, r.Device.SMs, "SMs")
	fmt.Println(len(r.Alone), "alone arms,", len(r.Pairs), "pairs")
	// Output:
	// NVIDIA GB10 48 SMs
	// 25 alone arms, 15 pairs
}

// TestGB10Check checks the committed check record: it decodes, and it
// measured the kernel source and the CUBIN of testdata/gb10.json.
func TestGB10Check(t *testing.T) {
	data, err := os.ReadFile("testdata/gb10-check.json")
	if err != nil {
		t.Fatal(err)
	}
	c, err := bwprobe.DecodeCheck(data)
	if err != nil {
		t.Fatal(err)
	}
	first, err := os.ReadFile("testdata/gb10.json")
	if err != nil {
		t.Fatal(err)
	}
	r, err := bwprobe.DecodeRecord(first)
	if err != nil {
		t.Fatal(err)
	}
	if c.Provenance.SourceSHA256 != r.Provenance.SourceSHA256 || c.Provenance.CubinSHA256 != r.Provenance.CubinSHA256 {
		t.Errorf("check measured source %s, CUBIN %s; gb10.json %s, %s",
			c.Provenance.SourceSHA256, c.Provenance.CubinSHA256, r.Provenance.SourceSHA256, r.Provenance.CubinSHA256)
	}
	t.Logf("testdata/gb10-check.json sha256 %x", sha256.Sum256(data))
}

// TestGB10Owned checks the committed owned record: it decodes, it names
// the bw_owned source this package holds, and every arm it supersedes is
// an arm of testdata/gb10.json.
func TestGB10Owned(t *testing.T) {
	data, err := os.ReadFile("testdata/gb10-owned.json")
	if err != nil {
		t.Fatal(err)
	}
	o, err := bwprobe.DecodeOwned(data)
	if err != nil {
		t.Fatal(err)
	}
	if o.Provenance.SourceSHA256 != bwprobe.OwnedSourceSHA256() {
		t.Errorf("record measured owned source %s, package holds %s: run the probe again", o.Provenance.SourceSHA256, bwprobe.OwnedSourceSHA256())
	}
	first, err := os.ReadFile("testdata/gb10.json")
	if err != nil {
		t.Fatal(err)
	}
	r, err := bwprobe.DecodeRecord(first)
	if err != nil {
		t.Fatal(err)
	}
	arms := make(map[string]bool)
	for _, a := range r.Alone {
		arms[bwprobe.AloneName(bwprobe.Part{Work: a.Work, Restrict: a.Restrict, SMs: a.SMs})] = true
	}
	for _, p := range r.Pairs {
		arms[bwprobe.PairName(bwprobe.Part{Work: p.A.Work, SMs: p.A.SMs}, bwprobe.Part{Work: p.B.Work, SMs: p.B.SMs})] = true
	}
	if len(o.Supersedes) == 0 {
		t.Error("supersedes nothing")
	}
	for _, s := range o.Supersedes {
		if !arms[s] {
			t.Errorf("supersedes %q, which gb10.json does not hold", s)
		}
	}
	t.Logf("testdata/gb10-owned.json sha256 %x", sha256.Sum256(data))
}

// TestGB10Mix checks the committed mix record: it decodes, it names the
// sources this package holds, its verdicts are what JudgeMix gives against
// testdata/gb10-owned.json, and every arm it supersedes is an arm of
// testdata/gb10.json.
func TestGB10Mix(t *testing.T) {
	data, err := os.ReadFile("testdata/gb10-mix.json")
	if err != nil {
		t.Fatal(err)
	}
	m, err := bwprobe.DecodeMix(data)
	if err != nil {
		t.Fatal(err)
	}
	if m.Provenance.SourceSHA256 != bwprobe.MixSourceSHA256() || m.OwnedSourceSHA256 != bwprobe.OwnedSourceSHA256() {
		t.Errorf("record measured sources %s and %s, package holds %s and %s: run the probe again",
			m.Provenance.SourceSHA256, m.OwnedSourceSHA256, bwprobe.MixSourceSHA256(), bwprobe.OwnedSourceSHA256())
	}
	prior, err := os.ReadFile("testdata/gb10-owned.json")
	if err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprintf("%x", sha256.Sum256(prior)); got != m.PriorSHA256 {
		t.Errorf("record judged against owned record %s, testdata holds %s", m.PriorSHA256, got)
	}
	o, err := bwprobe.DecodeOwned(prior)
	if err != nil {
		t.Fatal(err)
	}
	if got := bwprobe.JudgeMix(m, o); !reflect.DeepEqual(got, m.Verdicts) {
		t.Errorf("JudgeMix gives\n%v\nrecord holds\n%v", got, m.Verdicts)
	}
	first, err := os.ReadFile("testdata/gb10.json")
	if err != nil {
		t.Fatal(err)
	}
	r, err := bwprobe.DecodeRecord(first)
	if err != nil {
		t.Fatal(err)
	}
	arms := make(map[string]bool)
	for _, a := range r.Alone {
		arms[bwprobe.AloneName(bwprobe.Part{Work: a.Work, Restrict: a.Restrict, SMs: a.SMs})] = true
	}
	for _, s := range m.Supersedes {
		if !arms[s] {
			t.Errorf("supersedes %q, which gb10.json does not hold as an alone arm", s)
		}
	}
	t.Logf("testdata/gb10-mix.json sha256 %x", sha256.Sum256(data))
}

// TestGB10Shape checks the committed shape record: it decodes, it names
// the sources and the preregistration this package holds, its verdicts are
// what JudgeShape gives against testdata/gb10-mix.json, and a record with
// one median moved no longer matches its verdicts.
func TestGB10Shape(t *testing.T) {
	data, err := os.ReadFile("testdata/gb10-shape.json")
	if err != nil {
		t.Fatal(err)
	}
	s, err := bwprobe.DecodeShape(data)
	if err != nil {
		t.Fatal(err)
	}
	if s.Provenance.SourceSHA256 != bwprobe.ShapeSourceSHA256() || s.MixSourceSHA256 != bwprobe.MixSourceSHA256() || s.FillSourceSHA256 != bwprobe.OwnedSourceSHA256() {
		t.Errorf("record measured sources %s, %s and %s; package holds %s, %s and %s: run the probe again",
			s.Provenance.SourceSHA256, s.MixSourceSHA256, s.FillSourceSHA256, bwprobe.ShapeSourceSHA256(), bwprobe.MixSourceSHA256(), bwprobe.OwnedSourceSHA256())
	}
	for _, f := range []struct{ path, want string }{
		{"testdata/shape-prereg.txt", s.Preregistered},
		{"testdata/gb10-mix.json", s.PriorSHA256},
		{"testdata/twostage-mem.ptx", s.TwoStage.PTXSHA256},
	} {
		b, err := os.ReadFile(f.path)
		if err != nil {
			t.Fatal(err)
		}
		if got := fmt.Sprintf("%x", sha256.Sum256(b)); got != f.want {
			t.Errorf("record names %s as %s, testdata holds %s", f.path, f.want, got)
		}
	}
	prior, err := os.ReadFile("testdata/gb10-mix.json")
	if err != nil {
		t.Fatal(err)
	}
	m, err := bwprobe.DecodeMix(prior)
	if err != nil {
		t.Fatal(err)
	}
	if got := bwprobe.JudgeShape(s, m); !reflect.DeepEqual(got, s.Verdicts) {
		t.Errorf("JudgeShape gives\n%v\nrecord holds\n%v", got, s.Verdicts)
	}
	// The check can fail: move the reported ratio at 48 SMs into the
	// other band and the recomputed verdicts must differ.
	moved := s
	moved.Ratios = slices.Clone(s.Ratios)
	for i, r := range moved.Ratios {
		if r.Of == bwprobe.RatioNarrowMix && r.SMs == s.Device.SMs {
			v := 0.93
			if bwprobe.ShapeBand(r.Ratio.Median) == "accounts" {
				v = 1.0
			}
			moved.Ratios[i].Ratio = bwprobe.Spread{Median: v, Min: v, Max: v}
		}
	}
	if reflect.DeepEqual(bwprobe.JudgeShape(moved, m), s.Verdicts) {
		t.Error("a record with its 48-SM ratio moved still matches its verdicts")
	}
	t.Logf("testdata/gb10-shape.json sha256 %x", sha256.Sum256(data))
}

// TestGB10WMix checks the committed write-mix record: it decodes, names
// the sources, preregistration and prior this package holds, and its
// verdicts are what JudgeWMix gives; moving one ratio changes them.
func TestGB10WMix(t *testing.T) {
	data, err := os.ReadFile("testdata/gb10-wmix.json")
	if err != nil {
		t.Fatal(err)
	}
	w, err := bwprobe.DecodeWMix(data)
	if err != nil {
		t.Fatal(err)
	}
	if w.Provenance.SourceSHA256 != bwprobe.WMixSourceSHA256() || w.MixSourceSHA256 != bwprobe.MixSourceSHA256() || w.OwnedSourceSHA256 != bwprobe.OwnedSourceSHA256() {
		t.Errorf("record measured sources %s, %s and %s; package holds %s, %s and %s: run the probe again",
			w.Provenance.SourceSHA256, w.MixSourceSHA256, w.OwnedSourceSHA256, bwprobe.WMixSourceSHA256(), bwprobe.MixSourceSHA256(), bwprobe.OwnedSourceSHA256())
	}
	for _, f := range []struct{ path, want string }{
		{"testdata/wmix-prereg.txt", w.Preregistered},
		{"testdata/gb10-mix.json", w.PriorSHA256},
	} {
		b, err := os.ReadFile(f.path)
		if err != nil {
			t.Fatal(err)
		}
		if got := fmt.Sprintf("%x", sha256.Sum256(b)); got != f.want {
			t.Errorf("record names %s as %s, testdata holds %s", f.path, f.want, got)
		}
	}
	prior, err := os.ReadFile("testdata/gb10-mix.json")
	if err != nil {
		t.Fatal(err)
	}
	m, err := bwprobe.DecodeMix(prior)
	if err != nil {
		t.Fatal(err)
	}
	if got := bwprobe.JudgeWMix(w, m); !reflect.DeepEqual(got, w.Verdicts) {
		t.Errorf("JudgeWMix gives\n%v\nrecord holds\n%v", got, w.Verdicts)
	}
	// The check can fail: move the reference ratio of w3 at 48 SMs into
	// another band and the recomputed verdicts must differ.
	moved := w
	moved.Ratios = slices.Clone(w.Ratios)
	for i, r := range moved.Ratios {
		if r.Of == bwprobe.WMixWork(bwprobe.WMixApart, bwprobe.WMixControlFrac) && r.Basis == bwprobe.BasisReference && r.SMs == w.Device.SMs {
			v := 1.2
			if bwprobe.WMixBandOf(r.Ratio) != "agrees" {
				v = 1.0
			}
			moved.Ratios[i].Ratio = bwprobe.Spread{Median: v, Min: v, Max: v}
		}
	}
	if reflect.DeepEqual(bwprobe.JudgeWMix(moved, m), w.Verdicts) {
		t.Error("a record with its 48-SM w3 ratio moved still matches its verdicts")
	}
	t.Logf("testdata/gb10-wmix.json sha256 %x", sha256.Sum256(data))
}
