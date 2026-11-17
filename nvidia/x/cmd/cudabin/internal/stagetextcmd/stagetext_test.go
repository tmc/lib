package stagetextcmd

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"maps"
	"os"
	"os/exec"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudatool"
)

var update = flag.Bool("update", false, "rewrite testdata/fixture.lst and fixture.json with the installed toolkit")

// The fixture: testdata/fixture.cu, its cases split by fixtureSpecs, as
// nvcc -cubin -arch=sm_121a -lineinfo and nvdisasm -gi -c (CUDA 13.5)
// listed it. fixture.json holds the sizes of its .text sections.
var fixtureSpecs = []spec{
	{Unit: "fixture", Arch: "sm_121a", Entry: "fixture_stages", Cuts: []cut{
		{Stage: "entry", At: `__global__ void fixture_stages\(`},
		{Stage: "scale", At: `// Stage 1:`, First: 0, Blocks: 12},
		{Stage: "rotate", At: `// Stage 2:`, First: 12, Blocks: 12, Lines: []cut{{Stage: "sinf line", At: `sinf\(`}}},
	}},
	{Unit: "fixture", Arch: "sm_121a", Entry: "fixture_cases", Cases: &cases{Match: `FIXTURE_CASE\((\d+)\)`, Variant: "m=%s", Shared: "shared"}},
}

func fixture(t *testing.T) (src []byte, orig []int) {
	t.Helper()
	data, err := os.ReadFile("testdata/fixture.cu")
	if err != nil {
		t.Fatal(err)
	}
	return splitCases(data, regexp.MustCompile(fixtureSpecs[1].Cases.Match))
}

// A fixtureRecord is testdata/fixture.json: the toolkit that listed the
// fixture and the sizes of its .text sections.
type fixtureRecord struct {
	Toolkit string         `json:"toolkit"` // nvcc --version's release line
	Text    map[string]int `json:"text"`
}

func readFixtureRecord(t *testing.T) fixtureRecord {
	t.Helper()
	data, err := os.ReadFile("testdata/fixture.json")
	if err != nil {
		t.Fatal(err)
	}
	var r fixtureRecord
	if err := json.Unmarshal(data, &r); err != nil {
		t.Fatal(err)
	}
	return r
}

// fixtureRows cuts a listing of the fixture by fixtureSpecs.
func fixtureRows(t *testing.T, lst []byte, text map[string]int) map[string]int {
	t.Helper()
	src, orig := fixture(t)
	by, err := attribute(bytes.NewReader(lst))
	if err != nil {
		t.Fatal(err)
	}
	cr := censusRow{Unit: "fixture", Arch: "sm_121a", Source: "test", Text: text}
	got := make(map[string]int)
	for _, s := range fixtureSpecs {
		rows, err := cutRows(s, "fixture.cu", src, orig, by[s.Entry], text[s.Entry], cr)
		if err != nil {
			t.Fatalf("%s: %v", s.Entry, err)
		}
		for _, r := range rows {
			got[r.Variant+" "+r.Stage] = r.Text
		}
	}
	return got
}

// wantFixtureRows are the fixture rows that must have code. Case 1
// multiplies by 1, which compiles to nothing, so it has no row.
var wantFixtureRows = []string{" entry", " scale", " rotate", " sinf line", "m=2 case m=2", "m=4 case m=4", " shared"}

func checkFixtureRows(t *testing.T, stages map[string]int) {
	t.Helper()
	for _, k := range wantFixtureRows {
		if stages[k] <= 0 {
			t.Errorf("row %q has %d bytes, want some; rows %v", k, stages[k], stages)
		}
	}
	if len(stages) != len(wantFixtureRows) {
		t.Errorf("rows %v, want only %q", stages, wantFixtureRows)
	}
}

// TestFixture cuts the recorded listing of the fixture: every byte lands
// on a line of the kernel body, the helper's code on the line that calls
// it, and the rows add up to each section.
func TestFixture(t *testing.T) {
	lst, err := os.ReadFile("testdata/fixture.lst")
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range strings.Split(string(lst), "\n") {
		if strings.Contains(l, "//## File") && !strings.Contains(l, `"fixture.cu"`) {
			t.Fatalf("listing names a file other than fixture.cu: %s", l)
		}
	}
	checkFixtureRows(t, fixtureRows(t, lst, readFixtureRecord(t).Text))
}

// TestFixtureCompile compiles the fixture with the installed toolkit and
// cuts it as the recording is cut. Under the recording's toolkit the
// listing must be the recorded one; -update records it.
func TestFixtureCompile(t *testing.T) {
	nvcc, err := cudatool.LookTool("nvcc", "")
	if err != nil {
		t.Skipf("NOT COMPUTED: no nvcc (%v); the recorded listing is unchecked against a toolkit", err)
	}
	out, err := exec.Command(nvcc, "--version").Output()
	if err != nil {
		t.Fatal(err)
	}
	var toolkit string
	for _, l := range strings.Split(string(out), "\n") {
		if strings.Contains(l, "release") {
			toolkit = strings.TrimSpace(l)
		}
	}
	src, _ := fixture(t)
	c := &compiler{}
	text, lst, err := c.listing(context.Background(), "fixture", src, "sm_121a", nil)
	if err != nil {
		t.Fatal(err)
	}
	checkFixtureRows(t, fixtureRows(t, lst, text))
	if *update {
		rec := fixtureRecord{Toolkit: toolkit, Text: map[string]int{"fixture_stages": text["fixture_stages"], "fixture_cases": text["fixture_cases"]}}
		data, err := json.MarshalIndent(rec, "", "\t")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile("testdata/fixture.json", append(data, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile("testdata/fixture.lst", lst, 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	rec := readFixtureRecord(t)
	if toolkit != rec.Toolkit {
		t.Logf("toolkit %q, recorded %q: rows checked, listing not compared", toolkit, rec.Toolkit)
		return
	}
	want, err := os.ReadFile("testdata/fixture.lst")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(lst, want) {
		t.Errorf("listing differs from testdata/fixture.lst under the recording toolkit %s", toolkit)
	}
}

func TestSplitCases(t *testing.T) {
	re := regexp.MustCompile(`C\((\d+)\)`)
	src := "a\n  C(1) C(2)\tC(3)\nb C(4)\nC(5)\n"
	got, orig := splitCases([]byte(src), re)
	want := "a\n  C(1) \nC(2)\t\nC(3)\nb C(4)\nC(5)\n"
	if string(got) != want {
		t.Errorf("splitCases = %q, want %q", got, want)
	}
	if w := []int{1, 2, 2, 2, 3, 4}; !slices.Equal(orig, w) {
		t.Errorf("orig = %v, want %v", orig, w)
	}
}

func TestAttribute(t *testing.T) {
	lst := `	.section	.text.k,"ax",@progbits
        /*0000*/                   MOV R1, c[0x0][0x28] ;
	//## File "/x/k.cu", line 7
        /*0010*/                   S2R R0, SR_TID.X ;
	//## File "/x/k.cu", line 3 inlined at "/x/k.cu", line 9 inlined at "/x/k.cu", line 12
        /*0020*/                   FADD R0, R0, R0 ;
.L_x_0:
        /*0030*/                   EXIT ;
	.section	.text.other,"ax",@progbits
        /*0000*/                   EXIT ;
`
	by, err := attribute(strings.NewReader(lst))
	if err != nil {
		t.Fatal(err)
	}
	want := map[line]int{{"", 0}: 16, {"k.cu", 7}: 16, {"k.cu", 12}: 32}
	if len(by["k"]) != len(want) {
		t.Errorf("k: %v, want %v", by["k"], want)
	}
	for l, n := range want {
		if by["k"][l] != n {
			t.Errorf("k %v: %d bytes, want %d", l, by["k"][l], n)
		}
	}
	if by["other"][line{}] != 16 {
		t.Errorf("other: %v, want 16 bytes at no line", by["other"])
	}
}

// TestCutRows checks cutting against made-up line bytes.
func TestCutRows(t *testing.T) {
	src := []byte("hdr\nkern(\nA:\nx\nB:\ny sinf\nz\n")
	at := func(m map[int]int) map[line]int {
		b := make(map[line]int)
		for n, v := range m {
			b[line{"k.cu", n}] = v
		}
		return b
	}
	s := spec{Unit: "u", Arch: "sm_121a", Entry: "k", Cuts: []cut{
		{Stage: "entry", At: `kern\(`},
		{Stage: "a", At: `^A:`},
		{Stage: "b", At: `^B:`, Lines: []cut{{Stage: "sinf", At: `sinf`}}},
	}}
	cr := func(n int) censusRow { return censusRow{Source: "abc", Text: map[string]int{"k": n}} }
	rows, err := cutRows(s, "k.cu", src, nil, at(map[int]int{2: 16, 4: 32, 6: 48, 7: 16}), 112, cr(112))
	if err != nil {
		t.Fatal(err)
	}
	got := make(map[string]int)
	for _, r := range rows {
		got[r.Stage] = r.Text
	}
	if want := map[string]int{"entry": 16, "a": 32, "b": 16, "sinf": 48}; !maps.Equal(got, want) {
		t.Errorf("rows %v, want %v", got, want)
	}
	for _, tt := range []struct {
		name    string
		bytesAt map[line]int
		section int
		census  int
		want    string
	}{
		{"before the first stage", at(map[int]int{1: 16, 4: 16}), 32, 32, "before the first stage"},
		{"other file", map[line]int{{"h.cuh", 3}: 16}, 16, 16, "outside k.cu"},
		{"no line", map[line]int{{}: 16}, 16, 16, "outside k.cu"},
		{"section differs", at(map[int]int{4: 16}), 32, 32, "listing has 16 bytes"},
		{"census differs", at(map[int]int{4: 16}), 16, 32, "the census 32"},
	} {
		_, err := cutRows(s, "k.cu", src, nil, tt.bytesAt, tt.section, cr(tt.census))
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: err = %v, want one containing %q", tt.name, err, tt.want)
		}
	}
	missing := s
	missing.Cuts = append(slices.Clone(s.Cuts), cut{Stage: "c", At: `^C:`})
	if _, err := cutRows(missing, "k.cu", src, nil, at(map[int]int{4: 16}), 16, cr(16)); err == nil || !strings.Contains(err.Error(), "no line at or after") {
		t.Errorf("missing cut: err = %v", err)
	}
}
