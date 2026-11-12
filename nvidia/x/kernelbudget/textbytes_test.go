package kernelbudget

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
)

// A stage is a part of a kernel that runs on its own range of blocks,
// such as one stage of a megakernel, and the text bytes it executes each
// step. The figures come from whoever measured them (line info against
// the stage's code span, or PC samples by stage); source says which.
type stage struct {
	entry  string // the kernel, as its kernel row names it
	name   string
	first  int // first block
	blocks int // number of blocks
	text   int // distinct text bytes the stage executes per step
	source string
}

// An icacheDevice is what one device's instruction cache shares, as
// measured: the groups of SMs that share one cache, the SM each block of
// a launch lands on, and the knee of one group.
type icacheDevice struct {
	Device string   `json:"device"`
	Archs  []string `json:"archs"`  // the targets that run on it
	Source string   `json:"source"` // the measurement
	SMs    int      `json:"sms"`

	// Groups are the disjoint sets of SMs that share an instruction
	// cache.
	Groups [][]int `json:"groups"`

	// BlockOrder is the SM block b of a launch runs on: BlockOrder[b %
	// len(BlockOrder)].
	BlockOrder []int `json:"block_order"`

	// Knee is the largest text one group was measured running at full
	// speed, and the smallest measured paying the penalty.
	Knee struct {
		Clean     int `json:"clean"`
		Penalized int `json:"penalized"`
	} `json:"knee"`
}

// icachePath is the record of the devices whose instruction cache
// sharing has been measured. A target no device lists has no measured
// sharing, and stage rows are not judged there; nothing is borrowed from
// another device.
const icachePath = "testdata/icache.json"

// readICache reads and checks the device records at path.
func readICache(path string) ([]icacheDevice, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var devs []icacheDevice
	if err := json.Unmarshal(data, &devs); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	for _, d := range devs {
		if err := d.check(); err != nil {
			return nil, fmt.Errorf("%s: %s: %w", path, d.Device, err)
		}
	}
	return devs, nil
}

// check reports whether d's groups partition its SMs, its block order is
// a permutation of them and its knee is a measured pair.
func (d *icacheDevice) check() error {
	seen := make([]bool, d.SMs)
	for _, g := range d.Groups {
		for _, sm := range g {
			if sm < 0 || sm >= d.SMs || seen[sm] {
				return fmt.Errorf("groups are not a partition of %d SMs at SM %d", d.SMs, sm)
			}
			seen[sm] = true
		}
	}
	if slices.Contains(seen, false) {
		return fmt.Errorf("groups do not cover all %d SMs", d.SMs)
	}
	order := slices.Clone(d.BlockOrder)
	slices.Sort(order)
	for i, sm := range order {
		if sm != i || len(order) != d.SMs {
			return fmt.Errorf("block order is not a permutation of the %d SMs", d.SMs)
		}
	}
	if d.Knee.Clean <= 0 || d.Knee.Penalized <= d.Knee.Clean {
		return fmt.Errorf("knee clean %d, penalized %d", d.Knee.Clean, d.Knee.Penalized)
	}
	return nil
}

// group returns the group block b runs in.
func (d *icacheDevice) group(b int) int {
	sm := d.BlockOrder[b%len(d.BlockOrder)]
	for i, g := range d.Groups {
		if slices.Contains(g, sm) {
			return i
		}
	}
	panic("unreachable: checked partition")
}

// A stageProblem is a refusal of a kernel's stages.
type stageProblem struct {
	entry, msg string
}

// checkStages judges stages on arch against the device of devs that runs
// arch, if any: each SM group's stages together may execute at most the
// group's clean knee of distinct text per step. Each stage's text is
// counted as distinct from the others'.
func checkStages(stages []stage, arch string, devs []icacheDevice) []stageProblem {
	i := slices.IndexFunc(devs, func(d icacheDevice) bool { return slices.Contains(d.Archs, arch) })
	if i < 0 {
		return nil
	}
	d := &devs[i]
	var ps []stageProblem
	byEntry := make(map[string][]stage)
	for _, s := range stages {
		if s.first < 0 || s.blocks <= 0 || s.text <= 0 || s.source == "" {
			ps = append(ps, stageProblem{s.entry, fmt.Sprintf("stage %s: first block %d, %d blocks, %d text bytes, source %q: want a block range, text and a source", s.name, s.first, s.blocks, s.text, s.source)})
			continue
		}
		byEntry[s.entry] = append(byEntry[s.entry], s)
	}
	for _, entry := range sortedKeys(byEntry) {
		ss := byEntry[entry]
		for j, a := range ss {
			for _, b := range ss[:j] {
				if a.first < b.first+b.blocks && b.first < a.first+a.blocks {
					ps = append(ps, stageProblem{entry, fmt.Sprintf("stages %s and %s overlap in blocks", b.name, a.name)})
				}
			}
		}
		text := make([]int, len(d.Groups))
		names := make([][]string, len(d.Groups))
		for _, s := range ss {
			in := make([]bool, len(d.Groups))
			for b := s.first; b < s.first+s.blocks; b++ {
				in[d.group(b)] = true
			}
			for g := range in {
				if in[g] {
					text[g] += s.text
					names[g] = append(names[g], s.name)
				}
			}
		}
		for g, n := range text {
			if n > d.Knee.Clean {
				ps = append(ps, stageProblem{entry, fmt.Sprintf("SM group %d of %s (SMs %v) executes %d distinct text bytes per step in stages %s, above %d, the most measured clean (%d paid the penalty)",
					g, d.Device, d.Groups[g], n, strings.Join(names[g], ", "), d.Knee.Clean, d.Knee.Penalized)})
			}
		}
	}
	return ps
}

var textReport = flag.Bool("text-report", false, "log the entry functions of the census with more than 64 KiB of text, by target")

// TestTextBytesReport logs, with -text-report, every entry function the
// census records with more than 64 KiB of text, by target, largest first.
// Whole-kernel text over a device's knee is a flag to look, not a cost:
// what fills a shared instruction cache is the text one SM group executes.
func TestTextBytesReport(t *testing.T) {
	if !*textReport {
		t.Skip("run with -text-report")
	}
	_, recs, err := readCensus(*censusPath)
	if err != nil {
		t.Fatal(err)
	}
	type row struct {
		arch, unit, fn string
		bytes          int
	}
	var rows []row
	entries := 0
	for _, r := range recs {
		for _, fn := range entryNames(r) {
			entries++
			if n := r.Text[fn]; n > 64<<10 {
				rows = append(rows, row{r.Arch, r.Unit, fn, n})
			}
		}
	}
	slices.SortFunc(rows, func(a, b row) int {
		if c := strings.Compare(a.arch, b.arch); c != 0 {
			return c
		}
		return b.bytes - a.bytes
	})
	var b strings.Builder
	fmt.Fprintf(&b, "%d entry functions in %d records; %d with more than 64 KiB of text\n", entries, len(recs), len(rows))
	fmt.Fprintf(&b, "%-8s %9s %5s  %s\n", "arch", "text KiB", "over", "unit  function")
	for _, r := range rows {
		over := "64"
		switch {
		case r.bytes > 128<<10:
			over = "128"
		case r.bytes > 96<<10:
			over = "96"
		}
		fmt.Fprintf(&b, "%-8s %9.1f %5s  %s  %s\n", r.arch, float64(r.bytes)/1024, over, r.unit, r.fn)
	}
	t.Log("\n" + b.String())
}

// entryNames returns the entry functions ptxas reports in r.
func entryNames(r *record) []string {
	var fns []string
	for _, l := range r.PTXAS {
		if _, rest, ok := strings.Cut(l, "Compiling entry function '"); ok {
			if fn, _, ok := strings.Cut(rest, "'"); ok {
				fns = append(fns, fn)
			}
		}
	}
	return fns
}

// TestCheckStages checks the per-group judgment against the GB10 record:
// blocks 12k..12k+11 run in one group, so stages on whole runs of 12 are
// judged apart and a stage on a range that crosses runs adds its text to
// each group it reaches.
func TestCheckStages(t *testing.T) {
	devs, err := readICache(icachePath)
	if err != nil {
		t.Fatal(err)
	}
	const kb = 1024
	st := func(name string, first, blocks, text int) stage {
		return stage{entry: "mega", name: name, first: first, blocks: blocks, text: text, source: "test"}
	}
	tests := []struct {
		name   string
		arch   string
		stages []stage
		want   []string // substrings, one per problem
	}{
		{"one group each", sm121a, []stage{st("a", 0, 12, 100*kb), st("b", 12, 12, 100*kb), st("c", 24, 12, 100*kb), st("d", 36, 12, 100*kb)}, nil},
		{"two stages share a group", sm121a, []stage{st("a", 0, 6, 100*kb), st("b", 6, 6, 100*kb)}, []string{"SM group 0 of NVIDIA GB10"}},
		{"overlapping ranges", sm121a, []stage{st("a", 0, 12, 100*kb), st("b", 6, 12, 20*kb)}, []string{"overlap"}},
		{"crossing stage adds to both", sm121a, []stage{st("a", 0, 6, 60*kb), st("b", 18, 6, 60*kb), st("c", 6, 12, 70*kb)}, []string{"SM group 0", "SM group 1"}},
		{"under the knee", sm121a, []stage{st("a", 0, 6, 63*kb), st("b", 6, 6, 63*kb)}, nil},
		{"over by the clean knee", sm121a, []stage{st("a", 0, 6, 64*kb), st("b", 6, 6, 129024-64*kb+1)}, []string{"129024"}},
		{"wraps every 48 blocks", sm121a, []stage{st("a", 0, 12, 100*kb), st("b", 48, 12, 100*kb)}, []string{"SM group 0"}},
		{"sm_121 is the same device", "sm_121", []stage{st("a", 0, 6, 100*kb), st("b", 6, 6, 100*kb)}, []string{"SM group 0"}},
		{"no knee measured", sm90a, []stage{st("a", 0, 6, 100*kb), st("b", 6, 6, 100*kb)}, nil},
		{"no source", sm121a, []stage{{entry: "mega", name: "a", blocks: 12, text: kb}}, []string{"want a block range, text and a source"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ps := checkStages(tt.stages, tt.arch, devs)
			if len(ps) != len(tt.want) {
				t.Fatalf("checkStages = %q, want %d problems containing %q", ps, len(tt.want), tt.want)
			}
			for i, w := range tt.want {
				if !strings.Contains(ps[i].msg, w) {
					t.Errorf("problem %d = %q, want it to contain %q", i, ps[i].msg, w)
				}
			}
		})
	}
}

// TestCheckUnitNoTextBytes checks that a census row without text bytes is
// an error, not a pass: the census in testdata has them for every row, so
// only this test exercises the check.
func TestCheckUnitNoTextBytes(t *testing.T) {
	h, recs, err := readCensus(*censusPath)
	if err != nil {
		t.Fatal(err)
	}
	const name, arch = "cudamega/llama-decode", sm121a
	i := slices.IndexFunc(units(), func(u unit) bool { return u.name == name })
	if i < 0 {
		t.Fatalf("no unit %s", name)
	}
	r := recs[name+"@"+arch]
	if r == nil || len(r.Text) == 0 {
		t.Fatalf("census has no text bytes for %s@%s to remove", name, arch)
	}
	stripped := *r
	stripped.Text = nil
	for _, tt := range []struct {
		name string
		r    *record
		want bool
	}{
		{"with text bytes", r, false},
		{"without text bytes", &stripped, true},
	} {
		errs := check(t, h, tt.r, units()[i], arch)
		got := slices.ContainsFunc(errs, func(e string) bool { return strings.Contains(e, "census records no text bytes") })
		if got != tt.want {
			t.Errorf("%s: no-text-bytes error = %v, want %v; errors %q", tt.name, got, tt.want, errs)
		}
	}
}
