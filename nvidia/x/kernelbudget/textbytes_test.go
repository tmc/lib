package kernelbudget

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
)

// A stage is the text bytes one part of a kernel executes per step on
// one target, as whoever reported it derived or measured them: a stage of
// a megakernel, the code one switch case instantiates, or the code all
// cases share. The rows are in testdata/stages.json.
type stage struct {
	Unit  string `json:"unit"`
	Arch  string `json:"arch"`
	Entry string `json:"entry"` // the function, as the census names it

	// Variant, if not empty, names one of several bodies only one of
	// which runs in a step, such as "m=4" of a kernel that switches on
	// its row count. A row with no variant runs in every step.
	Variant string `json:"variant,omitempty"`

	Stage string `json:"stage"`

	// First and Blocks are the block range the stage runs on. Blocks
	// zero means every block, the only form a cooperative unit's rows
	// take.
	First  int `json:"first,omitempty"`
	Blocks int `json:"blocks,omitempty"`

	Text int `json:"text"`

	// Measured reports that Text was measured executing (PC samples by
	// stage); otherwise it is derived (line info), an upper bound. An
	// entry function with any measured row is judged by those rows
	// alone.
	Measured bool   `json:"measured,omitempty"`
	Source   string `json:"source"`
}

// stagesPath is the stage rows, for the units that have them.
const stagesPath = "testdata/stages.json"

// readStages reads the stage rows at path, by unit.
func readStages(path string) (map[string][]stage, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var rows []stage
	if err := json.Unmarshal(data, &rows); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	m := make(map[string][]stage)
	for _, s := range rows {
		m[s.Unit] = append(m[s.Unit], s)
	}
	return m, nil
}

// censusStages reads stagesPath once.
var censusStages = sync.OnceValues(func() (map[string][]stage, error) { return readStages(stagesPath) })

// checkStageRows reports what is wrong with unit u's stage rows on arch,
// given the census's text bytes for it: a row must name a compiled
// function, a stage, a source and a block range the unit's kind allows,
// and one function's rows of one kind may not overlap in blocks within a
// step or add up to more text than the function has.
func checkStageRows(rows []stage, u unit, arch string, text map[string]int) []string {
	var errs []string
	sum := make(map[string]int) // by entry and kind
	for _, s := range rows {
		if s.Arch != arch {
			continue
		}
		where := fmt.Sprintf("stage row %s %s %s", s.Entry, s.Variant, s.Stage)
		switch {
		case s.Stage == "" || s.Source == "" || s.Text <= 0:
			errs = append(errs, fmt.Sprintf("%s: %d text bytes, source %q: want a stage, text and a source", where, s.Text, s.Source))
		case s.First < 0 || s.Blocks < 0 || s.Blocks == 0 && s.First != 0:
			errs = append(errs, fmt.Sprintf("%s: first block %d, %d blocks: want a block range, or none for every block", where, s.First, s.Blocks))
		case u.cooperative && s.Blocks != 0:
			errs = append(errs, fmt.Sprintf("%s: block range in a cooperative unit, whose every block runs every stage", where))
		}
		n, ok := text[s.Entry]
		if !ok {
			errs = append(errs, fmt.Sprintf("%s: census records no text bytes for %s", where, s.Entry))
			continue
		}
		key := fmt.Sprint(s.Entry, s.Measured)
		sum[key] += s.Text
		if sum[key] > n {
			errs = append(errs, fmt.Sprintf("%s: rows of %s add up to %d text bytes, more than its %d", where, s.Entry, sum[key], n))
		}
	}
	for j, a := range rows {
		for _, b := range rows[:j] {
			if a.Arch != arch || b.Arch != arch || a.Entry != b.Entry || a.Measured != b.Measured || a.Blocks == 0 || b.Blocks == 0 {
				continue
			}
			if a.Variant != b.Variant && a.Variant != "" && b.Variant != "" {
				continue
			}
			if a.First < b.First+b.Blocks && b.First < a.First+a.Blocks {
				errs = append(errs, fmt.Sprintf("stage rows %s %s and %s overlap in blocks", a.Entry, b.Stage, a.Stage))
			}
		}
	}
	return errs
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

// groups returns the groups the blocks of s run in: all of them if s
// runs on every block or on blocks past the first wave, whose placement
// was not measured.
func (d *icacheDevice) groups(s stage) []bool {
	in := make([]bool, len(d.Groups))
	if s.Blocks == 0 || s.First+s.Blocks > len(d.BlockOrder) {
		for g := range in {
			in[g] = true
		}
		return in
	}
	for b := s.First; b < s.First+s.Blocks; b++ {
		sm := d.BlockOrder[b]
		for g, sms := range d.Groups {
			if slices.Contains(sms, sm) {
				in[g] = true
			}
		}
	}
	return in
}

// A body is the text each SM group executes in one step of one function:
// one variant's rows and the rows every variant shares.
type body struct {
	entry, variant string
	measured       bool
	text           []int      // by group
	stages         [][]string // by group
}

// bodies returns the per-step bodies of rows on arch, judged against the
// device of devs that runs arch, and that device; none if no device does.
// Each stage's text is counted as distinct from the others'.
func bodies(rows []stage, arch string, devs []icacheDevice) ([]body, *icacheDevice) {
	i := slices.IndexFunc(devs, func(d icacheDevice) bool { return slices.Contains(d.Archs, arch) })
	if i < 0 {
		return nil, nil
	}
	d := &devs[i]
	byEntry := make(map[string][]stage)
	for _, s := range rows {
		if s.Arch == arch {
			byEntry[s.Entry] = append(byEntry[s.Entry], s)
		}
	}
	var out []body
	for _, entry := range sortedKeys(byEntry) {
		ss := byEntry[entry]
		measured := slices.ContainsFunc(ss, func(s stage) bool { return s.Measured })
		ss = slices.DeleteFunc(ss, func(s stage) bool { return s.Measured != measured })
		var variants []string
		for _, s := range ss {
			if s.Variant != "" && !slices.Contains(variants, s.Variant) {
				variants = append(variants, s.Variant)
			}
		}
		if variants == nil {
			variants = []string{""}
		}
		for _, v := range variants {
			b := body{entry: entry, variant: v, measured: measured, text: make([]int, len(d.Groups)), stages: make([][]string, len(d.Groups))}
			for _, s := range ss {
				if s.Variant != "" && s.Variant != v {
					continue
				}
				for g, in := range d.groups(s) {
					if in {
						b.text[g] += s.Text
						b.stages[g] = append(b.stages[g], s.Stage)
					}
				}
			}
			out = append(out, b)
		}
	}
	return out, d
}

// overKnee returns a line for each body whose groups execute more text
// than the device's clean knee, one per distinct set of stages.
func overKnee(bs []body, d *icacheDevice) []string {
	var lines []string
	for _, b := range bs {
		kind := "derived upper bound"
		if b.measured {
			kind = "measured"
		}
		name := b.entry
		if b.variant != "" {
			name += " " + b.variant
		}
		var done []int
		for g, n := range b.text {
			if n <= d.Knee.Clean || slices.Contains(done, g) {
				continue
			}
			same := []string{fmt.Sprint(g)}
			for h := g + 1; h < len(b.text); h++ {
				if b.text[h] == n && slices.Equal(b.stages[h], b.stages[g]) {
					same = append(same, fmt.Sprint(h))
					done = append(done, h)
				}
			}
			lines = append(lines, fmt.Sprintf("%s: SM groups %s of %s each execute %d text bytes per step (%s; %.2fx the %d measured clean) in %s",
				name, strings.Join(same, ","), d.Device, n, kind, float64(n)/float64(d.Knee.Clean), d.Knee.Clean, strings.Join(b.stages[g], ", ")))
		}
	}
	return lines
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
	devs, err := readICache(icachePath)
	if err != nil {
		t.Fatal(err)
	}
	stages, err := censusStages()
	if err != nil {
		t.Fatal(err)
	}
	fmt.Fprintf(&b, "\nper-step text by SM group, from %s, against %s; a report, not a gate: the time cost of crossing the knee in these kernels has not been measured\n", stagesPath, icachePath)
	for _, name := range sortedKeys(stages) {
		archs := make(map[string]bool)
		for _, s := range stages[name] {
			archs[s.Arch] = true
		}
		for _, arch := range sortedKeys(archs) {
			bs, d := bodies(stages[name], arch, devs)
			if d == nil {
				fmt.Fprintf(&b, "%s %s: no device record; not judged\n", name, arch)
				continue
			}
			over := overKnee(bs, d)
			fmt.Fprintf(&b, "%s %s: %d of %d per-step bodies over the knee\n", name, arch, countBodies(over), len(bs))
			for _, l := range over {
				fmt.Fprintf(&b, "\t%s\n", l)
			}
		}
	}
	t.Log("\n" + b.String())
}

// countBodies returns the number of distinct bodies in overKnee's lines.
func countBodies(lines []string) int {
	seen := make(map[string]bool)
	for _, l := range lines {
		name, _, _ := strings.Cut(l, ": SM groups")
		seen[name] = true
	}
	return len(seen)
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
// blocks 12k..12k+11 of the first wave run in one group, so stages on
// whole runs of 12 are judged apart, a stage that crosses runs adds its
// text to each group it reaches, and one past the first wave or on every
// block adds it to all of them.
func TestCheckStages(t *testing.T) {
	devs, err := readICache(icachePath)
	if err != nil {
		t.Fatal(err)
	}
	const kb = 1024
	st := func(name string, first, blocks, text int) stage {
		return stage{Arch: sm121a, Entry: "mega", Stage: name, First: first, Blocks: blocks, Text: text, Source: "test"}
	}
	m := func(v string, text int) stage {
		s := st("case "+v, 0, 0, text)
		s.Variant = v
		return s
	}
	measured := func(s stage) stage { s.Measured = true; return s }
	arch := func(a string, ss ...stage) []stage {
		for i := range ss {
			ss[i].Arch = a
		}
		return ss
	}
	tests := []struct {
		name   string
		stages []stage
		want   []string // substrings, one per group over the knee
	}{
		{"one group each", []stage{st("a", 0, 12, 100*kb), st("b", 12, 12, 100*kb), st("c", 24, 12, 100*kb), st("d", 36, 12, 100*kb)}, nil},
		{"two stages share a group", []stage{st("a", 0, 6, 100*kb), st("b", 6, 6, 100*kb)}, []string{"SM groups 0 of NVIDIA GB10"}},
		{"crossing stage adds to both", []stage{st("a", 0, 6, 60*kb), st("b", 18, 6, 60*kb), st("c", 6, 12, 70*kb)}, []string{"SM groups 0 ", "SM groups 1 "}},
		{"under the knee", []stage{st("a", 0, 6, 63*kb), st("b", 6, 6, 63*kb)}, nil},
		{"over by one byte", []stage{st("a", 0, 6, 64*kb), st("b", 6, 6, 129024-64*kb+1)}, []string{"129024"}},
		{"past the first wave counts everywhere", []stage{st("a", 0, 12, 100*kb), st("b", 48, 12, 100*kb)}, []string{"SM groups 0 "}},
		{"every block counts everywhere", []stage{st("a", 0, 0, 70*kb), st("b", 0, 0, 70*kb)}, []string{"SM groups 0,1,2,3 "}},
		{"variants are judged apart", []stage{st("shared", 0, 0, 13*kb), m("m=1", 100*kb), m("m=4", 120*kb)}, []string{"mega m=4: SM groups 0,1,2,3 "}},
		{"measured rows win", []stage{st("a", 0, 0, 200*kb), measured(st("a", 0, 0, 100*kb))}, nil},
		{"derived rows when none is measured", []stage{st("a", 0, 0, 200*kb)}, []string{"derived upper bound"}},
		{"sm_121 is the same device", arch("sm_121", st("a", 0, 6, 100*kb), st("b", 6, 6, 100*kb)), []string{"SM groups 0 "}},
		{"no knee measured", arch(sm90a, st("a", 0, 6, 100*kb), st("b", 6, 6, 100*kb)), nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			bs, d := bodies(tt.stages, tt.stages[0].Arch, devs)
			var got []string
			if d != nil {
				got = overKnee(bs, d)
			}
			if len(got) != len(tt.want) {
				t.Fatalf("overKnee = %q, want %d lines containing %q", got, len(tt.want), tt.want)
			}
			for i, w := range tt.want {
				if !strings.Contains(got[i], w) {
					t.Errorf("line %d = %q, want it to contain %q", i, got[i], w)
				}
			}
		})
	}
}

// TestCheckStageRows checks that malformed stage rows are errors.
func TestCheckStageRows(t *testing.T) {
	text := map[string]int{"mega": 1000}
	ok := stage{Arch: sm121a, Entry: "mega", Stage: "a", Text: 100, Source: "test"}
	with := func(f func(*stage)) stage { s := ok; f(&s); return s }
	tests := []struct {
		name string
		coop bool
		rows []stage
		want []string
	}{
		{"good", false, []stage{ok, with(func(s *stage) { s.First, s.Blocks = 0, 12 })}, nil},
		{"good cooperative", true, []stage{ok}, nil},
		{"no source", false, []stage{with(func(s *stage) { s.Source = "" })}, []string{"want a stage, text and a source"}},
		{"no text", false, []stage{with(func(s *stage) { s.Text = 0 })}, []string{"want a stage, text and a source"}},
		{"first without blocks", false, []stage{with(func(s *stage) { s.First = 4 })}, []string{"want a block range"}},
		{"range in a cooperative unit", true, []stage{with(func(s *stage) { s.Blocks = 12 })}, []string{"cooperative unit"}},
		{"unknown function", false, []stage{with(func(s *stage) { s.Entry = "other" })}, []string{"census records no text bytes for other"}},
		{"more than the function", false, []stage{with(func(s *stage) { s.Text = 600 }), with(func(s *stage) { s.Text = 600 })}, []string{"more than its 1000"}},
		{"kinds add up apart", false, []stage{with(func(s *stage) { s.Text = 600 }), with(func(s *stage) { s.Text = 600; s.Measured = true })}, nil},
		{"overlap", false, []stage{with(func(s *stage) { s.Blocks = 12 }), with(func(s *stage) { s.First, s.Blocks = 6, 12 })}, []string{"overlap"}},
		{"variants may share blocks", false, []stage{with(func(s *stage) { s.Blocks, s.Variant = 12, "m=1" }), with(func(s *stage) { s.Blocks, s.Variant = 12, "m=2" })}, nil},
		{"other target not checked", false, []stage{with(func(s *stage) { s.Arch, s.Source = sm90a, "" })}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := checkStageRows(tt.rows, unit{cooperative: tt.coop}, sm121a, text)
			if len(got) != len(tt.want) {
				t.Fatalf("checkStageRows = %q, want %d errors containing %q", got, len(tt.want), tt.want)
			}
			for i, w := range tt.want {
				if !strings.Contains(got[i], w) {
					t.Errorf("error %d = %q, want it to contain %q", i, got[i], w)
				}
			}
		})
	}
}

// TestStageRowsInventoried checks that every stage row names an
// inventoried unit and one of its targets, so no row goes unchecked, and
// that a unit not marked cooperative gives some stage a block range.
func TestStageRowsInventoried(t *testing.T) {
	stages, err := censusStages()
	if err != nil {
		t.Fatal(err)
	}
	if len(stages) == 0 {
		t.Fatalf("%s has no rows", stagesPath)
	}
	for _, name := range sortedKeys(stages) {
		i := slices.IndexFunc(units(), func(u unit) bool { return u.name == name })
		if i < 0 {
			t.Errorf("%s: stage rows for a unit not in the inventory", name)
			continue
		}
		u := units()[i]
		for _, s := range stages[name] {
			if !slices.Contains(u.archs, s.Arch) {
				t.Errorf("%s: stage row %s on %s, not one of the unit's targets %q", name, s.Stage, s.Arch, u.archs)
			}
		}
		if !u.cooperative && !slices.ContainsFunc(stages[name], func(s stage) bool { return s.Blocks != 0 }) {
			t.Errorf("%s: no stage row has a block range; a unit whose every block runs every stage is cooperative", name)
		}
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
