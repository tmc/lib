package ptxdrf

import (
	"bufio"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/equiv"
)

const (
	smemrace = "../../../../internal/cudahazard/ptxhazard/testdata/smemrace/"
	wellsync = "../../../tile/layout/testdata/wellsync/"
)

// blank replaces each line containing one of subs with an empty comment,
// keeping line numbers.
func blank(subs ...string) func(string) string {
	return func(src string) string {
		lines := strings.Split(src, "\n")
		for i, l := range lines {
			for _, s := range subs {
				if strings.Contains(l, s) {
					lines[i] = "\t// deleted"
				}
			}
		}
		return strings.Join(lines, "\n")
	}
}

func solver(t *testing.T) equiv.Solver {
	if _, err := exec.LookPath("z3"); err != nil {
		return nil
	}
	return &equiv.Z3{}
}

func TestCheck(t *testing.T) {
	tests := []struct {
		name   string
		file   string
		edit   func(string) string
		unroll int
		want   Verdict
		race   [2]int // lines of the first and second access of a race
	}{
		// Clean-room fixtures of FA4 issue 3195: warp 0 reads flags the
		// next iteration overwrites.
		{name: "row03_flags", file: smemrace + "row03_flags.ptx", want: Racy, race: [2]int{42, 34}},
		{name: "row03_flags_fixed", file: smemrace + "row03_flags_fixed.ptx", want: Proved},
		{name: "row03_predicated", file: smemrace + "row03_predicated.ptx", want: Racy, race: [2]int{31, 29}},
		{name: "row03_predicated_fixed", file: smemrace + "row03_predicated_fixed.ptx", want: Proved},
		{name: "two_warps_one_word", file: smemrace + "phi_guard_two_warps.ptx", want: Racy, race: [2]int{26, 26}},

		// A two-stage ring of bulk copies and mbarriers.
		{name: "ring", file: wellsync + "doublebuffer.ptx", want: Proved},
		{name: "ring_unroll3", file: wellsync + "doublebuffer.ptx", unroll: 3, want: Proved},
		{name: "ring_no_full_wait", file: wellsync + "doublebuffer.ptx", edit: blank("%p5"), want: Racy, race: [2]int{52, 60}},
		// The empty wait orders reuse of a stage two iterations later,
		// which the default unit does not reach.
		{name: "ring_no_empty_wait", file: wellsync + "doublebuffer.ptx", edit: blank("%p4"), want: Proved},
		{name: "ring_no_empty_wait_unroll3", file: wellsync + "doublebuffer.ptx", edit: blank("%p4"), unroll: 3, want: Racy, race: [2]int{60, 52}},

		// Generic writes stored by a bulk copy, then reused.
		{name: "store_tile", file: "testdata/storetile.ptx", want: Proved},
		{name: "store_tile_no_fence", file: "testdata/storetile.ptx", edit: blank("fence.proxy"), want: Racy, race: [2]int{25, 30}},
		{name: "store_tile_no_wait", file: "testdata/storetile.ptx", edit: blank("wait_group"), want: Racy, race: [2]int{30, 35}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			src, err := os.ReadFile(tt.file)
			if err != nil {
				t.Fatal(err)
			}
			s := string(src)
			if tt.edit != nil {
				s = tt.edit(s)
				if s == string(src) {
					t.Fatal("edit changed nothing")
				}
			}
			rs, err := Check([]byte(s), Options{Unroll: tt.unroll, Solver: solver(t)})
			if err != nil {
				t.Fatal(err)
			}
			if len(rs) != 1 {
				t.Fatalf("got %d reports, want 1", len(rs))
			}
			r := rs[0]
			if r.Verdict != tt.want {
				t.Fatalf("verdict %v, want %v; races %v; unknown %v", r.Verdict, tt.want, r.Races, r.Unknown)
			}
			if r.Pairs == 0 {
				t.Errorf("checked 0 pairs")
			}
			if tt.want == Racy && !hasRace(r, tt.race) {
				t.Errorf("no race %v in %+v", tt.race, r.Races)
			}
		})
	}
}

func hasRace(r Report, lines [2]int) bool {
	for _, x := range r.Races {
		if x.First.Line == lines[0] && x.Second.Line == lines[1] {
			return true
		}
	}
	return false
}

// TestCorpusFA4 checks the FA4 BlockSparsityKernel of issue 3195, its fix
// from PR 3196 applied by hand to the PTX (a barrier after warp 0's reads,
// where every thread runs it), and a barrier misplaced where only warp 0
// runs it. Set PTXDRF_CORPUS to the TensorLean.proof directory.
func TestCorpusFA4(t *testing.T) {
	dir := os.Getenv("PTXDRF_CORPUS")
	if dir == "" {
		t.Skip("PTXDRF_CORPUS not set")
	}
	for _, inst := range []string{"b713d886ea", "sm100_7d3c6e5946"} {
		src, err := os.ReadFile(filepath.Join(dir, "FA4/BlockSparsityKernel", inst, "kernel.ptx"))
		if err != nil {
			t.Fatal(err)
		}
		insert := func(label string) string {
			s := strings.Replace(string(src), "\n"+label+":\n", "\n"+label+":\n\tbar.sync \t0;\n", 1)
			if s == string(src) {
				t.Fatalf("%s: label %s not found", inst, label)
			}
			return s
		}
		before := func(label string) string {
			s := strings.Replace(string(src), "\n"+label+":\n", "\n\tbar.sync \t0;\n"+label+":\n", 1)
			if s == string(src) {
				t.Fatalf("%s: label %s not found", inst, label)
			}
			return s
		}
		tests := []struct {
			name string
			src  string
			want Verdict
		}{
			{"bug", string(src), Racy},
			{"fix", insert("$L__BB0_12"), Proved},
			{"warp0_barrier", before("$L__BB0_12"), Racy},
		}
		for _, tt := range tests {
			t.Run(inst+"/"+tt.name, func(t *testing.T) {
				rs, err := Check([]byte(tt.src), Options{Solver: solver(t)})
				if err != nil {
					t.Fatal(err)
				}
				r := rs[0]
				if r.Verdict != tt.want {
					t.Fatalf("verdict %v, want %v; unknown %v", r.Verdict, tt.want, r.Unknown)
				}
				if r.Pairs == 0 {
					t.Fatal("checked 0 pairs")
				}
				if tt.want == Racy && !hasRace(r, [2]int{1649, 1628}) {
					t.Errorf("no race between the load at 1649 and the next iteration's store at 1628: %+v", r.Races)
				}
				for _, x := range r.Races {
					if x.Feasible != "sat" && solver(t) != nil {
						t.Errorf("race path feasibility %q, want sat", x.Feasible)
					}
				}
			})
		}
	}
}

// TestCorpusNegatives runs the checker on every instance of the corpus
// that has no labelled bug and counts the verdicts. Set PTXDRF_CORPUS, and
// PTXDRF_ENTRIES and PTXDRF_SITES to the harness's entries.tsv and
// sites.tsv; PTXDRF_OUT, if set, receives one row per instance.
func TestCorpusNegatives(t *testing.T) {
	dir, entries, sites := os.Getenv("PTXDRF_CORPUS"), os.Getenv("PTXDRF_ENTRIES"), os.Getenv("PTXDRF_SITES")
	if dir == "" || entries == "" || sites == "" {
		t.Skip("PTXDRF_CORPUS, PTXDRF_ENTRIES or PTXDRF_SITES not set")
	}
	bug := map[string]bool{}
	for _, row := range tsv(t, sites) {
		bug[row[0]] = true
	}
	var out *os.File
	if path := os.Getenv("PTXDRF_OUT"); path != "" {
		var err error
		if out, err = os.Create(path); err != nil {
			t.Fatal(err)
		}
		defer out.Close()
	}
	count := map[Verdict]int{}
	n := 0
	for _, row := range tsv(t, entries) {
		inst, entry := row[0], row[1]
		if bug[inst] {
			continue
		}
		n++
		src, err := os.ReadFile(filepath.Join(dir, inst, "kernel.ptx"))
		if err != nil {
			t.Fatal(err)
		}
		rs, err := Check(src, Options{ElectLowest: true, MaxSteps: 1 << 20}, entry)
		if err != nil || len(rs) != 1 {
			t.Fatalf("%s: %v (%d reports)", inst, err, len(rs))
		}
		r := rs[0]
		count[r.Verdict]++
		why := ""
		switch {
		case len(r.Races) > 0:
			x := r.Races[0]
			why = fmt.Sprintf("%d/%d %s", x.First.Line, x.Second.Line, x.Missing)
			t.Logf("race: %s: %s", inst, why)
		case len(r.Unknown) > 0:
			why = fmt.Sprintf("%d: %s", r.Unknown[0].Line, r.Unknown[0].Reason)
		}
		if out != nil {
			fmt.Fprintf(out, "%s\t%v\tpaths=%d\tpairs=%d\t%s\n", inst, r.Verdict, r.Paths, r.Pairs, why)
		}
	}
	t.Logf("negatives=%d proved=%d race=%d unknown=%d", n, count[Proved], count[Racy], count[Unknown])
}

func tsv(t *testing.T, path string) [][]string {
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var rows [][]string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		rows = append(rows, strings.Split(line, "\t"))
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	return rows
}
