// SPDX-License-Identifier: Apache-2.0

package wavepp_test

import (
	"bytes"
	"crypto/sha256"
	"flag"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/wavepp"
)

var updateWavePPLeanGolden = flag.Bool("update-wavepp-lean-golden", false, "regenerate lean/testdata/vectors.{golden,sha256} via wavepptrace")

// buildDiffVectors returns a deterministic corpus of differential vectors
// exercising both pure reconciliation (suffix, maxreuse, reconcile_step,
// reconcile) and full multi-stage admission traces (init, admit, materialize,
// cancel, finish, evict_stage, evict_tree).
func buildDiffVectors() []string {
	var lines []string

	// 1. SuffixBlocks & MaxReuseBlocks boundary matrix.
	for _, b := range []int{1, 2, 4, 8, 16} {
		for _, toks := range []int{0, 1, 2, b - 1, b, b + 1, 2*b - 1, 2 * b, 2*b + 1, 5*b + 3} {
			if toks < 0 {
				continue
			}
			lines = append(lines, fmt.Sprintf("maxreuse %d %d", toks, b))
			for _, e := range []int{0, 1, 2, 3, 6} {
				lines = append(lines, fmt.Sprintf("suffix %d %d %d", toks, e, b))
			}
		}
	}

	// 2. ReconcileStep vectors across P in {1,2,3,4}.
	stepCases := []struct {
		e  int
		es []int
	}{
		{0, []int{0, 0}},
		{4, []int{4, 4}},
		{4, []int{4, 3}},
		{4, []int{4, 2, 3}},
		{6, []int{6, 5, 4, 2}},
		{5, []int{1, 5, 5, 5}},
		{3, []int{3, 3, 3, 3}},
	}
	for _, tc := range stepCases {
		var b strings.Builder
		fmt.Fprintf(&b, "reconcile_step %d", tc.e)
		for _, x := range tc.es {
			fmt.Fprintf(&b, " %d", x)
		}
		lines = append(lines, b.String())
	}

	// 3. Multi-round ReconcileLoop vectors (converging in 1..B_max+1 rounds).
	reconcileCases := []string{
		"reconcile 4 4 id id",
		"reconcile 5 5 id cap 3",
		"reconcile 6 6 step 2 stepcap 3 3",
		"reconcile 5 5 id dec",
		"reconcile 8 8 id dec id",
		"reconcile 8 6 step 2 step 3",
		"reconcile 10 10 cap 7 step 2 cap 5",
		"reconcile 12 15 step 4 stepcap 3 9 cap 8",
		"reconcile 0 3 id id",
		"reconcile 7 7 id id cap 0 id",
	}
	lines = append(lines, reconcileCases...)

	// 4. Seeded random reconciliation vectors (50 cases, P in {2,3,4}).
	rng := rand.New(rand.NewPCG(20261119, 9))
	for range 50 {
		bMax := rng.IntN(13)
		e0 := rng.IntN(bMax + 4)
		p := 2 + rng.IntN(3)
		var b strings.Builder
		fmt.Fprintf(&b, "reconcile %d %d", bMax, e0)
		for range p {
			switch rng.IntN(5) {
			case 0:
				b.WriteString(" id")
			case 1:
				b.WriteString(" dec")
			case 2:
				fmt.Fprintf(&b, " cap %d", rng.IntN(bMax+2))
			case 3:
				fmt.Fprintf(&b, " step %d", 1+rng.IntN(4))
			case 4:
				fmt.Fprintf(&b, " stepcap %d %d", 1+rng.IntN(4), rng.IntN(bMax+2))
			}
		}
		lines = append(lines, b.String())
	}

	// 5. Multi-stage admission trace 1: cold seed, warm reuse, cross-stage
	//    materialization, mid-wave cancel, capacity shortfall rejection.
	lines = append(lines,
		"init 4 2 6 0 4 1",
		"admit 1 13",          // needs 4 blocks -> stage 1 has 4-1=3 usable -> reject!
		"admit 2 9",           // needs 3 blocks -> ok (stage 1: 3 freeEscrow, floor 1)
		"materialize 2 0",
		"materialize 2 1",
		"finish 2 1 2",        // caches LIDs 1, 2 (stage 0: 4 free, 2 cached; stage 1: 2 free, 2 cached)
		"admit 3 9 1 2",       // reuses LIDs 1,2 (e=2, suf=1 -> takes 1 free on stage 1, leaves floor=1)
		"materialize 3 0",     // stage 0 materializes while stage 1 stays leased
		"cancel 3",            // mid-wave cancel: frees stage 0 seq, releases stage 1 escrow+lease
		"admit 4 9 1 2",       // reuses LIDs 1,2 again cleanly
		"materialize 4 0",
		"materialize 4 1",
		"finish 4",            // no new whole blocks
		"evict_tree 2",        // evicts leaf LID 2
		"evict_tree 1",        // evicts root LID 1 -> fully drained!
	)

	// 6. Multi-stage admission trace 2: unequal stage capacities, local stage 1
	//    eviction forcing monotone reconciliation e_0=2, e_1=1 -> e'=1!
	lines = append(lines,
		"init 4 2 8 0 4 0",
		"admit 1 9",
		"materialize 1 0",
		"materialize 1 1",
		"finish 1 1 2",
		"evict_stage 1 2",     // stage 1 drops leaf LID 2; stage 0 keeps [1,2]
		"admit 2 9 1 2",       // reconciles e_0=2, e_1=1 -> e'=1, suf=2!
		"materialize 2 0",
		"materialize 2 1",
		"finish 2 1 2",        // whole blocks [1,2]: already cached on s0, re-caches LID 2 on s1
		"evict_tree 2",
		"evict_tree 1",
	)

	// 7. Multi-stage admission trace 3: victim substitution (2-phase acquire
	//    before release) + out-of-order cross-stage materialization!
	lines = append(lines,
		"init 4 2 8 0 5 0",
		"admit 1 5",           // 2 blocks -> caches [1]
		"materialize 1 0",
		"materialize 1 1",
		"finish 1 1",
		"admit 2 5",           // 2 blocks -> caches [2]
		"materialize 2 0",
		"materialize 2 1",
		"finish 2 2",
		"admit 3 5",           // 2 blocks -> caches [3] (stage 1: 3 cached, 2 free)
		"materialize 3 0",
		"materialize 3 1",
		"finish 3 3",
		"admit 4 9",           // disjoint, suf=3 -> stage 1 takes 2 free + 1 victim (LID 1)
		"admit 5 5 1",         // matches [1] -> substitutes LID 1 -> LID 2, escrows LID 3 on stage 1!
		"materialize 5 1",
		"materialize 4 0",
		"materialize 5 0",
		"materialize 4 1",
		"finish 4 4 5",
		"finish 5",
		// Evict in shared RadixTree LRU leaf order ([2], [3], [1], [5], [4]):
		"evict_tree 2",
		"evict_tree 3",
		"evict_tree 1",
		"evict_tree 5",
		"evict_tree 4",
	)

	// 8. Multi-stage admission trace 4: P=3 unequal layers + evict_tree
	//    converting an escrowed victim into freeEscrow!
	lines = append(lines,
		"init 4 3 8 0 6 0 3 0",
		"admit 1 5",           // 2 blocks -> caches [1]
		"materialize 1 0",
		"materialize 1 1",
		"materialize 1 2",
		"finish 1 1",
		"admit 2 9",           // stage 2 (3 total, 1 cached [1], 2 free): takes 2 free + 1 victim (LID 1)!
		"evict_tree 1",        // evicts LID 1 -> converts stage 2's victim escrow into freeEscrow!
		"materialize 2 0",
		"materialize 2 1",
		"materialize 2 2",
		"finish 2 3 4",
		// Evict remaining branch [3,4] in RadixTree leaf order:
		"evict_tree 4",
		"evict_tree 3",
	)

	return lines
}

// blockTokens returns a canonical B-token slice uniquely identifying logical block ID lid.
func blockTokens(lid, blockSize int) []int32 {
	out := make([]int32, blockSize)
	for i := range out {
		out[i] = int32(lid*1000 + i + 1)
	}
	return out
}

// runGoVectors executes the differential vector corpus against the real Go
// package (SuffixBlocks, MaxReuseBlocks, ReconcileStep, ReconcileLoop, and
// Coordinator) and returns output lines in WavePPTrace's exact format.
func runGoVectors(t *testing.T, vectors []string) []string {
	t.Helper()
	var c *wavepp.Coordinator
	var blockSize int
	plannedFinish := make(map[int64][]int)
	scanPlannedFinish := func(startIdx int) {
		clear(plannedFinish)
		for j := startIdx + 1; j < len(vectors); j++ {
			ff := strings.Fields(vectors[j])
			if len(ff) == 0 {
				continue
			}
			if ff[0] == "init" {
				break
			}
			if ff[0] == "finish" && len(ff) >= 2 {
				id := int64(mustAtoi(t, ff[1]))
				var lids []int
				for _, w := range ff[2:] {
					lids = append(lids, mustAtoi(t, w))
				}
				plannedFinish[id] = lids
			}
		}
	}

	type reqMeta struct {
		numTokens int
		endpoint  int
		mat       []bool
	}
	liveReqs := make(map[int64]*reqMeta)

	renderStages := func() string {
		snaps := c.Snapshot()
		parts := make([]string, len(snaps))
		for i, sn := range snaps {
			adm := 0
			for _, rm := range liveReqs {
				if !rm.mat[i] {
					adm += wavepp.SuffixBlocks(rm.numTokens, rm.endpoint, blockSize)
				}
			}
			cov := sn.FreeBlocks + sn.VictimEscrows
			parts[i] = fmt.Sprintf("s%d:free=%d/fesc=%d/vesc=%d/cached=%d/cov=%d/adm=%d",
				i, sn.FreeBlocks, sn.FreeEscrowed, sn.VictimEscrows, sn.CachedBlocks, cov, adm)
		}
		return strings.Join(parts, " ")
	}

	var out []string
	for lineIdx, line := range vectors {
		f := strings.Fields(line)
		if len(f) == 0 {
			continue
		}
		switch f[0] {
		case "suffix":
			res := wavepp.SuffixBlocks(mustAtoi(t, f[1]), mustAtoi(t, f[2]), mustAtoi(t, f[3]))
			out = append(out, fmt.Sprintf("suffix %d", res))
		case "maxreuse":
			res := wavepp.MaxReuseBlocks(mustAtoi(t, f[1]), mustAtoi(t, f[2]))
			out = append(out, fmt.Sprintf("maxreuse %d", res))
		case "reconcile_step":
			e := mustAtoi(t, f[1])
			es := make([]int, len(f)-2)
			for i := range es {
				es[i] = mustAtoi(t, f[2+i])
			}
			nxt, done := wavepp.ReconcileStep(e, es)
			b := 0
			if done {
				b = 1
			}
			out = append(out, fmt.Sprintf("reconcile_step %d %d", nxt, b))
		case "reconcile":
			bMax := mustAtoi(t, f[1])
			e0 := mustAtoi(t, f[2])
			var fns []func(int) int
			rest := f[3:]
			for len(rest) > 0 {
				switch rest[0] {
				case "id":
					fns = append(fns, func(e int) int { return e })
					rest = rest[1:]
				case "dec":
					fns = append(fns, func(e int) int {
						if e == 0 {
							return 0
						}
						return e - 1
					})
					rest = rest[1:]
				case "cap":
					k := mustAtoi(t, rest[1])
					fns = append(fns, func(e int) int { return min(e, k) })
					rest = rest[2:]
				case "step":
					k := mustAtoi(t, rest[1])
					fns = append(fns, func(e int) int {
						if k == 0 {
							return e
						}
						return (e / k) * k
					})
					rest = rest[2:]
				case "stepcap":
					k := mustAtoi(t, rest[1])
					capV := mustAtoi(t, rest[2])
					fns = append(fns, func(e int) int {
						v := e
						if k != 0 {
							v = (e / k) * k
						}
						return min(capV, v)
					})
					rest = rest[3:]
				default:
					t.Fatalf("line %d: unknown stage report %q", lineIdx+1, rest[0])
				}
			}
			eStar, rounds, err := wavepp.ReconcileLoop(bMax, e0, func(e int) []int {
				es := make([]int, len(fns))
				for i, fn := range fns {
					es[i] = fn(e)
				}
				return es
			})
			if err != nil {
				t.Fatalf("line %d: ReconcileLoop: %v", lineIdx+1, err)
			}
			out = append(out, fmt.Sprintf("reconcile %d %d", eStar, rounds))
		case "init":
			scanPlannedFinish(lineIdx)
			blockSize = mustAtoi(t, f[1])
			p := mustAtoi(t, f[2])
			stages := make([]wavepp.StageConfig, p)
			for i := range p {
				stages[i] = wavepp.StageConfig{
					Layers:        i + 1,
					TotalBlocks:   mustAtoi(t, f[3+2*i]),
					CapacityFloor: mustAtoi(t, f[4+2*i]),
				}
			}
			var err error
			c, err = wavepp.NewCoordinator(wavepp.Config{
				BlockSize: blockSize,
				Stages:    stages,
			})
			if err != nil {
				t.Fatalf("line %d: NewCoordinator: %v", lineIdx+1, err)
			}
			liveReqs = make(map[int64]*reqMeta)
			out = append(out, fmt.Sprintf("init %s", renderStages()))
		case "admit":
			id := int64(mustAtoi(t, f[1]))
			numTokens := mustAtoi(t, f[2])
			var matched []int
			for _, w := range f[3:] {
				matched = append(matched, mustAtoi(t, w))
			}
			// Build exact token slice: matched prefix blocks (or planned whole blocks if disjoint).
			var toks []int32
			if len(matched) > 0 {
				for _, lid := range matched {
					toks = append(toks, blockTokens(lid, blockSize)...)
				}
			} else {
				for _, lid := range plannedFinish[id] {
					if len(toks)+blockSize > numTokens {
						break
					}
					toks = append(toks, blockTokens(lid, blockSize)...)
				}
			}
			for i := len(toks); i < numTokens; i++ {
				toks = append(toks, int32(900000+int(id)*100+i))
			}
			toks = toks[:numTokens]

			adm, err := c.Admit(id, toks)
			mustCheck(t, c, fmt.Sprintf("vector line %d admit %d", lineIdx+1, id))
			if err != nil {
				out = append(out, fmt.Sprintf("admit %d reject %s", id, renderStages()))
			} else {
				liveReqs[id] = &reqMeta{
					numTokens: numTokens,
					endpoint:  adm.Endpoint,
					mat:       make([]bool, c.NumStages()),
				}
				out = append(out, fmt.Sprintf("admit %d ok e=%d suf=%d r=%d %s",
					id, adm.Endpoint, adm.SuffixBlocks, adm.Rounds, renderStages()))
			}
		case "materialize":
			id := int64(mustAtoi(t, f[1]))
			stage := mustAtoi(t, f[2])
			_, err := c.MaterializeStage(id, stage)
			mustCheck(t, c, fmt.Sprintf("vector line %d materialize %d %d", lineIdx+1, id, stage))
			tag := "ok"
			if err != nil {
				tag = "fail"
			} else if rm := liveReqs[id]; rm != nil {
				rm.mat[stage] = true
			}
			out = append(out, fmt.Sprintf("materialize %d %d %s %s", id, stage, tag, renderStages()))
		case "cancel":
			id := int64(mustAtoi(t, f[1]))
			err := c.Cancel(id)
			mustCheck(t, c, fmt.Sprintf("vector line %d cancel %d", lineIdx+1, id))
			tag := "ok"
			if err != nil {
				tag = "fail"
			} else {
				delete(liveReqs, id)
			}
			out = append(out, fmt.Sprintf("cancel %d %s %s", id, tag, renderStages()))
		case "finish":
			id := int64(mustAtoi(t, f[1]))
			err := c.Finish(id)
			mustCheck(t, c, fmt.Sprintf("vector line %d finish %d", lineIdx+1, id))
			tag := "ok"
			if err != nil {
				tag = "fail"
			} else {
				delete(liveReqs, id)
			}
			out = append(out, fmt.Sprintf("finish %d %s %s", id, tag, renderStages()))
		case "evict_stage":
			stage := mustAtoi(t, f[1])
			lid := mustAtoi(t, f[2])
			ev, err := c.EvictStage(stage, 1)
			mustCheck(t, c, fmt.Sprintf("vector line %d evict_stage %d %d", lineIdx+1, stage, lid))
			tag := "ok"
			if err != nil || ev == 0 {
				tag = "fail"
			}
			out = append(out, fmt.Sprintf("evict_stage %d %d %s %s", stage, lid, tag, renderStages()))
		case "evict_tree":
			lid := mustAtoi(t, f[1])
			ev, err := c.EvictTree(1)
			mustCheck(t, c, fmt.Sprintf("vector line %d evict_tree %d", lineIdx+1, lid))
			tag := "ok"
			if err != nil || ev == 0 {
				tag = "fail"
			}
			out = append(out, fmt.Sprintf("evict_tree %d %s %s", lid, tag, renderStages()))
		default:
			t.Fatalf("line %d: unknown command %q", lineIdx+1, f[0])
		}
	}
	return out
}

func mustAtoi(t *testing.T, s string) int {
	t.Helper()
	n, err := strconv.Atoi(s)
	if err != nil {
		t.Fatalf("atoi(%q): %v", s, err)
	}
	return n
}

func runLeanWavePPTrace(t *testing.T, vectors []string) []string {
	t.Helper()
	lake, err := exec.LookPath("lake")
	if err != nil {
		t.Skip("lake not found; install Lean (elan) to run the live Lean tie")
	}
	build := exec.Command(lake, "build", "wavepptrace")
	build.Dir = "lean"
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("lake build wavepptrace: %v\n%s", err, out)
	}
	bin, err := filepath.Abs(filepath.Join("lean", ".lake", "build", "bin", "wavepptrace"))
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(bin)
	cmd.Stdin = strings.NewReader(strings.Join(vectors, "\n") + "\n")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	raw, err := cmd.Output()
	if err != nil {
		t.Fatalf("wavepptrace: %v\n%s", err, stderr.Bytes())
	}
	return strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n")
}

// TestWavePPLeanGolden verifies Go decisions against the checked-in Lean model
// golden outputs (lean/testdata/vectors.golden) and corpus digest
// (lean/testdata/vectors.sha256). Runs without Lean installed.
func TestWavePPLeanGolden(t *testing.T) {
	vectors := buildDiffVectors()
	corpusBytes := []byte(strings.Join(vectors, "\n") + "\n")
	corpusSum := fmt.Sprintf("%x\n", sha256.Sum256(corpusBytes))

	if *updateWavePPLeanGolden {
		leanOut := runLeanWavePPTrace(t, vectors)
		if err := os.MkdirAll(filepath.Join("lean", "testdata"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join("lean", "testdata", "vectors.sha256"), []byte(corpusSum), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join("lean", "testdata", "vectors.golden"), []byte(strings.Join(leanOut, "\n")+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Logf("updated lean/testdata/vectors.{golden,sha256} (%d lines, sha256=%s)", len(leanOut), strings.TrimSpace(corpusSum))
	}

	wantSum, err := os.ReadFile(filepath.Join("lean", "testdata", "vectors.sha256"))
	if err != nil {
		t.Fatalf("read vectors.sha256: %v", err)
	}
	if strings.TrimSpace(string(wantSum)) != strings.TrimSpace(corpusSum) {
		t.Fatalf("vector corpus sha256 changed: got %s, want %s (rerun with -update-wavepp-lean-golden)",
			strings.TrimSpace(corpusSum), strings.TrimSpace(string(wantSum)))
	}

	goldenRaw, err := os.ReadFile(filepath.Join("lean", "testdata", "vectors.golden"))
	if err != nil {
		t.Fatalf("read vectors.golden: %v", err)
	}
	want := strings.Split(strings.TrimSuffix(string(goldenRaw), "\n"), "\n")
	got := runGoVectors(t, vectors)

	if len(got) != len(want) {
		t.Fatalf("line count mismatch: Go=%d, Lean golden=%d", len(got), len(want))
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("vector %d (%q) mismatch:\n  go:   %s\n  lean: %s", i+1, vectors[i], got[i], want[i])
		}
	}
}

// TestWavePPLeanLive builds lean/'s wavepptrace executable with lake and checks
// Go against the live Lean model line for line on the full differential corpus.
func TestWavePPLeanLive(t *testing.T) {
	vectors := buildDiffVectors()
	want := runLeanWavePPTrace(t, vectors)
	got := runGoVectors(t, vectors)
	if len(got) != len(want) {
		t.Fatalf("line count mismatch: Go=%d, Lean live=%d", len(got), len(want))
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("vector %d (%q) mismatch:\n  go:   %s\n  lean: %s", i+1, vectors[i], got[i], want[i])
		}
	}
}

// TestWavePPLeanPins hashes the AST source range of every Go function that the
// Lean model in lean/ mirrors, failing when any mirrored function drifts.
// Follows the exact pattern of examples/llama-infer/lean/pins.txt.
func TestWavePPLeanPins(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("lean", "pins.txt"))
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	files := make(map[string]*ast.File)
	src := make(map[string][]byte)
	n := 0
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		f := strings.Fields(line)
		if len(f) != 3 {
			t.Fatalf("bad pin %q", line)
		}
		file, name, want := f[0], f[1], f[2]
		if files[file] == nil {
			b, err := os.ReadFile(filepath.FromSlash(file))
			if err != nil {
				t.Fatal(err)
			}
			af, err := parser.ParseFile(fset, file, b, 0)
			if err != nil {
				t.Fatal(err)
			}
			files[file], src[file] = af, b
		}
		got := ""
		for _, d := range files[file].Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || waveppFuncName(fd) != name {
				continue
			}
			sum := sha256.Sum256(src[file][fset.Position(fd.Pos()).Offset:fset.Position(fd.End()).Offset])
			got = fmt.Sprintf("%x", sum[:8])
		}
		if got == "" {
			t.Errorf("%s %s not found", file, name)
		} else if got != want {
			t.Errorf("%s %s changed; check lean/ model, then pin:\n%s %s %s", file, name, file, name, got)
		}
		n++
	}
	if n == 0 {
		t.Fatal("no pins in lean/pins.txt")
	}
}

func waveppFuncName(fd *ast.FuncDecl) string {
	if fd.Recv == nil || len(fd.Recv.List) == 0 {
		return fd.Name.Name
	}
	typ := fd.Recv.List[0].Type
	if s, ok := typ.(*ast.StarExpr); ok {
		typ = s.X
	}
	if id, ok := typ.(*ast.Ident); ok {
		return id.Name + "." + fd.Name.Name
	}
	return fd.Name.Name
}
