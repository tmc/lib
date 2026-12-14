package emuconf

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func requireHostCompiler(t testing.TB) {
	t.Helper()
	if _, err := hostemu.Compiler(); err != nil {
		t.Skipf("no C++20 host compiler available: %v", err)
	}
}

func TestCorpusNotExhausted(t *testing.T) {
	c := BuildFamily1Corpus(0x20261120)
	uniqShfl := make(map[uint32]bool, len(c.ShflVals))
	for _, v := range c.ShflVals {
		uniqShfl[v] = true
	}
	if len(uniqShfl) < len(c.ShflVals)*95/100 {
		t.Fatalf("ShflVals entropy collapsed: %d unique out of %d", len(uniqShfl), len(c.ShflVals))
	}
	uniqAtom := make(map[uint32]bool, len(c.AtomU32A))
	for _, v := range c.AtomU32A {
		uniqAtom[v] = true
	}
	if len(uniqAtom) < 150 {
		t.Fatalf("AtomU32A entropy collapsed: %d unique out of %d", len(uniqAtom), len(c.AtomU32A))
	}
	s := BuildFamily3Suite(0x20261120)
	if len(s.DynRevIn) != int(s.DynRevN) {
		t.Fatalf("DynRevIn len=%d want %d", len(s.DynRevIn), s.DynRevN)
	}
}

func TestPlantCatalogApplies(t *testing.T) {
	detPath, hasDet := DetschedPath()
	for _, pl := range PlantCatalog {
		if pl.Header == "detsched.h" && !hasDet {
			continue
		}
		t.Run(pl.ID, func(t *testing.T) {
			dir := t.TempDir()
			if err := WritePatchedHeaders(dir, detPath, &pl); err != nil {
				t.Fatalf("WritePatchedHeaders(%s): %v", pl.ID, err)
			}
		})
	}
}

func TestFlippedContraction(t *testing.T) {
	c := BuildFamily1Corpus(0x20261120)
	// The first twelve triples use (1+2^-k)^2 - (1+2^-(k-1)).
	const witness = 11
	const fused = 0x33800000 // 2^-24
	for _, tt := range []struct {
		name          string
		base, planted uint32
		want          bool
	}{
		{"fuse", 0, fused, true},
		{"split", fused, 0, true},
		{"unchanged", 0, 0, false},
		{"other difference", 0, fused + 1, false},
	} {
		base, planted := make([]uint32, witness+1), make([]uint32, witness+1)
		base[witness], planted[witness] = tt.base, tt.planted
		planted[0] = 1 // An unrelated mismatch must not count.
		if got := flippedContraction(c, base, planted); got != tt.want {
			t.Errorf("%s: flippedContraction = %v, want %v", tt.name, got, tt.want)
		}
	}
}

func TestFamily1HostAndPlants(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping C++20 host emulator and plant suite in -short mode")
	}
	requireHostCompiler(t)

	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Minute)
	defer cancel()

	corpus := BuildFamily1Corpus(0x20261120)
	detPath, hasDet := DetschedPath()
	dir := t.TempDir()

	binThreads, err := CompileFamily1Host(ctx, filepath.Join(dir, "threads"), RuntimeHostemuThreads, detPath, nil)
	if err != nil {
		t.Fatalf("compile threads: %v", err)
	}
	outThreads, err := RunFamily1Binary(ctx, binThreads, corpus)
	if err != nil {
		t.Fatalf("run threads: %v", err)
	}

	binFibers, err := CompileFamily1Host(ctx, filepath.Join(dir, "fibers"), RuntimeHostemuFibers, detPath, nil)
	if err != nil {
		t.Fatalf("compile fibers: %v", err)
	}
	outFibers, err := RunFamily1Binary(ctx, binFibers, corpus)
	if err != nil {
		t.Fatalf("run fibers: %v", err)
	}

	// Threads and fibers must agree bit-exact across every Family 1 operation.
	rowsTF := CompareFamily1(outThreads, outFibers, corpus, RuntimeHostemuFibers, "host-fibers-vs-threads", LabelTested)
	for _, r := range rowsTF {
		if r.Verdict != VerdictBitExact {
			t.Errorf("threads vs fibers mismatch on %s: %s (%s)", r.RowID, r.Verdict, r.Notes)
		}
	}

	var outDet *Family1Output
	if hasDet {
		binDet, err := CompileFamily1Host(ctx, filepath.Join(dir, "detsched"), RuntimeDetsched, detPath, nil)
		if err != nil {
			t.Fatalf("compile detsched: %v", err)
		}
		outDet, err = RunFamily1Binary(ctx, binDet, corpus)
		if err != nil {
			t.Fatalf("run detsched: %v", err)
		}
		rowsDT := CompareFamily1(outThreads, outDet, corpus, RuntimeDetsched, "host-detsched-vs-threads", LabelTested)
		for _, r := range rowsDT {
			t.Logf("detsched vs threads %-16s: %-26s %s", r.RowID, r.Verdict, r.Notes)
			if r.Verdict != VerdictBitExact && r.Verdict != VerdictBitExactFiniteNaNDiff && r.Verdict != VerdictKnownGapUndeclared {
				t.Errorf("unexpected detsched vs threads divergence on %s: %s (%s)", r.RowID, r.Verdict, r.Notes)
			}
		}
	} else {
		t.Log("detsched.h not found (set EMUCONF_DETSCHED_H to include detsched in host check)")
	}

	// Verify undeclared compile-time gaps.
	gapRows, err := ProbeUndeclaredGaps(ctx, filepath.Join(dir, "gaps"), detPath)
	if err != nil {
		t.Fatalf("ProbeUndeclaredGaps: %v", err)
	}
	for _, gr := range gapRows {
		t.Logf("gap %-22s %-20s %s: %s", gr.RowID, gr.Runtime, gr.Verdict, gr.Notes)
		if gr.Verdict != VerdictKnownGapUndeclared {
			t.Errorf("gap probe %s (%s) unexpectedly compiled: %s", gr.RowID, gr.Runtime, gr.Notes)
		}
	}

	// Verify detection power of every Family 1 plant.
	kills, err := RunFamily1Plants(ctx, filepath.Join(dir, "plants"), detPath, corpus, outThreads, outFibers, outDet)
	if err != nil {
		t.Fatalf("RunFamily1Plants: %v", err)
	}
	if len(kills) == 0 {
		t.Fatalf("expected non-empty Family 1 plant results")
	}
	for _, rt := range []string{RuntimeHostemuThreads, RuntimeHostemuFibers, RuntimeDetsched} {
		if rt == RuntimeDetsched && !hasDet {
			continue
		}
		if _, ok := kills["F1-FP-PLAIN|"+rt]; !ok {
			t.Errorf("missing contraction plant for %s", rt)
		}
	}
	for key, dp := range kills {
		t.Logf("plant %-34s compiled=%-5v caught=%-5v status=%-6s %s", key, dp.PlantCompiled, dp.PlantCaught, dp.Status, dp.KillDetail)
		if !dp.PlantCompiled {
			t.Errorf("plant %s (%s) failed to compile: %s", key, dp.PlantID, dp.KillDetail)
		}
		if !dp.PlantCaught {
			t.Errorf("plant %s (%s) was NOT caught: %s", key, dp.PlantID, dp.KillDetail)
		}
	}
}

func TestNormResetLostUpdate(t *testing.T) {
	plant, ok := LookupPlant("P-ATOMIC-LOST")
	if !ok {
		t.Fatal("missing atomicAdd plant")
	}
	for _, id := range []string{"L21", "L22"} {
		spec, ok := lookupLitmusSpec(id)
		if !ok {
			t.Fatalf("missing litmus %s", id)
		}
		base := LitmusRunResult{Trials: 64, Histogram: map[string]int64{"raced": 64}}
		for _, tt := range []struct {
			outcome string
			want    bool
		}{
			{"raced", false},
			{"clean", false},
			{"lost", true},
		} {
			planted := LitmusRunResult{Trials: 64, Histogram: map[string]int64{tt.outcome: 64}}
			if got, detail := isLitmusPlantCaught(spec, plant, base, planted); got != tt.want {
				t.Errorf("%s %s: caught = %v, want %v (%s)", id, tt.outcome, got, tt.want, detail)
			}
			if got, _ := isLitmusPlantCaught(spec, plant, LitmusRunResult{}, planted); got {
				t.Errorf("%s %s: caught without a baseline", id, tt.outcome)
			}
		}
	}
}

func TestFamily2HostAndPlants(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping C++20 host emulator and plant suite in -short mode")
	}
	requireHostCompiler(t)

	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Minute)
	defer cancel()

	detPath, hasDet := DetschedPath()
	dir := t.TempDir()
	const trials = 64

	baseThreads, err := RunFamily2Host(ctx, filepath.Join(dir, "threads"), RuntimeHostemuThreads, detPath, trials, nil)
	if err != nil {
		t.Fatalf("RunFamily2Host(threads): %v", err)
	}
	baseFibers, err := RunFamily2Host(ctx, filepath.Join(dir, "fibers"), RuntimeHostemuFibers, detPath, trials, nil)
	if err != nil {
		t.Fatalf("RunFamily2Host(fibers): %v", err)
	}
	baseHazard, err := RunFamily2Hazard(ctx)
	if err != nil {
		t.Fatalf("RunFamily2Hazard: %v", err)
	}

	// Verify cudahostemu-hazard catches L25 (missing __syncthreads) and clears L24.
	if baseHazard["L24"].VCRace == nil || *baseHazard["L24"].VCRace {
		t.Errorf("cudahostemu-hazard false positive on L24: %+v", baseHazard["L24"])
	}
	if baseHazard["L25"].VCRace == nil || !*baseHazard["L25"].VCRace {
		t.Errorf("cudahostemu-hazard missed smem race on L25: %+v", baseHazard["L25"])
	}

	var baseDet map[string]LitmusRunResult
	if hasDet {
		baseDet, err = RunFamily2Host(ctx, filepath.Join(dir, "detsched"), RuntimeDetsched, detPath, trials, nil)
		if err != nil {
			t.Fatalf("RunFamily2Host(detsched): %v", err)
		}
		rowsDet := CompareFamily2(nil, baseDet, RuntimeDetsched, "host-only", LabelTested)
		for _, r := range rowsDet {
			var hist map[string]int64
			if r.Containment != nil {
				hist = r.Containment.EmuHistogram
			}
			t.Logf("f2 detsched %-4s %-22s %v %s", r.RowID, r.Verdict, hist, r.Notes)
		}
		// Confirm detsched VC oracle catches all 8 PTX-racy tests (L01-L03, L05, L07, L21, L22, L25),
		// clears all race-free sync tests (L04, L06, L08, L23, L24), and samples "01" on fixed L03.
		if baseDet["L03"].Histogram["01"] == 0 {
			t.Errorf("detsched L03 harness did not sample outcome \"01\": %+v", baseDet["L03"])
		}
		for _, wantRace := range []string{"L01", "L02", "L03", "L05", "L07", "L21", "L22", "L25"} {
			if r := baseDet[wantRace]; r.VCRace == nil || !*r.VCRace {
				t.Errorf("detsched expected VC race on %s, got %+v", wantRace, r)
			}
		}
		for _, wantClean := range []string{"L04", "L06", "L08", "L23", "L24"} {
			if r := baseDet[wantClean]; r.VCRace == nil || *r.VCRace {
				t.Errorf("detsched expected race-free on %s, got %+v", wantClean, r)
			}
		}
	}

	// Run Family 2 plants and log honestly (noting that P-FENCE-DROP-HOSTEMU may be NONE on host).
	kills, err := RunFamily2Plants(ctx, filepath.Join(dir, "plants"), detPath, trials, baseThreads, baseFibers, baseHazard, baseDet)
	if err != nil {
		t.Fatalf("RunFamily2Plants: %v", err)
	}
	for key, dp := range kills {
		t.Logf("f2 plant %-34s compiled=%-5v caught=%-5v status=%-6s %s", key, dp.PlantCompiled, dp.PlantCaught, dp.Status, dp.KillDetail)
		if !dp.PlantCompiled {
			t.Errorf("f2 plant %s (%s) failed to compile: %s", key, dp.PlantID, dp.KillDetail)
		}
	}
	// Strong detection-power assertions for plants that MUST be caught deterministically.
	mustCatch := []string{
		"L01|" + RuntimeHostemuThreads, // P-SERIAL-BLOCKS-HOSTEMU
		"L01|" + RuntimeHostemuFibers,  // P-SERIAL-BLOCKS-HOSTEMU
		"L02|" + RuntimeHostemuThreads, // P-SERIAL-BLOCKS-HOSTEMU
		"L02|" + RuntimeHostemuFibers,  // P-SERIAL-BLOCKS-HOSTEMU
		"L05|" + RuntimeHostemuThreads, // P-SERIAL-BLOCKS-HOSTEMU
		"L05|" + RuntimeHostemuFibers,  // P-SERIAL-BLOCKS-HOSTEMU
		"L20|" + RuntimeHostemuThreads, // P-ATOMIC-LOST
		"L20|" + RuntimeHostemuFibers,  // P-ATOMIC-LOST
		"L21|" + RuntimeHostemuThreads, // P-ATOMIC-LOST (NormReset)
		"L21|" + RuntimeHostemuFibers,  // P-ATOMIC-LOST (NormReset)
		"L22|" + RuntimeHostemuThreads, // P-ATOMIC-LOST (NormReset)
		"L22|" + RuntimeHostemuFibers,  // P-ATOMIC-LOST (NormReset)
		"L24|" + RuntimeHostemuThreads, // P-BARRIER-REORDER-HOSTEMU
		"L24|" + RuntimeHostemuFibers,  // P-BARRIER-REORDER-HOSTEMU
		"L24|" + RuntimeHostemuHazard,  // P-HAZARD-BARRIER-EPOCH
		"L25|" + RuntimeHostemuThreads, // P-SMEM-PER-WARP-HOSTEMU
		"L25|" + RuntimeHostemuFibers,  // P-SMEM-PER-WARP-HOSTEMU
		"L25|" + RuntimeHostemuHazard,  // P-HAZARD-SMEM-SUPPRESS
	}
	if hasDet {
		mustCatch = append(mustCatch,
			"L01|"+RuntimeDetsched, // P-VC-RACE-SUPPRESS-DETSCHED
			"L02|"+RuntimeDetsched, // P-VC-SCOPE-BLIND-DETSCHED
			"L03|"+RuntimeDetsched, // P-VC-SCOPE-BLIND-DETSCHED
			"L04|"+RuntimeDetsched, // P-FENCE-DROP-DETSCHED via VC oracle
			"L05|"+RuntimeDetsched, // P-WEAK-CG-AS-ATOMIC-DETSCHED
			"L06|"+RuntimeDetsched, // P-ACQREL-DROP-DETSCHED
			"L07|"+RuntimeDetsched, // P-VC-SCOPE-BLIND-DETSCHED
			"L08|"+RuntimeDetsched, // P-ACQREL-DROP-DETSCHED
			"L09|"+RuntimeDetsched, // P-MORALLY-STRONG-DROP-DETSCHED
			"L10|"+RuntimeDetsched, // P-MORALLY-STRONG-DROP-DETSCHED
			"L12|"+RuntimeDetsched, // P-MORALLY-STRONG-DROP-DETSCHED
			"L14|"+RuntimeDetsched, // P-MORALLY-STRONG-DROP-DETSCHED
			"L16|"+RuntimeDetsched, // P-COH-READ-DETSCHED (CoRR)
			"L17|"+RuntimeDetsched, // P-COH-READ-DETSCHED (CoRW)
			"L18|"+RuntimeDetsched, // P-COH-READ-DETSCHED (CoWR)
			"L19|"+RuntimeDetsched, // P-COH-WRITE-DETSCHED (CoWW)
			"L20|"+RuntimeDetsched, // P-ATOMIC-LOST-DETSCHED
			"L21|"+RuntimeDetsched, // P-VC-RACE-SUPPRESS-DETSCHED
			"L22|"+RuntimeDetsched, // P-VC-RACE-SUPPRESS-DETSCHED
			"L23|"+RuntimeDetsched, // P-BARRIER-REORDER-DETSCHED (grid.sync)
			"L24|"+RuntimeDetsched, // P-BARRIER-REORDER-DETSCHED (__syncthreads)
			"L25|"+RuntimeDetsched, // P-VC-RACE-SUPPRESS-DETSCHED
		)
	}
	for _, k := range mustCatch {
		dp, ok := kills[k]
		if !ok || !dp.PlantCaught {
			t.Errorf("required Family 2 plant %s was not caught: %+v", k, dp)
		}
	}
}

func TestFamily3HostAndPlants(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping C++20 host emulator and plant suite in -short mode")
	}
	requireHostCompiler(t)

	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Minute)
	defer cancel()

	suite := BuildFamily3Suite(0x20261120)
	detPath, hasDet := DetschedPath()
	dir := t.TempDir()

	outThreads, err := RunFamily3Host(ctx, filepath.Join(dir, "threads"), RuntimeHostemuThreads, detPath, suite, nil)
	if err != nil {
		t.Fatalf("RunFamily3Host(threads): %v", err)
	}
	outFibers, err := RunFamily3Host(ctx, filepath.Join(dir, "fibers"), RuntimeHostemuFibers, detPath, suite, nil)
	if err != nil {
		t.Fatalf("RunFamily3Host(fibers): %v", err)
	}

	rowsTF := CompareFamily3(outThreads, outFibers, RuntimeHostemuFibers, "host-fibers-vs-threads", LabelTested, false)
	for _, r := range rowsTF {
		if r.Verdict != VerdictBitExact && r.Verdict != VerdictKnownGapUndeclared {
			t.Errorf("f3 threads vs fibers mismatch on %s: %s (%s)", r.RowID, r.Verdict, r.Notes)
		}
	}

	var outDet *Family3Output
	if hasDet {
		outDet, err = RunFamily3Host(ctx, filepath.Join(dir, "detsched"), RuntimeDetsched, detPath, suite, nil)
		if err != nil {
			t.Fatalf("RunFamily3Host(detsched): %v", err)
		}
		rowsDT := CompareFamily3(outThreads, outDet, RuntimeDetsched, "host-detsched-vs-threads", LabelTested, false)
		for _, r := range rowsDT {
			t.Logf("f3 detsched vs threads %-14s: %-24s %s", r.RowID, r.Verdict, r.Notes)
			if r.Verdict != VerdictBitExact && r.Verdict != VerdictKnownGapUndeclared {
				t.Errorf("f3 detsched vs threads mismatch on %s: %s (%s)", r.RowID, r.Verdict, r.Notes)
			}
		}
	}

	kills, err := RunFamily3Plants(ctx, filepath.Join(dir, "plants"), detPath, suite, outThreads, outFibers, outDet)
	if err != nil {
		t.Fatalf("RunFamily3Plants: %v", err)
	}
	for key, dp := range kills {
		t.Logf("f3 plant %-34s compiled=%-5v caught=%-5v status=%-6s %s", key, dp.PlantCompiled, dp.PlantCaught, dp.Status, dp.KillDetail)
		if !dp.PlantCompiled {
			t.Errorf("f3 plant %s (%s) failed to compile: %s", key, dp.PlantID, dp.KillDetail)
		}
		if !dp.PlantCaught {
			t.Errorf("f3 plant %s (%s) was NOT caught: %s", key, dp.PlantID, dp.KillDetail)
		}
	}
}

func TestTableSchemaValidation(t *testing.T) {
	tbl := &Table{
		Version: TableVersion,
		Provenance: Provenance{
			LibCommit:   "test",
			GeneratedAt: time.Now().UTC().Format(time.RFC3339),
			Headers:     map[string]string{"cudahostemu.h": "abc123"},
			Host:        HostProvenance{OS: "darwin", Arch: "arm64", Compiler: "clang"},
		},
		Rows: []Row{{
			RowID:     "F1-FP-FMA",
			Family:    "1-inst",
			Operation: "fmaf",
			Runtime:   RuntimeHostemuThreads,
			Label:     LabelTested,
			Verdict:   VerdictBitExact,
			DetectionPower: DetectionPower{
				PlantID:       "P-FMA-UNFUSE",
				PlantCompiled: true,
				PlantCaught:   true,
				PlantResult:   LabelMeasured,
				Status:        DetectionPowerCaught,
			},
		}},
	}
	if err := tbl.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	sum, err := tbl.SHA256()
	if err != nil || len(sum) != 64 {
		t.Fatalf("SHA256 = %q, %v", sum, err)
	}
	if md := tbl.RenderMarkdown(); len(md) == 0 {
		t.Fatalf("empty RenderMarkdown")
	}

	// Reject MEASURED without GPU provenance.
	bad := *tbl
	bad.Rows = []Row{tbl.Rows[0]}
	bad.Rows[0].Label = LabelMeasured
	if err := bad.Validate(); err == nil {
		t.Errorf("expected Validate error for MEASURED without GPU provenance")
	}

	// Reject CAUGHT without PlantCaught.
	bad2 := *tbl
	bad2.Rows = []Row{tbl.Rows[0]}
	bad2.Rows[0].DetectionPower.PlantCaught = false
	if err := bad2.Validate(); err == nil {
		t.Errorf("expected Validate error for CAUGHT with PlantCaught=false")
	}

	// Reject legacy PROVEN label (PROVED is reserved for Lean proofs).
	bad3 := *tbl
	bad3.Rows = []Row{tbl.Rows[0]}
	bad3.Rows[0].DetectionPower.Status = "PROVEN"
	if err := bad3.Validate(); err == nil {
		t.Errorf("expected Validate error for forbidden status PROVEN")
	}
}

func TestCompareFamily2HostemuScopeNote(t *testing.T) {
	emuRes := map[string]LitmusRunResult{
		"L03": {ID: "L03", Trials: 64, Histogram: map[string]int64{"00": 32, "11": 32}},
		"L06": {ID: "L06", Trials: 64, Histogram: map[string]int64{"00": 32, "11": 32}},
		"L07": {ID: "L07", Trials: 64, Histogram: map[string]int64{"00": 32, "11": 32}},
	}
	for _, rt := range []string{RuntimeHostemuThreads, RuntimeHostemuFibers} {
		rows := CompareFamily2(nil, emuRes, rt, "host-only", LabelTested)
		for _, r := range rows {
			hasNote := strings.Contains(r.Notes, "substitutes unscoped std::atomic_ref")
			wantNote := r.RowID == "L03" || r.RowID == "L07"
			if hasNote != wantNote {
				t.Errorf("%s|%s scope note = %v, want %v (notes=%q)", r.RowID, rt, hasNote, wantNote, r.Notes)
			}
		}
	}
	for _, r := range CompareFamily2(nil, emuRes, RuntimeDetsched, "host-only", LabelTested) {
		if strings.Contains(r.Notes, "substitutes unscoped std::atomic_ref") {
			t.Errorf("%s|detsched unexpectedly carried cudahostemu scope note: %q", r.RowID, r.Notes)
		}
	}
}

// FuzzFamily1Operands exercises fuzztape-drawn operands across cudahostemu
// threads and fibers (pre-compiled once per fuzz invocation).
func FuzzFamily1Operands(f *testing.F) {
	if testing.Short() {
		f.Skip("skipping C++20 host emulator fuzz target in -short mode")
	}
	requireHostCompiler(f)

	seed := make([]byte, 256)
	rng := rand.New(rand.NewPCG(1, 2))
	for i := 0; i < len(seed); i += 8 {
		binary.LittleEndian.PutUint64(seed[i:], rng.Uint64())
	}
	f.Add(seed)

	dir := f.TempDir()
	ctx := context.Background()
	binT, err := CompileFamily1Host(ctx, filepath.Join(dir, "t"), RuntimeHostemuThreads, "", nil)
	if err != nil {
		f.Fatalf("compile threads: %v", err)
	}
	binF, err := CompileFamily1Host(ctx, filepath.Join(dir, "f"), RuntimeHostemuFibers, "", nil)
	if err != nil {
		f.Fatalf("compile fibers: %v", err)
	}

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 32 {
			return
		}
		tp := fuzztape.New(data)
		c := &Family1Corpus{
			F32Unary: make([]uint32, 32),
			F32BinA:  make([]uint32, 32),
			F32BinB:  make([]uint32, 32),
			F32TriA:  make([]uint32, 32),
			F32TriB:  make([]uint32, 32),
			F32TriC:  make([]uint32, 32),
			IntA:     make([]uint32, 32),
			IntB:     make([]uint32, 32),
			IntSel:   make([]uint32, 32),
			ShflVals: make([]uint32, 64),
			ShflCases: []ShflCase{
				{Mask: 0xffffffff, Param: int32(tp.IntN(32)), Width: 32, PredBits: uint32(tp.Uint64())},
				{Mask: 0x000000ff, Param: int32(tp.IntN(8)), Width: 8, PredBits: uint32(tp.Uint64())},
			},
			AtomU32A: make([]uint32, 16),
			AtomU32B: make([]uint32, 16),
			AtomF32A: make([]uint32, 16),
			AtomF32B: make([]uint32, 16),
		}
		for i := range 32 {
			c.F32Unary[i] = DrawF32FromTape(tp)
			c.F32BinA[i] = DrawF32FromTape(tp)
			c.F32BinB[i] = DrawF32FromTape(tp)
			c.F32TriA[i] = DrawF32FromTape(tp)
			c.F32TriB[i] = DrawF32FromTape(tp)
			c.F32TriC[i] = DrawF32FromTape(tp)
			c.IntA[i] = uint32(tp.Uint64())
			c.IntB[i] = uint32(tp.Uint64())
			c.IntSel[i] = uint32(tp.Uint64() & 0xffff)
		}
		for i := range c.ShflVals {
			c.ShflVals[i] = uint32(tp.Uint64())
		}
		for i := range 16 {
			c.AtomU32A[i] = uint32(tp.Uint64())
			c.AtomU32B[i] = uint32(tp.Uint64())
			c.AtomF32A[i] = DrawF32FromTape(tp)
			c.AtomF32B[i] = DrawF32FromTape(tp)
		}
		oT, err := RunFamily1Binary(ctx, binT, c)
		if err != nil {
			t.Fatalf("run threads: %v", err)
		}
		oF, err := RunFamily1Binary(ctx, binF, c)
		if err != nil {
			t.Fatalf("run fibers: %v", err)
		}
		for _, r := range CompareFamily1(oT, oF, c, RuntimeHostemuFibers, "fuzz", LabelTested) {
			if r.Verdict != VerdictBitExact {
				t.Fatalf("fuzz mismatch %s: %s (%s)", r.RowID, r.Verdict, r.Notes)
			}
		}
	})
}

// TestAssembleConformanceV1 re-evaluates Family 2 host runtimes and plants
// against saved GB10 hardware histograms (no GPU job required), normalizes
// Family 1 and Family 3 saved GB10 tables to the CAUGHT detection-power label,
// and emits the unified conformance_v1.{json,md} table. Skips unless
// EMUCONF_ASSEMBLE_DIR is set.
func TestAssembleConformanceV1(t *testing.T) {
	inDir := os.Getenv("EMUCONF_ASSEMBLE_DIR")
	if inDir == "" {
		t.Skip("set EMUCONF_ASSEMBLE_DIR to assemble unified conformance_v1 table from saved GB10 outputs")
	}
	requireHostCompiler(t)
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Minute)
	defer cancel()

	loadTable := func(name string) *Table {
		t.Helper()
		b, err := os.ReadFile(filepath.Join(inDir, name))
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		var tbl Table
		if err := json.Unmarshal(b, &tbl); err != nil {
			t.Fatalf("unmarshal %s: %v", name, err)
		}
		return &tbl
	}
	normalizeDP := func(tbl *Table) {
		if tbl.Provenance.GPU != nil {
			tbl.Provenance.GPU.LockHeldBy = strings.TrimSpace(tbl.Provenance.GPU.LockHeldBy)
		}
		for i := range tbl.Rows {
			dp := &tbl.Rows[i].DetectionPower
			if dp.Status == "PROVEN" {
				dp.Status = DetectionPowerCaught
			}
			if dp.PlantCompiled && dp.PlantResult == "" {
				dp.PlantResult = LabelMeasured
			}
		}
	}

	t1 := loadTable("family1_v1.json")
	t2Saved := loadTable("family2_v1.json")
	t3 := loadTable("family3_v1.json")
	normalizeDP(t1)
	normalizeDP(t3)

	// Extract untouched GB10 MEASURED histograms from saved Family 2 table.
	gpuRes := make(map[string]LitmusRunResult, len(LitmusCatalog))
	for _, r := range t2Saved.Rows {
		if r.Containment == nil || r.Containment.GPUTrials == 0 {
			continue
		}
		if _, exists := gpuRes[r.RowID]; !exists {
			gpuRes[r.RowID] = LitmusRunResult{
				ID:        r.RowID,
				Trials:    r.Containment.GPUTrials,
				Histogram: r.Containment.GPUHistogram,
			}
		}
	}
	if len(gpuRes) != len(LitmusCatalog) {
		t.Fatalf("expected %d saved GB10 litmus histograms, got %d", len(LitmusCatalog), len(gpuRes))
	}

	detPath, hasDet := DetschedPath()
	dir := t.TempDir()
	const hostTrials = 256

	emuT, err := RunFamily2Host(ctx, filepath.Join(dir, "threads"), RuntimeHostemuThreads, detPath, hostTrials, nil)
	if err != nil {
		t.Fatalf("RunFamily2Host(threads): %v", err)
	}
	emuF, err := RunFamily2Host(ctx, filepath.Join(dir, "fibers"), RuntimeHostemuFibers, detPath, hostTrials, nil)
	if err != nil {
		t.Fatalf("RunFamily2Host(fibers): %v", err)
	}
	emuH, err := RunFamily2Hazard(ctx)
	if err != nil {
		t.Fatalf("RunFamily2Hazard: %v", err)
	}
	var emuD map[string]LitmusRunResult
	if hasDet {
		emuD, err = RunFamily2Host(ctx, filepath.Join(dir, "detsched"), RuntimeDetsched, detPath, hostTrials, nil)
		if err != nil {
			t.Fatalf("RunFamily2Host(detsched): %v", err)
		}
	}

	kills, err := RunFamily2Plants(ctx, filepath.Join(dir, "plants"), detPath, hostTrials, emuT, emuF, emuH, emuD)
	if err != nil {
		t.Fatalf("RunFamily2Plants: %v", err)
	}
	for k, dp := range kills {
		t.Logf("f2 plant %-34s compiled=%-5v caught=%-5v status=%-6s %s", k, dp.PlantCompiled, dp.PlantCaught, dp.Status, dp.KillDetail)
	}

	const gpuFlagLabel = "sm_121a inline-PTX cooperative"
	var f2Rows []Row
	f2Rows = append(f2Rows, CompareFamily2(gpuRes, emuT, RuntimeHostemuThreads, gpuFlagLabel, LabelMeasured)...)
	f2Rows = append(f2Rows, CompareFamily2(gpuRes, emuF, RuntimeHostemuFibers, gpuFlagLabel, LabelMeasured)...)
	f2Rows = append(f2Rows, CompareFamily2(gpuRes, emuH, RuntimeHostemuHazard, gpuFlagLabel, LabelMeasured)...)
	if emuD != nil {
		f2Rows = append(f2Rows, CompareFamily2(gpuRes, emuD, RuntimeDetsched, gpuFlagLabel, LabelMeasured)...)
	}
	f2Rows = append(f2Rows, ReferenceRows(t2Saved.Provenance.LibCommit)[1])
	headers := CaptureHeaderHashes(detPath)
	AttachDetectionPower(f2Rows, kills)
	StampHeaderHashes(f2Rows, headers)

	t2 := &Table{
		Version: TableVersion,
		Provenance: Provenance{
			LibCommit:   t2Saved.Provenance.LibCommit,
			GeneratedAt: time.Now().UTC().Format(time.RFC3339),
			Headers:     headers,
			GPU:         t2Saved.Provenance.GPU,
			Host:        CaptureHostProvenance(ctx),
		},
		Rows: f2Rows,
	}
	if t2.Provenance.GPU != nil {
		t2.Provenance.GPU.LockHeldBy = strings.TrimSpace(t2.Provenance.GPU.LockHeldBy)
	}
	if err := t1.Validate(); err != nil {
		t.Fatalf("t1 Validate: %v", err)
	}
	if err := t2.Validate(); err != nil {
		t.Fatalf("t2 Validate: %v", err)
	}
	if err := t3.Validate(); err != nil {
		t.Fatalf("t3 Validate: %v", err)
	}

	unified, err := MergeTables(time.Now().UTC().Format(time.RFC3339), t1, t2, t3)
	if err != nil {
		t.Fatalf("MergeTables: %v", err)
	}

	outDir := os.Getenv("EMUCONF_OUT_DIR")
	if outDir == "" {
		outDir = inDir
	}
	writeOne := func(prefix string, tbl *Table) {
		jb, err := tbl.CanonicalJSON()
		if err != nil {
			t.Fatalf("CanonicalJSON %s: %v", prefix, err)
		}
		sum, err := tbl.SHA256()
		if err != nil {
			t.Fatalf("SHA256 %s: %v", prefix, err)
		}
		md := tbl.RenderMarkdown()
		if err := os.WriteFile(filepath.Join(outDir, prefix+".json"), jb, 0o644); err != nil {
			t.Fatalf("write %s.json: %v", prefix, err)
		}
		if err := os.WriteFile(filepath.Join(outDir, prefix+".md"), []byte(md), 0o644); err != nil {
			t.Fatalf("write %s.md: %v", prefix, err)
		}
		c := tbl.Counts()
		t.Logf("wrote %-16s rows=%-3d caught=%-3d not_yet_counted=%-2d na=%-2d sha256=%s",
			prefix, c.Total, c.Caught, c.NotYetCounted, c.NA, sum)
	}
	writeOne("family1_v1", t1)
	writeOne("family2_v1", t2)
	writeOne("family3_v1", t3)
	writeOne("conformance_v1", unified)
}
