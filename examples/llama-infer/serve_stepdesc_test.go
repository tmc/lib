//go:build !tpu

package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"go/ast"
	"go/printer"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cudaprof"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

func decodeRows(n int) []stepdesc.Row {
	rows := make([]stepdesc.Row, n)
	for i := range rows {
		rows[i] = stepdesc.Row{Token: 1, Pos: int32(10 + i), Slot: int32(i), Seq: uint32(i + 1)}
	}
	return rows
}

func promptRows(slot, start, n int) []stepdesc.Row {
	rows := make([]stepdesc.Row, n)
	for i := range rows {
		rows[i] = stepdesc.Row{Token: 2, Pos: int32(start + i), Slot: int32(slot), Seq: 99}
	}
	return rows
}

func TestServePlanGraphKey(t *testing.T) {
	tests := []struct {
		name    string
		rows    []stepdesc.Row
		outputs int
		tiled   bool
		want    uint64
	}{
		{"one decode row", decodeRows(1), 1, true, serveGraphKey(1, 1, 1, false)},
		{"three decode rows", decodeRows(3), 3, true, serveGraphKey(4, 4, 4, false)},
		{"prefill tile", promptRows(0, 0, 16), 1, true, serveGraphKey(16, 1, 0, true)},
		{"prefill untiled", promptRows(0, 0, 16), 1, false, serveGraphKey(16, 1, 16, false)},
		// 17 rows of one prompt: one tile of 16 and one single row.
		{"tile and single", promptRows(0, 0, 17), 1, true, serveGraphKey(24, 1, 1, true)},
		{"mixed", append(decodeRows(2), promptRows(5, 0, 6)...), 3, true, serveGraphKey(8, 4, 2, true)},
		// Rows of one slot at nonconsecutive positions are not a tile.
		{"gap", []stepdesc.Row{{Slot: 0, Pos: 0}, {Slot: 0, Pos: 2}}, 0, true, serveGraphKey(2, 0, 2, false)},
		{"no outputs", promptRows(0, 0, 4), 0, true, serveGraphKey(4, 0, 0, true)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := servePlanGraphKey(tt.rows, tt.outputs, tt.tiled, 16); got != tt.want {
				t.Errorf("servePlanGraphKey = %#x, want %#x", got, tt.want)
			}
		})
	}
}

func TestServeGraphKeyInjective(t *testing.T) {
	seen := map[uint64][4]int{}
	for _, rows := range serveWidths(2048) {
		for _, outs := range append([]int{0}, serveWidths(128)...) {
			for _, singles := range append([]int{0}, serveWidths(64)...) {
				for tiles := range 2 {
					k := serveGraphKey(rows, outs, singles, tiles == 1)
					v := [4]int{rows, outs, singles, tiles}
					if old, ok := seen[k]; ok {
						t.Fatalf("key %#x for both %v and %v", k, old, v)
					}
					seen[k] = v
				}
			}
		}
	}
}

func TestServeDescPlanner(t *testing.T) {
	correlate := false
	p := &serveDescPlanner{eager: true, tiled: true, tile: 16, epoch: 1, correlating: func() bool { return correlate }}
	rows := append(decodeRows(2), promptRows(4, 0, 3)...)
	d, err := p.plan(rows, []int{0, 1, 4})
	if err != nil {
		t.Fatal(err)
	}
	if d.StepID != 1 || d.Epoch != 1 || d.Flags != stepdesc.Eager || !d.Active(0) || d.RankTokens[0] != 5 {
		t.Fatalf("header = %+v", d.Header)
	}
	if d.GraphKey != servePlanGraphKey(rows, 3, true, 16) || !slices.Equal(d.Outputs, []uint32{0, 1, 4}) || !slices.Equal(d.Rows, rows) {
		t.Fatalf("descriptor = %+v", d)
	}
	if _, err := d.MarshalBinary(); err != nil {
		t.Fatal(err)
	}
	correlate = true
	d, err = p.plan(rows[:1], []int{0})
	if err != nil {
		t.Fatal(err)
	}
	if d.StepID != 2 || d.Flags != stepdesc.Eager|stepdesc.Correlate || len(d.Rows) != 1 || d.RankTokens[0] != 1 {
		t.Fatalf("second step header = %+v", d.Header)
	}
	if _, err := p.plan(rows, []int{5}); err == nil {
		t.Error("plan accepted an output past the rows")
	}
}

// TestDescriptorSettingMidRun is the side-channel control on the host: a
// setting changed in the process mid-run, without the planner, reaches no
// step whose descriptor was already written, and reaches the next one
// because the planner reads it.
func TestDescriptorSettingMidRun(t *testing.T) {
	t.Cleanup(func() { cudaprof.Correlate(cupti.ExternalCorrelationKindInvalid) })
	cudaprof.Correlate(cupti.ExternalCorrelationKindInvalid)
	p := &serveDescPlanner{tiled: true, tile: 16, epoch: 1, correlating: serveLiveCorrelating}
	d, err := p.plan(decodeRows(1), []int{0})
	if err != nil {
		t.Fatal(err)
	}
	ctl := serveStepControlOf(d)
	if ctl.correlating() || serveLiveCorrelating() {
		t.Fatal("correlation on before the change")
	}
	// The change, made directly in the process.
	cudaprof.Correlate(cupti.ExternalCorrelationKindCustom0)
	if !serveLiveCorrelating() {
		t.Fatal("control failed: the process change did not take")
	}
	if ctl.correlating() {
		t.Fatal("the running step's executor saw a setting its descriptor does not carry")
	}
	d, err = p.plan(decodeRows(1), []int{0})
	if err != nil {
		t.Fatal(err)
	}
	if d.Flags&stepdesc.Correlate == 0 || !serveStepControlOf(d).correlating() {
		t.Fatal("the next descriptor does not carry the change")
	}
}

func TestServeStepControlOf(t *testing.T) {
	for _, f := range []stepdesc.Flags{0, stepdesc.Eager, stepdesc.Correlate, stepdesc.Eager | stepdesc.Correlate} {
		c := serveStepControlOf(&stepdesc.Descriptor{Header: stepdesc.Header{Flags: f, GraphKey: 7}})
		if c.eager != (f&stepdesc.Eager != 0) || c.correlating() != (f&stepdesc.Correlate != 0) || c.graphKey != 7 {
			t.Errorf("flags %v: control %+v", f, c)
		}
	}
}

func writeSafetensors(t *testing.T, path, header string, weights []byte) {
	t.Helper()
	var b bytes.Buffer
	binary.Write(&b, binary.LittleEndian, uint64(len(header)))
	b.WriteString(header)
	b.Write(weights)
	if err := os.WriteFile(path, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestServeModelHash(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.safetensors")
	const header = `{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}`
	cfg := ModelConfig{HiddenSize: 64, NumHiddenLayers: 2}
	hash := func() string {
		t.Helper()
		h, err := serveModelHash(dir, cfg)
		if err != nil {
			t.Fatal(err)
		}
		return h
	}
	writeSafetensors(t, path, header, []byte{1, 2, 3, 4})
	base := hash()
	if hash() != base {
		t.Fatal("hash is not deterministic")
	}
	writeSafetensors(t, path, header, []byte{9, 9, 9, 9})
	if hash() != base {
		t.Error("hash changed with weight bytes; it is documented as a header hash")
	}
	writeSafetensors(t, path, strings.Replace(header, "BF16", "F16 ", 1), []byte{1, 2, 3, 4})
	if hash() == base {
		t.Error("hash did not change with the tensor header")
	}
	writeSafetensors(t, path, header, []byte{1, 2, 3, 4})
	cfg.NumHiddenLayers = 3
	if hash() == base {
		t.Error("hash did not change with the model config")
	}
	writeSafetensors(t, path, `{"w"`, nil)
	if err := os.WriteFile(path, []byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f, '{'}, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := serveModelHash(dir, cfg); err == nil {
		t.Error("hash accepted a header larger than its file")
	}
	if _, err := serveModelHash(t.TempDir(), cfg); err == nil {
		t.Error("hash accepted a directory with no safetensors")
	}
}

func TestCheckServeDescPreamble(t *testing.T) {
	settings := serveDescSettings{Slots: 16, MaxRows: 512, PrefillRows: 512, Tiled: true, MaxSeqLen: 2048}
	pre, err := newServeDescPreamble("sha256:m", settings)
	if err != nil {
		t.Fatal(err)
	}
	if err := checkServeDescPreamble(pre, "sha256:m", settings); err != nil {
		t.Fatalf("matching preamble refused: %v", err)
	}
	// Eager and the environment may differ: the descriptor states eager
	// per step.
	other := settings
	other.Eager = true
	other.Env = map[string]string{"LLAMA_SERVE_EAGER": "1"}
	if err := checkServeDescPreamble(pre, "sha256:m", other); err != nil {
		t.Errorf("eager difference refused: %v", err)
	}
	if err := checkServeDescPreamble(pre, "sha256:other", settings); err == nil {
		t.Error("other model accepted")
	}
	for _, mut := range []func(*serveDescSettings){
		func(s *serveDescSettings) { s.Slots = 8 },
		func(s *serveDescSettings) { s.MaxRows = 2048 },
		func(s *serveDescSettings) { s.Tiled = false },
		func(s *serveDescSettings) { s.FP8 = true },
		func(s *serveDescSettings) { s.Trace = true },
		func(s *serveDescSettings) { s.MaxSeqLen = 4096 },
	} {
		s := settings
		mut(&s)
		if err := checkServeDescPreamble(pre, "sha256:m", s); err == nil {
			t.Errorf("settings %+v accepted against %+v", s, settings)
		}
	}
	var got serveDescSettings
	if err := json.Unmarshal(pre.Settings, &got); err != nil || got.Slots != 16 {
		t.Errorf("preamble settings = %s, %v", pre.Settings, err)
	}
}

func TestServeSettingsEnv(t *testing.T) {
	env := serveSettingsEnv([]string{"LLAMA_SERVE_EAGER=1", "HOME=/x", "CUDAPROF_CORRELATE=1", "PATH=/bin"})
	if len(env) != 2 || env["LLAMA_SERVE_EAGER"] != "1" || env["CUDAPROF_CORRELATE"] != "1" {
		t.Errorf("serveSettingsEnv = %v", env)
	}
}

func TestServeReplayFiles(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "steps.log")
	for _, name := range []string{path, path + ".1", path + ".2"} {
		if err := os.WriteFile(name, nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	files, err := serveReplayFiles(path)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{path + ".2", path + ".1", path}; !slices.Equal(files, want) {
		t.Errorf("serveReplayFiles = %v, want %v", files, want)
	}
}

// TestDescriptorOffPathIsLive pins that serving with the descriptor flags
// unset runs exactly the code main ran. The flags default off; the backend
// then has no planner and calls runTraced, as main does; run and runTraced
// are runWith with a nil control;
// every use of the control in runWith is under ctl != nil; and the two
// expressions the seam replaced are what main had: graph(sh) is
// graphFor(sh, s.eager), and s.correlating, with s.correlate nil as only
// runWith's control branch changes it, is serveLiveCorrelating, which
// returns main's expression. It checks source structure, not a GPU run;
// the token-identity run on the L4 is in the lane 82 GPU plan.
func TestDescriptorOffPathIsLive(t *testing.T) {
	if opts := serveDescriptorOptionsFromFlags(); opts.enabled || opts.logPath != "" {
		t.Fatalf("descriptor options default to %+v", opts)
	}
	src := parseStepSource(t, ".", nil)
	text := func(n ast.Node) string {
		var b bytes.Buffer
		if err := printer.Fprint(&b, src.fset, n); err != nil {
			t.Fatal(err)
		}
		return b.String()
	}
	body := func(fn string) []ast.Stmt {
		d := src.funcs[fn]
		if d == nil {
			t.Fatalf("no function %s", fn)
		}
		return d.Body.List
	}
	if b := body("serveBackend.initDescriptors"); text(b[0]) != "if !opts.enabled {\n\treturn nil\n}" {
		t.Errorf("initDescriptors does not start by returning when disabled: %s", text(b[0]))
	}
	if b := body("serveBackend.runStep"); len(b) < 2 || text(b[1]) != "if p == nil {\n\treturn b.step.runTraced(ctx, rows, outputs, plan)\n}" {
		t.Errorf("runStep does not call runTraced when no planner is set")
	}
	if b := body("serveStep.run"); len(b) != 1 || text(b[0]) != "return s.runWith(ctx, rows, outputs, nil, nil)" {
		t.Errorf("run is not runWith with a nil trace plan and control")
	}
	if b := body("serveStep.runTraced"); len(b) != 1 || text(b[0]) != "return s.runWith(ctx, rows, outputs, plan, nil)" {
		t.Errorf("runTraced is not runWith with a nil control")
	}
	if b := body("serveStep.graph"); len(b) != 1 || text(b[0]) != "return s.graphFor(sh, s.eager)" {
		t.Errorf("graph is not graphFor(sh, s.eager)")
	}
	if b := body("serveStep.correlating"); len(b) != 2 || text(b[0]) != "if s.correlate == nil {\n\treturn serveLiveCorrelating()\n}" {
		t.Errorf("correlating is not serveLiveCorrelating when s.correlate is nil")
	}
	if b := body("serveLiveCorrelating"); len(b) != 1 || text(b[0]) != "return cudaprof.CorrelationDisposition() != cudaprof.CorrelationOff" {
		t.Errorf("serveLiveCorrelating is not main's correlation test: %s", text(b[0]))
	}

	// Every use of ctl in runWith is in the condition or body of an
	// if ctl != nil.
	rw := src.funcs["serveStep.runWith"]
	guarded := map[*ast.Ident]bool{}
	ast.Inspect(rw.Body, func(n ast.Node) bool {
		if is, ok := n.(*ast.IfStmt); ok && text(is.Cond) == "ctl != nil" {
			ast.Inspect(is, func(m ast.Node) bool {
				if id, ok := m.(*ast.Ident); ok && id.Name == "ctl" {
					guarded[id] = true
				}
				return true
			})
		}
		return true
	})
	uses := 0
	ast.Inspect(rw.Body, func(n ast.Node) bool {
		if id, ok := n.(*ast.Ident); ok && id.Name == "ctl" {
			uses++
			if !guarded[id] {
				t.Errorf("runWith uses ctl outside if ctl != nil at %s", src.fset.Position(id.Pos()))
			}
		}
		return true
	})
	if uses == 0 {
		t.Error("runWith does not use ctl; the walk found nothing to check")
	}
	// eager is s.eager unless ctl set it, and only graphFor reads it.
	if b := rw.Body.List; !slices.ContainsFunc(b, func(st ast.Stmt) bool { return text(st) == "eager := s.eager" }) {
		t.Error("runWith does not start eager from s.eager")
	}

	// s.correlate is set only by runWith: under ctl != nil, and back to nil.
	var sets []string
	for _, f := range src.files {
		ast.Inspect(f, func(n ast.Node) bool {
			fd, ok := n.(*ast.FuncDecl)
			if !ok {
				return true
			}
			ast.Inspect(fd, func(m ast.Node) bool {
				as, ok := m.(*ast.AssignStmt)
				if !ok {
					return true
				}
				for i, l := range as.Lhs {
					if sel, ok := l.(*ast.SelectorExpr); ok && sel.Sel.Name == "correlate" && text(sel.X) == "s" {
						sets = append(sets, fd.Name.Name+": "+text(l)+" = "+text(as.Rhs[i]))
					}
				}
				return true
			})
			return false
		})
	}
	slices.Sort(sets)
	want := []string{"runWith: s.correlate = ctl.correlating", "runWith: s.correlate = nil"}
	if !slices.Equal(sets, want) {
		t.Errorf("assignments to correlate = %q, want %q", sets, want)
	}
}
