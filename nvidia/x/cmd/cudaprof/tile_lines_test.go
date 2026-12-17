package main

import (
	"bytes"
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/cudaview"
	"github.com/tmc/lib/nvidia/x/isa/lineinfo"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

const nativeGoSASS = `//--------------------- .text.tile_add --------------------------
.section .text.tile_add,"ax",@progbits
tile_add:
.text.tile_add:
//## File "/build/tiles.go", line 3
/*0000*/ LDG.E R0, [R2];
/*0010*/ FADD R0, R1, R0;
//## File "/build/tiles.go", line 4
/*0020*/ STG.E [R2], R0;
`

const nativeGoSource = "package kernels\nfunc add() {\n v := load()\n store(v)\n}\n"

func nativeGoProfile() *profile.Profile {
	p := &profile.Profile{SampleType: []*profile.ValueType{{Type: "stall_wait", Unit: "count"}}}
	projectCountsWithCode(&cudaprof.Capture{Profile: p}, pcSampleType, "count", []deviceCount{
		{ModuleID: 3, Function: "tile_add", Offset: 0, Value: 3},
		{ModuleID: 3, Function: "tile_add", Offset: 0x10, Value: 2},
		{ModuleID: 3, Function: "tile_add", Offset: 0x18, Value: 5},
	}, nil)
	for _, s := range p.Sample {
		s.Value[0] = s.Value[1]
	}
	return p
}

func TestTileIRNativePC(t *testing.T) {
	dis, err := sass.ParseString(nativeGoSASS)
	if err != nil {
		t.Fatal(err)
	}
	code := &moduleCode{dis: dis}
	for _, name := range []string{"tile", "TILE_ADD", ""} {
		if got, n, file, line := code.resolve(name, 0); got != name || n != 0 || file != "" || line != 0 {
			t.Errorf("absent symbol %q resolved to %s %d %s:%d", name, got, n, file, line)
		}
	}
	p := nativeGoProfile()
	a := lineinfo.Attribute(lineinfo.Unit{Name: "tile_add"}, "", dis)
	got, err := lineProfile(p, a, "tile_add", pcSampleType)
	if err != nil {
		t.Fatal(err)
	}
	site := lineinfo.Site{File: "/build/tiles.go", Line: 3}
	if got.Sites[site] != 5 || got.Unresolved != 5 || got.Total() != 10 {
		t.Errorf("raw offsets: %+v", got)
	}
	// The ordinal is evidence of another build if it points elsewhere.
	p.Sample[0].Location[0] = stack([]frame{{"tile_add.SASS", "image.sass", 3}}).Location[0]
	got, err = lineProfile(p, a, "tile_add", pcSampleType)
	if err != nil {
		t.Fatal(err)
	}
	if got.Unresolved != 8 || got.Sites[site] != 2 {
		t.Errorf("conflicting ordinal was charged to a program line: %+v", got)
	}
}

func TestTileIRNativeSourceView(t *testing.T) {
	for _, table := range []bool{false, true} {
		c := &cudaprof.Capture{Profile: nativeGoProfile(), Files: map[string][]byte{
			"workload.go": []byte("package main\nfunc main(){}"),
			"tiles.go":    []byte(nativeGoSource),
		}}
		mod := cudaprof.Module{ID: "image", DriverID: 3, ImageSHA256: strings.Repeat("a", 64)}
		if table {
			dis, err := sass.ParseString(nativeGoSASS)
			if err != nil {
				t.Fatal(err)
			}
			data, err := json.Marshal(cudaprof.NewInstructionTable(mod.ImageSHA256, dis, func(string) bool { return true }))
			if err != nil {
				t.Fatal(err)
			}
			mod.Code.Instructions = "image.instructions.json"
			c.Files[mod.Code.Instructions] = data
		} else {
			mod.Code.SASS = "image.sass"
			c.Files[mod.Code.SASS] = []byte(nativeGoSASS)
		}
		c.Modules = []cudaprof.Module{mod}
		// A module can carry code without any samples.
		p := c.Profile
		c.Profile = nil
		if _, err := buildPipelineViewData(c, "capture", "tile_add"); err != nil {
			t.Fatal(err)
		}
		c.Profile = p
		data, err := buildPipelineViewData(c, "capture", "tile_add")
		if err != nil {
			t.Fatal(err)
		}
		tiers := data.KernelTiers["tile_add"]
		if len(tiers) == 0 {
			t.Errorf("table=%t: missing kernel, got %q", table, data.Kernels)
			continue
		}
		goTier := tiers[0]
		if goTier.FileName != "tiles.go" || len(goTier.Lines) != 2 || goTier.Lines[0].Num != 3 || goTier.Lines[1].Num != 4 {
			t.Errorf("table=%t: Go tier = %+v", table, goTier)
			continue
		}
		l := goTier.Lines[0]
		if !slices.Contains(l.TraceKeys, "src:/build/tiles.go:3") || l.StallPct != 50 || goTier.Lines[1].StallPct != 0 {
			t.Errorf("table=%t: missing trace or wrong heat: %+v", table, goTier.Lines)
		}
		stalls := stallmap.Map{Schema: stallmap.Schema, Kernel: "tile_add", TotalSamples: 10, PCs: []stallmap.PC{
			{Opcode: "LDG.E", Samples: 6, Stalls: map[string]uint64{"wait": 2, "selected": 4}},
			{Offset: 0x10, Opcode: "FADD", Samples: 4, Stalls: map[string]uint64{"wait": 4}},
		}}
		path := t.TempDir() + "/stalls.json"
		writeViewJSON(t, path, stalls)
		if err := attachViewProfile(data, c, viewProfilePaths{stallmap: path}); err != nil {
			t.Fatal(err)
		}
		if got := data.KernelTiers["tile_add"][0].Lines[0].StallPct; got != 60 {
			t.Errorf("table=%t: sidecar heat %g, want 60", table, got)
		}
		var out bytes.Buffer
		if err := cudaview.WriteSnapshot(&out, data); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(out.String(), "src:/build/tiles.go:3") {
			t.Errorf("table=%t: snapshot lacks Go source link", table)
		}
	}
}

func TestTileIRAmbiguousModuleAndSource(t *testing.T) {
	c := &cudaprof.Capture{Profile: nativeGoProfile(), Files: map[string][]byte{
		"a/tiles.go": []byte(nativeGoSource), "b/tiles.go": []byte("package wrong"),
		"image.sass": []byte(nativeGoSASS),
	}, Code: cudaprof.CodeFiles{SASS: "image.sass"}}
	data, err := buildPipelineViewData(c, "ambiguous", "tile_add")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.Join(data.Diagnostics, " "), "ambiguous") {
		t.Errorf("conflicting Go snapshots selected without a diagnostic: %v", data.Diagnostics)
	}
	c.Modules = []cudaprof.Module{{ID: "a", DriverID: 3, Code: c.Code}, {ID: "b", DriverID: 4, Code: c.Code}}
	if _, err := kernelModule(c, "tile_add"); err == nil {
		t.Error("diff guessed which module defined tile_add")
	}
	c.Modules[1].DriverID = 3
	if err := printCaptureLines(&bytes.Buffer{}, c, "tile_add", pcSampleType, "profile"); err == nil {
		t.Error("same driver ID bound to multiple modules")
	}
}

func TestLinesDispatch(t *testing.T) {
	_, path := testCaptureWithLines(t)
	cmd, ok := lookupCommand("lines")
	if !ok {
		t.Fatal("missing lines command")
	}
	for _, args := range [][]string{{"lines", path}, {"lines", "fused_gate", path}, {"lines", "-sample", "stall_wait", "fused_gate", path}} {
		if err := cmd.invoke(args); err != nil {
			t.Errorf("cudaprof %v: %v", args, err)
		}
	}
}

type tileTestResolver struct{}

const tileText = "  %x = get_tile_block_id : tile<i32> // </script><script>"

func (tileTestResolver) ResolvePC(_ cuptix.ModuleID, name string, pc uint64) cuptix.CodeLocation {
	if name != "tile_add" || pc != 0 {
		return cuptix.CodeLocation{}
	}
	return cuptix.CodeLocation{
		Resolved: true, KernelName: name, SASSLine: 1,
		PTXFile: "image.ptx", PTXLine: 49,
		TileFile: "opaque", TileLine: 3, TileSource: tileText,
	}
}

func TestTileIRProfileFrames(t *testing.T) {
	dis, err := sass.ParseString(nativeGoSASS)
	if err != nil {
		t.Fatal(err)
	}
	mod := cudaprof.Module{ID: "image", DriverID: 3, ImageSHA256: strings.Repeat("a", 64)}
	c := &cudaprof.Capture{
		Profile: &profile.Profile{}, Modules: []cudaprof.Module{mod},
		CodeUnavailable: map[string]string{"source": "fixture", "ptx": "fixture", "cubin": "fixture", "sass": "fixture"},
		Files:           map[string][]byte{"tiles.go": []byte(nativeGoSource)},
	}
	code := map[uint32]*moduleCode{3: {name: mod.ID, dis: dis, resolver: tileTestResolver{}}}
	projectCountsWithCode(c, pcSampleType, "count", []deviceCount{
		{ModuleID: 3, Function: "tile_add", Value: 6},
		{ModuleID: 3, Function: "tile_add", Offset: 8, Value: 4},
	}, code)
	if err := attachInstructionTables(c, code); err != nil {
		t.Fatal(err)
	}
	var b bytes.Buffer
	if err := cudaprof.Write(&b, c); err != nil {
		t.Fatal(err)
	}
	c, err = cudaprof.Read(&b)
	if err != nil {
		t.Fatal(err)
	}
	s := c.Profile.Sample[0]
	if len(s.Location) != 4 || !slices.Equal(s.Label[tileSourceLabel], []string{tileText}) {
		t.Fatalf("sample %v labels %v", s.Location, s.Label)
	}
	want := []frame{{"tile_add.SASS", "image.sass", 1}, {"tile_add.PTX", "image.ptx", 49}, {"tile_add.TileIR", "opaque", 3}, {"tile_add", "/build/tiles.go", 3}}
	for i, l := range s.Location {
		f := l.Line[0]
		if got := (frame{f.Function.Name, f.Function.Filename, f.Line}); got != want[i] {
			t.Errorf("frame %d = %+v, want %+v", i, got, want[i])
		}
	}
	if s := c.Profile.Sample[1]; len(s.Location) != 2 || len(s.Label[tileSourceLabel]) != 0 || deviceFrames(s).site.File != "" {
		t.Errorf("unknown PC gained a source frame: %v", s)
	}
	b.Reset()
	if err := printCaptureLines(&b, c, "tile_add", "", "profile"); err != nil {
		t.Fatal(err)
	}
	if out := b.String(); !strings.Contains(out, "tiles.go:3") || !strings.Contains(out, "4 at unresolved PCs") {
		t.Errorf("offline lines:\n%s", out)
	}
	data, err := buildPipelineViewData(c, "capture", "tile_add")
	if err != nil {
		t.Fatal(err)
	}
	l := data.KernelTiers["tile_add"][4].Lines[1]
	if l.PTXLine != 49 || !strings.Contains(l.HoverDoc, "opaque:3") || !strings.Contains(l.HoverDoc, tileText) {
		t.Errorf("missing intermediate coordinates or text: %+v", l)
	}
	b.Reset()
	if err := cudaview.Render(&b, data); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(b.String(), "get_tile_block_id") || strings.Contains(b.String(), tileText) {
		t.Error("viewer lost source text or rendered it as HTML")
	}
	resolveSourceLocations(c.Profile, map[string][]byte{"unrelated.cu": []byte("void tile_add() {}\n")}, "")
	if f := deviceFrames(c.Profile.Sample[0]); f.site.File != "/build/tiles.go" {
		t.Errorf("rewrote Go source: %+v", f)
	}
	if f := deviceFrames(c.Profile.Sample[1]); f.site.File != "" {
		t.Errorf("unknown PC mapped to kernel definition: %+v", f)
	}
}

func TestTileIRUnknownOffset(t *testing.T) {
	c := &cudaprof.Capture{Profile: nativeGoProfile(), Code: cudaprof.CodeFiles{SASS: "image.sass"}, Files: map[string][]byte{"image.sass": []byte(nativeGoSASS)}}
	p := c.Profile
	p.Sample[0].NumLabel = nil
	p.Sample[1].NumLabel = nil
	p.Sample[1].Label[pcOffsetLabel] = []string{"0x10"}
	p.Sample[2].NumLabel[pcOffsetLabel] = []int64{0, 16}
	dis, err := captureDisassembly(c)
	if err != nil {
		t.Fatal(err)
	}
	got, err := lineProfile(p, lineinfo.Attribute(lineinfo.Unit{}, "", dis), "tile_add", pcSampleType)
	if err != nil {
		t.Fatal(err)
	}
	if got.Unresolved != 8 || got.Total() != 10 {
		t.Errorf("missing, string, and malformed offsets: %+v", got)
	}
	m, _ := extractSASSStallMap(c, []string{"tile_add"})
	if info, total := m.lookup("tile_add", 0); info != nil || total != 10 {
		t.Errorf("unknown PCs became PC zero: %+v, %d", info, total)
	}
	if info, _ := m.lookup("tile_add", 16); info == nil || info.totalStalls != 2 {
		t.Errorf("missing in-process sample: %+v", info)
	}
	s := stack([]frame{{"tile_add.SASS", "image.sass", 0}, {"tile_add.TileIR", "opaque", 3}, {"main.main", "main.go", 12}})
	if f := deviceFrames(s); f.site.File != "" {
		t.Errorf("host caller became kernel source: %+v", f)
	}
}
