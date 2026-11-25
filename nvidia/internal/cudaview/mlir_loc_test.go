package cudaview

import (
	"bytes"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestMLIRLocations(t *testing.T) {
	defs := `
#loc1 = loc("/source/fa4.py":42:3)
#loc2 = loc("caller"("/source/driver.py":8:2))
#loc3 = loc(fused<"group">[#loc1, #loc2])
#loc4 = loc(callsite(#loc1 at #loc2))
#loc5 = loc(#loc6)
#loc6 = loc(fused[#loc5, #loc1])
#loc7 = loc(#loc7)`
	a, b := SourceLocation{File: "/source/fa4.py", Line: 42, Col: 3}, SourceLocation{File: "/source/driver.py", Line: 8, Col: 2}
	for _, tt := range []struct {
		name, expression string
		want             []SourceLocation
	}{
		{"direct", "#loc1", []SourceLocation{a}},
		{"named", "#loc2", []SourceLocation{b}},
		{"tagged fused", "#loc3", []SourceLocation{a, b}},
		{"callsite", "#loc4", []SourceLocation{a, b}},
		{"recover sibling through cycle", "#loc5", []SourceLocation{a}},
		{"cycle", "#loc7", nil},
		{"inline", `"/source/fa4.py":42:3`, []SourceLocation{a}},
		{"inline fused", "fused[#loc1, #loc2]", []SourceLocation{a, b}},
		{"missing", "#loc99", nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			raw, clean := MLIRTiers("kernel.mlir", "%1 = op loc("+tt.expression+")"+defs)
			if len(clean.Lines) != 1 || len(raw.Lines) != 8 {
				t.Fatalf("line counts raw=%d clean=%d", len(raw.Lines), len(clean.Lines))
			}
			for _, line := range []PipelineLine{raw.Lines[0], clean.Lines[0]} {
				if line.RawLine != 1 || !slices.EqualFunc(line.Locations, tt.want, func(a, b SourceLocation) bool { a.Frame = ""; b.Frame = ""; return a == b }) {
					t.Errorf("line %+v, want %v", line, tt.want)
				}
			}
			if strings.Contains(clean.Lines[0].Text, "loc(") {
				t.Errorf("verbose location survived: %q", clean.Lines[0].Text)
			}
		})
	}
}

func TestCleanMLIRLineMap(t *testing.T) {
	raw := "module {\n#loc1 = loc(\"f.py\":1:2)\n  op loc(#loc1)\n}"
	clean, lines := CleanMLIR(raw)
	if want := "module {\n  op  // f.py:1:2\n}"; clean != want || !slices.Equal(lines, []int{1, 3, 4}) {
		t.Fatalf("clean projection = %q %v, want %q [1 3 4]", clean, lines, want)
	}
	_, supplied := MLIRListings("a.mlir", raw, "a.clean.mlir", "module {\n  op // supplied\n}")
	if supplied.FileName != "a.clean.mlir" || supplied.Lines[1].RawLine != 3 || supplied.Lines[1].Locations[0].Line != 1 {
		t.Fatalf("clean companion lost origin: %+v", supplied)
	}
}

func TestMLIRArtifactTrace(t *testing.T) {
	var paths []string
	for _, name := range []string{"fa4.mlir", "fa4.ptx", "after.sass"} {
		paths = append(paths, filepath.Join("testdata", "mlir", name))
	}
	data, err := ReadArtifacts(paths)
	if err != nil {
		t.Fatal(err)
	}
	if len(data.Tiers) != 4 {
		t.Fatalf("tiers = %v", data.Tiers)
	}
	for i, want := range []struct{ lang, text, key string }{
		{"mlir-raw", "cute.load_tile", "raw:3"},
		{"mlir-clean", "cute.load_tile", "raw:3"},
		{"ptx", "ld.global", "src:/build/attention/fa4.py:42"},
		{"sass", "STL.64", "ptx:fa4:7"},
	} {
		tier := data.Tiers[i]
		if tier.Language != want.lang {
			t.Fatalf("tier %d = %s", i, tier.Language)
		}
		var found bool
		for _, line := range tier.Lines {
			if strings.Contains(line.Text, want.text) && slices.Contains(line.TraceKeys, want.key) {
				found = true
				if want.lang == "sass" {
					trace := line.SpillTrace
					if trace == nil || trace.SASSLine != 4 || !slices.Equal(trace.PTXLines, []int{7}) || len(trace.Origins) != 1 || trace.Origins[0].RawLine != 3 {
						t.Fatalf("spill trace = %+v", trace)
					}
				}
			}
		}
		if !found {
			t.Errorf("%s: missing %s with %s", want.lang, want.text, want.key)
		}
	}
	for _, tt := range []struct{ op, want string }{
		{"STL.64", "STL"}, {"/*0000*/ @P0 STL.64 [R1], R0;", "STL"}, {"LDLK", "LDL"}, {"LD.LOCAL", "LDL"}, {"ST.LOCAL", "STL"}, {"LDG.E", ""}, {"CCTL_L", ""},
	} {
		if got := SpillKind(tt.op); got != tt.want {
			t.Errorf("SpillKind(%q)=%q, want %q", tt.op, got, tt.want)
		}
	}
	var page bytes.Buffer
	if err := Render(&page, data); err != nil {
		t.Fatal(err)
	}
	for _, s := range []string{"Raw MLIR", "Clean MLIR", "trace_ref", "spill_ref", "selectTrace"} {
		if !strings.Contains(page.String(), s) {
			t.Errorf("render missing %s", s)
		}
	}
}

func TestMLIRMultilineAndInlineChain(t *testing.T) {
	var paths []string
	for _, name := range []string{"fa4.mlir", "fa4.ptx", "after.sass"} {
		paths = append(paths, filepath.Join("testdata", "mlir", "upgrade", name))
	}
	data, err := ReadArtifacts(paths)
	if err != nil {
		t.Fatal(err)
	}
	clean := data.Tiers[1].Lines
	if len(clean) < 18 || !strings.HasPrefix(clean[0].Text, "!cute_layout") || !strings.HasPrefix(clean[1].Text, "#map") {
		t.Fatalf("type/attribute aliases lost: %+v", clean)
	}
	header, end := clean[6], clean[9]
	if header.OperationLine != 7 || end.OperationLine != 7 || header.RawLine != 7 || end.RawLine != 10 {
		t.Fatalf("multiline op anchors: %+v, %+v", header, end)
	}
	if got := header.Rollup; got != (SpillRollup{SASS: 4, STL: 2, LDL: 1}) {
		t.Fatalf("rollup = %+v", got)
	}
	if len(header.Locations) != 4 || header.Locations[0].Frame != "fused[0]/callee" ||
		header.Locations[1].Frame != "fused[0]/caller/callee" || header.Locations[2].Frame != "fused[0]/caller/caller" {
		t.Fatalf("nested stack: %+v", header.Locations)
	}
	if !strings.Contains(clean[10].Text, "loc unknown") || len(clean[10].Locations) != 0 {
		t.Fatalf("unknown location: %+v", clean[10])
	}
	if clean[11].OperationLine != 6 || clean[5].OperationLine != 6 {
		t.Fatalf("scf.for location did not bind its header and terminator")
	}
	ptx := data.Tiers[2].Lines[11]
	if len(ptx.Locations) != 3 || ptx.Locations[0].Line != 118 || ptx.Locations[1].Line != 42 || ptx.Locations[2].Line != 9 {
		t.Fatalf("PTX inlined_at chain: %+v", ptx.Locations)
	}
	sass := data.Tiers[3].Lines[5]
	if sass.SpillTrace == nil || len(sass.SpillTrace.Origins) != 1 || sass.SpillTrace.Origins[0].RawLine != 7 ||
		len(sass.SpillTrace.Frames) != 3 {
		t.Fatalf("SASS origin or chain: %+v", sass.SpillTrace)
	}
}

func FuzzMLIRLocations(f *testing.F) {
	f.Add("op loc(#loc0)\n#loc0 = loc(#loc1)\n#loc1 = loc(fused[#loc0, \"fa4.py\":42:7])")
	f.Add("op loc(\")\n#locN = loc(fused<\">\">[\n  callsite(#locN at #locN)\n])")
	f.Add("scf.for {\n return loc(unknown)\n} loc(\"f\":1:0)")
	f.Fuzz(func(t *testing.T, text string) {
		if len(text) > 1<<16 {
			t.Skip()
		}
		raw, _ := MLIRTiers("kernel.mlir", text)
		if len(raw.Lines) != strings.Count(text, "\n")+1 {
			t.Fatal("raw line count changed")
		}
		for _, line := range raw.Lines {
			if len(line.Locations) > 256 {
				t.Fatal("location expansion exceeded its bound")
			}
			for _, p := range line.Locations {
				if p.File == "" || p.Line <= 0 || p.Col < 0 {
					t.Fatalf("invalid location %+v", p)
				}
			}
		}
	})
}

func FuzzCleanMLIR(f *testing.F) {
	f.Add("!layout = !cute.layout\nop loc(#loc1)\n#loc1 = loc(fused[\n \"x\":5:2\n])\n")
	f.Add("op loc(\"unterminated\n#loc = loc(#loc)\n")
	f.Fuzz(func(t *testing.T, text string) {
		if len(text) > 1<<16 {
			t.Skip()
		}
		clean, mapping := CleanMLIR(text)
		if len(mapping) != 0 && len(mapping) != strings.Count(clean, "\n")+1 {
			t.Fatal("bad clean line count")
		}
		rawCount := strings.Count(text, "\n") + 1
		for i, raw := range mapping {
			if raw < 1 || raw > rawCount || (i > 0 && raw <= mapping[i-1]) {
				t.Fatal("invalid raw line map")
			}
		}
	})
}
