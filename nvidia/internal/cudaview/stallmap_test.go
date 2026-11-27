package cudaview

import (
	"bytes"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
)

func TestBindStallmap(t *testing.T) {
	paths := []string{
		filepath.Join("testdata", "mlir", "fa4.mlir"),
		filepath.Join("testdata", "mlir", "fa4.ptx"),
		filepath.Join("testdata", "mlir", "after.sass"),
	}
	data, err := ReadArtifacts(paths)
	if err != nil {
		t.Fatal(err)
	}
	fn := &sass.Function{Instructions: []sass.Instruction{
		{Address: 0, Opcode: "LDG.E"},
		{Address: 16, Opcode: "STL.64"},
		{Address: 32, Opcode: "LDL"},
	}}
	built, err := stallmap.Build("fa4", []limiter.PCSample{
		{Function: "fa4", Offset: 0, Stalls: map[string]uint64{"selected": 4, "long_scoreboard": 1}},
		{Function: "fa4", Offset: 16, Stalls: map[string]uint64{"long_scoreboard": 2}},
		{Function: "fa4", Offset: 32, Stalls: map[string]uint64{"short_scoreboard": 3}},
	}, fn, nil)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(built)
	if err != nil {
		t.Fatal(err)
	}
	m, err := ReadStallmap(bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	if err := BindStallmap(data.Tiers, m); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		lang, text string
		pct        float64
	}{
		{"sass", "STL.64", 20},
		{"sass", "LDG.E", 10},
		{"ptx", "ld.global", 60},
		{"mlir-raw", "cute.load_tile", 60},
		{"mlir-clean", "cute.load_tile", 60},
	} {
		t.Run(tt.lang+"/"+tt.text, func(t *testing.T) {
			for _, tier := range data.Tiers {
				if tier.Language != tt.lang {
					continue
				}
				for _, line := range tier.Lines {
					if !strings.Contains(line.Text, tt.text) {
						continue
					}
					_, selected := line.StallBreakdown["selected"]
					if line.StallPct != tt.pct || selected || !strings.Contains(line.StallTooltip, "10 kernel PC samples") {
						t.Fatalf("line heat = %g, %v, %q, want %g and no selected reason", line.StallPct, line.StallBreakdown, line.StallTooltip, tt.pct)
					}
					return
				}
			}
			t.Fatal("annotated line not found")
		})
	}
	m.PCs[0].Opcode = "MOV"
	if err := BindStallmap(data.Tiers, m); err == nil || !strings.Contains(err.Error(), "does not match") {
		t.Fatalf("wrong SASS binding returned %v", err)
	}
}

func TestReadStallmap(t *testing.T) {
	for _, tt := range []struct {
		name, input, want string
	}{
		{"malformed", `{"schema":`, "read stallmap"},
		{"version", `{"schema":"cudaprof-stallmap/v2"}`, "unsupported schema"},
		{"extra", `{}{}`, "single JSON document"},
		{"count", `{"schema":"cudaprof-stallmap/v1","kernel":"f","total_samples":1,"pcs":[{"offset":0,"samples":1}]}`, "incomplete breakdown"},
		{"duplicate", `{"schema":"cudaprof-stallmap/v1","kernel":"f","pcs":[{"offset":0},{"offset":0}]}`, "duplicate PC"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := ReadStallmap(strings.NewReader(tt.input)); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("ReadStallmap error = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestLimiterAndStallDeltaRender(t *testing.T) {
	base, err := ReadLimiter(strings.NewReader(`{"kernel":"fa4","limiter":"latency","confidence":0.7}`))
	if err != nil {
		t.Fatal(err)
	}
	candidate, err := ReadLimiter(strings.NewReader(`{"kernel":"fa4","limiter":"issue","confidence":0.8,"actions":[{"id":"reduce-instructions","text":"Reduce the instruction count"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	comparison, err := limiter.Compare([]*limiter.Verdict{base}, []*limiter.Verdict{candidate})
	if err != nil {
		t.Fatal(err)
	}
	delta := -12.5
	var html bytes.Buffer
	err = RenderDiff(&html, &DiffViewData{
		BaseLimiter: base, TargetLimiter: candidate, LimiterComparison: comparison,
		ActiveKernel: "fa4", Kernels: []string{"fa4"},
		KernelRows:   map[string][]DiffRow{"fa4": {{Num: 1, StallDelta: delta, StallDeltaKnown: true}}},
		SpillContext: []PipelineTier{{Language: "mlir-raw", Lines: []PipelineLine{{Num: 3, StallDelta: &delta}}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"Limiter verdict", "latency → issue", "reduce-instructions", `"stall_delta":-12.5`, `"stall_delta_known":true`} {
		if !strings.Contains(html.String(), want) {
			t.Errorf("diff HTML missing %q", want)
		}
	}
}

func ExampleReadStallmap() {
	m, err := ReadStallmap(strings.NewReader(`{"schema":"cudaprof-stallmap/v1","kernel":"f","pcs":[{"offset":0,"opcode":"EXIT"}]}`))
	if err != nil {
		panic(err)
	}
	fmt.Println(m.Kernel)
	// Output: f
}

func ExampleReadLimiter() {
	verdict, err := ReadLimiter(strings.NewReader(`{"kernel":"f","limiter":"latency","confidence":0.8}`))
	if err != nil {
		panic(err)
	}
	fmt.Println(verdict.Kernel, verdict.Limiter)
	// Output: f latency
}

func ExampleBindStallmap() {
	tiers := []PipelineTier{{Language: "sass", Lines: []PipelineLine{{Kernel: "f", Opcode: "EXIT", Offset: "0000"}}}}
	m := &stallmap.Map{Kernel: "f", TotalSamples: 4, PCs: []stallmap.PC{
		{Opcode: "EXIT", Samples: 4, Stalls: map[string]uint64{"selected": 3, "wait": 1}},
	}}
	if err := BindStallmap(tiers, m); err != nil {
		panic(err)
	}
	fmt.Println(tiers[0].Lines[0].StallPct)
	// Output: 25
}
