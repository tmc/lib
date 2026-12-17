package cudaevidence

import (
	"fmt"
	"html"
	"html/template"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func ExamplePanels() {
	var ps Panels
	ps.Add("Run", &cudaprof.Capture{})
	page, err := ps.HTML()
	fmt.Println(strings.Contains(string(page), "No PC profile records"), err)
	// Output: true <nil>
}

func TestPanelMixedFrames(t *testing.T) {
	frame := func(name, file string, n int64) profile.Line {
		return profile.Line{Function: &profile.Function{Name: name, Filename: file}, Line: n}
	}
	p := &profile.Profile{SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}, {Type: "pc_samples", Unit: "samples"}, {Type: "stall_other", Unit: "samples"}}, Sample: []*profile.Sample{
		{Value: []int64{956, 0, 0}, Label: map[string][]string{"correlation": {"957"}, "name": {"K"}}, Location: []*profile.Location{
			{Line: []profile.Line{frame("K", "", 0)}},
			{Line: []profile.Line{frame("launch", "host.cc", 20), frame("caller", "api.c", 4)}},
			{Line: []profile.Line{frame("run", "main.go", 23)}},
			{Line: []profile.Line{frame("bridge", "lib.rs", 8)}},
			{Line: []profile.Line{frame("</script>", "app.py", 15)}},
		}},
		{Value: []int64{0, 17, 17}, Label: map[string][]string{"module_id": {"12"}}, NumLabel: map[string][]int64{"pc_offset": {0}}, Location: []*profile.Location{
			{Line: []profile.Line{frame("K.SASS", "m.sass", 1)}}, {Line: []profile.Line{frame("K.PTX", "m.ptx", 5)}}, {Line: []profile.Line{frame("K.TileIR", "m.tile", 7)}},
		}},
	}}
	c := &cudaprof.Capture{Profile: p, Files: map[string][]byte{"capture-status.json": []byte(`{"status":{"pc_sampling":{"dropped":2},"pc_samples":[{"module_id":12,"function":"K","offset":0,"samples":17,"reasons":{"smsp__pcsamp_warps_issue_stalled_sleeping":17}}]}}`)}}
	var ps Panels
	ps.Add("a<script>", c)
	for _, render := range []func() (template.HTML, error){ps.HTML, ps.StaticHTML} {
		page, err := render()
		if err != nil {
			t.Fatal(err)
		}
		for _, want := range []string{"inline launch host.cc:20", "caller api.c:4", "run main.go:23", "bridge lib.rs:8", "app.py:15", "correlation=957", "kernel_time 956 nanoseconds", "pc_samples 17 samples", "sleeping · 17 samples → stall_other", "dropped=2", "m.sass:1", "m.ptx:5", "m.tile:7", "+0x0"} {
			if !strings.Contains(html.UnescapeString(string(page)), want) {
				t.Errorf("missing %q", want)
			}
		}
		if strings.Contains(string(page), "a<script>") || strings.Contains(string(page), "K:0") {
			t.Fatal("unsafe or invented location")
		}
	}
	if ps[0].PCs != 1 || strings.Contains(ps[0].Rows[0].Values, "kernel_time") {
		t.Fatal("PC and activity dimensions conflated")
	}
}
func TestPanelCoverage(t *testing.T) {
	var ps Panels
	ps.Add("missing", &cudaprof.Capture{Files: map[string][]byte{"capture-status.json": []byte("{")}})
	p := &ps[0]
	for i := 0; i <= maxRows; i++ {
		p.add(row{Kind: "Host"})
	}
	if p.Total != maxRows+1 || len(p.Rows) != maxRows || !strings.Contains(strings.Join(p.Coverage, " "), "unknown") {
		t.Fatalf("retained %d of %d, %v", len(p.Rows), p.Total, p.Coverage)
	}
}
