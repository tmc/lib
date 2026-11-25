package advise

import (
	"fmt"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestCLCAdvice(t *testing.T) {
	for _, tt := range []struct {
		name, arch, opcode string
		grid, cluster      int
		nanos              int64
		want               string
	}{
		{"healthy", "sm_103a", "UGETNEXTWORKID", 1024, 2, 900000, ""},
		{"small grid", "sm_103a", "UGETNEXTWORKID", 152, 2, 900000, "clc-misconfigured-grid"},
		{"split cluster", "sm_103a", "UGETNEXTWORKID", 1023, 2, 900000, "clc-misconfigured-grid"},
		{"partial wave", "sm_103a", "NOP", 180, 0, 900000, "clc-wave-tail-candidate"},
		{"base capture target", "sm_103", "NOP", 180, 0, 900000, "clc-wave-tail-candidate"},
		{"pre Blackwell", "sm_90a", "NOP", 180, 0, 900000, ""},
		{"tiny", "sm_103a", "NOP", 180, 0, 1000, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cap := &obsprofcore.Capture{
				SystemInfo: &obsprofcore.SystemInfo{SMArch: tt.arch, SMCount: 152},
				Code:       obsprofcore.CodeFiles{SASS: "k.sass"},
				Files: map[string][]byte{
					"k.sass":          buildSASS("k", []string{tt.opcode}),
					"activities.json": []byte(fmt.Sprintf(`[{"name":"k","grid":[%d,1,1],"cluster":[%d,1,1]}]`, tt.grid, tt.cluster)),
				},
				Profile: &profile.Profile{
					SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
					Sample: []*profile.Sample{
						{Label: map[string][]string{"kernel": {"k"}}, Value: []int64{tt.nanos}},
						{Label: map[string][]string{"kernel": {"other"}}, Value: []int64{10000000}},
					},
				},
			}
			report, err := Analyze(cap)
			if err != nil {
				t.Fatal(err)
			}
			var got string
			for _, item := range report.Items {
				if strings.HasPrefix(item.Rule, "clc-") {
					if got != "" {
						t.Fatalf("duplicate CLC findings: %s, %s", got, item.Rule)
					}
					got = item.Rule
					if !strings.Contains(item.Finding, fmt.Sprintf("grid_ctas=%d", tt.grid)) ||
						!strings.Contains(item.Finding, "sm_count=152") ||
						!strings.Contains(item.Finding, "ugetnextworkid_count=") ||
						(got == "clc-wave-tail-candidate" && !strings.Contains(item.Finding, "tail_waste_pct=40.8")) {
						t.Errorf("missing launch evidence: %s", item.Finding)
					}
				}
			}
			if got != tt.want {
				t.Fatalf("CLC rule = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestCLCStaticGridDurationControl(t *testing.T) {
	k := clcGeometry{kernel: "k", grid: 304}
	if _, ok := clcFinding(k, 0, 152, true, false, false); ok {
		t.Fatal("static grid alone fired advisory")
	}
	if item, ok := clcFinding(k, 0, 152, true, true, false); !ok || item.Rule != "clc-wave-tail-candidate" {
		t.Fatalf("variable static grid = %+v, %v", item, ok)
	}
}

func TestCLCOverlap(t *testing.T) {
	geometry := [3]int{152, 1, 1}
	hit := make(map[clcGeometry]bool)
	markCLCOverlaps([]timeline.Event{
		{Name: "earlier", Grid: geometry, Stream: 1, Start: 1, End: 8},
		{Name: "later", Grid: geometry, Stream: 2, Start: 2, End: 7},
		{Name: "touch", Grid: geometry, Stream: 2, Start: 8, End: 9},
		{Name: "simultaneous1", Grid: geometry, Stream: 1, Start: 10, End: 11},
		{Name: "simultaneous2", Grid: geometry, Stream: 2, Start: 10, End: 11},
	}, hit)
	for _, name := range []string{"earlier", "later", "simultaneous1", "simultaneous2"} {
		if !hit[clcGeometry{kernel: name, grid: 152}] {
			t.Errorf("missing overlap for %s", name)
		}
	}
	if hit[clcGeometry{kernel: "touch", grid: 152}] {
		t.Error("adjacent events counted as overlap")
	}
}
