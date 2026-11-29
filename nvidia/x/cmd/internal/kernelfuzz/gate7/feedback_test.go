package gate7_test

import (
	"bytes"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
)

func snapshot(launches, a, b uint64) *nvbitcov.CoverageMap {
	cov := &nvbitcov.CoverageMap{Kernels: []*nvbitcov.KernelCoverage{{
		Name: "fixture", Launches: launches, Blocks: []nvbitcov.BasicBlock{
			{Index: 0, InstrCount: 5, Hits: launches},
			{Index: 1, InstrCount: 3, Hits: a},
			{Index: 2, InstrCount: 2, Hits: b},
		},
	}}}
	cov.Edges[2], cov.Edges[3] = uint32(a), uint32(b)
	return cov
}

func ExampleLaunchFeedback() {
	got, err := gate7.LaunchFeedback("fixture", snapshot(1, 1, 0), snapshot(2, 1, 1))
	fmt.Println(got.Blocks, got.Edges[3], err)
	// Output: [1 0 1] 1 <nil>
}

func TestLaunchFeedback(t *testing.T) {
	for _, tt := range []struct {
		name    string
		before  *nvbitcov.CoverageMap
		current *nvbitcov.CoverageMap
		want    *nvbitcov.CoverageMap
	}{
		{"fresh_a", nil, snapshot(1, 1, 0), snapshot(1, 1, 0)},
		{"switch_to_b", snapshot(1, 1, 0), snapshot(2, 1, 1), snapshot(1, 0, 1)},
		{"return_to_a", snapshot(2, 1, 1), snapshot(3, 2, 1), snapshot(1, 1, 0)},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := gate7.LaunchFeedback("fixture", tt.before, tt.current)
			if err != nil {
				t.Fatal(err)
			}
			want, err := gate7.LaunchFeedback("fixture", nil, tt.want)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got.Blocks, want.Blocks) || !maps.Equal(got.Edges, want.Edges) {
				t.Fatalf("feedback = %+v, want %+v", got, want)
			}
		})
	}
}

func TestLaunchFeedbackFromReceipts(t *testing.T) {
	var previous *nvbitcov.CoverageMap
	for i, tt := range []struct {
		a, b uint64
		want []uint64
		slot int
	}{
		{1, 0, []uint64{1, 1, 0}, 2},
		{1, 1, []uint64{1, 0, 1}, 3},
		{2, 1, []uint64{1, 1, 0}, 2},
	} {
		var text bytes.Buffer
		if _, err := snapshot(uint64(i+1), tt.a, tt.b).WriteTo(&text); err != nil {
			t.Fatal(err)
		}
		current, err := nvbitcov.Parse(&text)
		if err != nil {
			t.Fatal(err)
		}
		feedback, err := gate7.LaunchFeedback("fixture", previous, current)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(feedback.Blocks, tt.want) || !maps.Equal(feedback.Edges, map[int]uint32{tt.slot: 1}) {
			t.Fatalf("launch %d: unexpected feedback %+v", i+1, feedback)
		}
		previous = current
	}
}

func TestLaunchFeedbackRejectsOmittedEdge(t *testing.T) {
	previous := snapshot(1, 1, 0)
	current := snapshot(2, 1, 1)
	current.Edges[2] = 0
	var wire bytes.Buffer
	if _, err := current.WriteTo(&wire); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(wire.String(), "EDGE 2 ") {
		t.Fatal("fixture has an explicit edge 2 record")
	}
	parsed, err := nvbitcov.Parse(&wire)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := gate7.LaunchFeedback("fixture", previous, parsed); err == nil || !strings.Contains(err.Error(), "edge slot 2 counter decreased") {
		t.Fatalf("launch feedback error = %v, want omitted edge 2 rejected", err)
	}
}

func TestLaunchFeedbackRejectsAmbiguity(t *testing.T) {
	for _, tt := range []struct {
		name   string
		mutate func(*nvbitcov.CoverageMap)
		want   string
	}{
		{"stale", func(c *nvbitcov.CoverageMap) { c.Kernels[0].Launches = 1 }, "exactly one launch"},
		{"skipped", func(c *nvbitcov.CoverageMap) { c.Kernels[0].Launches = 3 }, "exactly one launch"},
		{"extra_kernel", func(c *nvbitcov.CoverageMap) { c.Kernels = append(c.Kernels, c.Kernels[0]) }, "want one instrumented kernel"},
		{"changed_cfg", func(c *nvbitcov.CoverageMap) { c.Kernels[0].Blocks[1].Offset = 128 }, "changed metadata"},
		{"block_regression", func(c *nvbitcov.CoverageMap) { c.Kernels[0].Blocks[1].Hits = 0 }, "counter decreased"},
		{"edge_regression", func(c *nvbitcov.CoverageMap) { c.Edges[2] = 0 }, "counter decreased"},
		{"edge_saturation", func(c *nvbitcov.CoverageMap) { c.Edges[2] = math.MaxUint32 }, "saturated"},
		{"missing_feedback", func(c *nvbitcov.CoverageMap) {
			c.Kernels[0].Blocks[0].Hits = 1
			c.Kernels[0].Blocks[2].Hits = 0
		}, "no new basic-block hits"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			current := snapshot(2, 1, 1)
			tt.mutate(current)
			if _, err := gate7.LaunchFeedback("fixture", snapshot(1, 1, 0), current); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("launch feedback error = %v, want %q", err, tt.want)
			}
		})
	}
}
