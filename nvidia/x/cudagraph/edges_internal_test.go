package cudagraph

import (
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

func TestCountProgrammatic(t *testing.T) {
	full := driver.GraphEdgeData{}
	pdl := ProgrammaticEdgeData()
	// A launch-order edge has the programmatic type on another port.
	order := driver.GraphEdgeData{FromPort: uint8(driver.GraphKernelNodePortLaunchOrder), Type: uint8(driver.GraphDependencyTypeProgrammatic)}
	for _, tt := range []struct {
		name string
		data []driver.GraphEdgeData
		want int
	}{
		{"none", nil, 0},
		{"completion only", []driver.GraphEdgeData{full, full}, 0},
		{"one programmatic", []driver.GraphEdgeData{full, pdl, full}, 1},
		{"launch order", []driver.GraphEdgeData{order, pdl}, 2},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := countProgrammatic(tt.data); got != tt.want {
				t.Errorf("countProgrammatic = %d, want %d", got, tt.want)
			}
		})
	}
}

func TestProgrammaticEdgesClosedGraph(t *testing.T) {
	var g *Graph
	if _, err := g.ProgrammaticEdges(); err == nil {
		t.Fatal("ProgrammaticEdges on a nil graph returned no error")
	}
}
