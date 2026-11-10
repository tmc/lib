package cudagraph

import (
	"errors"
	"fmt"
	"runtime"

	"github.com/tmc/lib/nvidia/driver"
)

// ProgrammaticEdges returns the number of g's dependency edges of the
// programmatic type: those [Graph.AddProgrammaticDependency] adds, and those
// a stream capture records for a kernel launched with programmatic stream
// serialization after another kernel. A launch whose predecessor is not a
// kernel, such as a memory copy, records an ordinary edge.
//
// A count above zero says the graph allows its consumer kernels to launch
// before their producers complete. It does not say they overlap at run time.
// The query needs cuGraphGetEdges_v2 (CUDA 12.3); on an older driver it
// returns an error wrapping [driver.ErrNotSupported].
func (g *Graph) ProgrammaticEdges() (int, error) {
	if g == nil || g.raw == 0 {
		return 0, errors.New("cudagraph: graph is closed")
	}
	var n int
	err := g.withContext(func() error {
		var count uint
		if err := g.raw.Edges(nil, nil, nil, &count); err != nil {
			return err
		}
		if count == 0 {
			return nil
		}
		from := make([]driver.GraphNode, count)
		to := make([]driver.GraphNode, count)
		data := make([]driver.GraphEdgeData, count)
		var pin runtime.Pinner
		pin.Pin(&from[0])
		pin.Pin(&to[0])
		pin.Pin(&data[0])
		defer pin.Unpin()
		if err := g.raw.Edges(&from[0], &to[0], &data[0], &count); err != nil {
			return err
		}
		n = countProgrammatic(data[:min(count, uint(len(data)))])
		return nil
	})
	if err != nil {
		return 0, fmt.Errorf("cudagraph: query graph edges: %w", err)
	}
	return n, nil
}

// countProgrammatic returns the number of edges in data of the programmatic
// dependency type.
func countProgrammatic(data []driver.GraphEdgeData) int {
	n := 0
	for _, d := range data {
		if d.Type == uint8(driver.GraphDependencyTypeProgrammatic) {
			n++
		}
	}
	return n
}
