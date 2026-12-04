// Package graph is a declaration-only stand-in for the real x/cuda/graph
// package, whose Capture records the work of a function on a stream.
package graph

import (
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

type Graph struct{}

type Node struct{}

func Capture(s *cuda.Stream, fn func()) (*Graph, error) { return nil, nil }
func ProgrammaticEdgeData() driver.GraphEdgeData        { return driver.GraphEdgeData{} }
func (g *Graph) AddLauncher(l *cuda.Launcher, args []any, dependencies ...*Node) (*Node, error) {
	return nil, nil
}
func (g *Graph) AddDependencies(from, to []*Node, edgeData ...driver.GraphEdgeData) error {
	return nil
}
func (g *Graph) AddProgrammaticDependency(from, to *Node) error { return nil }
