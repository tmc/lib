package inflight

import (
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

func update(e *graph.Exec, g *graph.Graph, s *cuda.Stream) error {
	if err := e.Launch(s); err != nil {
		return err
	}
	err := e.Update(g) // want "graph executable updated immediately after launch; synchronize the launch stream before updating"
	return err
}

func different(e, other *graph.Exec, g *graph.Graph, s *cuda.Stream) error {
	if err := e.Launch(s); err != nil {
		return err
	}
	err := other.Update(g)
	return err
}

func synchronized(e *graph.Exec, g *graph.Graph, s *cuda.Stream, wait func(*cuda.Stream) error) error {
	if err := e.Launch(s); err != nil {
		return err
	}
	if err := wait(s); err != nil {
		return err
	}
	err := e.Update(g)
	return err
}

func computedGraph(e *graph.Exec, s *cuda.Stream, synchronizedGraph func() *graph.Graph) error {
	if err := e.Launch(s); err != nil {
		return err
	}
	err := e.Update(synchronizedGraph())
	return err
}
