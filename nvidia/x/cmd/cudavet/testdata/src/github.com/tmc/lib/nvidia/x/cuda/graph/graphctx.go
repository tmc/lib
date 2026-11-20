package graph

import "github.com/tmc/lib/nvidia/x/cuda"

func New(dev ...*cuda.Device) (*Graph, error) { return nil, nil }
func (g *Graph) AddLaunch(desc cuda.Description, args []any, dependencies ...*Node) (*Node, error) {
	return nil, nil
}
func (g *Graph) Instantiate() (*Exec, error) { return nil, nil }
