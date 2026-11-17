// Package graph is a declaration-only stand-in for the real x/ir/graph
// package, whose SetOutputs method validates Go values and is not a binding's setter.
package graph

type Node struct{}

type Graph struct{}

func NewGraph() *Graph { return &Graph{} }

func (g *Graph) SetOutputs(nodes ...*Node) error { return nil }
