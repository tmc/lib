package main

import (
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
	"golang.org/x/tools/go/packages"
)

func readGoPackages(patterns []string) (*cudacallgraph.Graph, error) {
	loaded, err := packages.Load(&packages.Config{Mode: packages.LoadSyntax}, patterns...)
	if err != nil {
		return nil, err
	}
	g := new(cudacallgraph.Graph)
	for _, p := range loaded {
		if len(p.Errors) > 0 {
			return nil, p.Errors[0]
		}
		child, err := cudacallgraph.ReadGo(p.Fset, p.Syntax, p.TypesInfo)
		if err != nil {
			return nil, err
		}
		if err := g.Merge(child); err != nil {
			return nil, err
		}
	}
	return g, nil
}
