package cudacallgraph

import (
	"fmt"
	"go/ast"
	"go/token"
	"go/types"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph/launchgo"
)

// ReadGo builds a call graph from the type-checked files of one Go package.
// Unresolved sites remain in Launches with a corresponding Unknown record.
func ReadGo(fset *token.FileSet, files []*ast.File, info *types.Info) (*Graph, error) {
	type artifact struct {
		graph *Graph
		err   error
	}
	g := new(Graph)
	seen := make(map[string]artifact)
	for _, site := range launchgo.Scan(fset, files, info) {
		p := fset.Position(site.Pos)
		pos := Position{File: p.Filename, Line: p.Line, Column: p.Column}
		l := &LaunchSite{ID: fmt.Sprintf("go:%s:%d", p.Filename, p.Offset), Pos: pos, Language: "go", Kind: string(site.Form), KernelName: site.Target.Symbol, Caller: site.Caller, InClosure: site.InClosure}
		g.Launches = append(g.Launches, l)
		reason := site.Reason
		if reason == "" {
			t := site.Target
			name := t.Path
			if name == "" {
				switch t.Kind {
				case "cuda":
					name = "nvrtc-" + t.Digest + ".cu"
				case "ptx":
					name = "module-" + t.Digest + ".ptx"
				}
			}
			a, ok := seen[name]
			if !ok {
				switch t.Kind {
				case "cuda", "ptx":
					a.graph, a.err = Read(name, strings.NewReader(t.Source))
				case "cubin":
					a.graph, a.err = ReadFile(name)
				default:
					a.err = fmt.Errorf("unsupported kernel artifact kind %q", t.Kind)
				}
				if a.err == nil {
					if err := g.Merge(a.graph); err != nil {
						return nil, err
					}
				}
				seen[name] = a
			}
			if a.err != nil {
				reason = a.err.Error()
			} else {
				k, count := uniqueEntry(a.graph, t.Symbol)
				switch count {
				case 0:
					reason = "kernel entry is absent from the resolved artifact"
				case 1:
					l.KernelID = k.ID
					g.Edges = append(g.Edges, Edge{From: l.ID, To: k.ID, Kind: "go-launch", Pos: pos, Evidence: t.Provenance})
				default:
					reason = "kernel entry is ambiguous within the resolved artifact"
				}
			}
		}
		if reason != "" {
			g.Unknowns = append(g.Unknowns, Unknown{Pos: pos, Subject: l.ID, Reason: reason})
		}
	}
	return g, nil
}

func uniqueEntry(g *Graph, name string) (*Kernel, int) {
	var k *Kernel
	count := 0
	for _, candidate := range g.Kernels {
		if candidate.Entry && candidate.Name == name {
			k = candidate
			count++
		}
	}
	return k, count
}
