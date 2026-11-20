package main

import (
	"os"
	"strings"
	"testing"

	"github.com/ianlancetaylor/demangle"
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
)

func TestCallgraphSGLangCapture(t *testing.T) {
	paths := materializeTrimmedFixtures(t, t.TempDir())
	for _, tag := range []string{"sglang-c1", "sglang-c16"} {
		t.Run(tag, func(t *testing.T) {
			f, err := os.Open(paths[tag])
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			g, err := cudacallgraph.ReadProfile(tag, f, true)
			if err != nil {
				t.Fatal(err)
			}
			found := false
			for _, l := range g.Launches {
				if strings.Contains(demangle.Filter(l.KernelName), "sglang::") {
					found = true
					if !l.Grid[0].Known || !l.Block[0].Known || l.Stream == "" {
						t.Fatalf("launch geometry missing: %+v", l)
					}
					if l.Caller != "" || l.KernelID != "" {
						t.Fatalf("unexpected attribution without retained evidence: %+v", l)
					}
				}
			}
			if !found {
				t.Fatal("no SGLang kernel in callgraph")
			}
		})
	}
}
