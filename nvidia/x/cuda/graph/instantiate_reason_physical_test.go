package graph_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

func TestInstantiateReportsUnusedConditionalHandle(t *testing.T) {
	dev := cudatest.Require(t, cudatest.MinCompute(12, 1))
	if !driver.HasGraphInstantiateWithParams() {
		t.Skip("driver does not expose graph instantiation results")
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	g, err := graph.New(dev)
	if g != nil {
		defer func() {
			if err := g.Close(); err != nil {
				t.Error(err)
			}
		}()
	}
	must(err)

	bound, err := g.ConditionalHandle(0, true)
	must(err)
	_, bodies, err := g.AddConditional(graph.ConditionalIf, bound, 1)
	must(err)
	_, err = bodies[0].AddEmptyNode()
	must(err)
	exec, err := g.Instantiate()
	if exec != nil {
		must(exec.Close())
	}
	must(err)
	if exec == nil {
		t.Fatal("valid conditional graph did not return an executable")
	}

	_, err = g.ConditionalHandle(0, true)
	must(err)
	exec, err = g.Instantiate()
	if exec != nil {
		must(exec.Close())
		t.Fatal("graph with unused handle returned an executable")
	}
	if err == nil || !strings.Contains(err.Error(), driver.GraphInstantiateConditionalHandleUnused.String()) {
		t.Fatalf("expected unused conditional-handle diagnosis, got %v", err)
	}
}
