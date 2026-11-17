package graph_test

import (
	"fmt"
	"runtime"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

func TestProgrammaticEdgeData(t *testing.T) {
	edge := graph.ProgrammaticEdgeData()
	if edge.Type != uint8(driver.GraphDependencyTypeProgrammatic) {
		t.Errorf("edge.Type = %d, want %d", edge.Type, driver.GraphDependencyTypeProgrammatic)
	}
	if edge.FromPort != uint8(driver.GraphKernelNodePortProgrammatic) {
		t.Errorf("edge.FromPort = %d, want %d", edge.FromPort, driver.GraphKernelNodePortProgrammatic)
	}
}

func TestNodeClosedGraphRejection(t *testing.T) {
	var closedGraph *graph.Graph
	if _, err := closedGraph.AddEmptyNode(); err == nil {
		t.Error("AddEmptyNode on nil graph expected error, got nil")
	}
	if _, err := closedGraph.AddKernelNode(nil); err == nil {
		t.Error("AddKernelNode on nil graph expected error, got nil")
	}
	if err := closedGraph.AddDependencies(nil, nil); err == nil {
		t.Error("AddDependencies on nil graph expected error, got nil")
	}

	var closedNode *graph.Node
	if err := closedNode.Close(); err != nil {
		t.Errorf("Destroy on nil node expected nil error, got %v", err)
	}
	if closedNode.Raw() != 0 {
		t.Errorf("Raw on nil node = %v, want 0", closedNode.Raw())
	}
	if closedNode.Graph() != nil {
		t.Errorf("Graph on nil node = %v, want nil", closedNode.Graph())
	}
}

func TestNodeDependencyValidation(t *testing.T) {
	dev := cudatest.Require(t)
	_ = dev

	g, err := graph.New()
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()

	// Empty slices is a no-op
	if err := g.AddDependencies(nil, nil); err != nil {
		t.Errorf("empty AddDependencies failed: %v", err)
	}

	// Mismatched lengths
	node1 := &graph.Node{}
	node2 := &graph.Node{}
	if err := g.AddDependencies([]*graph.Node{node1}, []*graph.Node{node1, node2}); err == nil {
		t.Error("AddDependencies with mismatched slice lengths expected error, got nil")
	}

	// Mismatched edgeData lengths
	edgeData := graph.ProgrammaticEdgeData()
	if err := g.AddDependencies([]*graph.Node{node1}, []*graph.Node{node2}, edgeData, edgeData); err == nil {
		t.Error("AddDependencies with mismatched edgeData expected error, got nil")
	}

	// Nil node in dependency edge
	if err := g.AddDependencies([]*graph.Node{nil}, []*graph.Node{node2}); err == nil {
		t.Error("AddDependencies with nil node expected error, got nil")
	}
}

func TestNodeGraphConstruction(t *testing.T) {
	dev := cudatest.Require(t)

	compiled, err := nvrtc.Compile(incrementKernel, nvrtc.WithDeviceArch(dev), nvrtc.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	mod, err := compiled.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(mod.Close)
	fn, err := mod.Function("increment")
	if err != nil {
		t.Fatal(err)
	}

	buf, err := cuda.Alloc[uint32](dev, 128)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(buf.Close)

	dptr := buf.Ptr()
	count := int32(128)
	args := []unsafe.Pointer{
		unsafe.Pointer(&dptr),
		unsafe.Pointer(&count),
	}
	defer runtime.KeepAlive(args)

	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name         string
		programmatic bool
	}{
		{"standard", false},
		{"programmatic", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if tt.programmatic && major < 9 {
				t.Skipf("programmatic dependent launch requires compute capability 9.0 or later; device is %d.%d", major, minor)
			}
			err := dev.WithContext(func() error {
				g, err := graph.New()
				if err != nil {
					return err
				}
				defer g.Close()

				n1, err := g.AddEmptyNode()
				if err != nil {
					return fmt.Errorf("AddEmptyNode n1: %w", err)
				}
				if n1.Raw() == 0 {
					t.Error("expected non-zero raw node handle")
				}
				if n1.Graph() != g {
					t.Error("node graph pointer mismatch")
				}

				n2, err := g.AddEmptyNode(n1)
				if err != nil {
					return fmt.Errorf("AddEmptyNode n2: %w", err)
				}

				n3, err := g.AddEmptyNode()
				if err != nil {
					return fmt.Errorf("AddEmptyNode n3: %w", err)
				}

				// Add manual standard dependency edge between empty nodes
				if err := g.AddDependency(n2, n3); err != nil {
					return fmt.Errorf("AddDependency failed: %w", err)
				}

				// Add kernel nodes for programmatic dependency edge (PDL requires kernel nodes)
				kp1 := driver.KernelNodeParams{
					Func:         fn,
					GridDim:      driver.Dim3{X: 1, Y: 1, Z: 1},
					BlockDim:     driver.Dim3{X: 128, Y: 1, Z: 1},
					KernelParams: uintptr(unsafe.Pointer(&args[0])),
				}
				k1, err := g.AddKernelNode(&kp1, n3)
				if err != nil {
					return fmt.Errorf("AddKernelNode k1: %w", err)
				}

				kp2 := driver.KernelNodeParams{
					Func:         fn,
					GridDim:      driver.Dim3{X: 1, Y: 1, Z: 1},
					BlockDim:     driver.Dim3{X: 128, Y: 1, Z: 1},
					KernelParams: uintptr(unsafe.Pointer(&args[0])),
				}
				k2, err := g.AddKernelNode(&kp2)
				if err != nil {
					return fmt.Errorf("AddKernelNode k2: %w", err)
				}

				if tt.programmatic {
					if err := g.AddProgrammaticDependency(k1, k2); err != nil {
						return fmt.Errorf("AddProgrammaticDependency failed: %w", err)
					}
				} else if err := g.AddDependency(k1, k2); err != nil {
					return fmt.Errorf("AddDependency kernel nodes: %w", err)
				}

				want := 0
				if tt.programmatic {
					want = 1
				}
				if got, err := g.ProgrammaticEdges(); err != nil || got != want {
					return fmt.Errorf("ProgrammaticEdges = %d, %v; want %d", got, err, want)
				}

				// Instantiate graph to verify topology validity
				exec, err := g.Instantiate()
				if err != nil {
					return fmt.Errorf("Instantiate failed: %w", err)
				}
				defer exec.Close()

				// Destroy node
				if err := k2.Close(); err != nil {
					t.Errorf("Destroy node failed: %v", err)
				}
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
		})
	}
}
