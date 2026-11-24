package main

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/cuda/hotreload"
)

// This file is the Go host code for the kernel. It is embedded and shown
// in the page's Go pane.

// The kernel ABI every generation must keep:
//
//	extern "C" __global__ void saxpy(const float* x, const float* y,
//		float* out, float a, int n)
const (
	kernelName = "saxpy"
	blockSize  = 256
)

func (e *engine) launchConfig(fn driver.Function) hotreload.LaunchConfig {
	grid := uint32((e.n + blockSize - 1) / blockSize)
	var sizes []uint
	e.dev.WithContext(func() error {
		sizes = paramSizes(fn)
		return nil
	})
	return hotreload.LaunchConfig{
		GridDim:    [3]uint32{grid, 1, 1},
		BlockDim:   [3]uint32{blockSize, 1, 1},
		SharedMem:  0,
		ParamSizes: sizes,
	}
}

// launch enqueues one launch of k on the engine's stream.
func (e *engine) launch(k *cuda.Kernel, cfg hotreload.LaunchConfig) error {
	return k.Grid(cfg.GridDim[0], cfg.GridDim[1], cfg.GridDim[2]).
		Block(cfg.BlockDim[0], cfg.BlockDim[1], cfg.BlockDim[2]).
		On(e.stream).
		Launch(e.x, e.y, e.out, e.a, int32(e.n))
}

// capture records one launch of k into a new graph, instantiates it,
// and replaces the engine's graph.
func (e *engine) capture(k *cuda.Kernel, cfg hotreload.LaunchConfig) error {
	var launchErr error
	g, err := graph.Capture(e.stream, func() { launchErr = e.launch(k, cfg) })
	if err == nil {
		err = launchErr
	}
	if err != nil {
		if g != nil {
			g.Close()
		}
		return fmt.Errorf("capture: %w", err)
	}
	exec, err := g.Instantiate()
	if err != nil {
		if exec != nil {
			exec.Close()
		}
		g.Close()
		return fmt.Errorf("instantiate: %w", err)
	}
	node, err := kernelNode(e.dev, g)
	if err != nil {
		exec.Close()
		g.Close()
		return err
	}
	if err := e.sync(); err != nil {
		return err
	}
	if e.exec != nil {
		e.exec.Close()
		e.g.Close()
	}
	e.g, e.exec, e.node = g, exec, node
	return nil
}

// patch points the instantiated graph's kernel node at fn in place, using
// cuGraphExecKernelNodeSetParams, updating grid/block/shared-mem parameters.
func (e *engine) patch(fn driver.Function, cfg hotreload.LaunchConfig) error {
	var p driver.KernelNodeParams
	err := e.dev.WithContext(func() error {
		var err error
		p, err = driver.KernelNode{GraphNode: e.node.Raw()}.Params()
		return err
	})
	if err != nil {
		return fmt.Errorf("get kernel node params: %w", err)
	}
	p.Func = fn
	p.GridDim = driver.Dim3{X: cfg.GridDim[0], Y: cfg.GridDim[1], Z: cfg.GridDim[2]}
	p.BlockDim = driver.Dim3{X: cfg.BlockDim[0], Y: cfg.BlockDim[1], Z: cfg.BlockDim[2]}
	p.SharedMemBytes = cfg.SharedMem
	if err := e.exec.SetKernelNodeParams(e.node, &p); err != nil {
		return fmt.Errorf("set kernel node params: %w", err)
	}
	return nil
}

// kernelNode returns the single kernel node in g.
func kernelNode(dev *cuda.Device, g *graph.Graph) (*graph.Node, error) {
	nodes, err := g.Nodes()
	if err != nil {
		return nil, fmt.Errorf("graph nodes: %w", err)
	}
	for _, n := range nodes {
		var t driver.GraphNodeType
		err := dev.WithContext(func() error {
			var err error
			t, err = n.Raw().Type()
			return err
		})
		if err != nil {
			return nil, fmt.Errorf("node type: %w", err)
		}
		if t == driver.GraphNodeTypeKernel {
			return n, nil
		}
	}
	return nil, fmt.Errorf("no kernel node in %d nodes", len(nodes))
}

// paramSizes returns the size of each of fn's parameters. Patching is only
// safe when the new function's sizes equal the old one's.
func paramSizes(fn driver.Function) []uint {
	var sizes []uint
	for i := uint(0); i < 64; i++ {
		_, size, err := fn.ParamInfo(i)
		if err != nil {
			break
		}
		sizes = append(sizes, size)
	}
	return sizes
}
