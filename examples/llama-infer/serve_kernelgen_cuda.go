//go:build !darwin && !tpu

package main

import (
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// A serveKernelGen is what a serve step derives from one loaded serve.cu
// module: the bound kernels, their names and the programmatic set. A step
// serves one generation at a time and replaces it whole; see useGen.
type serveKernelGen struct {
	mod   *cuda.Module
	k     serveKernels
	names map[*cuda.Kernel]string
	pdl   map[*cuda.Kernel]bool // nil unless compiled for programmatic launch
	// ptx is the compiler's PTX, empty when the module was loaded from a
	// precompiled image.
	ptx string
}

// newServeKernelGen binds the serve.cu kernels of mod. pdl reports whether
// mod was compiled for programmatic dependent launch. The generation does
// not own mod until a step serves it.
func newServeKernelGen(mod *cuda.Module, pdl bool, compiled *nvrtc.CompiledModule) (*serveKernelGen, error) {
	g := &serveKernelGen{mod: mod}
	if err := cuda.Bind(mod, &g.k); err != nil {
		return nil, err
	}
	g.names = serveKernelNames(&g.k)
	if pdl {
		g.pdl = servePDLSet(&g.k)
	}
	if compiled != nil {
		g.ptx = compiled.PTX()
	}
	return g, nil
}

// useGen makes s launch the kernels of g. It does not close the
// generation s served before, and it leaves captured graphs, which name
// that generation's kernels, and kernelResources to the caller. The
// attention variant carries over from the generation s served; a step
// with none starts on Attention8. The programmatic edge counts and checks
// are per generation and start empty.
func (s *serveStep) useGen(g *serveKernelGen) {
	attention4 := s.kgen != nil && s.attention == s.kgen.k.Attention4
	s.kgen = g
	s.mod = g.mod
	s.k = g.k
	s.kernelNames = g.names
	s.pdlKernels = g.pdl
	if s.pdl {
		s.pdlEdges = map[serveShape]int{}
		s.pdlChecked = map[serveShape]bool{}
	}
	s.attention = s.k.Attention8
	if attention4 {
		s.attention = s.k.Attention4
	}
}
