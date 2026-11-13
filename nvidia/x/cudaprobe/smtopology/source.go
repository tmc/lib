package smtopology

import (
	"bytes"
	_ "embed"
	"fmt"
	"math/rand/v2"
	"strings"

	"github.com/tmc/lib/nvidia/x/elfinspect"
)

//go:embed kernel.cu
var kernelSource string

// Names of the kernels in [Source], and the layout they share.
const (
	ICacheKernel = "smt_icache"
	L2Kernel     = "smt_l2"

	OutWords  = 8   // 64-bit words each block writes
	NodeBytes = 128 // one node of the L2 victim's chain
	LineBytes = 64  // the L2 interferer reads one word in this many bytes
)

// Kinds of interferer, the kernels' kind argument.
const (
	KindNull     = 0 // a register-only loop in a few instructions
	KindResource = 1 // the work that uses the resource
)

// Source returns the CUDA source of the probe's kernels with straight-line
// blocks of a and b statements for the instruction cache victim and
// interferer. Statement i of a block computes
//
//	v[i%4] = (v[i%4] ^ (v[(i+1)%4] >> shift)) * mul + v[(i+2)%4]
//
// with its own shift and odd multiplier, so no two statements are alike
// and none folds into its neighbor: the shape package icacheprobe uses.
func Source(a, b int) string {
	var w strings.Builder
	block(&w, "smt_block_a", 1, a)
	block(&w, "smt_block_b", 2, b)
	w.WriteString(kernelSource)
	return w.String()
}

func block(w *strings.Builder, name string, seed uint64, n int) {
	r := rand.New(rand.NewPCG(seed, 0x736d74))
	fmt.Fprintf(w, "static __device__ __forceinline__ void %s(unsigned& v0, unsigned& v1, unsigned& v2, unsigned& v3) {\n", name)
	for i := range n {
		fmt.Fprintf(w, "v%d = (v%d ^ (v%d >> %d)) * %du + v%d;\n", i%4, i%4, (i+1)%4, 1+r.IntN(31), r.Uint32()|1, (i+2)%4)
	}
	w.WriteString("}\n")
}

// CodeBytes returns the size of a kernel's machine code in a CUBIN: the
// size of its .text.<kernel> section.
func CodeBytes(cubin []byte, kernel string) (int, error) {
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return 0, fmt.Errorf("parse cubin: %w", err)
	}
	s := f.Section(".text." + kernel)
	if s == nil {
		return 0, fmt.Errorf("cubin has no .text.%s section", kernel)
	}
	return int(s.Size), nil
}

// Chain returns the L2 victim's chain of n nodes as the words to load at
// its address: word [NodeBytes]/4*k holds the index of the node after k,
// and following it from node 0 visits every node once and returns to 0.
func Chain(n int, seed uint64) []uint32 {
	// Sattolo's algorithm draws a permutation that is one cycle.
	next := make([]uint32, n)
	for i := range next {
		next[i] = uint32(i)
	}
	r := rand.New(rand.NewPCG(seed, 0x636861696e))
	for i := n - 1; i > 0; i-- {
		j := r.IntN(i)
		next[i], next[j] = next[j], next[i]
	}
	words := make([]uint32, n*NodeBytes/4)
	for i, v := range next {
		words[i*NodeBytes/4] = v
	}
	return words
}
