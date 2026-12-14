// Copyright 2026 The Authors. All rights reserved.
// Ported from wenhaochai/swe-pretrain (MIT License, commit 5e2639e).

package data

import (
	"fmt"
	"math/bits"
)

// WindowPerm is a coprime linear permutation of [0, N):
//
//	perm(i) = (A * (i % N) + B) % N
//
// where gcd(A, N) == 1.
type WindowPerm struct {
	N int64
	A int64
	B int64
}

// NewWindowPerm constructs a [WindowPerm] with explicit parameters.
func NewWindowPerm(n, a, b int64) (*WindowPerm, error) {
	if n <= 0 {
		return nil, fmt.Errorf("data: n must be positive, got %d", n)
	}
	if a <= 0 || a >= n || gcd64(a, n) != 1 {
		return nil, fmt.Errorf("data: a=%d is not coprime to n=%d", a, n)
	}
	if b < 0 || b >= n {
		return nil, fmt.Errorf("data: b=%d out of range [0, %d)", b, n)
	}
	return &WindowPerm{N: n, A: a, B: b}, nil
}

// NewWindowPermFromSeed constructs the exact same coprime linear permutation
// as Python's baselines/qwen3_130m/train.py Loader using NumPy's PCG64
// default_rng(seed).
func NewWindowPermFromSeed(n int64, seed uint64) (*WindowPerm, error) {
	if n <= 1 {
		if n == 1 {
			return &WindowPerm{N: 1, A: 0, B: 0}, nil
		}
		return nil, fmt.Errorf("data: n must be positive, got %d", n)
	}
	rng := newNumPyPCG64(seed)
	var a int64
	for {
		cand := 1 + int64(rng.boundedUint64(uint64(n-1)))
		if gcd64(cand, n) == 1 {
			a = cand
			break
		}
	}
	b := int64(rng.boundedUint64(uint64(n)))
	return &WindowPerm{N: n, A: a, B: b}, nil
}

// Index returns the permuted window index for global position i >= 0.
func (p *WindowPerm) Index(i int64) int64 {
	if p.N <= 1 {
		return 0
	}
	m := i % p.N
	if m < 0 {
		m += p.N
	}
	// Use 128-bit multiplication to avoid overflow for large N.
	hi, lo := bits.Mul64(uint64(p.A), uint64(m))
	_, rem := bits.Div64(hi, lo, uint64(p.N))
	return int64((rem + uint64(p.B)) % uint64(p.N))
}

// Loader slices deterministic [batchLocal, seqLen] training batches from a
// [Tokens] stream in the exact order of Python's baselines/qwen3_130m/train.py.
type Loader struct {
	toks       *Tokens
	perm       *WindowPerm
	seqLen     int
	batch      int
	batchLocal int
	lo         int
	step       int64
}

// NewLoader creates a deterministic batch loader matching Python's Loader.
func NewLoader(toks *Tokens, seqLen, batch, rank, world int, dataSeed uint64, startStep int64) (*Loader, error) {
	if seqLen <= 0 {
		return nil, fmt.Errorf("data: seqLen must be positive")
	}
	if batch <= 0 || world <= 0 || batch%world != 0 || rank < 0 || rank >= world {
		return nil, fmt.Errorf("data: invalid batch=%d rank=%d world=%d", batch, rank, world)
	}
	nWin := toks.Len() / int64(seqLen)
	if nWin <= 0 {
		return nil, fmt.Errorf("data: tokens len %d < seqLen %d", toks.Len(), seqLen)
	}
	perm, err := NewWindowPermFromSeed(nWin, dataSeed)
	if err != nil {
		return nil, err
	}
	bl := batch / world
	return &Loader{
		toks:       toks,
		perm:       perm,
		seqLen:     seqLen,
		batch:      batch,
		batchLocal: bl,
		lo:         rank * bl,
		step:       startStep,
	}, nil
}

// Perm returns the underlying coprime window permutation.
func (l *Loader) Perm() *WindowPerm { return l.perm }

// Step returns the current step counter.
func (l *Loader) Step() int64 { return l.step }

// Next reads the next step's local batch of shape [batchLocal, seqLen] (flat
// slice of length batchLocal*seqLen) and advances the step counter.
func (l *Loader) Next() ([]int32, error) {
	out := make([]int32, l.batchLocal*l.seqLen)
	if err := l.NextInto(out); err != nil {
		return nil, err
	}
	return out, nil
}

// NextInto reads the next step's local batch into dst (length batchLocal*seqLen)
// and advances the step counter.
func (l *Loader) NextInto(dst []int32) error {
	want := l.batchLocal * l.seqLen
	if len(dst) != want {
		return fmt.Errorf("data: dst len %d, want %d", len(dst), want)
	}
	base := l.step * int64(l.batch)
	for j := 0; j < l.batchLocal; j++ {
		w := l.perm.Index(base + int64(l.lo+j))
		if err := l.toks.ReadSlice(w*int64(l.seqLen), dst[j*l.seqLen:(j+1)*l.seqLen]); err != nil {
			return err
		}
	}
	l.step++
	return nil
}

func gcd64(a, b int64) int64 {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// --- NumPy PCG64 (SeedSequence + XSL-RR 128/64 + bounded uint64) ---
// Matches np.random.default_rng(uint64_seed).integers(lo, hi).

const (
	pcgMultHi uint64 = 2549297995355413924
	pcgMultLo uint64 = 4865540595714422341
)

type numpyPCG64 struct {
	stateHi, stateLo uint64
	incHi, incLo     uint64
	hasUint32        bool
	uint32Buf        uint32
}

func newNumPyPCG64(seed uint64) *numpyPCG64 {
	words := numpySeedSequence(seed, 4) // 4 x uint64 = 2 x uint128 (initstate, initseq)
	initStateHi, initStateLo := words[0], words[1]
	initSeqHi, initSeqLo := words[2], words[3]

	p := &numpyPCG64{}
	// pcg_setseq_128_srandom_r:
	// inc = (initseq << 1) | 1
	p.incHi = (initSeqHi << 1) | (initSeqLo >> 63)
	p.incLo = (initSeqLo << 1) | 1
	p.step()
	// state += initstate
	var c uint64
	p.stateLo, c = bits.Add64(p.stateLo, initStateLo, 0)
	p.stateHi, _ = bits.Add64(p.stateHi, initStateHi, c)
	p.step()
	return p
}

func (p *numpyPCG64) step() {
	// state = state * MULT + inc (mod 2^128)
	loHi, loLo := bits.Mul64(p.stateLo, pcgMultLo)
	mid1 := p.stateLo * pcgMultHi
	mid2 := p.stateHi * pcgMultLo
	prodHi := loHi + mid1 + mid2
	var c uint64
	p.stateLo, c = bits.Add64(loLo, p.incLo, 0)
	p.stateHi, _ = bits.Add64(prodHi, p.incHi, c)
}

func (p *numpyPCG64) nextUint64() uint64 {
	p.step()
	// XSL-RR 128/64: rotr64(stateHi ^ stateLo, stateHi >> 58)
	x := p.stateHi ^ p.stateLo
	rot := int(p.stateHi >> 58)
	return bits.RotateLeft64(x, -rot)
}

func (p *numpyPCG64) nextUint32() uint32 {
	if p.hasUint32 {
		p.hasUint32 = false
		return p.uint32Buf
	}
	v := p.nextUint64()
	p.uint32Buf = uint32(v >> 32)
	p.hasUint32 = true
	return uint32(v)
}

// boundedUint64 matches NumPy's random_bounded_uint64 (Lemire's nearly
// divisionless algorithm, using buffered 32-bit draws when bound-1 <= 0xFFFFFFFF).
func (p *numpyPCG64) boundedUint64(bound uint64) uint64 {
	if bound <= 1 {
		return 0
	}
	if bound-1 <= 0xFFFFFFFF {
		b := uint64(bound)
		m := uint64(p.nextUint32()) * b
		lo := uint32(m)
		if uint64(lo) < b {
			thresh := uint32((uint64(1)<<32 - b) % b)
			for lo < thresh {
				m = uint64(p.nextUint32()) * b
				lo = uint32(m)
			}
		}
		return m >> 32
	}
	hi, lo := bits.Mul64(p.nextUint64(), bound)
	if lo < bound {
		thresh := (-bound) % bound
		for lo < thresh {
			hi, lo = bits.Mul64(p.nextUint64(), bound)
		}
	}
	return hi
}

// numpySeedSequence implements NumPy's SeedSequence(seed).generate_state(nWords, dtype=uint64)
// (Melissa O'Neill's hashmix / mix algorithm used in numpy.random.SeedSequence).
func numpySeedSequence(seed uint64, nUint64 int) []uint64 {
	const (
		initA uint32 = 0x43b0d7e5
		multA uint32 = 0x931e8875
		initB uint32 = 0x8b51f9dd
		multB uint32 = 0x58f38ded
		mixL  uint32 = 0xca01f9dd
		mixR  uint32 = 0x4973f715
		xsh   uint32 = 16
	)

	// Convert uint64 seed to uint32 entropy words (little-endian, trimmed like NumPy).
	var entropy []uint32
	if seed == 0 {
		entropy = []uint32{0}
	} else {
		lo := uint32(seed)
		hi := uint32(seed >> 32)
		if hi != 0 {
			entropy = []uint32{lo, hi}
		} else {
			entropy = []uint32{lo}
		}
	}

	var pool [4]uint32
	hashConst := initA
	hashmix := func(val uint32) uint32 {
		val ^= hashConst
		hashConst *= multA
		val *= hashConst
		val ^= val >> xsh
		return val
	}
	mix := func(x, y uint32) uint32 {
		res := mixL*x - mixR*y
		res ^= res >> xsh
		return res
	}

	for i := 0; i < 4; i++ {
		if i < len(entropy) {
			pool[i] = hashmix(entropy[i])
		} else {
			pool[i] = hashmix(0)
		}
	}
	for iSrc := 0; iSrc < 4; iSrc++ {
		for iDst := 0; iDst < 4; iDst++ {
			if iSrc != iDst {
				pool[iDst] = mix(pool[iDst], hashmix(pool[iSrc]))
			}
		}
	}

	// generate_state(nUint64 * 2, uint32)
	u32 := make([]uint32, nUint64*2)
	hashConst = initB
	for i := range u32 {
		dv := pool[i%4]
		dv ^= hashConst
		hashConst *= multB
		dv *= hashConst
		dv ^= dv >> xsh
		u32[i] = dv
	}

	out := make([]uint64, nUint64)
	for i := 0; i < nUint64; i++ {
		out[i] = uint64(u32[2*i]) | (uint64(u32[2*i+1]) << 32)
	}
	return out
}
