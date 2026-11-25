package probe

import (
	"encoding/binary"
	"math/rand/v2"

	"github.com/tmc/lib/nvidia/x/tile/tcgen05/mmaarith"
)

const (
	ChainM     = 128
	ChainN     = 16
	rowBytes   = 32
	scaleBytes = 512
)

type ChainDistribution struct {
	Name  string
	width int
}

var ChainDistributions = []ChainDistribution{
	{"uniform_finite", 4},
	{"wide_exponents", 18},
	{"subnormal_products", 3},
	{"asymmetric_cancellation", 2},
	{"special_final_step", 4},
}

func MakeChain(kind, steps int, dist ChainDistribution, seed uint64, input []byte, out []uint32) int64 {
	r := rand.New(rand.NewPCG(seed, 0x103a))
	stride := ChainStepBytes(kind)
	const aSize = ChainM * rowBytes
	const bSize = ChainN * rowBytes
	var bfA [ChainM][16]uint16
	var bfB [ChainN][16]uint16
	var sa [ChainM][2]byte
	var sb [ChainN][2]byte
	var nonzeroC int64
	for step := range steps {
		p := input[step*stride : (step+1)*stride]
		a, b := p[:aSize], p[aSize:aSize+bSize]
		if kind == 0 {
			for side, matrix := range [][][16]uint16{bfA[:], bfB[:]} {
				dst := a
				if side == 1 {
					dst = b
				}
				for row := range matrix {
					for k := range matrix[row] {
						exp := 126 + r.IntN(2*dist.width+1) - dist.width
						if dist.Name == "subnormal_products" {
							exp = 59 + r.IntN(7)
						}
						word := uint16(exp<<7) | uint16(r.Uint32()&0x807f)
						if dist.Name == "asymmetric_cancellation" && k%2 == 1 && k != row%16 {
							word = matrix[row][k-1] ^ uint16(1-side)<<15
						}
						if dist.Name == "special_final_step" && step == steps-1 && k == 0 {
							pool := [...]uint16{0x7f80, 0xff80, 0x7fc1, 0x8000, 0, 0x3f80}
							word = pool[r.IntN(len(pool))]
						}
						matrix[row][k] = word
						binary.LittleEndian.PutUint16(dst[row*rowBytes+k*2:], word)
					}
				}
			}
			for i := range bfA {
				for j := range bfB {
					cell := &out[i*ChainN+j]
					if *cell&0x7fffffff != 0 {
						nonzeroC++
					}
					*cell = mmaarith.BF16Dot(&bfA[i], &bfB[j], *cell)
				}
			}
			continue
		}

		for side, matrix := range [][]byte{a, b} {
			scales := sa[:]
			atoms := p[aSize+bSize:][:scaleBytes]
			if side == 1 {
				scales = sb[:]
				atoms = p[aSize+bSize+scaleBytes:][:scaleBytes]
			}
			for row := range scales {
				for group := range scales[row] {
					center := 127
					if dist.Name == "subnormal_products" {
						center = 59 + 3*kind
					}
					value := byte(center + r.IntN(2*dist.width+1) - dist.width)
					if dist.Name == "special_final_step" && step == steps-1 && r.IntN(8) == 0 {
						value = 255
					}
					scales[row][group] = value
				}
				PackMXF8ScaleAtom(atoms, row, [4]byte{scales[row][0], scales[row][1], 0, 0})
				rowData := matrix[row*rowBytes:][:rowBytes]
				for k := range rowData {
					word := byte(r.Uint32())
					if kind == 1 && word&0x7f == 0x7f {
						word--
					}
					if dist.Name == "asymmetric_cancellation" && k%2 == 1 && k != row%32 {
						sign := byte(0x80)
						if kind == 2 {
							sign = 0x88
						}
						word = rowData[k-1] ^ sign*byte(1-side)
					}
					rowData[k] = word
				}
			}
		}
		for i := range sa {
			aa := (*[rowBytes]byte)(a[i*rowBytes:])
			for j := range sb {
				bb := (*[rowBytes]byte)(b[j*rowBytes:])
				cell := &out[i*ChainN+j]
				if *cell&0x7fffffff != 0 {
					nonzeroC++
				}
				if kind == 1 {
					*cell = mmaarith.MXF8Dot(aa, bb, sa[i][0], sb[j][0], *cell)
				} else {
					*cell = mmaarith.MXF4Dot(aa, bb, sa[i], sb[j], *cell)
				}
			}
		}
	}
	return nonzeroC
}

func ChainStepBytes(kind int) int {
	n := (ChainM + ChainN) * rowBytes
	if kind != 0 {
		n += 2 * scaleBytes
	}
	return n
}

// TileSeed derives an independent stream for each kind, seed, distribution and tile.
func TileSeed(seed, tag uint64, dist, tile int) uint64 {
	return rand.NewPCG(seed^tag<<32, uint64(dist)<<32|uint64(tile)).Uint64()
}

// ChainSeed derives the stream for a chained or single-instruction MXF4 tile.
func ChainSeed(seed uint64, kind, k, dist, tile int) uint64 {
	return TileSeed(seed, uint64(0x40000|kind<<12|k), dist, tile)
}
