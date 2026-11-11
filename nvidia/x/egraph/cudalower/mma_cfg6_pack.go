package cudalower

import (
	"encoding/binary"
	"fmt"
)

// MMACfg6PackingTag distinguishes hand SRC16/4608 streams from dequant9 and
// the existing WGMMA repacked-word/scale layouts. Equal length is not a tag.
const MMACfg6PackingTag = "NVFP4-SRC16-unit32-K256-stage4608-GLU-v1"

// MMACfg6Packed holds one expert's lossless gate/up stream. A native producer
// must separately join its actual allocation/content and global scales*256.
type MMACfg6Packed struct {
	Layout string
	N, K   int
	Data   []uint8
}

// RepackNVFP4MMACfg6 losslessly packs canonical [N,K/2] codes and [N,K/16]
// E4M3 scale bytes into hand SRC16 two-word streams, gate/up paired by GLU.
// N must be divisible by32, K by256. Small shapes are packing component cases;
// the executable cfg6 primitive itself still requires N8192/K4096.
func RepackNVFP4MMACfg6(packed, scales []uint8, n, k int) (MMACfg6Packed, error) {
	if n <= 0 || n%32 != 0 || k <= 0 || k%256 != 0 || n > int(^uint(0)>>1)/k {
		return MMACfg6Packed{}, fmt.Errorf("repack mma cfg6: invalid shape [%d,%d]", n, k)
	}
	if len(packed) != n*k/2 || len(scales) != n*k/16 {
		return MMACfg6Packed{}, fmt.Errorf("repack mma cfg6: canonical code/scale length differs")
	}
	units, stages := n/32, k/256
	if units > int(^uint(0)>>1)/stages/4608 {
		return MMACfg6Packed{}, fmt.Errorf("repack mma cfg6: stream size overflows")
	}
	out := make([]uint8, units*stages*4608)
	row := func(u, tile, r int) int { return tile*(n/2) + u*16 + r }
	code := func(r, c int) uint32 { return uint32(packed[r*(k/2)+c/2]>>(4*(c&1))) & 15 }
	for u := range units {
		for hs := range stages {
			base := (u*stages + hs) * 4608
			for tile := range 2 {
				for lane := range 32 {
					g, t := lane/4, lane%4
					for cc := range 4 {
						for half := range 2 {
							r := row(u, tile, g+8*half)
							blk := hs*16 + cc*4 + t
							out[base+(tile*32+lane)*8+2*cc+half] = scales[r*(k/16)+blk]
						}
					}
				}
			}
			for cc := range 4 {
				for tile := range 2 {
					for lane := range 32 {
						g, t := lane/4, lane%4
						dest := base + 512 + ((cc*2+tile)*32+lane)*16
						for pair := range 2 {
							var codes [2]uint32
							for word := range 2 {
								for r := range 4 {
									h, dp := r&1, r>>1
									rr := row(u, tile, g+8*h)
									for half := range 2 {
										col := hs*256 + cc*64 + t*16 + pair*8 + word*4 + 2*dp + half
										codes[word] |= code(rr, col) << (4 * (2*r + half))
									}
								}
							}
							q := PackDequant2Words(codes[0], codes[1])
							binary.LittleEndian.PutUint32(out[dest+pair*8:], q[0])
							binary.LittleEndian.PutUint32(out[dest+pair*8+4:], q[1])
						}
					}
				}
			}
		}
	}
	return MMACfg6Packed{MMACfg6PackingTag, n, k, out}, nil
}

// Validate checks the declared layout/extent and fast-scale predicate; it does
// not establish that arbitrary tagged bytes came from this repacker. Native
// source/content custody is a separate required producer proof.
func (w MMACfg6Packed) Validate(fast bool) error {
	if w.Layout != MMACfg6PackingTag || w.N <= 0 || w.N%32 != 0 || w.K <= 0 || w.K%256 != 0 || w.N > int(^uint(0)>>1)/w.K {
		return fmt.Errorf("mma cfg6 packed: wrong layout/shape")
	}
	if w.N/32 > int(^uint(0)>>1)/(w.K/256)/4608 || len(w.Data) != (w.N/32)*(w.K/256)*4608 {
		return fmt.Errorf("mma cfg6 packed: wrong stream extent")
	}
	if fast {
		for stage := 0; stage < len(w.Data); stage += 4608 {
			if !AllPositiveNormalE4M3(w.Data[stage : stage+512]) {
				return fmt.Errorf("mma cfg6 packed: fast scale precondition failed")
			}
		}
	}
	return nil
}
