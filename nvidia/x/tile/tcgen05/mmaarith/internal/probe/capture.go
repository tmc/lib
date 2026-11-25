package probe

import (
	"encoding/binary"
	"fmt"
	"hash"
)

// WordSample identifies a hardware word by its zero-based row-major index.
type WordSample struct {
	Index int    `json:"index"`
	Word  string `json:"word"`
}

// LayoutFCapture records a random Layout F tile in TMEM lane order.
type LayoutFCapture struct {
	Name   string       `json:"name"`
	Seed   uint64       `json:"seed"`
	Steps  int          `json:"steps"`
	Words  int          `json:"words"`
	SHA256 string       `json:"sha256"`
	Sample []WordSample `json:"sample"`
}

// HashWords appends little-endian words to h in row-major order.
func HashWords(h hash.Hash, words []uint32) {
	var buf [4096]byte
	for len(words) > 0 {
		n := min(len(words), len(buf)/4)
		for i, w := range words[:n] {
			binary.LittleEndian.PutUint32(buf[4*i:], w)
		}
		h.Write(buf[:4*n])
		words = words[n:]
	}
}

// SampleWords retains four positions spanning the tile.
func SampleWords(words []uint32) []WordSample {
	sample := make([]WordSample, 0, 4)
	for _, i := range []int{0, len(words)/4 + 1, len(words)/2 + 2, len(words) - 1} {
		sample = append(sample, WordSample{i, fmtU32(words[i])})
	}
	return sample
}

// RandomLayoutFProbes describes the seeded QK and PV tiles shared with hostemu.
func RandomLayoutFProbes() []SM103Lane5DescProbe {
	var cases []SM103Lane5DescProbe
	for _, mnMajor := range []bool{false, true} {
		idesc := IDescFA4QK
		name := "layout_f_qk"
		if mnMajor {
			idesc = IDescFA4PV
			name = "layout_f_pv"
		}
		for seed := uint64(1); seed <= 3; seed++ {
			for steps := 1; steps <= 4; steps++ {
				p := SM103Lane5DescProbe{
					Name: name, IDesc: fmt.Sprintf("%#x", idesc),
					M: 64, N: 64, KSteps: steps, BF16: true,
					SwizzleA: true, SwizzleB: true, BMNMajor: mnMajor,
					Seed: TileSeed(seed, uint64(idesc), 0, steps),
				}
				cases = append(cases, p)
			}
		}
	}
	return cases
}
