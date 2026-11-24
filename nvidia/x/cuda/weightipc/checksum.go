package weightipc

import (
	"errors"
	"io"
)

const knuthMultiplier uint32 = 2654435761

// PositionChecksum computes ModelExpress's 32-bit position-weighted fingerprint
// over r using Knuth's multiplicative constant (2654435761):
//
//	sum_i (uint32(b[i]) * (uint32(i)*2654435761 + 1)) mod 2^32
//
// Unlike a plain byte sum, the position weight distinguishes byte permutations
// and compensating +/-1 errors.
func PositionChecksum(r io.Reader) (uint32, error) {
	if r == nil {
		return 0, errors.New("weightipc: PositionChecksum reader must not be nil")
	}
	var buf [32 * 1024]byte
	var total uint32
	var idx uint32
	for {
		n, err := r.Read(buf[:])
		for _, b := range buf[:n] {
			weight := idx*knuthMultiplier + 1
			total += uint32(b) * weight
			idx++
		}
		if err == io.EOF {
			return total, nil
		}
		if err != nil {
			return 0, err
		}
	}
}
