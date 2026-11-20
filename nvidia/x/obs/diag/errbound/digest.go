package errbound

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
)

// Algorithm names the rules Bound uses to propagate error bounds. It
// changes whenever what a bound covers changes, so a receipt that records
// it can be checked by rebuilding the bounds with the same rules.
const Algorithm = "errbound/v1"

// RefSHA256 returns the digest of the reference values, as
// "sha256:<hex>": SHA-256 of every output's float64 little-endian bytes,
// concatenated in output order.
func (b *Bounds) RefSHA256() string { return digest(b.Ref) }

// ErrSHA256 returns the digest of the bounds, computed as for
// [Bounds.RefSHA256].
func (b *Bounds) ErrSHA256() string { return digest(b.Err) }

func digest(vs [][]float64) string {
	h := sha256.New()
	var buf [8]byte
	for _, v := range vs {
		for _, x := range v {
			binary.LittleEndian.PutUint64(buf[:], math.Float64bits(x))
			h.Write(buf[:])
		}
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil))
}
