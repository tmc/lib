package weightdist

import (
	"encoding/binary"
	"math/bits"
)

// Pure-Go RFC 7693 BLAKE2b-64 (unkeyed, 8-byte digest) so RendezvousSelector
// produces rankings bit-identical to ModelExpress Python's
// hashlib.blake2b(..., digest_size=8) with zero external dependencies.

var blake2bIV = [8]uint64{
	0x6a09e667f3bcc908, 0xbb67ae8584caa73b,
	0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
	0x510e527fade682d1, 0x9b05688c2b3e6c1f,
	0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
}

var blake2bSigma = [10][16]uint8{
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
	{14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
	{11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
	{7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
	{9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
	{2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
	{12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
	{13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
	{6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
	{10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
}

func blake2bCompress(h *[8]uint64, block *[128]byte, t0, t1 uint64, final bool) {
	var m [16]uint64
	for i := range m {
		m[i] = binary.LittleEndian.Uint64(block[i*8 : i*8+8])
	}

	var v [16]uint64
	copy(v[:8], h[:])
	copy(v[8:], blake2bIV[:])
	v[12] ^= t0
	v[13] ^= t1
	if final {
		v[14] = ^v[14]
	}

	mix := func(a, b, c, d int, x, y uint64) {
		v[a] = v[a] + v[b] + x
		v[d] = bits.RotateLeft64(v[d]^v[a], -32)
		v[c] = v[c] + v[d]
		v[b] = bits.RotateLeft64(v[b]^v[c], -24)
		v[a] = v[a] + v[b] + y
		v[d] = bits.RotateLeft64(v[d]^v[a], -16)
		v[c] = v[c] + v[d]
		v[b] = bits.RotateLeft64(v[b]^v[c], -63)
	}

	for r := 0; r < 12; r++ {
		s := &blake2bSigma[r%10]
		mix(0, 4, 8, 12, m[s[0]], m[s[1]])
		mix(1, 5, 9, 13, m[s[2]], m[s[3]])
		mix(2, 6, 10, 14, m[s[4]], m[s[5]])
		mix(3, 7, 11, 15, m[s[6]], m[s[7]])
		mix(0, 5, 10, 15, m[s[8]], m[s[9]])
		mix(1, 6, 11, 12, m[s[10]], m[s[11]])
		mix(2, 7, 8, 13, m[s[12]], m[s[13]])
		mix(3, 4, 9, 14, m[s[14]], m[s[15]])
	}

	for i := range h {
		h[i] ^= v[i] ^ v[i+8]
	}
}

// blake2b64 returns the 8-byte unkeyed RFC 7693 BLAKE2b digest of data.
func blake2b64(data []byte) [8]byte {
	h := blake2bIV
	// Parameter block P[0] = 0x01010000 ^ (keylen << 8) ^ digest_size
	h[0] ^= 0x01010000 ^ 8

	var t0, t1 uint64
	var block [128]byte

	for len(data) > 128 {
		copy(block[:], data[:128])
		data = data[128:]
		prev := t0
		t0 += 128
		if t0 < prev {
			t1++
		}
		blake2bCompress(&h, &block, t0, t1, false)
	}

	clear(block[:])
	copy(block[:], data)
	prev := t0
	t0 += uint64(len(data))
	if t0 < prev {
		t1++
	}
	blake2bCompress(&h, &block, t0, t1, true)

	var out [8]byte
	binary.LittleEndian.PutUint64(out[:], h[0])
	return out
}

// blake2b64BigEndian returns the 8-byte BLAKE2b digest interpreted as an
// unsigned 64-bit big-endian integer, matching Python's
// int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big").
func blake2b64BigEndian(data []byte) uint64 {
	d := blake2b64(data)
	return binary.BigEndian.Uint64(d[:])
}
