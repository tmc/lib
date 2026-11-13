package cudadtype

import "encoding/binary"

// IndexE4M3NaN returns the index of the first float8_e4m3fn NaN in b, an
// array of E4M3 codes, or -1 if there is none. The NaN codes are 0x7f
// and 0xff; float8_e4m3fn has no infinities.
func IndexE4M3NaN(b []byte) int {
	const (
		lo   = 0x0101010101010101
		hi   = 0x8080808080808080
		mask = 0x7f7f7f7f7f7f7f7f
	)
	i := 0
	for ; i+8 <= len(b); i += 8 {
		// A byte of v is zero exactly where b's byte is NaN. Every byte
		// of v is below 0x80, so the zero-byte test below is exact.
		v := binary.LittleEndian.Uint64(b[i:])&mask ^ mask
		if (v-lo)&^v&hi != 0 {
			break
		}
	}
	for ; i < len(b); i++ {
		if b[i]&0x7f == 0x7f {
			return i
		}
	}
	return -1
}
