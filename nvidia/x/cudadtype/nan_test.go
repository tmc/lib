package cudadtype

import (
	"math/rand/v2"
	"testing"
)

// indexNaNBytes is the reference: a NaN is a code whose value decodes to NaN.
func indexNaNBytes(b []byte) int {
	for i, c := range b {
		if v := E4M3frombits(c); v != v {
			return i
		}
	}
	return -1
}

func TestIndexE4M3NaN(t *testing.T) {
	for c := range 256 {
		for n := 1; n <= 17; n++ {
			for at := range n {
				b := make([]byte, n)
				for i := range b {
					b[i] = 0x7e ^ byte(i) // finite: 0x7e, 0x7f^1, ... never 0x7f or 0xff
					if b[i]&0x7f == 0x7f {
						b[i] = 0x7e
					}
				}
				b[at] = byte(c)
				if got, want := IndexE4M3NaN(b), indexNaNBytes(b); got != want {
					t.Fatalf("code %#02x at %d of %d: got %d, want %d", c, at, n, got, want)
				}
			}
		}
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for range 10000 {
		b := make([]byte, rng.IntN(100))
		for i := range b {
			b[i] = byte(rng.IntN(256))
			if rng.IntN(8) != 0 && b[i]&0x7f == 0x7f {
				b[i] = 0
			}
		}
		if got, want := IndexE4M3NaN(b), indexNaNBytes(b); got != want {
			t.Fatalf("%x: got %d, want %d", b, got, want)
		}
	}
	if got := IndexE4M3NaN(nil); got != -1 {
		t.Errorf("IndexE4M3NaN(nil) = %d", got)
	}
}

func BenchmarkIndexE4M3NaN(b *testing.B) {
	buf := make([]byte, 1<<20)
	for i := range buf {
		buf[i] = byte(i % 0x7f)
	}
	b.SetBytes(int64(len(buf)))
	for b.Loop() {
		if IndexE4M3NaN(buf) != -1 {
			b.Fatal("found a NaN")
		}
	}
}
