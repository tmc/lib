package ptxequiv

import (
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/equiv"
)

const (
	bufA = 0x10000
	bufB = 0x20000
	bufC = 0x30000
)

// launch runs every thread of a launch and returns the stored values by
// address.
func launch(t *testing.T, k *Kernel, n, grid, block uint32, a, b []float32) map[uint64]uint32 {
	t.Helper()
	load := func(addr uint64, size int) uint64 {
		if size != 4 {
			t.Fatalf("load of %d bytes", size)
		}
		switch {
		case addr >= bufA && addr < bufA+4*uint64(len(a)):
			return uint64(math.Float32bits(a[(addr-bufA)/4]))
		case addr >= bufB && addr < bufB+4*uint64(len(b)):
			return uint64(math.Float32bits(b[(addr-bufB)/4]))
		}
		t.Fatalf("load outside the inputs at %#x", addr)
		return 0
	}
	out := make(map[uint64]uint32)
	for c := uint32(0); c < grid; c++ {
		for tid := uint32(0); tid < block; tid++ {
			th := &equiv.ConcreteThread{CTAID: c, NCTAID: grid, TID: tid, NTID: block, Params: []uint64{bufA, bufB, bufC, uint64(n)}}
			evs, err := k.Run(th, load, 1<<16)
			if err != nil {
				t.Fatal(err)
			}
			for _, e := range evs {
				if e.Store {
					if _, dup := out[e.Addr]; dup {
						t.Fatalf("two stores to %#x", e.Addr)
					}
					out[e.Addr] = uint32(e.Value[0])
				}
			}
		}
	}
	return out
}

func TestRun(t *testing.T) {
	src := fixture(t)
	a := []float32{1, 2, 3, 4, 5, 6, 7}
	b := []float32{0.5, -2, 1e30, 3, float32(math.Inf(1)), float32(math.NaN()), -0}
	tests := []struct {
		kernel         string
		n, grid, block uint32
		f              func(x, y float32) float32
	}{
		{"vector_add", 7, 2, 4, func(x, y float32) float32 { return x + y }},
		{"vector_add_stride", 7, 2, 2, func(x, y float32) float32 { return x + y }},
		{"vector_add_stride64", 7, 1, 3, func(x, y float32) float32 { return x + y }},
		{"vector_sub", 7, 1, 8, func(x, y float32) float32 { return x - y }},
		{"axpy_fused", 7, 1, 8, func(x, y float32) float32 { return float32(math.FMA(float64(x), float64(y), 1)) }},
	}
	for _, tt := range tests {
		t.Run(tt.kernel, func(t *testing.T) {
			k, err := Parse([]byte(src), tt.kernel)
			if err != nil {
				t.Fatal(err)
			}
			got := launch(t, k, tt.n, tt.grid, tt.block, a, b)
			var addrs []uint64
			for i := range tt.n {
				addr := bufC + 4*uint64(i)
				addrs = append(addrs, addr)
				want := math.Float32bits(tt.f(a[i], b[i]))
				if v := tt.f(a[i], b[i]); v != v {
					want = equiv.CanonicalNaN32
				}
				if got[addr] != want {
					t.Errorf("c[%d] = %#x, want %#x", i, got[addr], want)
				}
			}
			for addr := range got {
				if !slices.Contains(addrs, addr) {
					t.Errorf("store outside c[0:%d] at %#x", tt.n, addr)
				}
			}
		})
	}
}

func TestParseErrors(t *testing.T) {
	src := fixture(t)
	tests := []struct {
		name, kernel, old, new, want string
	}{
		{"unknown kernel", "nope", "", "", "no entry kernel"},
		{"several kernels", "", "", "", "several kernels"},
		{"bad label", "vector_add", "bra \t$L__BB0_2", "bra \t$L__nowhere", `unknown label "$L__nowhere"`},
	}
	for _, tt := range tests {
		s := src
		if tt.old != "" {
			s = strings.Replace(s, tt.old, tt.new, 1)
		}
		_, err := Parse([]byte(s), tt.kernel)
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: err = %v, want %q", tt.name, err, tt.want)
		}
	}
}
