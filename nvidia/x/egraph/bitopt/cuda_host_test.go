package bitopt

import (
	"bufio"
	"fmt"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// cudaHostShim compiles the device functions [Solution.CUDA] emits with a
// host C++ compiler. The two intrinsics follow their documented
// definitions, not this package's model: __funnelshift_l from the CUDA
// Math API (the high word of hi:lo << (shift & 31)), and __byte_perm as
// prmt.b32 in its default mode from the PTX ISA, sign replication included.
const cudaHostShim = `#include <cstdint>
#include <cstdio>
#define __device__
#define __forceinline__ inline
static uint32_t __funnelshift_l(uint32_t lo, uint32_t hi, uint32_t shift) {
	uint64_t x = (uint64_t)hi << 32 | lo;
	return (uint32_t)((x << (shift & 31)) >> 32);
}
static uint32_t __byte_perm(uint32_t x, uint32_t y, uint32_t s) {
	uint8_t in[8];
	for (int i = 0; i < 4; i++) {
		in[i] = (uint8_t)(x >> (8 * i));
		in[4 + i] = (uint8_t)(y >> (8 * i));
	}
	uint32_t r = 0;
	for (int j = 0; j < 4; j++) {
		uint32_t n = (s >> (4 * j)) & 0xf;
		uint8_t v = in[n & 7];
		if (n & 8) v = (v & 0x80) ? 0xff : 0;
		r |= (uint32_t)v << (8 * j);
	}
	return r;
}
`

// TestCUDARunsOnHost compiles the CUDA that each program emits with the
// host C++ compiler, runs it on the unit vectors and pseudo-random inputs,
// and compares its outputs with the program's.
func TestCUDARunsOnHost(t *testing.T) {
	cxx, err := exec.LookPath("c++")
	if err != nil {
		t.Skip("no host c++ compiler on PATH")
	}
	p1, p2 := NVFP4Program1Word(), NVFP4Program2Word()
	progs := map[string]*Program{
		"nvfp4_1w": &p1,
		"nvfp4_2w": &p2,
		"prmt_sign": {
			Problem: Spec{Words: 2, Outputs: []uint32{0xffffffff, 0xffffffff}},
			Moves: []Move{
				{Op: Perm, A: 0, B: 1, Sel: 0xb3a2},
				{Op: Perm, A: 1, B: 0, Sel: 0x8f6c},
			},
			Parts: [][]Part{{{Move: 0, Mask: 0xffffffff}}, {{Move: 1, Mask: 0xffffffff}}},
		},
	}
	for name, p := range progs {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			words := p.Problem.Words
			var src strings.Builder
			src.WriteString(cudaHostShim)
			src.WriteString(p.CUDA(name))
			fmt.Fprintf(&src, `int main() {
	uint32_t q[%d], a[%d];
	while (true) {
		for (int w = 0; w < %d; w++)
			if (scanf("%%x", &q[w]) != 1) return 0;
		%s(q, a);
		for (int k = 0; k < %d; k++) printf("%%08x%%c", a[k], k + 1 < %d ? ' ' : '\n');
	}
}
`, words, len(p.Parts), words, name, len(p.Parts), len(p.Parts))
			dir := t.TempDir()
			cc := filepath.Join(dir, "prog.cc")
			bin := filepath.Join(dir, "prog")
			if err := os.WriteFile(cc, []byte(src.String()), 0o644); err != nil {
				t.Fatal(err)
			}
			ctx := testdeadline.Context(t)
			if out, err := testdeadline.Command(ctx, cxx, "-std=c++17", "-O1", "-o", bin, cc).CombinedOutput(); err != nil {
				t.Fatalf("compile: %v\n%s\n%s", testdeadline.Err(ctx, err), out, src.String())
			}

			var inputs [][]uint32
			for x := range 32 * words {
				q := make([]uint32, words)
				q[x/32] = 1 << (x % 32)
				inputs = append(inputs, q)
			}
			r := rand.New(rand.NewPCG(3, 4))
			for range 512 {
				q := make([]uint32, words)
				for w := range q {
					q[w] = r.Uint32()
				}
				inputs = append(inputs, q)
			}
			var stdin strings.Builder
			for _, q := range inputs {
				for _, w := range q {
					fmt.Fprintf(&stdin, "%x ", w)
				}
				stdin.WriteString("\n")
			}
			cmd := exec.Command(bin)
			cmd.Stdin = strings.NewReader(stdin.String())
			out, err := cmd.Output()
			if err != nil {
				t.Fatalf("run: %v", err)
			}
			sc := bufio.NewScanner(strings.NewReader(string(out)))
			i := 0
			for ; sc.Scan(); i++ {
				var got []uint32
				for f := range strings.FieldsSeq(sc.Text()) {
					v, err := strconv.ParseUint(f, 16, 32)
					if err != nil {
						t.Fatalf("bad output %q", sc.Text())
					}
					got = append(got, uint32(v))
				}
				if want := p.Eval(inputs[i]); !slices.Equal(got, want) {
					t.Fatalf("input %#08x: emitted CUDA computes %#08x, program %#08x", inputs[i], got, want)
				}
			}
			if i != len(inputs) {
				t.Fatalf("emitted CUDA answered %d of %d inputs", i, len(inputs))
			}
		})
	}
}
