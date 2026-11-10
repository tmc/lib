// Package ropecheck checks the RoPE angle helpers that example CUDA sources
// carry as copies of eg_rope_turns and eg_sincos_2pi_f32 in
// github.com/tmc/lib/nvidia/x/tcgen05.
//
// [Check] compiles the source's own rope_turns and sincos_2pi with a host
// C++ compiler under cudahostemu and compares them with float64 sin and cos
// over positions 0 to 131072. The host build takes the pre-CUDA-13.5
// sincospif branch; the PTX 9.5 branch is checked as text, since only a
// device can run it.
package ropecheck

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// Bound is the largest absolute error Check accepts. The host evaluates
// sincospif in float64, so it measures the range reduction alone.
const Bound = 0x1p-22

const ptx95Guard = "#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))"

// Check runs src's rope_turns and sincos_2pi under cudahostemu and checks
// that each named kernel computes its angle with them.
func Check(t testing.TB, src string, kernels ...string) {
	t.Helper()
	turns, err := function(src, "float rope_turns(")
	if err != nil {
		t.Fatal(err)
	}
	sincos, err := function(src, "void sincos_2pi(")
	if err != nil {
		t.Fatal(err)
	}
	checkBranches(t, sincos)
	for _, k := range kernels {
		body, err := function(src, "void "+k+"(")
		if err != nil {
			t.Fatal(err)
		}
		if !regexp.MustCompile(`sincos_2pi\(\s*(\w+::)?rope_turns\(`).MatchString(body) {
			t.Errorf("%s does not compute its angle with sincos_2pi(rope_turns(...))", k)
		}
	}

	var pos, freq []float32
	for _, theta := range []float64{10000, 500000} {
		for _, f := range append(invFreq(theta, 128), 1) {
			for _, p := range positions() {
				pos = append(pos, p)
				freq = append(freq, f)
			}
		}
	}
	n := len(pos)
	prog := `
static void sincospif(float x, float* s, float* c) {
    const double a = 3.14159265358979323846 * (double)x;
    *s = (float)sin(a);
    *c = (float)cos(a);
}
` + turns + "\n" + sincos + `
__global__ void ropecheck(const float* pos, const float* inv_freq, float* turns, float* s, float* c, int n) {
    for (int i = 0; i < n; i++) {
        turns[i] = rope_turns(pos[i], inv_freq[i]);
        sincos_2pi(turns[i], &s[i], &c[i]);
    }
}
`
	poison := make([]byte, 4*n)
	for i := range poison {
		poison[i] = 0xff
	}
	res, err := cudahostemu.Run(t.Context(), t.TempDir(), cudahostemu.Program{
		Source: prog,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(1), dim3(1), 0, ropecheck, pos, inv_freq, turns, s, c, %d)", n),
		Buffers: []cudahostemu.Buffer{
			{Name: "pos", CType: "float", Data: f32Bytes(pos)},
			{Name: "inv_freq", CType: "float", Data: f32Bytes(freq)},
			{Name: "turns", CType: "float", Data: poison},
			{Name: "s", CType: "float", Data: poison},
			{Name: "c", CType: "float", Data: poison},
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip("no host C++ compiler; RoPE helpers not run")
	}
	if err != nil {
		t.Fatalf("emulated RoPE helpers: %v\n--- source ---\n%s", err, prog)
	}
	gotTurns, s, c := bytesF32(res["turns"]), bytesF32(res["s"]), bytesF32(res["c"])
	var worst float64
	for i := range n {
		if math.Abs(float64(gotTurns[i])) > 0.5+0x1p-20 {
			t.Fatalf("pos %g inv_freq %g: turns %g outside [-0.5, 0.5]", pos[i], freq[i], gotTurns[i])
		}
		a := float64(pos[i]) * float64(freq[i])
		es := math.Abs(float64(s[i]) - math.Sin(a))
		ec := math.Abs(float64(c[i]) - math.Cos(a))
		if !(es <= Bound && ec <= Bound) {
			t.Fatalf("pos %g inv_freq %g: sin %g cos %g, want %g %g (error %g %g > 2^-22)",
				pos[i], freq[i], s[i], c[i], math.Sin(a), math.Cos(a), es, ec)
		}
		worst = max(worst, es, ec)
	}
	t.Logf("%d angles: max abs error %g (2^%.1f)", n, worst, math.Log2(worst))
}

// checkBranches checks that sincos_2pi issues the PTX 9.5 cycle-domain
// instructions under CUDA 13.5 or later and sincospif otherwise.
func checkBranches(t testing.TB, fn string) {
	t.Helper()
	g := strings.Index(fn, ptx95Guard)
	e := strings.Index(fn, "#else")
	if g < 0 || e < g {
		t.Fatalf("sincos_2pi lacks the CUDA 13.5 guard:\n%s", fn)
	}
	for _, want := range []string{"sin.approx.2pi.ftz.f32 %0, %1;", "cos.approx.2pi.ftz.f32 %0, %1;"} {
		if !strings.Contains(fn[g:e], want) {
			t.Errorf("sincos_2pi CUDA 13.5 branch missing %q", want)
		}
	}
}

// function returns the definition that contains sig, from the start of its
// line through the first closing brace in column 0.
func function(src, sig string) (string, error) {
	i := strings.Index(src, sig)
	if i < 0 {
		return "", fmt.Errorf("source does not define %s...)", sig)
	}
	i = strings.LastIndex(src[:i], "\n") + 1
	j := strings.Index(src[i:], "\n}\n")
	if j < 0 {
		return "", fmt.Errorf("unterminated definition of %s...)", sig)
	}
	return src[i : i+j+3], nil
}

// invFreq returns the float32 RoPE table theta^(-2i/dim).
func invFreq(theta float64, dim int) []float32 {
	f := make([]float32, dim/2)
	for i := range f {
		f[i] = float32(math.Pow(theta, -float64(2*i)/float64(dim)))
	}
	return f
}

// positions spans [0, 131072]: small positions, powers of two and their
// neighbours, and pseudo-random positions.
func positions() []float32 {
	var p []float32
	for i := range 16 {
		p = append(p, float32(i))
	}
	for s := 16; s <= 131072; s *= 2 {
		p = append(p, float32(s-1), float32(s), float32(s+1))
	}
	r := rand.New(rand.NewPCG(7, 7))
	for range 32 {
		p = append(p, float32(r.IntN(131073)))
	}
	return p
}

func f32Bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
	}
	return b
}

func bytesF32(b []byte) []float32 {
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}
