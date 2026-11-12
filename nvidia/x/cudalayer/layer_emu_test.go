package cudalayer

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// TestRMSNormQKVHostEmu runs RMSNormQKV on the host emulator under
// AddressSanitizer with the dynamic shared memory KernelSharedMemoryBytes
// gives, and checks it against a host reference. cudahostemu.Run allocates
// the request plus 16 bytes, so a request smaller than the kernel's one
// float per thread overflows the heap and fails the run.
func TestRMSNormQKVHostEmu(t *testing.T) {
	const (
		dim    = 64
		qDim   = 64
		kvDim  = 32
		tokens = 2
	)
	cfg := ProjectionNormConfig{Dim: dim, Threads: 64, Epsilon: 1e-5}
	shared, err := cfg.KernelSharedMemoryBytes("RMSNormQKV")
	if err != nil {
		t.Fatal(err)
	}

	fill := func(n int, scale float32, seed int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = scale * float32((i*7+seed*13)%17-8) / 8
		}
		return v
	}
	x := fill(tokens*dim, 1, 1)
	norm := fill(dim, 0.5, 2)
	for i := range norm {
		norm[i] += 1
	}
	wq, wk, wv := fill(qDim*dim, 0.1, 3), fill(kvDim*dim, 0.1, 4), fill(kvDim*dim, 0.1, 5)

	f32 := func(v []float32) []byte {
		b := make([]byte, 4*len(v))
		for i, f := range v {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
		}
		return b
	}
	i32 := func(v ...int32) []byte {
		b := make([]byte, 4*len(v))
		for i, n := range v {
			binary.LittleEndian.PutUint32(b[4*i:], uint32(n))
		}
		return b
	}
	u64 := func(v ...uint64) []byte {
		b := make([]byte, 8*len(v))
		for i, n := range v {
			binary.LittleEndian.PutUint64(b[8*i:], n)
		}
		return b
	}
	// The emulator's __shared__ is a static; bind the extern array to
	// the launch's dynamic shared memory as the device does.
	const decl = "extern __shared__ float reduce[];"
	if n := strings.Count(ProjectionResidualRMSNormTemplate, decl); n != 2 {
		t.Fatalf("template declares %q %d times, want 2", decl, n)
	}
	src := strings.ReplaceAll(ProjectionResidualRMSNormTemplate, decl,
		"float* reduce = reinterpret_cast<float*>(eg_emu_dynamic_smem());")
	p := cudahostemu.Program{
		Source: src,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), %d, RMSNormQKV, x, norm, wq, wk, wv, rows, row_gen, tok_gen, status, normalized, q, k, v, %d, %d, %d, %d, %d, %gf)",
			tokens, cfg.Threads, shared, dim, qDim, kvDim, tokens, tokens, cfg.Epsilon),
		Buffers: []cudahostemu.Buffer{
			{Name: "x", CType: "float", Data: f32(x)},
			{Name: "norm", CType: "float", Data: f32(norm)},
			{Name: "wq", CType: "float", Data: f32(wq)},
			{Name: "wk", CType: "float", Data: f32(wk)},
			{Name: "wv", CType: "float", Data: f32(wv)},
			{Name: "rows", CType: "int", Data: i32(0, 1)},
			{Name: "row_gen", CType: "unsigned long long", Data: u64(1, 1)},
			{Name: "tok_gen", CType: "unsigned long long", Data: u64(1, 1)},
			{Name: "status", CType: "int", Data: i32(0, 0)},
			{Name: "normalized", CType: "float", Data: cudahostemu.Poison(4 * tokens * dim)},
			{Name: "q", CType: "float", Data: cudahostemu.Poison(4 * tokens * qDim)},
			{Name: "k", CType: "float", Data: cudahostemu.Poison(4 * tokens * kvDim)},
			{Name: "v", CType: "float", Data: cudahostemu.Poison(4 * tokens * kvDim)},
		},
		Flags: asanHeapOnly(t),
	}
	out, err := cudahostemu.Run(context.Background(), t.TempDir(), p)
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("RMSNormQKV with %d bytes dynamic smem: %v", shared, err)
	}

	floats := func(b []byte) []float32 {
		v := make([]float32, len(b)/4)
		for i := range v {
			v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
		}
		return v
	}
	if s := floats(out["status"]); s[0] != 0 || s[1] != 0 {
		t.Fatalf("row status = %v, want 0", s)
	}
	gotN, gotQ, gotK, gotV := floats(out["normalized"]), floats(out["q"]), floats(out["k"]), floats(out["v"])
	check := func(what string, i int, got, want float32) {
		t.Helper()
		if d := math.Abs(float64(got - want)); !(d <= 1e-4*(1+math.Abs(float64(want)))) {
			t.Errorf("%s[%d] = %v, want %v", what, i, got, want)
		}
	}
	for tok := range tokens {
		row := x[tok*dim : (tok+1)*dim]
		var ss float64
		for _, f := range row {
			ss += float64(f) * float64(f)
		}
		scale := 1 / math.Sqrt(ss/dim+float64(cfg.Epsilon))
		n := make([]float64, dim)
		for i := range n {
			n[i] = float64(row[i]) * scale * float64(norm[i])
			check("normalized", tok*dim+i, gotN[tok*dim+i], float32(n[i]))
		}
		dot := func(w []float32, out int) float32 {
			var s float64
			for in := range dim {
				s += n[in] * float64(w[out*dim+in])
			}
			return float32(s)
		}
		for o := range qDim {
			check("q", tok*qDim+o, gotQ[tok*qDim+o], dot(wq, o))
		}
		for o := range kvDim {
			check("k", tok*kvDim+o, gotK[tok*kvDim+o], dot(wk, o))
			check("v", tok*kvDim+o, gotV[tok*kvDim+o], dot(wv, o))
		}
	}
}

// asanHeapOnly returns the flags for AddressSanitizer heap checks only,
// spelled for the compiler cudahostemu uses: the emulator memsets its
// static __shared__ section as one range, which global redzones would flag.
func asanHeapOnly(t *testing.T) []string {
	t.Helper()
	cxx, err := cudahostemu.Compiler()
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	family, err := cudahostemu.CompilerFamily(cxx)
	if err != nil {
		t.Fatal(err)
	}
	switch family {
	case "clang":
		return []string{"-fsanitize=address", "-mllvm", "-asan-globals=0"}
	case "gcc":
		return []string{"-fsanitize=address", "--param", "asan-globals=0"}
	}
	t.Skipf("%s is neither clang nor GCC: no known flag turns off ASan's global checks", cxx)
	return nil
}
