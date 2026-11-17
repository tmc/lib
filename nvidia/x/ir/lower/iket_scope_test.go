package lower

import (
	"encoding/binary"
	"errors"
	"fmt"
	nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"math"
	"slices"
	"strings"
	"testing"

	cudahostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

func TestAddIKETScope(t *testing.T) {
	head := Prelude + IKETScopePrelude(2)
	k := map[string]IKETScope{"k": {Slot: 1}}
	tests := []struct {
		name   string
		src    string
		scopes map[string]IKETScope
		want   []string // rewritten kernels
		body   string   // text the rewritten kernel k must still hold
		wrong  bool
	}{
		{"plain", (nvrtc.KernelAttr + " void __launch_bounds__(256) k(\n    int n, float* x) {\n    x[0] = n;\n}\n"), k, []string{"k"}, "x[0] = n;", false},
		{"template", ("template <int M>\n" + nvrtc.KernelAttr + " void __launch_bounds__(128) k(\n    const float* a) {\n}\n"), k, []string{"k"}, "", false},
		{"extern", ("extern \"C\" " + nvrtc.KernelAttr + " void k(const uint16_t* t, int h) {\n}\n"), k, []string{"k"}, "", false},
		{"return", (nvrtc.KernelAttr + " void k(int n) {\n    if (threadIdx.x >= n) return;\n}\n"), k, []string{"k"}, "return;", false},
		{"braces in comments and literals", (nvrtc.KernelAttr + " void k(int n) {\n    // }\n    /* } */\n    const char* s = \"}\\\"}\";\n    char c = '}';\n}\n"), k, []string{"k"}, "char c = '}';", false},
		{"directive", (nvrtc.KernelAttr + " void k(int n) {\n#define EG_X(j) { j }\n    if (n) { n++; }\n}\n"), k, []string{"k"}, "if (n) { n++; }", false},
		{"nested lambda", (nvrtc.KernelAttr + " void k(int n) {\n    auto f = [&](int j) { return n + j; };\n    n = f(1);\n}\n"), k, []string{"k"}, "auto f = [&](int j) { return n + j; };", false},
		{"unscoped kernel kept", (nvrtc.KernelAttr + " void a(int n) {\n}\n" + nvrtc.KernelAttr + " void k(int n) {\n}\n"), k, []string{"k"}, "", false},
		{"declaration", (nvrtc.KernelAttr + " void k(float* x);\n" + nvrtc.KernelAttr + " void k(float* x) {\n}\n"), k, []string{"k"}, "", false},
		{"two", (nvrtc.KernelAttr + " void a(int n) {\n}\n\n" + nvrtc.KernelAttr + " void b(int n) {\n}\n"), map[string]IKETScope{"a": {Slot: 0}, "b": {Slot: 1}}, []string{"a", "b"}, "", false},
		{"missing kernel", (nvrtc.KernelAttr + " void a(int n) {\n}\n"), k, nil, "", true},
		{"slot out of range", (nvrtc.KernelAttr + " void k(int n) {\n}\n"), map[string]IKETScope{"k": {Slot: 2}}, nil, "", true},
		{"unbalanced", (nvrtc.KernelAttr + " void k(int n) {\n    if (n) {\n}\n"), k, nil, "", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, names, err := AddIKETScope(head+tt.src, tt.scopes)
			if tt.wrong {
				if err == nil {
					t.Fatalf("AddIKETScope succeeded, want error:\n%s", got[len(head):])
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(names, tt.want) {
				t.Errorf("names = %v, want %v", names, tt.want)
			}
			if !strings.HasPrefix(got, head) {
				t.Fatal("prelude changed")
			}
			out := got[len(head):]
			if n := strings.Count(out, "iket_range_push("); n != len(tt.want) {
				t.Errorf("source has %d pushes, want %d:\n%s", n, len(tt.want), out)
			}
			if n := strings.Count(out, "__syncthreads();"); n != len(tt.want) {
				t.Errorf("source has %d barriers, want %d:\n%s", n, len(tt.want), out)
			}
			if tt.body != "" && !strings.Contains(out, tt.body) {
				t.Errorf("body lost %q:\n%s", tt.body, out)
			}
		})
	}
}

// TestAddIKETScopeDisabled checks that a source with no scoped kernels
// comes back byte for byte, with or without the prelude.
func TestAddIKETScopeDisabled(t *testing.T) {
	for _, src := range []string{
		Prelude + (nvrtc.KernelAttr + " void k(int n) {\n}\n"),
		Prelude + IKETScopePrelude(1) + (nvrtc.KernelAttr + " void k(int n) {\n}\n"),
	} {
		got, names, err := AddIKETScope(src, nil)
		if err != nil {
			t.Fatal(err)
		}
		if got != src || names != nil {
			t.Errorf("AddIKETScope(src, nil) changed the source or named %v", names)
		}
	}
}

func TestAddIKETScopeNeedsPrelude(t *testing.T) {
	if _, _, err := AddIKETScope(Prelude+(nvrtc.KernelAttr+" void k(int n) {\n}\n"), map[string]IKETScope{"k": {}}); err == nil {
		t.Fatal("AddIKETScope without IKETScopePrelude succeeded")
	}
}

// TestAddIKETScopeEmulated runs a rewritten kernel whose threads leave at
// different points, twice over three CTAs, and decodes its buffer: one
// range per CTA per launch, the slot as payload, unchanged output, and a
// planted delay inside every range of the delayed kernel only.
func TestAddIKETScopeEmulated(t *testing.T) {
	const kernels = (`
` + nvrtc.KernelAttr + ` void k(int n, float* x) {
    __shared__ float s[64];
    s[threadIdx.x] = (float)(blockIdx.x * 64 + threadIdx.x);
    __syncthreads();
    if (threadIdx.x >= n) return;
    x[blockIdx.x * 64 + threadIdx.x] += s[63 - threadIdx.x];
}

` + nvrtc.KernelAttr + ` void d(float* x) {
    x[blockIdx.x * 64 + threadIdx.x] *= 2.0f;
}
`)
	// 100 ms: far above an emulated CTA even on a loaded host, where an
	// undelayed one has taken 3 ms.
	const delay = 100_000_000
	src, names, err := AddIKETScope(Prelude+IKETScopePrelude(2)+kernels, map[string]IKETScope{
		"k": {Slot: 0},
		"d": {Slot: 1, DelayNs: delay},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(names, []string{"k", "d"}) {
		t.Fatalf("rewrote %v", names)
	}
	buf := func() []byte {
		b, err := iket.NewBuffer(iket.Config{Warps: 3, Block: [3]int{32, 1, 1}, MaxEventsPerWarp: 4})
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	x := make([]byte, 4*3*64)
	launch := strings.Join([]string{
		"eg_iket_prof[0] = prof_k",
		"eg_iket_prof[1] = prof_d",
		"eg_emu_launch(dim3(3), dim3(64), 0, k, 40, (float*)x)",
		"eg_emu_launch(dim3(3), dim3(64), 0, d, (float*)x)",
		"eg_emu_launch(dim3(3), dim3(64), 0, k, 40, (float*)x)",
		"eg_emu_launch(dim3(3), dim3(64), 0, d, (float*)x)",
	}, ";\n    ")
	res, err := cudahostemu.Run(t.Context(), t.TempDir(), cudahostemu.Program{
		Source: src,
		Launch: launch,
		Buffers: []cudahostemu.Buffer{
			{Name: "prof_k", CType: "uint8_t", Data: buf()},
			{Name: "prof_d", CType: "uint8_t", Data: buf()},
			{Name: "x", CType: "uint8_t", Data: x},
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip("no host C++ compiler; emulated kernel not run")
	}
	if err != nil {
		t.Fatal(err)
	}
	for i := range 3 * 64 {
		var want float32
		if i%64 < 40 {
			v := float32(i/64*64 + 63 - i%64)
			want = ((v)*2 + v) * 2
		}
		got := f32At(res["x"], i)
		if got != want {
			t.Fatalf("x[%d] = %g, want %g", i, got, want)
		}
	}
	for slot, name := range []string{"k", "d"} {
		tr, err := iket.Decode(res["prof_"+name], iket.LaunchInfo{
			KernelName: name, Grid: [3]int{3, 1, 1}, Block: [3]int{64, 1, 1},
			Names: map[uint16]string{IKETScopeEvent: name},
		})
		if err != nil {
			t.Fatalf("decode %s: %v", name, err)
		}
		rs := tr.Launches[0].Ranges
		if len(rs) != 6 {
			t.Fatalf("%s: %d ranges, want 2 launches of 3 CTAs", name, len(rs))
		}
		for _, r := range rs {
			pt, pv := r.EffectivePayload()
			if v, err := pv.Uint(); pt != iket.PayloadUI32 || err != nil || v != uint64(slot) {
				t.Errorf("%s: range payload %v %q, want slot %d", name, pt, pv, slot)
			}
			d := r.EndTs - r.StartTs
			if name == "d" && d < delay {
				t.Errorf("%s: range of %d ns, shorter than the planted %d ns", name, d, delay)
			}
			if name == "k" && d >= delay {
				t.Errorf("%s: range of %d ns carries the delay planted in d", name, d)
			}
		}
	}
}

func f32At(b []byte, i int) float32 {
	return math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
}

func ExampleAddIKETScope() {
	src := Prelude + IKETScopePrelude(1) + (`
` + nvrtc.KernelAttr + ` void scale(int n, float* x) {
    if (threadIdx.x >= n) return;
    x[threadIdx.x] *= 2.0f;
}
`)
	out, names, err := AddIKETScope(src, map[string]IKETScope{"scale": {Slot: 0}})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(names)
	got := out[strings.Index(out, (nvrtc.KernelAttr+" void scale")):]
	fmt.Print(strings.ReplaceAll(got, nvrtc.KernelAttr, "device-entry"))
	// Output:
	// [scale]
	// device-entry void scale(int n, float* x) {
	//     void* const eg_iket_p = eg_iket_prof[0];
	//     const bool eg_iket_t0 = eg_iket_p != nullptr && threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0;
	//     if (eg_iket_t0) iket_range_push(eg_iket_p, (iket_u16)1, (iket_u32)0);
	//     [&]() {
	//     if (threadIdx.x >= n) return;
	//     x[threadIdx.x] *= 2.0f;
	// }();
	//     if (eg_iket_p != nullptr) {
	//         __syncthreads();
	//         if (eg_iket_t0) iket_range_pop(eg_iket_p);
	//     }
	// }
}
