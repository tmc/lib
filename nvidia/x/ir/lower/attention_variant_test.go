package lower

import (
	"math"
	"slices"
	"strings"
	"testing"

	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
)

func TestAttentionVariantValidate(t *testing.T) {
	tests := []struct {
		name string
		v    AttentionVariant
		bad  string // a word the error names; "" for valid
	}{
		{"plain", AttentionVariant{}, ""},
		{"gemma3_local", AttentionVariant{Window: 512, Theta: 10000, Softcap: 0}, ""},
		{"gemma2", AttentionVariant{Window: 4096, Theta: 10000, Softcap: 50}, ""},
		{"gpt_oss_sliding", AttentionVariant{Window: 128, Theta: 150000, Sinks: true}, ""},
		{"partial_rotary", AttentionVariant{Theta: 10000, RotaryDim: 32}, ""},
		{"negative_window", AttentionVariant{Window: -1}, "window"},
		{"nan_theta", AttentionVariant{Theta: math.NaN()}, "theta"},
		{"negative_theta", AttentionVariant{Theta: -1}, "theta"},
		{"odd_rotary", AttentionVariant{RotaryDim: 31}, "rotary"},
		{"rotary_past_head", AttentionVariant{RotaryDim: 66}, "rotary"},
		{"negative_softcap", AttentionVariant{Softcap: -1}, "softcap"},
		{"inf_softcap", AttentionVariant{Softcap: float32(math.Inf(1))}, "softcap"},
	}
	for _, tt := range tests {
		err := tt.v.Validate(64)
		switch {
		case tt.bad == "" && err != nil:
			t.Errorf("%s: %v", tt.name, err)
		case tt.bad != "" && (err == nil || !strings.Contains(err.Error(), tt.bad)):
			t.Errorf("%s: error %v, want one naming %s", tt.name, err, tt.bad)
		}
	}
}

func TestAttentionVariantFeatures(t *testing.T) {
	tests := []struct {
		v    AttentionVariant
		want string
	}{
		{AttentionVariant{}, "none"},
		{AttentionVariant{Theta: 1e6, RotaryDim: 32}, "none"},
		{AttentionVariant{Window: 1}, "window"},
		{AttentionVariant{Softcap: 30}, "softcap"},
		{AttentionVariant{Sinks: true}, "sinks"},
		{AttentionVariant{Window: 128, Softcap: 30, Sinks: true}, "window+softcap+sinks"},
	}
	for _, tt := range tests {
		if got := tt.v.Features().String(); got != tt.want {
			t.Errorf("%+v: features %s, want %s", tt.v, got, tt.want)
		}
	}
}

// TestAttentionVariantRefusal checks that a kernel refuses, before launch
// and by name, a layer needing a path it was not compiled with.
func TestAttentionVariantRefusal(t *testing.T) {
	d := DecodeAttention{Name: "d", NumHeads: 8, KVHeads: 2, HeadDim: 64, PageSize: 16}
	p := PrefillAttention{Name: "p", NumHeads: 8, KVHeads: 2, HeadDim: 64, PageSize: 16, MaxPages: 4}
	tests := []struct {
		name    string
		has     AttentionFeatures
		v       AttentionVariant
		missing string // "" when the kernel serves v
	}{
		{"plain_on_plain", 0, AttentionVariant{Theta: 10000}, ""},
		{"plain_on_all", AttnWindow | AttnSoftcap | AttnSinks, AttentionVariant{}, ""},
		{"window_on_plain", 0, AttentionVariant{Window: 64}, "window"},
		{"sinks_with_softcap_on_softcap", AttnSoftcap, AttentionVariant{Softcap: 30, Sinks: true}, "needs sinks,"},
		{"sinks_with_softcap_on_sinks", AttnSinks, AttentionVariant{Softcap: 30, Sinks: true}, "needs softcap,"},
		{"window_softcap_on_window", AttnWindow, AttentionVariant{Window: 4096, Softcap: 50}, "needs softcap,"},
		{"invalid_value", AttnWindow, AttentionVariant{Window: -2}, "window -2"},
	}
	for _, tt := range tests {
		d.Variants, p.Variants = tt.has, tt.has
		for kernel, err := range map[string]error{"decode": d.CheckVariant(tt.v), "prefill": p.CheckVariant(tt.v)} {
			switch {
			case tt.missing == "" && err != nil:
				t.Errorf("%s %s: %v", tt.name, kernel, err)
			case tt.missing != "" && (err == nil || !strings.Contains(err.Error(), tt.missing)):
				t.Errorf("%s %s: error %v, want one containing %q", tt.name, kernel, err, tt.missing)
			}
		}
	}
	// A path no attention kernel has.
	d.Variants = 1 << 7
	if _, err := d.CUDA(); err == nil {
		t.Error("decode with an unknown variant path: no error")
	}
	p.Variants = 1 << 7
	if _, err := p.CUDA(); err == nil {
		t.Error("prefill with an unknown variant path: no error")
	}
}

func TestAttentionVariantCInit(t *testing.T) {
	v := AttentionVariant{Window: 512, Theta: 10000, RotaryDim: 32, Softcap: 50, Sinks: true}
	if got, want := v.CInit("s"), "eg_attn_variant{512, 32, 10000.0f, 50.0f, s}"; got != want {
		t.Errorf("CInit = %s, want %s", got, want)
	}
	v.Sinks = false
	if got, want := v.CInit("s"), "eg_attn_variant{512, 32, 10000.0f, 50.0f, nullptr}"; got != want {
		t.Errorf("CInit = %s, want %s", got, want)
	}
}

// TestAttentionVariantCLayout checks eg_attn_variant's size and field
// offsets as a host C++ compiler lays them out, which is how the CUDA
// compilers lay out a struct of these types on a 64-bit target.
func TestAttentionVariantCLayout(t *testing.T) {
	res := runEmu(t, "#include <cstddef>\n"+AttentionVariantCDecl,
		"out[0] = sizeof(eg_attn_variant), out[1] = alignof(eg_attn_variant), out[2] = offsetof(eg_attn_variant, theta), "+
			"out[3] = offsetof(eg_attn_variant, softcap), out[4] = offsetof(eg_attn_variant, sinks)",
		emuBuf{"out", "int32_t", make([]byte, 20)})
	if got, want := i32s(res["out"]), []int32{24, 8, 8, 12, 16}; !slices.Equal(got, want) {
		t.Errorf("size, align, theta, softcap, sinks = %v, want %v", got, want)
	}
}

// TestAttentionVariantCodeMutants breaks each variant path's code in the
// emitted kernels and checks the emulated output fails the float64
// reference: the prefill window's first tile skipped too far, the decode
// window's first key one late, and the sink's rescale of the output
// dropped in the decode merge and in prefill.
func TestAttentionVariantCodeMutants(t *testing.T) {
	parallelTest(t)
	all := AttnWindow | AttnSoftcap | AttnSinks
	sinks := make([]float32, 32)
	for h := range sinks {
		sinks[h] = float32(h%5) - 1
	}
	decodeMut := []struct{ name, old, repl string }{
		{"decode_window_lo", "max(0, len - av.window)", "max(0, len - av.window + 1)"},
		{"decode_merge_sink_scale", "        acc.x *= cr, acc.y *= cr;\n", ""},
	}
	for _, m := range decodeMut {
		t.Run(m.name, func(t *testing.T) {
			parallelTest(t)
			a := DecodeAttention{Name: "dattn_cm", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16, Variants: all}
			src, err := a.Source()
			if err != nil {
				t.Fatal(err)
			}
			src = strings.TrimPrefix(src, Prelude)
			if strings.Count(src, m.old) != 1 {
				t.Fatalf("%q not in source once", m.old)
			}
			c := newDecodeCase(t, a, []int32{300, 37}, 17)
			c.av, c.sinks = AttentionVariant{Window: 200, Sinks: true}, sinks
			want, err := c.reference()
			if err != nil {
				t.Fatal(err)
			}
			got, _ := c.run(t, strings.Replace(src, m.old, m.repl, 1), DecodePlan{Splits: 4, Chunk: 64}, 1)
			if e := worstHeadErr(got, want, a.HeadDim); e <= decodeTol {
				t.Errorf("mutant survived: %.2e", e)
			} else {
				t.Logf("mutant killed: %.2e", e)
			}
		})
	}
	prefillMut := []struct{ name, old, repl string }{
		{"prefill_window_tile_skip", "max(0, start + r0 - av.window + 1) / BKV * BKV", "(max(0, start + r0 - av.window + 1) / BKV + 1) * BKV"},
		{"prefill_sink_scale", "#pragma unroll\n        for (int nt = 0; nt < NTD; ++nt) o[nt][0] *= c0, o[nt][1] *= c0, o[nt][2] *= c1, o[nt][3] *= c1;\n    }\n", "    }\n"},
	}
	for _, m := range prefillMut {
		t.Run(m.name, func(t *testing.T) {
			parallelTest(t)
			a := PrefillAttention{Name: "pfa_cm", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16, MaxPages: 12, Variants: all}
			src, err := a.CUDA()
			if err != nil {
				t.Fatal(err)
			}
			if strings.Count(src, m.old) != 1 {
				t.Fatalf("%q not in source once", m.old)
			}
			c := newPrefillCase(t, a, 100, 77)
			c.av, c.sinks = AttentionVariant{Window: 40, Sinks: true}, sinks
			if e := maxAbsErr(c.run(t, strings.Replace(src, m.old, m.repl, 1)), c.reference()); e <= prefillTol {
				t.Errorf("mutant survived: %g", e)
			} else {
				t.Logf("mutant killed: %g", e)
			}
		})
	}
}

func TestAttentionVariantFor(t *testing.T) {
	layer := func(headDim, window int, theta float64, rotary int) modelfacts.Layer {
		var l modelfacts.Layer
		l.HeadDim = headDim
		l.Attention.SlidingWindow = window
		l.RoPE = &modelfacts.RoPE{Theta: theta, RotaryDim: rotary}
		return l
	}
	tests := []struct {
		name  string
		layer modelfacts.Layer
		want  AttentionVariant
		bad   string // a word the error names; "" for valid
	}{
		{"llama3", layer(128, 0, 500000, 128), AttentionVariant{Theta: 500000, RotaryDim: 128}, ""},
		{"mistral_sliding", layer(128, 4096, 10000, 128), AttentionVariant{Window: 4096, Theta: 10000, RotaryDim: 128}, ""},
		{"gemma3_local", layer(256, 1024, 10000, 256), AttentionVariant{Window: 1024, Theta: 10000, RotaryDim: 256}, ""},
		{"gemma3_global", layer(256, 0, 1000000, 256), AttentionVariant{Theta: 1000000, RotaryDim: 256}, ""},
		{"phi_partial_rotary", layer(80, 0, 10000, 32), AttentionVariant{Theta: 10000, RotaryDim: 32}, ""},
		{"rotary_past_head", layer(64, 0, 10000, 128), AttentionVariant{}, "rotary"},
		{"negative_window", layer(64, -4, 10000, 64), AttentionVariant{}, "window"},
	}
	for _, tt := range tests {
		got, err := AttentionVariantFor(tt.layer)
		switch {
		case tt.bad == "" && err != nil:
			t.Errorf("%s: %v", tt.name, err)
		case tt.bad != "" && (err == nil || !strings.Contains(err.Error(), tt.bad)):
			t.Errorf("%s: error %v, want one naming %s", tt.name, err, tt.bad)
		case got != tt.want:
			t.Errorf("%s: %+v, want %+v", tt.name, got, tt.want)
		}
	}
}
