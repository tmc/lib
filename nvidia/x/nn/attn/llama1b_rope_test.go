package attn

import (
	"encoding/json"
	"math"
	"os"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// megaRoPETable returns the mega_rope_inv_freq table defined in src.
func megaRoPETable(t *testing.T, src string) []float32 {
	t.Helper()
	m := regexp.MustCompile(`(?s)__device__ const float mega_rope_inv_freq\[(\d+)\] = \{(.*?)\};`).FindAllStringSubmatch(src, -1)
	if len(m) != 1 {
		t.Fatalf("source defines mega_rope_inv_freq %d times, want 1", len(m))
	}
	n, err := strconv.Atoi(m[0][1])
	if err != nil {
		t.Fatal(err)
	}
	var inv []float32
	for _, f := range strings.FieldsFunc(m[0][2], func(r rune) bool { return r == ',' || r == ' ' || r == '\n' }) {
		v, err := strconv.ParseFloat(strings.TrimSuffix(f, "f"), 32)
		if err != nil {
			t.Fatalf("table literal %q: %v", f, err)
		}
		inv = append(inv, float32(v))
	}
	if len(inv) != n {
		t.Fatalf("table has %d literals, declared %d", len(inv), n)
	}
	return inv
}

// TestLlamaRoPEInvFreq checks that ropeInvFreq, the table the CPU
// reference rotates by, and the mega_rope_inv_freq table the megakernel
// source defines, are the inverse frequencies transformers computes: each
// is compared bit for bit with the golden tables of package rope's
// testdata, for each config whose head dimension the megakernel supports,
// with and without llama3 scaling. stress-rounding's band edges are
// factors float32 cannot hold.
func TestLlamaRoPEInvFreq(t *testing.T) {
	b, err := os.ReadFile("../../host/shape/rope/testdata/hf_llama3.json")
	if err != nil {
		t.Fatal(err)
	}
	var golden []struct {
		Name        string
		Theta       float64
		HeadDim     int `json:"head_dim"`
		Factor      float64
		Low, High   float64
		Orig        int
		Bits        []uint32
		DefaultBits []uint32 `json:"default_bits"`
	}
	if err := json.Unmarshal(b, &golden); err != nil {
		t.Fatal(err)
	}
	checked := 0
	for _, g := range golden {
		if g.HeadDim > 128 {
			continue
		}
		for _, scaled := range []bool{false, true} {
			cfg := Llama32_1BConfig()
			cfg.HeadDim = g.HeadDim
			cfg.HiddenSize = cfg.NumAttentionHeads * g.HeadDim
			cfg.RoPETheta = float32(g.Theta)
			cfg.RoPEScaling = LlamaRoPEScaling{}
			want := g.DefaultBits
			if scaled {
				cfg.RoPEScaling = LlamaRoPEScaling{Factor: g.Factor, LowFreqFactor: g.Low, HighFreqFactor: g.High, OrigMaxPos: g.Orig}
				want = g.Bits
			}
			ref, err := cfg.ropeInvFreq()
			if err != nil {
				t.Fatalf("%s: %v", g.Name, err)
			}
			src, _, err := LlamaDecodeMegakernelSource(cfg)
			if err != nil {
				t.Fatalf("%s: %v", g.Name, err)
			}
			for _, tab := range []struct {
				name string
				got  []float32
			}{{"ropeInvFreq", ref}, {"kernel table", megaRoPETable(t, src)}} {
				if len(tab.got) != len(want) {
					t.Fatalf("%s %s: %d entries, want %d", g.Name, tab.name, len(tab.got), len(want))
				}
				for i, f := range tab.got {
					if math.Float32bits(f) != want[i] {
						t.Errorf("%s scaled=%v: %s pair %d is %g, transformers has %g", g.Name, scaled, tab.name, i, f, math.Float32frombits(want[i]))
					}
				}
			}
			checked++
		}
	}
	if checked != 8 {
		t.Fatalf("checked %d tables, want 8 (4 configs, scaled and not)", checked)
	}
}
