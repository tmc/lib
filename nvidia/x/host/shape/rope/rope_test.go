package rope

import (
	"encoding/json"
	"math"
	"os"
	"slices"
	"testing"
)

// hfConfig is one row of testdata/hf_llama3.json, written by
// testdata/hf_llama3.py with transformers 5.2.0 and torch 2.10.0 (CPU).
// Bits are the scaled inverse frequencies and DefaultBits the unscaled ones.
type hfConfig struct {
	Name        string
	Theta       float64
	HeadDim     int `json:"head_dim"`
	Factor      float64
	Low, High   float64
	Orig        int
	Bits        []uint32
	DefaultBits []uint32 `json:"default_bits"`
}

func (c hfConfig) smooth() Smooth {
	return Smooth{Factor: c.Factor, LowFreqFactor: c.Low, HighFreqFactor: c.High, OriginalMaxPositionEmbeddings: c.Orig}
}

func readHF(t *testing.T) []hfConfig {
	t.Helper()
	b, err := os.ReadFile("testdata/hf_llama3.json")
	if err != nil {
		t.Fatal(err)
	}
	var cs []hfConfig
	if err := json.Unmarshal(b, &cs); err != nil {
		t.Fatal(err)
	}
	if len(cs) != 5 {
		t.Fatalf("read %d configs, want 5", len(cs))
	}
	return cs
}

// ulps returns the largest distance in float32 ulps between got and the
// float32 values whose bits are want, and the index where it occurs.
func ulps(t *testing.T, got []float32, want []uint32) (max int64, at int) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("len = %d, want %d", len(got), len(want))
	}
	at = -1
	for i, g := range got {
		d := int64(math.Float32bits(g)) - int64(want[i])
		if d < 0 {
			d = -d
		}
		if d > max {
			max, at = d, i
		}
	}
	return max, at
}

// TestInvFreq bounds InvFreq against transformers' default frequencies.
// They can differ only where torch's powf rounds differently from
// math.Pow rounded to float32: at most 1 ulp. All five configs match exactly.
func TestInvFreq(t *testing.T) {
	for _, c := range readHF(t) {
		inv, err := InvFreq(c.Theta, c.HeadDim)
		if err != nil {
			t.Fatal(err)
		}
		if d, at := ulps(t, inv, c.DefaultBits); d > 1 {
			t.Errorf("%s: InvFreq is %d ulp from transformers at pair %d, want <= 1", c.Name, d, at)
		}
	}
	for _, dim := range []int{0, -2, 63} {
		if _, err := InvFreq(10000, dim); err == nil {
			t.Errorf("InvFreq(10000, %d) succeeded, want an error", dim)
		}
	}
}

// TestSmoothScale checks that Smooth.Scale, given transformers' own default
// frequencies, reproduces its llama3 frequencies bit for bit.
func TestSmoothScale(t *testing.T) {
	for _, c := range readHF(t) {
		inv := make([]float32, len(c.DefaultBits))
		for i, b := range c.DefaultBits {
			inv[i] = math.Float32frombits(b)
		}
		c.smooth().Scale(inv)
		if d, at := ulps(t, inv, c.Bits); d != 0 {
			t.Errorf("%s: Scale is %d ulp from transformers at pair %d, want 0", c.Name, d, at)
		}
	}
}

// TestLlama3 bounds InvFreq followed by Scaling.Apply against
// transformers. The bound is InvFreq's 1 ulp; the smooth band can amplify
// it, but all five configs match exactly.
func TestLlama3(t *testing.T) {
	for _, c := range readHF(t) {
		inv, err := InvFreq(c.Theta, c.HeadDim)
		if err != nil {
			t.Fatal(err)
		}
		s := Scaling{Type: "llama3", Factor: c.Factor, LowFreqFactor: c.Low, HighFreqFactor: c.High, OriginalMaxPositionEmbeddings: c.Orig}
		if err := s.Apply(inv); err != nil {
			t.Fatal(err)
		}
		if d, at := ulps(t, inv, c.Bits); d > 1 {
			t.Errorf("%s: llama3 inv_freq is %d ulp from transformers at pair %d, want <= 1", c.Name, d, at)
		}
	}
}

// TestBoundaryConfigs checks that each stress config puts a wavelength
// exactly on each band edge, so TestSmoothScale covers the edge comparisons.
func TestBoundaryConfigs(t *testing.T) {
	n := 0
	for _, c := range readHF(t) {
		if c.Name != "stress-boundary" && c.Name != "stress-rounding" {
			continue
		}
		n++
		orig := float64(c.Orig)
		low, high := float32(orig/c.Low), float32(orig/c.High)
		var atLow, atHigh int
		for _, b := range c.DefaultBits {
			w := float32((1 / math.Float32frombits(b)) * float32(2*math.Pi))
			if w == low {
				atLow++
			}
			if w == high {
				atHigh++
			}
		}
		if atLow != 1 || atHigh != 1 {
			t.Errorf("%s: wavelengths on the low edge: %d, on the high edge: %d; want 1 and 1", c.Name, atLow, atHigh)
		}
	}
	if n != 2 {
		t.Fatalf("found %d stress configs, want 2", n)
	}
}

func TestSmoothValidate(t *testing.T) {
	ok := Smooth{Factor: 8, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPositionEmbeddings: 8192}
	for _, tt := range []struct {
		name string
		edit func(*Smooth)
		ok   bool
	}{
		{"valid", func(*Smooth) {}, true},
		{"zero factor", func(s *Smooth) { s.Factor = 0 }, false},
		{"infinite factor", func(s *Smooth) { s.Factor = math.Inf(1) }, false},
		{"zero low", func(s *Smooth) { s.LowFreqFactor = 0 }, false},
		{"high equals low", func(s *Smooth) { s.HighFreqFactor = 1 }, false},
		{"high below low", func(s *Smooth) { s.HighFreqFactor = 0.5 }, false},
		{"no original", func(s *Smooth) { s.OriginalMaxPositionEmbeddings = 0 }, false},
	} {
		s := ok
		tt.edit(&s)
		if err := s.Validate(); (err == nil) != tt.ok {
			t.Errorf("%s: Validate() = %v, want ok %v", tt.name, err, tt.ok)
		}
	}
}

func TestScalingApply(t *testing.T) {
	params := Scaling{Factor: 32, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPositionEmbeddings: 8192}
	for _, tt := range []struct {
		typ    string
		params bool
		scaled bool
		ok     bool
	}{
		{"", false, false, true},
		{"default", false, false, true},
		{"default", true, false, true},
		{"llama3", true, true, true},
		{"llama3", false, false, false},
		{"yarn", true, false, false},
		{"linear", true, false, false},
		{"dynamic", true, false, false},
		{"longrope", true, false, false},
		{"Llama3", true, false, false},
	} {
		s := Scaling{Type: tt.typ}
		if tt.params {
			s = params
			s.Type = tt.typ
		}
		inv, err := InvFreq(500000, 64)
		if err != nil {
			t.Fatal(err)
		}
		plain := slices.Clone(inv)
		err = s.Apply(inv)
		if (err == nil) != tt.ok {
			t.Errorf("%+v: Apply() = %v, want ok %v", s, err, tt.ok)
		}
		if scaled := !slices.Equal(inv, plain); scaled != tt.scaled {
			t.Errorf("%+v: frequencies changed %v, want %v", s, scaled, tt.scaled)
		}
	}
}
