package cudadtype

import (
	"encoding/json"
	"math"
	"strings"
	"testing"
)

func TestSiteValidate(t *testing.T) {
	tests := []struct {
		name string
		s    Site
		err  string // substring; "" means valid
	}{
		{"bf16_bf16", Site{Store: BF16, Acc: BF16}, ""},
		{"bf16_f32", Site{Store: BF16, Acc: F32}, ""},
		{"f32_f64", Site{Store: F32, Acc: F64}, ""},
		{"e4m3_f32", Site{Store: E4M3, Acc: F32}, ""},
		{"f16_f32", Site{Store: F16, Acc: F32}, ""},
		{"bf16_f16", Site{Store: BF16, Acc: F16}, ""},
		{"rz_store", Site{Store: BF16, Acc: F32, Rounding: RoundTowardZero}, ""},
		{"rz_both", Site{Store: BF16, Acc: BF16, Rounding: RoundTowardZero}, ""},
		{"zero", Site{}, "store"},
		{"no_acc", Site{Store: BF16}, "acc"},
		{"e2m1_store", Site{Store: E2M1, Acc: F32}, "store e2m1"},
		{"int_store", Site{Store: I32, Acc: F32}, "store i32"},
		{"e4m3_acc", Site{Store: E4M3, Acc: E4M3}, "acc e4m3"},
		{"narrow_acc", Site{Store: F32, Acc: BF16}, "narrower"},
		{"f16_acc_bf16", Site{Store: F16, Acc: BF16}, "narrower"},
		{"rz_e4m3", Site{Store: E4M3, Acc: F32, Rounding: RoundTowardZero}, "not defined for e4m3"},
		{"rz_f16", Site{Store: F16, Acc: F32, Rounding: RoundTowardZero}, "not defined for f16"},
		{"rz_nothing", Site{Store: F32, Acc: F64, Rounding: RoundTowardZero}, "narrows nothing"},
		{"bad_rounding", Site{Store: BF16, Acc: F32, Rounding: 7}, "invalid rounding"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.s.Validate()
			if tt.err == "" {
				if err != nil {
					t.Fatalf("Validate() = %v, want nil", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Fatalf("Validate() = %v, want error containing %q", err, tt.err)
			}
		})
	}
}

func TestSiteRound(t *testing.T) {
	// 1+3/512 lies between the BF16 neighbours 1 and 1+1/128: it rounds
	// up to nearest and down toward zero.
	x := float32(1 + 3.0/512)
	tests := []struct {
		s    Site
		x    float32
		want float32
	}{
		{Site{Store: F32, Acc: F64}, x, x},
		{Site{Store: F64, Acc: F64}, x, x},
		{Site{Store: BF16, Acc: F32}, x, 1 + 1.0/128},
		{Site{Store: BF16, Acc: F32, Rounding: RoundTowardZero}, x, 1},
		{Site{Store: BF16, Acc: F32, Rounding: RoundTowardZero}, -x, -1},
		{Site{Store: F16, Acc: F32}, 1 + 1.0/4096, 1},
		{Site{Store: E4M3, Acc: F32}, 1000, 448},
	}
	for _, tt := range tests {
		if got := tt.s.Round(tt.x); got != tt.want {
			t.Errorf("%+v.Round(%v) = %v, want %v", tt.s, tt.x, got, tt.want)
		}
	}
	nan := float32(math.NaN())
	rz := Site{Store: BF16, Acc: BF16, Rounding: RoundTowardZero}
	if got := rz.Round(nan); got == got {
		t.Errorf("rz Round(NaN) = %v, want NaN", got)
	}
}

func TestSiteAdd(t *testing.T) {
	// 256 + 1 is not a BF16 value: BF16 accumulation keeps 256, FP32 and
	// F64 keep 257. 1 + 2^-30 separates F32 from F64.
	tests := []struct {
		acc  DType
		a, b float64
		want float64
	}{
		{BF16, 256, 1, 256},
		{F16, 2048, 1, 2048},
		{F32, 256, 1, 257},
		{F32, 1, 0x1p-30, 1},
		{F64, 1, 0x1p-30, 1 + 0x1p-30},
		{BF16, 0, 1 + 3.0/512, 1 + 1.0/128}, // the term rounds to Acc too
		{F32, 0, 1 + 0x1p-30, 1},
	}
	for _, tt := range tests {
		s := Site{Store: BF16, Acc: tt.acc}
		if got := s.Add(tt.a, tt.b); got != tt.want {
			t.Errorf("Acc %v: Add(%v, %v) = %v, want %v", tt.acc, tt.a, tt.b, got, tt.want)
		}
	}
	// Toward zero applies to the BF16 accumulator too: 1 + 3/512 truncates.
	rz := Site{Store: BF16, Acc: BF16, Rounding: RoundTowardZero}
	if got := rz.Add(1, 3.0/512); got != 1 {
		t.Errorf("rz Add = %v, want 1", got)
	}
}

func TestPlan(t *testing.T) {
	p := Plan{
		"moe.routed":    {Store: BF16, Acc: BF16},
		"attn.scores_2": {Store: BF16, Acc: F32},
	}
	if err := p.Validate(); err != nil {
		t.Fatal(err)
	}
	s, err := p.Site("moe.routed")
	if err != nil || s != (Site{Store: BF16, Acc: BF16}) {
		t.Fatalf("Site(moe.routed) = %+v, %v", s, err)
	}
	if _, err := p.Site("moe.shared"); err == nil || !strings.Contains(err.Error(), `no site "moe.shared"`) {
		t.Errorf("Site(moe.shared) error = %v, want no site", err)
	}
	p["bad"] = Site{Store: F32, Acc: BF16}
	if _, err := p.Site("bad"); err == nil || !strings.Contains(err.Error(), "narrower") {
		t.Errorf("Site(bad) error = %v, want the validation error", err)
	}
	if err := p.Validate(); err == nil || !strings.Contains(err.Error(), "site bad") {
		t.Errorf("Validate() = %v, want site bad", err)
	}
	for _, name := range []string{"", "Moe", "moe.", ".moe", "moe..x", "1moe", "moe-x", "moe.2x"} {
		if err := (Plan{name: {Store: F32, Acc: F32}}).Validate(); err == nil {
			t.Errorf("name %q validated, want error", name)
		}
	}
}

func TestPlanJSON(t *testing.T) {
	p := Plan{
		"a":   {Store: BF16, Acc: BF16},
		"a.b": {Store: BF16, Acc: F32, Rounding: RoundTowardZero},
		"c":   {Store: F32, Acc: F64},
	}
	b, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	const want = `{"a":{"store":"bf16","acc":"bf16"},"a.b":{"store":"bf16","acc":"f32","rounding":"rz"},"c":{"store":"f32","acc":"f64"}}`
	if string(b) != want {
		t.Errorf("Marshal = %s, want %s", b, want)
	}
	var q Plan
	if err := json.Unmarshal(b, &q); err != nil {
		t.Fatal(err)
	}
	if len(q) != len(p) {
		t.Fatalf("round trip = %v, want %v", q, p)
	}
	for k, v := range p {
		if q[k] != v {
			t.Errorf("round trip %s = %+v, want %+v", k, q[k], v)
		}
	}
	if err := json.Unmarshal([]byte(`{"a":{"store":"bf16","acc":"bf16","rounding":"ru"}}`), &q); err == nil {
		t.Error(`Unmarshal rounding "ru" succeeded, want error`)
	}
	if _, err := Rounding(5).MarshalText(); err == nil {
		t.Error("Rounding(5).MarshalText succeeded, want error")
	}
}
