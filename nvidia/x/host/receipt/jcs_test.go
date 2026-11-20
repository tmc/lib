package receipt

import (
	"math"
	"testing"
)

// TestFormatJCSNumber uses the number vectors of RFC 8785 Appendix B and
// the slice-1 additions.
func TestFormatJCSNumber(t *testing.T) {
	tests := []struct {
		bits uint64
		want string
	}{
		{0x0000000000000000, "0"},
		{0x8000000000000000, "0"},
		{0x0000000000000001, "5e-324"},
		{0x8000000000000001, "-5e-324"},
		{0x7fefffffffffffff, "1.7976931348623157e+308"},
		{0xffefffffffffffff, "-1.7976931348623157e+308"},
		{0x4340000000000000, "9007199254740992"},
		{0xc340000000000000, "-9007199254740992"},
		{0x4430000000000000, "295147905179352830000"},
		{0x44b52d02c7e14af5, "9.999999999999997e+22"},
		{0x44b52d02c7e14af6, "1e+23"},
		{0x44b52d02c7e14af7, "1.0000000000000001e+23"},
		{0x444b1ae4d6e2ef4e, "999999999999999700000"},
		{0x444b1ae4d6e2ef4f, "999999999999999900000"},
		{0x444b1ae4d6e2ef50, "1e+21"},
		{0x3eb0c6f7a0b5ed8c, "9.999999999999997e-7"},
		{0x3eb0c6f7a0b5ed8d, "0.000001"},
		{0x41b3de4355555553, "333333333.3333332"},
		{0x41b3de4355555554, "333333333.33333325"},
		{0x41b3de4355555555, "333333333.3333333"},
		{0x41b3de4355555556, "333333333.3333334"},
		{0x41b3de4355555557, "333333333.33333343"},
		{0xbecbf647612f3696, "-0.0000033333333333333333"},
		{0x43143ff3c1cb0959, "1424953923781206.2"},
		{math.Float64bits(0.05), "0.05"},
		{math.Float64bits(1e-4), "0.0001"},
		{math.Float64bits(1e-7), "1e-7"},
		{math.Float64bits(0.002), "0.002"},
		{math.Float64bits(1.5e-7), "1.5e-7"},
		{math.Float64bits(100), "100"},
	}
	for _, tt := range tests {
		got, err := FormatJCSNumber(math.Float64frombits(tt.bits))
		if err != nil || got != tt.want {
			t.Errorf("%#016x: got %q, %v; want %q", tt.bits, got, err, tt.want)
		}
	}
	for _, bits := range []uint64{0x7fffffffffffffff, 0x7ff0000000000000, 0xfff0000000000000} {
		if _, err := FormatJCSNumber(math.Float64frombits(bits)); err == nil {
			t.Errorf("%#016x: no error", bits)
		}
	}
}

func TestCanonicalizeJSON(t *testing.T) {
	tests := []struct {
		name, in, want string
	}{
		{
			// RFC 8785 §3.2.2.
			"rfc-example",
			`{
  "numbers": [333333333.33333329, 1E30, 4.50, 2e-3, 0.000000000000000000000000001],
  "string": "\u20ac$\u000F\u000aA'\u0042\u0022\u005c\\\"\/",
  "literals": [null, true, false]
}`,
			`{"literals":[null,true,false],"numbers":[333333333.3333333,1e+30,4.5,0.002,1e-27],"string":"€$\u000f\nA'B\"\\\\\"/"}`,
		},
		{
			// RFC 8785 §3.2.3: keys sorted by UTF-16 code units, so the
			// emoji (a surrogate pair) sorts before U+FB33.
			"rfc-sorting",
			`{"\u20ac":"Euro Sign","\r":"Carriage Return","\ufb33":"Hebrew Letter Dalet With Dagesh","1":"One","\ud83d\ude00":"Emoji: Grinning Face","\u0080":"Control","\u00f6":"Latin Small Letter O With Diaeresis"}`,
			"{\"\\r\":\"Carriage Return\",\"1\":\"One\",\"\u0080\":\"Control\",\"\u00f6\":\"Latin Small Letter O With Diaeresis\",\"\u20ac\":\"Euro Sign\",\"\U0001F600\":\"Emoji: Grinning Face\",\"\ufb33\":\"Hebrew Letter Dalet With Dagesh\"}",
		},
		{"negative-zero", `[-0, -0.0, 0e5]`, `[0,0,0]`},
		{"html-not-escaped", `{"a":"<&>"}`, `{"a":"<&>"}`},
		{"seed-as-string", `{"seed":"18446744073709551615"}`, `{"seed":"18446744073709551615"}`},
	}
	for _, tt := range tests {
		got, err := CanonicalizeJSON([]byte(tt.in))
		if err != nil {
			t.Errorf("%s: %v", tt.name, err)
			continue
		}
		if string(got) != tt.want {
			t.Errorf("%s:\ngot  %s\nwant %s", tt.name, got, tt.want)
		}
	}
	if _, err := CanonicalizeJSON([]byte(`{} {}`)); err == nil {
		t.Error("trailing value: no error")
	}
}

func TestDigestJCSStable(t *testing.T) {
	type s struct {
		B float64 `json:"b"`
		A string  `json:"a"`
	}
	d1, err := DigestJCS(s{B: 0.1, A: "x"})
	if err != nil {
		t.Fatal(err)
	}
	d2, _ := DigestJCS(map[string]any{"a": "x", "b": 0.1})
	if d1 != d2 || !ValidDigest(d1) {
		t.Errorf("struct and map digests differ: %s %s", d1, d2)
	}
	if want := DigestBytes([]byte(`{"a":"x","b":0.1}`)); d1 != want {
		t.Errorf("digest %s, want %s", d1, want)
	}
	if _, err := DigestJCS(math.NaN()); err == nil {
		t.Error("NaN: no error")
	}
}
