// SPDX-License-Identifier: Apache-2.0

package cudaquant

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"testing"
)

// The conformance vectors in testdata/conformance are described in its
// README.md. conformanceFiles is their source: TestConformanceVectorsCurrent
// checks that the files are exactly what it encodes, and
// CUDAQUANT_CONFORMANCE_OUT=dir writes them to dir.

type vectorFile struct {
	Format  string       `json:"format"`
	Version int          `json:"version"`
	Op      string       `json:"op"`
	Cases   []vectorCase `json:"cases"`
}

type vectorCase struct {
	Name       string `json:"name"`
	Provenance string `json:"provenance"` // hand or implementation

	Amax   string `json:"amax,omitempty"`    // ue8m0_scale
	FP8Max string `json:"fp8_max,omitempty"` // ue8m0_scale

	Rows      int      `json:"rows,omitempty"`       // fp8_e4m3_ue8m0_block
	Cols      int      `json:"cols,omitempty"`       // fp8_e4m3_ue8m0_block
	BlockSize int      `json:"block_size,omitempty"` // fp8_e4m3_ue8m0_block
	X         []string `json:"x,omitempty"`          // fp8_e4m3_ue8m0_block

	N    int    `json:"n,omitempty"`    // q4_0_decode, q8_0_decode
	Data string `json:"data,omitempty"` // q4_0_decode, q8_0_decode

	Want vectorWant `json:"want"`
}

type vectorWant struct {
	Error     string   `json:"error,omitempty"`
	Exponent  *int     `json:"exponent,omitempty"`
	Q         string   `json:"q,omitempty"`
	Exponents []int    `json:"exponents,omitempty"`
	Values    []string `json:"values,omitempty"`
}

type vectorManifest struct {
	Format  string          `json:"format"`
	Version int             `json:"version"`
	Files   []manifestEntry `json:"files"`
}

type manifestEntry struct {
	Name   string `json:"name"`
	Op     string `json:"op"`
	Cases  int    `json:"cases"`
	SHA256 string `json:"sha256"`
}

const vectorFormat = "cudaquant-conformance"

func bitsOf(f float32) string { return fmt.Sprintf("0x%08x", math.Float32bits(f)) }

func parseBits(s string) (float32, error) {
	u, err := strconv.ParseUint(s, 0, 32)
	if err != nil {
		return 0, fmt.Errorf("float32 bits %q: %w", s, err)
	}
	return math.Float32frombits(uint32(u)), nil
}

func bitsAll(fs []float32) []string {
	out := make([]string, len(fs))
	for i, f := range fs {
		out[i] = bitsOf(f)
	}
	return out
}

func errorClass(err error) string {
	switch {
	case errors.Is(err, ErrPartialBlock):
		return "partial_block"
	case errors.Is(err, ErrNonFinite):
		return "non_finite"
	}
	return "invalid"
}

// runVector runs op on c's inputs and returns what the implementation
// produces, in the vector's encoding.
func runVector(op string, c vectorCase) (vectorWant, error) {
	switch op {
	case "ue8m0_scale":
		amax, err := parseBits(c.Amax)
		if err != nil {
			return vectorWant{}, err
		}
		fp8Max, err := parseBits(c.FP8Max)
		if err != nil {
			return vectorWant{}, err
		}
		e := int(QuantizeScaleUE8M0(amax, fp8Max))
		return vectorWant{Exponent: &e}, nil
	case "fp8_e4m3_ue8m0_block":
		x := make([]float32, len(c.X))
		for i, s := range c.X {
			v, err := parseBits(s)
			if err != nil {
				return vectorWant{}, err
			}
			x[i] = v
		}
		q, packed, err := QuantizeBlockFP8UE8M0CPU(x, c.Rows, c.Cols, c.BlockSize)
		if err != nil {
			return vectorWant{Error: errorClass(err)}, nil
		}
		exps, err := UnpackUE8M0(packed, c.Rows*c.Cols/c.BlockSize)
		if err != nil {
			return vectorWant{}, err
		}
		w := vectorWant{Q: hex.EncodeToString(q)}
		for _, e := range exps {
			w.Exponents = append(w.Exponents, int(e))
		}
		return w, nil
	case "q4_0_decode", "q8_0_decode":
		data, err := hex.DecodeString(c.Data)
		if err != nil {
			return vectorWant{}, err
		}
		decode := DequantizeQ8_0
		if op == "q4_0_decode" {
			decode = DequantizeQ4_0
		}
		vs, err := decode(data, c.N)
		if err != nil {
			return vectorWant{Error: errorClass(err)}, nil
		}
		return vectorWant{Values: bitsAll(vs)}, nil
	}
	return vectorWant{}, fmt.Errorf("unknown op %q", op)
}

func exponent(e int) vectorWant { return vectorWant{Exponent: &e} }

func scaleCase(name string, amax, fp8Max float32, want int) vectorCase {
	return vectorCase{Name: name, Provenance: "hand", Amax: bitsOf(amax), FP8Max: bitsOf(fp8Max), Want: exponent(want)}
}

func blockCase(name, provenance string, rows, cols, block int, x []float32, want vectorWant) vectorCase {
	return vectorCase{Name: name, Provenance: provenance, Rows: rows, Cols: cols, BlockSize: block, X: bitsAll(x), Want: want}
}

// row returns n zeros with the given values set.
func row(n int, set map[int]float32) []float32 {
	x := make([]float32, n)
	for i, v := range set {
		x[i] = v
	}
	return x
}

// qWant encodes FP8 codes, zero except those set.
func qWant(n int, set map[int]byte, exps ...int) vectorWant {
	q := make([]byte, n)
	for i, v := range set {
		q[i] = v
	}
	return vectorWant{Q: hex.EncodeToString(q), Exponents: exps}
}

func q8Block(scale uint16, qs ...int8) []byte {
	b := make([]byte, 34)
	binary.LittleEndian.PutUint16(b, scale)
	for i, q := range qs {
		b[2+i] = byte(q)
	}
	return b
}

func q4Block(scale uint16, packed ...byte) []byte {
	b := make([]byte, 18)
	binary.LittleEndian.PutUint16(b, scale)
	copy(b[2:], packed)
	return b
}

func values(n int, set map[int]float32) vectorWant {
	return vectorWant{Values: bitsAll(row(n, set))}
}

func conformanceFiles() []vectorFile {
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	above448 := math.Nextafter32(448, 1000)
	below448 := math.Nextafter32(448, 0)

	// A mixed block whose codes come from the implementation; its scale is
	// hand-derived (amax 5 -> ceil(log2(5/448)) = -6 -> exponent 121).
	mixed := make([]float32, 32)
	for i := range mixed {
		mixed[i] = float32(i-16) * 0.3125 * float32(1+i%3) / 3
	}
	mixed[7] = 5
	mixedWant, err := runVector("fp8_e4m3_ue8m0_block", blockCase("", "", 1, 32, 32, mixed, vectorWant{}))
	if err != nil {
		panic(err)
	}
	if mixedWant.Exponents[0] != 121 {
		panic(fmt.Sprintf("mixed block exponent %d, hand value 121", mixedWant.Exponents[0]))
	}

	q8 := func(name string, n int, data []byte, want vectorWant) vectorCase {
		return vectorCase{Name: name, Provenance: "hand", N: n, Data: hex.EncodeToString(data), Want: want}
	}
	return []vectorFile{
		{Op: "ue8m0_scale", Cases: []vectorCase{
			scaleCase("max magnitude equals fp8 max", 448, 448, 127),
			scaleCase("negative max magnitude", -448, 448, 127),
			scaleCase("next float above fp8 max", above448, 448, 128),
			scaleCase("next float below fp8 max", below448, 448, 127),
			scaleCase("one", 1, 448, 119),
			scaleCase("all-zero block", 0, 448, 0),
			scaleCase("negative zero", float32(math.Copysign(0, -1)), 448, 0),
			scaleCase("subnormal amax", math.Float32frombits(1), 448, 0),
			scaleCase("quotient 2^-127", float32(math.Ldexp(448, -127)), 448, 0),
			scaleCase("quotient above 2^-127", float32(math.Ldexp(449, -127)), 448, 1),
			scaleCase("quotient 2^-126", float32(math.Ldexp(448, -126)), 448, 1),
			scaleCase("NaN amax", nan, 448, 255),
			scaleCase("+Inf amax clamps to 254", inf, 448, 254),
			scaleCase("-Inf amax clamps to 254", -inf, 448, 254),
			scaleCase("float32 max", math.MaxFloat32, 448, 247),
			scaleCase("exponent 255 clamps to 254", math.MaxFloat32, 1, 254),
			scaleCase("zero fp8 max means 448", 448, 0, 127),
			scaleCase("NaN fp8 max means 448", 448, nan, 127),
			scaleCase("e5m2 max", 57344, 57344, 127),
		}},
		{Op: "fp8_e4m3_ue8m0_block", Cases: []vectorCase{
			blockCase("all-zero block", "hand", 1, 32, 32, row(32, nil), qWant(32, nil, 0)),
			blockCase("signed zeros keep their signs", "hand", 1, 32, 32,
				row(32, map[int]float32{3: float32(math.Copysign(0, -1)), 30: float32(math.Copysign(0, -1))}),
				qWant(32, map[int]byte{3: 0x80, 30: 0x80}, 0)),
			blockCase("subnormal block scale", "hand", 1, 32, 32, row(32, map[int]float32{0: 0x1p-130, 1: -0x1p-136}),
				qWant(32, map[int]byte{0: 0x20, 1: 0x81}, 0)),
			blockCase("max-magnitude block", "hand", 1, 32, 32, row(32, map[int]float32{0: 448, 1: -448}),
				qWant(32, map[int]byte{0: 0x7e, 1: 0xfe}, 127)),
			blockCase("max in the final element", "hand", 1, 32, 32, row(32, map[int]float32{31: 448}),
				qWant(32, map[int]byte{31: 0x7e}, 127)),
			blockCase("power-of-two amax", "hand", 1, 32, 32, row(32, map[int]float32{0: 1, 1: 0.5, 2: -0.25}),
				qWant(32, map[int]byte{0: 0x78, 1: 0x70, 2: 0xe8}, 119)),
			blockCase("final block of the final row", "hand", 2, 64, 32,
				row(128, map[int]float32{0: 1, 127: 3}),
				qWant(128, map[int]byte{0: 0x78, 127: 0x7c}, 119, 0, 0, 120)),
			blockCase("mixed values", "implementation", 1, 32, 32, mixed, mixedWant),
			blockCase("partial final block", "hand", 1, 48, 32, row(48, nil), vectorWant{Error: "partial_block"}),
			blockCase("NaN input", "hand", 1, 32, 32, row(32, map[int]float32{5: nan}), vectorWant{Error: "non_finite"}),
			blockCase("+Inf input", "hand", 1, 32, 32, row(32, map[int]float32{31: inf}), vectorWant{Error: "non_finite"}),
		}},
		{Op: "q8_0_decode", Cases: []vectorCase{
			q8("unit scale extremes", 32, q8Block(0x3c00, -128, 127, 1, -1),
				values(32, map[int]float32{0: -128, 1: 127, 2: 1, 3: -1})),
			q8("largest finite fp16 scale", 32, q8Block(0x7bff, 127), values(32, map[int]float32{0: 65504 * 127})),
			q8("smallest subnormal fp16 scale", 32, q8Block(0x0001, 1), values(32, map[int]float32{0: 0x1p-24})),
			q8("zero scale keeps the sign of q", 32, q8Block(0x0000, -5, 5),
				values(32, map[int]float32{0: float32(math.Copysign(0, -1))})),
			q8("two blocks", 64, append(q8Block(0x3c00, 1), q8Block(0x4000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3)...),
				values(64, map[int]float32{0: 1, 63: -6})),
			q8("+Inf scale", 32, q8Block(0x7c00, 1), vectorWant{Error: "non_finite"}),
			q8("NaN scale", 32, q8Block(0x7e00, 1), vectorWant{Error: "non_finite"}),
			q8("partial final block", 48, append(q8Block(0x3c00), make([]byte, 18)...), vectorWant{Error: "partial_block"}),
			q8("trailing byte", 32, append(q8Block(0x3c00), 0), vectorWant{Error: "invalid"}),
		}},
		{Op: "q4_0_decode", Cases: []vectorCase{
			q8("nibble extremes", 32, q4Block(0x3c00, 0xf0, 0x0f, 0x88),
				values(32, map[int]float32{0: -8, 16: 7, 1: 7, 17: -8, 2: 0, 18: 0, 3: -8, 19: -8, 4: -8, 20: -8, 5: -8, 21: -8,
					6: -8, 22: -8, 7: -8, 23: -8, 8: -8, 24: -8, 9: -8, 25: -8, 10: -8, 26: -8, 11: -8, 27: -8, 12: -8, 28: -8,
					13: -8, 29: -8, 14: -8, 30: -8, 15: -8, 31: -8})),
			q8("+Inf scale", 32, q4Block(0x7c00), vectorWant{Error: "non_finite"}),
			q8("partial final block", 16, q4Block(0x3c00)[:10], vectorWant{Error: "partial_block"}),
		}},
	}
}

// encodeVectors returns the vector files and manifest, by file name.
func encodeVectors(t *testing.T) map[string][]byte {
	t.Helper()
	out := map[string][]byte{}
	m := vectorManifest{Format: vectorFormat, Version: 1}
	for _, f := range conformanceFiles() {
		f.Format, f.Version = vectorFormat, 1
		for _, c := range f.Cases {
			got, err := runVector(f.Op, c)
			if err != nil {
				t.Fatalf("%s/%s: %v", f.Op, c.Name, err)
			}
			if !reflect.DeepEqual(got, c.Want) {
				t.Errorf("%s/%s: implementation gives %s, %s value %s", f.Op, c.Name, jsonText(got), c.Provenance, jsonText(c.Want))
			}
		}
		data, err := json.MarshalIndent(f, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		data = append(data, '\n')
		name := f.Op + ".json"
		out[name] = data
		m.Files = append(m.Files, manifestEntry{Name: name, Op: f.Op, Cases: len(f.Cases), SHA256: fmt.Sprintf("%x", sha256.Sum256(data))})
	}
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	out["manifest.json"] = append(data, '\n')
	return out
}

const vectorDir = "testdata/conformance"

// TestConformanceVectors reads the vectors through the manifest, as
// another implementation would, checks every digest, and runs every case.
func TestConformanceVectors(t *testing.T) {
	data, err := os.ReadFile(filepath.Join(vectorDir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	var m vectorManifest
	if err := strictJSON(data, &m); err != nil {
		t.Fatalf("manifest: %v", err)
	}
	if m.Format != vectorFormat || m.Version != 1 {
		t.Fatalf("manifest format %q version %d", m.Format, m.Version)
	}
	listed := []string{"README.md", "manifest.json"}
	ran := 0
	for _, e := range m.Files {
		listed = append(listed, e.Name)
		data, err := os.ReadFile(filepath.Join(vectorDir, e.Name))
		if err != nil {
			t.Fatal(err)
		}
		if got := fmt.Sprintf("%x", sha256.Sum256(data)); got != e.SHA256 {
			t.Errorf("%s: sha256 %s, manifest says %s", e.Name, got, e.SHA256)
		}
		var f vectorFile
		if err := strictJSON(data, &f); err != nil {
			t.Fatalf("%s: %v", e.Name, err)
		}
		if f.Format != vectorFormat || f.Version != 1 || f.Op != e.Op || len(f.Cases) != e.Cases {
			t.Fatalf("%s: header %q v%d op %q with %d cases disagrees with the manifest", e.Name, f.Format, f.Version, f.Op, len(f.Cases))
		}
		for _, c := range f.Cases {
			got, err := runVector(f.Op, c)
			if err != nil {
				t.Errorf("%s/%s: %v", f.Op, c.Name, err)
				continue
			}
			if !reflect.DeepEqual(got, c.Want) {
				t.Errorf("%s/%s:\n got %s\nwant %s", f.Op, c.Name, jsonText(got), jsonText(c.Want))
			}
			ran++
		}
	}
	ents, err := os.ReadDir(vectorDir)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range ents {
		if !slices.Contains(listed, d.Name()) {
			t.Errorf("%s is not in the manifest", d.Name())
		}
	}
	if ran == 0 {
		t.Fatal("no cases ran")
	}
}

// TestConformanceVectorsCurrent checks that the files in testdata are
// what conformanceFiles encodes, and that every hand value matches the
// implementation. CUDAQUANT_CONFORMANCE_OUT=dir writes the files to dir.
func TestConformanceVectorsCurrent(t *testing.T) {
	files := encodeVectors(t)
	if dir := os.Getenv("CUDAQUANT_CONFORMANCE_OUT"); dir != "" {
		for name, data := range files {
			if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	for name, want := range files {
		got, err := os.ReadFile(filepath.Join(vectorDir, name))
		if err != nil {
			t.Error(err)
			continue
		}
		if !bytes.Equal(got, want) {
			t.Errorf("%s differs from conformanceFiles; regenerate with CUDAQUANT_CONFORMANCE_OUT", name)
		}
	}
}

func strictJSON(data []byte, v any) error {
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	return d.Decode(v)
}

func jsonText(v any) string {
	data, err := json.Marshal(v)
	if err != nil {
		return err.Error()
	}
	return string(data)
}
