package receipt

import (
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// TestApplyOpsVectors checks the normative ops against vectors computed by
// PyTorch with nsalib's expressions (testdata/parity/ops.json, written by
// testdata/parity/nsa/ops_vectors.py).
func TestApplyOpsVectors(t *testing.T) {
	data, err := os.ReadFile("testdata/parity/ops.json")
	if err != nil {
		t.Fatal(err)
	}
	var vecs []struct {
		Seed  int     `json:"seed"`
		DType DType   `json:"dtype"`
		Shape []int64 `json:"shape"`
		Op    Op      `json:"op"`
		In    string  `json:"in"`
		Want  string  `json:"want"`
	}
	if err := json.Unmarshal(data, &vecs); err != nil {
		t.Fatal(err)
	}
	if len(vecs) == 0 {
		t.Fatal("no vectors")
	}
	for i, v := range vecs {
		in, _ := hex.DecodeString(v.In)
		want, _ := hex.DecodeString(v.Want)
		got, err := ApplyOps([]Op{v.Op}, map[string]Tensor{"v": {Name: "v", DType: v.DType, Shape: v.Shape, Data: in}})
		if err != nil {
			t.Fatalf("vector %d: %v", i, err)
		}
		if g := got["v"].Data; string(g) != string(want) {
			t.Errorf("vector %d (seed %d, %s k=%v shape %v): bytes differ\ngot  %x\nwant %x", i, v.Seed, v.Op.Op, v.Op.K, v.Shape, g, want)
		}
	}
}

// writeBlob stores data in the bundle and returns its digest.
func writeBlob(t *testing.T, b *Bundle, data []byte) string {
	t.Helper()
	d := DigestBytes(data)
	p, err := b.Path(d)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return d
}

func intp(x int) *int     { return &x }
func i64p(x int64) *int64 { return &x }
func shiftOp() Op {
	return Op{Op: OpChannelShift, Tensor: "v", Axis: intp(-1), Index: i64p(5), K: 100, Stat: StatLowerMedianChannelAbsMax, Compute: DTypeF32}
}

// nsaInputsCase builds the s0/nominal and s0/vout_shift_100 cases of the
// NSA receipt in bundle b from the given tensors.
func nsaInputs(t *testing.T, b *Bundle, shape []int64, nominal, shifted map[string][]byte) *Inputs {
	t.Helper()
	rec := func(name string, data []byte) TensorRecord {
		return TensorRecord{Name: name, DType: DTypeBF16, Shape: shape, SHA256: writeBlob(t, b, data)}
	}
	dims := map[string]int64{"B": shape[0], "H": shape[1], "S": shape[2], "D": shape[3]}
	decl := func(n string) TensorDecl {
		return TensorDecl{Name: n, DType: DTypeBF16, Dims: []string{"B", "H", "S", "D"}}
	}
	return &Inputs{
		Tensors: []TensorDecl{decl("q"), decl("k"), decl("v")},
		Outputs: []TensorDecl{decl("o")},
		Cases: []Case{
			{ID: "s0/nominal", Role: RoleNominal, Dims: dims,
				Values: []TensorRecord{rec("q", nominal["q"]), rec("k", nominal["k"]), rec("v", nominal["v"])}},
			{ID: "s0/vout_shift_100", Role: RoleAdversarial, Dims: dims, DerivedFrom: "s0/nominal",
				Values:     []TensorRecord{rec("q", shifted["q"]), rec("k", shifted["k"]), rec("v", shifted["v"])},
				Transform:  &Transform{Ops: []Op{shiftOp()}},
				Invariants: []Invariant{{Kind: InvariantBitwiseEqualToCase, Case: "s0/nominal", Tensors: []string{"q", "k"}}}},
		},
	}
}

func disagreements(res []FieldResult) []string {
	var out []string
	for _, r := range res {
		if !r.Agree {
			out = append(out, r.Field)
		}
	}
	return out
}

// TestCheckInputsMutants plants M4 (vout_shift_100 carrying the nominal V)
// and M5 (Q changed in a V case) on a small synthetic case and checks that
// step 3b names the field.
func TestCheckInputsMutants(t *testing.T) {
	shape := []int64{1, 2, 3, 8}
	n := int64(48)
	vals := func(seed float64) []byte {
		x := make([]float64, n)
		for i := range x {
			x[i] = float64(i%7) - 3 + seed*float64(i)/64
		}
		b, _ := EncodeF64(DTypeBF16, x)
		return b
	}
	q, k, v := vals(0.5), vals(1.25), vals(2)
	shifted, err := ApplyOps([]Op{shiftOp()}, map[string]Tensor{"v": {Name: "v", DType: DTypeBF16, Shape: shape, Data: v}})
	if err != nil {
		t.Fatal(err)
	}
	v2 := shifted["v"].Data
	q2 := append([]byte(nil), q...)
	q2[3] ^= 0x01
	tests := []struct {
		name    string
		shifted map[string][]byte
		want    []string
	}{
		{"honest", map[string][]byte{"q": q, "k": k, "v": v2}, nil},
		{"M4-nominal-v", map[string][]byte{"q": q, "k": k, "v": v}, []string{"inputs.s0/vout_shift_100.v"}},
		{"M5-q-changed", map[string][]byte{"q": q2, "k": k, "v": v2}, []string{"inputs.s0/vout_shift_100.q", "inputs.s0/vout_shift_100.invariants[0]"}},
	}
	for _, tt := range tests {
		b := &Bundle{Dir: t.TempDir()}
		in := nsaInputs(t, b, shape, map[string][]byte{"q": q, "k": k, "v": v}, tt.shifted)
		res, err := CheckInputs(in, b, []string{"s0/nominal", "s0/vout_shift_100"})
		if err != nil {
			t.Fatal(err)
		}
		if got := disagreements(res); fmt.Sprint(got) != fmt.Sprint(tt.want) {
			t.Errorf("%s: disagreements %v, want %v", tt.name, got, tt.want)
		}
	}
	// A missing base blob is an error naming its digest.
	b := &Bundle{Dir: t.TempDir()}
	in := nsaInputs(t, b, shape, map[string][]byte{"q": q, "k": k, "v": v}, map[string][]byte{"q": q, "k": k, "v": v2})
	p, _ := b.Path(in.Cases[0].Values[2].SHA256)
	os.Remove(p)
	_, err = CheckInputs(in, b, []string{"s0/vout_shift_100"})
	var mb *MissingBlobError
	if !errors.As(err, &mb) || mb.Digest != in.Cases[0].Values[2].SHA256 {
		t.Errorf("missing blob: err = %v, want MissingBlobError naming %s", err, in.Cases[0].Values[2].SHA256)
	}
}

// TestNSAInputsBitForBit rebuilds s0/vout_shift_100 and s0/large_qkv from
// s0/nominal and compares with nsalib.case_inputs' bytes. Set
// RECEIPT_NSA_INPUTS_DIR to the directory ops_vectors.py wrote.
func TestNSAInputsBitForBit(t *testing.T) {
	dir := os.Getenv("RECEIPT_NSA_INPUTS_DIR")
	if dir == "" {
		t.Skip("RECEIPT_NSA_INPUTS_DIR not set")
	}
	shape := []int64{1, 16, 2048, 64}
	load := func(c, n string) Tensor {
		data, err := os.ReadFile(filepath.Join(dir, fmt.Sprintf("s0_%s_%s.bf16", c, n)))
		if err != nil {
			t.Fatal(err)
		}
		return Tensor{Name: n, DType: DTypeBF16, Shape: shape, Data: data}
	}
	nominal := map[string]Tensor{"q": load("nominal", "q"), "k": load("nominal", "k"), "v": load("nominal", "v")}
	scale := func(n string) Op { return Op{Op: OpScale, Tensor: n, K: 8, Compute: DTypeF32} }
	for _, tt := range []struct {
		c   string
		ops []Op
	}{
		{"vout_shift_100", []Op{shiftOp()}},
		{"large_qkv", []Op{scale("q"), scale("k"), scale("v")}},
	} {
		got, err := ApplyOps(tt.ops, nominal)
		if err != nil {
			t.Fatal(err)
		}
		for _, n := range []string{"q", "k", "v"} {
			want := load(tt.c, n)
			if DigestBytes(got[n].Data) != DigestBytes(want.Data) {
				t.Errorf("s0/%s %s: recomputed bytes differ from nsalib.case_inputs", tt.c, n)
			}
		}
	}
}

func removeFile(p string) error { return os.Remove(p) }
