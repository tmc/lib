package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

// qwen35Dump is one directory of the O1 dump.
type qwen35Dump struct {
	dir  string
	meta struct {
		Layer   int    `json:"layer"`
		Experts []int  `json:"experts"`
		Prompt  string `json:"prompt"`
		Tensors map[string]struct {
			Shape  []int  `json:"shape"`
			DType  string `json:"dtype"`
			SHA256 string `json:"sha256"`
		} `json:"tensors"`
	}
}

func readQwen35Dump(t *testing.T, dir string) *qwen35Dump {
	t.Helper()
	d := &qwen35Dump{dir: dir}
	data, err := os.ReadFile(filepath.Join(dir, "meta.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &d.meta); err != nil {
		t.Fatalf("%s/meta.json: %v", dir, err)
	}
	if len(d.meta.Tensors) == 0 {
		t.Fatalf("%s: dump lists no tensors", dir)
	}
	return d
}

// get reads a tensor of the dump, checking its sha256 and size. Integer
// tensors are returned as float32.
func (d *qwen35Dump) get(t *testing.T, name string) ([]float32, []int) {
	t.Helper()
	m, ok := d.meta.Tensors[name]
	if !ok {
		t.Fatalf("%s: no %s in dump", d.dir, name)
	}
	f, err := os.Open(filepath.Join(d.dir, name+"."+m.DType))
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := f.Close(); err != nil {
			t.Error(err)
		}
	}()
	fi, err := f.Stat()
	if err != nil {
		t.Fatal(err)
	}
	data := make([]byte, fi.Size())
	if _, err := f.ReadAt(data, 0); err != nil {
		t.Fatal(err)
	}
	dropPageCache(f, 0, fi.Size())
	if sum := sha256.Sum256(data); hex.EncodeToString(sum[:]) != m.SHA256 {
		t.Fatalf("%s: sha256 %x, want %s", name, sum, m.SHA256)
	}
	n := 1
	for _, s := range m.Shape {
		n *= s
	}
	if len(data) != 4*n {
		t.Fatalf("%s: %d bytes for shape %v", name, len(data), m.Shape)
	}
	out := make([]float32, n)
	for i := range out {
		u := binary.LittleEndian.Uint32(data[4*i:])
		if m.DType == "i32" {
			out[i] = float32(int32(u))
		} else {
			out[i] = math.Float32frombits(u)
		}
	}
	return out, m.Shape
}

// qwen35Tolerance bounds max|go - hf| / max|hf| for every float tensor.
//
// Both sides compute in float32 from the same float32 weights: BF16 widens
// exactly, and the NVFP4 dequantizations agree to 1 ulp (checked below).
// What differs is accumulation: Go sums dot products in float64, PyTorch in
// float32 in blocked order. For a dot product of length K <= 8192 that
// error is about sqrt(K) * 2^-24 ~ 5e-6 of the operands' scale, and the
// longest chain here (norm, projection, conv, recurrence, norm, projection,
// MoE) compounds a handful of them. 1e-4 is 20x that estimate; the planted
// defects in qwen35_mutants.json move these tensors by 1e-2 or more.
const qwen35Tolerance = 1e-4

type qwen35Err struct {
	name       string
	n          int
	maxErr     float64
	scale, rel float64
}

func compareQwen35(name string, got, want []float32) (qwen35Err, error) {
	e := qwen35Err{name: name, n: len(want)}
	if len(want) == 0 {
		return e, fmt.Errorf("%s: reference is empty", name)
	}
	if len(got) != len(want) {
		return e, fmt.Errorf("%s: go has %d elements, hf %d", name, len(got), len(want))
	}
	for i, w := range want {
		g := got[i]
		if math.IsNaN(float64(g)) || math.IsInf(float64(g), 0) || math.IsNaN(float64(w)) || math.IsInf(float64(w), 0) {
			return e, fmt.Errorf("%s[%d]: go %v hf %v", name, i, g, w)
		}
		e.scale = max(e.scale, math.Abs(float64(w)))
		e.maxErr = max(e.maxErr, math.Abs(float64(g-w)))
	}
	if e.scale == 0 {
		return e, fmt.Errorf("%s: reference is all zero", name)
	}
	e.rel = e.maxErr / e.scale
	if e.rel > qwen35Tolerance {
		return e, fmt.Errorf("%s: max |go-hf| %.3g is %.3g of max |hf| %.3g, tolerance %g", name, e.maxErr, e.rel, e.scale, qwen35Tolerance)
	}
	return e, nil
}

func TestQwen35LayerReference(t *testing.T) {
	ck := qwen35Snapshot(t)
	o1 := os.Getenv("QWEN35_O1")
	if o1 == "" {
		t.Skip("SKIPPED, NOT VERIFIED: QWEN35_O1 is not set")
	}
	top := readQwen35Dump(t, o1)
	idsF, _ := top.get(t, "input_ids")
	if len(idsF) == 0 {
		t.Fatal("dump has no input ids")
	}
	T := len(idsF)
	h := ck.cfg.HiddenSize
	x := make([][]float32, T)
	for i, id := range idsF {
		row, err := ck.rows(qwen35TextPrefix+"embed_tokens.weight", int(id), int(id)+1)
		if err != nil {
			t.Fatal(err)
		}
		if x[i], err = safetensors.DecodeFloat32(row.Dtype, row.Data); err != nil {
			t.Fatal(err)
		}
	}
	emb, _ := top.get(t, "embeddings")
	if !slices.Equal(slices.Concat(x...), emb) {
		t.Fatal("embedding rows differ from the dump's")
	}
	var report []qwen35Err
	check := func(name string, got, want []float32) {
		t.Helper()
		e, err := compareQwen35(name, got, want)
		if err != nil {
			t.Error(err)
		}
		report = append(report, e)
	}
	cos, sin := qwen35Rope(ck.cfg, T)
	for _, x := range []struct {
		name string
		got  [][]float32
	}{{"rope_cos", cos}, {"rope_sin", sin}} {
		want, _ := top.get(t, x.name)
		check(x.name, slices.Concat(x.got...), want)
	}

	for _, idx := range []int{0, 3} {
		d := readQwen35Dump(t, filepath.Join(o1, fmt.Sprintf("layer%d", idx)))
		l, err := loadQwen35Layer(ck, idx)
		if err != nil {
			t.Fatal(err)
		}
		tr := make(qwen35Trace)
		out, err := l.forward(x, tr)
		if err != nil {
			t.Fatal(err)
		}
		if len(out) != T || len(out[0]) != h {
			t.Fatalf("layer %d: output %d x %d", idx, len(out), len(out[0]))
		}
		var compared int
		for _, name := range slices.Sorted(mapKeys(d.meta.Tensors)) {
			if strings.HasPrefix(name, "expert") {
				continue
			}
			want, shape := d.get(t, name)
			if shape[0] != T {
				t.Errorf("layer %d %s: %d rows, want %d", idx, name, shape[0], T)
			}
			key := fmt.Sprintf("layer%d.%s", idx, name)
			switch name {
			case "router_indices":
				checkQwen35Routing(t, key, ck.cfg.NumExpertsPerTok, tr, d, want)
				compared++
				continue
			case "router_weights":
				continue // compared with router_indices, aligned by expert
			case "dn_core_chunk":
				check(key, tr["dn_core_recurrent"], want)
				compared++
				continue
			}
			got, ok := tr[name]
			if !ok {
				t.Errorf("layer %d: Go trace has no %s", idx, name)
				continue
			}
			check(key, got, want)
			compared++
		}
		wantCompared := map[int]int{0: 24, 3: 21}[idx]
		if compared != wantCompared {
			t.Errorf("layer %d: compared %d tensors, want %d", idx, compared, wantCompared)
		}
		checkQwen35Experts(t, l, d)
	}
	var buf strings.Builder
	fmt.Fprintf(&buf, "%-36s %10s %12s %12s %12s\n", "tensor", "elements", "max|hf|", "max|go-hf|", "relative")
	for _, e := range report {
		fmt.Fprintf(&buf, "%-36s %10d %12.4g %12.4g %12.3g\n", e.name, e.n, e.scale, e.maxErr, e.rel)
	}
	t.Logf("tolerance %g\n%s", qwen35Tolerance, buf.String())
	if dir := os.Getenv("QWEN35_EVIDENCE"); dir != "" && !t.Failed() {
		if err := os.WriteFile(filepath.Join(dir, "layer_errors.txt"), []byte(buf.String()), 0o644); err != nil {
			t.Error(err)
		}
	}
}

func mapKeys[V any](m map[string]V) func(func(string) bool) {
	return func(yield func(string) bool) {
		for k := range m {
			if !yield(k) {
				return
			}
		}
	}
}

// checkQwen35Routing requires each token's top-k expert set to equal Hugging
// Face's and compares the renormalised weights expert by expert.
func checkQwen35Routing(t *testing.T, key string, k int, tr qwen35Trace, d *qwen35Dump, want []float32) {
	t.Helper()
	got := tr["router_indices"]
	wantW, _ := d.get(t, "router_weights")
	gotW := tr["router_weights"]
	if len(got) != len(want) || len(gotW) != len(wantW) || len(want) == 0 {
		t.Errorf("%s: go %d indices, hf %d", key, len(got), len(want))
		return
	}
	alignedGo := make([]float32, len(want))
	for row := 0; row < len(want); row += k {
		w := make(map[float32]float32)
		for i := range k {
			w[got[row+i]] = gotW[row+i]
		}
		for i := range k {
			gw, ok := w[want[row+i]]
			if !ok {
				t.Errorf("%s token %d: go experts %v, hf %v", key, row/k, got[row:row+k], want[row:row+k])
				return
			}
			alignedGo[row+i] = gw
		}
	}
	if _, err := compareQwen35(strings.Replace(key, "indices", "weights", 1), alignedGo, wantW); err != nil {
		t.Error(err)
	}
}

// checkQwen35Experts compares every element of the selected experts'
// dequantized weights with the oracle's numpy dequantization, which was
// written from the ModelOpt format, not from the Go reader.
//
// The two round differently: Go computes (E2M1 * E4M3) exactly and rounds
// once when multiplying by weight_scale_2; ModelOpt, and so the oracle,
// rounds E4M3 * weight_scale_2 first and then the product with E2M1, which
// is exact for codes 0.5, 1, 2, 4 and rounds again for 1.5, 3, 6. They can
// therefore differ by 3 * 2^-24 relative, and, where the product is below
// the float32 normal range (some experts have weight_scale_2 near 1e-36),
// by up to 4 * 2^-149 absolute. The bound below is the sum of the two.
func checkQwen35Experts(t *testing.T, l *qwen35Layer, d *qwen35Dump) {
	t.Helper()
	if len(d.meta.Experts) < l.cfg.NumExpertsPerTok {
		t.Fatalf("layer %d: dump has %d experts", l.idx, len(d.meta.Experts))
	}
	var elements, differ, nonzero int
	for _, e := range d.meta.Experts {
		x, err := l.expert(e)
		if err != nil {
			t.Fatal(err)
		}
		for _, p := range []struct {
			name string
			m    *qwen35Matrix
		}{{"gate_proj", x.gate}, {"up_proj", x.up}, {"down_proj", x.down}} {
			want, shape := d.get(t, fmt.Sprintf("expert%d.%s", e, p.name))
			if shape[0] != p.m.n || shape[1] != p.m.k {
				t.Fatalf("layer %d expert %d %s: shape %v, go %d x %d", l.idx, e, p.name, shape, p.m.n, p.m.k)
			}
			var bad, nz int
			for i, w := range want {
				g := p.m.w[i]
				if w != 0 {
					nz++
				}
				if g != w {
					differ++
					if math.Abs(float64(g-w)) > 0x1p-22*math.Abs(float64(w))+4*0x1p-149 {
						bad++
					}
				}
			}
			if nz == 0 {
				t.Errorf("layer %d expert %d %s: oracle dequant is all zero", l.idx, e, p.name)
			}
			nonzero += nz
			elements += len(want)
			if bad > 0 {
				t.Errorf("layer %d expert %d %s dequant: %d of %d elements differ from the oracle beyond the rounding bound", l.idx, e, p.name, bad, len(want))
			}
		}
	}
	t.Logf("layer %d: %d experts, %d dequantized elements checked (%d nonzero), %d differ within the rounding bound", l.idx, len(d.meta.Experts), elements, nonzero, differ)
}
