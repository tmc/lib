// SPDX-License-Identifier: Apache-2.0

package ckpt

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	nnquant "github.com/tmc/lib/nvidia/x/nn/quant"
)

func f32bytes(v float32) []byte {
	return binary.LittleEndian.AppendUint32(nil, math.Float32bits(v))
}

// linearFile writes a safetensors file holding one NVFP4 linear under
// prefix, with edit applied to its tensors first.
func linearFile(t *testing.T, prefix string, q *nnquant.NVFP4Weight, edit func(map[string]*safetensors.Tensor)) *safetensors.File {
	t.Helper()
	ts := map[string]*safetensors.Tensor{
		"weight":         {Dtype: safetensors.U8, Shape: []int{q.Rows, q.Cols / 2}, Data: q.Packed},
		"weight_scale":   {Dtype: safetensors.F8E4M3, Shape: []int{q.Rows, q.Cols / 16}, Data: q.Scales},
		"weight_scale_2": {Dtype: safetensors.F32, Shape: []int{}, Data: f32bytes(q.TensorScale)},
		"input_scale":    {Dtype: safetensors.F32, Shape: []int{}, Data: f32bytes(0.25)},
	}
	if edit != nil {
		edit(ts)
	}
	var list []safetensors.Tensor
	for suffix, x := range ts {
		x.Name = prefix + "." + suffix
		list = append(list, *x)
	}
	var buf bytes.Buffer
	if err := safetensors.Write(&buf, list, nil); err != nil {
		t.Fatal(err)
	}
	f, err := safetensors.NewFile(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		t.Fatal(err)
	}
	return f
}

func TestReadNVFP4LinearRoundTrip(t *testing.T) {
	const rows, cols = 8, 128
	r := rand.New(rand.NewPCG(1, 2))
	w := make([]float32, rows*cols)
	for i := range w {
		w[i] = float32(r.NormFloat64())
	}
	q, err := nnquant.PackNVFP4Weight(w, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	lin, err := ReadNVFP4Linear(linearFile(t, "m.up_proj", q, nil), "m.up_proj")
	if err != nil {
		t.Fatal(err)
	}
	if lin.InputScale != 0.25 || lin.Weight.TensorScale != q.TensorScale || lin.Weight.Rows != rows || lin.Weight.Cols != cols {
		t.Fatalf("read %+v, input scale %v", lin.Weight, lin.InputScale)
	}
	got, err := lin.Weight.Dequantize()
	if err != nil {
		t.Fatal(err)
	}
	want, err := q.Dequantize()
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("element %d = %v, want %v", i, got[i], want[i])
		}
	}
}

// TestNVFP4NibbleOrder pins the ModelOpt packing on hand-written bytes:
// element 2i is the low nibble of byte i (ModelOpt nvfp4_tensor.py,
// packed = (q[..., 1::2] << 4) | q[..., 0::2]).
func TestNVFP4NibbleOrder(t *testing.T) {
	q := &nnquant.NVFP4Weight{Rows: 1, Cols: 64, Packed: make([]byte, 32), Scales: make([]uint8, 4), TensorScale: 2}
	q.Packed[0] = 0x2B // low 0xB = -1.5, high 0x2 = 1
	q.Packed[1] = 0x71 // low 0x1 = 0.5, high 0x7 = 6
	q.Scales[0] = 0x38 // E4M3 1.0
	lin, err := ReadNVFP4Linear(linearFile(t, "p", q, nil), "p")
	if err != nil {
		t.Fatal(err)
	}
	got, err := lin.Weight.Dequantize()
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{-3, 2, 1, 12}
	for i, w := range want {
		if got[i] != w {
			t.Fatalf("elements 0..3 = %v, want %v (low nibble first)", got[:4], want)
		}
	}
}

func TestReadNVFP4LinearErrors(t *testing.T) {
	q := &nnquant.NVFP4Weight{Rows: 2, Cols: 64, Packed: make([]byte, 64), Scales: make([]uint8, 8), TensorScale: 1}
	tests := []struct {
		name string
		edit func(map[string]*safetensors.Tensor)
		want string
	}{
		{"weight dtype", func(m map[string]*safetensors.Tensor) { m["weight"].Dtype = safetensors.I8 }, "want U8"},
		{"K not 64", func(m map[string]*safetensors.Tensor) {
			m["weight"].Shape = []int{4, 16}
			m["weight_scale"].Shape = []int{4, 2}
		}, "multiple of 64"},
		{"scale shape", func(m map[string]*safetensors.Tensor) { m["weight_scale"].Shape = []int{1, 8} }, "want F8_E4M3 [2 4]"},
		{"scale dtype", func(m map[string]*safetensors.Tensor) { m["weight_scale"].Dtype = safetensors.U8 }, "want F8_E4M3"},
		{"scale NaN", func(m map[string]*safetensors.Tensor) { m["weight_scale"].Data = []byte{0, 0, 0, 0, 0, 0x7f, 0, 0} }, "weight_scale[1, 1] is NaN"},
		{"scale negative", func(m map[string]*safetensors.Tensor) { m["weight_scale"].Data = []byte{0xb8, 0, 0, 0, 0, 0, 0, 0} }, "is negative"},
		{"scale_2 shape", func(m map[string]*safetensors.Tensor) { m["weight_scale_2"].Shape = []int{1} }, "want an F32 scalar"},
		{"scale_2 zero", func(m map[string]*safetensors.Tensor) { m["weight_scale_2"].Data = f32bytes(0) }, "want positive and finite"},
		{"input_scale inf", func(m map[string]*safetensors.Tensor) { m["input_scale"].Data = f32bytes(float32(math.Inf(1))) }, "want positive and finite"},
		{"missing input_scale", func(m map[string]*safetensors.Tensor) { delete(m, "input_scale") }, "no tensor"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := ReadNVFP4Linear(linearFile(t, "x", q, tt.edit), "x")
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestParseQuantConfig(t *testing.T) {
	const good = `{"producer": {"name": "modelopt", "version": "0.1"},
		"quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8", "group_size": 16,
		"exclude_modules": ["lm_head", "model.layers.0.linear_attn*", "mtp.layers.0*", "mtp*"]}}`
	c, err := ParseQuantConfig([]byte(good))
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		module string
		want   []string
	}{
		{"lm_head", []string{"lm_head"}},
		{"lm_head2", nil},
		{"model.layers.0.linear_attn.in_proj_qkv", []string{"model.layers.0.linear_attn*"}},
		{"model.layers.0.mlp.experts.0.up_proj", nil},
		{"model.layers.10.linear_attn.out_proj", nil},
		{"mtp.layers.0.mlp.experts.3.up_proj", []string{"mtp.layers.0*", "mtp*"}},
	} {
		if got := c.ExcludedBy(tt.module); !slices.Equal(got, tt.want) {
			t.Errorf("ExcludedBy(%q) = %q, want %q", tt.module, got, tt.want)
		}
	}
	for _, bad := range []struct{ name, data, want string }{
		{"unknown field", strings.Replace(good, `"group_size"`, `"block": 1, "group_size"`, 1), "unknown field"},
		{"producer", strings.Replace(good, `"modelopt"`, `"other"`, 1), "producer"},
		{"pattern", strings.Replace(good, `"mtp*"`, `"mtp["`, 1), "exclude pattern"},
		{"trailing", good + "{}", "trailing"},
	} {
		if _, err := ParseQuantConfig([]byte(bad.data)); err == nil || !strings.Contains(err.Error(), bad.want) {
			t.Errorf("%s: err = %v, want %q", bad.name, err, bad.want)
		}
	}
}
