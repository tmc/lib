package lower

import (
	"bytes"
	"math"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestQwenFullAttentionCacheAndGate(t *testing.T) {
	const h, kv, d, hidden = 4, 2, 64, 64
	f, err := os.Open("testdata/facts/Qwen3-0.6B.json")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	m, err := modelfacts.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	m.Hidden, m.KVCache, m.Layers = hidden, "e4m3", m.Layers[:1]
	layer := &m.Layers[0]
	layer.Heads, layer.KVHeads, layer.HeadDim = h, kv, d
	layer.RoPE = &modelfacts.RoPE{Theta: 100, RotaryDim: 4}
	layer.Attention.PackedQGate, layer.Attention.OutputGate = true, true
	layer.Attention.Scale = 1
	layer.QKNorm.K.Offset = 1
	one, err := LowerQwenFullAttention(m, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	two, err := LowerQwenFullAttention(m, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	for i, l := range two.KVLaunches {
		mod, err := tileir.ParseString(l.Module.String())
		if err != nil {
			t.Fatal(err)
		}
		x, w, out := make([]uint16, 2*hidden), make([]uint16, kv*d*hidden), make([]float32, 2*kv*d)
		x[0], x[hidden] = cuda.BF16bits(2), cuda.BF16bits(4)
		for row := range kv * d {
			w[row*hidden] = cuda.BF16bits(float32((row+i)%7 - 3))
		}
		args := map[string]any{"A": x, "B": w, "C": out}
		if err := EvalBuffers(mod, l.Grid, args); err != nil {
			t.Fatal(err)
		}
		for row := range 2 {
			for j := range kv * d {
				if got, want := out[row*kv*d+j], float32((2+2*row)*((j+i)%7-3)); got != want {
					t.Fatalf("projection %d row %d col %d: got %g want %g", i, row, j, got, want)
				}
			}
		}
	}
	newCache := func() *QwenAttentionCache {
		return &QwenAttentionCache{Key: make([]byte, 3*kv*d), Value: make([]byte, 3*kv*d), KeyScale: 2, ValueScale: 0.5}
	}
	in := QwenAttentionInputs{
		Query: make([]float32, 2*h*d), Gate: make([]float32, 2*h*d),
		Key: make([]float32, 2*kv*d), Value: make([]float32, 2*kv*d),
		KeyGain: make([]uint16, d), OutWeight: make([]uint16, hidden*h*d),
	}
	for j := range 2 * kv {
		in.Key[j*d] = 1
		in.Value[j*d] = float32(j + 1)
	}
	for time := range 2 {
		for head := range h {
			in.Query[(time*h+head)*d] = float32(head+1) / 4
			in.Gate[(time*h+head)*d] = float32(head - 2)
		}
	}
	for head := range h {
		in.OutWeight[head*h*d+head*d] = cuda.BF16bits(1)
	}
	cache := newCache()
	out, err := two.Finish(cache, in)
	if err != nil {
		t.Fatal(err)
	}
	if cache.Length != 2 || cache.Key[2*kv*d] != 0 || cache.Value[2*kv*d] != 0 {
		t.Fatalf("cache write extent incorrect: length %d", cache.Length)
	}
	for time := range 2 {
		angle := float64(time)
		amplitude := 1 / math.Sqrt(1.0/d+layer.QKNorm.K.Eps)
		wantK0 := cuda.E4M3bits(float32(amplitude * math.Cos(angle) / 2))
		wantK1 := cuda.E4M3bits(float32(amplitude * math.Sin(angle) / 2))
		for kvHead := range kv {
			base := (time*kv + kvHead) * d
			wantV := cuda.E4M3bits(float32(2 * (time*kv + kvHead + 1)))
			if cache.Key[base] != wantK0 || cache.Key[base+1] != wantK1 || cache.Value[base] != wantV {
				t.Fatalf("cache row %d head %d does not match reference bytes", time, kvHead)
			}
		}
		for head := range h {
			v0 := float64(head/2 + 1)
			want := v0
			if time == 1 {
				q0 := float64(head+1) / 4
				s0 := q0 * 2 * float64(cuda.E4M3frombits(cache.Key[0]))
				s1 := q0 * 2 * float64(cuda.E4M3frombits(wantK0))
				want = v0 + 2/(1+math.Exp(s0-s1))
			}
			want /= 1 + math.Exp(float64(2-head))
			if got := out[time*hidden+head]; math.Abs(float64(got)-want) > 4e-7 {
				t.Fatalf("output %d head %d: %g want %g", time, head, got, want)
			}
		}
	}

	decode := newCache()
	for time := range 2 {
		row := QwenAttentionInputs{
			StartPosition: time,
			Query:         in.Query[time*h*d : (time+1)*h*d], Gate: in.Gate[time*h*d : (time+1)*h*d],
			Key: in.Key[time*kv*d : (time+1)*kv*d], Value: in.Value[time*kv*d : (time+1)*kv*d],
			KeyGain: in.KeyGain, OutWeight: in.OutWeight,
		}
		got, err := one.Finish(decode, row)
		if err != nil {
			t.Fatal(err)
		}
		for i := range got {
			if got[i] != out[time*hidden+i] {
				t.Fatalf("incremental row %d col %d: %g differs from prefill %g", time, i, got[i], out[time*hidden+i])
			}
		}
	}
	if !bytes.Equal(cache.Key, decode.Key) || !bytes.Equal(cache.Value, decode.Value) {
		t.Fatal("incremental cache differs from prefill")
	}
	if _, err := two.Finish(decode, in); err == nil || decode.Length != 2 {
		t.Fatal("stale query position accepted")
	}
	in.StartPosition = decode.Length
	if _, err := two.Finish(decode, in); err == nil || decode.Length != 2 || !bytes.Equal(cache.Key, decode.Key) {
		t.Fatal("invalid position modified the cache")
	}
}

func TestQwenFullAttentionRejectsUnloweredPL20Facts(t *testing.T) {
	for _, tc := range []struct {
		name string
		edit func(*modelfacts.Layer)
	}{
		{"NoPE", func(l *modelfacts.Layer) { l.RoPE = nil }},
		{"ML4", func(l *modelfacts.Layer) {
			l.Attention.ScaleExpr = &modelfacts.QScaleExpr{
				Kind: modelfacts.QScaleLog1pPos, DType: "f32", ScaleParam: "position_scale",
			}
		}},
		{"FP32 key gain", func(l *modelfacts.Layer) { l.QKNorm.K.DType = "f32" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := qwenCUDAFixture(t)
			m := &modelfacts.Model{Hidden: p.hidden, Weights: "bf16", KVCache: "e4m3", Layers: []modelfacts.Layer{p.layer}}
			tc.edit(&m.Layers[0])
			if err := m.Validate(); err != nil {
				t.Fatalf("valid facts rejected by schema: %v", err)
			}
			if _, err := LowerQwenFullAttention(m, 0, 1); err == nil {
				t.Fatal("attention lowerer accepted unsupported facts")
			}
		})
	}
}

func qwenCUDAFixture(t *testing.T) *QwenFullAttention {
	t.Helper()
	f, err := os.Open("testdata/facts/Qwen3-0.6B.json")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	m, err := modelfacts.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	m.Hidden, m.KVCache, m.Layers = 64, "e4m3", m.Layers[:1]
	l := &m.Layers[0]
	l.Heads, l.KVHeads, l.HeadDim = 4, 2, 64
	l.RoPE = &modelfacts.RoPE{Theta: 100, RotaryDim: 4}
	l.Attention.PackedQGate, l.Attention.OutputGate, l.Attention.Scale = true, true, 0.125
	l.QKNorm.K.Offset = 1
	p, err := LowerQwenFullAttention(m, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	return p
}
