package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// Opt-in shared memory per block, in bytes, from the CUDA programming
// guide's compute capability table.
const (
	optinH100 = 232448 // sm_90: 227 KiB
	optinB200 = 232448 // sm_100: 227 KiB
	optinGB10 = 101376 // sm_121: 99 KiB
)

// serveAttentionStatic is ServeAttention's static shared memory as ptxas
// reports it: red[32], qs[8*128] and sums[8] floats.
const serveAttentionStatic = 4256

func TestServeAttentionFit(t *testing.T) {
	tests := []struct {
		name                   string
		group, headDim, maxSeq int
		optin                  int
		want                   int
	}{
		{"GB10/G8/HD128/2048", 8, 128, 2048, optinGB10, 224},
		{"H100/G8/HD128/2048", 8, 128, 2048, optinH100, 256},
		{"B200/G8/HD128/2048", 8, 128, 2048, optinB200, 256},
		{"GB10/G4/HD64/2048", 4, 64, 2048, optinGB10, 256},
		// 4256 + 32*(2779+256) = 101376 exactly.
		{"GB10/G8/HD128/2779", 8, 128, 2779, optinGB10, 64},
		{"GB10/G8/HD128/2780", 8, 128, 2780, optinGB10, 0},
		// 4256 + 32*(6000+1024) = 229024.
		{"H100/G8/HD128/6000", 8, 128, 6000, optinH100, 256},
		// 4256 + 32*(6200+896) = 231328; 256 threads needs 235424.
		{"H100/G8/HD128/6200", 8, 128, 6200, optinH100, 224},
		{"B200/G8/HD128/7000", 8, 128, 7000, optinB200, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := serveAttentionFit(tt.group, tt.headDim, tt.maxSeq, serveAttentionStatic, tt.optin)
			if got != tt.want {
				t.Fatalf("serveAttentionFit(%d, %d, %d, %d, %d) = %d, want %d",
					tt.group, tt.headDim, tt.maxSeq, serveAttentionStatic, tt.optin, got, tt.want)
			}
			if got == 0 {
				return
			}
			if total := serveAttentionStatic + serveAttentionShared(tt.group, tt.headDim, tt.maxSeq, got); total > tt.optin {
				t.Errorf("%d threads needs %d bytes, above %d", got, total, tt.optin)
			}
		})
	}
}

func TestAttentionThreads(t *testing.T) {
	tests := []struct {
		name      string
		plan, fit int
		want      int
	}{
		{"default", 0, 256, serveAttentionThreads},
		{"plan within fit", 192, 256, 192},
		{"plan above fit", 256, 224, 224},
		{"default above fit", 0, 96, 96},
		{"invalid plan", 100, 256, serveAttentionThreads},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := &CheckpointServeStep{attnThreads: tt.plan, k: serveStepKernels{attnMaxThreads: tt.fit}}
			if got := s.attentionThreads(); got != tt.want {
				t.Fatalf("attentionThreads() with plan %d and fit %d = %d, want %d", tt.plan, tt.fit, got, tt.want)
			}
		})
	}
}

// TestNativeServeAttentionFit loads a one-layer checkpoint with a group of
// 8, head dimension 128 and 2048 positions, the shape whose 256-thread
// launch does not fit GB10, and checks ServeAttention at each thread count
// the step can choose against a float64 reference.
func TestNativeServeAttentionFit(t *testing.T) {
	if os.Getenv("MK_NATIVE_TEST") != "1" {
		t.Skip("native qualification pending: MK_NATIVE_TEST=1 required")
	}
	if err := requireMKNativeLock(os.Getenv, "MK_NATIVE_TEST"); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	const (
		qHeads, kvHeads, hd = 8, 1, 128
		maxSeq              = 2048
	)
	dir := t.TempDir()
	writeAttentionCheckpoint(t, dir, qHeads, kvHeads, hd, maxSeq)
	s, err := NewCheckpointServeStep(dir, 1, maxSeq)
	if err != nil {
		t.Fatalf("NewCheckpointServeStep: %v", err)
	}
	defer func() {
		if err := s.Close(); err != nil {
			t.Errorf("Close: %v", err)
		}
	}()
	static, err := s.k.Attention.Attribute(driver.FuncAttributeSharedSizeBytes)
	if err != nil {
		t.Fatal(err)
	}
	optin, err := s.dev.Attribute(driver.DevAttrMaxSharedMemoryPerBlockOptin)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("device opt-in %d bytes per block, ServeAttention static %d bytes, fit %d threads", optin, static, s.k.attnMaxThreads)
	if major, minor, err := nvrtc.Version(); err == nil {
		t.Logf("NVRTC %d.%d (NVRTC_LIB_PATH=%q)", major, minor, os.Getenv("NVRTC_LIB_PATH"))
	}
	if maps, err := os.ReadFile("/proc/self/maps"); err == nil {
		for line := range strings.Lines(string(maps)) {
			if strings.Contains(line, "libnvrtc.so") && strings.Contains(line, "r-xp") {
				t.Logf("mapped: %s", strings.TrimSpace(line[strings.LastIndex(line, " "):]))
			}
		}
	}

	// A step through the whole serve path at the default block.
	rows := []serveRow{{token: 1, slot: 0, pos: 0}, {token: 2, slot: 0, pos: 1}, {token: 3, slot: 0, pos: 2}}
	if _, err := s.RunStep(context.Background(), rows, []int{2}); err != nil {
		t.Fatalf("RunStep: %v", err)
	}

	// Two rows: all 2048 positions, and 1000.
	pos := []int32{maxSeq - 1, 999}
	qkvDim := (qHeads + 2*kvHeads) * hd
	kvDim := kvHeads * hd
	rng := rand.New(rand.NewPCG(1, 2))
	uniform := func() float32 { return bf16Exact(2*rng.Float32() - 1) }
	q := make([]float32, len(pos)*qkvDim)
	for i := range q {
		q[i] = uniform()
	}
	kc := make([]uint16, maxSeq*kvDim)
	vc := make([]uint16, maxSeq*kvDim)
	for i := range kc {
		kc[i] = bf16Bits(uniform())
		vc[i] = bf16Bits(uniform())
	}
	scale := float32(1 / math.Sqrt(hd))
	want := attentionReference(q, kc, vc, pos, qHeads, kvHeads, hd, scale)
	// The control: the reference one position short must fail the
	// comparison, or the comparison cannot see a dropped position.
	short := attentionReference(q, kc, vc, []int32{pos[0] - 1, pos[1] - 1}, qHeads, kvHeads, hd, scale)
	if d, bad := compareBF16(want, short); bad == 0 {
		t.Fatalf("reference one position short passes the comparison (max abs difference %g)", d)
	} else {
		t.Logf("control: reference one position short fails %d of %d outputs, max abs difference %.3g", bad, len(want), d)
	}

	slots, err := cudamem.Alloc[int32](s.dev, len(pos))
	if err != nil {
		t.Fatal(err)
	}
	defer slots.Free()
	posDev, err := cudamem.Alloc[int32](s.dev, len(pos))
	if err != nil {
		t.Fatal(err)
	}
	defer posDev.Free()

	for _, plan := range []int{0, serveAttentionMaxThreads} {
		s.attnThreads = plan
		threads := s.attentionThreads()
		shared := s.attentionSharedForThreads(threads)
		got := make([]uint16, len(pos)*qHeads*hd)
		err := s.dev.WithContext(func() error {
			if err := s.qkv.Slice(0, len(q)).CopyFromHost(q); err != nil {
				return err
			}
			if err := s.kCache.Slice(0, len(kc)).CopyFromHost(kc); err != nil {
				return err
			}
			if err := s.vCache.Slice(0, len(vc)).CopyFromHost(vc); err != nil {
				return err
			}
			if err := slots.CopyFromHost(make([]int32, len(pos))); err != nil {
				return err
			}
			if err := posDev.CopyFromHost(pos); err != nil {
				return err
			}
			if err := s.attn.Slice(0, len(got)).MemsetAsync(0xff, s.stream); err != nil {
				return err
			}
			if err := cudalaunch.OwnedKernel(s.k.Attention).On(s.stream).
				Grid(kvHeads, uint32(len(pos)), 1).Block(uint32(threads), 1, 1).SharedMem(shared).
				Launch(s.qkv, s.kCache, s.vCache, slots, posDev, s.attn, int32(qHeads), int32(kvHeads), int32(hd), int32(maxSeq), int32(0), int32(1), scale); err != nil {
				return err
			}
			if err := s.stream.Synchronize(context.Background()); err != nil {
				return err
			}
			return s.attn.Slice(0, len(got)).CopyToHost(got)
		})
		if err != nil {
			t.Fatalf("%d threads: %v", threads, err)
		}
		gotF := make([]float64, len(got))
		for i, b := range got {
			gotF[i] = float64(math.Float32frombits(uint32(b) << 16))
		}
		d, bad := compareBF16(want, gotF)
		t.Logf("plan %d: %d threads, %d bytes dynamic + %d static = %d of %d; max abs error %.3g, %d of %d outputs out of bounds",
			plan, threads, shared, static, int(shared)+static, optin, d, bad, len(want))
		if int(shared)+static > optin {
			t.Errorf("%d threads: %d bytes shared memory, above %d", threads, int(shared)+static, optin)
		}
		if bad != 0 {
			t.Errorf("%d threads: %d outputs differ from the reference by more than 2^-8 relative + 1e-5 (max abs error %g)", threads, bad, d)
		}
	}
}

// attentionReference returns ServeAttention's output in float64 for rows
// of q (qkv rows; only the query part is read) attending positions
// 0..pos[r] of the bf16 caches kc and vc, one layer and one slot.
func attentionReference(q []float32, kc, vc []uint16, pos []int32, qHeads, kvHeads, hd int, scale float32) []float64 {
	group := qHeads / kvHeads
	qkvDim := (qHeads + 2*kvHeads) * hd
	kvDim := kvHeads * hd
	bf := func(b uint16) float64 { return float64(math.Float32frombits(uint32(b) << 16)) }
	out := make([]float64, len(pos)*qHeads*hd)
	for r, p := range pos {
		n := int(p) + 1
		for kh := range kvHeads {
			for g := range group {
				h := kh*group + g
				s := make([]float64, n)
				m := math.Inf(-1)
				for i := range n {
					var acc float64
					for d := range hd {
						acc += float64(q[r*qkvDim+h*hd+d]*scale) * bf(kc[i*kvDim+kh*hd+d])
					}
					s[i] = acc
					m = max(m, acc)
				}
				var sum float64
				for i := range s {
					s[i] = math.Exp(s[i] - m)
					sum += s[i]
				}
				for d := range hd {
					var a float64
					for i := range n {
						a += s[i] * bf(vc[i*kvDim+kh*hd+d])
					}
					out[(r*qHeads+h)*hd+d] = a / sum
				}
			}
		}
	}
	return out
}

// compareBF16 compares got, rounded to bfloat16, with want. It returns
// the largest absolute difference and how many elements differ by more
// than 2^-8 relative plus 1e-5, twice bfloat16's rounding error.
func compareBF16(want, got []float64) (maxAbs float64, bad int) {
	for i := range want {
		d := math.Abs(want[i] - got[i])
		if math.IsNaN(d) || d > math.Abs(want[i])/256+1e-5 {
			bad++
		}
		if math.IsNaN(d) {
			d = math.Inf(1)
		}
		maxAbs = max(maxAbs, d)
	}
	return maxAbs, bad
}

// bf16Bits truncates f to bfloat16.
func bf16Bits(f float32) uint16 { return uint16(math.Float32bits(f) >> 16) }

// bf16Exact returns f truncated to a value bfloat16 holds exactly.
func bf16Exact(f float32) float32 { return math.Float32frombits(uint32(bf16Bits(f)) << 16) }

// writeAttentionCheckpoint writes a one-layer dense decoder checkpoint with the
// given attention shape and small random bfloat16 weights to dir.
func writeAttentionCheckpoint(t *testing.T, dir string, qHeads, kvHeads, hd, maxSeq int) {
	t.Helper()
	const vocab, inter = 256, 256
	h := qHeads * hd
	cfg := map[string]any{
		"hidden_size":             h,
		"intermediate_size":       inter,
		"num_hidden_layers":       1,
		"num_attention_heads":     qHeads,
		"num_key_value_heads":     kvHeads,
		"head_dim":                hd,
		"vocab_size":              vocab,
		"max_position_embeddings": maxSeq,
		"rms_norm_eps":            1e-5,
		"rope_theta":              10000.0,
		"tie_word_embeddings":     true,
		"torch_dtype":             "bfloat16",
	}
	b, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(3, 4))
	tensor := func(name string, fill func() float32, shape ...int64) pendingTensor {
		n := int64(1)
		for _, d := range shape {
			n *= d
		}
		data := make([]byte, 2*n)
		for i := range n {
			binary.LittleEndian.PutUint16(data[2*i:], bf16Bits(fill()))
		}
		return pendingTensor{name: name, dtype: "BF16", shape: shape, data: data}
	}
	small := func() float32 { return 0.02 * (2*rng.Float32() - 1) }
	one := func() float32 { return 1 }
	H, I, Q, KV := int64(h), int64(inter), int64(qHeads*hd), int64(kvHeads*hd)
	l := "model.layers.0."
	tensors := []pendingTensor{
		tensor("model.embed_tokens.weight", small, vocab, H),
		tensor("model.norm.weight", one, H),
		tensor(l+"input_layernorm.weight", one, H),
		tensor(l+"post_attention_layernorm.weight", one, H),
		tensor(l+"self_attn.q_proj.weight", small, Q, H),
		tensor(l+"self_attn.k_proj.weight", small, KV, H),
		tensor(l+"self_attn.v_proj.weight", small, KV, H),
		tensor(l+"self_attn.o_proj.weight", small, H, Q),
		tensor(l+"mlp.gate_proj.weight", small, I, H),
		tensor(l+"mlp.up_proj.weight", small, I, H),
		tensor(l+"mlp.down_proj.weight", small, H, I),
	}
	if _, err := writeSafetensorsFile(filepath.Join(dir, "model.safetensors"), tensors); err != nil {
		t.Fatal(err)
	}
}
