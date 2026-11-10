//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// TestServePDHandoffGreedyParity serves the parity prompts on one serve
// step, then prefills them on that step and decodes them on another after
// a KV hand-off, and requires the same greedy tokens. Each copied KV cache
// must equal its source bit for bit. A control then corrupts the first
// 16-token block of every layer after each copy and must change the
// tokens of some prompt, or the comparison could not see a bad hand-off.
//
// The same-device case runs on one GPU; the two-GPU case needs a second.
// Both steps plan their matrix products without autotuning, so the two
// GPUs run the same algorithms.
func TestServePDHandoffGreedyParity(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	ref := readServeReference(t)
	n := len(ref.Prompts)
	if n == 0 || ref.NewTokens == 0 {
		t.Fatal("empty reference")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	settings := func() *servesettings.Manager {
		m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.max_active": n, "serve.cublaslt_autotune": false}})
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	backend := func(e *ModelEngine) *serveBackend {
		c := cfg
		c.Settings = settings()
		b, err := newServeBackend(e, c, n)
		if err != nil {
			t.Fatal(err)
		}
		if err := b.setSettings(c.Settings); err != nil {
			b.Close()
			t.Fatal(err)
		}
		return b
	}
	// serial generates each prompt alone, so every step has one shape on
	// either path.
	serial := func(b continuousbatch.Backend) [][]int32 {
		sched, err := continuousbatch.New(b, continuousbatch.Config{MaxActive: 1, MaxQueue: n, TokenBuffer: ref.NewTokens + 1})
		if err != nil {
			t.Fatal(err)
		}
		defer sched.Close()
		out := make([][]int32, n)
		for i, p := range ref.Prompts {
			resp, err := sched.Submit(context.Background(), continuousbatch.Request{ID: fmt.Sprint("p", i), PromptTokenIDs: p.IDs, MaxTokens: ref.NewTokens, MinTokens: ref.NewTokens})
			if err != nil {
				t.Fatal(err)
			}
			for tok := range resp.Tokens {
				out[i] = append(out[i], tok.ID)
			}
			if err := <-resp.Done; err != nil {
				t.Fatalf("prompt %d: %v", i, err)
			}
		}
		return out
	}

	b0 := backend(eng)
	defer b0.Close()
	want := serial(b0)

	count, err := cuda.DeviceCount()
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		ord  int
	}{{"same-device", eng.dev.Ordinal()}, {"two-gpu", 1 - eng.dev.Ordinal()}} {
		t.Run(tc.name, func(t *testing.T) {
			var b1 *serveBackend
			if tc.ord == eng.dev.Ordinal() {
				b1 = backend(eng)
			} else {
				if count < 2 {
					t.Skipf("%d CUDA device visible", count)
				}
				dev, err := cuda.NewDevice(tc.ord)
				if err != nil {
					t.Fatal(err)
				}
				defer dev.Close()
				c := cfg
				c.Settings = settings()
				var free func() error
				b1, free, err = newServeReplicaBackend(eng, dev, c, n)
				if err != nil {
					t.Fatal(err)
				}
				defer free()
				if err := b1.setSettings(c.Settings); err != nil {
					b1.Close()
					t.Fatal(err)
				}
			}
			defer b1.Close()
			copier, err := newServeKVCopier(b0.step, b1.step)
			if err != nil {
				t.Fatal(err)
			}
			defer copier.close()
			stats := &servePDStats{}
			h := newServePDHandoff(b0, b1, copier, stats, eng.dev.Ordinal(), tc.ord)
			h.setSplit(true)
			corrupt := false
			move := h.move
			h.move = func(st *continuousbatch.State) (servePDTransfer, error) {
				from := st.KV.(serveSequence).slot
				k0, v0, err := b0.step.exportKV(from, st.Position)
				if err != nil {
					return servePDTransfer{}, err
				}
				tr, err := move(st)
				if err != nil {
					return tr, err
				}
				to := st.KV.(serveSequence).slot
				k1, v1, err := b1.step.exportKV(to, st.Position)
				if err != nil {
					return tr, err
				}
				if !slices.Equal(k0, k1) || !slices.Equal(v0, v1) {
					t.Errorf("%s: KV of slot %d differs after the copy to slot %d", st.ID, from, to)
				}
				if corrupt {
					m := min(servePrefixBlockTokens, st.Position)
					k, v, err := b1.step.exportKV(to, m)
					if err != nil {
						return tr, err
					}
					for i := range k {
						k[i], v[i] = 0x4200^uint16(i&1)<<15, 0xc200
					}
					if err := b1.step.importKV(to, m, k, v); err != nil {
						return tr, err
					}
				}
				return tr, nil
			}

			got := serial(h)
			for i := range want {
				if !slices.Equal(got[i], want[i]) {
					t.Errorf("prompt %d: hand-off tokens %v, one step %v", i, got[i], want[i])
				}
			}
			s := stats.summary()
			t.Logf("%d hand-offs, %d bytes, p50 %.3f ms, p99 %.3f ms", s.Transfers, s.TransferBytes, s.TransferP50MS, s.TransferP99MS)
			if s.Transfers != n {
				t.Errorf("%d hand-offs recorded, want %d", s.Transfers, n)
			}

			corrupt = true
			bad := serial(h)
			differs := 0
			for i := range want {
				if !slices.Equal(bad[i], want[i]) {
					differs++
				}
			}
			t.Logf("control: corrupting one KV block changed %d of %d prompts", differs, n)
			if differs == 0 {
				t.Error("control: a corrupted KV block left every prompt's tokens unchanged; the comparison cannot see a bad hand-off")
			}
		})
	}
}

func TestServeAdmitPrefilled(t *testing.T) {
	for _, tt := range []struct {
		name    string
		copyErr error
	}{
		{"copy succeeds", nil},
		{"copy fails", fmt.Errorf("copy failed")},
	} {
		t.Run(tt.name, func(t *testing.T) {
			off := map[string]any{"serve.prefix_cache": false}
			src, _ := newHostSlotKVTestBackend(t, 2, off)
			dst, _ := newHostSlotKVTestBackend(t, 2, off)
			prompt := makeServePrefixTokens(40, 7)
			st := &continuousbatch.State{ID: "r", PromptTokenIDs: prompt}
			if _, err := src.Prefill(context.Background(), st); err != nil {
				t.Fatal(err)
			}
			from := st.KV.(serveSequence)
			var copied [3]int
			err := dst.admitPrefilled(src, st, func(srcSlot, dstSlot, positions int) error {
				copied = [3]int{srcSlot, dstSlot, positions}
				return tt.copyErr
			})
			if (err != nil) != (tt.copyErr != nil) {
				t.Fatalf("admitPrefilled: %v, want error %v", err, tt.copyErr)
			}
			if copied[0] != from.slot || copied[2] != len(prompt) {
				t.Fatalf("copied slot %d, %d positions; want slot %d, %d", copied[0], copied[2], from.slot, len(prompt))
			}
			if tt.copyErr != nil {
				if st.KV != from || !src.holds(from) || src.live != 1 || dst.live != 0 || len(dst.free) != 2 {
					t.Fatalf("after a failed copy: KV %v, src holds %v live %d, dst live %d free %d; want all on src", st.KV, src.holds(from), src.live, dst.live, len(dst.free))
				}
				return
			}
			to, ok := st.KV.(serveSequence)
			if !ok || !dst.holds(to) || to.slot != copied[1] {
				t.Fatalf("state KV %v, want dst's slot %d", st.KV, copied[1])
			}
			if src.holds(from) || src.live != 0 || len(src.free) != 2 || dst.live != 1 {
				t.Fatalf("src holds %v live %d free %d, dst live %d; want the sequence moved", src.holds(from), src.live, len(src.free), dst.live)
			}
		})
	}
}
