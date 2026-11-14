//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cublasltx"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// rowsData holds rows of one step buffer: f32 for float32 buffers, h for
// bfloat16 ones.
type rowsData struct {
	f []float32
	h []uint16
}

func (d rowsData) sub(i0, n, stride int) rowsData {
	if d.f != nil {
		return rowsData{f: d.f[i0*stride : (i0+n)*stride]}
	}
	return rowsData{h: d.h[i0*stride : (i0+n)*stride]}
}

func (d rowsData) maxDiff(e rowsData) float32 {
	var m float32
	if d.f != nil {
		for i := range d.f {
			m = max(m, float32(math.Abs(float64(d.f[i]-e.f[i]))))
		}
		return m
	}
	for i := range d.h {
		a := math.Float32frombits(uint32(d.h[i]) << 16)
		b := math.Float32frombits(uint32(e.h[i]) << 16)
		m = max(m, float32(math.Abs(float64(a-b))))
	}
	return m
}

type devRows struct {
	f32    cudamem.Slice[float32]
	u16    cudamem.Slice[uint16]
	isF32  bool
	stride int
}

func (b devRows) get(row0, n int) (rowsData, error) {
	lo, hi := row0*b.stride, (row0+n)*b.stride
	if b.isF32 {
		d := make([]float32, hi-lo)
		return rowsData{f: d}, b.f32.Slice(lo, hi).CopyToHost(d)
	}
	d := make([]uint16, hi-lo)
	return rowsData{h: d}, b.u16.Slice(lo, hi).CopyToHost(d)
}

func (b devRows) put(row0 int, d rowsData) error {
	lo := row0 * b.stride
	if b.isF32 {
		return b.f32.Slice(lo, lo+len(d.f)).CopyFromHost(d.f)
	}
	return b.u16.Slice(lo, lo+len(d.h)).CopyFromHost(d.h)
}

// TestServeBatchInvarianceDiag bisects, kernel by kernel, why a row's
// result depends on how its step partitions the rows. It is a
// measurement, not a gate: it logs its results and fails only when the
// harness itself fails.
//
// Every slot gets the same history, then one step per arm runs op by op
// with a sync after each op. Each op's output rows for the prompt
// positions are compared, aligned by position, with reference arm A. In
// free mode each arm runs from its own state, giving the first op that
// diverges. In forced mode every input row, and the layer's K/V, is
// overwritten with A's values before each op, so each kernel is checked
// with identical inputs. A TIE line compares A run op by op with the same
// step through step.run, and arm A0 repeats A on another slot as a null.
//
// Run it under gpu-lock with LLAMA_NATIVE_TESTS=1, LLAMA_MODEL_PATH and
// LLAMA_BATCH_DIAG=1; LLAMA_BATCH_DIAG_ALL=1 also logs every op.
func TestServeBatchInvarianceDiag(t *testing.T) {
	if os.Getenv("LLAMA_BATCH_DIAG") != "1" {
		t.Skip("LLAMA_BATCH_DIAG=1 required")
	}
	path := requirePrefixCacheNativeGate(t)
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatalf("GetOrCompileEngine: %v", err)
	}
	const slots = 24
	mgr, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
		"serve.slots": slots, "serve.max_active": slots, "serve.prefix_cache": false,
	}})
	if err != nil {
		t.Fatal(err)
	}
	runCfg := cfg
	runCfg.Settings = mgr
	b, err := newTestServeBackend(t, eng, runCfg, slots)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	if err := b.setSettings(mgr); err != nil {
		t.Fatal(err)
	}
	s := b.step
	if s.fp8 {
		t.Fatal("bf16 step expected")
	}
	// The diagnostic compares logit values bit for bit, so it reads scaled
	// logits. Scaling is a no-op for bf16 but keeps the reads correct if
	// the step is ever FP8.
	if err := s.setScaleLogits(true); err != nil {
		t.Fatal(err)
	}
	mc := s.cfg
	h, inter, hd := mc.HiddenSize, mc.IntermediateSize, mc.HeadDim()
	qDim, kvDim := mc.NumAttentionHeads*hd, mc.NumKeyValueHeads*hd
	qkvDim := qDim + 2*kvDim
	vocab := mc.VocabSize
	bufs := map[string]devRows{
		"x":      {f32: s.x, isF32: true, stride: h},
		"normX":  {u16: s.normX, stride: h},
		"qkv":    {f32: s.qkv, isF32: true, stride: qkvDim},
		"attn":   {u16: s.attn, stride: qDim},
		"gu":     {f32: s.gu, isF32: true, stride: 2 * inter},
		"act":    {u16: s.act, stride: inter},
		"logits": {f32: s.logits, isF32: true, stride: vocab},
	}
	order := []string{"x", "normX", "qkv", "attn", "gu", "act"}
	outBuf := map[string]string{
		"embed": "x", "norm": "normX", "qkv": "qkv", "rope-store": "qkv", "tile-attention": "attn",
		"o": "x", "gate-up": "gu", "swiglu": "act", "down": "x", "final-norm": "normX", "lm-head": "logits",
	}

	// Each slot gets the same history: positions 0..159 in 40-row chunks.
	tokens := make([]int32, 192)
	tokens[0] = int32(eng.mCfg.BOSTokenID)
	for i := 1; i < 128; i++ {
		tokens[i] = int32(200 + (i*17)%2000)
	}
	for j := 0; j < 64; j++ {
		tokens[128+j] = int32(3000 + 53 + j*11)
	}
	prompt := func(slot, lo, hi int) []serveRow {
		var r []serveRow
		for p := lo; p < hi; p++ {
			r = append(r, serveRow{token: tokens[p], slot: slot, pos: p})
		}
		return r
	}
	dummies := func(slot, n int) []serveRow {
		r := make([]serveRow, n)
		for i := range r {
			r[i] = serveRow{token: int32(701 + i), slot: slot, pos: i}
		}
		return r
	}
	// Slots 0..7 hold the fixed arms' prompts and 13..18 the offset arms';
	// dummy rows use 9..12 and 19..23 and so never touch a prompt's history.
	for slot := 0; slot < 19; slot++ {
		if slot >= 8 && slot < 13 {
			continue
		}
		for lo := 0; lo < 160; lo += 40 {
			if _, err := s.run(context.Background(), prompt(slot, lo, lo+40), nil); err != nil {
				t.Fatalf("history slot %d: %v", slot, err)
			}
		}
	}
	idx := func(slot, layer, p int) int {
		off, err := s.kvLayout.Index(slot, layer, p, 0)
		if err != nil {
			t.Fatal(err)
		}
		return int(off)
	}
	if idx(0, 0, 161)-idx(0, 0, 160) != kvDim {
		t.Fatalf("K cache is not contiguous in position")
	}

	type arm struct {
		name   string
		slot   int
		rows   []serveRow
		off    int // row index of the first prompt row
		p0, p1 int // prompt positions [p0, p1)
	}
	outRow := func(a arm) []int { return []int{a.off + 167 - a.p0} }
	type opRec struct {
		key, name string
		layer     int
		out       map[string]rowsData // A's output rows by buffer, rows aligned to positions 160..191
		k, v      []uint16            // A's layer K/V for positions 160..191 after rope-store
	}

	type posRows struct {
		p0, n, off int
		d          rowsData
	}
	qkv0 := map[string]posRows{} // forced layer-0 qkv output by arm, from position p0

	// runArm runs a's step op by op. With ref nil it records A. Otherwise it
	// compares each op's output with ref's and, if forced, first overwrites
	// every input with ref's values from before the op.
	runArm := func(a arm, ref []opRec, forced bool) ([]opRec, []string) {
		t.Helper()
		sh, err := s.layout(a.rows, outRow(a))
		if err != nil {
			t.Fatalf("%s layout: %v", a.name, err)
		}
		n := a.p1 - a.p0
		var recs []opRec
		var report []string
		latest := map[string]rowsData{}
		var latestK, latestV []uint16
		err = s.dev.WithContext(func() error {
			R := s.maxRows
			if err := s.io.Slice(0, ioOut*R).CopyFromHost(s.hostIO); err != nil {
				return err
			}
			layer, prev, i := -1, "", 0
			for _, op := range s.ops(sh) {
				if op.name == "norm" && (prev == "embed" || prev == "down") {
					layer++
				}
				prev = op.name
				if op.name == "attention" || op.name == "attention-combine" || op.name == "argmax" {
					if err := op.run(); err != nil {
						return err
					}
					if err := s.stream.Synchronize(context.Background()); err != nil {
						return err
					}
					continue
				}
				key := fmt.Sprintf("%03d L%02d %s", i, layer, op.name)
				var r opRec
				if ref != nil {
					r = ref[i]
					if r.name != op.name {
						return fmt.Errorf("%s op %d is %s, ref has %s", a.name, i, op.name, r.name)
					}
				}
				i++
				if ref != nil && forced {
					for _, bn := range order {
						d, ok := latest[bn]
						if !ok {
							continue
						}
						if err := bufs[bn].put(a.off, d.sub(a.p0-160, n, bufs[bn].stride)); err != nil {
							return err
						}
					}
					if op.name == "lm-head" {
						if d, ok := latest["final-normX"]; ok {
							if err := bufs["normX"].put(0, d); err != nil {
								return err
							}
						}
					}
					if op.name == "tile-attention" && latestK != nil {
						lo := idx(a.slot, layer, a.p0)
						if err := s.kCache.Slice(lo, lo+n*kvDim).CopyFromHost(latestK[(a.p0-160)*kvDim : (a.p1-160)*kvDim]); err != nil {
							return err
						}
						if err := s.vCache.Slice(lo, lo+n*kvDim).CopyFromHost(latestV[(a.p0-160)*kvDim : (a.p1-160)*kvDim]); err != nil {
							return err
						}
					}
				}
				if err := op.run(); err != nil {
					return fmt.Errorf("%s: %w", key, err)
				}
				if err := s.stream.Synchronize(context.Background()); err != nil {
					return err
				}
				bn := outBuf[op.name]
				var got rowsData
				switch op.name {
				case "final-norm":
					got, err = bufs["normX"].get(0, 1)
				case "lm-head":
					got, err = bufs["logits"].get(0, 1)
				default:
					got, err = bufs[bn].get(a.off, n)
				}
				if err != nil {
					return err
				}
				var gk, gv []uint16
				if op.name == "rope-store" {
					lo := idx(a.slot, layer, a.p0)
					gk, gv = make([]uint16, n*kvDim), make([]uint16, n*kvDim)
					if err := s.kCache.Slice(lo, lo+n*kvDim).CopyToHost(gk); err != nil {
						return err
					}
					if err := s.vCache.Slice(lo, lo+n*kvDim).CopyToHost(gv); err != nil {
						return err
					}
				}
				if ref == nil {
					rec := opRec{key: key, name: op.name, layer: layer, out: map[string]rowsData{bn: got}, k: gk, v: gv}
					recs = append(recs, rec)
					continue
				}
				// Compare with ref, aligned by position.
				var want rowsData
				if op.name == "final-norm" || op.name == "lm-head" {
					want = r.out[bn]
				} else {
					want = r.out[bn].sub(a.p0-160, n, bufs[bn].stride)
				}
				d := got.maxDiff(want)
				if forced && op.name == "qkv" && layer == 0 {
					st := bufs["qkv"].stride
					qkv0[a.name] = posRows{p0: a.p0, n: n, off: a.off, d: got}
					var pos, mod8 []int
					for r := 0; r < n; r++ {
						if got.sub(r, 1, st).maxDiff(want.sub(r, 1, st)) != 0 {
							pos = append(pos, a.p0+r)
							mod8 = append(mod8, (a.off+r)%8)
						}
					}
					t.Logf("ROWS %s offset=%d forced L00 qkv: %d of %d rows differ from A; positions %v; step row mod 8 %v", a.name, a.off, len(pos), n, pos, mod8)
				}
				if op.name == "rope-store" {
					d = max(d,
						rowsData{h: gk}.maxDiff(rowsData{h: r.k[(a.p0-160)*kvDim : (a.p1-160)*kvDim]}),
						rowsData{h: gv}.maxDiff(rowsData{h: r.v[(a.p0-160)*kvDim : (a.p1-160)*kvDim]}))
				}
				report = append(report, fmt.Sprintf("%s %g", key, d))
				// Advance forced inputs to ref's values after this op.
				switch op.name {
				case "final-norm":
					latest["final-normX"] = r.out[bn]
				case "lm-head":
				default:
					latest[bn] = r.out[bn]
				}
				if op.name == "rope-store" {
					latestK, latestV = r.k, r.v
				}
			}
			return nil
		})
		if err != nil {
			t.Fatalf("%s: %v", a.name, err)
		}
		return recs, report
	}

	for _, pl := range []struct {
		name  string
		plans map[int]*servePlan
	}{{"qkv", s.qkvP}, {"o", s.oP}, {"gate-up", s.guP}, {"down", s.downP}, {"lm-head", s.headP}} {
		for _, m := range []int{1, 32, 48} {
			p := pl.plans[m]
			if p == nil {
				continue
			}
			c, err := cublasltx.AlgoConfigOf(&p.algo)
			t.Logf("PLAN %s m=%d n=%d k=%d ws=%d candidates=%d config=%+v err=%v", pl.name, m, p.n, p.k, p.workspace, len(p.candidates), c, err)
		}
	}
	A := arm{name: "A", slot: 1, rows: prompt(1, 160, 192), off: 0, p0: 160, p1: 192}
	ref, _ := runArm(A, nil, false)
	// Tie: the same step through step.run on slot 2.
	if _, err := s.run(context.Background(), prompt(2, 160, 192), outRow(A)); err != nil {
		t.Fatal(err)
	}
	tie := make([]float32, vocab)
	if err := s.dev.WithContext(func() error { return s.logits.Slice(0, vocab).CopyToHost(tie) }); err != nil {
		t.Fatal(err)
	}
	t.Logf("TIE op-by-op A vs step.run A logits maxDiff=%g", rowsData{f: tie}.maxDiff(ref[len(ref)-1].out["logits"]))

	arms := []arm{
		{name: "A0", slot: 3, rows: prompt(3, 160, 192), off: 0, p0: 160, p1: 192},
		{name: "F", slot: 4, rows: append(dummies(9, 16), prompt(4, 160, 176)...), off: 16, p0: 160, p1: 176},
		{name: "E", slot: 5, rows: append(dummies(10, 8), prompt(5, 160, 184)...), off: 8, p0: 160, p1: 184},
		{name: "I", slot: 6, rows: append(prompt(6, 160, 192), dummies(11, 16)...), off: 0, p0: 160, p1: 192},
		{name: "G", slot: 7, rows: append(dummies(12, 1), prompt(7, 160, 192)...), off: 1, p0: 160, p1: 192},
	}
	// LLAMA_BATCH_DIAG_OFFSETS adds arms O<k>: k dummy rows, then 32-k
	// prompt rows from position 160, so M stays 32.
	if v := os.Getenv("LLAMA_BATCH_DIAG_OFFSETS"); v != "" {
		offsets := strings.Split(v, ",")
		if len(offsets) > 5 {
			t.Fatalf("at most 5 offsets, got %d", len(offsets))
		}
		for i, f := range offsets {
			var k int
			if _, err := fmt.Sscan(f, &k); err != nil || k < 1 || k > 31 {
				t.Fatalf("bad offset %q", f)
			}
			slot := 13 + i
			arms = append(arms, arm{name: fmt.Sprintf("O%d", k), slot: slot,
				rows: append(dummies(19+i, k), prompt(slot, 160, 192-k)...), off: k, p0: 160, p1: 192 - k})
		}
	}
	for _, a := range arms {
		for _, forced := range []bool{false, true} {
			mode := "free"
			if forced {
				mode = "forced"
			}
			_, rep := runArm(a, ref, forced)
			first := "none"
			byName := map[string]float32{}
			nonzero := map[string]int{}
			var names []string
			for _, line := range rep {
				f := strings.Fields(line)
				var d float64
				fmt.Sscan(f[3], &d)
				if _, ok := byName[f[2]]; !ok {
					names = append(names, f[2])
				}
				byName[f[2]] = max(byName[f[2]], float32(d))
				if d != 0 {
					nonzero[f[2]]++
					if first == "none" {
						first = line
					}
				}
			}
			var sb strings.Builder
			for _, nm := range names {
				fmt.Fprintf(&sb, " %s=%g(%d)", nm, byName[nm], nonzero[nm])
			}
			t.Logf("ARM %s n=%d M=%d %s first=[%s] max(nonzero ops):%s", a.name, len(a.rows), stepdesc.PadRows(len(a.rows)), mode, first, sb.String())
			if os.Getenv("LLAMA_BATCH_DIAG_ALL") == "1" {
				for _, line := range rep {
					t.Logf("OP %s %s %s", a.name, mode, line)
				}
			}
		}
	}
	// Pairwise forced layer-0 qkv between arms, over their common positions.
	var names []string
	for nm := range qkv0 {
		names = append(names, nm)
	}
	slices.Sort(names)
	for i, x := range names {
		for _, y := range names[i+1:] {
			a, b := qkv0[x], qkv0[y]
			n := min(a.n, b.n)
			st := bufs["qkv"].stride
			// The group model: rows differ iff the arms put the position in
			// different 8-row groups of the step.
			var diff, model []int
			for r := 0; r < n; r++ {
				if a.d.sub(r, 1, st).maxDiff(b.d.sub(r, 1, st)) != 0 {
					diff = append(diff, 160+r)
				}
				if (a.off+r)/8 != (b.off+r)/8 {
					model = append(model, 160+r)
				}
			}
			t.Logf("PAIR %s(off %d) vs %s(off %d) forced L00 qkv positions 160..%d: maxDiff=%g differ=%v groupModel=%v match=%v", x, a.off, y, b.off, 160+n-1,
				a.d.sub(0, n, st).maxDiff(b.d.sub(0, n, st)), diff, model, slices.Equal(diff, model))
		}
	}
}
