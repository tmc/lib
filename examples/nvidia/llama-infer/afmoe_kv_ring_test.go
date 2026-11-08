package main

import (
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
)

func afmoeTestBF16Vec(seed int, n int) []float32 {
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		v := float32(math.Sin(float64(seed*131+i*17))*0.75 + math.Cos(float64(seed*73-i*11))*0.25)
		out[i] = afmoeBF16(v)
	}
	return out
}

func TestAfmoeKVRingWrapAroundParity(t *testing.T) {
	const (
		window = 2048
		maxPos = 5000
	)
	s := afmoeAttentionShape{Heads: 8, KVHeads: 2, HeadDim: 16}
	kvWidth := s.KVHeads * s.HeadDim

	ring, err := NewAfmoeRingKVCache(s, maxPos+1, window, AfmoeDefaultSpeculativeDraft)
	if err != nil {
		t.Fatal(err)
	}
	if ring.CapRows != window {
		t.Fatalf("ring CapRows = %d, want %d", ring.CapRows, window)
	}

	unboundedKeys := make([]float32, (maxPos+1)*kvWidth)
	unboundedVals := make([]float32, (maxPos+1)*kvWidth)
	unboundedRing, err := NewAfmoeRingKVCache(s, maxPos+1, window, AfmoeDefaultSpeculativeDraft)
	if err != nil {
		t.Fatal(err)
	}
	// Make unboundedRing hold all 5001 rows without wrapping so we can also
	// compare 2048-row online softmax vs 5001-row online softmax bit-for-bit.
	unboundedRing.CapRows = maxPos + 1
	unboundedRing.Keys = unboundedKeys
	unboundedRing.Values = unboundedVals

	checkpoints := map[int]bool{
		2047: true,
		2048: true,
		2049: true,
		4096: true,
		5000: true,
	}

	for pos := 0; pos <= maxPos; pos++ {
		kRow := afmoeTestBF16Vec(pos+1, kvWidth)
		vRow := afmoeTestBF16Vec(pos+10001, kvWidth)
		if err := ring.Write(pos, kRow, vRow); err != nil {
			t.Fatalf("ring.Write(%d): %v", pos, err)
		}
		copy(unboundedKeys[pos*kvWidth:(pos+1)*kvWidth], ring.Keys[ring.Slot(pos)*kvWidth:(ring.Slot(pos)+1)*kvWidth])
		copy(unboundedVals[pos*kvWidth:(pos+1)*kvWidth], ring.Values[ring.Slot(pos)*kvWidth:(ring.Slot(pos)+1)*kvWidth])

		if !checkpoints[pos] {
			continue
		}
		q := afmoeTestBF16Vec(pos+50001, s.Heads*s.HeadDim)

		// 1. Two-pass ring attention vs baseline unbounded afmoeAttentionDecode:
		// must be 100% bit-exact.
		gotTwoPass, err := ring.DecodeAttentionTwoPass(q, pos)
		if err != nil {
			t.Fatalf("DecodeAttentionTwoPass(%d): %v", pos, err)
		}
		wantRef, err := afmoeAttentionDecode(q, unboundedKeys[:(pos+1)*kvWidth], unboundedVals[:(pos+1)*kvWidth], s, pos, window)
		if err != nil {
			t.Fatalf("afmoeAttentionDecode(%d): %v", pos, err)
		}
		checkAfmoeAttentionValues(t, gotTwoPass, wantRef)

		// 2. Online-softmax 2048-row ring attention vs 5001-row unbounded cache:
		// must be 100% bit-exact.
		gotOnlineRing, err := ring.DecodeAttentionOnline(q, pos)
		if err != nil {
			t.Fatalf("DecodeAttentionOnline(%d): %v", pos, err)
		}
		wantOnlineUnbounded, err := unboundedRing.DecodeAttentionOnline(q, pos)
		if err != nil {
			t.Fatalf("unbounded DecodeAttentionOnline(%d): %v", pos, err)
		}
		checkAfmoeAttentionValues(t, gotOnlineRing, wantOnlineUnbounded)
	}
}

func TestAfmoeKVRingSpeculativeRollbackBoundary(t *testing.T) {
	const (
		window      = 2048
		maxPos      = 8192
		draftTokens = 8
		accepted    = 3
	)
	s := afmoeAttentionShape{Heads: 8, KVHeads: 2, HeadDim: 16}
	kvWidth := s.KVHeads * s.HeadDim

	// Test both across the initial wrap boundary (basePos = 2046, drafting 2046..2053,
	// where 2046..2047 are pre-wrap and 2048..2053 wrap onto slots 0..5) and a
	// second wrap boundary (basePos = 4094, drafting 4094..4101, where all 8
	// draft tokens overwrite existing ring entries).
	for _, basePos := range []int{2046, 4094} {
		ringDraft, err := NewAfmoeRingKVCache(s, maxPos, window, draftTokens)
		if err != nil {
			t.Fatal(err)
		}
		ringClean, err := NewAfmoeRingKVCache(s, maxPos, window, draftTokens)
		if err != nil {
			t.Fatal(err)
		}

		// Populate history 0 .. basePos-1 identically in both caches.
		for pos := 0; pos < basePos; pos++ {
			kRow := afmoeTestBF16Vec(pos+1, kvWidth)
			vRow := afmoeTestBF16Vec(pos+20001, kvWidth)
			if err := ringDraft.Write(pos, kRow, vRow); err != nil {
				t.Fatal(err)
			}
			if err := ringClean.Write(pos, kRow, vRow); err != nil {
				t.Fatal(err)
			}
		}

		// Prepare K=8 speculative draft tokens at basePos .. basePos+7.
		draftK := make([]float32, draftTokens*kvWidth)
		draftV := make([]float32, draftTokens*kvWidth)
		for tIdx := 0; tIdx < draftTokens; tIdx++ {
			pos := basePos + tIdx
			copy(draftK[tIdx*kvWidth:(tIdx+1)*kvWidth], afmoeTestBF16Vec(pos+90001, kvWidth))
			copy(draftV[tIdx*kvWidth:(tIdx+1)*kvWidth], afmoeTestBF16Vec(pos+190001, kvWidth))
		}

		// Write all 8 draft tokens with undo logging into ringDraft.
		if err := ringDraft.WriteWithUndo(basePos, draftK, draftV, draftTokens); err != nil {
			t.Fatalf("basePos=%d WriteWithUndo: %v", basePos, err)
		}

		// Verify that before rollback, slots for rejected tokens [accepted, draftTokens)
		// have indeed overwritten the ring buffer.
		overwrittenSlot := (basePos + accepted) % window
		if ringDraft.Keys[overwrittenSlot*kvWidth] == ringClean.Keys[overwrittenSlot*kvWidth] {
			t.Fatalf("basePos=%d slot %d was not modified by speculative draft write", basePos, overwrittenSlot)
		}

		// Roll back the 5 rejected tokens (accept 3, rollback 5).
		if err := ringDraft.RollbackUndo(basePos, accepted, draftTokens); err != nil {
			t.Fatalf("basePos=%d RollbackUndo: %v", basePos, err)
		}

		// In ringClean, write ONLY the 3 accepted tokens and never draft the 5 rejected tokens.
		for tIdx := 0; tIdx < accepted; tIdx++ {
			pos := basePos + tIdx
			kRow := draftK[tIdx*kvWidth : (tIdx+1)*kvWidth]
			vRow := draftV[tIdx*kvWidth : (tIdx+1)*kvWidth]
			if err := ringClean.Write(pos, kRow, vRow); err != nil {
				t.Fatal(err)
			}
		}

		// The entire 2048-row Keys and Values buffers must be 100% bit-identical.
		checkAfmoeAttentionValues(t, ringDraft.Keys, ringClean.Keys)
		checkAfmoeAttentionValues(t, ringDraft.Values, ringClean.Values)

		// Decode attention at the last accepted token (basePos + accepted - 1)
		// must also be 100% bit-identical.
		lastAcceptedPos := basePos + accepted - 1
		q := afmoeTestBF16Vec(lastAcceptedPos+300001, s.Heads*s.HeadDim)
		gotAttn, err := ringDraft.DecodeAttentionOnline(q, lastAcceptedPos)
		if err != nil {
			t.Fatal(err)
		}
		wantAttn, err := ringClean.DecodeAttentionOnline(q, lastAcceptedPos)
		if err != nil {
			t.Fatal(err)
		}
		checkAfmoeAttentionValues(t, gotAttn, wantAttn)
	}
}

func TestAfmoeLongContextOnlineSoftmaxAttention(t *testing.T) {
	s := afmoeAttentionShape{Heads: 4, KVHeads: 1, HeadDim: 8}
	kvWidth := s.KVHeads * s.HeadDim

	for _, contextLen := range []int{16384, 32768} {
		pos := contextLen - 1
		keys := make([]float32, contextLen*kvWidth)
		vals := make([]float32, contextLen*kvWidth)
		for tIdx := 0; tIdx < contextLen; tIdx++ {
			for d := 0; d < kvWidth; d++ {
				keys[tIdx*kvWidth+d] = afmoeBF16(float32(math.Sin(float64(tIdx*7+d*3))) * 0.5)
				vals[tIdx*kvWidth+d] = afmoeBF16(float32(math.Cos(float64(tIdx*5-d*11))) * 0.5)
			}
		}
		q := afmoeTestBF16Vec(contextLen+77, s.Heads*s.HeadDim)

		gotOnline, err := AfmoeAttentionDecodeOnlineRing(q, keys, vals, s, pos, 0, contextLen)
		if err != nil {
			t.Fatalf("context=%d AfmoeAttentionDecodeOnlineRing: %v", contextLen, err)
		}
		wantTwoPass, err := afmoeAttentionDecode(q, keys, vals, s, pos, 0)
		if err != nil {
			t.Fatalf("context=%d afmoeAttentionDecode: %v", contextLen, err)
		}
		if len(gotOnline) != len(wantTwoPass) {
			t.Fatalf("context=%d length %d, want %d", contextLen, len(gotOnline), len(wantTwoPass))
		}
		for i := range gotOnline {
			if !afmoeFinite(gotOnline[i]) {
				t.Fatalf("context=%d non-finite output[%d] = %v", contextLen, i, gotOnline[i])
			}
			diff := math.Abs(float64(gotOnline[i] - wantTwoPass[i]))
			if diff > 1e-2 {
				t.Fatalf("context=%d output[%d] = %g, two-pass reference %g (diff %g > 1e-2)", contextLen, i, gotOnline[i], wantTwoPass[i], diff)
			}
		}
	}
}

func TestAfmoeLongContextPlanMemoryReduction(t *testing.T) {
	// Verify AFMoE long-context KV cache plans at 16K, 32K, and 128K (131,072).
	for _, tc := range []struct {
		layers        int
		context       int
		minSavingFrac float64
	}{
		{32, 16384, 0.65},
		{32, 32768, 0.70},
		{32, 131072, 0.73},
		{48, 32768, 0.70},
		{48, 131072, 0.73},
	} {
		plan, err := NewAfmoeLongContextPlanForLayout(
			tc.layers,
			AfmoeDefaultSlidingWindow,
			AfmoeDefaultGlobalEveryN,
			32, 4, 128,
			tc.context,
			AfmoeDefaultSpeculativeDraft,
		)
		if err != nil {
			t.Fatalf("layers=%d context=%d: %v", tc.layers, tc.context, err)
		}
		if plan.SlidingLayers != tc.layers*3/4 || plan.FullLayers != tc.layers/4 {
			t.Fatalf("layers=%d sliding/full = %d/%d, want %d/%d",
				tc.layers, plan.SlidingLayers, plan.FullLayers, tc.layers*3/4, tc.layers/4)
		}
		if plan.SharedMemBytes != AfmoeRingOnlineSharedBytes {
			t.Fatalf("SharedMemBytes = %d, want %d (1 KiB)", plan.SharedMemBytes, AfmoeRingOnlineSharedBytes)
		}
		if !plan.BaselineOverflowsSharedMem() {
			t.Fatalf("context=%d expected baseline shared memory (%d B) to overflow 48 KiB", tc.context, plan.BaselineSharedMemBytes)
		}
		if plan.SavingsFraction < tc.minSavingFrac {
			t.Fatalf("layers=%d context=%d savings = %.4f, want >= %.4f (flat=%d ring=%d)",
				tc.layers, tc.context, plan.SavingsFraction, tc.minSavingFrac, plan.FlatTotalBytes, plan.RingTotalBytes)
		}
		for i, l := range plan.Layers {
			wantSliding := (i+1)%4 != 0
			if l.Sliding != wantSliding {
				t.Fatalf("layer %d sliding = %v, want %v", i, l.Sliding, wantSliding)
			}
			if wantSliding {
				if l.CapRows != AfmoeDefaultSlidingWindow || l.UndoRows != AfmoeDefaultSpeculativeDraft {
					t.Fatalf("sliding layer %d CapRows=%d UndoRows=%d", i, l.CapRows, l.UndoRows)
				}
				slot, err := plan.PhysicalSlot(i, tc.context-1)
				if err != nil || slot != (tc.context-1)%AfmoeDefaultSlidingWindow {
					t.Fatalf("sliding layer %d PhysicalSlot = %d, %v", i, slot, err)
				}
				start, count, err := plan.WindowSpan(i, tc.context-1)
				if err != nil || count != AfmoeDefaultSlidingWindow || start != tc.context-AfmoeDefaultSlidingWindow {
					t.Fatalf("sliding layer %d WindowSpan = (%d, %d), %v", i, start, count, err)
				}
			} else {
				if l.CapRows != tc.context || l.UndoRows != 0 {
					t.Fatalf("full layer %d CapRows=%d UndoRows=%d", i, l.CapRows, l.UndoRows)
				}
				start, count, err := plan.WindowSpan(i, tc.context-1)
				if err != nil || start != 0 || count != tc.context {
					t.Fatalf("full layer %d WindowSpan = (%d, %d), %v", i, start, count, err)
				}
			}
		}
	}
}

func TestAfmoeKVRingModuleAndLaunchContracts(t *testing.T) {
	for _, wantKernel := range []string{
		"afmoe_kv_ring_write_with_undo",
		"afmoe_kv_ring_rollback_undo",
		"afmoe_attention_decode_ring_at",
	} {
		if !strings.Contains(afmoeKVRingCUDA, wantKernel) {
			t.Fatalf("afmoe_kv_ring.cu missing kernel %q", wantKernel)
		}
	}

	// Verify lookupAfmoeKVRingModule cleanup and failed-unload retention.
	lookupErr, unloadErr := errors.New("lookup failed"), errors.New("unload failed")
	for _, failUnload := range []bool{false, true} {
		calls, unloads := 0, 0
		m, err := lookupAfmoeKVRingModule(driver.Module(17), func(string) (driver.Function, error) {
			calls++
			if calls == 2 {
				return 0, lookupErr
			}
			return driver.Function(calls + 10), nil
		}, func(*driver.Module) error {
			unloads++
			if failUnload {
				return unloadErr
			}
			return nil
		})
		if !errors.Is(err, lookupErr) || calls != 2 || unloads != 1 {
			t.Fatalf("lookup cleanup err=%v calls=%d unloads=%d", err, calls, unloads)
		}
		if failUnload {
			if !errors.Is(err, unloadErr) || m == nil || m.mod != 17 {
				t.Fatalf("failed unload lost module owner: %v, %v", m, err)
			}
			if err := m.close(func(*driver.Module) error { unloads++; return nil }); err != nil || m.mod != 0 {
				t.Fatalf("retry close: %v, mod=%d", err, m.mod)
			}
		} else if m != nil {
			t.Fatalf("retained unloaded module: %v", m)
		}
	}

	// Verify GPU launch descriptors for write_with_undo, rollback_undo, and
	// 128K decode_ring_at with fixed 1 KiB shared memory.
	m := &afmoeKVRingModule{
		mod:           1,
		writeWithUndo: 2,
		rollbackUndo:  3,
		decodeRingAt:  4,
	}
	s := afmoeAttentionShape{Heads: 32, KVHeads: 4, HeadDim: 128}
	kvWidth := s.KVHeads * s.HeadDim
	window := AfmoeDefaultSlidingWindow
	draft := AfmoeDefaultSpeculativeDraft

	ringK := afmoeCoreTestSlice[float32](t, 0x100000, window*kvWidth)
	ringV := afmoeCoreTestSlice[float32](t, 0x800000, window*kvWidth)
	undoK := afmoeCoreTestSlice[float32](t, 0xf00000, draft*kvWidth)
	undoV := afmoeCoreTestSlice[float32](t, 0xf40000, draft*kvWidth)
	newK := afmoeCoreTestSlice[float32](t, 0xf80000, draft*kvWidth)
	newV := afmoeCoreTestSlice[float32](t, 0xfc0000, draft*kvWidth)

	var gotArgs []any
	emit := func(_ *cudalaunch.Launcher, a ...any) error {
		gotArgs = a
		return nil
	}

	if err := m.emitWriteWithUndo(ringK, ringV, undoK, undoV, newK, newV, 2046, draft, window, kvWidth, emit); err != nil {
		t.Fatalf("emitWriteWithUndo: %v", err)
	}
	if len(gotArgs) != 10 || gotArgs[6] != int32(2046) || gotArgs[7] != int32(draft) || gotArgs[8] != int32(window) {
		t.Fatalf("emitWriteWithUndo args: %v", gotArgs)
	}

	if err := m.emitRollbackUndo(ringK, ringV, undoK, undoV, 2046, 3, draft, window, kvWidth, emit); err != nil {
		t.Fatalf("emitRollbackUndo: %v", err)
	}
	if len(gotArgs) != 9 || gotArgs[4] != int32(2046) || gotArgs[5] != int32(3) || gotArgs[6] != int32(draft) {
		t.Fatalf("emitRollbackUndo args: %v", gotArgs)
	}

	q := afmoeCoreTestSlice[float32](t, 0x10000, s.Heads*s.HeadDim)
	out := afmoeCoreTestSlice[float32](t, 0x20000, s.Heads*s.HeadDim)
	stepState2 := afmoeCoreTestSlice[int32](t, 0x30000, 2) // [step_token, step_pos]

	// 128K (131,072) sliding layer with 2048-row ring buffer:
	if err := m.emitDecodeRingAt(q, ringK, ringV, out, stepState2, AfmoeMaxLongContext, window, s, window, emit); err != nil {
		t.Fatalf("emitDecodeRingAt 128K sliding: %v", err)
	}
	if len(gotArgs) != 12 || gotArgs[5] != int32(1) || gotArgs[6] != int32(AfmoeMaxLongContext) || gotArgs[7] != int32(window) {
		t.Fatalf("emitDecodeRingAt 128K sliding args: %v", gotArgs)
	}

	// 128K (131,072) full-attention layer with 131,072 rows and fixed 1 KiB shared memory:
	fullK := afmoeCoreTestSlice[float32](t, 0x10000000, AfmoeMaxLongContext*kvWidth)
	fullV := afmoeCoreTestSlice[float32](t, 0x30000000, AfmoeMaxLongContext*kvWidth)
	stepPos1 := afmoeCoreTestSlice[int32](t, 0x30000, 1) // [step_pos]
	if err := m.emitDecodeRingAt(q, fullK, fullV, out, stepPos1, AfmoeMaxLongContext, AfmoeMaxLongContext, s, 0, emit); err != nil {
		t.Fatalf("emitDecodeRingAt 128K full: %v", err)
	}
	if len(gotArgs) != 12 || gotArgs[5] != int32(0) || gotArgs[6] != int32(AfmoeMaxLongContext) || gotArgs[7] != int32(AfmoeMaxLongContext) {
		t.Fatalf("emitDecodeRingAt 128K full args: %v", gotArgs)
	}

	badEmit := func(*cudalaunch.Launcher, ...any) error {
		t.Fatal("invalid launch reached emitter")
		return nil
	}
	for _, tc := range []struct {
		name string
		call func() error
	}{
		{"write draft exceeds window", func() error {
			return m.emitWriteWithUndo(ringK, ringV, undoK, undoV, newK, newV, 0, window+1, window, kvWidth, badEmit)
		}},
		{"rollback accepted >= draft", func() error {
			return m.emitRollbackUndo(ringK, ringV, undoK, undoV, 0, draft, draft, window, kvWidth, badEmit)
		}},
		{"decode invalid stepState len", func() error {
			badState := afmoeCoreTestSlice[int32](t, 0x30000, 3)
			return m.emitDecodeRingAt(q, ringK, ringV, out, badState, AfmoeMaxLongContext, window, s, window, badEmit)
		}},
		{"decode full layer undersized capRows", func() error {
			return m.emitDecodeRingAt(q, ringK, ringV, out, stepState2, AfmoeMaxLongContext, window, s, 0, badEmit)
		}},
		{"decode buffer overlap", func() error {
			overlapPos := afmoeCoreTestSlice[int32](t, 0x10000, 1)
			return m.emitDecodeRingAt(q, ringK, ringV, out, overlapPos, AfmoeMaxLongContext, window, s, window, badEmit)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.call(); err == nil {
				t.Fatal("accepted invalid ring launch")
			}
		})
	}
}
