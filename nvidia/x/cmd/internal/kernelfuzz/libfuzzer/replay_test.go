package main

import (
	"bytes"
	"context"
	"errors"
	"math"
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// TestDecodeK3TapeRaggedAndBenign verifies that Route C's K3 tape decoder
// maps an empty/zero tape to an exact tile multiple (benign for buggy K3),
// hits all ragged boundary shapes and adversarial float32 classes on mutated
// tapes, and satisfies the FP64 reference oracle on the fixed kernel.
func TestDecodeK3TapeRaggedAndBenign(t *testing.T) {
	t.Parallel()

	zeroIn, err := ReplayK3FixedGo(nil)
	if err != nil {
		t.Fatalf("ReplayK3FixedGo(nil): %v", err)
	}
	if zeroIn.Shape.Rows != 1 || zeroIn.Shape.Cols != K3Tile || len(zeroIn.X)%K3Tile != 0 {
		t.Fatalf("zero tape decoded to rows=%d cols=%d n=%d, want exact tile multiple %d",
			zeroIn.Shape.Rows, zeroIn.Shape.Cols, len(zeroIn.X), K3Tile)
	}

	var sawRagged, sawTail1, sawTail31, sawTail33, sawTail61, sawTail65 bool
	var sawNaN, sawInf, sawNegZero, sawDenorm bool
	for b0 := range 8 {
		for b1 := range 16 {
			// DecodeShape consumes 2 bytes; DecodeFloat32s consumes mode + baseSeed +
			// up to 16 element bytes before drawing special-value indices.
			raw := make([]byte, 48)
			raw[0] = byte(b0)
			raw[1] = byte(b1)
			raw[2] = byte(b0 ^ b1)
			for i := 3; i < len(raw); i++ {
				raw[i] = byte((b0*37 + b1*17 + i*29) & 0xff)
			}
			in, err := ReplayK3FixedGo(raw)
			if err != nil {
				t.Fatalf("ReplayK3FixedGo(%x): %v", raw, err)
			}
			if len(in.X)%K3Tile != 0 {
				sawRagged = true
			}
			switch in.Shape.Cols {
			case 1:
				sawTail1 = true
			case K3Tile - 1:
				sawTail31 = true
			case K3Tile + 1:
				sawTail33 = true
			case 2*K3Tile - 3:
				sawTail61 = true
			case 2*K3Tile + 1:
				sawTail65 = true
			}
			for _, v := range in.X {
				bits := math.Float32bits(v)
				switch {
				case math.IsNaN(float64(v)):
					sawNaN = true
				case math.IsInf(float64(v), 0):
					sawInf = true
				case bits == 0x80000000:
					sawNegZero = true
				case bits&0x7f800000 == 0 && bits&0x007fffff != 0:
					sawDenorm = true
				}
			}
		}
	}

	for name, ok := range map[string]bool{
		"ragged":  sawRagged,
		"cols=1":  sawTail1,
		"cols=31": sawTail31,
		"cols=33": sawTail33,
		"cols=61": sawTail61,
		"cols=65": sawTail65,
		"NaN":     sawNaN,
		"Inf":     sawInf,
		"-0.0":    sawNegZero,
		"denorm":  sawDenorm,
	} {
		if !ok {
			t.Errorf("K3 tape sweep never produced %s", name)
		}
	}
}

// TestCrossEngineReplayK3 verifies that a saved Route C K3 crash artifact (or
// canonical ragged tape when KERNELFUZZ_K3_CRASH is unset) decodes to a ragged
// shape (n%32 != 0, proving why buggy K3 overflows) and passes the fixed K3
// FP64 oracle in Go.
func TestCrossEngineReplayK3(t *testing.T) {
	t.Parallel()

	raw := []byte{0, 1} // rows=1, cols=31 -> ragged tail of 1 element
	if p := os.Getenv("KERNELFUZZ_K3_CRASH"); p != "" {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatalf("read KERNELFUZZ_K3_CRASH %q: %v", p, err)
		}
		raw = b
	}

	in, err := ReplayK3FixedGo(raw)
	if err != nil {
		t.Fatalf("fixed K3 FP64 oracle failed on crash tape (%d bytes): %v", len(raw), err)
	}
	if len(in.X)%K3Tile == 0 {
		t.Fatalf("K3 crash tape decoded to non-ragged n=%d (rows=%d cols=%d); expected n%%%d != 0",
			len(in.X), in.Shape.Rows, in.Shape.Cols, K3Tile)
	}
	t.Logf("K3 crash tape (%d bytes): rows=%d cols=%d n=%d (n%%%d=%d) scale=%g -> fixed FP64 OK",
		len(raw), in.Shape.Rows, in.Shape.Cols, len(in.X), K3Tile, len(in.X)%K3Tile, in.Scale)
}

// TestCrossEngineReplayK1 verifies that a K1 crash tape (from Route C via
// KERNELFUZZ_K1_CRASH, or a canonical trigger tape by default) replays
// deterministically 100/100 times in Go's kernelfuzz.EvalK1 with identical
// FP64 mismatch and ScheduleHash on buggy K1, and passes with 0 hazards on
// fixed K1.
func TestCrossEngineReplayK1(t *testing.T) {
	t.Parallel()

	raw := bytes.Repeat([]byte{1}, 64)
	if p := os.Getenv("KERNELFUZZ_K1_CRASH"); p != "" {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatalf("read KERNELFUZZ_K1_CRASH %q: %v", p, err)
		}
		raw = b
	}

	compile := func(label string, k hostemu.DetKernel) *hostemu.DetWorker {
		ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
		defer cancel()
		w, err := hostemu.CompileDetWorker(ctx, t.TempDir(), k)
		if errors.Is(err, hostemu.ErrNoCompiler) {
			t.Skip(err)
		}
		if err != nil {
			t.Fatalf("CompileDetWorker(%s): %v", label, err)
		}
		t.Cleanup(func() { _ = w.Close() })
		return w
	}

	wBug := compile("k1 buggy", kernelfuzz.K1DetKernel(false, 4096, true))
	wFix := compile("k1 fixed", kernelfuzz.K1DetKernel(true, 4096, true))

	first, err := kernelfuzz.EvalK1(context.Background(), wBug, K1DefaultConfig, raw)
	if err != nil {
		t.Fatalf("EvalK1(buggy): %v", err)
	}
	if first.FP64Err == nil {
		t.Fatalf("K1 crash tape (%d bytes, hash=%#x) did not fail FP64 oracle in Go replay",
			len(raw), first.ScheduleHash)
	}

	for i := range 100 {
		rep, err := kernelfuzz.EvalK1(context.Background(), wBug, K1DefaultConfig, raw)
		if err != nil {
			t.Fatalf("replay %d: %v", i, err)
		}
		if rep.FP64Err == nil || rep.FP64Err.Error() != first.FP64Err.Error() || rep.ScheduleHash != first.ScheduleHash {
			t.Fatalf("replay %d diverged: err=%v hash=%#x, want err=%v hash=%#x",
				i, rep.FP64Err, rep.ScheduleHash, first.FP64Err, first.ScheduleHash)
		}
	}

	fixOut, err := kernelfuzz.EvalK1(context.Background(), wFix, K1DefaultConfig, raw)
	if err != nil {
		t.Fatalf("EvalK1(fixed): %v", err)
	}
	if fixOut.FP64Err != nil {
		t.Fatalf("fixed K1 failed FP64 on crash tape: %v", fixOut.FP64Err)
	}
	if len(fixOut.Hazards) != 0 {
		t.Fatalf("fixed K1 reported hazards on crash tape: %+v", fixOut.Hazards)
	}
	t.Logf("K1 crash tape (%d bytes): 100/100 deterministic Go replay hash=%#x err=%v; fixed K1 OK (0 hazards)",
		len(raw), first.ScheduleHash, first.FP64Err)
}
