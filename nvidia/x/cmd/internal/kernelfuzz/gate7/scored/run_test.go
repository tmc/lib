package scored

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/launchjoin"
)

var (
	testGrid   = [3]uint32{2, 1, 1}
	testBlock  = [3]uint32{32, 1, 1}
	testDigest = strings.Repeat("b", 64)
)

func testKey(ordinal uint64, in experiment.Input) launchjoin.Key {
	return launchjoin.Key{
		Kernel: "gate7_scored_arithmetic", Grid: testGrid, Block: testBlock,
		Ordinal: ordinal, InputSHA256: fmt.Sprintf("%x", sha256.Sum256([]byte{in.Variant, byte(in.Value)})),
	}
}

type fakeWorker struct {
	ready     Ready
	readied   bool
	launches  uint64
	wrongKey  bool
	finishErr error
	aborted   bool
	done      bool
}

func (f *fakeWorker) Ready(context.Context) (Ready, error) { f.readied = true; return f.ready, nil }

func (f *fakeWorker) Launch(_ context.Context, ordinal uint64, in experiment.Input) (Reply, error) {
	f.launches++
	key := testKey(ordinal, in)
	if f.wrongKey {
		key.InputSHA256 = testDigest
	}
	reply := Reply{Key: key, Role: f.ready.Role, Nonce: f.ready.Nonce, Output: in.Reference()}
	if f.ready.Role == launchjoin.RouteA {
		reply.Accesses = 64
	} else {
		reply.Blocks = []uint16{1, uint16(in.Variant + 2)}
		reply.SnapshotSHA256 = testDigest
	}
	return reply, nil
}

func (f *fakeWorker) Finish(_ context.Context, n uint64) error {
	if n != f.launches {
		return fmt.Errorf("count %d differs from launches %d", n, f.launches)
	}
	f.done = f.finishErr == nil
	return f.finishErr
}

func (f *fakeWorker) Abort(context.Context) error {
	f.aborted = true
	return nil
}

func fixture(nonce string) (Config, *fakeWorker, *fakeWorker) {
	cfg := Config{
		Experiment: experiment.Config{Arm: experiment.Constant, Count: 14, Batch: 4, Seed: 31},
		Nonce:      nonce, FixtureSHA256: testDigest, ToolsSHA256: testDigest, PatchSHA256: testDigest, NVBitSHA256: testDigest,
		Kernel: "gate7_scored_arithmetic", Grid: testGrid, Block: testBlock,
	}
	a := Ready{Role: launchjoin.RouteA, Nonce: nonce, FixtureSHA256: testDigest, ToolsSHA256: testDigest, ToolSHA256: testDigest,
		DeviceOrdinal: 0, DeviceName: "NVIDIA GB10", ComputeMajor: 12, ComputeMinor: 1}
	b := a
	b.Role = launchjoin.NVBit
	return cfg, &fakeWorker{ready: a}, &fakeWorker{ready: b}
}

func TestRunSmokeReceiptAndNullWitness(t *testing.T) {
	var witness string
	for _, nonce := range []string{"first", "second"} {
		cfg, a, b := fixture(nonce)
		dir := filepath.Join(t.TempDir(), "arm")
		got, err := RunSmoke(t.Context(), dir, cfg, a, b, testKey)
		if err != nil || !got.Result.Complete || got.Joined != 14 || !a.done || !b.done {
			t.Fatalf("got %+v error %v, child completion %t %t", got, err, a.done, b.done)
		}
		raw, err := os.ReadFile(filepath.Join(dir, "joined.jsonl"))
		if err != nil {
			t.Fatal(err)
		}
		if hash := fmt.Sprintf("%x", sha256.Sum256(raw)); hash != got.WitnessSHA256 {
			t.Fatalf("stored receipt SHA256 %s, want %s", hash, got.WitnessSHA256)
		}
		if witness != "" && witness != got.WitnessSHA256 {
			t.Fatal("identical runs differ in timing-independent witness")
		}
		witness = got.WitnessSHA256
	}
}

func TestRunSmokeRejectsBadKeyBeforeFeedback(t *testing.T) {
	cfg, a, b := fixture("bad")
	b.wrongKey = true
	dir := filepath.Join(t.TempDir(), "arm")
	r, err := RunSmoke(t.Context(), dir, cfg, a, b, testKey)
	if err == nil || !strings.Contains(err.Error(), "NVBit launch identity differs") ||
		r.Result.Complete || r.Result.Attempted != 1 || r.Joined != 0 || !a.aborted || !b.aborted {
		t.Fatalf("receipt %+v error = %v, abort %t %t", r, err, a.aborted, b.aborted)
	}
}

func TestRunSmokeRejectsFailedClose(t *testing.T) {
	cfg, a, b := fixture("close")
	b.finishErr = errors.New("unexpected extra reply")
	r, err := RunSmoke(t.Context(), filepath.Join(t.TempDir(), "arm"), cfg, a, b, testKey)
	if err == nil || !strings.Contains(err.Error(), "unexpected extra reply") ||
		r.Result.Complete || r.Joined != 14 || !a.done || !b.aborted {
		t.Fatalf("receipt %+v error = %v, states %t %t", r, err, a.done, b.aborted)
	}
}

func TestMissingWorkerAbortsSibling(t *testing.T) {
	for _, wrapper := range []bool{false, true} {
		for _, missingRouteA := range []bool{false, true} {
			cfg, a, b := fixture("partial")
			var routeA, nvbit Worker = a, b
			want := a
			if missingRouteA {
				routeA, want = nil, b
			} else {
				nvbit = nil
			}
			var err error
			if wrapper {
				_, err = RunSmoke(t.Context(), filepath.Join(t.TempDir(), "arm"), cfg, routeA, nvbit, testKey)
			} else {
				_, err = Run(t.Context(), cfg, routeA, nvbit, testKey, func(Record) error { return nil })
			}
			if err == nil || !want.aborted || want.readied {
				t.Fatalf("wrapper=%t missingRouteA=%t: error=%v worker=%+v", wrapper, missingRouteA, err, want)
			}
		}
	}
}

func TestRunRefusesZeroGeometryBeforeReady(t *testing.T) {
	for _, grid := range []bool{false, true} {
		cfg, a, b := fixture("geometry")
		if grid {
			cfg.Grid[0] = 0
		} else {
			cfg.Block[2] = 0
		}
		_, err := Run(t.Context(), cfg, a, b, testKey, func(Record) error { return nil })
		if err == nil || !strings.Contains(err.Error(), "zero fixture launch dimension") ||
			a.readied || b.readied || !a.aborted || !b.aborted {
			t.Fatalf("grid=%t error=%v, workers %+v %+v", grid, err, a, b)
		}
	}
}
