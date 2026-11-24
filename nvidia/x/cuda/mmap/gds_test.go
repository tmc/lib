package mmap

import (
	"bytes"
	"context"
	"errors"
	"runtime"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

type fakeBatchFiles struct {
	*fakeFiles
	batches   [][]BatchRead
	failBatch int // 1-based batch index to fail, 0 = none
	batchErr  error
}

func (d *fakeBatchFiles) ReadBatch(ctx context.Context, ops []BatchRead) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	d.batches = append(d.batches, slices.Clone(ops))
	if d.failBatch > 0 && len(d.batches) == d.failBatch {
		if d.batchErr != nil {
			return d.batchErr
		}
		return errors.New("injected batch read error")
	}
	for _, op := range ops {
		ff, ok := op.File.(*fakeDeviceFile)
		if !ok {
			return errors.New("unexpected DeviceFile type")
		}
		if _, err := ff.f.ReadAt(d.mem[op.Dst:op.Dst+op.Len], op.Off); err != nil {
			return err
		}
		d.t.DirectReads += d.direct
		d.t.CompatReads += d.compat
	}
	return nil
}

func TestCuFileBatch(t *testing.T) {
	data := pattern(11, 32*1024)
	f := writeTemp(t, "batch.bin", data)
	ranges := []Range{
		{Name: "r0", File: f, Offset: 0, Len: 12 * 1024, Dst: 0},
		{Name: "r1", File: f, Offset: 16 * 1024, Len: 12 * 1024, Dst: 16 * 1024},
	}

	t.Run("batches ops according to BatchSize and Chunk", func(t *testing.T) {
		dev := &fakeBatchFiles{
			fakeFiles: &fakeFiles{
				fakeDevice: newFake(len(data)),
				direct:     1,
				t:          Transport{Counted: true, DirectPossible: true, Detail: "fake-gds"},
			},
		}
		var progress []int
		res, err := Load(context.Background(), dev, ranges, Options{
			Backend:      CuFile,
			Chunk:        4096,
			BatchSize:    2,
			StrictDirect: true,
			Progress:     func(i int, _ Range) { progress = append(progress, i) },
		})
		if err != nil {
			t.Fatalf("Load failed: %v", err)
		}
		if res.Mode != "cufile gds" || !res.Verified {
			t.Fatalf("res = %+v, want cufile gds verified", res)
		}
		// 24 KiB / 4 KiB = 6 ops, BatchSize 2 => 3 batches of 2 ops each.
		if len(dev.batches) != 3 {
			t.Fatalf("batch count = %d, want 3", len(dev.batches))
		}
		for i, b := range dev.batches {
			if len(b) != 2 {
				t.Errorf("batch %d had %d ops, want 2", i, len(b))
			}
		}
		if !slices.Equal(progress, []int{0, 1}) {
			t.Errorf("progress = %v, want [0 1]", progress)
		}
		if !bytes.Equal(dev.mem[:12*1024], data[:12*1024]) || !bytes.Equal(dev.mem[16*1024:28*1024], data[16*1024:28*1024]) {
			t.Fatal("device memory mismatch")
		}
		if dev.opens != 1 || dev.closes != 1 {
			t.Errorf("opens=%d closes=%d, want 1, 1", dev.opens, dev.closes)
		}
	})

	t.Run("batch error closes opened handles", func(t *testing.T) {
		dev := &fakeBatchFiles{
			fakeFiles: &fakeFiles{
				fakeDevice: newFake(len(data)),
				direct:     1,
				t:          Transport{Counted: true, DirectPossible: true},
			},
			failBatch: 2,
		}
		_, err := Load(context.Background(), dev, ranges, Options{
			Backend:   CuFile,
			Chunk:     4096,
			BatchSize: 2,
		})
		if err == nil {
			t.Fatal("expected error from failing batch")
		}
		if dev.opens != dev.closes {
			t.Fatalf("handle leak: opens=%d closes=%d", dev.opens, dev.closes)
		}
	})

	t.Run("cancelled context stops before batch submit", func(t *testing.T) {
		dev := &fakeBatchFiles{
			fakeFiles: &fakeFiles{
				fakeDevice: newFake(len(data)),
				direct:     1,
				t:          Transport{Counted: true, DirectPossible: true},
			},
		}
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := Load(ctx, dev, ranges, Options{
			Backend:   CuFile,
			Chunk:     4096,
			BatchSize: 2,
		})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("err = %v, want context.Canceled", err)
		}
		if len(dev.batches) != 0 {
			t.Fatalf("submitted %d batches on cancelled ctx, want 0", len(dev.batches))
		}
		if dev.opens != dev.closes {
			t.Fatalf("handle leak on cancel: opens=%d closes=%d", dev.opens, dev.closes)
		}
	})

	t.Run("negative BatchSize rejected", func(t *testing.T) {
		dev := &fakeBatchFiles{fakeFiles: &fakeFiles{fakeDevice: newFake(len(data))}}
		if _, err := Load(context.Background(), dev, ranges, Options{Backend: CuFile, BatchSize: -1}); err == nil {
			t.Fatal("expected error for negative BatchSize")
		}
	})
}

func TestCuFileStrictDirect(t *testing.T) {
	data := pattern(12, 8192)
	f := writeTemp(t, "strict.bin", data)
	ranges := []Range{{Name: "w", File: f, Offset: 0, Len: 8192, Dst: 0}}

	t.Run("refuses compat POSIX fallback with cuda.ErrUnsupported", func(t *testing.T) {
		dev := &fakeFiles{
			fakeDevice: newFake(len(data)),
			direct:     0,
			compat:     1,
			t:          Transport{Counted: true, DirectPossible: true, Detail: "posix-fallback"},
		}
		_, err := Load(context.Background(), dev, ranges, Options{
			Backend:      CuFile,
			StrictDirect: true,
		})
		if !errors.Is(err, cuda.ErrUnsupported) {
			t.Fatalf("Load(StrictDirect) err = %v, want errors.Is(_, cuda.ErrUnsupported)", err)
		}
	})

	t.Run("refuses no direct path before reading", func(t *testing.T) {
		dev := &fakeFiles{
			fakeDevice: newFake(len(data)),
			compat:     1,
			t:          Transport{Counted: true, DirectPossible: false, Detail: "no-nvfs"},
		}
		_, err := Load(context.Background(), dev, ranges, Options{
			Backend:      CuFile,
			StrictDirect: true,
		})
		if !errors.Is(err, cuda.ErrUnsupported) {
			t.Fatalf("Load(StrictDirect, !DirectPossible) err = %v, want cuda.ErrUnsupported", err)
		}
		if dev.opens != 0 {
			t.Fatalf("opened %d files despite !DirectPossible, want 0", dev.opens)
		}
	})

	t.Run("accepts pure gds reads", func(t *testing.T) {
		dev := &fakeFiles{
			fakeDevice: newFake(len(data)),
			direct:     1,
			compat:     0,
			t:          Transport{Counted: true, DirectPossible: true, Detail: "nvfs-ok"},
		}
		res, err := Load(context.Background(), dev, ranges, Options{
			Backend:      CuFile,
			StrictDirect: true,
		})
		if err != nil {
			t.Fatalf("Load(StrictDirect, gds) failed: %v", err)
		}
		if res.Mode != "cufile gds" {
			t.Fatalf("res.Mode = %q, want cufile gds", res.Mode)
		}
	})
}

func TestProbeGDS(t *testing.T) {
	t.Run("probeGDSResult classifies openErr, no direct path, and direct path", func(t *testing.T) {
		if _, err := probeGDSResult(Transport{}, errors.New("libcufile.so not found")); !errors.Is(err, cuda.ErrHardwarePending) {
			t.Fatalf("openErr -> %v, want cuda.ErrHardwarePending", err)
		}
		if _, err := probeGDSResult(Transport{DirectPossible: false, Detail: "nvidia-fs 0.0"}, nil); !errors.Is(err, cuda.ErrUnsupported) {
			t.Fatalf("!DirectPossible -> %v, want cuda.ErrUnsupported", err)
		}
		tr, err := probeGDSResult(Transport{DirectPossible: true, Detail: "nvidia-fs 2.20"}, nil)
		if err != nil || !tr.DirectPossible {
			t.Fatalf("DirectPossible -> (%+v, %v), want direct, nil", tr, err)
		}
	})

	t.Run("host ProbeGDS returns expected sentinel", func(t *testing.T) {
		_, err := ProbeGDS()
		if runtime.GOOS != "linux" {
			if !errors.Is(err, cuda.ErrUnsupported) {
				t.Fatalf("ProbeGDS on %s = %v, want cuda.ErrUnsupported", runtime.GOOS, err)
			}
		} else if err != nil && !errors.Is(err, cuda.ErrUnsupported) && !errors.Is(err, cuda.ErrHardwarePending) {
			t.Fatalf("ProbeGDS on linux = %v, want nil, ErrUnsupported, or ErrHardwarePending", err)
		}
	})
}
