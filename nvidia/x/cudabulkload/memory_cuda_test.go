package cudabulkload

import (
	"bytes"
	"context"
	"errors"
	"os"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudatest"
)

// flipping is a Memory that corrupts one device byte after the copy that
// covers it, as a transfer that reports success and delivers other bytes.
type flipping struct {
	*Memory
	at int64
}

type flipped struct {
	Pending
	f      flipping
	n, off int64
}

func (f flipping) Write(b Buffer, n int, off int64) (Pending, error) {
	p, err := f.Memory.Write(b, n, off)
	if err != nil {
		return nil, err
	}
	return flipped{p, f, int64(n), off}, nil
}

func (p flipped) Wait() error {
	if err := p.Pending.Wait(); err != nil || p.f.at < p.off || p.f.at >= p.off+p.n {
		return err
	}
	var one [1]byte
	if _, err := p.f.ReadAt(one[:], p.f.at); err != nil {
		return err
	}
	one[0] ^= 0x80
	return p.f.dst.Slice(int(p.f.at), int(p.f.at)+1).CopyFromHost(one[:])
}

// counting is a Memory that counts its live staging buffers.
type counting struct {
	*Memory
	live *atomic.Int64
}

type counted struct {
	Buffer
	live *atomic.Int64
}

func (c counting) AllocBuffer(n int) (Buffer, error) {
	b, err := c.Memory.AllocBuffer(n)
	if err != nil {
		return nil, err
	}
	c.live.Add(1)
	return counted{b, c.live}, nil
}

func (c counting) Write(b Buffer, n int, off int64) (Pending, error) {
	return c.Memory.Write(b.(counted).Buffer, n, off)
}

func (b counted) Free() error {
	b.live.Add(-1)
	return b.Buffer.Free()
}

// TestMemoryCUDA loads a file into device memory with each backend and
// checks the device against the file with its own readback. It skips
// without a CUDA device, and its cufile case skips without libcufile.
func TestMemoryCUDA(t *testing.T) {
	dev := cudatest.RequireDevice(t)
	name, _ := dev.Name()
	const size = 9<<20 + 4321
	data := pattern(30, size)
	// The working directory, not t.TempDir: /tmp is often a memory file
	// system, which refuses O_DIRECT.
	f, err := os.CreateTemp(".", "memory-cuda-*.bin")
	if err != nil {
		t.Fatal(err)
	}
	defer os.Remove(f.Name())
	if _, err := f.Write(data); err != nil {
		t.Fatal(err)
	}
	if err := errors.Join(f.Sync(), f.Close()); err != nil {
		t.Fatal(err)
	}
	ranges := []Range{
		{Name: "tail", File: f.Name(), Offset: 5<<20 + 3, Len: 4<<20 + 4000, Dst: 17},
		{Name: "head", File: f.Name(), Offset: 1, Len: 5 << 20, Dst: 4<<20 + 4200},
	}
	want := make([]byte, size)
	for _, r := range ranges {
		copy(want[r.Dst:], data[r.Offset:r.Offset+r.Len])
	}

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	dst, err := cudamem.Alloc[byte](dev, size)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Free()
	mem, err := NewMemory(dst, stream)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := mem.Close(); err != nil {
			t.Error(err)
		}
	}()
	zero := func(t *testing.T) {
		if err := errors.Join(dst.MemsetAsync(0, stream), stream.Synchronize(nil)); err != nil {
			t.Fatal(err)
		}
	}
	opt := Options{Chunk: 1 << 20, Readers: 3, Buffers: 4}
	for _, backend := range []Backend{Buffered, Direct, CuFile, Mmap} {
		t.Run(string(backend), func(t *testing.T) {
			zero(t)
			opt := opt
			opt.Backend = backend
			res, err := Load(context.Background(), mem, ranges, opt)
			if backend == CuFile && err != nil && strings.Contains(err.Error(), "open cuFile driver") {
				t.Skipf("SKIPPED, NOT VERIFIED: cuFile unavailable on %s: %v", name, err)
			}
			if err != nil {
				t.Fatal(err)
			}
			got := make([]byte, size)
			if err := dst.CopyToHost(got); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, want) {
				t.Fatal("device contents differ from the ranges")
			}
			if _, ok := res.Rate(); !ok || !res.Verified || res.VerifiedBytes != res.Bytes {
				t.Errorf("result = %v", res)
			}
			t.Logf("%s: %s", name, res)
			if res.ModeEvidence != "" {
				t.Logf("mode evidence: %s", res.ModeEvidence)
			}
		})
	}
	t.Run("corrupted copy is caught", func(t *testing.T) {
		zero(t)
		opt := opt
		opt.Backend = Direct
		at := ranges[1].Dst + 3<<20 + 5
		res, err := Load(context.Background(), flipping{mem, at}, ranges, opt)
		var m *MismatchError
		if !errors.As(err, &m) || m.Index != 1 || m.Off != ranges[1].Offset+3<<20+5 || res == nil || res.Verified {
			t.Fatalf("Load = %v, %v; want a mismatch in range 1", res, err)
		}
		t.Logf("%s: %v", name, err)
	})
	t.Run("cancelled", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		opt := opt
		opt.Backend = Direct
		opt.Chunk = 64 << 10
		opt.Progress = func(i int, r Range) { cancel() }
		var live atomic.Int64
		res, err := Load(ctx, counting{mem, &live}, ranges, opt)
		if !errors.Is(err, context.Canceled) || res != nil {
			t.Fatalf("Load = %v, %v; want context.Canceled", res, err)
		}
		if n := live.Load(); n != 0 {
			t.Errorf("%d page-locked buffers not freed after a cancelled load", n)
		}
	})
}
