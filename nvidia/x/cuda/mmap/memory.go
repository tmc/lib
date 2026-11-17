package mmap

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// A Memory is a CUDA device allocation as a load destination. Staging
// buffers are page-locked host memory from [cudamem.AllocHost] and copies
// are [cudamem.Slice.CopyPrefixFromPinnedAsync] on one stream. On Linux a
// Memory is also a [FileDevice] over cuFile.
//
// The zero value is not usable; construct one with [NewMemory].
type Memory struct {
	dst    cuda.Slice[byte]
	stream *cuda.Stream
	dev    *cuda.Device
	cufile cuFileState
}

// NewMemory returns a destination over dst whose copies run on stream. The
// caller keeps ownership of both and calls [Memory.Close] before freeing
// either.
func NewMemory(dst cuda.Slice[byte], stream *cuda.Stream) (*Memory, error) {
	if stream == nil || stream.Device() == nil {
		return nil, errors.New("cudabulkload: nil stream")
	}
	if dst.Len() == 0 {
		return nil, errors.New("cudabulkload: empty destination")
	}
	return &Memory{dst: dst, stream: stream, dev: stream.Device()}, nil
}

// Close waits for the stream and closes the cuFile driver if a load opened
// it. It does not free the destination. Close is safe on a nil or zero Memory
// and idempotent on repeat calls.
func (m *Memory) Close() error {
	if m == nil {
		return nil
	}
	var sErr error
	if m.stream != nil {
		sErr = m.stream.Synchronize(nil)
	}
	return errors.Join(sErr, m.cufile.close())
}

// Size returns the length of the destination in bytes.
func (m *Memory) Size() int64 { return int64(m.dst.Len()) }

// AllocBuffer returns n bytes of page-locked host memory.
func (m *Memory) AllocBuffer(n int) (Buffer, error) {
	var h cuda.HostAllocation[byte]
	err := m.dev.WithContext(func() error {
		var err error
		h, err = cuda.AllocHost[byte](n)
		return err
	})
	if err != nil {
		return nil, err
	}
	return &pinned{m: m, h: h}, nil
}

type pinned struct {
	m *Memory
	h cuda.HostAllocation[byte]
}

func (b *pinned) Bytes() []byte { return b.h.Slice() }
func (b *pinned) Free() error   { return b.m.dev.WithContext(b.h.Close) }

// Write starts an asynchronous copy of the first n bytes of b, which must
// come from AllocBuffer, to offset off.
func (m *Memory) Write(b Buffer, n int, off int64) (Pending, error) {
	p, ok := b.(*pinned)
	if !ok || p.m != m {
		return nil, fmt.Errorf("cudabulkload: buffer %T is not from this Memory", b)
	}
	if off < 0 || n < 0 || off+int64(n) > m.Size() {
		return nil, fmt.Errorf("cudabulkload: write of %d bytes at %d is outside the destination", n, off)
	}
	c, err := m.dst.Slice(int(off), int(off)+n).CopyPrefixFromPinnedAsync(p.h, n, m.stream)
	if c == nil {
		return nil, err
	}
	if err != nil {
		return nil, errors.Join(err, c.Close())
	}
	return completion{c}, nil
}

type completion struct{ c *cuda.Completion }

func (c completion) Wait() error { return c.c.Close() }

// ReadAt copies len(p) bytes at offset off of the destination to p with a
// synchronous device-to-host copy.
func (m *Memory) ReadAt(p []byte, off int64) (int, error) {
	if off < 0 || off+int64(len(p)) > m.Size() {
		return 0, fmt.Errorf("cudabulkload: read of %d bytes at %d is outside the destination", len(p), off)
	}
	if len(p) == 0 {
		return 0, nil
	}
	if err := m.dst.Slice(int(off), int(off)+len(p)).CopyToHost(p); err != nil {
		return 0, err
	}
	return len(p), nil
}
