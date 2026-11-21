package diag

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// Write validates and writes a capture as JSON, including allocation contents.
func (l *ReproLaunch) Write(w io.Writer) error {
	if err := l.Validate(); err != nil {
		return err
	}
	return json.NewEncoder(w).Encode(l)
}

// Read reads a capture with an explicit encoded byte limit. Use captures from
// trusted producers only: replay executes their native GPU code.
func Read(r io.Reader, limit int64) (*ReproLaunch, error) {
	if limit <= 0 || limit == int64(^uint64(0)>>1) {
		return nil, fmt.Errorf("cudarepro: invalid read limit")
	}
	b, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(b)) > limit {
		return nil, fmt.Errorf("cudarepro: capture exceeds read limit")
	}
	var l ReproLaunch
	if err := json.Unmarshal(b, &l); err != nil {
		return nil, err
	}
	return &l, l.Validate()
}

// Replay runs an isolated launch on fresh allocations and returns each buffer
// argument's output bytes. before, when nonnil, receives relocated addresses
// before submission; save that record to attribute a sanitizer report from this
// replay. It must not mutate the record. Aliases retain their original offsets.
// Replay does not recreate concurrent work, mutable globals or external state.
func (l *ReproLaunch) Replay(dev *cuda.Device, before func(*ReproLaunch) error) (result map[string][]byte, err error) {
	if l != nil && l.Artifact != nil {
		captured := *l
		artifact := *l.Artifact
		captured.Artifact = &artifact
		l = &captured
	}
	if err := l.Validate(); err != nil {
		return nil, err
	}
	data := make([][]byte, len(l.Allocations))
	for i, b := range l.Allocations {
		data[i] = b.Data
	}
	after, err := l.launch(dev, data, 0, before)
	if err != nil {
		return nil, err
	}
	result = make(map[string][]byte)
	for _, a := range l.Arguments {
		if !a.Buffer {
			continue
		}
		out := make([]byte, int(a.Size))
		if a.Size != 0 {
			j := l.allocation(a.Address, a.Size)
			offset := int(a.Address - l.Allocations[j].Address)
			copy(out, after[j][offset:])
		}
		result[a.Name] = out
	}
	return result, nil
}

// launch runs l once on fresh allocations initialized from data and returns
// every allocation's contents after the launch completes. data holds one
// slice per allocation: guard bytes, the allocation's own bytes, and guard
// more bytes, so a store just outside an allocation lands in memory that
// is compared rather than in allocator padding. l must be valid.
func (l *ReproLaunch) launch(dev *cuda.Device, data [][]byte, guard int, before func(*ReproLaunch) error) (after [][]byte, err error) {
	if dev == nil {
		return nil, fmt.Errorf("cudarepro: nil device")
	}
	if len(data) != len(l.Allocations) {
		return nil, fmt.Errorf("cudarepro: %d initial allocations, want %d", len(data), len(l.Allocations))
	}
	if guard < 0 {
		return nil, fmt.Errorf("cudarepro: negative guard")
	}
	for i, b := range l.Allocations {
		if len(data[i]) != len(b.Data)+2*guard {
			return nil, fmt.Errorf("cudarepro: initial allocation %d has %d bytes, want %d", i, len(data[i]), len(b.Data)+2*guard)
		}
	}
	// Supported hosts and CUDA scalar argument ABI are little-endian, 64-bit.
	if unsafe.Sizeof(uintptr(0)) != 8 {
		return nil, fmt.Errorf("cudarepro: replay requires a 64-bit host")
	}
	raw, err := l.Artifact.Load(dev)
	if err != nil {
		if raw != 0 {
			err = errors.Join(err, dev.WithContext(raw.Close))
		}
		return nil, err
	}
	mod, err := cuda.OwnModule(dev, raw)
	if err != nil {
		return nil, errors.Join(err, dev.WithContext(raw.Close))
	}
	defer func() { err = errors.Join(err, mod.Close()) }()
	kernel, err := mod.Function(l.Artifact.EntryPoint())
	if err != nil {
		return nil, err
	}

	err = dev.WithContext(func() error {
		f, err := raw.Function(l.Artifact.EntryPoint())
		if err != nil {
			return err
		}
		for i, a := range l.Arguments {
			_, size, err := f.ParamInfo(uint(i))
			if err != nil {
				return err
			}
			got := len(a.Value)
			if a.Buffer {
				got = 8
			}
			if size != uint(got) {
				return fmt.Errorf("cudarepro: argument %s has %d bytes, artifact requires %d", a.Name, got, size)
			}
		}

		return nil
	})
	if err != nil {
		return nil, err
	}
	stream, err := dev.NewStream()
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, stream.Close()) }()
	buffers := make([]cuda.Slice[byte], len(l.Allocations))
	defer func() {
		for _, b := range buffers {
			err = errors.Join(err, b.Close())
		}
	}()
	defer func() { err = errors.Join(err, stream.Synchronize(context.Background())) }()
	relocated := *l
	relocated.Arguments = append([]Argument(nil), l.Arguments...)
	relocated.Allocations = append([]ReproAllocation(nil), l.Allocations...)
	relocated.Stream = uint64(stream.Raw())
	for i := range l.Allocations {
		buffers[i], err = cuda.Alloc[byte](dev, len(data[i]))
		if err != nil {
			return nil, err
		}
		if err = buffers[i].CopyFromHost(data[i]); err != nil {
			return nil, err
		}
		relocated.Allocations[i].Address = uint64(buffers[i].Ptr()) + uint64(guard)
	}
	values := make([][]byte, len(l.Arguments))
	ptrs := make([]unsafe.Pointer, len(values))
	for i, a := range l.Arguments {
		if a.Buffer {
			address := uint64(0)
			if a.Address != 0 {
				j := l.allocation(a.Address, a.Size)
				address = uint64(buffers[j].Ptr()) + uint64(guard) + (a.Address - l.Allocations[j].Address)
			}
			relocated.Arguments[i].Address = address
			values[i] = make([]byte, 8)
			binary.LittleEndian.PutUint64(values[i], address)
		} else {
			values[i] = append([]byte(nil), a.Value...)
		}
		ptrs[i] = unsafe.Pointer(&values[i][0])
	}
	if before != nil {
		if err := before(&relocated); err != nil {
			return nil, err
		}
	}
	if err = stream.WithHandle(func(h driver.Stream) error { return kernel.LaunchRaw(l.Grid, l.Block, l.SharedBytes, h, ptrs) }); err != nil {
		return nil, err
	}
	if err = stream.Synchronize(context.Background()); err != nil {
		return nil, err
	}
	after = make([][]byte, len(buffers))
	for i, b := range buffers {
		after[i] = make([]byte, len(data[i]))
		if err = b.CopyToHost(after[i]); err != nil {
			return nil, err
		}
	}
	return after, nil
}
