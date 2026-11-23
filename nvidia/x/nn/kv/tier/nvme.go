package tier

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

const (
	nvmeHeaderBytes = 16
	nvmeMagic       = uint32(0x4B565433) // "KVT3"
)

var (
	// ErrCorruptBlock reports a failed NVMe integrity check (magic mismatch,
	// generation mismatch, CRC32C mismatch, or truncated frame).
	ErrCorruptBlock = errors.New("tier: corrupt NVMe block")

	crc32cTable = crc32.MakeTable(crc32.Castagnoli)
)

// NVMeStore persists fixed-size KV blocks in a single preallocated block-slab
// file using concurrent per-slot [os.File.WriteAt] and [os.File.ReadAt].
//
// Each slot occupies BlockBytes + 16 bytes:
//
//	[0:4]   little-endian magic ("KVT3")
//	[4:12]  little-endian generation
//	[12:16] little-endian Castagnoli CRC32C over [0:12] and [16:16+BlockBytes]
//	[16:]   block payload
//
// Spills are process-local scratch storage removed on [NVMeStore.Close].
type NVMeStore struct {
	dir        string
	path       string
	slots      int
	blockBytes int
	stride     int

	ioMu   sync.RWMutex
	file   *os.File
	closed bool

	bufPool sync.Pool

	writeDelay atomic.Int64
	readDelay  atomic.Int64
	faultMu    sync.RWMutex
	failWrite  func(slot int) error
	failRead   func(slot int) error
}

// NewNVMeStore creates and preallocates a fixed-size block-slab file inside
// dir holding slots blocks of blockBytes each.
func NewNVMeStore(dir string, slots, blockBytes int) (*NVMeStore, error) {
	if dir == "" {
		return nil, errors.New("tier: empty NVMe directory")
	}
	if slots <= 0 {
		return nil, fmt.Errorf("tier: NVMe slots %d must be > 0", slots)
	}
	if blockBytes <= 0 {
		return nil, fmt.Errorf("tier: NVMe block bytes %d must be > 0", blockBytes)
	}
	if blockBytes > (1<<30)-nvmeHeaderBytes {
		return nil, fmt.Errorf("tier: NVMe block bytes %d too large", blockBytes)
	}
	stride := blockBytes + nvmeHeaderBytes
	if int64(slots) > (1<<62)/int64(stride) {
		return nil, errors.New("tier: NVMe slab file size overflows")
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("tier: create NVMe dir: %w", err)
	}
	f, err := os.CreateTemp(dir, "kvtier-*.slab")
	if err != nil {
		return nil, fmt.Errorf("tier: create NVMe slab file: %w", err)
	}
	path := f.Name()
	totalSize := int64(slots) * int64(stride)
	if err := f.Truncate(totalSize); err != nil {
		_ = f.Close()
		_ = os.Remove(path)
		return nil, fmt.Errorf("tier: preallocate NVMe slab (%d bytes): %w", totalSize, err)
	}
	s := &NVMeStore{
		dir:        dir,
		path:       path,
		slots:      slots,
		blockBytes: blockBytes,
		stride:     stride,
		file:       f,
	}
	s.bufPool.New = func() any {
		buf := make([]byte, stride)
		return &buf
	}
	return s, nil
}

// Path returns the filesystem path of the backing slab file.
func (s *NVMeStore) Path() string { return s.path }

// Slots returns the number of NVMe slots in the slab file.
func (s *NVMeStore) Slots() int { return s.slots }

// BlockBytes returns the payload byte size of each block.
func (s *NVMeStore) BlockBytes() int { return s.blockBytes }

// SlotStride returns the on-disk byte stride of each slot (BlockBytes + 16).
func (s *NVMeStore) SlotStride() int { return s.stride }

// SlotOffset returns the byte offset of slot in the backing slab file.
func (s *NVMeStore) SlotOffset(slot int) int64 { return int64(slot) * int64(s.stride) }

// SetDelays configures optional simulated write and read latencies for testing.
func (s *NVMeStore) SetDelays(writeDelay, readDelay time.Duration) {
	s.writeDelay.Store(int64(writeDelay))
	s.readDelay.Store(int64(readDelay))
}

// SetWriteFault configures an optional fault-injection hook for [NVMeStore.WriteSlot].
func (s *NVMeStore) SetWriteFault(fn func(slot int) error) {
	s.faultMu.Lock()
	s.failWrite = fn
	s.faultMu.Unlock()
}

// SetReadFault configures an optional fault-injection hook for [NVMeStore.ReadSlot].
func (s *NVMeStore) SetReadFault(fn func(slot int) error) {
	s.faultMu.Lock()
	s.failRead = fn
	s.faultMu.Unlock()
}

// WriteSlot encodes src with magic, generation, and a Castagnoli CRC32C
// checksum and writes the frame at slot's fixed offset via [os.File.WriteAt].
func (s *NVMeStore) WriteSlot(ctx context.Context, slot int, generation uint64, src []byte) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if slot < 0 || slot >= s.slots {
		return fmt.Errorf("%w: %d", ErrInvalidSlot, slot)
	}
	if len(src) != s.blockBytes {
		return fmt.Errorf("%w: got %d, want %d", ErrBlockSizeMismatch, len(src), s.blockBytes)
	}

	s.ioMu.RLock()
	defer s.ioMu.RUnlock()
	if s.closed {
		return ErrClosed
	}

	if d := time.Duration(s.writeDelay.Load()); d > 0 {
		if err := sleepContext(ctx, d); err != nil {
			return err
		}
	}

	s.faultMu.RLock()
	failFn := s.failWrite
	s.faultMu.RUnlock()
	if failFn != nil {
		if err := failFn(slot); err != nil {
			return err
		}
	}

	bufPtr := s.bufPool.Get().(*[]byte)
	frame := *bufPtr
	defer s.bufPool.Put(bufPtr)

	binary.LittleEndian.PutUint32(frame[0:4], nvmeMagic)
	binary.LittleEndian.PutUint64(frame[4:12], generation)
	copy(frame[nvmeHeaderBytes:], src)
	sum := frameCRC32C(frame)
	binary.LittleEndian.PutUint32(frame[12:16], sum)

	n, err := s.file.WriteAt(frame, s.SlotOffset(slot))
	if err != nil {
		return fmt.Errorf("tier: write NVMe slot %d: %w", slot, err)
	}
	if n != len(frame) {
		return fmt.Errorf("tier: short NVMe write on slot %d: %d/%d", slot, n, len(frame))
	}
	return nil
}

// ReadSlot reads slot via [os.File.ReadAt] and verifies magic, generation, and
// Castagnoli CRC32C before copying payload bytes into dst. Any bit flip,
// truncation, or metadata mismatch returns an error matching [ErrCorruptBlock]
// without modifying dst.
func (s *NVMeStore) ReadSlot(ctx context.Context, slot int, wantGeneration uint64, dst []byte) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if slot < 0 || slot >= s.slots {
		return fmt.Errorf("%w: %d", ErrInvalidSlot, slot)
	}
	if len(dst) != s.blockBytes {
		return fmt.Errorf("%w: got %d, want %d", ErrBlockSizeMismatch, len(dst), s.blockBytes)
	}

	s.ioMu.RLock()
	defer s.ioMu.RUnlock()
	if s.closed {
		return ErrClosed
	}

	if d := time.Duration(s.readDelay.Load()); d > 0 {
		if err := sleepContext(ctx, d); err != nil {
			return err
		}
	}

	s.faultMu.RLock()
	failFn := s.failRead
	s.faultMu.RUnlock()
	if failFn != nil {
		if err := failFn(slot); err != nil {
			return err
		}
	}

	bufPtr := s.bufPool.Get().(*[]byte)
	frame := *bufPtr
	defer s.bufPool.Put(bufPtr)

	n, err := s.file.ReadAt(frame, s.SlotOffset(slot))
	if err != nil {
		if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			return fmt.Errorf("%w: slot %d truncated (%d/%d bytes): %v", ErrCorruptBlock, slot, n, len(frame), err)
		}
		return fmt.Errorf("tier: read NVMe slot %d: %w", slot, err)
	}
	if n != len(frame) {
		return fmt.Errorf("%w: slot %d short read (%d/%d bytes)", ErrCorruptBlock, slot, n, len(frame))
	}

	gotMagic := binary.LittleEndian.Uint32(frame[0:4])
	if gotMagic != nvmeMagic {
		return fmt.Errorf("%w: slot %d magic 0x%08x, want 0x%08x", ErrCorruptBlock, slot, gotMagic, nvmeMagic)
	}
	gotGen := binary.LittleEndian.Uint64(frame[4:12])
	if gotGen != wantGeneration {
		return fmt.Errorf("%w: slot %d generation %d, want %d", ErrCorruptBlock, slot, gotGen, wantGeneration)
	}
	wantCRC := binary.LittleEndian.Uint32(frame[12:16])
	gotCRC := frameCRC32C(frame)
	if gotCRC != wantCRC {
		return fmt.Errorf("%w: slot %d crc32c 0x%08x, want 0x%08x", ErrCorruptBlock, slot, gotCRC, wantCRC)
	}

	copy(dst, frame[nvmeHeaderBytes:])
	return nil
}

// Close closes and deletes the backing slab file. Repeated calls are safe.
func (s *NVMeStore) Close() error {
	if s == nil {
		return nil
	}
	s.ioMu.Lock()
	defer s.ioMu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	var errs []error
	if s.file != nil {
		if err := s.file.Close(); err != nil {
			errs = append(errs, fmt.Errorf("tier: close NVMe slab: %w", err))
		}
		s.file = nil
	}
	if s.path != "" {
		if err := os.Remove(s.path); err != nil && !errors.Is(err, os.ErrNotExist) {
			errs = append(errs, fmt.Errorf("tier: remove NVMe slab: %w", err))
		}
	}
	return errors.Join(errs...)
}

func frameCRC32C(frame []byte) uint32 {
	c := crc32.Update(0, crc32cTable, frame[0:12])
	return crc32.Update(c, crc32cTable, frame[nvmeHeaderBytes:])
}

func sleepContext(ctx context.Context, d time.Duration) error {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-timer.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}
