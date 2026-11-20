package ikettrace

import (
	"cmp"
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
)

// Flight ring ABI constants shared between device SASS instrumentation and
// host decoders in github.com/tmc/lib/nvidia/x/cudaflightrecorder.
const (
	// FlightRingMagic is the 32-bit little-endian magic ("IKFR") at offset 0
	// of a [FlightRingHeader].
	FlightRingMagic uint32 = 0x52464b49

	// FlightRingVersion is the current binary ABI version for [FlightRingHeader]
	// and [FlightRecord] slots.
	FlightRingVersion uint32 = 1

	// FlightRingHeaderSize is the fixed 64-byte size of [FlightRingHeader],
	// providing cache-line separation between the header and slot 0.
	FlightRingHeaderSize = 64

	// FlightRecordSize is the fixed 32-byte size of each [FlightRecord] slot.
	FlightRecordSize = 32

	// FlightRingWriteIdxOffset is the 8-byte-aligned offset of WriteIdx inside
	// [FlightRingHeader] for atomic device ATOMG.E.ADD increments.
	FlightRingWriteIdxOffset = 8

	// FlightRingCapacityOffset is the 4-byte-aligned offset of Capacity inside
	// [FlightRingHeader].
	FlightRingCapacityOffset = 16

	// FlightFlagEntry marks a kernel or warp entry event in [FlightRecord.Flags].
	FlightFlagEntry uint32 = 1 << 0

	// FlightFlagExit marks a kernel or warp exit event in [FlightRecord.Flags].
	FlightFlagExit uint32 = 1 << 1

	// FlightFlagMark marks a point marker event in [FlightRecord.Flags].
	FlightFlagMark uint32 = 1 << 2

	// FlightFlagOverflow marks a ring wrap or sequence gap in [FlightRecord.Flags].
	FlightFlagOverflow uint32 = 1 << 3

	// FlightValidFlagsMask is the bitmask of all defined [FlightRecord.Flags] bits.
	FlightValidFlagsMask uint32 = FlightFlagEntry | FlightFlagExit | FlightFlagMark | FlightFlagOverflow

	// FlightRingFlagWrap indicates the ring wraps modulo Capacity on overflow.
	FlightRingFlagWrap uint32 = 1 << 0

	// FlightRingFlagPowerOfTwo indicates Capacity is a power of two so device
	// indexing can mask with (Capacity - 1).
	FlightRingFlagPowerOfTwo uint32 = 1 << 1

	// FlightRingValidFlagsMask is the bitmask of all defined [FlightRingHeader.Flags] bits.
	FlightRingValidFlagsMask uint32 = FlightRingFlagWrap | FlightRingFlagPowerOfTwo
)

var (
	// ErrFlightRingShortBuffer reports a buffer smaller than required for a header or ring.
	ErrFlightRingShortBuffer = errors.New("iket: flight ring buffer too short")

	// ErrFlightRingInvalidMagic reports a header whose Magic does not equal [FlightRingMagic].
	ErrFlightRingInvalidMagic = errors.New("iket: invalid flight ring magic")

	// ErrFlightRingUnsupportedVersion reports a header with an unsupported Version.
	ErrFlightRingUnsupportedVersion = errors.New("iket: unsupported flight ring version")

	// ErrFlightRingInvalidLayout reports invalid header fields such as zero Capacity or wrong SlotSize.
	ErrFlightRingInvalidLayout = errors.New("iket: invalid flight ring layout")
)

// FlightRingHeader is the 64-byte little-endian binary header at offset 0 of a
// flight recorder ring buffer. Its RingPtr, Mode, and Mask fields mirror the
// 16-byte .nv.global [FlightCfgSymbol] control block.
//
// Binary layout (all fields little-endian, naturally aligned):
//
//	 0..3:   Magic     uint32 (FlightRingMagic)
//	 4..7:   Version   uint32 (FlightRingVersion)
//	 8..15:  WriteIdx  uint64 (atomic monotonic slot counter)
//	16..19:  Capacity  uint32 (slot count, > 0)
//	20..23:  SlotSize  uint32 (FlightRecordSize == 32)
//	24..27:  Mode      uint32 (FlightModeOff/EntryExit/Full)
//	28..31:  Mask      uint32 (active filter/warp mask)
//	32..39:  RingPtr   uint64 (device ring base address)
//	40..43:  Flags     uint32 (FlightRingFlag*)
//	44..47:  Reserved0 uint32 (must be 0)
//	48..55:  Dropped   uint64 (diagnostic dropped event count)
//	56..63:  Reserved1 uint64 (must be 0)
type FlightRingHeader struct {
	Magic     uint32
	Version   uint32
	WriteIdx  uint64
	Capacity  uint32
	SlotSize  uint32
	Mode      uint32
	Mask      uint32
	RingPtr   uint64
	Flags     uint32
	Reserved0 uint32
	Dropped   uint64
	Reserved1 uint64
}

// NewFlightRingHeader constructs a versioned [FlightRingHeader] initialized with
// the given slot capacity and [FlightConfig].
func NewFlightRingHeader(capacity uint32, cfg FlightConfig) FlightRingHeader {
	var flags uint32 = FlightRingFlagWrap
	if capacity > 0 && capacity&(capacity-1) == 0 {
		flags |= FlightRingFlagPowerOfTwo
	}
	return FlightRingHeader{
		Magic:    FlightRingMagic,
		Version:  FlightRingVersion,
		Capacity: capacity,
		SlotSize: FlightRecordSize,
		Mode:     cfg.Mode,
		Mask:     cfg.Mask,
		RingPtr:  cfg.RingPtr,
		Flags:    flags,
	}
}

// Config returns the 16-byte [FlightConfig] matching [FlightCfgSymbol] embedded
// in the header.
func (h FlightRingHeader) Config() FlightConfig {
	return FlightConfig{
		RingPtr: h.RingPtr,
		Mode:    h.Mode,
		Mask:    h.Mask,
	}
}

// WithConfig returns a copy of h updated with cfg's RingPtr, Mode, and Mask.
func (h FlightRingHeader) WithConfig(cfg FlightConfig) FlightRingHeader {
	h.RingPtr = cfg.RingPtr
	h.Mode = cfg.Mode
	h.Mask = cfg.Mask
	return h
}

// Validate checks magic, version, capacity, slot size, mode, and flag invariants.
func (h FlightRingHeader) Validate() error {
	if h.Magic != FlightRingMagic {
		return fmt.Errorf("%w: got 0x%08x, want 0x%08x", ErrFlightRingInvalidMagic, h.Magic, FlightRingMagic)
	}
	if h.Version != FlightRingVersion {
		return fmt.Errorf("%w: got %d, want %d", ErrFlightRingUnsupportedVersion, h.Version, FlightRingVersion)
	}
	if h.Capacity == 0 {
		return fmt.Errorf("%w: zero capacity", ErrFlightRingInvalidLayout)
	}
	if h.SlotSize != FlightRecordSize {
		return fmt.Errorf("%w: slot size %d, want %d", ErrFlightRingInvalidLayout, h.SlotSize, FlightRecordSize)
	}
	if h.Mode > FlightModeFull {
		return fmt.Errorf("%w: invalid mode %d", ErrFlightRingInvalidLayout, h.Mode)
	}
	if h.Flags&^FlightRingValidFlagsMask != 0 {
		return fmt.Errorf("%w: unknown header flags 0x%08x", ErrFlightRingInvalidLayout, h.Flags&^FlightRingValidFlagsMask)
	}
	if h.Flags&FlightRingFlagPowerOfTwo != 0 && h.Capacity&(h.Capacity-1) != 0 {
		return fmt.Errorf("%w: power-of-two flag set with non-power-of-two capacity %d", ErrFlightRingInvalidLayout, h.Capacity)
	}
	return nil
}

// ByteLen returns the total byte size of the ring buffer described by h
// (header + Capacity * SlotSize), or an error if h is invalid or overflows.
func (h FlightRingHeader) ByteLen() (int, error) {
	if err := h.Validate(); err != nil {
		return 0, err
	}
	slotsBytes := uint64(h.Capacity) * uint64(h.SlotSize)
	total := uint64(FlightRingHeaderSize) + slotsBytes
	maxInt := uint64(^uint(0) >> 1)
	if total > maxInt {
		return 0, fmt.Errorf("%w: ring byte length %d overflows int", ErrFlightRingInvalidLayout, total)
	}
	return int(total), nil
}

// EncodeFlightRingHeader writes h into dst, which must be at least
// [FlightRingHeaderSize] bytes long.
func EncodeFlightRingHeader(dst []byte, h FlightRingHeader) error {
	if len(dst) < FlightRingHeaderSize {
		return fmt.Errorf("%w: header encode needs %d bytes, got %d", ErrFlightRingShortBuffer, FlightRingHeaderSize, len(dst))
	}
	if err := h.Validate(); err != nil {
		return err
	}
	binary.LittleEndian.PutUint32(dst[0:4], h.Magic)
	binary.LittleEndian.PutUint32(dst[4:8], h.Version)
	binary.LittleEndian.PutUint64(dst[8:16], h.WriteIdx)
	binary.LittleEndian.PutUint32(dst[16:20], h.Capacity)
	binary.LittleEndian.PutUint32(dst[20:24], h.SlotSize)
	binary.LittleEndian.PutUint32(dst[24:28], h.Mode)
	binary.LittleEndian.PutUint32(dst[28:32], h.Mask)
	binary.LittleEndian.PutUint64(dst[32:40], h.RingPtr)
	binary.LittleEndian.PutUint32(dst[40:44], h.Flags)
	binary.LittleEndian.PutUint32(dst[44:48], h.Reserved0)
	binary.LittleEndian.PutUint64(dst[48:56], h.Dropped)
	binary.LittleEndian.PutUint64(dst[56:64], h.Reserved1)
	return nil
}

// DecodeFlightRingHeader parses and validates a [FlightRingHeader] from src.
func DecodeFlightRingHeader(src []byte) (FlightRingHeader, error) {
	if len(src) < FlightRingHeaderSize {
		return FlightRingHeader{}, fmt.Errorf("%w: header decode needs %d bytes, got %d", ErrFlightRingShortBuffer, FlightRingHeaderSize, len(src))
	}
	h := FlightRingHeader{
		Magic:     binary.LittleEndian.Uint32(src[0:4]),
		Version:   binary.LittleEndian.Uint32(src[4:8]),
		WriteIdx:  binary.LittleEndian.Uint64(src[8:16]),
		Capacity:  binary.LittleEndian.Uint32(src[16:20]),
		SlotSize:  binary.LittleEndian.Uint32(src[20:24]),
		Mode:      binary.LittleEndian.Uint32(src[24:28]),
		Mask:      binary.LittleEndian.Uint32(src[28:32]),
		RingPtr:   binary.LittleEndian.Uint64(src[32:40]),
		Flags:     binary.LittleEndian.Uint32(src[40:44]),
		Reserved0: binary.LittleEndian.Uint32(src[44:48]),
		Dropped:   binary.LittleEndian.Uint64(src[48:56]),
		Reserved1: binary.LittleEndian.Uint64(src[56:64]),
	}
	if err := h.Validate(); err != nil {
		return FlightRingHeader{}, err
	}
	return h, nil
}

// MarshalBinary encodes h into a 64-byte little-endian slice.
func (h FlightRingHeader) MarshalBinary() ([]byte, error) {
	b := make([]byte, FlightRingHeaderSize)
	if err := EncodeFlightRingHeader(b, h); err != nil {
		return nil, err
	}
	return b, nil
}

// UnmarshalBinary decodes h from a little-endian byte slice.
func (h *FlightRingHeader) UnmarshalBinary(data []byte) error {
	if h == nil {
		return fmt.Errorf("%w: nil FlightRingHeader", ErrFlightRingInvalidLayout)
	}
	decoded, err := DecodeFlightRingHeader(data)
	if err != nil {
		return err
	}
	*h = decoded
	return nil
}

// FlightRecord is a 32-byte little-endian slot written by instrumented GPU
// kernels into the flight ring buffer.
//
// Binary layout (all fields little-endian, naturally aligned):
//
//	 0..7:   Clock    uint64 (GPU clock / globaltimer cycles)
//	 8..11:  KernelID uint32 (kernel identifier)
//	12..15:  Flags    uint32 (FlightFlagEntry | FlightFlagExit | ...)
//	16..19:  SMID     uint32 (SM identifier)
//	20..23:  CTAID    uint32 (CTA / block identifier)
//	24..31:  Seq      uint64 (monotonic slot sequence number from WriteIdx)
type FlightRecord struct {
	Clock    uint64
	KernelID uint32
	Flags    uint32
	SMID     uint32
	CTAID    uint32
	Seq      uint64
}

// IsEntry reports whether r carries [FlightFlagEntry].
func (r FlightRecord) IsEntry() bool {
	return r.Flags&FlightFlagEntry != 0
}

// IsExit reports whether r carries [FlightFlagExit].
func (r FlightRecord) IsExit() bool {
	return r.Flags&FlightFlagExit != 0
}

// EncodeFlightRecord writes r into dst, which must be at least
// [FlightRecordSize] bytes long.
func EncodeFlightRecord(dst []byte, r FlightRecord) error {
	if len(dst) < FlightRecordSize {
		return fmt.Errorf("%w: record encode needs %d bytes, got %d", ErrFlightRingShortBuffer, FlightRecordSize, len(dst))
	}
	binary.LittleEndian.PutUint64(dst[0:8], r.Clock)
	binary.LittleEndian.PutUint32(dst[8:12], r.KernelID)
	binary.LittleEndian.PutUint32(dst[12:16], r.Flags)
	binary.LittleEndian.PutUint32(dst[16:20], r.SMID)
	binary.LittleEndian.PutUint32(dst[20:24], r.CTAID)
	binary.LittleEndian.PutUint64(dst[24:32], r.Seq)
	return nil
}

// DecodeFlightRecord parses a 32-byte [FlightRecord] from src.
func DecodeFlightRecord(src []byte) (FlightRecord, error) {
	if len(src) < FlightRecordSize {
		return FlightRecord{}, fmt.Errorf("%w: record decode needs %d bytes, got %d", ErrFlightRingShortBuffer, FlightRecordSize, len(src))
	}
	return FlightRecord{
		Clock:    binary.LittleEndian.Uint64(src[0:8]),
		KernelID: binary.LittleEndian.Uint32(src[8:12]),
		Flags:    binary.LittleEndian.Uint32(src[12:16]),
		SMID:     binary.LittleEndian.Uint32(src[16:20]),
		CTAID:    binary.LittleEndian.Uint32(src[20:24]),
		Seq:      binary.LittleEndian.Uint64(src[24:32]),
	}, nil
}

// MarshalBinary encodes r into a 32-byte little-endian slice.
func (r FlightRecord) MarshalBinary() ([]byte, error) {
	b := make([]byte, FlightRecordSize)
	if err := EncodeFlightRecord(b, r); err != nil {
		return nil, err
	}
	return b, nil
}

// UnmarshalBinary decodes r from a little-endian byte slice.
func (r *FlightRecord) UnmarshalBinary(data []byte) error {
	if r == nil {
		return fmt.Errorf("%w: nil FlightRecord", ErrFlightRingInvalidLayout)
	}
	decoded, err := DecodeFlightRecord(data)
	if err != nil {
		return err
	}
	*r = decoded
	return nil
}

// FlightRing holds a decoded or host-constructed flight recorder ring buffer.
type FlightRing struct {
	Header FlightRingHeader
	Slots  []FlightRecord
}

// NewFlightRing allocates an empty [FlightRing] with the given slot capacity
// and [FlightConfig].
func NewFlightRing(capacity uint32, cfg FlightConfig) (*FlightRing, error) {
	h := NewFlightRingHeader(capacity, cfg)
	if err := h.Validate(); err != nil {
		return nil, err
	}
	return &FlightRing{
		Header: h,
		Slots:  make([]FlightRecord, capacity),
	}, nil
}

// Append writes rec at the next monotonic WriteIdx slot (wrapping modulo
// Capacity), assigns rec.Seq to the claimed WriteIdx, and returns the
// assigned sequence number.
func (r *FlightRing) Append(rec FlightRecord) uint64 {
	seq := r.Header.WriteIdx
	r.Header.WriteIdx++
	rec.Seq = seq
	idx := seq % uint64(r.Header.Capacity)
	r.Slots[idx] = rec
	if seq >= uint64(r.Header.Capacity) {
		r.Header.Dropped++
	}
	return seq
}

// Encode serializes the ring header and all slots deterministically in
// little-endian binary format.
func (r *FlightRing) Encode() ([]byte, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil FlightRing", ErrFlightRingInvalidLayout)
	}
	if uint32(len(r.Slots)) != r.Header.Capacity {
		return nil, fmt.Errorf("%w: slot slice len %d != header capacity %d", ErrFlightRingInvalidLayout, len(r.Slots), r.Header.Capacity)
	}
	total, err := r.Header.ByteLen()
	if err != nil {
		return nil, err
	}
	buf := make([]byte, total)
	if err := EncodeFlightRingHeader(buf[:FlightRingHeaderSize], r.Header); err != nil {
		return nil, err
	}
	off := FlightRingHeaderSize
	for _, slot := range r.Slots {
		if err := EncodeFlightRecord(buf[off:off+FlightRecordSize], slot); err != nil {
			return nil, err
		}
		off += FlightRecordSize
	}
	return buf, nil
}

// DecodeFlightRing parses and validates a binary flight ring buffer into a
// [FlightRing].
func DecodeFlightRing(data []byte) (*FlightRing, error) {
	h, err := DecodeFlightRingHeader(data)
	if err != nil {
		return nil, err
	}
	total, err := h.ByteLen()
	if err != nil {
		return nil, err
	}
	if len(data) < total {
		return nil, fmt.Errorf("%w: ring decode needs %d bytes, got %d", ErrFlightRingShortBuffer, total, len(data))
	}
	slots := make([]FlightRecord, h.Capacity)
	off := FlightRingHeaderSize
	for i := uint32(0); i < h.Capacity; i++ {
		rec, err := DecodeFlightRecord(data[off : off+FlightRecordSize])
		if err != nil {
			return nil, err
		}
		slots[i] = rec
		off += FlightRecordSize
	}
	return &FlightRing{
		Header: h,
		Slots:  slots,
	}, nil
}

// OrderedRecords returns the valid, non-overwritten [FlightRecord] entries in
// ascending [FlightRecord.Seq] order. Records whose Seq is outside the active
// window [minSeq, WriteIdx), whose Flags are zero, or that do not sit at slot
// Seq % Capacity are ignored. A writer stores each record at that slot, so a
// record anywhere else is a torn or corrupted slot, and dropping it keeps
// each Seq unique.
func (r *FlightRing) OrderedRecords() []FlightRecord {
	if r == nil || r.Header.WriteIdx == 0 || r.Header.Capacity == 0 {
		return nil
	}
	var minSeq uint64
	if r.Header.WriteIdx > uint64(r.Header.Capacity) {
		minSeq = r.Header.WriteIdx - uint64(r.Header.Capacity)
	}
	out := make([]FlightRecord, 0, min(r.Header.WriteIdx, uint64(r.Header.Capacity)))
	for i, slot := range r.Slots {
		if slot.Flags == 0 {
			continue
		}
		if slot.Seq < minSeq || slot.Seq >= r.Header.WriteIdx {
			continue
		}
		if slot.Seq%uint64(r.Header.Capacity) != uint64(i) {
			continue
		}
		out = append(out, slot)
	}
	slices.SortFunc(out, func(a, b FlightRecord) int {
		return cmp.Compare(a.Seq, b.Seq)
	})
	return out
}
