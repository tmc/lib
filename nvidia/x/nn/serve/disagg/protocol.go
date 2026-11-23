package disagg

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"math"
)

// DefaultMaxKVBytes is the default upper bound on a single KV payload frame
// (64 MiB) when a transport or worker configuration omits MaxFrameBytes.
const DefaultMaxKVBytes int64 = 64 << 20

// FrameVersion is the binary wire protocol version written and accepted by
// [WriteKVFrame] and [ReadKVFrame].
const FrameVersion uint16 = 1

const (
	frameHeaderSize = 24      // 4B magic + 2B version + 2B flags + 4B metaLen + 8B dataLen + 4B crc32c
	maxMetaBytes    = 4 << 20 // 4 MiB hard cap on metadata section
	maxRequestIDLen = 256
	maxDTypeLen     = 64
)

var (
	frameMagic  = [4]byte{'D', 'K', 'V', 'F'}
	crc32cTable = crc32.MakeTable(crc32.Castagnoli)
)

// Sentinel errors returned by protocol, transport, worker, and router APIs.
var (
	ErrCorruptKV           = errors.New("disagg: corrupt kv payload checksum")
	ErrFrameTooLarge       = errors.New("disagg: kv frame exceeds max bytes")
	ErrGeometryMismatch    = errors.New("disagg: kv payload length does not match geometry")
	ErrInvalidGeometry     = errors.New("disagg: invalid kv geometry")
	ErrInvalidFrame        = errors.New("disagg: invalid kv frame")
	ErrUnsupportedVersion  = errors.New("disagg: unsupported kv frame version")
	ErrDecodeCapacity      = errors.New("disagg: decode worker at capacity")
	ErrWorkerDraining      = errors.New("disagg: worker is draining")
	ErrNoWorker            = errors.New("disagg: no eligible worker available")
	ErrReservationNotFound = errors.New("disagg: decode reservation not found")
	ErrReservationExists   = errors.New("disagg: decode reservation already exists")
	ErrRoleMismatch        = errors.New("disagg: worker role mismatch")
)

// KVGeometry describes the tensor dimensions and element width of a
// transferred K+V cache buffer.
type KVGeometry struct {
	NumLayers    int    `json:"num_layers"`
	NumKVHeads   int    `json:"num_kv_heads"`
	HeadDim      int    `json:"head_dim"`
	NumTokens    int    `json:"num_tokens"`
	BytesPerElem int    `json:"bytes_per_elem"`
	DType        string `json:"dtype"`
}

// Validate checks that g has positive dimensions, a valid dtype tag, and a
// K+V byte size that does not overflow int64.
func (g KVGeometry) Validate() error {
	_, err := g.ExpectedBytes()
	return err
}

// ExpectedBytes returns the exact byte length of the K+V cache buffer:
//
//	2 * NumLayers * NumKVHeads * HeadDim * NumTokens * BytesPerElem
//
// It validates every field and checks for int64 overflow at each step.
func (g KVGeometry) ExpectedBytes() (int64, error) {
	switch {
	case g.NumLayers <= 0:
		return 0, fmt.Errorf("%w: num_layers %d must be > 0", ErrInvalidGeometry, g.NumLayers)
	case g.NumKVHeads <= 0:
		return 0, fmt.Errorf("%w: num_kv_heads %d must be > 0", ErrInvalidGeometry, g.NumKVHeads)
	case g.HeadDim <= 0:
		return 0, fmt.Errorf("%w: head_dim %d must be > 0", ErrInvalidGeometry, g.HeadDim)
	case g.NumTokens <= 0:
		return 0, fmt.Errorf("%w: num_tokens %d must be > 0", ErrInvalidGeometry, g.NumTokens)
	case g.BytesPerElem <= 0:
		return 0, fmt.Errorf("%w: bytes_per_elem %d must be > 0", ErrInvalidGeometry, g.BytesPerElem)
	case g.DType == "":
		return 0, fmt.Errorf("%w: dtype must be non-empty", ErrInvalidGeometry)
	case len(g.DType) > maxDTypeLen:
		return 0, fmt.Errorf("%w: dtype length %d exceeds %d", ErrInvalidGeometry, len(g.DType), maxDTypeLen)
	}
	dims := [...]int64{
		2, // K and V tensors
		int64(g.NumLayers),
		int64(g.NumKVHeads),
		int64(g.HeadDim),
		int64(g.NumTokens),
		int64(g.BytesPerElem),
	}
	var total int64 = 1
	for _, d := range dims {
		next, ok := mulInt64Checked(total, d)
		if !ok {
			return 0, fmt.Errorf("%w: byte size overflows int64", ErrInvalidGeometry)
		}
		total = next
	}
	return total, nil
}

func mulInt64Checked(a, b int64) (int64, bool) {
	if a < 0 || b < 0 {
		return 0, false
	}
	if a == 0 || b == 0 {
		return 0, true
	}
	if a > math.MaxInt64/b {
		return 0, false
	}
	return a * b, true
}

// KVBundle holds the prefilled KV cache payload and metadata transferred
// directly from a [PrefillWorker] to a [DecodeWorker].
type KVBundle struct {
	RequestID    string
	PromptTokens []int32
	FirstToken   int32
	Geometry     KVGeometry
	Data         []byte
	Checksum     uint32 // CRC32C (Castagnoli) over Data
}

// ChecksumKV computes the Castagnoli CRC32C checksum over data.
func ChecksumKV(data []byte) uint32 {
	return crc32.Checksum(data, crc32cTable)
}

// WriteKVFrame encodes b as a length-delimited binary frame with magic header,
// version, metadata, KV payload, and Castagnoli CRC32C checksum.
//
// maxBytes bounds len(b.Data) and must be positive. If b.Checksum is zero,
// WriteKVFrame computes [ChecksumKV](b.Data); if b.Checksum is non-zero and
// does not match b.Data, WriteKVFrame returns [ErrCorruptKV].
func WriteKVFrame(w io.Writer, b KVBundle, maxBytes int64) error {
	if w == nil {
		return fmt.Errorf("%w: nil writer", ErrInvalidFrame)
	}
	if maxBytes <= 0 {
		return fmt.Errorf("%w: maxBytes %d must be > 0", ErrFrameTooLarge, maxBytes)
	}
	if b.RequestID == "" || len(b.RequestID) > maxRequestIDLen {
		return fmt.Errorf("%w: request id length %d out of range [1, %d]", ErrInvalidFrame, len(b.RequestID), maxRequestIDLen)
	}
	expected, err := b.Geometry.ExpectedBytes()
	if err != nil {
		return err
	}
	if int64(len(b.Data)) != expected {
		return fmt.Errorf("%w: got %d bytes, geometry expects %d", ErrGeometryMismatch, len(b.Data), expected)
	}
	if int64(len(b.Data)) > maxBytes {
		return fmt.Errorf("%w: payload %d bytes exceeds limit %d", ErrFrameTooLarge, len(b.Data), maxBytes)
	}
	sum := ChecksumKV(b.Data)
	if b.Checksum != 0 && b.Checksum != sum {
		return fmt.Errorf("%w: header checksum %#08x != computed %#08x", ErrCorruptKV, b.Checksum, sum)
	}
	if int64(len(b.PromptTokens)) > maxMetaBytes/4 {
		return fmt.Errorf("%w: prompt token count %d exceeds metadata cap", ErrFrameTooLarge, len(b.PromptTokens))
	}

	metaLen := 2 + len(b.RequestID) + 2 + len(b.Geometry.DType) + 6*4 + 4 + len(b.PromptTokens)*4
	if metaLen > maxMetaBytes {
		return fmt.Errorf("%w: metadata %d bytes exceeds limit %d", ErrFrameTooLarge, metaLen, maxMetaBytes)
	}

	var hdr [frameHeaderSize]byte
	copy(hdr[0:4], frameMagic[:])
	binary.BigEndian.PutUint16(hdr[4:6], FrameVersion)
	binary.BigEndian.PutUint16(hdr[6:8], 0) // reserved flags
	binary.BigEndian.PutUint32(hdr[8:12], uint32(metaLen))
	binary.BigEndian.PutUint64(hdr[12:20], uint64(len(b.Data)))
	binary.BigEndian.PutUint32(hdr[20:24], sum)

	meta := make([]byte, metaLen)
	off := 0
	binary.BigEndian.PutUint16(meta[off:off+2], uint16(len(b.RequestID)))
	off += 2
	off += copy(meta[off:], b.RequestID)

	binary.BigEndian.PutUint16(meta[off:off+2], uint16(len(b.Geometry.DType)))
	off += 2
	off += copy(meta[off:], b.Geometry.DType)

	if err := putInt32Checked(meta[off:off+4], b.Geometry.NumLayers, "num_layers"); err != nil {
		return err
	}
	off += 4
	if err := putInt32Checked(meta[off:off+4], b.Geometry.NumKVHeads, "num_kv_heads"); err != nil {
		return err
	}
	off += 4
	if err := putInt32Checked(meta[off:off+4], b.Geometry.HeadDim, "head_dim"); err != nil {
		return err
	}
	off += 4
	if err := putInt32Checked(meta[off:off+4], b.Geometry.NumTokens, "num_tokens"); err != nil {
		return err
	}
	off += 4
	if err := putInt32Checked(meta[off:off+4], b.Geometry.BytesPerElem, "bytes_per_elem"); err != nil {
		return err
	}
	off += 4

	binary.BigEndian.PutUint32(meta[off:off+4], uint32(b.FirstToken))
	off += 4
	binary.BigEndian.PutUint32(meta[off:off+4], uint32(len(b.PromptTokens)))
	off += 4
	for _, tok := range b.PromptTokens {
		binary.BigEndian.PutUint32(meta[off:off+4], uint32(tok))
		off += 4
	}

	if err := writeAll(w, hdr[:]); err != nil {
		return fmt.Errorf("disagg: write kv header: %w", err)
	}
	if err := writeAll(w, meta); err != nil {
		return fmt.Errorf("disagg: write kv metadata: %w", err)
	}
	if err := writeAll(w, b.Data); err != nil {
		return fmt.Errorf("disagg: write kv payload: %w", err)
	}
	return nil
}

// ReadKVFrame decodes a binary frame written by [WriteKVFrame].
//
// It checks magic, version, reserved flags, metadata bounds, maxBytes, and
// geometry byte-length agreement before allocating [KVBundle.Data], then reads
// the payload and verifies its Castagnoli CRC32C checksum (returning
// [ErrCorruptKV] on any bit flip).
func ReadKVFrame(r io.Reader, maxBytes int64) (KVBundle, error) {
	if r == nil {
		return KVBundle{}, fmt.Errorf("%w: nil reader", ErrInvalidFrame)
	}
	if maxBytes <= 0 {
		return KVBundle{}, fmt.Errorf("%w: maxBytes %d must be > 0", ErrFrameTooLarge, maxBytes)
	}

	var hdr [frameHeaderSize]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return KVBundle{}, fmt.Errorf("disagg: read kv header: %w", err)
	}
	if hdr[0] != frameMagic[0] || hdr[1] != frameMagic[1] || hdr[2] != frameMagic[2] || hdr[3] != frameMagic[3] {
		return KVBundle{}, fmt.Errorf("%w: bad magic %q", ErrInvalidFrame, hdr[0:4])
	}
	version := binary.BigEndian.Uint16(hdr[4:6])
	if version != FrameVersion {
		return KVBundle{}, fmt.Errorf("%w: got %d, want %d", ErrUnsupportedVersion, version, FrameVersion)
	}
	flags := binary.BigEndian.Uint16(hdr[6:8])
	if flags != 0 {
		return KVBundle{}, fmt.Errorf("%w: non-zero reserved flags %#04x", ErrInvalidFrame, flags)
	}
	metaLen := binary.BigEndian.Uint32(hdr[8:12])
	dataLen := binary.BigEndian.Uint64(hdr[12:20])
	wantSum := binary.BigEndian.Uint32(hdr[20:24])

	if metaLen == 0 {
		return KVBundle{}, fmt.Errorf("%w: empty metadata section", ErrInvalidFrame)
	}
	if int64(metaLen) > maxMetaBytes {
		return KVBundle{}, fmt.Errorf("%w: metadata %d bytes exceeds limit %d", ErrFrameTooLarge, metaLen, maxMetaBytes)
	}
	if dataLen > uint64(maxBytes) || dataLen > uint64(math.MaxInt) {
		return KVBundle{}, fmt.Errorf("%w: payload %d bytes exceeds limit %d", ErrFrameTooLarge, dataLen, maxBytes)
	}

	meta := make([]byte, metaLen)
	if _, err := io.ReadFull(r, meta); err != nil {
		return KVBundle{}, fmt.Errorf("disagg: read kv metadata: %w", err)
	}

	bundle, err := decodeMeta(meta)
	if err != nil {
		return KVBundle{}, err
	}
	expected, err := bundle.Geometry.ExpectedBytes()
	if err != nil {
		return KVBundle{}, err
	}
	if int64(dataLen) != expected {
		return KVBundle{}, fmt.Errorf("%w: frame data length %d != geometry expected %d", ErrGeometryMismatch, dataLen, expected)
	}

	data := make([]byte, int(dataLen))
	if _, err := io.ReadFull(r, data); err != nil {
		return KVBundle{}, fmt.Errorf("disagg: read kv payload: %w", err)
	}
	gotSum := ChecksumKV(data)
	if gotSum != wantSum {
		return KVBundle{}, fmt.Errorf("%w: got %#08x, want %#08x", ErrCorruptKV, gotSum, wantSum)
	}

	bundle.Data = data
	bundle.Checksum = wantSum
	return bundle, nil
}

func decodeMeta(meta []byte) (KVBundle, error) {
	off := 0
	rem := func() int { return len(meta) - off }

	if rem() < 2 {
		return KVBundle{}, fmt.Errorf("%w: truncated request id length", ErrInvalidFrame)
	}
	reqIDLen := int(binary.BigEndian.Uint16(meta[off : off+2]))
	off += 2
	if reqIDLen == 0 || reqIDLen > maxRequestIDLen || rem() < reqIDLen {
		return KVBundle{}, fmt.Errorf("%w: invalid request id length %d", ErrInvalidFrame, reqIDLen)
	}
	reqID := string(meta[off : off+reqIDLen])
	off += reqIDLen

	if rem() < 2 {
		return KVBundle{}, fmt.Errorf("%w: truncated dtype length", ErrInvalidFrame)
	}
	dtypeLen := int(binary.BigEndian.Uint16(meta[off : off+2]))
	off += 2
	if dtypeLen == 0 || dtypeLen > maxDTypeLen || rem() < dtypeLen {
		return KVBundle{}, fmt.Errorf("%w: invalid dtype length %d", ErrInvalidFrame, dtypeLen)
	}
	dtype := string(meta[off : off+dtypeLen])
	off += dtypeLen

	if rem() < 7*4 {
		return KVBundle{}, fmt.Errorf("%w: truncated geometry metadata", ErrInvalidFrame)
	}
	geom := KVGeometry{
		NumLayers:    int(int32(binary.BigEndian.Uint32(meta[off : off+4]))),
		NumKVHeads:   int(int32(binary.BigEndian.Uint32(meta[off+4 : off+8]))),
		HeadDim:      int(int32(binary.BigEndian.Uint32(meta[off+8 : off+12]))),
		NumTokens:    int(int32(binary.BigEndian.Uint32(meta[off+12 : off+16]))),
		BytesPerElem: int(int32(binary.BigEndian.Uint32(meta[off+16 : off+20]))),
		DType:        dtype,
	}
	firstTok := int32(binary.BigEndian.Uint32(meta[off+20 : off+24]))
	promptCount := binary.BigEndian.Uint32(meta[off+24 : off+28])
	off += 28

	if uint64(promptCount)*4 != uint64(rem()) {
		return KVBundle{}, fmt.Errorf("%w: metadata trailing or missing prompt bytes (count=%d, rem=%d)", ErrInvalidFrame, promptCount, rem())
	}
	var prompt []int32
	if promptCount > 0 {
		prompt = make([]int32, promptCount)
		for i := range prompt {
			prompt[i] = int32(binary.BigEndian.Uint32(meta[off : off+4]))
			off += 4
		}
	}

	return KVBundle{
		RequestID:    reqID,
		PromptTokens: prompt,
		FirstToken:   firstTok,
		Geometry:     geom,
	}, nil
}

func putInt32Checked(dst []byte, v int, name string) error {
	if v <= 0 || v > math.MaxInt32 {
		return fmt.Errorf("%w: %s %d out of int32 range", ErrInvalidGeometry, name, v)
	}
	binary.BigEndian.PutUint32(dst, uint32(v))
	return nil
}

func writeAll(w io.Writer, buf []byte) error {
	for len(buf) > 0 {
		n, err := w.Write(buf)
		if err != nil {
			return err
		}
		if n == 0 {
			return io.ErrShortWrite
		}
		buf = buf[n:]
	}
	return nil
}
