package mega

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"math/bits"
)

// Version is the encoding version this package writes and reads.
const Version = 2

// Magic begins every encoded descriptor: "SDSC" in little-endian order.
const Magic = 0x43534453

// Limits of one descriptor.
const (
	// MaxRanks is the number of ranks the header describes.
	MaxRanks = 128
	// MaxRows is the most rows one descriptor carries.
	MaxRows = 1 << 14
	// MaxOutputs is the most output rows one descriptor carries.
	MaxOutputs = 1 << 12
	// MaxCTAs is the number of CTAs whose role the header describes.
	MaxCTAs = 512
)

// Encoded sizes, in bytes.
const (
	// HeaderSize is the size of the encoded header.
	HeaderSize = 4 + 2 + 2 + 4 + 4 + 8 + 8 + 8 + 8 + 4 + 4 + 8*(MaxRanks/64) + 4*MaxRanks + 4 + 4 + 8*(MaxCTAs/64)
	// RowSize is the size of one encoded row.
	RowSize = 16
	// OutputSize is the size of one encoded output index.
	OutputSize = 4
	// TrailerSize is the size of the CRC-32C trailer.
	TrailerSize = 4
)

// MaxSize is the size of the largest encoded descriptor.
const MaxSize = HeaderSize + MaxRows*RowSize + MaxOutputs*OutputSize + TrailerSize

// Flags are the per-step settings an executor applies to one step.
type Flags uint32

const (
	// Eager launches the step's kernels directly instead of replaying a
	// captured graph.
	Eager Flags = 1 << iota
	// Correlate pushes profiler external-correlation ranges for the step.
	Correlate
	// Trace records the in-kernel trace for the step.
	Trace

	knownFlags = Eager | Correlate | Trace
)

// A Role is the work a CTA of the step's persistent kernel does.
type StepRole uint8

const (
	// RoleForeground runs the step.
	StepRoleForeground StepRole = iota
	// RoleBackground runs bounded background blocks beside the step and
	// reads [Header.Yield] between them.
	StepRoleBackground
)

// A Header is the fixed-size part of a descriptor.
type Header struct {
	// Epoch is the membership epoch the planner wrote the step under.
	Epoch uint64
	// StepID numbers the step; it increases by one per step in an epoch.
	StepID uint64
	// DeadlineNs is the monotonic time, in nanoseconds, by which the step
	// must finish, or 0 for none.
	DeadlineNs int64
	// ActiveRanks has bit r set when rank r takes part in the step.
	ActiveRanks [MaxRanks / 64]uint64
	// RankTokens is the number of rows each rank runs. A rank not in
	// ActiveRanks runs none.
	RankTokens [MaxRanks]uint32
	// GraphKey names the captured graph the step replays: the
	// [Geometry.Key] of its launch geometry. The planner computes it;
	// the executor checks it against the rows.
	GraphKey uint64
	// Abort is [AbortNone] to run the step, or a nonzero cause code
	// telling the executor not to.
	Abort uint32
	// Yield is the yield epoch of the step's background CTAs: they run
	// while it is even and pause at the end of their current block while
	// it is odd. The zero value lets them run.
	Yield uint32
	// BackgroundCTAs has bit c set when CTA c of the step's persistent
	// kernel has [RoleBackground]. Every other CTA has [RoleForeground].
	BackgroundCTAs [MaxCTAs / 64]uint64
	// Flags are the step's settings.
	Flags Flags
}

// A Row is one token of a step: Token at position Pos of the sequence Seq,
// whose KV cache is in Slot.
type Row struct {
	Token int32
	Pos   int32
	Slot  int32
	Seq   uint32
}

// A Descriptor is everything an executor reads to run one step.
type Descriptor struct {
	Header
	Rows []Row
	// Outputs lists, in order, the indices of the rows whose next token
	// the step returns.
	Outputs []uint32
}

// Active reports whether rank r takes part in the step.
func (h *Header) Active(r int) bool {
	return r >= 0 && r < MaxRanks && h.ActiveRanks[r/64]&(1<<(r%64)) != 0
}

// SetActive marks rank r as taking part in the step and running tokens rows.
func (h *Header) SetActive(r int, tokens uint32) {
	h.ActiveRanks[r/64] |= 1 << (r % 64)
	h.RankTokens[r] = tokens
}

// Role returns the role of CTA c.
func (h *Header) Role(c int) StepRole {
	if c >= 0 && c < MaxCTAs && h.BackgroundCTAs[c/64]&(1<<(c%64)) != 0 {
		return StepRoleBackground
	}
	return StepRoleForeground
}

// SetRole gives CTA c the role r.
func (h *Header) SetRole(c int, r StepRole) {
	if r == StepRoleBackground {
		h.BackgroundCTAs[c/64] |= 1 << (c % 64)
	} else {
		h.BackgroundCTAs[c/64] &^= 1 << (c % 64)
	}
}

// Size returns the encoded size of d.
func (d *Descriptor) Size() int {
	return HeaderSize + len(d.Rows)*RowSize + len(d.Outputs)*OutputSize + TrailerSize
}

// Validate reports whether d can be encoded and executed: its counts are
// within the limits, its flags are known, every output names a row, and
// the per-rank token counts sum to the number of rows.
func (d *Descriptor) Validate() error {
	if len(d.Rows) > MaxRows {
		return fmt.Errorf("%d rows, more than %d", len(d.Rows), MaxRows)
	}
	if len(d.Outputs) > MaxOutputs {
		return fmt.Errorf("%d outputs, more than %d", len(d.Outputs), MaxOutputs)
	}
	if f := d.Flags &^ knownFlags; f != 0 {
		return fmt.Errorf("unknown flags %#x", uint32(f))
	}
	for i, o := range d.Outputs {
		if int64(o) >= int64(len(d.Rows)) {
			return fmt.Errorf("output %d names row %d of %d", i, o, len(d.Rows))
		}
	}
	var sum uint64
	for r, n := range d.RankTokens {
		if n != 0 && !d.Active(r) {
			return fmt.Errorf("inactive rank %d runs %d rows", r, n)
		}
		sum += uint64(n)
	}
	if active := d.activeCount(); active > 0 && sum != uint64(len(d.Rows)) {
		return fmt.Errorf("ranks run %d rows, descriptor has %d", sum, len(d.Rows))
	}
	return nil
}

func (d *Descriptor) activeCount() int {
	n := 0
	for _, w := range d.ActiveRanks {
		n += bits.OnesCount64(w)
	}
	return n
}

var castagnoli = crc32.MakeTable(crc32.Castagnoli)

// AppendBinary appends the encoding of d to b.
func (d *Descriptor) AppendBinary(b []byte) ([]byte, error) {
	if err := d.Validate(); err != nil {
		return b, fmt.Errorf("stepdesc: encode: %w", err)
	}
	start := len(b)
	le := binary.LittleEndian
	b = le.AppendUint32(b, Magic)
	b = le.AppendUint16(b, Version)
	b = le.AppendUint16(b, HeaderSize)
	b = le.AppendUint32(b, uint32(d.Flags))
	b = le.AppendUint32(b, d.Abort)
	b = le.AppendUint64(b, d.Epoch)
	b = le.AppendUint64(b, d.StepID)
	b = le.AppendUint64(b, uint64(d.DeadlineNs))
	b = le.AppendUint64(b, d.GraphKey)
	b = le.AppendUint32(b, uint32(len(d.Rows)))
	b = le.AppendUint32(b, uint32(len(d.Outputs)))
	for _, w := range d.ActiveRanks {
		b = le.AppendUint64(b, w)
	}
	for _, n := range d.RankTokens {
		b = le.AppendUint32(b, n)
	}
	b = le.AppendUint32(b, d.Yield)
	b = le.AppendUint32(b, 0) // reserved
	for _, w := range d.BackgroundCTAs {
		b = le.AppendUint64(b, w)
	}
	for _, r := range d.Rows {
		b = le.AppendUint32(b, uint32(r.Token))
		b = le.AppendUint32(b, uint32(r.Pos))
		b = le.AppendUint32(b, uint32(r.Slot))
		b = le.AppendUint32(b, r.Seq)
	}
	for _, o := range d.Outputs {
		b = le.AppendUint32(b, o)
	}
	return le.AppendUint32(b, crc32.Checksum(b[start:], castagnoli)), nil
}

// MarshalBinary returns the encoding of d.
func (d *Descriptor) MarshalBinary() ([]byte, error) {
	return d.AppendBinary(make([]byte, 0, d.Size()))
}

// Encode writes the encoding of d to w.
func Encode(w io.Writer, d *Descriptor) error {
	b, err := d.MarshalBinary()
	if err != nil {
		return err
	}
	if _, err := w.Write(b); err != nil {
		return fmt.Errorf("stepdesc: encode: %w", err)
	}
	return nil
}

// ErrFormat is wrapped by every error that reports a malformed encoding.
var ErrFormat = errors.New("malformed step descriptor")

func formatErr(format string, args ...any) error {
	return fmt.Errorf("stepdesc: %w: %s", ErrFormat, fmt.Sprintf(format, args...))
}

// UnmarshalBinary decodes exactly one descriptor from b into d.
func (d *Descriptor) UnmarshalBinary(b []byte) error {
	if len(b) < HeaderSize+TrailerSize {
		return formatErr("%d bytes, shorter than a header", len(b))
	}
	nrows, nout, err := parseCounts(b[:HeaderSize])
	if err != nil {
		return err
	}
	if want := HeaderSize + nrows*RowSize + nout*OutputSize + TrailerSize; len(b) != want {
		return formatErr("%d bytes, want %d for %d rows and %d outputs", len(b), want, nrows, nout)
	}
	return d.decode(b, nrows, nout)
}

// Decode reads one descriptor from r. At end of input it returns io.EOF;
// a descriptor cut short returns an error wrapping io.ErrUnexpectedEOF.
func Decode(r io.Reader) (*Descriptor, error) {
	hdr := make([]byte, HeaderSize, MaxSize)
	if _, err := io.ReadFull(r, hdr); err != nil {
		if err == io.EOF {
			return nil, io.EOF
		}
		return nil, fmt.Errorf("stepdesc: decode header: %w", err)
	}
	nrows, nout, err := parseCounts(hdr)
	if err != nil {
		return nil, err
	}
	b := hdr[:HeaderSize+nrows*RowSize+nout*OutputSize+TrailerSize]
	if _, err := io.ReadFull(r, b[HeaderSize:]); err != nil {
		if err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return nil, fmt.Errorf("stepdesc: decode body: %w", err)
	}
	d := new(Descriptor)
	if err := d.decode(b, nrows, nout); err != nil {
		return nil, err
	}
	return d, nil
}

// parseCounts checks the fixed fields of an encoded header and returns its
// row and output counts.
func parseCounts(h []byte) (nrows, nout int, err error) {
	le := binary.LittleEndian
	if m := le.Uint32(h[0:]); m != Magic {
		return 0, 0, formatErr("magic %#x", m)
	}
	if v := le.Uint16(h[4:]); v != Version {
		return 0, 0, formatErr("version %d, want %d", v, Version)
	}
	if n := le.Uint16(h[6:]); n != HeaderSize {
		return 0, 0, formatErr("header size %d, want %d", n, HeaderSize)
	}
	r, o := le.Uint32(h[48:]), le.Uint32(h[52:])
	if r > MaxRows {
		return 0, 0, formatErr("%d rows, more than %d", r, MaxRows)
	}
	if o > MaxOutputs {
		return 0, 0, formatErr("%d outputs, more than %d", o, MaxOutputs)
	}
	return int(r), int(o), nil
}

// decode decodes b, whose header has been checked by parseCounts.
func (d *Descriptor) decode(b []byte, nrows, nout int) error {
	le := binary.LittleEndian
	body, sum := b[:len(b)-TrailerSize], le.Uint32(b[len(b)-TrailerSize:])
	if got := crc32.Checksum(body, castagnoli); got != sum {
		return formatErr("checksum %#x, want %#x", got, sum)
	}
	*d = Descriptor{}
	d.Flags = Flags(le.Uint32(b[8:]))
	d.Abort = le.Uint32(b[12:])
	d.Epoch = le.Uint64(b[16:])
	d.StepID = le.Uint64(b[24:])
	d.DeadlineNs = int64(le.Uint64(b[32:]))
	d.GraphKey = le.Uint64(b[40:])
	p := 56
	for i := range d.ActiveRanks {
		d.ActiveRanks[i] = le.Uint64(b[p:])
		p += 8
	}
	for i := range d.RankTokens {
		d.RankTokens[i] = le.Uint32(b[p:])
		p += 4
	}
	d.Yield = le.Uint32(b[p:])
	if r := le.Uint32(b[p+4:]); r != 0 {
		return formatErr("reserved word %#x, want 0", r)
	}
	p += 8
	for i := range d.BackgroundCTAs {
		d.BackgroundCTAs[i] = le.Uint64(b[p:])
		p += 8
	}
	if nrows > 0 {
		d.Rows = make([]Row, nrows)
	}
	for i := range d.Rows {
		d.Rows[i] = Row{
			Token: int32(le.Uint32(b[p:])),
			Pos:   int32(le.Uint32(b[p+4:])),
			Slot:  int32(le.Uint32(b[p+8:])),
			Seq:   le.Uint32(b[p+12:]),
		}
		p += RowSize
	}
	if nout > 0 {
		d.Outputs = make([]uint32, nout)
	}
	for i := range d.Outputs {
		d.Outputs[i] = le.Uint32(b[p:])
		p += OutputSize
	}
	if err := d.Validate(); err != nil {
		return formatErr("%v", err)
	}
	return nil
}
