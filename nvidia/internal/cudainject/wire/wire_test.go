package wire

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"hash/crc32"
	"io"
	"testing"
)

func testRecord(session byte, process, seq uint64) Record {
	var s [16]byte
	s[0] = session
	return Record{Kind: 3, Identity: Identity{Session: s, Process: process, Generation: 1}, Sequence: seq, Dropped: seq - 1, Timestamp: 99, Payload: []byte("cuda")}
}

func TestRoundTripAndAccounting(t *testing.T) {
	var b bytes.Buffer
	for i := uint64(1); i <= 3; i++ {
		if err := Write(&b, testRecord(1, 7, i), Limits{}); err != nil {
			t.Fatal(err)
		}
	}
	d := NewDecoder(&b, Limits{})
	var s [16]byte
	s[0] = 1
	d.ExpectSession(s)
	for i := 0; i < 3; i++ {
		r, err := d.Next()
		if err != nil {
			t.Fatal(err)
		}
		if r.Sequence != uint64(i+1) {
			t.Fatalf("seq=%d", r.Sequence)
		}
	}
	if got := d.Stats(); got.Records != 3 || got.Bytes != 12 || got.Gaps != 0 || got.Dropped != 2 {
		t.Fatalf("stats=%+v", got)
	}
}
func TestRejectsMalformedAndIdentity(t *testing.T) {
	b, _ := testRecord(1, 1, 1).MarshalBinary(Limits{})
	b[0] = 'x'
	if _, e := NewDecoder(bytes.NewReader(b), Limits{}).Next(); !errors.Is(e, ErrBadMagic) {
		t.Fatalf("magic: %v", e)
	}
	b, _ = testRecord(1, 1, 1).MarshalBinary(Limits{})
	b[12] = 2
	var s [16]byte
	s[0] = 1
	d := NewDecoder(bytes.NewReader(b), Limits{})
	d.ExpectSession(s)
	if _, e := d.Next(); !errors.Is(e, ErrMalformed) {
		t.Fatalf("checksum: %v", e)
	}
	b, _ = testRecord(2, 1, 1).MarshalBinary(Limits{})
	d = NewDecoder(bytes.NewReader(b), Limits{})
	d.ExpectSession(s)
	if _, e := d.Next(); !errors.Is(e, ErrSession) {
		t.Fatalf("session: %v", e)
	}
}
func TestDuplicateGapTruncationAndBounds(t *testing.T) {
	var b bytes.Buffer
	Write(&b, testRecord(1, 1, 1), Limits{})
	Write(&b, testRecord(1, 1, 3), Limits{})
	d := NewDecoder(&b, Limits{})
	d.Next()
	d.Next()
	if d.Stats().Gaps != 1 {
		t.Fatal(d.Stats())
	}
	var dup bytes.Buffer
	Write(&dup, testRecord(1, 1, 1), Limits{})
	Write(&dup, testRecord(1, 1, 1), Limits{})
	d = NewDecoder(&dup, Limits{})
	if _, e := d.Next(); e != nil {
		t.Fatal(e)
	}
	if _, e := d.Next(); !errors.Is(e, ErrDuplicate) {
		t.Fatalf("duplicate: %v", e)
	}
	b.Reset()
	Write(&b, testRecord(1, 1, 1), Limits{})
	raw := b.Bytes()
	d = NewDecoder(bytes.NewReader(raw[:len(raw)-1]), Limits{})
	d.Next()
	if _, e := d.Next(); !errors.Is(e, io.EOF) && !errors.Is(e, io.ErrUnexpectedEOF) {
		t.Fatalf("truncation: %v", e)
	}
	if _, e := testRecord(1, 1, 1).MarshalBinary(Limits{MaxPayload: 1}); !errors.Is(e, ErrOversize) {
		t.Fatalf("bound: %v", e)
	}
}
func TestQueueOverflowAndCopy(t *testing.T) {
	q := NewQueue(Limits{QueueRecords: 1, QueueBytes: 4})
	r := testRecord(1, 1, 1)
	if e := q.Push(r); e != nil {
		t.Fatal(e)
	}
	r.Payload[0] = 'x'
	if e := q.Push(testRecord(1, 1, 2)); !errors.Is(e, ErrQueueFull) {
		t.Fatal(e)
	}
	got, ok := q.Pop()
	if !ok || string(got.Payload) != "cuda" || q.Dropped() != 1 {
		t.Fatalf("%q %v %d", got.Payload, ok, q.Dropped())
	}
	q.Close()
	if e := q.Push(testRecord(1, 1, 3)); !errors.Is(e, io.ErrClosedPipe) {
		t.Fatalf("closed queue: %v", e)
	}
}

func TestPerStreamDropsAndRecordLimit(t *testing.T) {
	var b bytes.Buffer
	Write(&b, testRecord(1, 1, 1), Limits{})
	Write(&b, testRecord(2, 2, 1), Limits{})
	r := testRecord(1, 1, 2)
	r.Dropped = 3
	Write(&b, r, Limits{})
	d := NewDecoder(&b, Limits{MaxRecords: 3})
	for i := 0; i < 3; i++ {
		if _, e := d.Next(); e != nil {
			t.Fatal(e)
		}
	}
	if d.Stats().Dropped != 3 {
		t.Fatalf("drops=%d", d.Stats().Dropped)
	}
	var one bytes.Buffer
	Write(&one, testRecord(1, 1, 1), Limits{})
	Write(&one, testRecord(1, 1, 2), Limits{})
	d = NewDecoder(&one, Limits{MaxRecords: 1})
	if _, e := d.Next(); e != nil {
		t.Fatal(e)
	}
	if _, e := d.Next(); !errors.Is(e, ErrRecordLimit) {
		t.Fatalf("limit=%v", e)
	}
}

func FuzzDecoderNeverPanics(f *testing.F) {
	b, _ := testRecord(1, 1, 1).MarshalBinary(Limits{MaxPayload: 64})
	f.Add(b)
	f.Fuzz(func(t *testing.T, in []byte) {
		d := NewDecoder(bytes.NewReader(in), Limits{MaxPayload: 64, MaxFrame: HeaderSize + 64})
		_, _ = d.Next()
	})
}

// TestHeaderBytes pins the frame header byte for byte. The producer in
// native/cupti_agent.c writes this header with its own offsets and shares no
// source with this package, so a field moved on this side alone fails every
// capture in the field and nothing here. A round trip cannot catch that: it
// reads with the same offsets it wrote with.
func TestHeaderBytes(t *testing.T) {
	r := Record{
		Kind:      KindExternal,
		Identity:  Identity{Session: [16]byte{0: 0xa0, 15: 0xaf}, Process: 0x0102030405060708, Generation: 0x1112131415161718},
		Sequence:  0x2122232425262728,
		Dropped:   0x3132333435363738,
		Timestamp: 0x4142434445464748,
		Payload:   []byte("{}"),
	}
	b, err := r.MarshalBinary(Limits{})
	if err != nil {
		t.Fatal(err)
	}
	const want = "43445731" + // magic "CDW1"
		"0001" + // version
		"0006" + // kind
		"00000002" + // payload length
		"a00000000000000000000000000000af" + // session
		"0102030405060708" + // process
		"1112131415161718" + // generation
		"2122232425262728" + // sequence
		"3132333435363738" + // dropped
		"4142434445464748" + // timestamp
		"" // checksums follow at 68
	if got := hex.EncodeToString(b[:68]); got != want {
		t.Errorf("header[:68]\n got %s\nwant %s", got, want)
	}
	if got := binary.BigEndian.Uint32(b[68:72]); got != crc32.ChecksumIEEE(b[:68]) {
		t.Errorf("header checksum at 68 = %#x, want crc32 of bytes 0-67", got)
	}
	if got := binary.BigEndian.Uint32(b[72:76]); got != crc32.ChecksumIEEE([]byte("{}")) {
		t.Errorf("payload checksum at 72 = %#x, want crc32 of the payload", got)
	}
	if !bytes.Equal(b[76:80], make([]byte, 4)) || len(b) != HeaderSize+2 || HeaderSize != 80 {
		t.Errorf("reserved bytes %x, frame length %d, HeaderSize %d", b[76:80], len(b), HeaderSize)
	}
}

func TestTruncatedPayloadIsUnexpectedEOF(t *testing.T) {
	var b bytes.Buffer
	if err := Write(&b, testRecord(1, 7, 1), Limits{}); err != nil {
		t.Fatal(err)
	}
	full := b.Bytes()
	for _, cut := range []int{1, 2, 4} { // payload is 4 bytes
		_, err := NewDecoder(bytes.NewReader(full[:len(full)-cut]), Limits{}).Next()
		if !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Errorf("cut %d: err = %v, want io.ErrUnexpectedEOF", cut, err)
		}
	}
}
