package scoredwire

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/launchjoin"
)

func TestRequestKey(t *testing.T) {
	request := Request{Ordinal: 1, Input: experiment.Input{Variant: 1, Value: -29}}
	const want = "744a33ecee4c3190896039b32bdd4b4a674b9ec1a48f40bed7c510d63f61f051"
	var frame bytes.Buffer
	if err := WriteRequest(&frame, request); err != nil {
		t.Fatal(err)
	}
	if got := frame.Bytes()[12:]; !bytes.Equal(got, []byte{1, 227}) {
		t.Fatalf("payload operand bytes = %v", got)
	}
	decoded, err := ReadRequest(&frame)
	if err != nil || decoded != request {
		t.Fatalf("request = %+v, %v", decoded, err)
	}
	if got := Key(decoded).InputSHA256; got != want {
		t.Fatalf("input hash = %q, want %q", got, want)
	}
}

func TestRequestFailsClosed(t *testing.T) {
	var good bytes.Buffer
	if err := WriteRequest(&good, Request{Ordinal: 1}); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		mutate func([]byte) []byte
		want   error
	}{
		{"partial-header", func(b []byte) []byte { return b[:1] }, io.ErrUnexpectedEOF},
		{"no-body", func(b []byte) []byte { return b[:4] }, io.ErrUnexpectedEOF},
		{"partial-body", func(b []byte) []byte { return b[:len(b)-1] }, io.ErrUnexpectedEOF},
		{"oversize", func(b []byte) []byte { binary.BigEndian.PutUint16(b[2:4], maxBody+1); return b }, nil},
		{"wrong-version", func(b []byte) []byte { b[0]++; return b }, nil},
		{"wrong-kind", func(b []byte) []byte { b[1] = doneFrame; return b }, nil},
		{"invalid-ordinal", func(b []byte) []byte { b[11] = 0; return b }, nil},
		{"invalid-variant", func(b []byte) []byte { b[12] = 4; return b }, nil},
		{"invalid-operand", func(b []byte) []byte { b[13] = 32; return b }, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ReadRequest(bytes.NewReader(tc.mutate(bytes.Clone(good.Bytes()))))
			if err == nil || errors.Is(err, io.EOF) || (tc.want != nil && !errors.Is(err, tc.want)) {
				t.Fatalf("read mutated request: %v", err)
			}
		})
	}
}

func TestReplyEvidence(t *testing.T) {
	const nonce = "33445566778899001122334455667788"
	reply := Reply{Role: launchjoin.RouteA, Nonce: nonce, Key: Key(Request{Ordinal: 1}), Accesses: 32}
	var frame bytes.Buffer
	if err := WriteReply(&frame, reply); err != nil {
		t.Fatal(err)
	}
	if got, err := ReadReply(&frame); err != nil || !reflect.DeepEqual(got, reply) {
		t.Fatalf("reply = %+v, %v", got, err)
	}
	reply.Role = launchjoin.NVBit
	if err := WriteReply(&frame, reply); err == nil {
		t.Fatal("accepted Route A evidence on an NVBit reply")
	}
	reply.Accesses = 0
	reply.Blocks = []uint16{1, 3, 1}
	reply.SnapshotSHA256 = strings.Repeat("a", 64)
	if err := WriteReply(&frame, reply); err == nil {
		t.Fatal("accepted repeated NVBit positions")
	}
	reply.Blocks = []uint16{1, 3}
	if err := WriteReply(&frame, reply); err != nil {
		t.Fatal(err)
	}
	if got, err := ReadReply(&frame); err != nil || !reflect.DeepEqual(got, reply) {
		t.Fatalf("reply = %+v, %v", got, err)
	}
}

func TestDoneRejectsNoncanonicalFields(t *testing.T) {
	const nonce = "33445566778899001122334455667788"
	raw := []byte(`{"Role":"route-a","Nonce":"` + nonce + `","Completed":1,"Completed":2}`)
	var frame bytes.Buffer
	if err := writeFrame(&frame, doneFrame, raw); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadDone(&frame); err == nil {
		t.Fatal("accepted duplicate Completed field")
	}
}
