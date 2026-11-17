package ncclboot

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
)

// A frame is the unit of the bootstrap protocol. Encoded, big-endian:
//
//	magic    [8]byte  "NCCLBOOT"
//	version  uint16   protocolVersion
//	kind     uint8    kindHello, kindID or kindRefuse
//	nranks   uint32
//	rank     uint32   sender's rank (hello) or the rank addressed (reply)
//	nlaunch  uint8
//	launch   [nlaunch]byte
//	npayload uint16
//	payload  [npayload]byte  the unique id (kindID), a reason (kindRefuse)
type frame struct {
	kind    uint8
	nranks  uint32
	rank    uint32
	launch  string
	payload []byte
}

const (
	magic           = "NCCLBOOT"
	protocolVersion = 1
	maxPayload      = 4096

	kindHello  = 1
	kindID     = 2
	kindRefuse = 3
)

func (f frame) encode() []byte {
	b := make([]byte, 0, 8+2+1+4+4+1+len(f.launch)+2+len(f.payload))
	b = append(b, magic...)
	b = binary.BigEndian.AppendUint16(b, protocolVersion)
	b = append(b, f.kind)
	b = binary.BigEndian.AppendUint32(b, f.nranks)
	b = binary.BigEndian.AppendUint32(b, f.rank)
	b = append(b, byte(len(f.launch)))
	b = append(b, f.launch...)
	b = binary.BigEndian.AppendUint16(b, uint16(len(f.payload)))
	b = append(b, f.payload...)
	return b
}

// readFrame reads one frame from r, refusing a foreign magic or version.
func readFrame(r io.Reader) (frame, error) {
	var hdr [8 + 2 + 1 + 4 + 4 + 1]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return frame{}, fmt.Errorf("read frame header: %w", err)
	}
	if string(hdr[:8]) != magic {
		return frame{}, fmt.Errorf("bad magic %q, want %q", hdr[:8], magic)
	}
	if v := binary.BigEndian.Uint16(hdr[8:]); v != protocolVersion {
		return frame{}, fmt.Errorf("protocol version %d, want %d", v, protocolVersion)
	}
	f := frame{
		kind:   hdr[10],
		nranks: binary.BigEndian.Uint32(hdr[11:]),
		rank:   binary.BigEndian.Uint32(hdr[15:]),
	}
	launch := make([]byte, hdr[19])
	if _, err := io.ReadFull(r, launch); err != nil {
		return frame{}, fmt.Errorf("read launch id: %w", err)
	}
	f.launch = string(launch)
	var n [2]byte
	if _, err := io.ReadFull(r, n[:]); err != nil {
		return frame{}, fmt.Errorf("read payload length: %w", err)
	}
	size := binary.BigEndian.Uint16(n[:])
	if size > maxPayload {
		return frame{}, fmt.Errorf("payload %d bytes, max %d", size, maxPayload)
	}
	f.payload = make([]byte, size)
	if _, err := io.ReadFull(r, f.payload); err != nil {
		return frame{}, fmt.Errorf("read payload: %w", err)
	}
	return f, nil
}

// check reports whether f belongs to the launch cfg describes.
func (f frame) check(cfg Config) error {
	if f.launch != cfg.LaunchID {
		return fmt.Errorf("launch id %q, want %q", f.launch, cfg.LaunchID)
	}
	if int(f.nranks) != cfg.NRanks {
		return fmt.Errorf("nranks %d, want %d", f.nranks, cfg.NRanks)
	}
	return nil
}

var errRefused = errors.New("refused by root")
