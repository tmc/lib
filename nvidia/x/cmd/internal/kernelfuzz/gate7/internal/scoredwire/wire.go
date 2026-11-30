// Package scoredwire defines the bounded two-process arithmetic smoke protocol.
package scoredwire

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/launchjoin"
)

const (
	RequestFD = 3
	ReplyFD   = 4

	NonceEnv          = "GATE7_SCORED_NONCE"
	ToolsSHA256Env    = "GATE7_SCORED_TOOLS_SHA256"
	ToolSHA256Env     = "GATE7_SCORED_TOOL_SHA256"
	NVBitToolPathEnv  = "GATE7_SCORED_NVBIT_TOOL"
	FixtureSHA256Env  = "GATE7_SCORED_FIXTURE_SHA256"
	ProtocolPathEnv   = "GATE7_TIMING_PROTOCOL"
	ProtocolSHA256Env = "GATE7_TIMING_PROTOCOL_SHA256"
	MaxLaunches       = 4096
	TimingLaunches    = 100_000
	Deadline          = 15 * time.Second

	version = 1
	maxBody = 4096
)

const (
	readyFrame = iota + 1
	requestFrame
	replyFrame
	doneFrame
)

// Mode fixes the arm size and qualification evidence required by the codec.
type Mode uint8

const (
	Smoke Mode = iota
	Timing
)

func (m Mode) maxLaunches() uint64 {
	switch m {
	case Smoke:
		return MaxLaunches
	case Timing:
		return TimingLaunches
	}
	return 0
}

type Ready struct {
	Mode           Mode   `json:",omitempty"`
	ProtocolSHA256 string `json:",omitempty"`
	Role           launchjoin.Role
	Nonce          string
	FixtureSHA256  string
	ToolsSHA256    string
	ToolSHA256     string
	DeviceOrdinal  int
	DeviceName     string
	Major, Minor   int
}

type Request struct {
	Ordinal uint64
	Input   experiment.Input
}

type Reply struct {
	Role                 launchjoin.Role
	Nonce                string
	Key                  launchjoin.Key
	Output               int64
	Accesses, Violations uint64
	Blocks               []uint16
	SnapshotSHA256       string
}

type Done struct {
	Role      launchjoin.Role
	Nonce     string
	Completed uint64
}

func ReadReady(r io.Reader) (Ready, error)      { return Smoke.ReadReady(r) }
func WriteReady(w io.Writer, v Ready) error     { return Smoke.WriteReady(w, v) }
func ReadRequest(r io.Reader) (Request, error)  { return Smoke.ReadRequest(r) }
func WriteRequest(w io.Writer, v Request) error { return Smoke.WriteRequest(w, v) }
func ReadReply(r io.Reader) (Reply, error)      { return Smoke.ReadReply(r) }
func WriteReply(w io.Writer, v Reply) error     { return Smoke.WriteReply(w, v) }
func ReadDone(r io.Reader) (Done, error)        { return Smoke.ReadDone(r) }
func WriteDone(w io.Writer, v Done) error       { return Smoke.WriteDone(w, v) }

func (m Mode) ReadReady(r io.Reader) (Ready, error) {
	var v Ready
	err := readJSON(r, readyFrame, &v, func() error { return v.validate(m) })
	return v, err
}

func (m Mode) WriteReady(w io.Writer, v Ready) error {
	return writeJSON(w, readyFrame, v, func() error { return v.validate(m) })
}

func (m Mode) ReadRequest(r io.Reader) (Request, error) {
	raw, err := readFrame(r, requestFrame)
	if err != nil {
		return Request{}, err
	}
	if len(raw) != 10 {
		return Request{}, fmt.Errorf("invalid arithmetic request size %d", len(raw))
	}
	v := Request{
		Ordinal: binary.BigEndian.Uint64(raw),
		Input:   experiment.Input{Variant: raw[8], Value: int8(raw[9])},
	}
	return v, v.validate(m)
}

func (m Mode) WriteRequest(w io.Writer, v Request) error {
	if err := v.validate(m); err != nil {
		return err
	}
	var raw [10]byte
	binary.BigEndian.PutUint64(raw[:], v.Ordinal)
	raw[8], raw[9] = v.Input.Variant, byte(v.Input.Value)
	return writeFrame(w, requestFrame, raw[:])
}

func (m Mode) ReadReply(r io.Reader) (Reply, error) {
	var v Reply
	err := readJSON(r, replyFrame, &v, func() error { return v.validate(m) })
	return v, err
}

func (m Mode) WriteReply(w io.Writer, v Reply) error {
	return writeJSON(w, replyFrame, v, func() error { return v.validate(m) })
}

func (m Mode) ReadDone(r io.Reader) (Done, error) {
	var v Done
	err := readJSON(r, doneFrame, &v, func() error { return v.validate(m) })
	return v, err
}

func (m Mode) WriteDone(w io.Writer, v Done) error {
	return writeJSON(w, doneFrame, v, func() error { return v.validate(m) })
}

func readFrame(r io.Reader, kind byte) ([]byte, error) {
	var header [4]byte
	if _, err := io.ReadFull(r, header[:]); err != nil {
		return nil, err
	}
	if header[0] != version || header[1] != kind {
		return nil, fmt.Errorf("invalid wire header version %d kind %d, want %d/%d", header[0], header[1], version, kind)
	}
	size := binary.BigEndian.Uint16(header[2:])
	if size == 0 || size > maxBody {
		return nil, fmt.Errorf("invalid wire body size %d", size)
	}
	raw := make([]byte, size)
	if _, err := io.ReadFull(r, raw); err != nil {
		if err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return nil, fmt.Errorf("read wire body: %w", err)
	}
	return raw, nil
}

func writeFrame(w io.Writer, kind byte, raw []byte) error {
	if len(raw) == 0 || len(raw) > maxBody {
		return fmt.Errorf("invalid wire body size %d", len(raw))
	}
	frame := make([]byte, 4, 4+len(raw))
	frame[0], frame[1] = version, kind
	binary.BigEndian.PutUint16(frame[2:], uint16(len(raw)))
	frame = append(frame, raw...)
	n, err := w.Write(frame)
	if err == nil && n != len(frame) {
		err = io.ErrShortWrite
	}
	return err
}

func readJSON(r io.Reader, kind byte, v any, validate func() error) error {
	raw, err := readFrame(r, kind)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, v); err != nil {
		return err
	}
	encoded, err := json.Marshal(v)
	if err != nil {
		return err
	}
	if !bytes.Equal(raw, encoded) {
		return fmt.Errorf("noncanonical wire body for frame %d", kind)
	}
	return validate()
}

func writeJSON(w io.Writer, kind byte, v any, validate func() error) error {
	if err := validate(); err != nil {
		return err
	}
	raw, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return writeFrame(w, kind, raw)
}

func validRole(role launchjoin.Role) bool {
	return role == launchjoin.RouteA || role == launchjoin.NVBit
}

func validHex(s string, length int) bool {
	if len(s) != length {
		return false
	}
	for i := range len(s) {
		b := s[i]
		if !(b >= '0' && b <= '9' || b >= 'a' && b <= 'f') {
			return false
		}
	}
	return true
}

func (v *Ready) validate(mode Mode) error {
	if v.Mode != mode || mode.maxLaunches() == 0 ||
		(mode == Smoke && v.ProtocolSHA256 != "") ||
		(mode == Timing && !validHex(v.ProtocolSHA256, 64)) ||
		!validRole(v.Role) || !validHex(v.Nonce, 32) ||
		!validHex(v.FixtureSHA256, 64) || !validHex(v.ToolsSHA256, 64) || !validHex(v.ToolSHA256, 64) ||
		v.DeviceOrdinal != 0 || v.DeviceName == "" || len(v.DeviceName) > 128 || v.Major != 12 || v.Minor != 1 {
		return fmt.Errorf("invalid arithmetic ready frame")
	}
	return nil
}

func (v Request) validate(mode Mode) error {
	if v.Ordinal < 1 || v.Ordinal > mode.maxLaunches() || !ValidInput(v.Input) {
		return fmt.Errorf("invalid arithmetic request ordinal or input")
	}
	return nil
}

func (v *Reply) validate(mode Mode) error {
	if !validRole(v.Role) || !validHex(v.Nonce, 32) ||
		v.Key.Kernel != Kernel || v.Key.Grid != [3]uint32{1, 1, 1} ||
		v.Key.Block != [3]uint32{Lanes, 1, 1} || v.Key.Ordinal < 1 ||
		v.Key.Ordinal > mode.maxLaunches() || !validHex(v.Key.InputSHA256, 64) {
		return fmt.Errorf("invalid arithmetic reply identity")
	}
	switch v.Role {
	case launchjoin.RouteA:
		if v.Accesses == 0 || v.Violations != 0 || len(v.Blocks) != 0 || v.SnapshotSHA256 != "" {
			return fmt.Errorf("invalid Route A reply evidence")
		}
	case launchjoin.NVBit:
		if v.Accesses != 0 || v.Violations != 0 || len(v.Blocks) == 0 ||
			len(v.Blocks) > 128 || !validHex(v.SnapshotSHA256, 64) {
			return fmt.Errorf("invalid NVBit reply evidence")
		}
		for i := 1; i < len(v.Blocks); i++ {
			if v.Blocks[i-1] >= v.Blocks[i] {
				return fmt.Errorf("non-increasing NVBit block positions")
			}
		}
	}
	return nil
}

func (v *Done) validate(mode Mode) error {
	if !validRole(v.Role) || !validHex(v.Nonce, 32) || mode.maxLaunches() == 0 || v.Completed > mode.maxLaunches() {
		return fmt.Errorf("invalid arithmetic done frame")
	}
	if mode == Timing && v.Completed != TimingLaunches {
		return fmt.Errorf("arithmetic timing completed %d launches, want %d", v.Completed, TimingLaunches)
	}
	return nil
}
