package mioprobe

import (
	"bytes"
	"encoding/binary"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// isPatchCalibrated reports whether sm has calibrated S2R/S2UR selector
// bit-positions for [PatchSelector].
func isPatchCalibrated(sm cuda.SM) bool {
	return sm.Major == 12 && sm.Minor == 1
}

// Low twelve bits of the sm_121a instructions PatchSelector rewrites, as
// nvdisasm 13.0 decodes them.
const (
	opS2R  = 0x919
	opS2UR = 0x9c3
)

// The special-register selector is bits 8-15 of an S2R's high word
// (lane 173, cuda-autodiscovery s2r.Word.WithSelector). That S2UR keeps it
// in the same place is checked by disassembling the patched kernel.
const (
	selShift = 8
	selMask  = 0xff
)

// PatchSelector returns a copy of cubin with the special-register selector
// of the S2R or S2UR at each of offsets, relative to the start of
// .text.<Kernel>, replaced by sel. Only that byte of each instruction
// changes, so the scoreboard and stall bits ptxas chose stay.
//
// The kernel's .nv.capmerc mirror of its text is left as it is.
func PatchSelector(cubin []byte, offsets []uint64, sel uint8) ([]byte, error) {
	smNum, err := elfinspect.Arch(bytes.NewReader(cubin))
	if err != nil {
		return nil, fmt.Errorf("patch selector: %w", err)
	}
	if !isPatchCalibrated(cuda.SM{Major: smNum / 10, Minor: smNum % 10}) {
		return nil, fmt.Errorf("patch selector: sm_%d: %w", smNum, cuda.ErrUnsupported)
	}
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return nil, fmt.Errorf("patch selector: %w", err)
	}
	sec := f.Section(".text." + Kernel)
	if sec == nil {
		return nil, fmt.Errorf("patch selector: no .text.%s section", Kernel)
	}
	if sec.Offset+sec.Size > uint64(len(cubin)) || sec.Size%16 != 0 {
		return nil, fmt.Errorf("patch selector: malformed .text.%s section", Kernel)
	}
	if len(offsets) == 0 {
		return nil, fmt.Errorf("patch selector: no offsets")
	}
	out := bytes.Clone(cubin)
	for _, off := range offsets {
		if off%16 != 0 || off+16 > sec.Size {
			return nil, fmt.Errorf("patch selector: offset %#x outside .text.%s", off, Kernel)
		}
		at := sec.Offset + off
		lo := binary.LittleEndian.Uint64(out[at:])
		if op := lo & 0xfff; op != opS2R && op != opS2UR {
			return nil, fmt.Errorf("patch selector: instruction at %#x has opcode %#x, want S2R or S2UR", off, op)
		}
		hi := binary.LittleEndian.Uint64(out[at+8:])
		hi = hi&^(selMask<<selShift) | uint64(sel)<<selShift
		binary.LittleEndian.PutUint64(out[at+8:], hi)
	}
	return out, nil
}
