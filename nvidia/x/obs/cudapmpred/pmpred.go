package cudapmpred

import (
	"encoding/binary"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// PMPred represents the 2-bit performance monitor trigger field in sm_121a SASS.
// It is encoded in bits [103:102] of the 128-bit instruction word (bits [39:38] of Hi).
type PMPred uint8

const (
	// PMN indicates no performance monitor event trigger (default).
	PMN PMPred = 0

	// PM1 triggers performance monitor event 1 upon instruction execution.
	PM1 PMPred = 1

	// PM2 triggers performance monitor event 2 upon instruction execution.
	PM2 PMPred = 2

	// PM3 triggers performance monitor event 3 upon instruction execution.
	PM3 PMPred = 3
)

const (
	fPMPredShift = 38 // within Hi word (word bit 102)
	fPMPredWidth = 2  // 2 bits: 102 and 103
	fPMPredMask  = (1 << fPMPredWidth) - 1
)

func (p PMPred) String() string {
	switch p {
	case PMN:
		return "PMN"
	case PM1:
		return "PM1"
	case PM2:
		return "PM2"
	case PM3:
		return "PM3"
	default:
		return fmt.Sprintf("PMPred(%d)", uint8(p))
	}
}

// ParsePMPred parses a performance monitor trigger name.
func ParsePMPred(s string) (PMPred, error) {
	switch strings.ToUpper(strings.TrimSpace(s)) {
	case "PMN", "NONE", "0":
		return PMN, nil
	case "PM1", "1":
		return PM1, nil
	case "PM2", "2":
		return PM2, nil
	case "PM3", "3":
		return PM3, nil
	default:
		return PMN, fmt.Errorf("unknown pm_pred %q: valid options are PMN, PM1, PM2, PM3", s)
	}
}

// EncodePMPred encodes the pm_pred field into enc on the specified architecture.
// Only [sass.SM121a] is calibrated for pm_pred bit positioning.
func EncodePMPred(enc sass.Encoding, pred PMPred, arch sass.Arch) (sass.Encoding, error) {
	if arch != sass.SM121a {
		return sass.Encoding{}, fmt.Errorf("%w: pm_pred encoding is calibrated for %s only, not %s", cuda.ErrUnsupported, sass.SM121a, arch)
	}
	if pred > PM3 {
		return sass.Encoding{}, fmt.Errorf("pm_pred %d out of range: must be 0..3 (PMN, PM1, PM2, PM3)", pred)
	}
	hi := enc.Hi &^ (uint64(fPMPredMask) << fPMPredShift)
	hi |= uint64(pred&fPMPredMask) << fPMPredShift
	return sass.Encoding{Lo: enc.Lo, Hi: hi}, nil
}

// DecodePMPred extracts the pm_pred field from enc on the specified architecture.
func DecodePMPred(enc sass.Encoding, arch sass.Arch) (PMPred, error) {
	if arch != sass.SM121a {
		return PMN, fmt.Errorf("%w: pm_pred decoding is calibrated for %s only, not %s", cuda.ErrUnsupported, sass.SM121a, arch)
	}
	val := PMPred((enc.Hi >> fPMPredShift) & fPMPredMask)
	return val, nil
}

// AdmitArch reports whether arch is calibrated for cudapmpred SASS patching.
// Uncalibrated architectures return an error wrapping [cuda.ErrUnsupported].
func AdmitArch(arch sass.Arch) error {
	if arch != sass.SM121a {
		return fmt.Errorf("cudapmpred: %s: %w", arch, cuda.ErrUnsupported)
	}
	return nil
}

// AdmitDevice reports whether dev's compute capability is calibrated for
// cudapmpred execution. Uncalibrated devices return an error wrapping
// [cuda.ErrUnsupported].
func AdmitDevice(dev *cuda.Device) error {
	sm, err := dev.SM()
	if err != nil {
		return fmt.Errorf("cudapmpred: query device SM: %w", err)
	}
	if sm.Major != 12 || sm.Minor != 1 {
		return fmt.Errorf("cudapmpred: device %s: %w", sm.Target(), cuda.ErrUnsupported)
	}
	return nil
}

// PatchInstructionBytes patches the 16-byte SASS instruction at offset in raw
// for the calibrated sm_121a encoding.
func PatchInstructionBytes(raw []byte, offset int, pred PMPred) error {
	return PatchInstructionBytesFor(raw, offset, pred, sass.SM121a)
}

// PatchInstructionBytesFor patches the 16-byte SASS instruction at offset in
// raw for arch. Uncalibrated architectures return an error wrapping
// [cuda.ErrUnsupported].
func PatchInstructionBytesFor(raw []byte, offset int, pred PMPred, arch sass.Arch) error {
	if err := AdmitArch(arch); err != nil {
		return err
	}
	if offset < 0 || offset+16 > len(raw) {
		return fmt.Errorf("instruction offset %#x out of range (length %d)", offset, len(raw))
	}
	lo := binary.LittleEndian.Uint64(raw[offset : offset+8])
	hi := binary.LittleEndian.Uint64(raw[offset+8 : offset+16])
	enc, err := EncodePMPred(sass.Encoding{Lo: lo, Hi: hi}, pred, arch)
	if err != nil {
		return fmt.Errorf("encode pm_pred at %#x: %w", offset, err)
	}
	binary.LittleEndian.PutUint64(raw[offset:offset+8], enc.Lo)
	binary.LittleEndian.PutUint64(raw[offset+8:offset+16], enc.Hi)
	return nil
}

// PTXBaseline describes an audited PTX performance counter or trigger instruction.
type PTXBaseline struct {
	Name         string // PTX identifier (%pm0, pmevent, etc.)
	SASSMnemonic string // Lowered SASS mnemonic (CS2R.32, PMTRIG, etc.)
	SRIndex      uint8  // Special register index in SASS (100 for PM0, etc.)
	BitWidth     int    // Counter bit width (32 or 64)
}

// AuditPTXBaselines returns the audited lowering of PTX performance monitor
// registers and pmevent instructions on sm_121a.
func AuditPTXBaselines() []PTXBaseline {
	return []PTXBaseline{
		{Name: "%pm0", SASSMnemonic: "CS2R.32", SRIndex: 100, BitWidth: 32},
		{Name: "%pm1", SASSMnemonic: "CS2R.32", SRIndex: 102, BitWidth: 32},
		{Name: "%pm2", SASSMnemonic: "CS2R.32", SRIndex: 104, BitWidth: 32},
		{Name: "%pm3", SASSMnemonic: "CS2R.32", SRIndex: 106, BitWidth: 32},
		{Name: "%pm4", SASSMnemonic: "CS2R.32", SRIndex: 108, BitWidth: 32},
		{Name: "%pm5", SASSMnemonic: "CS2R.32", SRIndex: 110, BitWidth: 32},
		{Name: "%pm6", SASSMnemonic: "CS2R.32", SRIndex: 112, BitWidth: 32},
		{Name: "%pm7", SASSMnemonic: "CS2R.32", SRIndex: 114, BitWidth: 32},
		{Name: "%pm0_64", SASSMnemonic: "CS2R", SRIndex: 100, BitWidth: 64},
		{Name: "%pm1_64", SASSMnemonic: "CS2R", SRIndex: 102, BitWidth: 64},
		{Name: "%pm2_64", SASSMnemonic: "CS2R", SRIndex: 104, BitWidth: 64},
		{Name: "%pm3_64", SASSMnemonic: "CS2R", SRIndex: 106, BitWidth: 64},
		{Name: "%pm4_64", SASSMnemonic: "CS2R", SRIndex: 108, BitWidth: 64},
		{Name: "%pm5_64", SASSMnemonic: "CS2R", SRIndex: 110, BitWidth: 64},
		{Name: "%pm6_64", SASSMnemonic: "CS2R", SRIndex: 112, BitWidth: 64},
		{Name: "%pm7_64", SASSMnemonic: "CS2R", SRIndex: 114, BitWidth: 64},
		{Name: "pmevent", SASSMnemonic: "PMTRIG", SRIndex: 0, BitWidth: 32},
	}
}
