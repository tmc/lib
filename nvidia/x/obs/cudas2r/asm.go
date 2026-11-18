package cudas2r

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

const (
	opS2R  = 0x919
	opS2UR = 0x9c3
	opCS2R = 0x805

	fOpcode  = 0
	fPred    = 12
	fPredNeg = 15
	fDest    = 16
	fRegW    = 8
	fSpecial = 8 // within Hi
)

func put(w uint64, shift, width uint, v uint64) uint64 {
	mask := uint64(1)<<width - 1
	return (w &^ (mask << shift)) | ((v & mask) << shift)
}

func parsePred(pred string) (reg, neg uint64, err error) {
	p := strings.TrimSpace(pred)
	if p == "" || p == "@PT" || p == "PT" {
		return 7, 0, nil // PT is 7
	}
	p = strings.TrimPrefix(p, "@")
	if strings.HasPrefix(p, "!") {
		neg, p = 1, p[1:]
	}
	if !strings.HasPrefix(p, "P") {
		return 0, 0, fmt.Errorf("invalid predicate register %q", pred)
	}
	var num int
	if _, err := fmt.Sscanf(p, "P%d", &num); err != nil || num < 0 || num > 7 {
		return 0, 0, fmt.Errorf("invalid predicate register %q", pred)
	}
	return uint64(num), neg, nil
}

func predLoBase(opcode uint64, pred string) (uint64, error) {
	preg, pneg, err := parsePred(pred)
	if err != nil {
		return 0, err
	}
	lo := opcode
	lo = put(lo, fPred, 3, preg)
	lo = put(lo, fPredNeg, 1, pneg)
	return lo, nil
}

// EncodeS2R encodes a 128-bit sm_121a S2R Rd, SR instruction.
func EncodeS2R(rd uint8, srIndex uint8, pred string, c sass.ControlCode) (sass.Encoding, error) {
	lo, err := predLoBase(opS2R, pred)
	if err != nil {
		return sass.Encoding{}, err
	}
	lo = put(lo, fDest, fRegW, uint64(rd))
	hi := put(0, fSpecial, 8, uint64(srIndex))
	return sass.EncodeControl(sass.Encoding{Lo: lo, Hi: hi}, c, sass.SM121a)
}

// EncodeS2UR encodes a 128-bit sm_121a S2UR URd, SR instruction.
func EncodeS2UR(urd uint8, srIndex uint8, pred string, c sass.ControlCode) (sass.Encoding, error) {
	lo, err := predLoBase(opS2UR, pred)
	if err != nil {
		return sass.Encoding{}, err
	}
	lo = put(lo, fDest, fRegW, uint64(urd))
	hi := put(0, fSpecial, 8, uint64(srIndex))
	return sass.EncodeControl(sass.Encoding{Lo: lo, Hi: hi}, c, sass.SM121a)
}

// EncodeCS2R encodes a 128-bit sm_121a CS2R Rd, SR instruction (32-bit or 64-bit pair).
func EncodeCS2R(rd uint8, srIndex uint8, is64 bool, pred string, c sass.ControlCode) (sass.Encoding, error) {
	lo, err := predLoBase(opCS2R, pred)
	if err != nil {
		return sass.Encoding{}, err
	}
	lo = put(lo, fDest, fRegW, uint64(rd))
	hi := put(0, fSpecial, 8, uint64(srIndex))
	if is64 {
		hi |= (1 << 16) // bit 16 in Hi flags 64-bit pair
	}
	return sass.EncodeControl(sass.Encoding{Lo: lo, Hi: hi}, c, sass.SM121a)
}
