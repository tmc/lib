package egservecmd

import (
	"fmt"
	"math/bits"
	"regexp"
	"strconv"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// sassHiWordRe matches the line nvdisasm -hex prints below an instruction:
// the high word of its encoding, alone.
var sassHiWordRe = regexp.MustCompile(`^\s*/\*\s*(0x[0-9a-fA-F]{16})\s*\*/\s*$`)

// sassHiWord returns the encoding word on line, if line holds only one.
func sassHiWord(line string) (uint64, bool) {
	m := sassHiWordRe.FindStringSubmatch(line)
	if m == nil {
		return 0, false
	}
	w, err := strconv.ParseUint(m[1], 0, 64)
	return w, err == nil
}

// parseEncodingWord parses a "0x..." encoding word, returning 0 for none.
func parseEncodingWord(s string) uint64 {
	w, err := strconv.ParseUint(s, 0, 64)
	if err != nil {
		return 0
	}
	return w
}

// withControl returns in with its control fields decoded by cudasass from
// the encoding its listing carried. Where the listing had no encoding, or
// cudasass has no control-field calibration for arch (it has one for
// sm_121a only), the fields are zero: unknown, not zero cycles.
func withControl(in AnnotatedSASSInst, arch string) AnnotatedSASSInst {
	in.ControlStall, in.WaitMask, in.ScoreboardWeight = 0, "", 0
	cc, err := sass.DecodeControl(in.enc, sass.Arch(arch))
	if err != nil {
		return in
	}
	in.ControlStall = int(cc.Stall)
	in.WaitMask = fmt.Sprintf("%#02x", cc.WaitMask)
	in.ScoreboardWeight = bits.OnesCount8(cc.WaitMask)
	return in
}

// withControls applies withControl to each of insts.
func withControls(insts []AnnotatedSASSInst, arch string) []AnnotatedSASSInst {
	out := make([]AnnotatedSASSInst, len(insts))
	for i, in := range insts {
		out[i] = withControl(in, arch)
	}
	return out
}
