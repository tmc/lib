package cudapmreg

import (
	"bytes"
	"debug/elf"
	_ "embed"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// AdmitArch reports whether arch is calibrated for cudapmreg SASS patching.
// Uncalibrated architectures return an error wrapping [cuda.ErrUnsupported].
func AdmitArch(arch sass.Arch) error {
	if arch != sass.SM121a {
		return fmt.Errorf("cudapmreg: %s: %w", arch, cuda.ErrUnsupported)
	}
	return nil
}

// AdmitDevice reports whether dev's compute capability is calibrated for
// cudapmreg probe execution. Uncalibrated devices return an error wrapping
// [cuda.ErrUnsupported].
func AdmitDevice(dev *cuda.Device) error {
	sm, err := dev.SM()
	if err != nil {
		return fmt.Errorf("cudapmreg: query device SM: %w", err)
	}
	if sm.Major != 12 || sm.Minor != 1 {
		return fmt.Errorf("cudapmreg: device %s: %w", sm.Target(), cuda.ErrUnsupported)
	}
	return nil
}

//go:embed testdata/pmprobe.cubin.hex
var cubinHex string

// Kernel is the probe kernel's entry point. Its parameters are
// (u64 out, u64 out2, u32 iters, f32 seed).
const Kernel = "pmprobe"

// Sets is the number of read points in the probe; Values is the number of
// 64-bit values stored per set: the eight counters, then the clock.
const (
	Sets   = 3
	Values = 9
)

// Special-register selectors on sm_121a, as nvdisasm names them.
const (
	SelectorClockLo uint8 = 0x50 // SR_CLOCKLO; CS2R reads it with SR_CLOCKHI
)

// PM returns the selector of SR_PM<i>. SR_PM_HI<i> is the next selector,
// and a 64-bit CS2R or CS2UR of SR_PM<i> reads both.
func PM(i int) uint8 { return 0x64 + 2*uint8(i) }

// SnapPM returns the selector of SR_SNAP_PM<i>. SR_SNAP_PM_HI<i> is the next
// selector.
func SnapPM(i int) uint8 { return 0x74 + 2*uint8(i) }

// Cubin returns the probe kernel's cubin.
func Cubin() ([]byte, error) {
	return CubinFor(sass.SM121a)
}

// CubinFor returns the probe kernel's cubin for arch.
// Uncalibrated architectures return an error wrapping [cuda.ErrUnsupported].
func CubinFor(arch sass.Arch) ([]byte, error) {
	if err := AdmitArch(arch); err != nil {
		return nil, err
	}
	b, err := hex.DecodeString(strings.Join(strings.Fields(cubinHex), ""))
	if err != nil {
		return nil, fmt.Errorf("decode cubin: %w", err)
	}
	return b, nil
}

// A Sample is one read set: the eight 64-bit counters and the clock.
type Sample struct {
	PM    [8]uint64
	Clock uint64
}

// A Reading is one thread's three samples: before the loop, after the
// loop, and after the barrier.
type Reading [Sets]Sample

// Decode splits the probe's out buffer into one Reading per thread.
func Decode(out []uint64) ([]Reading, error) {
	const n = Sets * Values
	if len(out)%n != 0 {
		return nil, fmt.Errorf("buffer has %d values, not a multiple of %d", len(out), n)
	}
	r := make([]Reading, len(out)/n)
	for t := range r {
		for s := 0; s < Sets; s++ {
			v := out[t*n+s*Values:]
			copy(r[t][s].PM[:], v[:8])
			r[t][s].Clock = v[8]
		}
	}
	return r, nil
}

// SASS opcodes (low 12 bits of an sm_121a instruction).
const (
	opCS2R  = 0x805
	opCS2UR = 0x8cb
	opS2R   = 0x919
	opS2UR  = 0x9c3
	opFFMA  = 0x223
	opBAR   = 0xb1d
)

// isRead reports whether e reads a special register.
func isRead(e sass.Encoding) bool {
	switch e.Lo & 0xfff {
	case opCS2R, opCS2UR, opS2R, opS2UR:
		return true
	}
	return false
}

// selector returns e's special-register selector.
func selector(e sass.Encoding) uint8 { return uint8(e.Hi >> 8) }

func withSelector(e sass.Encoding, sel uint8) sass.Encoding {
	e.Hi = e.Hi&^(0xff<<8) | uint64(sel)<<8
	return e
}

// Text returns the probe kernel's instructions in cubin.
func Text(cubin []byte) (addr uint64, text []sass.Encoding, err error) {
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return 0, nil, fmt.Errorf("parse cubin: %w", err)
	}
	sec := f.Section(sass.TextSectionName(Kernel))
	if sec == nil {
		return 0, nil, fmt.Errorf("no %s section", sass.TextSectionName(Kernel))
	}
	if sec.Type == elf.SHT_NOBITS || sec.Size%16 != 0 {
		return 0, nil, fmt.Errorf("malformed %s section", sec.Name)
	}
	b, err := sec.Data()
	if err != nil {
		return 0, nil, fmt.Errorf("read %s: %w", sec.Name, err)
	}
	for i := 0; i < len(b); i += 16 {
		text = append(text, sass.Encoding{
			Lo: binary.LittleEndian.Uint64(b[i:]),
			Hi: binary.LittleEndian.Uint64(b[i+8:]),
		})
	}
	return sec.Addr, text, nil
}

// probeSelector reports whether sel is one the probe reads in a set:
// an SR_PM, an SR_SNAP_PM or SR_CLOCKLO.
func probeSelector(sel uint8) bool {
	return sel == SelectorClockLo || sel >= PM(0) && sel <= SnapPM(7)+1
}

// sets returns the indices in text of the probe's reads, grouped by set in
// program order.
func sets(text []sass.Encoding) ([Sets][]int, error) {
	var idx []int
	for i, e := range text {
		if isRead(e) && probeSelector(selector(e)) {
			idx = append(idx, i)
		}
	}
	var out [Sets][]int
	if len(idx) != Sets*Values {
		return out, fmt.Errorf("found %d counter and clock reads, want %d", len(idx), Sets*Values)
	}
	for s := range out {
		out[s] = idx[s*Values : (s+1)*Values]
	}
	return out, nil
}

// ErrOrder means the compiled probe does not read its sets where the
// PTX places them.
var ErrOrder = errors.New("probe reads are out of place")

// CheckOrder verifies that text reads set 0 before every FFMA, set 1 after
// every FFMA and before the barrier, and set 2 after the barrier, and that
// each set reads the clock and eight distinct counters.
func CheckOrder(text []sass.Encoding) error {
	groups, err := sets(text)
	if err != nil {
		return fmt.Errorf("%w: %w", ErrOrder, err)
	}
	firstFFMA, lastFFMA, bar := -1, -1, -1
	for i, e := range text {
		switch e.Lo & 0xfff {
		case opFFMA:
			if firstFFMA < 0 {
				firstFFMA = i
			}
			lastFFMA = i
		case opBAR:
			if bar >= 0 {
				return fmt.Errorf("%w: more than one barrier", ErrOrder)
			}
			bar = i
		}
	}
	if firstFFMA < 0 || bar < 0 {
		return fmt.Errorf("%w: no FFMA loop or no barrier", ErrOrder)
	}
	for s, g := range groups {
		lo, hi := 0, len(text)
		switch s {
		case 0:
			hi = firstFFMA
		case 1:
			lo, hi = lastFFMA+1, bar
		case 2:
			lo = bar + 1
		}
		clocks, pms := 0, map[uint8]bool{}
		for _, i := range g {
			if i < lo || i >= hi {
				return fmt.Errorf("%w: set %d read at instruction %d, outside [%d, %d)", ErrOrder, s, i, lo, hi)
			}
			if sel := selector(text[i]); sel == SelectorClockLo {
				clocks++
			} else {
				pms[sel] = true
			}
		}
		if clocks != 1 || len(pms) != 8 {
			return fmt.Errorf("%w: set %d reads %d clocks and %d distinct counters", ErrOrder, s, clocks, len(pms))
		}
	}
	return nil
}

// Retarget returns cubin with the selector of every counter read in the
// given sets replaced by to(old), for each old selector where to reports
// true. The clock reads are never retargeted. The text section is patched
// in place through [sass.CubinImage.Apply], which refuses if any patched
// byte is not the instruction this function decoded.
//
// ptxas also writes a second copy of the kernel's text, the section
// .nv.capmerc.text.pmprobe, which the patch would leave stale. Retarget
// removes it first with [elfinspect.StripCapmerc], so the result has no
// unpatched mirror and passes [sass.PatchedImage.Loadable].
func Retarget(cubin []byte, inSets []int, to func(old uint8) (uint8, bool)) (sass.PatchedImage, error) {
	smNum, err := elfinspect.Arch(bytes.NewReader(cubin))
	if err != nil {
		return sass.PatchedImage{}, fmt.Errorf("parse cubin arch: %w", err)
	}
	if smNum != 121 {
		return sass.PatchedImage{}, fmt.Errorf("cudapmreg: sm_%d: %w", smNum, cuda.ErrUnsupported)
	}
	addr, text, err := Text(cubin)
	if err != nil {
		return sass.PatchedImage{}, err
	}
	groups, err := sets(text)
	if err != nil {
		return sass.PatchedImage{}, err
	}
	var plans []sass.MutationPlan
	for _, s := range inSets {
		if s < 0 || s >= Sets {
			return sass.PatchedImage{}, fmt.Errorf("no set %d", s)
		}
		for _, i := range groups[s] {
			old := selector(text[i])
			if old == SelectorClockLo {
				continue
			}
			sel, ok := to(old)
			if !ok {
				continue
			}
			plans = append(plans, sass.MutationPlan{
				Function: Kernel,
				Index:    i,
				Address:  addr + uint64(i)*16,
				Before:   text[i],
				After:    withSelector(text[i], sel),
			})
		}
	}
	stripped, _, err := elfinspect.StripCapmerc(cubin, Kernel)
	if err != nil {
		return sass.PatchedImage{}, err
	}
	im, err := sass.OpenCubin(stripped)
	if err != nil {
		return sass.PatchedImage{}, err
	}
	return im.Apply(Kernel, plans)
}
