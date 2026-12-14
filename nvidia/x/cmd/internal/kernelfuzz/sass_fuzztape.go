package kernelfuzz

import (
	"bytes"
	"cmp"
	"context"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/internal/nvdisasmoracle"
	"github.com/tmc/lib/nvidia/x/cuda"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/host/sys"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// SASSFuzzTargets lists the targets [nvdisasmoracle.WrapCUBIN] can wrap,
// ordered by e_flags so a seed selects the same target on every run.
var SASSFuzzTargets = func() []sass.Arch {
	var targets []sass.Arch
	for sm := range nvdisasmoracle.EFlags {
		targets = append(targets, sass.Arch(sm))
	}
	slices.SortFunc(targets, func(a, b sass.Arch) int {
		flags := nvdisasmoracle.EFlags
		return cmp.Or(cmp.Compare(flags[string(a)], flags[string(b)]), cmp.Compare(a, b))
	})
	return targets
}()

// sassControlBitMask covers the sm_121a scheduling control bits in Encoding.Hi:
// stall [108:105], yield [109], write barrier [112:110], read barrier [115:113],
// wait mask [121:116], reuse/batch [124:122], and ignored bit [125].
// In Hi (bits 64..127), these occupy bits 41..61.
const sassControlBitMask uint64 = ((1 << 21) - 1) << 41

// SASSFuzzCase is one structured SASS instruction and control-word fuzz case
// drawn from a [fuzztape.Tape].
type SASSFuzzCase struct {
	Arch        sass.Arch
	Encoding    sass.Encoding
	Control     sass.ControlCode
	ValidCtrl   bool
	Synthesized bool
	Kind        string
}

// DefaultSASSSeeds returns count deterministic byte seeds suitable for seeding
// SASS fuzztape tests and Go fuzz targets.
func DefaultSASSSeeds(count int) [][]byte {
	seeds := make([][]byte, 0, count)
	for i := range count {
		switch i {
		case 0:
			seeds = append(seeds, nil)
		case 1:
			seeds = append(seeds, make([]byte, 64))
		case 2:
			seeds = append(seeds, bytes.Repeat([]byte{0xff}, 64))
		default:
			buf := make([]byte, 96)
			state := uint64(i)*0x9e3779b97f4a7c15 ^ 0x94d049bb133111eb
			for off := 0; off < len(buf); off += 8 {
				state ^= state >> 30
				state *= 0xbf58476d1ce4e5b9
				state ^= state >> 27
				state *= 0x94d049bb133111eb
				state ^= state >> 31
				binary.LittleEndian.PutUint64(buf[off:], state)
			}
			seeds = append(seeds, buf)
		}
	}
	return seeds
}

// GenerateSASSControlFromTape draws a [sass.ControlCode] from tape.
// When validOnly is true, every field is constrained to legal bit widths and
// the reuse/batch/yield mutual-exclusion invariant.
func GenerateSASSControlFromTape(tape *fuzztape.Tape, validOnly bool) sass.ControlCode {
	if validOnly {
		yield := tape.Bool()
		c := sass.ControlCode{
			Stall:         uint8(tape.IntN(16)),
			Yield:         yield,
			WriteBarrier:  uint8(tape.IntN(sass.NoBarrier + 1)),
			ReadBarrier:   uint8(tape.IntN(sass.NoBarrier + 1)),
			WaitMask:      uint8(tape.IntN(64)),
			IgnoredBit125: tape.Bool(),
		}
		if yield {
			if tape.Bool() {
				c.Reuse = uint8(tape.IntN(8))
			} else {
				c.Batch = uint8(tape.IntN(8))
			}
		} else {
			c.Batch = uint8(tape.IntN(8))
		}
		return c
	}
	return sass.ControlCode{
		Stall:         tape.Byte() & 0x1f,
		Yield:         tape.Bool(),
		WriteBarrier:  tape.Byte() & 0x0f,
		ReadBarrier:   tape.Byte() & 0x0f,
		WaitMask:      tape.Byte() & 0x7f,
		Reuse:         tape.Byte() & 0x0f,
		Batch:         tape.Byte() & 0x0f,
		IgnoredBit125: tape.Bool(),
	}
}

var sassPredicates = []string{
	"", "@P0", "@P1", "@P2", "@P3", "@P4", "@P5", "@P6",
	"@!P0", "@!P1", "@!P2", "@!P3", "@!P4", "@!P5", "@!P6",
}

// sassSharedReuseOpcodes are the 13-bit opcodes in sass that span both reuse
// and non-reuse instruction classes.
var sassSharedReuseOpcodes = []uint16{0x430, 0x803, 0x83e, 0x1c3e, 0x1e30}

func synthesizeSASSFromTape(tape *fuzztape.Tape, ctrl sass.ControlCode) (sass.Encoding, string) {
	// Synthesized instructions with no reuse slots reject non-zero Reuse;
	// keep Reuse/Batch clean for the base encoder call.
	baseCtrl := ctrl
	baseCtrl.Reuse = 0
	if baseCtrl.Yield {
		baseCtrl.Batch = 0
	}
	pred := tape.Pick(sassPredicates)
	switch tape.IntN(5) {
	case 0:
		if enc, err := sass.EncodeNOP(pred, baseCtrl); err == nil {
			return enc, "synth-nop"
		}
	case 1:
		rd := uint8(tape.IntN(255))
		imm := uint32(tape.Uint64())
		if enc, err := sass.EncodeMOVImm32(rd, imm, pred, baseCtrl); err == nil {
			return enc, "synth-mov-imm32"
		}
	case 2:
		urd := uint8(tape.IntN(63))
		imm := uint32(tape.Uint64())
		if enc, err := sass.EncodeUMOVImm32(urd, imm, pred, baseCtrl); err == nil {
			return enc, "synth-umov-imm32"
		}
	case 3:
		rd := uint8(tape.IntN(255))
		urs := uint8(tape.IntN(63))
		if enc, err := sass.EncodeMOVUR(rd, urs, pred, baseCtrl); err == nil {
			return enc, "synth-mov-ur"
		}
	default:
		rd := uint8(tape.IntN(255))
		if enc, err := sass.EncodeCS2RClockLo(rd, pred, baseCtrl); err == nil {
			return enc, "synth-cs2r-clocklo"
		}
	}
	enc, _ := sass.EncodeNOP("", sass.ControlCode{WriteBarrier: sass.NoBarrier, ReadBarrier: sass.NoBarrier})
	return enc, "synth-nop-fallback"
}

// GenerateSASSFromTape produces a structured [SASSFuzzCase] from tape across
// [SASSFuzzTargets].
func GenerateSASSFromTape(tape *fuzztape.Tape) SASSFuzzCase {
	arch := tape.Pick(SASSFuzzTargets)
	// Generate valid control codes ~75% of the time and arbitrary ones ~25%.
	validCtrl := tape.IntN(4) != 0
	ctrl := GenerateSASSControlFromTape(tape, validCtrl)

	tc := SASSFuzzCase{
		Arch:      arch,
		Control:   ctrl,
		ValidCtrl: validCtrl,
	}

	switch tape.IntN(4) {
	case 0:
		tc.Encoding = sass.Encoding{Lo: tape.Uint64(), Hi: tape.Uint64()}
		tc.Kind = "raw-128"
	case 1:
		synthCtrl := ctrl
		if !validCtrl {
			synthCtrl = GenerateSASSControlFromTape(tape, true)
		}
		enc, kind := synthesizeSASSFromTape(tape, synthCtrl)
		if tape.Bool() {
			// Optionally set ignored bit 125 (bit 61 of Hi) to exercise clearing.
			enc.Hi |= 1 << 61
		}
		tc.Encoding = enc
		tc.Synthesized = true
		tc.Kind = kind
	case 2:
		base := sass.Encoding{Lo: tape.Uint64(), Hi: tape.Uint64()}
		if base.Lo == 0 && base.Hi == 0 {
			base.Lo = 1
		}
		if validCtrl {
			if stamped, err := sass.EncodeControl(base, ctrl, sass.SM121a); err == nil {
				base = stamped
			}
		}
		tc.Encoding = base
		tc.Kind = "raw-with-control"
	default:
		op13 := tape.Pick(sassSharedReuseOpcodes)
		lo := (tape.Uint64() &^ 0xfff) | uint64(op13&0xfff)
		hi := tape.Uint64() &^ (uint64(1) << 27)
		if op13&(1<<12) != 0 {
			hi |= uint64(1) << 27
		}
		tc.Encoding = sass.Encoding{Lo: lo, Hi: hi}
		tc.Kind = "shared-reuse-opcode"
	}
	return tc
}

// GenerateSASS decodes raw into a [fuzztape.Tape] and generates a [SASSFuzzCase].
func GenerateSASS(raw []byte) SASSFuzzCase {
	return GenerateSASSFromTape(fuzztape.New(raw))
}

// EdgeSASSWords returns boundary 128-bit instruction words (zero, all-ones,
// single-bit, control-field extremes, and synthesized instructions) for
// deterministic property testing.
func EdgeSASSWords() []sass.Encoding {
	words := []sass.Encoding{
		{Lo: 0, Hi: 0},
		{Lo: ^uint64(0), Hi: ^uint64(0)},
		{Lo: 1, Hi: 0},
		{Lo: 0, Hi: 1},
		{Lo: 0, Hi: 1 << 61},        // ignored bit 125 only
		{Lo: 0x918, Hi: 0},          // NOP opcode with zero Hi
		{Lo: 0x918, Hi: ^uint64(0)}, // NOP opcode with all-ones Hi
		{Lo: 0x430, Hi: sassControlBitMask},
		{Lo: 0x803, Hi: 1 << 45},   // yield bit set
		{Lo: 0x83e, Hi: 0x7 << 58}, // reuse/batch bits set without yield
	}
	validCtrl := sass.ControlCode{
		Stall:        5,
		Yield:        true,
		WriteBarrier: sass.NoBarrier,
		ReadBarrier:  sass.NoBarrier,
		WaitMask:     0x15,
	}
	if enc, err := sass.EncodeNOP("", validCtrl); err == nil {
		words = append(words, enc)
	}
	if enc, err := sass.EncodeMOVImm32(4, 0xdeadbeef, "@P0", validCtrl); err == nil {
		words = append(words, enc)
	}
	if enc, err := sass.EncodeUMOVImm32(8, 0x12345678, "", validCtrl); err == nil {
		words = append(words, enc)
	}
	if enc, err := sass.EncodeMOVUR(2, 6, "@!P1", validCtrl); err == nil {
		words = append(words, enc)
	}
	if enc, err := sass.EncodeCS2RClockLo(1, "", validCtrl); err == nil {
		words = append(words, enc)
	}
	return words
}

// CheckSASSFuzzCase verifies host-only invariants for tc without invoking any
// GPU or external toolkit binary:
//   - nvdisasmoracle.EFlagsFor, EncodeWord, and WrapCUBIN ELF integrity
//   - zero panics across sass.Decode, sass.DecodeCUBIN, sass.DecodeControl,
//     and sass.EncodeControl on arbitrary 128-bit words
//   - fail-closed cuda.ErrUnsupported on uncalibrated or unsupported targets
//   - DecodeControl / EncodeControl round-trip, non-control bit preservation,
//     ignored bit 125 clearing, and idempotence on calibrated targets
func CheckSASSFuzzCase(tc SASSFuzzCase) error {
	eflags, ok := nvdisasmoracle.EFlagsFor(string(tc.Arch))
	if !ok {
		return fmt.Errorf("nvdisasmoracle.EFlagsFor(%q): missing e_flags", tc.Arch)
	}

	word := tc.Encoding.Bytes()
	oracleWord := nvdisasmoracle.EncodeWord(tc.Encoding.Lo, tc.Encoding.Hi)
	if word != oracleWord {
		return fmt.Errorf("Encoding.Bytes() %x != nvdisasmoracle.EncodeWord %x", word, oracleWord)
	}

	cubin, err := nvdisasmoracle.WrapCUBIN(eflags, "fuzz", word[:])
	if err != nil {
		return fmt.Errorf("WrapCUBIN(%s): %w", tc.Arch, err)
	}
	ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return fmt.Errorf("parse wrapped cubin ELF(%s): %w", tc.Arch, err)
	}
	defer ef.Close()
	if ef.Machine != elf.EM_CUDA {
		return fmt.Errorf("wrapped cubin machine = %v, want EM_CUDA", ef.Machine)
	}
	if len(cubin) < 52 {
		return fmt.Errorf("wrapped cubin too short (%d bytes)", len(cubin))
	}
	if gotFlags := binary.LittleEndian.Uint32(cubin[48:52]); gotFlags != eflags {
		return fmt.Errorf("wrapped cubin e_flags = %#x, want %#x", gotFlags, eflags)
	}
	sec := ef.Section(".text.fuzz")
	if sec == nil {
		return fmt.Errorf("wrapped cubin missing .text.fuzz section")
	}
	secData, err := sec.Data()
	if err != nil {
		return fmt.Errorf("read .text.fuzz: %w", err)
	}
	if !bytes.Equal(secData, word[:]) {
		return fmt.Errorf(".text.fuzz payload = %x, want %x", secData, word)
	}

	// Native CUBIN decode must never panic; without ISA tables it fails closed
	// with ErrNoISATables (which wraps cuda.ErrUnsupported).
	if _, err := sass.DecodeCUBIN(cubin); err != nil {
		if errors.Is(err, sass.ErrNoISATables) && !errors.Is(err, cuda.ErrUnsupported) {
			return fmt.Errorf("DecodeCUBIN ErrNoISATables does not wrap cuda.ErrUnsupported: %v", err)
		}
	}

	// Native single-word decode must never panic.
	di, decErr := sass.Decode(string(tc.Arch), word)
	if err := checkSASSDecodeArch(tc.Arch, decErr); err != nil {
		return err
	}
	if decErr == nil {
		_ = di.Instruction(0, tc.Encoding)
		_, _ = di.DefsUses()
		if di.HasControl && tc.Arch == sass.SM121a && tc.Encoding.Present() {
			ctrl, err := sass.DecodeControl(tc.Encoding, tc.Arch)
			if err != nil {
				return fmt.Errorf("DecodeControl after native Decode(%s): %w", tc.Arch, err)
			}
			if di.Control != ctrl {
				return fmt.Errorf("Decode(%s).Control = %+v, DecodeControl = %+v", tc.Arch, di.Control, ctrl)
			}
		}
	}

	// Control-code decode/encode invariants.
	if tc.Arch != sass.SM121a {
		if _, err := sass.DecodeControl(tc.Encoding, tc.Arch); !errors.Is(err, cuda.ErrUnsupported) {
			return fmt.Errorf("DecodeControl(%s): got err=%v, want cuda.ErrUnsupported", tc.Arch, err)
		}
		if _, err := sass.EncodeControl(tc.Encoding, tc.Control, tc.Arch); !errors.Is(err, cuda.ErrUnsupported) {
			return fmt.Errorf("EncodeControl(%s): got err=%v, want cuda.ErrUnsupported", tc.Arch, err)
		}
		return nil
	}

	// Calibrated arch (SM121a).
	if !tc.Encoding.Present() {
		_, err := sass.DecodeControl(tc.Encoding, tc.Arch)
		var cde *sass.ControlDecodeError
		if !errors.As(err, &cde) || !cde.MissingEncoding {
			return fmt.Errorf("DecodeControl(zero, %s): got err=%v, want MissingEncoding ControlDecodeError", tc.Arch, err)
		}
		if errors.Is(err, cuda.ErrUnsupported) {
			return fmt.Errorf("DecodeControl(zero, %s): MissingEncoding error unexpectedly wraps cuda.ErrUnsupported", tc.Arch)
		}
	} else {
		ctrl, err := sass.DecodeControl(tc.Encoding, tc.Arch)
		if err != nil {
			return fmt.Errorf("DecodeControl(%s, %s): %w", tc.Encoding, tc.Arch, err)
		}
		if err := ctrl.Valid(); err != nil {
			return fmt.Errorf("decoded control %+v invalid: %w", ctrl, err)
		}
		if ctrl.String() == "" {
			return fmt.Errorf("decoded control %+v has empty String()", ctrl)
		}
		re, err := sass.EncodeControl(tc.Encoding, ctrl, tc.Arch)
		if err != nil {
			return fmt.Errorf("EncodeControl round-trip(%s, %+v): %w", tc.Encoding, ctrl, err)
		}
		if re.Lo != tc.Encoding.Lo {
			return fmt.Errorf("EncodeControl modified Lo: got %#x, want %#x", re.Lo, tc.Encoding.Lo)
		}
		if re.Hi&^sassControlBitMask != tc.Encoding.Hi&^sassControlBitMask {
			return fmt.Errorf("EncodeControl modified non-control Hi bits: got %#x, want %#x",
				re.Hi&^sassControlBitMask, tc.Encoding.Hi&^sassControlBitMask)
		}
		if re.Present() {
			ctrl2, err := sass.DecodeControl(re, tc.Arch)
			if err != nil {
				return fmt.Errorf("re-DecodeControl(%s): %w", re, err)
			}
			want := ctrl
			want.IgnoredBit125 = false
			if ctrl2 != want {
				return fmt.Errorf("control round-trip mismatch: got %+v, want %+v", ctrl2, want)
			}
			re2, err := sass.EncodeControl(re, ctrl2, tc.Arch)
			if err != nil {
				return fmt.Errorf("idempotent EncodeControl: %w", err)
			}
			if re2 != re {
				return fmt.Errorf("EncodeControl not idempotent: %s != %s", re2, re)
			}
		}
	}

	// Verify EncodeControl with tc.Control enforces ControlCode.Valid() and
	// preserves non-control bits whenever it succeeds.
	ctrlErr := tc.Control.Valid()
	enc, encErr := sass.EncodeControl(tc.Encoding, tc.Control, tc.Arch)
	if ctrlErr != nil && encErr == nil {
		return fmt.Errorf("EncodeControl accepted invalid ControlCode %+v (Valid: %v)", tc.Control, ctrlErr)
	}
	if encErr == nil {
		if enc.Lo != tc.Encoding.Lo {
			return fmt.Errorf("EncodeControl(tc.Control) modified Lo: got %#x, want %#x", enc.Lo, tc.Encoding.Lo)
		}
		if enc.Hi&^sassControlBitMask != tc.Encoding.Hi&^sassControlBitMask {
			return fmt.Errorf("EncodeControl(tc.Control) modified non-control Hi bits")
		}
		if enc.Present() {
			got, err := sass.DecodeControl(enc, tc.Arch)
			if err != nil {
				return fmt.Errorf("DecodeControl after EncodeControl(tc.Control): %w", err)
			}
			want := tc.Control
			want.IgnoredBit125 = false
			if got != want {
				return fmt.Errorf("EncodeControl->DecodeControl mismatch: got %+v, want %+v", got, want)
			}
		}
	}
	return nil
}

// DecodeFunction checks the decoder table before reading any instructions.
// Use an empty function to isolate target support from invalid word errors.
// ErrNoISATables wraps ErrUnsupported but identifies a recognized target.
func checkSASSDecodeArch(arch sass.Arch, decErr error) error {
	_, tableErr := sass.DecodeFunction(string(arch), &sass.Function{})
	if tableErr != nil && !errors.Is(tableErr, cuda.ErrUnsupported) {
		return fmt.Errorf("DecodeFunction(%s): %w", arch, tableErr)
	}
	if errors.Is(decErr, cuda.ErrUnsupported) != errors.Is(tableErr, cuda.ErrUnsupported) ||
		errors.Is(decErr, sass.ErrNoISATables) != errors.Is(tableErr, sass.ErrNoISATables) {
		return fmt.Errorf("Decode(%s) error = %v, decoder table lookup = %v", arch, decErr, tableErr)
	}
	return nil
}

// CheckSASSFailClosed verifies that empty, unknown, and uncalibrated arches
// fail closed with [cuda.ErrUnsupported] across [sass.DecodeControl],
// [sass.EncodeControl], and [sass.Decode].
func CheckSASSFailClosed(word [16]byte) error {
	enc := sass.Encoding{
		Lo: binary.LittleEndian.Uint64(word[0:8]),
		Hi: binary.LittleEndian.Uint64(word[8:16]),
	}
	validCtrl := sass.ControlCode{
		Stall:        1,
		WriteBarrier: sass.NoBarrier,
		ReadBarrier:  sass.NoBarrier,
	}

	unknown := []sass.Arch{"", "sm_50", "sm_999", "bogus"}
	for _, arch := range unknown {
		if _, err := sass.Decode(string(arch), word); !errors.Is(err, cuda.ErrUnsupported) || errors.Is(err, sass.ErrNoISATables) {
			return fmt.Errorf("Decode(%q): err=%v, want unsupported target", arch, err)
		}
	}
	for _, arch := range append(unknown, SASSFuzzTargets...) {
		if arch == sass.SM121a {
			continue
		}
		if _, err := sass.DecodeControl(enc, arch); !errors.Is(err, cuda.ErrUnsupported) {
			return fmt.Errorf("DecodeControl(%q): err=%v, want cuda.ErrUnsupported", arch, err)
		}
		if _, err := sass.EncodeControl(enc, validCtrl, arch); !errors.Is(err, cuda.ErrUnsupported) {
			return fmt.Errorf("EncodeControl(%q): err=%v, want cuda.ErrUnsupported", arch, err)
		}
	}

	return nil
}

// SASSOracleResult captures the output of running nvdisasm -c on a wrapped
// minimal ELF cubin.
type SASSOracleResult struct {
	ToolPath    string
	RawOutput   string
	Disassembly *sass.Disassembly
}

// RunNvdisasmControlOracle wraps words into a minimal ELF cubin via
// [nvdisasmoracle.WrapCUBIN] and invokes `nvdisasm -c` resolved through
// [sys.LookCUDATool] to cross-check control-code and decode output.
func RunNvdisasmControlOracle(ctx context.Context, nvdisasmPath string, arch sass.Arch, words []sass.Encoding) (*SASSOracleResult, error) {
	if len(words) == 0 {
		return nil, errors.New("sass nvdisasm oracle: empty word slice")
	}
	eflags, ok := nvdisasmoracle.EFlagsFor(string(arch))
	if !ok {
		return nil, fmt.Errorf("sass nvdisasm oracle: %w: unknown arch %q", cuda.ErrUnsupported, arch)
	}
	toolPath, err := sys.LookCUDATool("nvdisasm", strings.TrimSpace(nvdisasmPath))
	if err != nil {
		return nil, fmt.Errorf("sass nvdisasm oracle: %w", err)
	}

	rawCode := make([]byte, 0, len(words)*16)
	for _, w := range words {
		b := nvdisasmoracle.EncodeWord(w.Lo, w.Hi)
		rawCode = append(rawCode, b[:]...)
	}
	cubin, err := nvdisasmoracle.WrapCUBIN(eflags, "fuzz", rawCode)
	if err != nil {
		return nil, fmt.Errorf("sass nvdisasm oracle: wrap cubin: %w", err)
	}

	dir, err := os.MkdirTemp("", "sass-fuzztape-*")
	if err != nil {
		return nil, fmt.Errorf("sass nvdisasm oracle: mktemp: %w", err)
	}
	defer os.RemoveAll(dir)

	cubinPath := filepath.Join(dir, "fuzz.cubin")
	if err := os.WriteFile(cubinPath, cubin, 0o600); err != nil {
		return nil, fmt.Errorf("sass nvdisasm oracle: write cubin: %w", err)
	}

	cmd := exec.CommandContext(ctx, toolPath, "-c", cubinPath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("sass nvdisasm oracle: %s -c (%s): %w\n%s",
			toolPath, arch, err, bytes.TrimSpace(out))
	}

	dis, err := sass.ParseString(string(out))
	if err != nil {
		return nil, fmt.Errorf("sass nvdisasm oracle: parse output (%s): %w\n%s",
			arch, err, bytes.TrimSpace(out))
	}
	fn := dis.Function("fuzz")
	if fn == nil {
		return nil, fmt.Errorf("sass nvdisasm oracle: parsed output missing function %q", "fuzz")
	}
	if len(fn.Instructions) != len(words) {
		return nil, fmt.Errorf("sass nvdisasm oracle: decoded %d instructions, want %d",
			len(fn.Instructions), len(words))
	}

	// Cross-check native Decode when local ISA tables are linked.
	for i, w := range words {
		di, decErr := sass.Decode(string(arch), w.Bytes())
		if decErr != nil {
			if errors.Is(decErr, sass.ErrNoISATables) || errors.Is(decErr, cuda.ErrUnsupported) {
				continue
			}
			return nil, fmt.Errorf("sass nvdisasm oracle: word[%d] native Decode(%s) failed while nvdisasm succeeded: %w",
				i, arch, decErr)
		}
		gotOp := sass.BaseOpcode(fn.Instructions[i].Opcode)
		wantOp := sass.BaseOpcode(di.Opcode)
		if gotOp != "" && wantOp != "" && gotOp != wantOp {
			return nil, fmt.Errorf("sass nvdisasm oracle: word[%d] opcode mismatch: nvdisasm=%q native=%q",
				i, fn.Instructions[i].Opcode, di.Opcode)
		}
	}

	return &SASSOracleResult{
		ToolPath:    toolPath,
		RawOutput:   string(out),
		Disassembly: dis,
	}, nil
}
