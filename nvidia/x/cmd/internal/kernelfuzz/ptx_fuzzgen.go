package kernelfuzz

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// Compile-time check that *fuzztape.Tape satisfies ptxast.Tape directly.
var _ ptxast.Tape = (*fuzztape.Tape)(nil)

// PTXFuzzTargets lists the SM targets exercised by the PTX program fuzzer.
var PTXFuzzTargets = []string{"sm_80", "sm_90", "sm_100a", "sm_103a", "sm_121a"}

// GeneratePTXFromTape generates a valid-by-construction PTX module directly
// from a fuzztape.Tape.
func GeneratePTXFromTape(tape *fuzztape.Tape, cfg ptxast.GenConfig) *ptxast.Module {
	return ptxast.GenerateProgram(tape, cfg)
}

// GeneratePTX decodes raw into a fuzztape.Tape and generates a PTX module.
func GeneratePTX(raw []byte, cfg ptxast.GenConfig) *ptxast.Module {
	return ptxast.GenerateProgram(fuzztape.New(raw), cfg)
}

// DefaultPTXSeeds returns count deterministic byte seeds suitable for seeding
// PTX program generation tests and fuzzers.
func DefaultPTXSeeds(count int) [][]byte {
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
			buf := make([]byte, 128)
			state := uint64(i)*0x9e3779b97f4a7c15 ^ 0xbf58476d1ce4e5b9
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

// CheckPTXRoundTrip prints m via ptxast.Print, parses it back through both
// ptxast.Parse and ptx.ParseString, verifies canonical print fixpoint and ISA
// table checks, and returns the printed PTX source.
func CheckPTXRoundTrip(m *ptxast.Module) (string, error) {
	var buf bytes.Buffer
	if err := ptxast.Print(&buf, m); err != nil {
		return "", fmt.Errorf("ptxast.Print: %w", err)
	}
	src := buf.String()

	parsed, err := ptxast.Parse([]byte(src))
	if err != nil {
		return src, fmt.Errorf("ptxast.Parse: %w", err)
	}
	var buf2 bytes.Buffer
	if err := ptxast.Print(&buf2, parsed); err != nil {
		return src, fmt.Errorf("ptxast.Print(reparsed): %w", err)
	}
	if buf2.String() != src {
		return src, fmt.Errorf("non-canonical ptxast round-trip")
	}

	legacy, err := ptx.ParseString(src)
	if err != nil {
		return src, fmt.Errorf("ptx.ParseString: %w", err)
	}
	if err := legacy.AuditVersion(""); err != nil {
		return src, fmt.Errorf("ptx.AuditVersion: %w", err)
	}
	if err := legacy.AuditArchitecture(""); err != nil {
		return src, fmt.Errorf("ptx.AuditArchitecture: %w", err)
	}
	for _, fn := range parsed.Funcs() {
		for _, in := range ptxast.Instrs(fn.Body) {
			if !ptx.IsInstructionKeyword(in.Mnemonic) {
				return src, fmt.Errorf("unknown PTX mnemonic %q in %s", in.Mnemonic, in)
			}
			for _, q := range in.Mods {
				if !ptx.IsInstructionQualifier(in.Mnemonic, q) {
					return src, fmt.Errorf("unknown PTX qualifier .%s in %s", q, in)
				}
			}
		}
	}
	return src, nil
}

// CompilePTXWithPTXAS compiles src for arch using ptxas and returns the
// resulting cubin bytes. If ptxasPath is empty, "ptxas" is looked up in PATH.
func CompilePTXWithPTXAS(ctx context.Context, ptxasPath, arch, src string) ([]byte, error) {
	if ptxasPath == "" {
		var err error
		ptxasPath, err = exec.LookPath("ptxas")
		if err != nil {
			return nil, fmt.Errorf("lookup ptxas: %w", err)
		}
	}
	dir, err := os.MkdirTemp("", "ptx-fuzztape-*")
	if err != nil {
		return nil, fmt.Errorf("mktemp: %w", err)
	}
	defer os.RemoveAll(dir)

	inPath := filepath.Join(dir, "fuzz.ptx")
	outPath := filepath.Join(dir, "fuzz.cubin")
	if err := os.WriteFile(inPath, []byte(src), 0o600); err != nil {
		return nil, fmt.Errorf("write ptx: %w", err)
	}

	cmd := exec.CommandContext(ctx, ptxasPath, "--gpu-name="+arch, inPath, "-o", outPath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("ptxas --gpu-name=%s: %w\n%s", arch, err, bytes.TrimSpace(out))
	}
	cubin, err := os.ReadFile(outPath)
	if err != nil {
		return nil, fmt.Errorf("read cubin: %w", err)
	}
	return cubin, nil
}
