package kernelfuzz

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// TileIRFuzzCase holds a tape-generated Tile IR program and its matching
// typed host buffers.
type TileIRFuzzCase struct {
	Program *tilebuild.GeneratedProgram
	Buffers map[string]any
}

// DecodeTileIRProgram decodes a valid-by-construction Tile IR program and
// matching input/output buffers from t.
func DecodeTileIRProgram(t *fuzztape.Tape, cfg tilebuild.FuzzConfig) *TileIRFuzzCase {
	prog := tilebuild.GenerateProgram(t, cfg)
	bufs := make(map[string]any, len(prog.Params))
	cols := int(prog.TileShape[len(prog.TileShape)-1])
	for _, p := range prog.Params {
		switch p.ElementType.Kind() {
		case tileir.KindFloat32:
			if p.Output {
				bufs[p.Name] = make([]float32, p.Elements)
				continue
			}
			vals, _ := DecodeFloat32s(t, p.Elements, cols, true)
			bufs[p.Name] = vals
		case tileir.KindInt32:
			s := make([]int32, p.Elements)
			if !p.Output {
				base := int32(t.Byte())
				for i := range s {
					if i < 16 {
						s[i] = int32(int8(t.Byte()))
					} else {
						s[i] = (base + int32(i)*17 - 13) % 127
					}
				}
			}
			bufs[p.Name] = s
		}
	}
	return &TileIRFuzzCase{
		Program: prog,
		Buffers: bufs,
	}
}

// CloneBuffers returns a deep copy of c.Buffers suitable for repeated
// execution in [lower.EvalBuffers].
func (c *TileIRFuzzCase) CloneBuffers() map[string]any {
	out := make(map[string]any, len(c.Buffers))
	for k, v := range c.Buffers {
		switch s := v.(type) {
		case []float32:
			cp := make([]float32, len(s))
			copy(cp, s)
			out[k] = cp
		case []int32:
			cp := make([]int32, len(s))
			copy(cp, s)
			out[k] = cp
		default:
			out[k] = v
		}
	}
	return out
}

// TileIRCheckResult captures the artifacts produced by [CheckTileIRProgram].
type TileIRCheckResult struct {
	Bytecode []byte
	Text     string
	Outputs  map[string]any
}

// CheckTileIRProgram verifies that c.Program passes op-table and shape checks,
// round-trips through bytecode encode/decode and text print/parse to identical
// bytes, and executes deterministically in [lower.EvalBuffers].
func CheckTileIRProgram(c *TileIRFuzzCase) (*TileIRCheckResult, error) {
	mod := c.Program.Module
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("CheckOpTable: %w", err)
	}
	if _, shapes := mod.Verify(); len(shapes) != 0 {
		return nil, fmt.Errorf("Verify shape errors: %v", shapes)
	}

	bc, err := mod.EncodeBytecode()
	if err != nil {
		return nil, fmt.Errorf("EncodeBytecode: %w", err)
	}
	bm, err := tileir.DecodeBytecodeBytes(bc)
	if err != nil {
		return nil, fmt.Errorf("DecodeBytecodeBytes: %w", err)
	}
	if len(bm.Functions) == 0 {
		return nil, fmt.Errorf("DecodeBytecodeBytes: no functions")
	}
	if bm.Functions[0].BodyDecodeError != nil {
		return nil, fmt.Errorf("BodyDecodeError: %w", bm.Functions[0].BodyDecodeError)
	}
	reenc, err := bm.ToModule().EncodeBytecode()
	if err != nil {
		return nil, fmt.Errorf("re-encode decoded module: %w", err)
	}
	if !bytes.Equal(bc, reenc) {
		return nil, fmt.Errorf("decode->encode bytecode mismatch (%d vs %d bytes)", len(bc), len(reenc))
	}

	text := mod.String()
	parsed, err := tileir.ParseString(text)
	if err != nil {
		return nil, fmt.Errorf("ParseString: %w", err)
	}
	parsedBC, err := parsed.EncodeBytecode()
	if err != nil {
		return nil, fmt.Errorf("encode parsed module: %w", err)
	}
	if !bytes.Equal(bc, parsedBC) {
		return nil, fmt.Errorf("print->parse->encode bytecode mismatch (%d vs %d bytes)", len(bc), len(parsedBC))
	}

	run1 := c.CloneBuffers()
	if err := lower.EvalBuffers(mod, c.Program.Grid, run1); err != nil {
		return nil, fmt.Errorf("EvalBuffers (run 1): %w", err)
	}
	run2 := c.CloneBuffers()
	if err := lower.EvalBuffers(mod, c.Program.Grid, run2); err != nil {
		return nil, fmt.Errorf("EvalBuffers (run 2): %w", err)
	}

	for _, p := range c.Program.Params {
		if !p.Output {
			continue
		}
		if err := compareBuffersExact(p.Name, run1[p.Name], run2[p.Name]); err != nil {
			return nil, fmt.Errorf("non-deterministic EvalBuffers output: %w", err)
		}
	}

	return &TileIRCheckResult{
		Bytecode: bc,
		Text:     text,
		Outputs:  run1,
	}, nil
}

func compareBuffersExact(name string, a, b any) error {
	switch sa := a.(type) {
	case []float32:
		sb, ok := b.([]float32)
		if !ok || len(sa) != len(sb) {
			return fmt.Errorf("%s: float32 length mismatch", name)
		}
		for i := range sa {
			if math.Float32bits(sa[i]) != math.Float32bits(sb[i]) {
				return fmt.Errorf("%s[%d]: 0x%08x != 0x%08x", name, i, math.Float32bits(sa[i]), math.Float32bits(sb[i]))
			}
		}
	case []int32:
		sb, ok := b.([]int32)
		if !ok || len(sa) != len(sb) {
			return fmt.Errorf("%s: int32 length mismatch", name)
		}
		for i := range sa {
			if sa[i] != sb[i] {
				return fmt.Errorf("%s[%d]: %d != %d", name, i, sa[i], sb[i])
			}
		}
	default:
		return fmt.Errorf("%s: unsupported buffer type %T", name, a)
	}
	return nil
}

// TileIRFuzzGPUName returns the target GPU architecture for the tileiras
// compile oracle. It honors TILEIR_FUZZ_GPU (stripping any trailing feature
// suffix such as "a") and defaults to "sm_103".
func TileIRFuzzGPUName() string {
	gpu := strings.TrimSpace(os.Getenv("TILEIR_FUZZ_GPU"))
	if gpu == "" {
		return "sm_103"
	}
	if strings.HasPrefix(gpu, "sm_") {
		digits := gpu[len("sm_"):]
		n := 0
		for n < len(digits) && digits[n] >= '0' && digits[n] <= '9' {
			n++
		}
		if n > 0 && n < len(digits) {
			return gpu[:len("sm_")+n]
		}
	}
	return gpu
}

// TileIRCompileOracle compiles Tile IR bytecode with tileiras for gpuName.
// If gpuName is empty, [TileIRFuzzGPUName] is used.
func TileIRCompileOracle(ctx context.Context, bytecode []byte, gpuName string) (*tileir.Result, error) {
	if gpuName == "" {
		gpuName = TileIRFuzzGPUName()
	}
	return tileir.Assemble(ctx, bytecode, tileir.WithGPUName(gpuName))
}

func deterministicSeedBytes(seed uint64, n int) []byte {
	out := make([]byte, n)
	x := seed ^ 0x9e3779b97f4a7c15
	for i := 0; i < n; i += 8 {
		// SplitMix64 step for deterministic, dependency-free corpus seeds.
		x += 0x9e3779b97f4a7c15
		z := x
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
		z = (z ^ (z >> 27)) * 0x94d049bb133111eb
		z ^= z >> 31
		var b [8]byte
		binary.LittleEndian.PutUint64(b[:], z)
		copy(out[i:], b[:])
	}
	return out
}
