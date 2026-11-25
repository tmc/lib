package ptxast

import (
	"bytes"
	"encoding/binary"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

func deterministicSeed(i int) []byte {
	buf := make([]byte, 128)
	state := uint64(i+1)*0x9e3779b97f4a7c15 ^ 0xbf58476d1ce4e5b9
	for off := 0; off < len(buf); off += 8 {
		state ^= state >> 30
		state *= 0xbf58476d1ce4e5b9
		state ^= state >> 27
		state *= 0x94d049bb133111eb
		state ^= state >> 31
		binary.LittleEndian.PutUint64(buf[off:], state)
	}
	return buf
}

func TestGenerateProgramRoundTrip(t *testing.T) {
	targets := []string{"sm_80", "sm_90", "sm_100a", "sm_103a", "sm_121a"}
	for _, target := range targets {
		t.Run(target, func(t *testing.T) {
			for seedIdx := range 16 {
				var seed []byte
				switch seedIdx {
				case 0:
					seed = nil // empty tape
				case 1:
					seed = make([]byte, 64) // all zeros
				case 2:
					seed = bytes.Repeat([]byte{0xff}, 64) // all 0xff
				default:
					seed = deterministicSeed(seedIdx*17 + len(target))
				}

				m := GenerateProgram(NewBytesTape(seed), GenConfig{Target: target})
				var buf bytes.Buffer
				if err := Print(&buf, m); err != nil {
					t.Fatalf("seed %d: Print: %v", seedIdx, err)
				}
				src := buf.String()

				parsed, err := Parse([]byte(src))
				if err != nil {
					t.Fatalf("seed %d: ptxast.Parse: %v\n%s", seedIdx, err, src)
				}
				var buf2 bytes.Buffer
				if err := Print(&buf2, parsed); err != nil {
					t.Fatalf("seed %d: Print(parsed): %v", seedIdx, err)
				}
				if buf2.String() != src {
					t.Fatalf("seed %d: non-canonical round-trip:\n--- first ---\n%s\n--- second ---\n%s", seedIdx, src, buf2.String())
				}

				clearLines(m)
				clearLines(parsed)
				if !reflect.DeepEqual(m, parsed) {
					t.Fatalf("seed %d: reparsed AST differs from generated AST\n%s", seedIdx, src)
				}

				legacy, err := ptx.ParseString(src)
				if err != nil {
					t.Fatalf("seed %d: ptx.ParseString: %v\n%s", seedIdx, err, src)
				}
				if legacy.Target != target {
					t.Fatalf("seed %d: target = %q, want %q", seedIdx, legacy.Target, target)
				}
				if legacy.AddressSize != 64 {
					t.Fatalf("seed %d: address_size = %d, want 64", seedIdx, legacy.AddressSize)
				}
				if err := legacy.AuditVersion(""); err != nil {
					t.Fatalf("seed %d: AuditVersion: %v\n%s", seedIdx, err, src)
				}
				if err := legacy.AuditArchitecture(""); err != nil {
					t.Fatalf("seed %d: AuditArchitecture: %v\n%s", seedIdx, err, src)
				}

				for _, fn := range parsed.Funcs() {
					for _, in := range Instrs(fn.Body) {
						if !ptx.IsInstructionKeyword(in.Mnemonic) {
							t.Fatalf("seed %d: unknown mnemonic %q in %s", seedIdx, in.Mnemonic, in)
						}
						for _, q := range in.Mods {
							if !ptx.IsInstructionQualifier(in.Mnemonic, q) {
								t.Fatalf("seed %d: unknown qualifier .%s in %s", seedIdx, q, in)
							}
						}
					}
				}
			}
		})
	}
}

func TestGenerateProgramCoverage(t *testing.T) {
	seenOpcodes := make(map[string]int)
	var seenLoop, seenFwd, seenBar, seenShfl bool

	for i := range 128 {
		m := GenerateProgram(NewBytesTape(deterministicSeed(i)), GenConfig{
			Target:    "sm_90",
			MinInstrs: 16,
			MaxInstrs: 32,
		})
		for _, fn := range m.Funcs() {
			for _, st := range fn.Body.Stmts {
				if lbl, ok := st.(*Label); ok {
					if len(lbl.Name) >= 6 && lbl.Name[:6] == "L_loop" {
						seenLoop = true
					}
					if len(lbl.Name) >= 5 && lbl.Name[:5] == "L_fwd" {
						seenFwd = true
					}
				}
			}
			for _, in := range Instrs(fn.Body) {
				op := in.Opcode()
				seenOpcodes[op]++
				if op == "bar.sync" {
					seenBar = true
				}
				if op == "shfl.sync.bfly.b32" {
					seenShfl = true
				}
			}
		}
	}

	required := []string{
		"add.u32", "sub.u32", "mul.lo.u32", "mad.lo.u32", "min.s32", "max.s32",
		"and.b32", "or.b32", "xor.b32", "shl.b32", "shr.u32", "not.b32", "popc.b32", "clz.b32",
		"add.rn.f32", "sub.rn.f32", "mul.rn.f32", "fma.rn.f32", "min.f32", "max.f32",
		"abs.f32", "neg.f32", "rcp.approx.ftz.f32", "rsqrt.approx.ftz.f32",
		"setp.lt.s32", "setp.eq.u32", "setp.lt.f32", "selp.f32", "selp.u32",
		"cvt.rn.f32.s32", "cvt.rzi.s32.f32",
	}
	for _, op := range required {
		if seenOpcodes[op] == 0 {
			t.Errorf("opcode %q was never generated across 128 seeds", op)
		}
	}
	if !seenLoop {
		t.Error("no bounded loop generated across 128 seeds")
	}
	if !seenFwd {
		t.Error("no bounded forward branch generated across 128 seeds")
	}
	if !seenBar {
		t.Error("no bar.sync generated across 128 seeds")
	}
	if !seenShfl {
		t.Error("no shfl.sync.bfly.b32 generated across 128 seeds")
	}
}

func TestBytesTapeEdgeCases(t *testing.T) {
	var nilTape *BytesTape
	if nilTape.Byte() != 0 || nilTape.Bool() || nilTape.IntN(10) != 0 || nilTape.Uint64() != 0 {
		t.Fatal("nil BytesTape did not return zero values")
	}
	tp := NewBytesTape([]byte{0x05, 0x01, 0x02})
	if got := tp.Byte(); got != 0x05 {
		t.Fatalf("Byte() = %d, want 5", got)
	}
	if got := tp.IntN(0); got != 0 {
		t.Fatalf("IntN(0) = %d, want 0", got)
	}
	if got := tp.IntN(1); got != 0 {
		t.Fatalf("IntN(1) = %d, want 0", got)
	}
	if got := tp.Uint64(); got != 0x0201 {
		t.Fatalf("Uint64() = %#x, want 0x201", got)
	}
	if got := tp.Byte(); got != 0 {
		t.Fatalf("exhausted Byte() = %d, want 0", got)
	}
}
