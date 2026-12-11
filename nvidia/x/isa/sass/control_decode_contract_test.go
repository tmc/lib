package sass_test

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestControlDecodeContract(t *testing.T) {
	known := sass.Encoding{Lo: 0x0000000607007c35, Hi: 0x041fe2000f8e0000}
	for _, tt := range []struct {
		name    string
		e       sass.Encoding
		arch    sass.Arch
		want    sass.ControlCode
		refused bool
		missing bool
	}{
		{"captured", known, sass.SM121a, sass.ControlCode{Stall: 1, Yield: true, WriteBarrier: 7, ReadBarrier: 7, WaitMask: 1, Reuse: 1}, false, false},
		{"known zero", sass.Encoding{Lo: 1}, sass.SM121a, sass.ControlCode{}, false, false},
		{"missing", sass.Encoding{}, sass.SM121a, sass.ControlCode{}, true, true},
		{"unsupported", known, "sm_90", sass.ControlCode{}, true, false},
		{"architecture first", sass.Encoding{}, "sm_90", sass.ControlCode{}, true, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := sass.DecodeControl(tt.e, tt.arch)
			if got != tt.want || (err != nil) != tt.refused {
				t.Fatalf("DecodeControl = %v, %v; want %v, refused %v", got, err, tt.want, tt.refused)
			}
			if err == nil {
				back, err := sass.EncodeControl(tt.e, got, tt.arch)
				if err != nil || back != tt.e {
					t.Fatalf("round trip = %v, %v; want %v", back, err, tt.e)
				}
				return
			}
			checkControlDecodeError(t, fmt.Errorf("consumer: %w", err), tt.arch, tt.missing)
		})
	}
	for _, arch := range []sass.Arch{"", "sm_121", "sm_120a", "SM_121A", "sm_121a ", "sm_121a\x00", "unknown"} {
		t.Run(string(arch), func(t *testing.T) {
			for _, e := range []sass.Encoding{{}, known} {
				got, err := sass.DecodeControl(e, arch)
				if got != (sass.ControlCode{}) {
					t.Fatalf("refused decode returned %v", got)
				}
				checkControlDecodeError(t, err, arch, false)
			}
		})
	}
}

func checkControlDecodeError(t *testing.T, err error, arch sass.Arch, missing bool) {
	t.Helper()
	var refusal *sass.ControlDecodeError
	if !errors.As(err, &refusal) || refusal.Arch != arch || refusal.MissingEncoding != missing {
		t.Fatalf("error = %v; want ControlDecodeError{Arch:%q, MissingEncoding:%v}", err, arch, missing)
	}
	if missing {
		if errors.Is(err, cuda.ErrUnsupported) {
			t.Fatalf("missing encoding refusal wrapped cuda.ErrUnsupported: %v", err)
		}
	} else {
		if !errors.Is(err, cuda.ErrUnsupported) {
			t.Fatalf("uncalibrated arch refusal did not wrap cuda.ErrUnsupported: %v", err)
		}
	}
	if errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("static decode refusal classified as hardware pending: %v", err)
	}
}

func TestControlDecodeConsumerCauses(t *testing.T) {
	for _, tt := range []struct {
		name string
		arch sass.Arch
	}{
		{"missing", sass.SM121a},
		{"architecture first", "sm_90"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			missing := tt.arch == sass.SM121a
			a := sass.Instruction{Opcode: "NOP", Address: 0x20}
			_, err := sass.ReEncode(a, tt.arch)
			checkControlDecodeError(t, err, tt.arch, missing)
			_, _, err = sass.RecomputeControl(a, a, tt.arch)
			checkControlDecodeError(t, err, tt.arch, missing)
			_, err = sass.CheckMutation(&sass.Function{Instructions: []sass.Instruction{a}}, tt.arch, sass.Mutation{Index: 0}, nil)
			checkControlDecodeError(t, err, tt.arch, missing)
			if !missing {
				_, err = sass.Dependencies(sass.BasicBlock{}, tt.arch)
				checkControlDecodeError(t, err, tt.arch, false)
			}
		})
	}
}

func TestControlDecodeMissingBarrierStillSkipped(t *testing.T) {
	b := sass.BasicBlock{Instructions: []sass.Instruction{
		{Opcode: "IADD", Operands: "R4, R2, UR6"},
		{Opcode: "IADD", Operands: "R5, R4, UR7"},
	}}
	edges, err := sass.Dependencies(b, sass.SM121a)
	if err != nil {
		t.Fatal(err)
	}
	if len(edges) != 1 || edges[0].Kind != sass.RAW || edges[0].From != 0 || edges[0].To != 1 {
		t.Fatalf("missing encodings changed ordinary dependency decisions: %v", edges)
	}
}

func TestControlReuseWidth3AndBatchT(t *testing.T) {
	// IADD R0, R7.reuse, UR6 (sm121a-roundtrip.sass, opcode 0xc35 has reuse slots).
	iadd := sass.Encoding{Lo: 0x0000000607007c35, Hi: 0x041fe2000f8e0000}
	// STG.E desc[UR4][R2.64], R5 (sm121a-roundtrip.sass, opcode 0x986 has no reuse slots).
	stg := sass.Encoding{Lo: 0x0000000502007986, Hi: 0x004fe2000c101904}

	// 1. Reuse width is 3 bits (0x0..0x7); 0x8 overflows into bit 125.
	maxReuse := sass.ControlCode{
		Stall:        1,
		Yield:        true,
		WriteBarrier: sass.NoBarrier,
		ReadBarrier:  sass.NoBarrier,
		Reuse:        0x7,
	}
	if err := maxReuse.Valid(); err != nil {
		t.Fatalf("Reuse=0x7 Valid() = %v, want nil", err)
	}
	if _, err := sass.EncodeControl(iadd, maxReuse, sass.SM121a); err != nil {
		t.Fatalf("EncodeControl(iadd, Reuse=0x7) = %v, want nil", err)
	}
	tooWide := maxReuse
	tooWide.Reuse = 0x8
	if err := tooWide.Valid(); err == nil {
		t.Fatal("Reuse=0x8 Valid() = nil, want error (reuseWidth = 3)")
	}
	if _, err := sass.EncodeControl(iadd, tooWide, sass.SM121a); err == nil {
		t.Fatal("EncodeControl(iadd, Reuse=0x8) = nil, want error")
	}

	// 2. Reuse requires Yield=true.
	noYieldReuse := sass.ControlCode{
		Stall:        1,
		Yield:        false,
		WriteBarrier: sass.NoBarrier,
		ReadBarrier:  sass.NoBarrier,
		Reuse:        0x1,
	}
	if err := noYieldReuse.Valid(); err == nil {
		t.Fatal("Reuse=0x1 with Yield=false Valid() = nil, want error")
	}

	// 3. Bit 125 (Hi bit 61) decodes as IgnoredBit125 without polluting Reuse,
	// String() reports "bit125(ignored-by-oracle)", and EncodeControl clears bit
	// 125 back to 0 while preserving bits 126-127.
	const bit125 = uint64(1) << 61
	const bit127 = uint64(1) << 63
	withBit125 := sass.Encoding{Lo: iadd.Lo, Hi: iadd.Hi | bit125 | bit127}
	gotBit125, err := sass.DecodeControl(withBit125, sass.SM121a)
	if err != nil {
		t.Fatalf("DecodeControl(withBit125): %v", err)
	}
	if !gotBit125.IgnoredBit125 || gotBit125.Reuse != 1 || gotBit125.Batch != 0 {
		t.Fatalf("DecodeControl(withBit125) = %+v, want IgnoredBit125=true Reuse=1 Batch=0", gotBit125)
	}
	if !strings.Contains(gotBit125.String(), "bit125(ignored-by-oracle)") {
		t.Fatalf("ControlCode.String() = %q, want bit125(ignored-by-oracle)", gotBit125.String())
	}
	cleaned, err := sass.EncodeControl(withBit125, gotBit125, sass.SM121a)
	if err != nil {
		t.Fatalf("EncodeControl(withBit125): %v", err)
	}
	if cleaned.Hi&bit125 != 0 {
		t.Fatalf("EncodeControl failed to clear bit 125: Hi=%#016x", cleaned.Hi)
	}
	if cleaned.Hi&bit127 == 0 {
		t.Fatalf("EncodeControl clobbered bit 127 above control field: Hi=%#016x", cleaned.Hi)
	}

	// 4. Classes with no reuse slots (e.g. STG 0x986) decode bits[124:122] as
	// Batch even when Yield=true, round-trip Batch, and reject Reuse != 0.
	stgBatch5 := sass.Encoding{Lo: stg.Lo, Hi: stg.Hi | (uint64(5) << 58)}
	gotSTG, err := sass.DecodeControl(stgBatch5, sass.SM121a)
	if err != nil {
		t.Fatalf("DecodeControl(stgBatch5): %v", err)
	}
	if gotSTG.Reuse != 0 || gotSTG.Batch != 5 || !gotSTG.Yield {
		t.Fatalf("DecodeControl(stgBatch5) = %+v, want Yield=true Reuse=0 Batch=5", gotSTG)
	}
	backSTG, err := sass.EncodeControl(stg, gotSTG, sass.SM121a)
	if err != nil || backSTG != stgBatch5 {
		t.Fatalf("EncodeControl(stg, Batch=5) = (%v, %v), want %v", backSTG, err, stgBatch5)
	}
	if _, err := sass.EncodeControl(stg, sass.ControlCode{
		Stall:        1,
		Yield:        true,
		WriteBarrier: sass.NoBarrier,
		ReadBarrier:  sass.NoBarrier,
		Reuse:        1,
	}, sass.SM121a); err == nil {
		t.Fatal("EncodeControl(stg, Reuse=1) = nil, want error on class with no reuse slots")
	}

	// 5. Clearing Yield (!Yield) on a reuse-capable class switches bits[124:122] to Batch.
	iaddNoYieldBatch3 := sass.Encoding{
		Lo: iadd.Lo,
		Hi: (iadd.Hi &^ ((uint64(7) << 58) | (uint64(1) << 45))) | (uint64(3) << 58),
	}
	gotBatch3, err := sass.DecodeControl(iaddNoYieldBatch3, sass.SM121a)
	if err != nil {
		t.Fatalf("DecodeControl(iaddNoYieldBatch3): %v", err)
	}
	if gotBatch3.Yield || gotBatch3.Reuse != 0 || gotBatch3.Batch != 3 {
		t.Fatalf("DecodeControl(iaddNoYieldBatch3) = %+v, want Yield=false Reuse=0 Batch=3", gotBatch3)
	}
	backBatch3, err := sass.EncodeControl(iadd, gotBatch3, sass.SM121a)
	if err != nil || backBatch3 != iaddNoYieldBatch3 {
		t.Fatalf("EncodeControl(iadd, Batch=3, !Yield) = (%v, %v), want %v", backBatch3, err, iaddNoYieldBatch3)
	}

	// 6. Decode populates HasControl only on sm_121/sm_121a, never on SM90/SM100/SM120.
	var nop [16]byte
	binary.LittleEndian.PutUint64(nop[0:8], 0x0000000000007918)
	binary.LittleEndian.PutUint64(nop[8:16], 0x000fc00000000000)
	if d121, err := sass.Decode("sm_121a", nop); err == nil {
		if !d121.HasControl {
			t.Fatal("Decode(sm_121a) HasControl = false, want true")
		}
		for _, unswept := range []string{"sm_90a", "sm_100a", "sm_120"} {
			du, uErr := sass.Decode(unswept, nop)
			if uErr != nil {
				t.Fatalf("Decode(%s): %v", unswept, uErr)
			}
			if du.HasControl || du.Control != (sass.ControlCode{}) {
				t.Fatalf("Decode(%s) generalized sm_121a control decode: HasControl=%v Control=%+v", unswept, du.HasControl, du.Control)
			}
		}
	}
}

// TestControlBit125PinnedNvdisasm13_5 pins nvdisasm 13.5's ignored-bit-125
// behaviour at the same PC across representative sm_121a words so that if a
// future nvdisasm begins printing or rejecting bit 125, this test fails loudly.
func TestControlBit125PinnedNvdisasm13_5(t *testing.T) {
	rawCmd := strings.TrimSpace(os.Getenv("NVDISASM_CMD"))
	if rawCmd == "" {
		if p, err := exec.LookPath("nvdisasm"); err == nil {
			rawCmd = p
		}
	}
	if rawCmd == "" {
		t.Skip("set NVDISASM_CMD or install nvdisasm in PATH to run bit-125 nvdisasm pin test")
	}
	parts := strings.Fields(rawCmd)
	if len(parts) > 0 && parts[len(parts)-1] == "--" {
		parts = append(parts, "nvdisasm")
	}

	sample := []sass.Encoding{
		{Lo: 0x0000000607007c35, Hi: 0x041fe2000f8e0000}, // IADD R0, R7.reuse, UR6
		{Lo: 0x0000000502007986, Hi: 0x004fe2000c101904}, // STG.E desc[UR4][R2.64], R5
		{Lo: 0x0000000000077919, Hi: 0x000e220000002100}, // S2R R7, SR_TID.X
		{Lo: 0x0000000000007918, Hi: 0x000fc00000000000}, // NOP
		{Lo: 0x000000000000794d, Hi: 0x000fea0003800000}, // EXIT
	}
	packStream := func(flip125 bool) []byte {
		buf := make([]byte, len(sample)*16)
		for i, w := range sample {
			hi := w.Hi
			if flip125 {
				hi ^= 1 << 61
			}
			binary.LittleEndian.PutUint64(buf[i*16:i*16+8], w.Lo)
			binary.LittleEndian.PutUint64(buf[i*16+8:(i+1)*16], hi)
		}
		return buf
	}
	runRaw := func(raw []byte) ([]byte, []byte, error) {
		if filepath.Base(parts[0]) == "ssh" && len(parts) >= 2 {
			host := parts[1]
			rem := parts[2:]
			if len(rem) == 0 {
				rem = []string{"nvdisasm"}
			}
			script := fmt.Sprintf("tmp=$(mktemp /tmp/bit125pin-XXXXXX.bin) && trap 'rm -f \"$tmp\"' EXIT && cat > \"$tmp\" && %s -b SM121a -json \"$tmp\"", strings.Join(rem, " "))
			cmd := exec.Command(parts[0], "-o", "BatchMode=yes", host, script)
			cmd.Stdin = bytes.NewReader(raw)
			var out, errBuf bytes.Buffer
			cmd.Stdout = &out
			cmd.Stderr = &errBuf
			err := cmd.Run()
			return out.Bytes(), errBuf.Bytes(), err
		}
		f := filepath.Join(t.TempDir(), "probe.bin")
		if err := os.WriteFile(f, raw, 0o600); err != nil {
			t.Fatal(err)
		}
		args := append(append([]string{}, parts[1:]...), "-b", "SM121a", "-json", f)
		cmd := exec.Command(parts[0], args...)
		var out, errBuf bytes.Buffer
		cmd.Stdout = &out
		cmd.Stderr = &errBuf
		err := cmd.Run()
		return out.Bytes(), errBuf.Bytes(), err
	}

	out0, stderr0, err0 := runRaw(packStream(false))
	if err0 != nil {
		if strings.Contains(string(stderr0), "SM121") {
			t.Skipf("nvdisasm does not support SM121a: %s", strings.TrimSpace(string(stderr0)))
		}
		t.Fatalf("nvdisasm unflipped failed: %v: %s", err0, strings.TrimSpace(string(stderr0)))
	}
	out1, stderr1, err1 := runRaw(packStream(true))
	if err1 != nil {
		t.Fatalf("nvdisasm rejected bit-125 flip (pinned 13.5 behaviour changed): %v: %s", err1, strings.TrimSpace(string(stderr1)))
	}
	if !bytes.Equal(out0, out1) {
		t.Fatalf("nvdisasm output changed when bit 125 was flipped at the same PC (pinned 13.5 behaviour changed):\nunflipped:\n%s\nflipped:\n%s", out0, out1)
	}
}
