package cudapmpred_test

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudapmpred"
)

func TestPMPredEncodeDecode(t *testing.T) {
	tests := []struct {
		name string
		pred cudapmpred.PMPred
		want uint64 // expected Hi bits [39:38]
	}{
		{"PMN", cudapmpred.PMN, 0},
		{"PM1", cudapmpred.PM1, 1},
		{"PM2", cudapmpred.PM2, 2},
		{"PM3", cudapmpred.PM3, 3},
	}

	baseEnc := sass.Encoding{
		Lo: 0x0000000000007918, // NOP opcode 0x918, pred @PT
		Hi: 0x000e220000000000, // Standard control code
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			enc, err := cudapmpred.EncodePMPred(baseEnc, tt.pred, sass.SM121a)
			if err != nil {
				t.Fatalf("EncodePMPred(%v): %v", tt.pred, err)
			}
			// Verify Hi bits [39:38]
			hiField := (enc.Hi >> 38) & 0x3
			if hiField != tt.want {
				t.Errorf("encoded Hi bits [39:38] = %d, want %d", hiField, tt.want)
			}

			// Verify Lo was completely unchanged
			if enc.Lo != baseEnc.Lo {
				t.Errorf("enc.Lo changed: got %#x, want %#x", enc.Lo, baseEnc.Lo)
			}

			// Verify adjacent control bits in Hi were unchanged
			mask := ^(uint64(0x3) << 38)
			if (enc.Hi & mask) != (baseEnc.Hi & mask) {
				t.Errorf("adjacent Hi bits mutated: got %#x, want %#x", enc.Hi&mask, baseEnc.Hi&mask)
			}

			// Decode back and check roundtrip
			got, err := cudapmpred.DecodePMPred(enc, sass.SM121a)
			if err != nil {
				t.Fatalf("DecodePMPred: %v", err)
			}
			if got != tt.pred {
				t.Errorf("decoded %v, want %v", got, tt.pred)
			}
		})
	}
}

func TestPMPredValidation(t *testing.T) {
	baseEnc := sass.Encoding{Lo: 0x7918, Hi: 0x000e220000000000}

	// 1. Planted defect: out of range value
	invalidPred := cudapmpred.PMPred(4)
	if _, err := cudapmpred.EncodePMPred(baseEnc, invalidPred, sass.SM121a); err == nil {
		t.Fatal("EncodePMPred accepted invalid pred 4, want error")
	}

	// 2. Refused architecture
	if _, err := cudapmpred.EncodePMPred(baseEnc, cudapmpred.PM1, sass.Arch("sm_90")); !errors.Is(err, cuda.ErrUnsupported) {
		t.Fatalf("EncodePMPred on sm_90 error = %v, want ErrUnsupported", err)
	}
	if _, err := cudapmpred.DecodePMPred(baseEnc, sass.Arch("sm_90")); !errors.Is(err, cuda.ErrUnsupported) {
		t.Fatalf("DecodePMPred on sm_90 error = %v, want ErrUnsupported", err)
	}
}

func TestParsePMPred(t *testing.T) {
	tests := []struct {
		input   string
		want    cudapmpred.PMPred
		wantErr bool
	}{
		{"PMN", cudapmpred.PMN, false},
		{"none", cudapmpred.PMN, false},
		{"0", cudapmpred.PMN, false},
		{"PM1", cudapmpred.PM1, false},
		{"1", cudapmpred.PM1, false},
		{"PM2", cudapmpred.PM2, false},
		{"2", cudapmpred.PM2, false},
		{"PM3", cudapmpred.PM3, false},
		{"3", cudapmpred.PM3, false},
		{"PM0", cudapmpred.PMN, true}, // PM0 is excluded per spec
		{"PM4", cudapmpred.PMN, true},
		{"invalid", cudapmpred.PMN, true},
	}

	for _, tt := range tests {
		got, err := cudapmpred.ParsePMPred(tt.input)
		if (err != nil) != tt.wantErr {
			t.Errorf("ParsePMPred(%q) err = %v, wantErr = %v", tt.input, err, tt.wantErr)
			continue
		}
		if !tt.wantErr && got != tt.want {
			t.Errorf("ParsePMPred(%q) = %v, want %v", tt.input, got, tt.want)
		}
	}
}

func TestAuditPTXBaselines(t *testing.T) {
	baselines := cudapmpred.AuditPTXBaselines()
	if len(baselines) < 17 {
		t.Fatalf("AuditPTXBaselines returned %d entries, want at least 17", len(baselines))
	}

	seen := make(map[string]bool)
	for _, b := range baselines {
		seen[b.Name] = true
		if strings.HasPrefix(b.Name, "%pm") {
			if b.SASSMnemonic != "CS2R" && b.SASSMnemonic != "CS2R.32" {
				t.Errorf("%s has mnemonic %s, want CS2R or CS2R.32", b.Name, b.SASSMnemonic)
			}
			if b.SRIndex < 100 || b.SRIndex > 115 {
				t.Errorf("%s has SR index %d, want in range 100..115", b.Name, b.SRIndex)
			}
		}
		if b.Name == "pmevent" && b.SASSMnemonic != "PMTRIG" {
			t.Errorf("pmevent has mnemonic %s, want PMTRIG", b.SASSMnemonic)
		}
	}

	for i := 0; i < 8; i++ {
		name32 := "%pm" + string(rune('0'+i))
		name64 := "%pm" + string(rune('0'+i)) + "_64"
		if !seen[name32] {
			t.Errorf("missing baseline counter %s", name32)
		}
		if !seen[name64] {
			t.Errorf("missing baseline counter %s", name64)
		}
	}
	if !seen["pmevent"] {
		t.Error("missing baseline pmevent")
	}
}

func TestPatchInstructionBytes(t *testing.T) {
	raw := make([]byte, 32)
	// Instruction 0: NOP
	raw[0] = 0x18
	raw[1] = 0x79
	// Instruction 1: NOP
	raw[16] = 0x18
	raw[17] = 0x79

	if err := cudapmpred.PatchInstructionBytes(raw, 0, cudapmpred.PM2); err != nil {
		t.Fatalf("PatchInstructionBytes(0): %v", err)
	}

	pred0, err := cudapmpred.DecodePMPred(sass.Encoding{
		Lo: uint64(raw[0]) | uint64(raw[1])<<8,
		Hi: uint64(raw[8]) | uint64(raw[9])<<8 | uint64(raw[10])<<16 | uint64(raw[11])<<24 |
			uint64(raw[12])<<32 | uint64(raw[13])<<40 | uint64(raw[14])<<48 | uint64(raw[15])<<56,
	}, sass.SM121a)
	if err != nil {
		t.Fatalf("DecodePMPred: %v", err)
	}
	if pred0 != cudapmpred.PM2 {
		t.Errorf("instruction 0 pred = %v, want PM2", pred0)
	}

	// Instruction 1 should be untouched (PMN)
	pred1, err := cudapmpred.DecodePMPred(sass.Encoding{
		Lo: uint64(raw[16]) | uint64(raw[17])<<8,
		Hi: uint64(raw[24]) | uint64(raw[25])<<8 | uint64(raw[26])<<16 | uint64(raw[27])<<24 |
			uint64(raw[28])<<32 | uint64(raw[29])<<40 | uint64(raw[30])<<48 | uint64(raw[31])<<56,
	}, sass.SM121a)
	if err != nil {
		t.Fatalf("DecodePMPred: %v", err)
	}
	if pred1 != cudapmpred.PMN {
		t.Errorf("instruction 1 pred = %v, want PMN", pred1)
	}

	if err := cudapmpred.AdmitArch(sass.SM121a); err != nil {
		t.Errorf("AdmitArch(SM121a) = %v, want nil", err)
	}
	for _, arch := range []sass.Arch{"", sass.Arch("sm_90a"), sass.Arch("sm_100a")} {
		if err := cudapmpred.AdmitArch(arch); !errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("AdmitArch(%q) = %v, want cuda.ErrUnsupported", arch, err)
		}
		if err := cudapmpred.PatchInstructionBytesFor(raw, 0, cudapmpred.PM1, arch); !errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("PatchInstructionBytesFor(%q) = %v, want cuda.ErrUnsupported", arch, err)
		}
	}
}

func TestHostNvdisasmPrecheck(t *testing.T) {
	if _, err := cudapmpred.FindNvdisasm(); err != nil {
		t.Skipf("nvdisasm not installed: %v", err)
	}
	baseEnc := sass.Encoding{
		Lo: 0x0000000000007918, // NOP
		Hi: 0x000e220000000000,
	}

	for _, pred := range []cudapmpred.PMPred{cudapmpred.PMN, cudapmpred.PM1, cudapmpred.PM2, cudapmpred.PM3} {
		enc, err := cudapmpred.EncodePMPred(baseEnc, pred, sass.SM121a)
		if err != nil {
			t.Fatalf("EncodePMPred(%v): %v", pred, err)
		}
		disasm, err := cudapmpred.VerifyEncodingNvdisasm(enc)
		if err != nil {
			t.Fatalf("VerifyEncodingNvdisasm(%v): %v", pred, err)
		}
		if !strings.Contains(disasm, "NOP") {
			t.Errorf("disassembly = %q, want NOP", disasm)
		}
	}
}
