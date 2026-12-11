package cudas2r_test

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudas2r"
)

func TestTableCompleteness(t *testing.T) {
	table := cudas2r.Table()
	if len(table) != 256 {
		t.Fatalf("Table() length = %d, want 256", len(table))
	}

	seenIndices := make(map[uint8]bool)
	seenNames := make(map[string]bool)

	for i, desc := range table {
		if desc.Index != uint8(i) {
			t.Errorf("entry %d has Index %d, want %d", i, desc.Index, i)
		}
		if desc.Name == "" {
			t.Errorf("entry %d has empty Name", i)
		}
		if seenIndices[desc.Index] {
			t.Errorf("duplicate Index %d", desc.Index)
		}
		seenIndices[desc.Index] = true
		seenNames[desc.Name] = true
	}

	if len(seenIndices) != 256 {
		t.Errorf("seen %d distinct indices, want 256", len(seenIndices))
	}

	// Spot-check key registers
	spotChecks := map[uint8]string{
		0:   "SR_LANEID",
		1:   "SR_CLOCK",
		32:  "SR_TID",
		33:  "SR_TID.X",
		34:  "SR_TID.Y",
		35:  "SR_TID.Z",
		37:  "SR_CTAID.X",
		38:  "SR_CTAID.Y",
		39:  "SR_CTAID.Z",
		40:  "SR_NTID",
		80:  "SR_CLOCKLO",
		81:  "SR_CLOCKHI",
		82:  "SR_GLOBALTIMERLO",
		83:  "SR_GLOBALTIMERHI",
		100: "SR_PM0",
		102: "SR_PM1",
		104: "SR_PM2",
		106: "SR_PM3",
		255: "SRZ",
	}

	for idx, wantName := range spotChecks {
		desc := table[idx]
		if desc.Name != wantName {
			t.Errorf("table[%d].Name = %q, want %q", idx, desc.Name, wantName)
		}
	}
}

func TestLookup(t *testing.T) {
	desc0 := cudas2r.LookupByIndex(0)
	if desc0.Name != "SR_LANEID" {
		t.Errorf("LookupByIndex(0) = %q, want SR_LANEID", desc0.Name)
	}

	descClock, ok := cudas2r.LookupByName("SR_CLOCK")
	if !ok || descClock.Index != 1 {
		t.Errorf("LookupByName(SR_CLOCK) = %v (ok=%v), want index 1", descClock, ok)
	}

	descPTX, ok := cudas2r.LookupByName("%laneid")
	if !ok || descPTX.Index != 0 {
		t.Errorf("LookupByName(%%laneid) = %v (ok=%v), want index 0", descPTX, ok)
	}

	_, ok = cudas2r.LookupByName("NONEXISTENT_REGISTER")
	if ok {
		t.Error("LookupByName accepted non-existent register")
	}
}

func TestAuditPTXSpecialRegisters(t *testing.T) {
	audit := cudas2r.AuditPTXSpecialRegisters()
	if len(audit) < 20 {
		t.Fatalf("AuditPTXSpecialRegisters returned %d mappings, want at least 20", len(audit))
	}

	expectedPTX := []string{
		"%laneid", "%clock", "%clock_lo", "%clock_hi",
		"%globaltimer_lo", "%globaltimer_hi",
		"%tid.x", "%tid.y", "%tid.z",
		"%ctaid.x", "%ctaid.y", "%ctaid.z",
		"%ntid", "%smid",
		"%pm0", "%pm1", "%pm2", "%pm3",
	}

	for _, name := range expectedPTX {
		desc, ok := audit[name]
		if !ok {
			t.Errorf("audit missing PTX register %s", name)
			continue
		}
		if desc.PTXName != name {
			t.Errorf("descriptor PTXName = %q, want %q", desc.PTXName, name)
		}
	}
}

func TestEncodeInstructions(t *testing.T) {
	ctrl := sass.ControlCode{Stall: 2, Yield: true, WriteBarrier: 7, ReadBarrier: 7}

	tests := []struct {
		name    string
		encode  func() (sass.Encoding, error)
		wantLo  uint64
		wantSel uint64
	}{
		{
			name: "S2R R0, SR_LANEID",
			encode: func() (sass.Encoding, error) {
				return cudas2r.EncodeS2R(0, 0, "", ctrl)
			},
			wantLo:  0x0000000000007919,
			wantSel: 0,
		},
		{
			name: "S2R R5, SR_TID.X",
			encode: func() (sass.Encoding, error) {
				return cudas2r.EncodeS2R(5, 33, "", ctrl)
			},
			wantLo:  0x0000000000057919,
			wantSel: 33,
		},
		{
			name: "S2UR UR2, SR_CTAID.X",
			encode: func() (sass.Encoding, error) {
				return cudas2r.EncodeS2UR(2, 37, "", ctrl)
			},
			wantLo:  0x00000000000279c3,
			wantSel: 37,
		},
		{
			name: "CS2R R4, SR_PM0 64-bit",
			encode: func() (sass.Encoding, error) {
				return cudas2r.EncodeCS2R(4, 100, true, "", ctrl)
			},
			wantLo:  0x0000000000047805,
			wantSel: 100,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			enc, err := tt.encode()
			if err != nil {
				t.Fatalf("encode failed: %v", err)
			}
			if enc.Lo != tt.wantLo {
				t.Errorf("enc.Lo = %#x, want %#x", enc.Lo, tt.wantLo)
			}
			sel := (enc.Hi >> 8) & 0xff
			if sel != tt.wantSel {
				t.Errorf("enc.Hi selector = %d, want %d", sel, tt.wantSel)
			}
		})
	}
}

func TestNegativeControls(t *testing.T) {
	ctrl := sass.ControlCode{Stall: 2, Yield: true, WriteBarrier: 7, ReadBarrier: 7}
	if _, err := cudas2r.EncodeS2R(0, 0, "INVALID_PRED", ctrl); err == nil {
		t.Error("EncodeS2R accepted invalid predicate register")
	}
	if err := cudas2r.AdmitArch(sass.SM121a); err != nil {
		t.Errorf("AdmitArch(SM121a) = %v, want nil", err)
	}
	for _, arch := range []sass.Arch{"", sass.Arch("sm_90a"), sass.Arch("sm_100a")} {
		if err := cudas2r.AdmitArch(arch); !errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("AdmitArch(%q) = %v, want cuda.ErrUnsupported", arch, err)
		}
		if _, err := cudas2r.EncodeS2RFor(arch, 0, 0, "", ctrl); !errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("EncodeS2RFor(%q) = %v, want cuda.ErrUnsupported", arch, err)
		}
		if _, err := cudas2r.EncodeS2URFor(arch, 0, 0, "", ctrl); !errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("EncodeS2URFor(%q) = %v, want cuda.ErrUnsupported", arch, err)
		}
		if _, err := cudas2r.EncodeCS2RFor(arch, 0, 0, false, "", ctrl); !errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("EncodeCS2RFor(%q) = %v, want cuda.ErrUnsupported", arch, err)
		}
	}
}

func TestHostNvdisasmPrecheck(t *testing.T) {
	if _, err := cudas2r.FindNvdisasm(); err != nil {
		t.Skipf("nvdisasm not installed: %v", err)
	}
	ctrl := sass.ControlCode{Stall: 2, Yield: true, WriteBarrier: 7, ReadBarrier: 7}
	enc, err := cudas2r.EncodeS2R(0, 0, "", ctrl) // S2R R0, SR_LANEID
	if err != nil {
		t.Fatalf("EncodeS2R: %v", err)
	}

	disasm, err := cudas2r.VerifyEncodingNvdisasm(enc)
	if err != nil {
		t.Fatalf("VerifyEncodingNvdisasm: %v", err)
	}
	if !strings.Contains(disasm, "S2R") || !strings.Contains(disasm, "SR_LANEID") {
		t.Errorf("disassembly = %q, want S2R with SR_LANEID", disasm)
	}
}
