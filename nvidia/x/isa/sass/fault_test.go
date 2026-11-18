package sass

import (
	"bytes"
	"encoding/hex"
	"os"
	"strings"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

func faultFixture(t *testing.T) (*Disassembly, elfinspect.Kernel) {
	t.Helper()
	sass, err := os.ReadFile("testdata/fault/fault.sass")
	if err != nil {
		t.Fatal(err)
	}
	d, err := Parse(bytes.NewReader(sass))
	if err != nil {
		t.Fatalf("Parse fault.sass: %v", err)
	}
	raw, err := os.ReadFile("testdata/fault/fault.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := hex.DecodeString(strings.TrimSpace(string(raw)))
	if err != nil {
		t.Fatal(err)
	}
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		t.Fatal(err)
	}
	ks, err := elfinspect.Kernels(f)
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range ks {
		if k.Name == "probe_fault" {
			return d, k
		}
	}
	t.Fatal("probe_fault kernel not found in fault.cubin.hex")
	return nil, elfinspect.Kernel{}
}

func TestDiagnoseFaultPC_AndMutant(t *testing.T) {
	const sass = `.section .text.paged_attn_decode_v2
.text.paged_attn_decode_v2:
/*0000*/ LDC.64 R2, c[0x0][0x160] ;
/*0010*/ LDC.64 R10, c[0x0][0x168] ;
/*0020*/ LDC.64 R12, c[0x0][0x170] ;
/*0030*/ LDC.64 R14, c[0x0][0x178] ;
/*0040*/ LDG.E.S32 R4, [R10.64] ;
/*0050*/ IMAD.WIDE R6, R4, 0x80, R14 ;
/*0060*/ LDG.E.128 R16, [R6.64+0x0] ;
/*0070*/ EXIT ;
`
	d, err := ParseString(sass)
	if err != nil {
		t.Fatalf("ParseString: %v", err)
	}
	fn := d.Functions[0]

	k := elfinspect.Kernel{
		Name:      "paged_attn_decode_v2",
		ParamBank: 0x160,
		Params: []elfinspect.Param{
			{Ordinal: 0, Offset: 0x00, Size: 8},
			{Ordinal: 1, Offset: 0x08, Size: 8},
			{Ordinal: 2, Offset: 0x10, Size: 8},
			{Ordinal: 3, Offset: 0x18, Size: 8},
		},
	}
	layout := []FieldLayout{
		{Ordinal: 0, Name: "PagedKVArgs.Out", GoType: "cuda.Slice[float32]"},
		{Ordinal: 1, Name: "PagedKVArgs.PageIDs", GoType: "cuda.Slice[int32]"},
		{Ordinal: 2, Name: "PagedKVArgs.KVScale", GoType: "cuda.Slice[float32]"},
		{Ordinal: 3, Name: "PagedKVArgs.BlockTable", GoType: "cuda.Slice[uint8]"},
	}

	diag, err := DiagnoseFaultPC(fn, 0x0060, k, layout)
	if err != nil {
		t.Fatalf("DiagnoseFaultPC: %v", err)
	}
	if diag.ParamOrdinal != 3 {
		t.Fatalf("ParamOrdinal = %d, want 3", diag.ParamOrdinal)
	}
	if diag.Field == nil || diag.Field.Name != "PagedKVArgs.BlockTable" {
		t.Fatalf("Field = %+v, want PagedKVArgs.BlockTable", diag.Field)
	}
	if len(diag.Slice) < 2 {
		t.Fatalf("expected backward slice of >= 2 steps, got %d", len(diag.Slice))
	}

	// Mutant: fault PC points to 0x0040 (reading [R10.64] -> param #1 PageIDs),
	// NOT param #3 BlockTable. Verifies DiagnoseFaultPC does not hardcode a field.
	mdiag, err := DiagnoseFaultPC(fn, 0x0040, k, layout)
	if err != nil {
		t.Fatalf("mutant DiagnoseFaultPC: %v", err)
	}
	if mdiag.ParamOrdinal != 1 || mdiag.Field == nil || mdiag.Field.Name != "PagedKVArgs.PageIDs" {
		t.Fatalf("mutant got ordinal=%d field=%+v, want ordinal=1 PagedKVArgs.PageIDs", mdiag.ParamOrdinal, mdiag.Field)
	}

	// Non-existent PC must fail cleanly.
	if _, err := DiagnoseFaultPC(fn, 0x0990, k, layout); err == nil {
		t.Fatal("expected error for missing fault PC")
	}

	// Zero ParamBank must fail cleanly.
	noBank := k
	noBank.ParamBank = 0
	if _, err := DiagnoseFaultPC(fn, 0x0060, noBank, layout); err == nil {
		t.Fatal("expected error when ParamBank is 0")
	}
}

func TestDiagnoseFaultPC_ArchParamBank(t *testing.T) {
	const sm90aSASS = `.section .text.k90
.text.k90:
/*0000*/ LDC.64 R2, c[0x0][0x160] ;
/*0010*/ LDC.64 R4, c[0x0][0x168] ;
/*0020*/ LDG.E.S32 R6, [R2.64] ;
/*0030*/ STG.E [R4.64], R6 ;
/*0040*/ EXIT ;
`
	d90, err := ParseString(sm90aSASS)
	if err != nil {
		t.Fatalf("ParseString(sm90a): %v", err)
	}
	k90 := elfinspect.Kernel{
		Name:      "k90",
		ParamBank: 0x160,
		Params: []elfinspect.Param{
			{Ordinal: 0, Offset: 0x00, Size: 8},
			{Ordinal: 1, Offset: 0x08, Size: 8},
		},
	}
	layout90 := []FieldLayout{
		{Ordinal: 0, Name: "Args.In", GoType: "cuda.Slice[int32]"},
		{Ordinal: 1, Name: "Args.Out", GoType: "cuda.Slice[int32]"},
	}

	d121, k121 := faultFixture(t)
	if k121.ParamBank != 0x380 {
		t.Fatalf("sm_121a ParamBank = %#x, want 0x380", k121.ParamBank)
	}
	layout121 := []FieldLayout{
		{Ordinal: 0, Name: "PadPtr.Ptr", GoType: "cuda.Slice[int32]"},
		{Ordinal: 1, Name: "Args.B", GoType: "cuda.Slice[int32]"},
		{Ordinal: 2, Name: "Args.Out", GoType: "cuda.Slice[int32]"},
	}

	tests := []struct {
		name      string
		fn        *Function
		k         elfinspect.Kernel
		layout    []FieldLayout
		faultPC   uint64
		wantOrd   int
		wantField string
	}{
		{
			name:      "sm_90a_param0",
			fn:        d90.Functions[0],
			k:         k90,
			layout:    layout90,
			faultPC:   0x0020,
			wantOrd:   0,
			wantField: "Args.In",
		},
		{
			name:      "sm_90a_param1",
			fn:        d90.Functions[0],
			k:         k90,
			layout:    layout90,
			faultPC:   0x0030,
			wantOrd:   1,
			wantField: "Args.Out",
		},
		{
			name:      "sm_121a_param0",
			fn:        d121.Function("probe_fault"),
			k:         k121,
			layout:    layout121,
			faultPC:   0x00a0,
			wantOrd:   0,
			wantField: "PadPtr.Ptr",
		},
		{
			name:      "sm_121a_param1",
			fn:        d121.Function("probe_fault"),
			k:         k121,
			layout:    layout121,
			faultPC:   0x00c0,
			wantOrd:   1,
			wantField: "Args.B",
		},
		{
			name:      "sm_121a_param2",
			fn:        d121.Function("probe_fault"),
			k:         k121,
			layout:    layout121,
			faultPC:   0x00f0,
			wantOrd:   2,
			wantField: "Args.Out",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.fn == nil {
				t.Fatal("nil function")
			}
			diag, err := DiagnoseFaultPC(tt.fn, tt.faultPC, tt.k, tt.layout)
			if err != nil {
				t.Fatalf("DiagnoseFaultPC(%#x): %v", tt.faultPC, err)
			}
			if diag.ParamOrdinal != tt.wantOrd {
				t.Errorf("ParamOrdinal = %d, want %d (ParamOffset=%#x)", diag.ParamOrdinal, tt.wantOrd, diag.ParamOffset)
			}
			if diag.Field == nil || diag.Field.Name != tt.wantField {
				t.Errorf("Field = %+v, want %s", diag.Field, tt.wantField)
			}
		})
	}

	// Mutation: force the old pre-Blackwell constant (0x160) on the sm_121a
	// fixture. A load from c[0x0][0x380] (param 0, PadPtr.Ptr) becomes
	// 0x380 - 0x160 = 0x220, misattributing it to param 1 (Args.B).
	mutated := k121
	mutated.ParamBank = 0x160
	mdiag, err := DiagnoseFaultPC(d121.Function("probe_fault"), 0x00a0, mutated, layout121)
	if err != nil {
		t.Fatalf("mutated DiagnoseFaultPC: %v", err)
	}
	if mdiag.ParamOrdinal != 1 || mdiag.Field == nil || mdiag.Field.Name != "Args.B" {
		t.Fatalf("mutated sm_121a with ParamBank=0x160 got ordinal=%d field=%+v, want misattribution to ordinal=1 (Args.B)",
			mdiag.ParamOrdinal, mdiag.Field)
	}
}
