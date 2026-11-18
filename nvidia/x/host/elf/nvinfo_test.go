package elf

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"os"
	"reflect"
	"strings"
	"testing"
)

// A testSection is one section of a synthetic cubin.
type testSection struct {
	name string
	data []byte
}

// testCubin returns a little-endian ELF64 CUDA image holding sections, in
// order, after the null section and .shstrtab. The header is legacy
// (OS ABI 0x33, ABI 7) with the given e_version.
func testCubin(version uint32, sections ...testSection) []byte {
	secs := append([]testSection{{}, {name: ".shstrtab"}}, sections...)
	var names bytes.Buffer
	names.WriteByte(0)
	nameOff := make([]uint32, len(secs))
	for i, s := range secs[1:] {
		nameOff[i+1] = uint32(names.Len())
		names.WriteString(s.name + "\x00")
	}
	secs[1].data = names.Bytes()

	b := make([]byte, 64)
	copy(b, elf.ELFMAG)
	b[elf.EI_CLASS], b[elf.EI_DATA], b[elf.EI_VERSION] = byte(elf.ELFCLASS64), byte(elf.ELFDATA2LSB), byte(elf.EV_CURRENT)
	b[elf.EI_OSABI], b[elf.EI_ABIVERSION] = osabiCUDA, abiLegacy
	put16(b, 16, uint16(elf.ET_EXEC))
	put16(b, 18, uint16(elf.EM_CUDA))
	put32(b, 20, version)
	put16(b, 52, 64)
	put16(b, 58, 64)
	put16(b, 60, uint16(len(secs)))
	put16(b, 62, 1)
	off := make([]uint64, len(secs))
	for i, s := range secs {
		if len(s.data) > 0 {
			off[i] = uint64(len(b))
			b = append(b, s.data...)
		}
	}
	put64(b, 40, uint64(len(b)))
	for i, s := range secs {
		h := make([]byte, 64)
		typ := elf.SHT_PROGBITS
		switch i {
		case 0:
			typ = elf.SHT_NULL
		case 1:
			typ = elf.SHT_STRTAB
		}
		put32(h, 0, nameOff[i])
		put32(h, 4, uint32(typ))
		put64(h, 24, off[i])
		put64(h, 32, uint64(len(s.data)))
		put64(h, 48, 1)
		b = append(b, h...)
	}
	return b
}

// tileirasNVInfo holds the .nv.info.<kernel> sections of two cubins that
// tileiras 13.5.37 (--gpu-name=sm_121 --opt-level=3) wrote for lane 19's
// mm_decode_2048 loop and unrolled forms. cuobjdump -elf reports
// EIATTR_REQNTID 0x100 1 1 and 0x80 1 1, EIATTR_MAXREG_COUNT 0xff, three
// 8-byte EIATTR_KPARAM_INFO entries and EIATTR_CBANK_PARAM_SIZE 0x18 for
// each. The sections mix four-byte HVAL and BVAL records with sized SVAL
// records, so a parser that reads a size field from every record loses its
// place and reports no REQNTID.
var tileirasNVInfo = []struct {
	name, hex string
	reqNTID   [3]int
}{
	{
		"mm_decode_2048_loop",
		"0466040007000000043704008700000004170c00000000000200100000f42100" +
			"04170c00000000000100080000f4210004170c00000000000000000000f42100" +
			"03500000031bff00024c0200035f01010431080090050000a008000004291000" +
			"ffffffffffffffffffffffffffffffff04281000700500002006000020090000" +
			"a0090000024a000004401800a006000003010000ffffffff600f000003010000" +
			"ffffffff0439d001d0000000ff0000000038000000010600e0000000ff000000" +
			"0838000000010600f0000000ff000000103800000001060000010000ff000000" +
			"183800000001060010010000ff0000003838000000010600d0040000ff000000" +
			"083800000a01080050050000ff000000203800000801080000060000ff000000" +
			"2038000000010800a0060000ff0000002038000007010800e0060000ff000000" +
			"203800000a01080020070000ff000000003800000101080070070000ff000000" +
			"183800000a01080010090000ff000000283800000801080060090000ff000000" +
			"2838000000010800600f0000ff0000002838000007010800a00f0000ff000000" +
			"283800000a010800d00f0000ff00000010380000010108007010000008000000" +
			"383800000a01ff002013000096000000003800000a01ff008015000096000000" +
			"083800000101ff009015000096000000103800000a01ff00f025000096000000" +
			"183800000101ff00a02a0000ff0000003838000001010600d02a00000b000000" +
			"083800000a01ff00302b00000a000000203800000a01ff00902b00000f000000" +
			"183800000a01ff00f02b00000a000000283800000a01ff00402c000008000000" +
			"383800000a01ff00902c000096000000103800000a01ff000338ffff041c0800" +
			"f0110000b02a000004100c00000100000100000001000000041e040000000000" +
			"03191800040a08000f000000800318000436040000000000036b0100026d0000",
		[3]int{256, 1, 1},
	},
	{
		"mm_decode_2048_unrolled",
		"0466040007000000043704008700000004170c00000000000200100000f42100" +
			"04170c00000000000100080000f4210004170c00000000000000000000f42100" +
			"03500000031bff00024c01000455c00001000000c004000001000000e0070000" +
			"01000000900d000001000000300f000001000000101000000100000000df0000" +
			"01000000600d010001000000800d010001000000b00d010001000000d00d0100" +
			"01000000e01d020001000000001e020001000000201e020001000000401e0200" +
			"01000000a02e030001000000002f030001000000302f030001000000502f0300" +
			"01000000e03d040001000000103e040001000000303e040001000000503e0400" +
			"01000000303f04000100000080350500035f0101024a0000041c0800c07d0700" +
			"107e070004100c0080000000010000000100000003191800040a08000f000000" +
			"800318000436040000000000036b0100026d0000",
		[3]int{128, 1, 1},
	},
}

func TestKernelsTileiras(t *testing.T) {
	for _, tt := range tileirasNVInfo {
		t.Run(tt.name, func(t *testing.T) {
			sec, err := hex.DecodeString(tt.hex)
			if err != nil {
				t.Fatal(err)
			}
			cubin := testCubin(129,
				testSection{".text." + tt.name, make([]byte, 64)},
				testSection{".nv.info." + tt.name, sec},
				testSection{".nv.shared." + tt.name, make([]byte, 48)})
			f, err := OpenCubin(bytes.NewReader(cubin))
			if err != nil {
				t.Fatal(err)
			}
			ks, err := Kernels(f)
			if err != nil {
				t.Fatal(err)
			}
			want := Kernel{
				Name:        tt.name,
				ReqNTID:     tt.reqNTID,
				MaxReg:      255,
				FrameBytes:  -1, // this cubin has no module .nv.info
				SharedBytes: 48,
				ParamBytes:  24,
				ParamBank:   0x380,
				Params:      []Param{{0, 0, 8}, {1, 8, 8}, {2, 16, 8}},
			}
			if len(ks) != 1 || !reflect.DeepEqual(ks[0], want) {
				t.Errorf("Kernels =\n%+v, want\n%+v", ks, want)
			}
		})
	}
}

// TestKernelsNVCC reads a cubin nvcc wrote. The register counts, static
// shared sizes and stack frames (none) are the ones cuobjdump -res-usage reports (see
// x/isa/sass's TestInspectCubin), and every parameter list must fill
// exactly the parameter bytes the cubin declares.
func TestKernelsNVCC(t *testing.T) {
	raw, err := os.ReadFile("testdata/kernels.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := hex.DecodeString(strings.TrimSpace(string(raw)))
	if err != nil {
		t.Fatal(err)
	}
	f, err := OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		t.Fatal(err)
	}
	ks, err := Kernels(f)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string][2]int{ // registers, shared bytes
		"compute":                 {8, 1024},
		"vector_add":              {12, 1024},
		"ds4_swiglu":              {16, 1024},
		"ds4_rmsnorm":             {30, 1168},
		"ds4_smem_stage_matvec":   {33, 1152},
		"ds4_moe_expert_dispatch": {38, 1024},
		"ds4_iq2_scalar":          {27, 1024},
		"ds4_iq2_simd":            {18, 1024},
		"ds4_q8_0_matvec":         {40, 1024},
	}
	got := make(map[string]Kernel)
	for _, k := range ks {
		got[k.Name] = k
	}
	for name, w := range want {
		k, ok := got[name]
		if !ok {
			t.Errorf("kernel %s missing", name)
			continue
		}
		if k.Registers != w[0] || k.SharedBytes != w[1] || k.FrameBytes != 0 {
			t.Errorf("%s: registers %d shared %d frame %d, want %d %d 0", name, k.Registers, k.SharedBytes, k.FrameBytes, w[0], w[1])
		}
		if k.ParamBytes == 0 || len(k.Params) == 0 {
			t.Errorf("%s: no parameters decoded: %+v", name, k)
		}
		// The fixture is sm_121, where parameters start at c[0x0][0x380].
		if k.ParamBank != 0x380 {
			t.Errorf("%s: ParamBank = %#x, want 0x380", name, k.ParamBank)
		}
		end := 0
		for i, p := range k.Params {
			if p.Ordinal != i || p.Size == 0 {
				t.Errorf("%s: param %d = %+v", name, i, p)
			}
			end = max(end, p.Offset+p.Size)
		}
		if end != k.ParamBytes {
			t.Errorf("%s: params end at %d, cubin declares %d bytes", name, end, k.ParamBytes)
		}
	}
}

func TestNVInfoRecords(t *testing.T) {
	tests := []struct {
		name    string
		hex     string
		want    []NVInfoRecord
		wantErr bool
	}{
		{"empty", "", nil, false},
		{"hval has no size", "031bff00", []NVInfoRecord{{FormatHVal, AttrMaxRegCount, []byte{0xff, 0}}}, false},
		{"nval", "01300000", []NVInfoRecord{{FormatNVal, 0x30, []byte{0, 0}}}, false},
		{"bval", "024c0200", []NVInfoRecord{{FormatBVal, 0x4c, []byte{2, 0}}}, false},
		{"sval", "04190200abcd", []NVInfoRecord{{FormatSVal, 0x19, []byte{0xab, 0xcd}}}, false},
		{"hval then sval", "031bff0004100c00000100000100000001000000", []NVInfoRecord{
			{FormatHVal, AttrMaxRegCount, []byte{0xff, 0}},
			{FormatSVal, AttrReqNTID, []byte{0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}},
		}, false},
		{"sval past end", "031bff0004100c000001", []NVInfoRecord{{FormatHVal, AttrMaxRegCount, []byte{0xff, 0}}}, true},
		{"unknown format", "031bff0009000000", []NVInfoRecord{{FormatHVal, AttrMaxRegCount, []byte{0xff, 0}}}, true},
		{"trailing bytes", "031bff0003", []NVInfoRecord{{FormatHVal, AttrMaxRegCount, []byte{0xff, 0}}}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data, err := hex.DecodeString(tt.hex)
			if err != nil {
				t.Fatal(err)
			}
			got, err := NVInfoRecords(data)
			if (err != nil) != tt.wantErr || err != nil && !errors.Is(err, ErrNVInfo) {
				t.Fatalf("err = %v, wantErr %v", err, tt.wantErr)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("records = %x, want %x", got, tt.want)
			}
		})
	}
}

func TestKernelsMalformed(t *testing.T) {
	tests := []struct {
		name, hex, want string
	}{
		{"truncated", "04100c000001", "needs 12 bytes"},
		{"short reqntid", "041008000001000001000000", "want 12 bytes, have 8"},
		{"short kparam", "0417040000000000", "EIATTR_KPARAM_INFO: want 12 bytes, have 4"},
		{"sval maxreg", "041b0400ff000000", "format 0x4, want HVAL"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sec, err := hex.DecodeString(tt.hex)
			if err != nil {
				t.Fatal(err)
			}
			f, err := OpenCubin(bytes.NewReader(testCubin(129,
				testSection{".text.k", make([]byte, 16)},
				testSection{".nv.info.k", sec})))
			if err != nil {
				t.Fatal(err)
			}
			_, err = Kernels(f)
			if err == nil || !errors.Is(err, ErrNVInfo) || !strings.Contains(err.Error(), tt.want) || !strings.Contains(err.Error(), ".nv.info.k") {
				t.Errorf("Kernels err = %v, want %q naming .nv.info.k", err, tt.want)
			}
		})
	}
}

// FuzzNVInfoRecords, seeded with the real sections of the tileiras and
// cuobjdump fixtures, checks that NVInfoRecords never panics, that the
// records it returns re-encode to exactly the bytes they came from, and
// that it consumes the whole section whenever it reports no error.
func FuzzNVInfoRecords(f *testing.F) {
	for _, tt := range tileirasNVInfo {
		b, _ := hex.DecodeString(tt.hex)
		f.Add(b)
	}
	for _, b := range cuobjdumpSections(f) {
		f.Add(b)
	}
	f.Add([]byte{3, 0x1b, 0xff, 0, 4, 0x10, 0x0c, 0})
	f.Fuzz(func(t *testing.T, data []byte) {
		recs, err := NVInfoRecords(data)
		var enc []byte
		for _, r := range recs {
			enc = append(enc, r.Format, r.Attr)
			if r.Format == FormatSVal {
				enc = binary.LittleEndian.AppendUint16(enc, uint16(len(r.Value)))
			} else if len(r.Value) != 2 {
				t.Fatalf("%#x record with %d-byte value", r.Format, len(r.Value))
			}
			enc = append(enc, r.Value...)
		}
		if !bytes.HasPrefix(data, enc) {
			t.Fatalf("records re-encode to %x, not a prefix of %x", enc, data)
		}
		if err == nil && len(enc) != len(data) {
			t.Fatalf("no error but consumed %d of %d bytes", len(enc), len(data))
		}
		if err != nil && len(enc) == len(data) {
			t.Fatalf("error %v after consuming every byte", err)
		}
		f, ferr := OpenCubin(bytes.NewReader(testCubin(129,
			testSection{".text.k", make([]byte, 16)},
			testSection{".nv.info.k", data})))
		if ferr != nil {
			t.Fatal(ferr)
		}
		if _, kerr := Kernels(f); err != nil && kerr == nil {
			t.Fatalf("Kernels accepted a section NVInfoRecords rejects: %v", err)
		}
	})
}

// TestKernelsSkipsInternal checks that the .text sections nvcc writes for
// its internal helpers, such as $__internal_0_$__cuda_sm3x_div_rn_noftz_f32,
// are not reported as kernels.
func TestKernelsSkipsInternal(t *testing.T) {
	f, err := OpenCubin(bytes.NewReader(testCubin(129,
		testSection{".text.k", make([]byte, 16)},
		testSection{".text.$__internal_0_$__cuda_sm3x_div_rn_noftz_f32", make([]byte, 16)})))
	if err != nil {
		t.Fatal(err)
	}
	ks, err := Kernels(f)
	if err != nil {
		t.Fatal(err)
	}
	if len(ks) != 1 || ks[0].Name != "k" {
		t.Errorf("Kernels = %+v, want only k", ks)
	}
}
