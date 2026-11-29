package sass

import (
	"encoding/hex"
	"reflect"
	"strings"
	"testing"
)

func TestParamLayoutV2(t *testing.T) {
	// CUDA 13.5 tileiras records for a kernel with three pointers and one
	// scalar. The first pointer has synthetic nonzero pointee alignment.
	const bank = "040a08001400000080031c00"
	const ptr0 = "04450c00000000000000000008000504"
	const ptr1 = "04450c00000000000100080008000004"
	const ptr2 = "04450c00000000000200100008000004"
	const scalar = "04450c00000000000300180004000000"

	want := ParamLayout{Base: 0x380, Size: 28, Params: []Param{{0, 0, 8}, {1, 8, 8}, {2, 16, 8}, {3, 24, 4}}}
	for _, tt := range []struct {
		name, records, err string
	}{
		{"valid", scalar + ptr2 + ptr1 + ptr0 + bank, ""},
		{"missing bank", ptr0, "parameters but no EIATTR_PARAM_CBANK"},
		{"wrong format", bank + "03450000", "EIATTR_KPARAM_INFO_V2 has format"},
		{"short header", bank + "04450c", "truncated EIATTR_KPARAM_INFO_V2 header"},
		{"wrong length", bank + "044508000000000000000000", "EIATTR_KPARAM_INFO_V2 has 8 bytes"},
		{"overrun", bank + ptr0[:len(ptr0)-2], "overruns its section"},
		{"duplicate ordinal", bank + ptr0 + ptr0, "parameter 0"},
		{"overlap", bank + ptr0 + "04450c00000000000100040008000004", "overlap"},
		{"duplicate bank", bank + ptr0 + bank, "multiple EIATTR_PARAM_CBANK records"},
		{"zero size", bank + ptr0[:len(ptr0)-8] + "00000504", "does not fit"},
		{"outside bank", bank + ptr0[:len(ptr0)-8] + "08010504", "does not fit"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			data, err := hex.DecodeString(tt.records)
			if err != nil {
				t.Fatal(err)
			}
			got, err := parseParamLayout("kernel", data)
			if tt.err != "" {
				if err == nil || !strings.Contains(err.Error(), tt.err) {
					t.Fatalf("layout = %+v, err = %v, want error containing %q", got, err, tt.err)
				}
				return
			}
			if err != nil || !reflect.DeepEqual(got, want) {
				t.Fatalf("layout = %+v, err = %v, want %+v", got, err, want)
			}
		})
	}
}

func TestParamLayoutLegacyCompatibility(t *testing.T) {
	// Legacy sections retain their handling of bank and offset metadata.
	const firstBank = "040a08001400000080031000"
	const lastBank = "040a08001400000000021000"
	const first = "04170c00000000000000000000002000"
	const second = "04170c00000000000100040000002000"
	data, err := hex.DecodeString(firstBank + first + second + lastBank)
	if err != nil {
		t.Fatal(err)
	}
	want := ParamLayout{Base: 0x200, Size: 16, Params: []Param{{0, 0, 8}, {1, 4, 8}}}
	got, err := parseParamLayout("legacy", data)
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("layout = %+v, err = %v, want %+v", got, err, want)
	}
}
