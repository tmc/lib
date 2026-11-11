package cudaoccupancy

import (
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"testing"
)

const capturedGlobal = "042f0800b201000040000000"
const capturedLocal = "043704008200000004170c00000000000600280000f0210004170c00000000000500200000f0110004170c000000000004001c0000f0110004170c00000000000300180000f0110004170c00000000000200100000f0210004170c00000000000100080000f0210004170c00000000000000000000f0210003500000031b4000024c010004550801010000002001000001000000c009000001000000f009000001000000e00b000001000000b00c000001000000c01b000001000000001c000001000000701d000001000000601f000001000000e022000001000000002e000001000000402f000001000000602f000001000000d030000001000000c032000001000000403600000100000060390000010000003041000001000000704200000100000090420000010000000044000001000000f0450000010000007049000001000000904c000001000000c053000001000000a055000001000000c05500000100000030570000010000002059000001000000a05c000001000000c05f000001000000806200000100000000750000035f0101041c0c0070940000b098000040a1000004050c00000200000100000001000000041e04000000000003193000040a08008e040000100230000436040008000000"

func capturedBytes(t *testing.T, s string) []byte {
	t.Helper()
	b, e := hex.DecodeString(s)
	if e != nil {
		t.Fatal(e)
	}
	return b
}
func TestCapturedNVInfoFraming(t *testing.T) {
	global, local := capturedBytes(t, capturedGlobal), capturedBytes(t, capturedLocal)
	index := binary.LittleEndian.Uint32(global[4:8])
	syms := make([]elf.Symbol, index)
	syms[index-1].Name = "captured"
	for _, tt := range []struct {
		name          string
		global, local []byte
		state         RegisterAllocation
		value         int
	}{
		{"captured", global, local, RegisterAllocationPresent, 64},
		{"no allocation", nil, local, RegisterAllocationAbsent, 0},
		{"explicit zero", append(append([]byte{}, global[:8]...), 0, 0, 0, 0), local, RegisterAllocationPresent, 0},
		{"ceiling is not allocation", nil, []byte{3, AttrMaxRegCount, 64, 0}, RegisterAllocationAbsent, 0},
		{"conflict after inline", global, []byte{3, AttrMaxRegCount, 8, 0, 4, AttrRegCount, 4, 0, 65, 0, 0, 0}, RegisterAllocationInvalid, 65},
		{"trailing partial header", global, []byte{1, 0x7f, 0, 0, 4}, RegisterAllocationInvalid, 64},
		{"truncated inline", global, []byte{3, AttrMaxRegCount, 64}, RegisterAllocationInvalid, 64},
		{"truncated sized", global, []byte{4, 0x7f, 8, 0, 1}, RegisterAllocationInvalid, 64},
		{"unknown format", global, []byte{5, 0x7f, 0, 0}, RegisterAllocationInvalid, 64},
		{"unknown attribute", global, []byte{4, 0x7f, 4, 0, 1, 2, 3, 4}, RegisterAllocationPresent, 64},
		{"unsupported allocation format", global, []byte{3, AttrRegCount, 64, 0}, RegisterAllocationInvalid, 64},
	} {
		t.Run(tt.name, func(t *testing.T) {
			a := &KernelResourceInfo{Name: "captured", RegisterAllocation: RegisterAllocationAbsent}
			b := &KernelResource{Name: "captured", RegisterAllocation: RegisterAllocationAbsent}
			parseNVInfoGlobalInfo(tt.global, syms, map[string]*KernelResourceInfo{"captured": a})
			parseNVInfoPerKernelInfo(tt.local, a)
			parseNVInfoGlobal(tt.global, syms, map[string]*KernelResource{"captured": b})
			parseNVInfoPerKernel(tt.local, b)
			if a.RegisterAllocation != tt.state || b.RegisterAllocation != tt.state || a.Registers != tt.value || b.Registers != tt.value {
				t.Fatalf("info=%+v resource=%+v want %s/%d", a, b, tt.state, tt.value)
			}
		})
	}
}
