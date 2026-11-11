package cudakernel

import (
	"encoding/hex"
	"testing"
)

const capturedGlobal = "042f0800b201000040000000"
const capturedLocal = "043704008200000004170c00000000000600280000f0210004170c00000000000500200000f0110004170c000000000004001c0000f0110004170c00000000000300180000f0110004170c00000000000200100000f0210004170c00000000000100080000f0210004170c00000000000000000000f0210003500000031b4000024c010004550801010000002001000001000000c009000001000000f009000001000000e00b000001000000b00c000001000000c01b000001000000001c000001000000701d000001000000601f000001000000e022000001000000002e000001000000402f000001000000602f000001000000d030000001000000c032000001000000403600000100000060390000010000003041000001000000704200000100000090420000010000000044000001000000f0450000010000007049000001000000904c000001000000c053000001000000a055000001000000c05500000100000030570000010000002059000001000000a05c000001000000c05f000001000000806200000100000000750000035f0101041c0c0070940000b098000040a1000004050c00000200000100000001000000041e04000000000003193000040a08008e040000100230000436040008000000"

func TestCUBINCapturedNVInfoFraming(t *testing.T) {
	captured, e := hex.DecodeString(capturedLocal)
	if e != nil {
		t.Fatal(e)
	}
	for _, tt := range []struct {
		name          string
		global, local []byte
		known         bool
		value         uint32
	}{
		{"captured local with rebound synthetic symbol", allocationRecord(0x2f, 1, 64), captured, true, 64},
		{"captured local missing global", nil, captured, false, 0},
		{"captured local explicit zero", allocationRecord(0x2f, 1, 0), captured, true, 0},
		{"ceiling only", nil, []byte{3, 0x1b, 64, 0}, false, 0},
		{"conflict after inline", allocationRecord(0x2f, 1, 64), []byte{3, 0x1b, 8, 0, 4, 0x2f, 4, 0, 65, 0, 0, 0}, false, 0},
		{"truncated inline", allocationRecord(0x2f, 1, 64), []byte{3, 0x1b, 64}, false, 0},
		{"truncated sized", allocationRecord(0x2f, 1, 64), []byte{4, 0x7f, 8, 0, 1}, false, 0},
		{"unknown format", allocationRecord(0x2f, 1, 64), []byte{5, 0x7f, 0, 0}, false, 0},
		{"unknown attribute", allocationRecord(0x2f, 1, 64), []byte{4, 0x7f, 4, 0, 1, 2, 3, 4}, true, 64},
	} {
		t.Run(tt.name, func(t *testing.T) {
			image := registerImage(tt.global, tt.local)
			r, e := ParseCUBIN(image)
			if e != nil {
				t.Fatal(e)
			}
			v, ok := r.AllocatedRegisters["kernel"]
			if ok != tt.known || ok && v != tt.value {
				t.Fatalf("map=%v want %v/%d", r.AllocatedRegisters, tt.known, tt.value)
			}
		})
	}
}
