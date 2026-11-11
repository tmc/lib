package cudainspect

import (
	"encoding/binary"
	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
	"testing"
)

func TestDecodedRegisterPresence(t *testing.T) {
	attr := func(v uint32) []byte {
		b := []byte{4, cudaoccupancy.AttrRegCount, 4, 0, 0, 0, 0, 0}
		binary.LittleEndian.PutUint32(b[4:], v)
		return b
	}
	for _, tt := range []struct {
		name  string
		data  []byte
		state cudaoccupancy.RegisterAllocation
		known bool
		value uint32
		raw   int
	}{
		{"zero", attr(0), cudaoccupancy.RegisterAllocationPresent, true, 0, 0},
		{"positive", attr(80), cudaoccupancy.RegisterAllocationPresent, true, 80, 80},
		{"absent", nil, cudaoccupancy.RegisterAllocationAbsent, false, 0, 0},
		{"conflict", append(attr(80), attr(104)...), cudaoccupancy.RegisterAllocationInvalid, false, 0, 104},
		{"malformed", []byte{4, cudaoccupancy.AttrRegCount, 2, 0, 1, 0}, cudaoccupancy.RegisterAllocationInvalid, false, 0, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			i, _ := NewInspector(".")
			r, e := i.Inspect(registerELF(tt.data), "kernel")
			if e != nil {
				t.Fatal(e)
			}
			if r.RegCountKnown != tt.known || r.RegCount != tt.value || r.RegisterAllocation != tt.state || r.RawRegisterCount == nil || *r.RawRegisterCount != tt.raw {
				t.Fatalf("lost presence/raw distinction: %+v", r)
			}
			// The structured feature validator must also accept recorded zero.
			if tt.known {
				if e := checkRegisters([]byte("0")); e != nil {
					t.Fatal(e)
				}
			}
		})
	}
}
