package cudakernel

import "testing"

// This checks static exact-name presence, not whether the driver can resolve or
// launch either raw function. The portable ELF fixture deliberately has no
// compiler/driver-origin entry-classification authority.
func TestCUBINExactSymbolPresence(t *testing.T) {
	schema, err := NewSchema()
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name string
		want bool
	}{
		{"kernel", true},
		{"helper", true},
		{"ker", false},
		{"ernel", false},
		{"elp", false},
		{"absent", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			for _, registers := range [][]byte{nil, allocationRecord(0x2f, 1, 80)} {
				image := registerImage(registers, nil)
				info, err := ParseCUBIN(image)
				if err != nil || len(info.Symbols) != 2 {
					t.Fatalf("raw inventory = %+v, %v", info, err)
				}
				_, err = NewArtifact(KindCUBIN, image, tt.name, schema, "sm_90")
				if (err == nil) != tt.want {
					t.Fatalf("name %q admitted=%v, want %v: %v", tt.name, err == nil, tt.want, err)
				}
			}
		})
	}
}
