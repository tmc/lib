package cudacapture_test

import (
	"bytes"
	"encoding/binary"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacapture"
)

// TestLoadCodeLegacyCubinHeader loads the fixture with its CUBIN header
// rewritten to the legacy form nvcc 12.9 writes (OS ABI 0x33, ABI 7,
// e_version 129), which debug/elf alone rejects. The decoded code must be
// the same as for the original header.
func TestLoadCodeLegacyCubinHeader(t *testing.T) {
	c := loadFixtureCapture(t, "", "")
	want, err := cudacapture.LoadCode(c)
	if err != nil {
		t.Fatal(err)
	}
	legacy := bytes.Clone(c.Files["kernels.cubin"])
	legacy[7], legacy[8] = 0x33, 7
	binary.LittleEndian.PutUint32(legacy[20:], 129)
	c.Files["kernels.cubin"] = legacy
	got, err := cudacapture.LoadCode(c)
	if err != nil {
		t.Fatalf("LoadCode with a legacy header: %v", err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Error("legacy header decoded differently")
	}
}
