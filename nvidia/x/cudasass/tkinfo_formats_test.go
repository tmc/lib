package cudasass_test

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudasass"
)

// Fixtures holding the .note.nv.tkinfo section of real images byte for
// byte; see testdata/README.md.
const (
	ptxas127Fixture = "testdata/tkinfo-ptxas-12.7-finalizer-sm120.cubin.hex"
	ptxas129Fixture = "testdata/tkinfo-ptxas-12.9-finalizer-loaded-cc121.cubin.hex"
)

func TestReadToolchainsDescriptorVersions(t *testing.T) {
	finalizer := cudasass.Toolchain{Tool: "finalizer", Version: "Cuda compilation tools, release 13.4, V13.4.48", Count: 1}
	tests := []struct {
		fixture string
		want    []cudasass.Toolchain
	}{
		{ptxas127Fixture, []cudasass.Toolchain{finalizer, {Tool: "ptxas", Version: "Cuda compilation tools, release 12.7, V12.7.0", Count: 1}}},
		{ptxas129Fixture, []cudasass.Toolchain{finalizer, {Tool: "ptxas", Version: "Cuda compilation tools, release 12.9, V12.9.0", Count: 1}}},
	}
	for _, tt := range tests {
		t.Run(tt.fixture, func(t *testing.T) {
			b := readHexFixture(t, tt.fixture)
			if b == nil {
				t.Fatal("missing fixture")
			}
			got, err := cudasass.ReadToolchains(bytes.NewReader(b))
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(tt.want) {
				t.Fatalf("ReadToolchains = %v, want %v", got, tt.want)
			}
			for i := range got {
				if got[i] != tt.want[i] {
					t.Errorf("toolchain %d = %v, want %v", i, got[i], tt.want[i])
				}
			}
		})
	}
}

// TestReadTargetDescriptorVersions reads the -arch option of notes whose
// version word is 127 or 129. Each fixture also has a finalizer note with
// no -arch option, which does not vote.
func TestReadTargetDescriptorVersions(t *testing.T) {
	for _, fixture := range []string{ptxas127Fixture, ptxas129Fixture} {
		t.Run(fixture, func(t *testing.T) {
			b := readHexFixture(t, fixture)
			if b == nil {
				t.Fatal("missing fixture")
			}
			got, err := cudasass.ReadTarget(bytes.NewReader(b))
			if err != nil {
				t.Fatal(err)
			}
			if got.String() != "sm_120" {
				t.Errorf("ReadTarget = %s, want sm_120", got)
			}
		})
	}
}

// TestTKInfoUnknownVersion refuses a version word not measured.
func TestTKInfoUnknownVersion(t *testing.T) {
	b := readHexFixture(t, ptxas127Fixture)
	if b == nil {
		t.Fatal("missing fixture")
	}
	i := bytes.Index(b, []byte("NVIDIA Corp\x00\x7f\x00\x00\x00"))
	if i < 0 {
		t.Fatal("fixture has no note with version word 127")
	}
	b[i+12] = 128
	if _, err := cudasass.ReadToolchains(bytes.NewReader(b)); err == nil || !strings.Contains(err.Error(), "descriptor version 128") {
		t.Errorf("version 128: err = %v", err)
	}
}
