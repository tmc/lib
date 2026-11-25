package probe

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

func loadProbeJSON[T any](t *testing.T, name string) (T, string) {
	t.Helper()
	var v T
	data, err := os.ReadFile(filepath.Join("..", "..", "testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal(err)
	}
	return v, fmt.Sprintf("%x", sha256.Sum256(data))
}

func TestSM103ObservedWords(t *testing.T) {
	for _, fixture := range []struct{ input, capture string }{
		{"sm103a_preregistered.json", "sm103a_observed.json"},
		{"sm103a_mxf8_floor_preregistered.json", "sm103a_mxf8_floor_observed.json"},
	} {
		t.Run(fixture.input, func(t *testing.T) {
			pre, digest := loadProbeJSON[SM103PreregisteredFile](t, fixture.input)
			run, _ := loadProbeJSON[HardwareRunReceipt](t, fixture.capture)
			if run.Provenance.SMArch != "sm_103a" || run.Provenance.Hostname != "" || run.Provenance.GPUUUID != "" {
				t.Fatal("invalid GB300 observation provenance")
			}
			s := run.Stage6A
			if s == nil || s.PreregisteredSHA256 != digest {
				t.Fatalf("observations must match preregistration SHA-256 %s", digest)
			}
			check := func(name, want string) {
				t.Helper()
				if got := s.ObservedWords[name]; got != want {
					t.Errorf("%s: hardware = %q, reference = %s", name, got, want)
				}
			}
			for _, cases := range [][]SM103U16Probe{pre.BF16, pre.F16} {
				for _, p := range cases {
					check(p.Name, p.Expected)
				}
			}
			for _, p := range pre.MXF8 {
				want, err := MXF8CurrentWord(p)
				if err != nil {
					t.Fatal(err)
				}
				check(p.Name, fmtU32(want))
				if p.Name == "mxf8-no-minus133-clamp" && p.Expected == fmtU32(want) {
					t.Error("historically falsified prediction changed")
				}
			}
			for _, p := range pre.Lane5Desc {
				if got := s.LayoutHashes[p.Name]; got != p.ExpectedAllLanesSHA256 {
					t.Errorf("%s: hardware digest = %q, reference = %s", p.Name, got, p.ExpectedAllLanesSHA256)
				}
				_, _, want := GenerateLane5DescTile(p)
				for _, cell := range p.SampleLanes {
					key := fmt.Sprintf("%s/%d/%d", p.Name, cell.RowOrLane, cell.Col)
					check(key, fmtU32(want[cell.RowOrLane*p.N+cell.Col]))
				}
			}
		})
	}
}
