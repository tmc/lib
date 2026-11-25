package probe

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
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

func TestSM103ChainedAndLayoutFObservedWords(t *testing.T) {
	run, _ := loadProbeJSON[struct {
		SchemaVersion       int                `json:"schema_version"`
		CaptureBinarySHA256 string             `json:"capture_binary_sha256"`
		Provenance          HardwareProvenance `json:"provenance"`
		Chained             []Stage6BDistStats `json:"chained_and_mxf4_single"`
		RandomLayoutF       []LayoutFCapture   `json:"random_layout_f"`
	}](t, "sm103a_followup_observed.json")
	if run.SchemaVersion != 1 || run.Provenance.SMArch != "sm_103a" ||
		run.Provenance.Hostname != "" || run.Provenance.GPUUUID != "" {
		t.Fatal("invalid GB300 observation provenance")
	}
	if digest, err := hex.DecodeString(run.CaptureBinarySHA256); err != nil || len(digest) != sha256.Size {
		t.Fatal("invalid capture binary SHA-256")
	}
	layout := RandomLayoutFProbes()
	if len(run.RandomLayoutF) != len(layout) || len(layout) != 24 {
		t.Fatalf("got %d Layout F captures, want 24", len(run.RandomLayoutF))
	}
	for i, p := range layout {
		t.Run(fmt.Sprintf("%s/%d/%d", p.Name, p.Seed, p.KSteps), func(t *testing.T) {
			item := run.RandomLayoutF[i]
			_, _, want := GenerateLane5DescTile(p)
			if item.Name != p.Name || item.Seed != p.Seed || item.Steps != p.KSteps || item.Words != len(want) {
				t.Fatalf("incorrect Layout F descriptor: %+v", item)
			}
			if digest := HashUint32LE(want); item.SHA256 != digest {
				t.Errorf("hardware digest = %s, reference = %s", item.SHA256, digest)
			}
			checkObservedSample(t, item.Sample, want)
		})
	}

	type key struct {
		kind, dist string
		seed       uint64
		k          int
	}
	captures := make(map[key]Stage6BDistStats, len(run.Chained))
	for _, row := range run.Chained {
		key := key{row.Kind, row.Distribution, row.Seed, row.K}
		if _, ok := captures[key]; ok {
			t.Fatalf("duplicate capture: %+v", key)
		}
		captures[key] = row
	}
	for seed := uint64(1); seed <= 3; seed++ {
		for kind, name := range []string{"bf16", "mxf8", "mxf4"} {
			lengths := []int{960, 2880}
			if kind == 2 {
				lengths = []int{64, 960, 2880}
			}
			for _, k := range lengths {
				steps := k / (16 << kind)
				for d, dist := range ChainDistributions {
					key := key{name, dist.Name, seed, k}
					item := captures[key]
					delete(captures, key)
					t.Run(fmt.Sprintf("%s/%d/%s/%d", name, k, dist.Name, seed), func(t *testing.T) {
						const dots = ChainM * ChainN
						if item.Steps != steps || item.Tiles != 1024 || item.DotsChecked != 1024*dots ||
							item.Mismatches != 0 || (steps > 1 && item.NonzeroC == 0) {
							t.Fatalf("incomplete capture: %+v", item)
						}
						sum, err := hex.DecodeString(item.HardwareSHA256)
						if err != nil || len(sum) != sha256.Size || item.HardwareSHA256 != item.ReferenceSHA256 {
							t.Errorf("hardware digest = %q, run reference digest = %q", item.HardwareSHA256, item.ReferenceSHA256)
						}
						input := make([]byte, ChainStepBytes(kind)*steps)
						want := make([]uint32, dots)
						MakeChain(kind, steps, dist, ChainSeed(seed, kind, k, d, 0), input, want)
						checkObservedSample(t, item.Sample, want)
					})
				}
			}
		}
	}
	if len(captures) != 0 {
		t.Errorf("%d unexpected chain captures", len(captures))
	}
}

func checkObservedSample(t *testing.T, got []WordSample, tile []uint32) {
	t.Helper()
	if want := SampleWords(tile); !slices.Equal(got, want) {
		t.Errorf("hardware sample = %v, reference = %v", got, want)
	}
}
