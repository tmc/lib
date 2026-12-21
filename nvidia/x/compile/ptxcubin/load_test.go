package ptxcubin

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestLoadAudited(t *testing.T) {
	ensureSM120ISATable(t)
	data := readHexFixture(t, "../../host/elf/testdata/cuobjdump/reqntid_sm121a.cubin.hex")
	digest := fmt.Sprintf("%x", sha256.Sum256(data))
	for _, tc := range []struct {
		name, pin string
		checks    []string
		wantLoad  bool
	}{
		{"pinned", digest, nil, true},
		{"unpinned", "", nil, true},
		{"stale", strings.Repeat("0", 64), nil, false},
		{"blank", " ", nil, false},
		{"subset", digest, []string{"target"}, false},
		{"unsupported", digest, []string{"metal"}, false},
		{"no table", digest, nil, false},
		{"bad ABI", digest, nil, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.name == "no table" {
				t.Setenv("CUDA_SASS_ISA_DIR", "off")
			}
			image := bytes.Clone(data)
			req := FinalCUBINRequest{
				ExpectedSHA256: tc.pin, RequestedTarget: "sm_121a", Checks: tc.checks,
				Entries: []EntryLaunchSpec{{Symbol: "fixed", Grid: [3]uint32{4, 1, 1}, Block: [3]uint32{128, 2, 1}, ParamSizes: []uint32{8, 4}, RequireReqNTID: true, Origin: OriginNVRTC}},
			}
			if tc.name == "bad ABI" {
				req.Entries[0].ParamSizes[1] = 8
			}
			driverErr := errors.New("driver load failed")
			calls := 0
			m, r, err := loadAudited(image, req, func(got []byte) (*cuda.Module, error) {
				calls++
				image[0]++ // The loader must own the audited snapshot.
				if !bytes.Equal(got, data) {
					t.Fatal("driver received different bytes")
				}
				return nil, driverErr
			})
			if err == nil || m != nil || r == nil || r.OK != tc.wantLoad || (calls == 1) != tc.wantLoad || errors.Is(err, driverErr) != tc.wantLoad {
				t.Fatalf("calls=%d receipt=%+v error=%v", calls, r, err)
			}
			if r.DigestVerified != (tc.pin == digest) {
				t.Fatalf("digest verified=%v", r.DigestVerified)
			}
			if tc.name == "no table" && r.UnavailableCount == 0 {
				t.Fatal("missing unavailable coverage")
			}
		})
	}
}

func TestLoadAuditedRejectsWrongDigestBeforeDriver(t *testing.T) {
	_, r, err := LoadAudited(nil, []byte("stale"), FinalCUBINRequest{ExpectedSHA256: strings.Repeat("0", 64)})
	if err == nil || !strings.Contains(err.Error(), "sha256 mismatch") || r.OK || r.DigestVerified || r.CheckedCount != 0 {
		t.Fatalf("receipt=%+v err=%v", r, err)
	}
}
