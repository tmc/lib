package cuptipcsampling

import (
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
)

const (
	mapsCUPTI134 = "ffff8000-ffff9000 r-xp 00000000 103:02 11 /usr/local/cuda-13.4/targets/sbsa-linux/lib/libcupti.so.2026.3.0\n"
	mapsPerf134  = "ffff7000-ffff8000 r-xp 00000000 103:02 12 /usr/local/cuda-13.4/targets/sbsa-linux/lib/libnvperf_host.so\n"
	mapsPerfSys  = "ffff6000-ffff7000 r-xp 00000000 103:02 13 /usr/lib/aarch64-linux-gnu/libnvperf_host.so\n"
	mapsOther    = "aaaa0000-aaaa1000 r--p 00000000 00:00 0 [heap]\nffff5000-ffff6000 r-xp 00000000 103:02 14 /usr/lib/aarch64-linux-gnu/libcuda.so.580.173.02\n"
)

func TestNVPerfState(t *testing.T) {
	differ := func(a, b string) (bool, error) { return a == b, nil }
	for _, tt := range []struct {
		name     string
		maps     string
		sameFile func(a, b string) (bool, error)
		mapped   string
		mismatch bool
	}{
		{"nothing loaded", mapsOther, differ, "", false},
		{"cupti alone", mapsOther + mapsCUPTI134, differ, "", false},
		{"sibling", mapsCUPTI134 + mapsPerf134, differ, "/usr/local/cuda-13.4/targets/sbsa-linux/lib/libnvperf_host.so", false},
		{"other toolkit", mapsPerfSys + mapsCUPTI134, differ, "/usr/lib/aarch64-linux-gnu/libnvperf_host.so", true},
		{"other path, same file", mapsPerfSys + mapsCUPTI134, func(string, string) (bool, error) { return true, nil }, "/usr/lib/aarch64-linux-gnu/libnvperf_host.so", false},
		{"no sibling installed", mapsPerfSys + mapsCUPTI134, func(string, string) (bool, error) { return false, os.ErrNotExist }, "/usr/lib/aarch64-linux-gnu/libnvperf_host.so", false},
		{"nvperf without cupti", mapsPerfSys, differ, "/usr/lib/aarch64-linux-gnu/libnvperf_host.so", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := readNVPerfState(tt.maps)
			if s.mapped != tt.mapped {
				t.Errorf("mapped = %q, want %q", s.mapped, tt.mapped)
			}
			err := s.check(tt.sameFile)
			if errors.Is(err, ErrNVPerfMismatch) != tt.mismatch || (err != nil) != tt.mismatch {
				t.Errorf("check = %v, want mismatch %v", err, tt.mismatch)
			}
		})
	}
}

func TestMappedFile(t *testing.T) {
	const maps = "1-2 r-xp 0 0:0 1 /a/libcupti_helper.so\n1-2 r-xp 0 0:0 1 /a/notlibcupti.so.13\n1-2 r-xp 0 0:0 2 /b/libcupti.so.13 (deleted)\n1-2 r-xp 0 0:0 3 /c/libcupti.so\n"
	if got, want := mappedFile(maps, "libcupti.so"), "/b/libcupti.so.13"; got != want {
		t.Errorf("mappedFile = %q, want %q", got, want)
	}
	if got := mappedFile(maps, "libnvperf_host.so"); got != "" {
		t.Errorf("mappedFile = %q, want none", got)
	}
}

func TestReasonInventoryRefusesEmpty(t *testing.T) {
	for _, reasons := range [][]cupti.PCSamplingStallReasonInfo{nil, {}} {
		got, err := reasonInventory(cupti.PCSamplingReasonInventory{CUPTIVersion: 130400, Reasons: reasons}, "/x/libcupti.so")
		if !errors.Is(err, ErrNoStallReasons) || len(got.Reasons) != 0 || got.CUPTIVersion != 0 {
			t.Errorf("reasonInventory(empty) = %+v, %v, want ErrNoStallReasons", got, err)
		}
		if err != nil && (!strings.Contains(err.Error(), "130400") || !strings.Contains(err.Error(), "/x/libcupti.so")) {
			t.Errorf("error %q does not name the CUPTI version and library", err)
		}
	}
	got, err := reasonInventory(cupti.PCSamplingReasonInventory{CUPTIVersion: 130500, Reasons: []cupti.PCSamplingStallReasonInfo{{Index: 3, Name: "a"}}}, "")
	if err != nil || got.CUPTIVersion != 130500 || len(got.Reasons) != 1 || got.Reasons[0] != (StallReason{3, "a"}) {
		t.Errorf("reasonInventory = %+v, %v", got, err)
	}
}
