package cudaprecompiled

import (
	"encoding/binary"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

// fatbin returns a fatbin container with an empty cubin for each native
// target, such as "90a", and PTX for each portable one, such as "89". It
// writes only the header fields nvfatbinx.Inspect reads.
func fatbin(native []string, portable ...string) []byte {
	entry := func(kind uint16, arch string, payload string) []byte {
		sm, specific := strings.CutSuffix(arch, "a")
		n := 0
		for _, c := range sm {
			n = 10*n + int(c-'0')
		}
		h := make([]byte, 64)
		binary.LittleEndian.PutUint16(h[0:], kind)
		binary.LittleEndian.PutUint32(h[4:], 64)
		binary.LittleEndian.PutUint64(h[8:], uint64(len(payload)))
		binary.LittleEndian.PutUint32(h[28:], uint32(n))
		if specific {
			binary.LittleEndian.PutUint64(h[40:], 0x100000)
		}
		return append(h, payload...)
	}
	var body []byte
	for _, a := range native {
		body = append(body, entry(2, a, "\x7fELF....")...)
	}
	for _, a := range portable {
		body = append(body, entry(1, a, ".version")...)
	}
	h := make([]byte, 16)
	binary.LittleEndian.PutUint32(h[0:], 0xBA55ED50)
	binary.LittleEndian.PutUint16(h[4:], 1)
	binary.LittleEndian.PutUint16(h[6:], 16)
	binary.LittleEndian.PutUint64(h[8:], uint64(len(body)))
	return append(h, body...)
}

func TestUsable(t *testing.T) {
	sum, err := module(files("2")).config().Sum()
	if err != nil {
		t.Fatal(err)
	}
	all := []string{"89", "90a", "100a", "103a", "120a", "121a"}
	tests := []struct {
		name   string
		image  []byte
		sum    string
		exact  bool
		target string
		want   string // substring of the error, or "" for usable
		digest string // ImageSum, or "" for the image's own
	}{
		{"no image", nil, sum, false, "sm_89", "no image", ""},
		{"current", fatbin(all, "89"), sum, false, "sm_89", "", ""},
		{"stale", fatbin(all, "89"), "sha256:old", false, "sm_89", "stale", ""},
		{"stale exact", fatbin(all, "89"), "sha256:old", true, "sm_89", "stale", ""},
		{"inexact defers to driver", fatbin([]string{"80"}), sum, false, "sm_86", "", ""},
		{"exact sm_89", fatbin(all, "89"), sum, true, "sm_89", "", ""},
		{"exact sm_90a", fatbin(all, "89"), sum, true, "sm_90a", "", ""},
		{"exact sm_121a", fatbin(all, "89"), sum, true, "sm_121a", "", ""},
		{"exact older cubin", fatbin([]string{"80"}), sum, true, "sm_86", "no sm_86 machine code (have sm_80)", ""},
		{"exact plain for suffixed", fatbin([]string{"90"}), sum, true, "sm_90a", "no sm_90a machine code (have sm_90)", ""},
		{"exact suffixed for other", fatbin([]string{"100a"}), sum, true, "sm_103a", "no sm_103a machine code", ""},
		{"exact PTX only", fatbin(nil, "89"), sum, true, "sm_89", "(have none)", ""},
		{"exact not a fatbin", []byte("\x7fELF not a fatbin...."), sum, true, "sm_89", "bad magic", ""},
		{"other image", fatbin(all, "89"), sum, false, "sm_89", "built as sha256:", ImageSum(fatbin([]string{"89"}))},
		{"other image exact", fatbin(all, "89"), sum, true, "sm_89", "built as sha256:", ImageSum(fatbin([]string{"89"}))},
		{"no digest", fatbin(all, "89"), sum, false, "sm_89", "no image digest", "none"},
		{"truncated container", fatbin(all, "89")[:40], sum, true, "sm_89", "overruns", ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := module(files("2"))
			m.Image, m.Sum, m.Exact = tt.image, tt.sum, tt.exact
			switch tt.digest {
			case "":
				m.ImageSum = ImageSum(tt.image)
			case "none":
			default:
				m.ImageSum = tt.digest
			}
			err := m.usable(tt.target)
			if tt.want == "" {
				if err != nil {
					t.Fatalf("usable(%q) = %v, want nil", tt.target, err)
				}
				return
			}
			if !errors.Is(err, ErrUnusable) || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("usable(%q) = %v, want ErrUnusable with %q", tt.target, err, tt.want)
			}
		})
	}
}

func TestUsableMissingFiles(t *testing.T) {
	m := &Module{Image: fatbin([]string{"89"}), Sum: "sha256:x"}
	if err := m.usable("sm_89"); err == nil || errors.Is(err, ErrUnusable) {
		t.Fatalf("usable without sources = %v, want a non-ErrUnusable error", err)
	}
}

// TestUnusable checks which driver errors fall back to compiling. A driver
// older than the toolkit that built an image rejects it with one of the
// first six; the GPU plan exercises a real one.
func TestUnusable(t *testing.T) {
	tests := []struct {
		err  error
		want bool
	}{
		{driver.ErrNoBinaryForGpu, true},
		{driver.ErrInvalidImage, true},
		{driver.ErrUnsupportedPtxVersion, true},
		{driver.ErrInvalidPtx, true},
		{driver.ErrJitCompilerNotFound, true},
		{driver.ErrJitCompilationDisabled, true},
		{fmt.Errorf("load module: %w", driver.ErrInvalidImage), true},
		{driver.ErrOutOfMemory, false},
		{driver.ErrInvalidContext, false},
		{errors.New("other"), false},
	}
	for _, tt := range tests {
		if got := unusable(tt.err); got != tt.want {
			t.Errorf("unusable(%v) = %v, want %v", tt.err, got, tt.want)
		}
	}
}
