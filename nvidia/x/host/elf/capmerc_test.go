package elf

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"slices"
	"strings"
	"testing"
)

func TestDetectCapmercFixtures(t *testing.T) {
	req121 := readHexCubin(t, "testdata/cuobjdump/reqntid_sm121a.cubin.hex")
	secs, err := DetectCapmerc(bytes.NewReader(req121))
	if err != nil {
		t.Fatalf("DetectCapmerc(reqntid_sm121a): %v", err)
	}
	if len(secs) != 1 || secs[0].Name != ".nv.capmerc.text.fixed" || secs[0].Kernel != "fixed" {
		t.Fatalf("DetectCapmerc(reqntid_sm121a) = %+v, want single .nv.capmerc.text.fixed", secs)
	}

	kern121 := readHexCubin(t, "testdata/cuobjdump/kernels_sm121a.cubin.hex")
	secs, err = DetectCapmerc(bytes.NewReader(kern121))
	if err != nil {
		t.Fatalf("DetectCapmerc(kernels_sm121a): %v", err)
	}
	var gotKernels []string
	for _, s := range secs {
		gotKernels = append(gotKernels, s.Kernel)
	}
	wantKernels := []string{"bigparam", "capped", "shared_k", "bounded"}
	if !slices.Equal(gotKernels, wantKernels) {
		t.Fatalf("DetectCapmerc(kernels_sm121a) kernels = %v, want %v", gotKernels, wantKernels)
	}

	req90 := readHexCubin(t, "testdata/cuobjdump/reqntid_sm90a.cubin.hex")
	secs, err = DetectCapmerc(bytes.NewReader(req90))
	if err != nil {
		t.Fatalf("DetectCapmerc(reqntid_sm90a): %v", err)
	}
	if len(secs) != 0 {
		t.Fatalf("DetectCapmerc(reqntid_sm90a) = %+v, want none", secs)
	}
}

func TestRejectCapmerc(t *testing.T) {
	kern121 := readHexCubin(t, "testdata/cuobjdump/kernels_sm121a.cubin.hex")

	err := RejectCapmerc(bytes.NewReader(kern121))
	if !errors.Is(err, ErrStaleCapmerc) {
		t.Fatalf("RejectCapmerc: err = %v, want ErrStaleCapmerc", err)
	}
	var ce *CapmercError
	if !errors.As(err, &ce) || len(ce.Sections) != 4 {
		t.Fatalf("RejectCapmerc: CapmercError = %+v, want 4 sections", ce)
	}

	if err := RejectCapmerc(bytes.NewReader(kern121), "nonexistent"); err != nil {
		t.Fatalf("RejectCapmerc(nonexistent) = %v, want nil", err)
	}

	err = RejectCapmerc(bytes.NewReader(kern121), "capped")
	if !errors.Is(err, ErrStaleCapmerc) {
		t.Fatalf("RejectCapmerc(capped): err = %v, want ErrStaleCapmerc", err)
	}
	if !errors.As(err, &ce) || len(ce.Sections) != 1 || ce.Sections[0].Kernel != "capped" {
		t.Fatalf("RejectCapmerc(capped): CapmercError = %+v, want single capped section", ce)
	}
}

func TestStripCapmerc(t *testing.T) {
	kern121 := readHexCubin(t, "testdata/cuobjdump/kernels_sm121a.cubin.hex")
	orig := bytes.Clone(kern121)

	// Selective strip of one kernel.
	partial, stripped, err := StripCapmerc(kern121, "capped")
	if err != nil {
		t.Fatalf("StripCapmerc(capped): %v", err)
	}
	if !bytes.Equal(kern121, orig) {
		t.Fatal("StripCapmerc mutated input slice")
	}
	if len(stripped) != 1 || stripped[0].Kernel != "capped" {
		t.Fatalf("stripped = %+v, want [capped]", stripped)
	}
	rem, err := DetectCapmerc(bytes.NewReader(partial))
	if err != nil {
		t.Fatalf("DetectCapmerc(partial): %v", err)
	}
	if len(rem) != 3 {
		t.Fatalf("remaining capmerc sections = %d, want 3", len(rem))
	}
	// Verify zeroed bytes at stripped section offset.
	s0 := stripped[0]
	for i, b := range partial[s0.Offset : s0.Offset+s0.Size] {
		if b != 0 {
			t.Fatalf("stripped section byte %d = %#x, want 0", i, b)
		}
	}

	// Strip all remaining capmerc sections.
	clean, strippedAll, err := StripCapmerc(partial)
	if err != nil {
		t.Fatalf("StripCapmerc(all): %v", err)
	}
	if len(strippedAll) != 3 {
		t.Fatalf("strippedAll = %d, want 3", len(strippedAll))
	}
	if rem, err := DetectCapmerc(bytes.NewReader(clean)); err != nil || len(rem) != 0 {
		t.Fatalf("DetectCapmerc(clean) = %+v, %v; want none", rem, err)
	}

	// Idempotent on already-stripped cubin.
	clean2, stripped2, err := StripCapmerc(clean)
	if err != nil || len(stripped2) != 0 || !bytes.Equal(clean2, clean) {
		t.Fatalf("idempotent StripCapmerc: len=%d err=%v", len(stripped2), err)
	}

	// Verify ELF and kernel metadata remain intact.
	origArch, err := Arch(bytes.NewReader(orig))
	if err != nil {
		t.Fatal(err)
	}
	cleanArch, err := Arch(bytes.NewReader(clean))
	if err != nil || cleanArch != origArch {
		t.Fatalf("Arch(clean) = %d, %v; want %d", cleanArch, err, origArch)
	}
	fOrig, err := OpenCubin(bytes.NewReader(orig))
	if err != nil {
		t.Fatal(err)
	}
	defer fOrig.Close()
	fClean, err := OpenCubin(bytes.NewReader(clean))
	if err != nil {
		t.Fatal(err)
	}
	defer fClean.Close()
	kOrig, err := Kernels(fOrig)
	if err != nil {
		t.Fatal(err)
	}
	kClean, err := Kernels(fClean)
	if err != nil {
		t.Fatal(err)
	}
	if len(kClean) != len(kOrig) {
		t.Fatalf("Kernels(clean) len = %d, want %d", len(kClean), len(kOrig))
	}
	for i := range kOrig {
		if kClean[i].Name != kOrig[i].Name || kClean[i].Registers != kOrig[i].Registers {
			t.Errorf("kernel %d mismatch: got %+v, want %+v", i, kClean[i], kOrig[i])
		}
	}
}

func TestHandleCapmerc(t *testing.T) {
	req121 := readHexCubin(t, "testdata/cuobjdump/reqntid_sm121a.cubin.hex")

	if _, secs, err := HandleCapmerc(req121, CapmercReject); !errors.Is(err, ErrStaleCapmerc) || len(secs) != 1 {
		t.Fatalf("HandleCapmerc(Reject) = %+v, %v; want ErrStaleCapmerc", secs, err)
	}

	kept, secs, err := HandleCapmerc(req121, CapmercKeep)
	if err != nil || len(secs) != 1 || !bytes.Equal(kept, req121) {
		t.Fatalf("HandleCapmerc(Keep) = %+v, %v", secs, err)
	}

	stripped, secs, err := HandleCapmerc(req121, CapmercStrip)
	if err != nil || len(secs) != 1 {
		t.Fatalf("HandleCapmerc(Strip) = %+v, %v", secs, err)
	}
	if rem, err := DetectCapmerc(bytes.NewReader(stripped)); err != nil || len(rem) != 0 {
		t.Fatalf("DetectCapmerc after Strip = %+v, %v; want none", rem, err)
	}

	if _, _, err := HandleCapmerc(req121, CapmercMode(99)); err == nil {
		t.Fatal("HandleCapmerc(invalid mode) succeeded, want error")
	}
}

func TestCapmercErrors(t *testing.T) {
	if _, err := DetectCapmerc(nil); err == nil {
		t.Error("DetectCapmerc(nil) = nil, want error")
	}
	if _, _, err := StripCapmerc(nil); err == nil {
		t.Error("StripCapmerc(nil) = nil, want error")
	}
	if _, _, err := StripCapmerc([]byte("not-an-elf")); err == nil {
		t.Error("StripCapmerc(not-an-elf) = nil, want error")
	}

	// Empty CapmercError formats cleanly.
	var empty CapmercError
	if !errors.Is(&empty, ErrStaleCapmerc) || empty.Error() != ErrStaleCapmerc.Error() {
		t.Errorf("empty CapmercError = %q", empty.Error())
	}

	// Valid empty ELF32 header has no capmerc sections, returns clone.
	elf32 := make([]byte, 52)
	copy(elf32[:4], elf.ELFMAG)
	elf32[elf.EI_CLASS] = byte(elf.ELFCLASS32)
	elf32[elf.EI_DATA] = byte(elf.ELFDATA2LSB)
	elf32[elf.EI_VERSION] = byte(elf.EV_CURRENT)
	binary.LittleEndian.PutUint16(elf32[18:], uint16(elf.EM_CUDA))
	binary.LittleEndian.PutUint32(elf32[20:], uint32(elf.EV_CURRENT))
	binary.LittleEndian.PutUint16(elf32[40:], 52)
	if _, _, err := StripCapmerc(elf32); err != nil {
		t.Errorf("StripCapmerc(empty elf32) = %v, want nil", err)
	}
}

func TestCubinToolkitVersionAndDriverGuard(t *testing.T) {
	kern121 := readHexCubin(t, "testdata/cuobjdump/kernels_sm121a.cubin.hex")

	maj, min, ok := CubinToolkitVersion(bytes.NewReader(kern121))
	if !ok || maj < 12 {
		t.Fatalf("CubinToolkitVersion(kernels_sm121a) = (%d, %d, %v), want >= 12.x", maj, min, ok)
	}

	// Clone fixture and patch its .note.nv.tkinfo release string to 13.0 vs 13.5
	// to test both sides of the 13.5 boundary deterministically.
	withRelease := func(base []byte, ver string) []byte {
		out := bytes.Clone(base)
		idx := bytes.Index(out, []byte("release "))
		if idx < 0 {
			t.Fatal("fixture missing .note.nv.tkinfo release string")
		}
		copy(out[idx+len("release "):idx+len("release ")+len(ver)], ver)
		return out
	}
	cubin130 := withRelease(kern121, "13.0")
	cubin135 := withRelease(kern121, "13.5")

	if gotMaj, gotMin, ok := CubinToolkitVersion(bytes.NewReader(cubin130)); !ok || gotMaj != 13 || gotMin != 0 {
		t.Fatalf("CubinToolkitVersion(13.0) = (%d, %d, %v), want (13, 0, true)", gotMaj, gotMin, ok)
	}
	if gotMaj, gotMin, ok := CubinToolkitVersion(bytes.NewReader(cubin135)); !ok || gotMaj != 13 || gotMin != 5 {
		t.Fatalf("CubinToolkitVersion(13.5) = (%d, %d, %v), want (13, 5, true)", gotMaj, gotMin, ok)
	}

	cases := []struct {
		name      string
		cubin     []byte
		driverVer int
		wantErr   error
	}{
		{"13.0_on_13000_allowed", cubin130, 13000, nil},
		{"13.0_on_13050_refused", cubin130, 13050, ErrCapmercStripUnsupported},
		{"13.0_on_13060_refused", cubin130, 13060, ErrCapmercStripUnsupported},
		{"13.5_on_13050_allowed", cubin135, 13050, nil},
		{"13.0_on_unknown_driver_allowed", cubin130, 0, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			stripped, secs, err := StripCapmercForDriver(tc.cubin, tc.driverVer, "capped")
			if tc.wantErr != nil {
				if !errors.Is(err, tc.wantErr) {
					t.Fatalf("StripCapmercForDriver err = %v, want %v", err, tc.wantErr)
				}
				if !strings.Contains(err.Error(), "13.5") || !strings.Contains(err.Error(), "rebuild") {
					t.Errorf("error message should direct caller to rebuild with 13.5: %v", err)
				}
				if stripped != nil || secs != nil {
					t.Errorf("expected nil outputs on refusal, got len=%d secs=%d", len(stripped), len(secs))
				}
				return
			}
			if err != nil {
				t.Fatalf("StripCapmercForDriver unexpected err: %v", err)
			}
			if len(secs) != 1 || secs[0].Kernel != "capped" {
				t.Fatalf("stripped = %+v, want [capped]", secs)
			}
		})
	}

	// Verify active driver hook gates plain StripCapmerc as well.
	SetDriverVersionFunc(func() int { return 13050 })
	defer SetDriverVersionFunc(nil)
	if _, _, err := StripCapmerc(cubin130, "capped"); !errors.Is(err, ErrCapmercStripUnsupported) {
		t.Fatalf("StripCapmerc with active driver 13050: err = %v, want ErrCapmercStripUnsupported", err)
	}
	if _, _, err := StripCapmerc(cubin135, "capped"); err != nil {
		t.Fatalf("StripCapmerc(13.5) with active driver 13050: unexpected err = %v", err)
	}
}
