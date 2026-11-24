package sass_test

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func cloneCubinWithSM(t *testing.T, abiVersion uint8, flags uint32) []byte {
	t.Helper()
	img := bytes.Clone(readRoundTripCubin(t))
	if len(img) < 52 {
		t.Fatalf("fixture cubin too short: %d", len(img))
	}
	img[elf.EI_ABIVERSION] = abiVersion
	binary.LittleEndian.PutUint32(img[48:52], flags)
	return img
}

func TestCheckPatchCubinArch(t *testing.T) {
	if err := cudasass.CheckPatchCubinArch(cudasass.SM121a); err != nil {
		t.Fatalf("CheckPatchCubinArch(SM121a) = %v, want nil", err)
	}
	if gaps := cudasass.PatchCubinArchGaps(cudasass.SM121a); len(gaps) != 0 {
		t.Errorf("PatchCubinArchGaps(SM121a) = %v, want empty", gaps)
	}

	for _, arch := range []cudasass.Arch{"sm_103", cudasass.SM103a, "sm_103a", "gb300"} {
		err := cudasass.CheckPatchCubinArch(arch)
		if !errors.Is(err, cuda.ErrHardwarePending) {
			t.Errorf("CheckPatchCubinArch(%q) = %v, want ErrHardwarePending", arch, err)
		}
		if err != nil && !strings.Contains(err.Error(), "SM103a") {
			t.Errorf("CheckPatchCubinArch(%q) error %q should document SM103a verification gap", arch, err.Error())
		}
		if gaps := cudasass.PatchCubinArchGaps(arch); len(gaps) < 4 {
			t.Errorf("PatchCubinArchGaps(%q) returned %d gaps, want >= 4", arch, len(gaps))
		}
	}

	if err := cudasass.CheckPatchCubinArch("sm_250"); !errors.Is(err, cuda.ErrUnsupported) {
		t.Errorf("CheckPatchCubinArch(sm_250) = %v, want ErrUnsupported", err)
	}
}

func TestPatchCubinEntryExit_ArchGate(t *testing.T) {
	t.Run("sm_121a_abi8_succeeds", func(t *testing.T) {
		img := cloneCubinWithSM(t, 8, 121<<8)
		arch, err := cudasass.CubinArch(img)
		if err != nil || arch != cudasass.SM121a {
			t.Fatalf("CubinArch = (%q, %v), want (%q, nil)", arch, err, cudasass.SM121a)
		}
		patched, err := cudasass.PatchCubinEntryExit(img, "intmix")
		if err != nil {
			t.Fatalf("PatchCubinEntryExit(sm_121a) unexpected err: %v", err)
		}
		if len(patched) <= len(img) {
			t.Errorf("patched cubin len %d <= original %d", len(patched), len(img))
		}
	})

	t.Run("sm_103a_abi8_fails_closed_pending", func(t *testing.T) {
		img := cloneCubinWithSM(t, 8, 103<<8)
		arch, err := cudasass.CubinArch(img)
		if err != nil || arch != cudasass.SM103a {
			t.Fatalf("CubinArch = (%q, %v), want (%q, nil)", arch, err, cudasass.SM103a)
		}
		_, err = cudasass.PatchCubinEntryExit(img, "intmix")
		if !errors.Is(err, cuda.ErrHardwarePending) {
			t.Fatalf("PatchCubinEntryExit(sm_103a) err = %v, want ErrHardwarePending", err)
		}
	})

	t.Run("sm_103_legacy_abi_fails_closed_pending", func(t *testing.T) {
		img := cloneCubinWithSM(t, 7, 103)
		_, err := cudasass.PatchCubinEntryExit(img, "intmix")
		if !errors.Is(err, cuda.ErrHardwarePending) {
			t.Fatalf("PatchCubinEntryExit(sm_103 legacy) err = %v, want ErrHardwarePending", err)
		}
	})

	t.Run("unknown_sm_fails_closed_unsupported", func(t *testing.T) {
		img := cloneCubinWithSM(t, 8, 250<<8)
		_, err := cudasass.PatchCubinEntryExit(img, "intmix")
		if !errors.Is(err, cuda.ErrUnsupported) {
			t.Fatalf("PatchCubinEntryExit(sm_250) err = %v, want ErrUnsupported", err)
		}
	})
}
