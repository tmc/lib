package cudasass_test

import (
	"bytes"
	"errors"
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudasass"
)

func TestReadTarget(t *testing.T) {
	tests := []struct {
		fixture string
		want    string
	}{
		// ptxas 13.5 writes the same e_flags (0x06006702) for both; only
		// the tkinfo option tells them apart.
		{"testdata/target-13.5-sm_103a.cubin.hex", "sm_103a"},
		{"testdata/target-13.5-sm_103f.cubin.hex", "sm_103f"},
		{"testdata/target-13.5-sm_121a.cubin.hex", "sm_121a"},
		{tkinfoFixture, "sm_121"},
		{"testdata/target-13.5-sm_120.cubin.hex", "sm_120"},
		// The images a CUDA 13.5 driver held after loading sm_120 and
		// sm_120f cubins on a compute capability 12.1 device: header
		// sm_121, -arch unchanged.
		{"testdata/target-13.5-sm_120-loaded-cc121.cubin.hex", "sm_120"},
		{"testdata/target-13.5-sm_120f-loaded-cc121.cubin.hex", "sm_120f"},
	}
	for _, tt := range tests {
		t.Run(tt.want, func(t *testing.T) {
			b := readHexFixture(t, tt.fixture)
			if b == nil {
				t.Fatalf("missing fixture %s", tt.fixture)
			}
			got, err := cudasass.ReadTarget(bytes.NewReader(b))
			if err != nil {
				t.Fatal(err)
			}
			if got.String() != tt.want {
				t.Errorf("ReadTarget = %s, want %s", got, tt.want)
			}
		})
	}
}

func TestReadTargetRefuses(t *testing.T) {
	b := readHexFixture(t, "testdata/target-13.5-sm_103a.cubin.hex")
	if b == nil {
		t.Fatal("missing fixture")
	}
	// The option names a different SM than the header.
	other := bytes.Replace(b, []byte("-arch sm_103a"), []byte("-arch sm_100a"), 1)
	if bytes.Equal(other, b) {
		t.Fatal("fixture has no -arch sm_103a option")
	}
	if _, err := cudasass.ReadTarget(bytes.NewReader(other)); err == nil {
		t.Error("header sm_103 with -arch sm_100a admitted")
	}
	// No -arch option at all.
	none := bytes.Replace(b, []byte("-arch sm_103a"), []byte("-xxxx sm_103a"), 1)
	if _, err := cudasass.ReadTarget(bytes.NewReader(none)); !errors.Is(err, cudasass.ErrNoTargetOption) {
		t.Errorf("no -arch option: err = %v, want ErrNoTargetOption", err)
	}
}

// eflagsSM is the offset of the SM byte in a cubin's e_flags.
const eflagsSM = 49

// TestReadTargetLoadedImage checks the header rewrite a driver makes at
// load against the image it held, and refuses every rewrite no driver
// makes: across major versions, to an earlier minor version, or of
// architecture-specific code.
func TestReadTargetLoadedImage(t *testing.T) {
	disk := readHexFixture(t, "testdata/target-13.5-sm_120.cubin.hex")
	loaded := readHexFixture(t, "testdata/target-13.5-sm_120-loaded-cc121.cubin.hex")
	if disk == nil || loaded == nil {
		t.Fatal("missing fixture")
	}
	if len(disk) != len(loaded) || disk[eflagsSM] != 120 || loaded[eflagsSM] != 121 {
		t.Fatalf("fixtures: SM bytes %d and %d, want 120 and 121", disk[eflagsSM], loaded[eflagsSM])
	}
	for i := range disk {
		if i != eflagsSM && disk[i] != loaded[i] {
			t.Fatalf("fixtures differ at byte %d, not only in the e_flags SM", i)
		}
	}
	tests := []struct {
		name string
		sm   byte   // header SM
		arch string // -arch option, replacing sm_120
		want string // "" for an error
	}{
		{"loaded", 121, "sm_120", "sm_120"},
		{"family", 121, "sm_120f", "sm_120f"},
		{"same", 120, "sm_120", "sm_120"},
		{"arch-specific", 121, "sm_120a", ""},
		{"earlier minor", 120, "sm_121", ""},
		{"other major", 121, "sm_110", ""},
		{"other major family", 121, "sm_100f", ""},
		{"two minors", 122, "sm_120", "sm_120"},
		{"next major", 130, "sm_120", ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := bytes.Clone(disk)
			b[eflagsSM] = tt.sm
			b = withArch(t, b, tt.arch)
			got, err := cudasass.ReadTarget(bytes.NewReader(b))
			switch {
			case tt.want == "" && err == nil:
				t.Errorf("header sm_%d with -arch %s admitted as %s", tt.sm, tt.arch, got)
			case tt.want != "" && err != nil:
				t.Errorf("header sm_%d with -arch %s: %v", tt.sm, tt.arch, err)
			case tt.want != "" && got.String() != tt.want:
				t.Errorf("header sm_%d with -arch %s: ReadTarget = %s, want %s", tt.sm, tt.arch, got, tt.want)
			}
		})
	}
}

// withArch returns b with its ptxas option "-arch sm_120 -m 64 " naming
// arch instead, at the same length.
func withArch(t *testing.T, b []byte, arch string) []byte {
	t.Helper()
	old := []byte("-arch sm_120 -m 64 ")
	repl := []byte(fmt.Sprintf("%-*s", len(old), "-arch "+arch+" -m 64"))
	if !bytes.Contains(b, old) || len(repl) != len(old) {
		t.Fatalf("cannot write -arch %s over %q", arch, old)
	}
	return bytes.Replace(b, old, repl, 1)
}

// TestReadTargetNotesAgree checks that every tkinfo note's -arch option
// must name the same target. The fixture has two notes, as the cuBLASLt
// 13.10 images do (a finalizer's and ptxas's); here both copies come
// from one ptxas note.
func TestReadTargetNotesAgree(t *testing.T) {
	b := readHexFixture(t, "testdata/tkinfo-mixed-13.0-13.1.cubin.hex")
	if b == nil {
		t.Fatal("missing fixture")
	}
	if bytes.Count(b, []byte("-arch sm_121")) < 2 {
		t.Fatal("fixture has fewer than two -arch sm_121 options")
	}
	if got, err := cudasass.ReadTarget(bytes.NewReader(b)); err != nil || got.String() != "sm_121" {
		t.Fatalf("ReadTarget = %v, %v; want sm_121", got, err)
	}
	i := bytes.LastIndex(b, []byte("-arch sm_121"))
	other := bytes.Clone(b)
	copy(other[i:], "-arch sm_120")
	if got, err := cudasass.ReadTarget(bytes.NewReader(other)); err == nil {
		t.Errorf("notes with -arch sm_121 and -arch sm_120 admitted as %s", got)
	}
}

// TestRunsOnMatchesLoad checks RunsOn against which nvcc 13.5 cubins a
// CUDA 13.5 driver (580.173.02) loaded with cuModuleLoadData on a
// compute capability 12.1 device (NVIDIA GB10), 2026-11-14.
func TestRunsOnMatchesLoad(t *testing.T) {
	loaded := map[string]bool{
		"sm_120": true, "sm_120f": true, "sm_121": true, "sm_121a": true,
		"sm_120a": false, "sm_110": false, "sm_100f": false,
	}
	for name, want := range loaded {
		tg, err := cudasass.ParseTarget(name)
		if err != nil {
			t.Fatal(err)
		}
		if got := tg.RunsOn(12, 1); got != want {
			t.Errorf("%s.RunsOn(12, 1) = %v; the driver loaded it: %v", name, got, want)
		}
	}
}

// TestReadTargetNvasm reads the "-arch SM75" spelling of the note CUDA
// 13's internal assembler writes, and nothing near it.
func TestReadTargetNvasm(t *testing.T) {
	b := readHexFixture(t, "testdata/tkinfo-nvasm-13.0-sm75.cubin.hex")
	if b == nil {
		t.Fatal("missing fixture")
	}
	got, err := cudasass.ReadTarget(bytes.NewReader(b))
	if err != nil || got.String() != "sm_75" {
		t.Fatalf("ReadTarget = %v, %v; want sm_75", got, err)
	}
	for _, arch := range []string{"SM7a", "SM  ", "Sm75", "SM75a"} {
		old := []byte("-arch SM75 -novliw ")
		repl := []byte(fmt.Sprintf("%-*s", len(old), "-arch "+arch+" -novliw"))
		if len(repl) != len(old) || !bytes.Contains(b, old) {
			t.Fatalf("cannot write -arch %s over %q", arch, old)
		}
		other := bytes.Replace(b, old, repl, 1)
		if got, err := cudasass.ReadTarget(bytes.NewReader(other)); err == nil {
			t.Errorf("-arch %q admitted as %s", arch, got)
		}
	}
}

func TestTargetRunsOn(t *testing.T) {
	tests := []struct {
		target       string
		major, minor int
		want         bool
	}{
		{"sm_103a", 10, 3, true},
		{"sm_103a", 10, 0, false},
		{"sm_103a", 10, 7, false},
		{"sm_100a", 10, 3, false},
		{"sm_121a", 10, 3, false},
		{"sm_121a", 12, 1, true},
		{"sm_100f", 10, 3, true},
		{"sm_100f", 10, 7, true},
		{"sm_103f", 10, 0, false},
		{"sm_120f", 12, 1, true},
		{"sm_100", 10, 3, true},
		{"sm_103", 10, 0, false},
		{"sm_89", 10, 3, false},
		{"sm_100", 12, 1, false},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%s/%d.%d", tt.target, tt.major, tt.minor), func(t *testing.T) {
			tg, err := cudasass.ParseTarget(tt.target)
			if err != nil {
				t.Fatal(err)
			}
			if got := tg.RunsOn(tt.major, tt.minor); got != tt.want {
				t.Errorf("RunsOn = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestParseTarget(t *testing.T) {
	for _, s := range []string{"", "sm_", "sm_a", "compute_103a", "sm_1", "sm_103x", "103a"} {
		if tg, err := cudasass.ParseTarget(s); err == nil {
			t.Errorf("ParseTarget(%q) = %v, want error", s, tg)
		}
	}
}

func ExampleTarget_RunsOn() {
	t, _ := cudasass.ParseTarget("sm_103a")
	fmt.Println(t.RunsOn(10, 3), t.RunsOn(10, 0), t.RunsOn(12, 1))
	// Output: true false false
}
