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
