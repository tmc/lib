package cudapmreg

import (
	"errors"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func embeddedText(t *testing.T) []sass.Encoding {
	t.Helper()
	cubin, err := Cubin()
	if err != nil {
		t.Fatal(err)
	}
	_, text, err := Text(cubin)
	if err != nil {
		t.Fatal(err)
	}
	return text
}

func TestEmbeddedOrder(t *testing.T) {
	if err := CheckOrder(embeddedText(t)); err != nil {
		t.Fatal(err)
	}
}

// TestCheckOrderMutants checks that each misplacement CheckOrder exists to
// catch makes it fail.
func TestCheckOrderMutants(t *testing.T) {
	text := embeddedText(t)
	groups, err := sets(text)
	if err != nil {
		t.Fatal(err)
	}
	firstFFMA := slices.IndexFunc(text, func(e sass.Encoding) bool { return e.Lo&0xfff == opFFMA })
	bar := slices.IndexFunc(text, func(e sass.Encoding) bool { return e.Lo&0xfff == opBAR })
	tests := []struct {
		name   string
		mutate func(m []sass.Encoding)
	}{
		{"set 1 read hoisted above the loop", func(m []sass.Encoding) {
			i := groups[1][0]
			m[firstFFMA], m[i] = m[i], m[firstFFMA]
		}},
		{"set 2 read hoisted above the barrier", func(m []sass.Encoding) {
			i := groups[2][0]
			m[bar], m[i] = m[i], m[bar]
		}},
		{"set 0 reads one counter twice", func(m []sass.Encoding) {
			for _, i := range groups[0] {
				if selector(m[i]) == PM(1) {
					m[i] = withSelector(m[i], PM(0))
				}
			}
		}},
		{"set 2 clock read removed", func(m []sass.Encoding) {
			for _, i := range groups[2] {
				if selector(m[i]) == SelectorClockLo {
					m[i] = withSelector(m[i], 0x00) // SR_LANEID
				}
			}
		}},
		{"no barrier", func(m []sass.Encoding) {
			m[bar] = sass.Encoding{Lo: 0x7918} // NOP
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := slices.Clone(text)
			tt.mutate(m)
			if err := CheckOrder(m); !errors.Is(err, ErrOrder) {
				t.Fatalf("CheckOrder = %v, want ErrOrder", err)
			}
		})
	}
}

func TestRetargetSnapshot(t *testing.T) {
	cubin, err := Cubin()
	if err != nil {
		t.Fatal(err)
	}
	toSnap := func(old uint8) (uint8, bool) { return old + 0x10, old >= PM(0) && old <= PM(7) }
	p, err := Retarget(cubin, []int{0, 1, 2}, toSnap)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Loadable(); err != nil {
		t.Fatalf("retargeted image not loadable: %v", err)
	}
	if len(p.Patches) != Sets*8 {
		t.Fatalf("patched %d reads, want %d", len(p.Patches), Sets*8)
	}
	_, text, err := Text(p.Bytes)
	if err != nil {
		t.Fatal(err)
	}
	if err := CheckOrder(text); err != nil {
		t.Fatal(err)
	}
	groups, _ := sets(text)
	for s, g := range groups {
		var got []uint8
		for _, i := range g {
			got = append(got, selector(text[i]))
		}
		slices.Sort(got)
		want := []uint8{SelectorClockLo}
		for i := range 8 {
			want = append(want, SnapPM(i))
		}
		if !slices.Equal(got, want) {
			t.Errorf("set %d selectors % x, want % x", s, got, want)
		}
	}
	// Only the selector byte changes.
	for _, a := range p.Patches {
		if a.Before.Lo != a.After.Lo || a.Before.Hi&^(0xff<<8) != a.After.Hi&^(0xff<<8) {
			t.Errorf("patch at %#x changed more than the selector: %v -> %v", a.Address, a.Before, a.After)
		}
	}
}

func TestRetargetOneSet(t *testing.T) {
	cubin, err := Cubin()
	if err != nil {
		t.Fatal(err)
	}
	p, err := Retarget(cubin, []int{1}, func(old uint8) (uint8, bool) { return SelectorClockLo, old == PM(0) })
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Patches) != 1 {
		t.Fatalf("patched %d reads, want 1", len(p.Patches))
	}
	if _, err := Retarget(cubin, []int{3}, nil); err == nil {
		t.Fatal("Retarget accepted set 3")
	}
	if _, err := Retarget(cubin, []int{0}, func(uint8) (uint8, bool) { return 0, false }); !errors.Is(err, sass.ErrNothingPatched) {
		t.Fatalf("empty retarget: %v, want ErrNothingPatched", err)
	}
}

func TestDecode(t *testing.T) {
	tests := []struct {
		name    string
		n       int
		wantErr bool
	}{
		{"one thread", Sets * Values, false},
		{"two threads", 2 * Sets * Values, false},
		{"short", Sets*Values - 1, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			buf := make([]uint64, tt.n)
			for i := range buf {
				buf[i] = uint64(i)
			}
			r, err := Decode(buf)
			if (err != nil) != tt.wantErr {
				t.Fatalf("err = %v", err)
			}
			if err != nil {
				return
			}
			last := r[len(r)-1]
			if got, want := last[2].Clock, uint64(tt.n-1); got != want {
				t.Errorf("last clock = %d, want %d", got, want)
			}
			if got, want := last[1].PM[3], uint64(tt.n-Sets*Values+Values+3); got != want {
				t.Errorf("set 1 PM3 = %d, want %d", got, want)
			}
		})
	}
}

func TestAdmitArch(t *testing.T) {
	if err := AdmitArch(sass.SM121a); err != nil {
		t.Errorf("AdmitArch(SM121a) = %v, want nil", err)
	}
	for _, arch := range []sass.Arch{"", sass.Arch("sm_90a"), sass.Arch("sm_100a")} {
		if err := AdmitArch(arch); !errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("AdmitArch(%q) = %v, want cuda.ErrUnsupported", arch, err)
		}
		if _, err := CubinFor(arch); !errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("CubinFor(%q) = %v, want cuda.ErrUnsupported", arch, err)
		}
	}
}
