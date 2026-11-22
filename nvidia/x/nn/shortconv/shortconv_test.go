package shortconv

import (
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func words(values ...float32) []uint16 {
	out := make([]uint16, len(values))
	for i, v := range values {
		out[i] = cuda.BF16bits(v)
	}
	return out
}

func TestForwardHistory(t *testing.T) {
	weight := words(1, 2, 4, 8, 16, 32)
	k, err := New(Config{Channels: 2, Taps: 3, Residual: true, Scale: 0.5}, weight)
	if err != nil {
		t.Fatal(err)
	}
	clear(weight)
	input := words(2, 3, 5, 7)
	for _, tt := range []struct {
		name          string
		initial, want []uint16
	}{
		{"nonempty history", words(1, 2, 3, 4), words(8.5, 89.5, 16, 155.5)},
		{"zero padding", nil, words(5, 49.5, 14.5, 139.5)},
	} {
		t.Run(tt.name, func(t *testing.T) {
			initial := slices.Clone(tt.initial)
			s, err := k.NewState(initial)
			if err != nil {
				t.Fatal(err)
			}
			chunked, err := k.NewState(initial)
			if err != nil {
				t.Fatal(err)
			}
			clear(initial)
			clear(s.History())
			before := s.History()
			if _, err := s.Forward(input[:1]); err == nil {
				t.Fatal("incomplete row accepted")
			}
			if out, err := s.Forward(nil); err != nil || len(out) != 0 {
				t.Fatalf("empty input = %v, %v", out, err)
			}
			if !slices.Equal(s.History(), before) {
				t.Fatal("input without complete rows changed history")
			}
			got, err := s.Forward(input)
			if err != nil || !slices.Equal(got, tt.want) {
				t.Fatalf("batch = %04x, %v, want %04x", got, err, tt.want)
			}
			for i := 0; i < len(input); i += 2 {
				row, err := chunked.Forward(input[i : i+2])
				if err != nil || !slices.Equal(row, got[i:i+2]) {
					t.Fatalf("row %d = %04x, %v, want %04x", i/2, row, err, got[i:i+2])
				}
			}
			for _, state := range []*State{s, chunked} {
				if !slices.Equal(state.History(), input) {
					t.Fatalf("history = %04x, want input %04x", state.History(), input)
				}
				restored, err := k.NewState(state.History())
				if err != nil {
					t.Fatal(err)
				}
				a, ea := state.Forward(words(1, 1))
				b, eb := restored.Forward(words(1, 1))
				if ea != nil || eb != nil || !slices.Equal(a, b) {
					t.Fatalf("restore gives %04x, %v; continuous gives %04x, %v", b, eb, a, ea)
				}
			}
		})
	}
}

func TestRounding(t *testing.T) {
	for _, tt := range []struct {
		name             string
		weights, history []uint16
		input            uint16
		scale            float32
		want             uint16
	}{
		{"ascending FP32 tap order", words(1<<24, 1, -(1 << 24), 0), words(1, 1, 1), 0x3f80, 1, 0},
		{"fused subnormal product", words(0x1p-23, 0x1p-24), words(0x1p-126), 0x0080, 0x1p126, 0x3480},
		{"BF16 tie rounds down to even", words(1), nil, 0x3f80, 1 + 1.0/256, 0x3f80},
		{"BF16 tie rounds up to even", words(1), nil, 0x3f80, 1 + 3.0/256, 0x3f82},
	} {
		t.Run(tt.name, func(t *testing.T) {
			k, err := New(Config{Channels: 1, Taps: len(tt.weights), Scale: tt.scale}, tt.weights)
			if err != nil {
				t.Fatal(err)
			}
			s, err := k.NewState(tt.history)
			if err != nil {
				t.Fatal(err)
			}
			got, err := s.Forward([]uint16{tt.input})
			if err != nil || !slices.Equal(got, []uint16{tt.want}) {
				t.Fatalf("Forward = %04x, %v, want %04x", got, err, tt.want)
			}
		})
	}
}

func TestInvalidShape(t *testing.T) {
	for _, cfg := range []Config{
		{Channels: 0, Taps: 1},
		{Channels: 1, Taps: 0},
		{Channels: 2, Taps: 1},
		{Channels: 1, Taps: 1, Scale: float32(math.Inf(1))},
	} {
		if _, err := New(cfg, words(1)); err == nil {
			t.Fatalf("accepted %v", cfg)
		}
	}
	k, err := New(Config{Channels: 1, Taps: 1, Scale: 1}, words(1))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := k.NewState(words(1)); err == nil {
		t.Fatal("accepted history for single tap")
	}
	if _, err := new(State).Forward(nil); err == nil {
		t.Fatal("accepted uninitialized state")
	}
	if _, err := new(Kernel).NewState(nil); err == nil {
		t.Fatal("accepted uninitialized kernel")
	}
}

func TestDeviceLayout(t *testing.T) {
	for _, tt := range []struct {
		channels, taps int
		want           DeviceShape
	}{
		{1, 1, DeviceShape{1, 128, 1, 0}},
		{129, 3, DeviceShape{2, 128, 387, 258}},
		{2304, 4, DeviceShape{18, 128, 9216, 6912}},
	} {
		got, err := DeviceLayout(tt.channels, tt.taps)
		if got != tt.want || err != nil {
			t.Fatalf("DeviceLayout(%d, %d) = %v, %v, want %v",
				tt.channels, tt.taps, got, err, tt.want)
		}
	}
	for _, tt := range [][2]int{{0, 4}, {128, 0}, {math.MaxInt, 2}} {
		if _, err := DeviceLayout(tt[0], tt[1]); err == nil {
			t.Fatalf("DeviceLayout%v accepted", tt)
		}
	}
	for _, word := range []string{DeviceEntry + "(", "__launch_bounds__(128)",
		"unsigned channels, unsigned taps, unsigned residual, float scale",
		"__fmaf_rn", "__fadd_rn", "__fmul_rn", "cvt.rn.bf16.f32"} {
		if !strings.Contains(DeviceSource, word) {
			t.Errorf("embedded source lacks %q", word)
		}
	}
}
