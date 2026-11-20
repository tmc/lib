package sass

import (
	"errors"
	"testing"
)

// FuzzSASSDecodeControlIsTotalOverEncodingDomain checks DecodeControl and
// EncodeControl on every encoding and architecture spelling: a decode is
// reported exactly for a captured sm_121a encoding, a refused decode returns a
// typed error and zero ControlCode, a reported one is Valid and re-encodes to
// the encoding with ignored bit 125 cleared, and an encode touches only bits
// 105-125.
func FuzzSASSDecodeControlIsTotalOverEncodingDomain(f *testing.F) {
	f.Add(uint64(0x0000df00ff017b82), uint64(0x000fe20000000800), string(SM121a), uint8(0), false, uint8(0), uint8(0), uint8(0), uint8(0), uint8(0))
	f.Add(uint64(0x0000000607007c35), uint64(0x041fe2000f8e0000), string(SM121a), uint8(15), true, uint8(7), uint8(0), uint8(0x3f), uint8(0x7), uint8(0))
	f.Add(uint64(0x000000000000094d), uint64(0x000fea0003800000), string(SM121a), uint8(15), true, uint8(7), uint8(0), uint8(0x3f), uint8(0), uint8(0x5))
	f.Add(uint64(0), uint64(0), string(SM121a), uint8(1), true, uint8(2), uint8(3), uint8(4), uint8(5), uint8(0))
	f.Add(uint64(1), uint64(^uint64(0)), "sm_90", uint8(16), false, uint8(8), uint8(8), uint8(0x40), uint8(0x8), uint8(0x8))
	f.Fuzz(func(t *testing.T, lo, hi uint64, arch string, stall uint8, yield bool, wr, rd, wait, reuse, batch uint8) {
		e := Encoding{Lo: lo, Hi: hi}
		a := Arch(arch)
		c, decodeErr := DecodeControl(e, a)
		if want := a == SM121a && e.Present(); (decodeErr == nil) != want {
			t.Fatalf("DecodeControl(%v, %q) error = %v, want success %v", e, a, decodeErr, want)
		}
		if decodeErr != nil {
			var refusal *ControlDecodeError
			if !errors.As(decodeErr, &refusal) || refusal.Arch != a || refusal.MissingEncoding != (a == SM121a) {
				t.Fatalf("DecodeControl(%v, %q) error = %v, want typed refusal", e, a, decodeErr)
			}
			if c != (ControlCode{}) {
				t.Fatalf("DecodeControl(%v, %q) refused but returned %v", e, a, c)
			}
		} else {
			if err := c.Valid(); err != nil {
				t.Fatalf("DecodeControl(%v) = %v: %v", e, c, err)
			}
			wantBack := Encoding{Lo: e.Lo, Hi: e.Hi &^ (1 << ignoredBit125Shift)}
			gotBack, err := EncodeControl(e, c, a)
			if err != nil || gotBack != wantBack {
				t.Fatalf("EncodeControl(%v, DecodeControl) = %v, %v; want %v", e, gotBack, err, wantBack)
			}
		}

		want := ControlCode{
			Stall:        stall,
			Yield:        yield,
			WriteBarrier: wr,
			ReadBarrier:  rd,
			WaitMask:     wait,
			Reuse:        reuse,
			Batch:        batch,
		}
		got, err := EncodeControl(e, want, a)
		hasReuse := sm121aHasReuse(e)
		classInvalid := (want.Reuse != 0 && !hasReuse) || (want.Batch != 0 && want.Yield && hasReuse)
		switch {
		case a != SM121a || want.Valid() != nil || classInvalid:
			if err == nil || got != (Encoding{}) {
				t.Fatalf("EncodeControl(%v, %v, %q) = %v, %v; want absence and an error", e, want, a, got, err)
			}
		case err != nil:
			t.Fatalf("EncodeControl(%v, %v) = %v", e, want, err)
		default:
			// EncodeControl writes bits 105-124 and clears bit 125; bits 0-104
			// and 126-127 are preserved.
			const controlMask = (uint64(1)<<(ignoredBit125Shift+1) - 1) &^ (uint64(1)<<ctrlShift - 1)
			if got.Lo != e.Lo || got.Hi&^controlMask != e.Hi&^controlMask {
				t.Fatalf("EncodeControl(%v, %v) = %v: changed bits outside bits 105-125", e, want, got)
			}
			if got.Hi&(1<<ignoredBit125Shift) != 0 {
				t.Fatalf("EncodeControl(%v, %v) = %v: left bit 125 set", e, want, got)
			}
			back, err := DecodeControl(got, a)
			if !got.Present() {
				if err == nil {
					t.Fatalf("DecodeControl of the zero encoding reported %v", back)
				}
				return
			}
			if err != nil || back != want {
				t.Fatalf("DecodeControl(EncodeControl(%v, %v)) = %v, %v", e, want, back, err)
			}
		}
	})
}

// TestDecodeControlExhaustiveControlField decodes every value of the 20
// control bits 105-124 on both reuse-capable and non-reuse opcodes, checking
// that decode is a bijection onto the valid field tuples and that each value
// re-encodes to itself while preserving bits 126-127 and clearing bit 125.
func TestDecodeControlExhaustiveControlField(t *testing.T) {
	const (
		observedBits = reuseShift + reuseWidth - ctrlShift // 20 bits: 105-124
		tupleBits    = stallWidth + 1 + 2*barWidth + waitWidth + reuseWidth
		otherHi      = uint64(0x123456789ab) & (1<<ctrlShift - 1)
		failureLimit = 10
	)
	if observedBits != tupleBits {
		t.Fatalf("%d observed control bits hold %d bits of fields", observedBits, tupleBits)
	}
	for _, tc := range []struct {
		name string
		lo   uint64
	}{
		{"reuse_capable", 0x0000000607007c35}, // IADD
		{"non_reuse", 0x0000000502007986},     // STG
	} {
		t.Run(tc.name, func(t *testing.T) {
			counts := make([]uint8, 1<<tupleBits)
			failures := 0
			for v := uint64(0); v < 1<<observedBits; v++ {
				top2 := v & 0x3 // bits 126-127 above bit 125
				e := Encoding{Lo: tc.lo, Hi: top2<<(ignoredBit125Shift+1) | v<<ctrlShift | otherHi}
				c, err := DecodeControl(e, SM121a)
				if err != nil {
					t.Fatalf("DecodeControl(%v) refused a present encoding: %v", e, err)
				}
				if c.IgnoredBit125 {
					t.Fatalf("DecodeControl(%v) reported IgnoredBit125 on clear bit 125", e)
				}
				if err := c.Valid(); err != nil {
					t.Fatalf("DecodeControl(%v) = %v: %v", e, c, err)
				}
				if got, err := EncodeControl(e, c, SM121a); (err != nil || got != e) && failures < failureLimit {
					failures++
					t.Errorf("EncodeControl(%v, %v) = %v, %v; want the encoding back", e, c, got, err)
				}
				key := uint64(c.Stall)
				key = key<<1 | b2u(c.Yield)
				key = key<<barWidth | uint64(c.WriteBarrier)
				key = key<<barWidth | uint64(c.ReadBarrier)
				key = key<<waitWidth | uint64(c.WaitMask)
				key = key<<reuseWidth | uint64(c.Reuse|c.Batch)
				counts[key]++
			}
			for key, n := range counts {
				if n != 1 && failures < failureLimit {
					failures++
					t.Errorf("field tuple %#x decoded from %d values, want 1", key, n)
				}
			}
		})
	}
}

func b2u(b bool) uint64 {
	if b {
		return 1
	}
	return 0
}

// TestDecodeControlRefusesUnsupportedArch checks that an architecture other
// than sm_121a gets absence from both directions: no control code and no
// encoding, rather than a field read or written at sm_121a offsets.
func TestDecodeControlRefusesUnsupportedArch(t *testing.T) {
	e := Encoding{Lo: 0x0000df00ff017b82, Hi: 0x000fe20000000800}
	for _, a := range []Arch{"", "sm_90", "sm_121", "sm_120a", "SM_121A", "sm_121a ", "sm_121a\x00"} {
		if c, err := DecodeControl(e, a); err == nil || c != (ControlCode{}) {
			t.Errorf("DecodeControl(%q) = %v, %v; want absence", a, c, err)
		}
		if got, err := EncodeControl(e, ControlCode{}, a); err == nil || got != (Encoding{}) {
			t.Errorf("EncodeControl(%q) = %v, %v; want absence and an error", a, got, err)
		}
	}
	if c, err := DecodeControl(Encoding{}, SM121a); err == nil || c != (ControlCode{}) {
		t.Errorf("DecodeControl(no encoding) = %v, %v; want absence", c, err)
	}
}
