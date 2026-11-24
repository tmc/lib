package checkpoint

import (
	"bytes"
	"testing"
)

func TestStateRoundTrip(t *testing.T) {
	cases := []struct {
		state State
		name  string
	}{
		{StateRunning, "running"},
		{StateLocked, "locked"},
		{StateCheckpointed, "checkpointed"},
		{StateFailed, "failed"},
		{StateCheckpointing, "checkpointing"},
		{StateRestoring, "restoring"},
	}
	for _, tc := range cases {
		if got := tc.state.String(); got != tc.name {
			t.Errorf("State(%d).String() = %q, want %q", tc.state, got, tc.name)
		}
		parsed, err := ParseState(tc.name)
		if err != nil {
			t.Fatalf("ParseState(%q): unexpected error: %v", tc.name, err)
		}
		if parsed != tc.state {
			t.Errorf("ParseState(%q) = %v, want %v", tc.name, parsed, tc.state)
		}
	}
	if got := State(99).String(); got != "state(99)" {
		t.Errorf("State(99).String() = %q, want %q", got, "state(99)")
	}
	if _, err := ParseState("bogus"); err == nil {
		t.Errorf("ParseState(%q): expected error, got nil", "bogus")
	}
}

func TestParseUUID(t *testing.T) {
	// External RFC 4122 / nvidia-smi -L canonical UUID test vectors.
	validCases := []struct {
		name  string
		input string
		want  UUID
		canon string
	}{
		{
			name:  "canonical_lowercase_with_prefix",
			input: "GPU-12345678-90ab-cdef-1234-567890abcdef",
			want:  UUID{0x12, 0x34, 0x56, 0x78, 0x90, 0xab, 0xcd, 0xef, 0x12, 0x34, 0x56, 0x78, 0x90, 0xab, 0xcd, 0xef},
			canon: "GPU-12345678-90ab-cdef-1234-567890abcdef",
		},
		{
			name:  "canonical_uppercase_with_prefix",
			input: "GPU-A1B2C3D4-E5F6-4789-ABCD-0123456789EF",
			want:  UUID{0xa1, 0xb2, 0xc3, 0xd4, 0xe5, 0xf6, 0x47, 0x89, 0xab, 0xcd, 0x01, 0x23, 0x45, 0x67, 0x89, 0xef},
			canon: "GPU-a1b2c3d4-e5f6-4789-abcd-0123456789ef",
		},
		{
			name:  "bare_rfc4122_lowercase",
			input: "f81d4fae-7dec-11d0-a765-00a0c91e6bf6",
			want:  UUID{0xf8, 0x1d, 0x4f, 0xae, 0x7d, 0xec, 0x11, 0xd0, 0xa7, 0x65, 0x00, 0xa0, 0xc9, 0x1e, 0x6b, 0xf6},
			canon: "GPU-f81d4fae-7dec-11d0-a765-00a0c91e6bf6",
		},
		{
			name:  "bare_rfc4122_mixed_case",
			input: "6ba7b810-9dad-11D1-80B4-00c04fd430c8",
			want:  UUID{0x6b, 0xa7, 0xb8, 0x10, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4, 0x00, 0xc0, 0x4f, 0xd4, 0x30, 0xc8},
			canon: "GPU-6ba7b810-9dad-11d1-80b4-00c04fd430c8",
		},
		{
			name:  "all_zeros",
			input: "GPU-00000000-0000-0000-0000-000000000000",
			want:  UUID{},
			canon: "GPU-00000000-0000-0000-0000-000000000000",
		},
		{
			name:  "all_ff",
			input: "GPU-ffffffff-ffff-ffff-ffff-ffffffffffff",
			want:  UUID{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff},
			canon: "GPU-ffffffff-ffff-ffff-ffff-ffffffffffff",
		},
		{
			name:  "h100_style_vector",
			input: "GPU-9b4a0c1e-3f2d-4a5b-8c6d-7e8f9a0b1c2d",
			want:  UUID{0x9b, 0x4a, 0x0c, 0x1e, 0x3f, 0x2d, 0x4a, 0x5b, 0x8c, 0x6d, 0x7e, 0x8f, 0x9a, 0x0b, 0x1c, 0x2d},
			canon: "GPU-9b4a0c1e-3f2d-4a5b-8c6d-7e8f9a0b1c2d",
		},
		{
			name:  "gb10_style_vector",
			input: "GPU-01020304-0506-0708-090a-0b0c0d0e0f10",
			want:  UUID{0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10},
			canon: "GPU-01020304-0506-0708-090a-0b0c0d0e0f10",
		},
	}

	invalidCases := []struct {
		name  string
		input string
	}{
		{"empty", ""},
		{"too_short", "GPU-12345678-90ab-cdef-1234-567890abcde"},
		{"too_long", "GPU-12345678-90ab-cdef-1234-567890abcdef0"},
		{"lowercase_prefix", "gpu-12345678-90ab-cdef-1234-567890abcdef"},
		{"mig_prefix", "MIG-12345678-90ab-cdef-1234-567890abcdef"},
		{"no_hyphens", "GPU-1234567890abcdef1234567890abcdef"},
		{"misplaced_first_hyphen", "GPU-1234567-890ab-cdef-1234-567890abcdef"},
		{"misplaced_second_hyphen", "GPU-12345678-90a-bcdef-1234-567890abcdef"},
		{"misplaced_third_hyphen", "GPU-12345678-90ab-cde-f1234-567890abcdef"},
		{"misplaced_fourth_hyphen", "GPU-12345678-90ab-cdef-123-4567890abcdef"},
		{"non_hex_char", "GPU-1234567g-90ab-cdef-1234-567890abcdef"},
		{"extra_hyphen_in_tail", "GPU-12345678-90ab-cdef-1234-567890-bcdef"},
		{"leading_space", " GPU-12345678-90ab-cdef-1234-567890abcdef"},
		{"trailing_space", "GPU-12345678-90ab-cdef-1234-567890abcdef "},
	}

	compared := 0
	for _, tc := range validCases {
		compared++
		t.Run("valid/"+tc.name, func(t *testing.T) {
			got, err := ParseUUID(tc.input)
			if err != nil {
				t.Fatalf("ParseUUID(%q): unexpected error: %v", tc.input, err)
			}
			if got != tc.want {
				t.Errorf("ParseUUID(%q) = %x, want %x", tc.input, got, tc.want)
			}
			if got.String() != tc.canon {
				t.Errorf("UUID.String() = %q, want %q", got.String(), tc.canon)
			}
			if got.IsZero() != (tc.want == UUID{}) {
				t.Errorf("UUID.IsZero() = %v, want %v", got.IsZero(), tc.want == UUID{})
			}
			text, err := got.MarshalText()
			if err != nil {
				t.Fatalf("MarshalText: %v", err)
			}
			if !bytes.Equal(text, []byte(tc.canon)) {
				t.Errorf("MarshalText() = %q, want %q", text, tc.canon)
			}
			var rt UUID
			if err := rt.UnmarshalText(text); err != nil {
				t.Fatalf("UnmarshalText(%q): %v", text, err)
			}
			if rt != tc.want {
				t.Errorf("UnmarshalText round-trip = %x, want %x", rt, tc.want)
			}
		})
	}
	for _, tc := range invalidCases {
		compared++
		t.Run("invalid/"+tc.name, func(t *testing.T) {
			if got, err := ParseUUID(tc.input); err == nil {
				t.Errorf("ParseUUID(%q) succeeded with %v, want error", tc.input, got)
			}
		})
	}
	if compared < 16 {
		t.Errorf("compared %d UUID cases, want at least 16", compared)
	}
}

func TestParseDeviceMaps(t *testing.T) {
	u1 := mustParseUUID(t, "GPU-11111111-1111-1111-1111-111111111111")
	u2 := mustParseUUID(t, "GPU-22222222-2222-2222-2222-222222222222")
	u3 := mustParseUUID(t, "GPU-33333333-3333-3333-3333-333333333333")
	u4 := mustParseUUID(t, "GPU-44444444-4444-4444-4444-444444444444")

	t.Run("empty", func(t *testing.T) {
		got, err := ParseDeviceMaps("")
		if err != nil {
			t.Fatalf("ParseDeviceMaps(\"\"): %v", err)
		}
		if got != nil {
			t.Errorf("ParseDeviceMaps(\"\") = %v, want nil", got)
		}
		if s := FormatDeviceMaps(got); s != "" {
			t.Errorf("FormatDeviceMaps(nil) = %q, want empty", s)
		}
	})

	t.Run("two_pairs_round_trip", func(t *testing.T) {
		in := u1.String() + "=" + u2.String() + "," + u3.String() + "=" + u4.String()
		got, err := ParseDeviceMaps(in)
		if err != nil {
			t.Fatalf("ParseDeviceMaps: %v", err)
		}
		if len(got) != 2 {
			t.Fatalf("len(got) = %d, want 2", len(got))
		}
		if got[0] != (DeviceMap{Old: u1, New: u2}) || got[1] != (DeviceMap{Old: u3, New: u4}) {
			t.Errorf("got = %+v", got)
		}
		if formatted := FormatDeviceMaps(got); formatted != in {
			t.Errorf("FormatDeviceMaps = %q, want %q", formatted, in)
		}
	})

	invalid := []struct {
		name  string
		input string
	}{
		{"missing_equals", u1.String()},
		{"extra_equals", u1.String() + "=" + u2.String() + "=" + u3.String()},
		{"zero_old", "GPU-00000000-0000-0000-0000-000000000000=" + u2.String()},
		{"zero_new", u1.String() + "=GPU-00000000-0000-0000-0000-000000000000"},
		{"duplicate_old", u1.String() + "=" + u2.String() + "," + u1.String() + "=" + u3.String()},
		{"duplicate_new", u1.String() + "=" + u2.String() + "," + u3.String() + "=" + u2.String()},
		{"bad_old_uuid", "bad=" + u2.String()},
		{"bad_new_uuid", u1.String() + "=bad"},
	}
	for _, tc := range invalid {
		t.Run("invalid/"+tc.name, func(t *testing.T) {
			if got, err := ParseDeviceMaps(tc.input); err == nil {
				t.Errorf("ParseDeviceMaps(%q) = %+v, want error", tc.input, got)
			}
		})
	}
}

func mustParseUUID(t *testing.T, s string) UUID {
	t.Helper()
	u, err := ParseUUID(s)
	if err != nil {
		t.Fatalf("ParseUUID(%q): %v", s, err)
	}
	return u
}
