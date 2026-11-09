package nvjitlink

import "testing"

func TestCompilePTXRejectsInvalidInput(t *testing.T) {
	for _, tc := range []struct {
		name string
		ptx  []byte
		arch string
		opts []string
	}{
		{"empty", nil, "sm_89", nil}, {"virtual", []byte("x"), "compute_89", nil},
		{"double suffix", []byte("x"), "sm_121fa", nil},
		{"suffix", []byte("x"), "sm_89oops", nil}, {"missing", []byte("x"), "sm_", nil},
		{"NUL", []byte("x\x00y"), "sm_89", nil},
		{"architecture override", []byte("x"), "sm_89", []string{"-arch=sm_121a"}},
		{"option NUL", []byte("x"), "sm_89", []string{"-g\x00"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if b, _, err := CompilePTX(tc.ptx, tc.arch, tc.opts...); err == nil || b != nil {
				t.Fatal("accepted invalid input")
			}
		})
	}
	for _, arch := range []string{"sm_89", "sm_100f", "sm_121a"} {
		if err := validatePTXInput([]byte("ptx"), arch, nil); err != nil {
			t.Fatal(err)
		}
	}
}
