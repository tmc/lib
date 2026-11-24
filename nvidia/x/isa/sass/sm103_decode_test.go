package sass

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestSM103TargetAndTableMapping(t *testing.T) {
	t.Run("ParseTarget", func(t *testing.T) {
		tests := []struct {
			in     string
			wantSM int
			suffix string
		}{
			{"sm_103", 103, ""},
			{"sm_103a", 103, "a"},
			{"sm_103f", 103, "f"},
		}
		for _, tt := range tests {
			got, err := ParseTarget(tt.in)
			if err != nil {
				t.Fatalf("ParseTarget(%q): %v", tt.in, err)
			}
			if got.SM != tt.wantSM || got.Suffix != tt.suffix {
				t.Errorf("ParseTarget(%q) = %+v, want SM=%d Suffix=%q", tt.in, got, tt.wantSM, tt.suffix)
			}
		}
	})

	t.Run("tableForTarget", func(t *testing.T) {
		populated := len(isaTableSM100.dispatch) > 0
		for _, sm := range []string{"sm_103", "sm_103a", "sm103a", "sm_103f"} {
			tbl, tgt, err := tableForTarget(sm)
			if !populated {
				if !errors.Is(err, ErrNoISATables) {
					t.Errorf("tableForTarget(%q) err = %v, want wrapping ErrNoISATables", sm, err)
				}
				if !errors.Is(err, cuda.ErrUnsupported) {
					t.Errorf("tableForTarget(%q) err = %v, want wrapping cuda.ErrUnsupported", sm, err)
				}
				continue
			}
			if err != nil {
				t.Fatalf("tableForTarget(%q): %v", sm, err)
			}
			if tbl != &isaTableSM100 {
				t.Errorf("tableForTarget(%q) returned unexpected table pointer", sm)
			}
			if tgt.SM != 103 {
				t.Errorf("tableForTarget(%q) target SM = %d, want 103", sm, tgt.SM)
			}
		}
	})

	t.Run("Decode", func(t *testing.T) {
		var zero [16]byte
		_, err := Decode("sm_103a", zero)
		if len(isaTableSM100.dispatch) == 0 {
			if !errors.Is(err, ErrNoISATables) {
				t.Fatalf("Decode(\"sm_103a\") err = %v, want ErrNoISATables", err)
			}
			return
		}
		// When SM100 tables are present locally, sm_103a must behave identically to sm_100a.
		got100, err100 := Decode("sm_100a", zero)
		got103, err103 := Decode("sm_103a", zero)
		if (err100 == nil) != (err103 == nil) {
			t.Fatalf("Decode err mismatch: sm_100a=%v, sm_103a=%v", err100, err103)
		}
		if err103 == nil && got103.Opcode != got100.Opcode {
			t.Errorf("Decode opcode mismatch: sm_103a=%q, sm_100a=%q", got103.Opcode, got100.Opcode)
		}
	})
}
