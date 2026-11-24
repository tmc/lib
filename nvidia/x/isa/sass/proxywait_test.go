package sass

import (
	"os"
	"testing"
)

func TestUnfencedBulkSources(t *testing.T) {
	for _, target := range []string{"sm_100a", "sm_103a", "sm_121a"} {
		t.Run(target, func(t *testing.T) {
			f, err := os.Open("testdata/proxywait/" + target + ".sass")
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			dis, err := Parse(f)
			if err != nil {
				t.Fatal(err)
			}
			for _, tt := range []struct {
				name string
				want int
			}{
				{"proxywait_unfenced_write", 1},
				{"proxywait_fenced_write", 0},
				{"proxywait_restricted", 0},
				{"proxywait_unrestricted", 0},
				{"proxywait_fenced_read", 0},
			} {
				fn := dis.Function(tt.name)
				if fn == nil {
					t.Fatalf("no function %s", tt.name)
				}
				got, err := UnfencedBulkSources(fn, target)
				if err != nil || len(got) != tt.want {
					t.Errorf("%s: got PCs %x, error %v; want %d findings", tt.name, got, err, tt.want)
				}
			}
			// A different predicate leaves whether the same threads execute
			// both accesses unknown.
			fn := *dis.Function("proxywait_unfenced_write")
			fn.Instructions = append([]Instruction(nil), fn.Instructions...)
			for i := range fn.Instructions {
				if fn.Instructions[i].Opcode == "UBLKCP.G.S" {
					fn.Instructions[i].Predicate = "@P1"
				}
			}
			if pcs, err := UnfencedBulkSources(&fn, target); err != nil || len(pcs) != 0 {
				t.Errorf("predicated copy: got PCs %x, error %v", pcs, err)
			}

		})
	}
}
