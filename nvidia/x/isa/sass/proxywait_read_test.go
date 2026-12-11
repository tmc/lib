package sass

import (
	"fmt"
	"os"
	"slices"
	"testing"
)

func TestUnfencedBulkDestinations(t *testing.T) {
	for _, target := range []string{"sm_100a", "sm_103a", "sm_121a"} {
		t.Run(target, func(t *testing.T) {
			f, err := os.Open("testdata/proxywait/" + target + ".read.sass")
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
				want []uint64
			}{
				{"restricted", []uint64{0x150}},
				{"unrestricted", nil},
				{"fenced", nil},
				{"wrong_space", []uint64{0x150}},
			} {
				fn := dis.Function("proxywait_destination_" + tt.name)
				if fn == nil {
					t.Fatalf("no function %s", tt.name)
				}
				got, err := UnfencedBulkDestinations(fn, target)
				if err != nil || !slices.Equal(got, tt.want) {
					t.Errorf("%s: got PCs %x, error %v; want %x", tt.name, got, err, tt.want)
				}
			}

			fn := *dis.Function("proxywait_destination_restricted")
			fn.Instructions = slices.Clone(fn.Instructions)
			for i := range fn.Instructions {
				if fn.Instructions[i].Opcode == "LDC.64" && fn.Instructions[i].Operands == "R4, c[0x0][0x380]" {
					fn.Instructions[i].Operands = "R4, c[0x0][0x388]"
				}
			}
			if pcs, err := UnfencedBulkDestinations(&fn, target); err != nil || len(pcs) != 0 {
				t.Errorf("different constant slot: got PCs %x, error %v", pcs, err)
			}
		})
	}

	// Verify generalized SM >= 9.0 targets are admitted and pre-Hopper / invalid targets are skipped.
	f, err := os.Open("testdata/proxywait/sm_100a.read.sass")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	dis, err := Parse(f)
	if err != nil {
		t.Fatal(err)
	}
	restricted := dis.Function("proxywait_destination_restricted")
	for _, target := range []string{"sm_90a", "sm_100f", "sm_120a", "sm_120f"} {
		got, err := UnfencedBulkDestinations(restricted, target)
		if err != nil || !slices.Equal(got, []uint64{0x150}) {
			t.Errorf("target %s: got PCs %x, err %v; want [150]", target, got, err)
		}
	}
	for _, target := range []string{"sm_80", "sm_89", "", "not-an-sm"} {
		got, err := UnfencedBulkDestinations(restricted, target)
		if err != nil || len(got) != 0 {
			t.Errorf("target %q: got PCs %x, err %v; want nil", target, got, err)
		}
	}
}

func ExampleUnfencedBulkDestinations() {
	f, err := os.Open("testdata/proxywait/sm_100a.read.sass")
	if err != nil {
		panic(err)
	}
	defer f.Close()
	dis, err := Parse(f)
	if err != nil {
		panic(err)
	}
	pcs, err := UnfencedBulkDestinations(dis.Function("proxywait_destination_restricted"), "sm_100a")
	fmt.Printf("%x %v\n", pcs, err)
	// Output: [150] <nil>
}
