package ptxast

import (
	"bytes"
	"reflect"
	"testing"
)

func checkLitmus(t *testing.T, seed []byte) LitmusCase {
	t.Helper()
	c, err := GenerateLitmus(NewBytesTape(seed))
	if err != nil {
		t.Fatal(err)
	}
	if c.Oracle == "" || len(c.PTXDigest) != 64 || len(c.ObservationSlots) == 0 {
		t.Fatalf("missing litmus metadata: %+v", c)
	}
	m, err := Parse([]byte(c.PTX))
	if err != nil {
		t.Fatal(err)
	}
	var b bytes.Buffer
	if err := Print(&b, m); err != nil || b.String() != c.PTX {
		t.Fatalf("noncanonical round trip: %v", err)
	}
	again, err := ReplayLitmus(c.Seed)
	if err != nil || !reflect.DeepEqual(c, again) {
		t.Fatalf("unstable replay: %v", err)
	}
	return c
}

func litmusSeed(family, choice, variant byte) []byte {
	var seed [8]byte
	seed[0], seed[1], seed[2] = family, choice, variant
	return seed[:]
}

func TestLitmusFamilies(t *testing.T) {
	for i, family := range []string{"relaxed_flag_poll", "mbarrier", "clc", "tcgen05"} {
		t.Run(family, func(t *testing.T) {
			c := checkLitmus(t, litmusSeed(byte(i), 0, 0))
			if c.Family != family || !c.ProtocolValid {
				t.Fatalf("got %q valid=%v", c.Family, c.ProtocolValid)
			}
		})
	}
	for mutant := byte(1); mutant < 4; mutant++ {
		if c := checkLitmus(t, litmusSeed(1, 0, mutant)); c.ProtocolValid {
			t.Fatalf("mbarrier variant %d was classified as executable", mutant)
		}
	}
}

func FuzzPTXLitmus(f *testing.F) {
	for family := byte(0); family < 4; family++ {
		for variant := byte(0); variant < 4; variant++ {
			f.Add(litmusSeed(family, variant, variant))
		}
	}
	f.Fuzz(func(t *testing.T, seed []byte) {
		checkLitmus(t, seed)
	})
}
