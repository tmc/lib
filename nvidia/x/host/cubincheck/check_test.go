package cubincheck

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestUnavailable(t *testing.T) {
	if _, ok := SharedLimit(elf.Kernel{}, 90, -1, sass.DeviceProperties{}, [3]int{}); ok {
		t.Fatal("accepted unknown dynamic shared size without hardware limits")
	}
	got, err := Check(nil, 9, 0, []Binding{{Symbol: "x"}, {Symbol: "y"}})
	if err == nil {
		t.Fatal("accepted empty cubin")
	}
	for _, name := range []string{"target", "abi", "static-headroom", "decode", "resources", "asyncwait", "smembounds", "barrier"} {
		want := Coverage{Requested: 2, Unavailable: 2}
		if got[name] != want {
			t.Errorf("%s = %+v, want %+v", name, got[name], want)
		}
	}
}

func TestSharedFindings(t *testing.T) {
	a := []sass.SharedAccess{
		{Address: 0x10, Verdict: sass.SharedUnknown, Reason: "first"},
		{Address: 0x20, Verdict: sass.SharedUnknown, Reason: "second"},
		{Address: 0x30, Verdict: sass.SharedOutOfBounds},
	}
	for _, n := range []int{2, 3} {
		ok, err := sharedFindings(a[:n], nil)
		if ok != (n == 3) || err == nil || !strings.Contains(err.Error(), "first") || !strings.Contains(err.Error(), "second") {
			t.Fatalf("sharedFindings(%d accesses) = %v, %v", n, ok, err)
		}
	}
}
