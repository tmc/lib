package cudapdl_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudapdl"
)

var (
	bufX = cudalaunch.Range{Ptr: 0x1000, Bytes: 256, Alloc: 0x1000}
	bufY = cudalaunch.Range{Ptr: 0x2000, Bytes: 256, Alloc: 0x2000}
	// bufXTail is the second half of bufX, as a subslice gives it.
	bufXTail = cudalaunch.Range{Ptr: 0x1080, Bytes: 128, Alloc: 0x1000}
)

func access(r cudalaunch.Range, m cudapdl.AccessMode, afterWait, nc bool) cudapdl.StreamAccess {
	return cudapdl.StreamAccess{Range: r, Access: m, AfterWait: afterWait, NonCoherent: nc}
}

// plain is a launch without programmatic serialization or a wait.
func plain(name string, a ...cudapdl.StreamAccess) cudapdl.StreamLaunch {
	return cudapdl.StreamLaunch{Name: name, Accesses: a}
}

// early is a programmatic launch that waits.
func early(name string, a ...cudapdl.StreamAccess) cudapdl.StreamLaunch {
	return cudapdl.StreamLaunch{Name: name, Programmatic: true, Waits: true, Accesses: a}
}

const (
	R  = cudapdl.AccessRead
	W  = cudapdl.AccessWrite
	RW = cudapdl.AccessReadWrite
	A  = cudapdl.AccessAtomic
)

// noWait returns l without its wait.
func noWait(l cudapdl.StreamLaunch) cudapdl.StreamLaunch { l.Waits = false; return l }

func TestCheckStream(t *testing.T) {
	for _, tt := range []struct {
		name     string
		launches []cudapdl.StreamLaunch
		want     []string // one substring of each hazard's reason, in order
	}{
		{
			// Lane 12's race: the consumer waits, but reads the
			// producer's output with ld.global.nc.
			name: "non-coherent read after wait",
			launches: []cudapdl.StreamLaunch{
				plain("rope", access(bufX, W, false, false)),
				early("attention", access(bufX, R, true, true), access(bufY, W, true, false)),
			},
			want: []string{"non-coherent path"},
		},
		{
			name: "coherent read after wait",
			launches: []cudapdl.StreamLaunch{
				plain("rope", access(bufX, W, false, false)),
				early("attention", access(bufX, R, true, false), access(bufY, W, true, false)),
			},
		},
		{
			name: "read before wait",
			launches: []cudapdl.StreamLaunch{
				plain("p", access(bufX, W, false, false)),
				early("c", access(bufX, R, false, false)),
			},
			want: []string{"before griddepcontrol.wait"},
		},
		{
			name: "subslice read before wait",
			launches: []cudapdl.StreamLaunch{
				plain("p", access(bufX, W, false, false)),
				early("c", access(bufXTail, R, false, false)),
			},
			want: []string{"before griddepcontrol.wait"},
		},
		{
			name: "consumer does not wait",
			launches: []cudapdl.StreamLaunch{
				plain("p", access(bufX, W, false, false)),
				noWait(early("c", access(bufX, R, true, false))),
			},
			want: []string{"c does not wait"},
		},
		{
			name: "not programmatic",
			launches: []cudapdl.StreamLaunch{
				plain("p", access(bufX, W, false, false)),
				plain("c", access(bufX, R, false, true)),
			},
		},
		{
			name: "reads only",
			launches: []cudapdl.StreamLaunch{
				plain("p", access(bufX, R, false, false)),
				early("c", access(bufX, R, false, true)),
			},
		},
		{
			name: "other allocation",
			launches: []cudapdl.StreamLaunch{
				plain("p", access(bufX, W, false, false)),
				early("c", access(bufY, R, false, true)),
			},
		},
		{
			name: "write before wait over a read",
			launches: []cudapdl.StreamLaunch{
				plain("p", access(bufX, R, false, false)),
				early("c", access(bufX, W, false, false)),
			},
			want: []string{"before griddepcontrol.wait"},
		},
		{
			name: "write after wait over a read",
			launches: []cudapdl.StreamLaunch{
				plain("p", access(bufX, R, false, false)),
				early("c", access(bufX, W, true, false)),
			},
		},
		{
			name: "write before wait over a write",
			launches: []cudapdl.StreamLaunch{
				plain("p", access(bufX, W, false, false)),
				early("c", access(bufX, W, false, false)),
			},
			want: []string{"before griddepcontrol.wait"},
		},
		{
			name: "atomics",
			launches: []cudapdl.StreamLaunch{
				plain("p", access(bufX, A, false, false)),
				early("c", access(bufX, A, false, false)),
			},
		},
		{
			name: "atomic and read",
			launches: []cudapdl.StreamLaunch{
				plain("p", access(bufX, A, false, false)),
				early("c", access(bufX, R, false, false)),
			},
			want: []string{"before griddepcontrol.wait"},
		},
		{
			// A non-coherent read-modify-write is a write the wait orders.
			name: "non-coherent read and write",
			launches: []cudapdl.StreamLaunch{
				plain("p", access(bufX, W, false, false)),
				early("c", access(bufX, RW, true, true)),
			},
		},
		{
			// b completes without waiting for a, so c's wait, which
			// covers b, does not cover a.
			name: "chain through a launch that does not wait",
			launches: []cudapdl.StreamLaunch{
				plain("a", access(bufX, W, false, false)),
				noWait(early("b", access(bufY, W, false, false))),
				early("c", access(bufX, R, true, false)),
			},
			want: []string{"b is programmatic and does not wait"},
		},
		{
			name: "chain through a launch that waits",
			launches: []cudapdl.StreamLaunch{
				plain("a", access(bufX, W, false, false)),
				early("b", access(bufY, W, true, false)),
				early("c", access(bufX, R, true, false)),
			},
		},
		{
			// c starts no earlier than b, which started after a
			// completed, so even c's preamble may read a's output.
			name: "chain through an ordinary launch",
			launches: []cudapdl.StreamLaunch{
				plain("a", access(bufX, W, false, false)),
				plain("b", access(bufY, W, false, false)),
				early("c", access(bufX, R, false, true)),
			},
		},
		{
			name: "two hazards",
			launches: []cudapdl.StreamLaunch{
				plain("a", access(bufX, W, false, false), access(bufY, W, false, false)),
				early("b", access(bufX, R, false, false), access(bufY, R, true, true)),
			},
			want: []string{"before griddepcontrol.wait", "non-coherent path"},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got := cudapdl.CheckStream(tt.launches)
			if len(got) != len(tt.want) {
				t.Fatalf("CheckStream = %d hazards %v, want %d", len(got), got, len(tt.want))
			}
			for i, h := range got {
				if !strings.Contains(h.Reason, tt.want[i]) {
					t.Errorf("hazard %d: %q, want it to say %q", i, h, tt.want[i])
				}
				if h.Earlier >= h.Later {
					t.Errorf("hazard %d: launch %d is not earlier than %d", i, h.Earlier, h.Later)
				}
			}
		})
	}
}

func TestCheckStreamHazardIndices(t *testing.T) {
	// c starts once b has started, does not wait, and may complete before
	// b; d's wait covers c, so neither c nor d may touch what b writes.
	launches := []cudapdl.StreamLaunch{
		plain("a", access(bufX, W, false, false)),
		plain("b", access(bufX, R, false, false), access(bufY, W, false, false)),
		noWait(early("c", access(bufY, R, false, false))),
		early("d", access(bufX, R, true, false), access(bufY, W, true, false)),
	}
	got := cudapdl.CheckStream(launches)
	want := []cudapdl.Hazard{
		{Earlier: 1, Later: 2, EarlierAccess: 1, LaterAccess: 0},
		{Earlier: 1, Later: 3, EarlierAccess: 1, LaterAccess: 1},
	}
	if len(got) != len(want) {
		t.Fatalf("CheckStream = %v, want %d hazards", got, len(want))
	}
	for i := range want {
		got[i].Reason = ""
		if got[i] != want[i] {
			t.Errorf("hazard %d = %+v, want %+v", i, got[i], want[i])
		}
	}
}

func ExampleCheckStream() {
	qkv := cudalaunch.Range{Ptr: 0x10000, Bytes: 4096, Alloc: 0x10000}
	out := cudalaunch.Range{Ptr: 0x20000, Bytes: 4096, Alloc: 0x20000}
	launches := []cudapdl.StreamLaunch{
		{Name: "rope", Accesses: []cudapdl.StreamAccess{{Range: qkv, Access: cudapdl.AccessReadWrite}}},
		{Name: "attention", Programmatic: true, Waits: true, Accesses: []cudapdl.StreamAccess{
			{Range: qkv, Access: cudapdl.AccessRead, AfterWait: true, NonCoherent: true}, // const __restrict__
			{Range: out, Access: cudapdl.AccessWrite, AfterWait: true},
		}},
	}
	for _, h := range cudapdl.CheckStream(launches) {
		fmt.Println(h)
	}
	// Output:
	// launch 1 attention reads 0x10000, which launch 0 rope reads and writes and may not have completed: attention reads it through the non-coherent path, which griddepcontrol.wait does not order
}
