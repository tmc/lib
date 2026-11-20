package nvjitlink

import (
	"os"
	"runtime"
	"strconv"
	"testing"

	rawnvjitlink "github.com/tmc/lib/nvidia/nvjitlink"
)

const threadPTX = `.version 8.0
.target sm_90
.address_size 64
.visible .entry k(.param .u64 p)
{
	.reg .b64 %rd<2>;
	ld.param.u64 %rd1, [p];
	ret;
}
`

// TestLinkThreadAffinity links repeatedly while the garbage collector
// runs, which moves the goroutine between OS threads between calls into
// nvJitLink. Before Link locked the thread for a handle's lifetime this
// crashed the process with SIGSEGV inside libnvJitLink, both after
// failed links and without them. It needs the library and no device.
// NVJITLINK_THREAD_ITERS sets the number of links (default 2000).
func TestLinkThreadAffinity(t *testing.T) {
	if testing.Short() {
		t.Skip("links thousands of times")
	}
	if _, _, err := rawnvjitlink.Version(); err != nil {
		t.Skipf("nvJitLink unavailable: %v", err)
	}
	n := 2000
	if s := os.Getenv("NVJITLINK_THREAD_ITERS"); s != "" {
		var err error
		if n, err = strconv.Atoi(s); err != nil {
			t.Fatal(err)
		}
	}
	stop := make(chan struct{})
	done := make(chan struct{})
	go func() {
		defer close(done)
		for {
			select {
			case <-stop:
				return
			default:
				runtime.GC()
			}
		}
	}()
	defer func() { close(stop); <-done }()
	input := []Input{{Name: "k.ptx", Kind: rawnvjitlink.InputPtx, Data: []byte(threadPTX)}}
	for i := range n {
		if _, err := Link(input, "-arch=sm_90"); err != nil {
			t.Fatalf("link %d: %v", i, err)
		}
		// A failed create and a failed add between good links.
		if _, err := Link(input, "-arch=sm_70"); err == nil {
			t.Fatalf("link %d: sm_70 linked; want unsupported-architecture error", i)
		}
		bad := []Input{{Name: "bad.ptx", Kind: rawnvjitlink.InputPtx, Data: []byte("not ptx")}}
		if _, err := Link(bad, "-arch=sm_90"); err == nil {
			t.Fatalf("link %d: malformed PTX linked", i)
		}
	}
}
