//go:build native

package cudamem_test

import (
	"context"
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudatest"
)

// TestLocalizedNative allocates in each locality domain of device 0,
// through cuMemCreate and through a pool, writes and reads the memory
// back, and checks the domain PointerAttributeLocalityDomainOrdinal and
// MempoolAttrLocalityDomainId report. On a device with one domain the
// driver makes domain 0 ordinary device memory, reported as not
// localized; a device with more, such as a B200-class part, must report
// each domain it was asked for. It skips when the driver does not report
// locality domains.
func TestLocalizedNative(t *testing.T) {
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Skip("native locality-domain test requires gpu-lock")
	}
	dev := cudatest.RequireDevice(t)
	t.Cleanup(func() {
		if err := dev.Close(); err != nil {
			t.Error(err)
		}
	})
	l, err := cudadevicetable.ReadLocalityDomains(dev.Raw())
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("device %d: %v", dev.Ordinal(), l)
	if !l.Reported {
		t.Skip("SKIPPED, NOT VERIFIED: driver does not report DevAttrLocalityDomainCount")
	}
	domains := max(l.Count, 1)
	want := func(d int) int {
		if l.Divided() {
			return d
		}
		return cudamem.NotLocalized
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { stream.Close() })

	for d := range domains {
		s, err := cudamem.AllocLocalized[uint32](dev, d, 1<<20)
		if err != nil {
			t.Fatalf("domain %d: %v", d, err)
		}
		checkLocalized(t, "vmm", d, want(d), s, stream)
		if err := s.Free(); err != nil {
			t.Fatal(err)
		}

		pool, err := cudamem.NewLocalizedPool(dev, d)
		if err != nil {
			t.Fatalf("domain %d pool: %v", d, err)
		}
		got, err := pool.LocalityDomain()
		if err != nil {
			t.Fatal(err)
		}
		if got != want(d) {
			t.Errorf("domain %d pool reports domain %d, want %d", d, got, want(d))
		}
		s, err = cudamem.AllocFromPool[uint32](pool, stream, 1<<20)
		if err != nil {
			t.Fatalf("domain %d pool alloc: %v", d, err)
		}
		if err := stream.Synchronize(context.Background()); err != nil {
			t.Fatal(err)
		}
		checkLocalized(t, "pool", d, want(d), s, stream)
		if err := s.FreeAsync(stream); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(context.Background()); err != nil {
			t.Fatal(err)
		}
		if err := pool.Close(); err != nil {
			t.Fatal(err)
		}
	}
	if !l.Divided() {
		t.Skipf("SKIPPED, NOT VERIFIED: %v; localized placement needs a device with more than one", l)
	}
}

// checkLocalized writes s, reads it back, and checks the domain the
// driver reports for it.
func checkLocalized(t *testing.T, how string, domain, want int, s cudamem.Slice[uint32], stream *cuda.Stream) {
	t.Helper()
	in := make([]uint32, s.Len())
	for i := range in {
		in[i] = uint32(i*2654435761) ^ uint32(domain)
	}
	if err := s.CopyFromHost(in); err != nil {
		t.Fatalf("%s domain %d: write: %v", how, domain, err)
	}
	out := make([]uint32, s.Len())
	if err := s.CopyToHost(out); err != nil {
		t.Fatalf("%s domain %d: read: %v", how, domain, err)
	}
	if !slices.Equal(in, out) {
		t.Errorf("%s domain %d: read back other bytes", how, domain)
	}
	got, err := s.LocalityDomain()
	if err != nil {
		t.Fatalf("%s domain %d: %v", how, domain, err)
	}
	t.Logf("%s domain %d: pointer reports domain %d", how, domain, got)
	if got != want {
		t.Errorf("%s domain %d: pointer reports domain %d, want %d", how, domain, got, want)
	}
}
