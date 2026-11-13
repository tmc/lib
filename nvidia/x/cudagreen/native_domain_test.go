package cudagreen

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
)

// TestNativeOpenDomains opens green contexts from locality domains of
// device 0 and checks each from the device with [Partitions.Verify].
// Domain 0 is opened on any driver that reports domains, since on a
// device with one domain it is the whole device; one partition per
// domain, checked to run on disjoint SMs, needs a device with more than
// one, such as a B200-class part, and is skipped otherwise. It runs only
// with CUDA_GREEN_NATIVE=1 and an inherited GPU lock.
func TestNativeOpenDomains(t *testing.T) {
	dev, arch, total, _ := nativeDevice(t)
	if err := SupportedDomains(); err != nil {
		t.Skipf("driver cannot split by locality domain: %v", err)
	}
	l, err := cudadevicetable.ReadLocalityDomains(dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s, %d SMs: %v", arch, total, l)
	if !l.Reported {
		t.Skip("driver does not report DevAttrLocalityDomainCount")
	}

	whole, err := DomainSMs(dev, []DomainSpec{{Domain: 0}})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("domain 0 discovery: %d SMs", whole[0])
	p, err := OpenDomains(dev, []DomainSpec{{Domain: 0}})
	if err != nil {
		t.Fatal(err)
	}
	s, err := p.Verify(0)
	if cerr := p.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("domain 0: %d SMs, ran on %v", p.Plan.Partitions[0].SMs, s.SMs)
	if p.Plan.Partitions[0].SMs != whole[0] {
		t.Errorf("domain 0 opened with %d SMs, discovery said %d", p.Plan.Partitions[0].SMs, whole[0])
	}

	if !l.Divided() {
		t.Skipf("%v: no second domain to partition across", l)
	}
	specs := make([]DomainSpec, l.Count)
	for d := range specs {
		specs[d] = DomainSpec{Domain: d}
	}
	p, err = OpenDomains(dev, specs)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	seen := map[uint32]int{}
	for d := range specs {
		n := p.Plan.Partitions[d].SMs
		if l.SMsPerDomain > 0 && n > l.SMsPerDomain {
			t.Errorf("domain %d without supplemental SMs holds %d SMs, more than %d", d, n, l.SMsPerDomain)
		}
		s, err := p.Verify(d)
		if err != nil {
			t.Fatalf("domain %d: %v", d, err)
		}
		t.Logf("domain %d: %d SMs, ran on %v", d, n, s.SMs)
		for _, sm := range s.SMs {
			if e, ok := seen[sm]; ok {
				t.Errorf("SM %d ran work of domains %d and %d", sm, e, d)
			}
			seen[sm] = d
		}
	}
	t.Logf("%d of %d SMs ran domain work", len(seen), total)
}
