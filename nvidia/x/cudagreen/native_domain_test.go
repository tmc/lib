package cudagreen

import (
	"errors"
	"fmt"
	"runtime"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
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

// TestNativeOpenDomainsGraph checks that a CUDA graph captured on the
// stream of a partition opened from a locality domain stays on the
// partition's SMs when replayed. It opens 8 SMs of domain 0 as one
// partition and the rest of the device as another. Three eager
// [Partitions.Verify] runs of the first, the null control, must each stay
// within 8 SMs, and the SMs they ran on are the ones the graphs may use;
// on a device with one domain, those must also lie in the domain, which
// is the whole device. Each graph is replayed three times:
//
//   - captured: the probe captured on the partition's stream must stay on
//     the allowed SMs on every replay;
//   - primary: the same capture on a stream of the primary context, the
//     positive control, must reach more than 8 SMs on some replay;
//   - node-func and node-ctx: kernel nodes given the probe's function and
//     the partition's context, added and launched with the primary context
//     current, are logged and not checked.
//
// On a device with more than one domain, whether the SMs lie in domain 0
// needs a measured map of SMs to domains, so only the partition is
// checked. It runs only with CUDA_GREEN_NATIVE=1 and an inherited GPU lock.
func TestNativeOpenDomainsGraph(t *testing.T) {
	dev, arch, total, _ := nativeDevice(t)
	if err := SupportedDomains(); err != nil {
		t.Skipf("driver cannot split by locality domain: %v", err)
	}
	l, err := cudadevicetable.ReadLocalityDomains(dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s, %d SMs: %v", arch, total, l)
	const n = 8
	p, err := OpenDomains(dev, []DomainSpec{{Domain: 0, SMs: n}, {Domain: 0}})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	t.Logf("partitions of %d and %d SMs", p.Plan.Partitions[0].SMs, p.Plan.Partitions[1].SMs)

	var allowed []int
	for r := range 3 {
		s, err := p.Verify(0)
		if err != nil {
			t.Fatalf("eager run %d: %v", r, err)
		}
		t.Logf("eager run %d: SMs %v", r, s.SMs)
		for _, sm := range s.SMs {
			if !slices.Contains(allowed, int(sm)) {
				allowed = append(allowed, int(sm))
			}
		}
	}
	slices.Sort(allowed)
	if len(allowed) > n {
		t.Fatalf("eager runs together reached SMs %v, more than %d", allowed, n)
	}
	if l.Divided() {
		t.Logf("NOT VALIDATED: %v; domain 0's SMs need a measured map, so only the partition is checked", l)
	} else if last := allowed[len(allowed)-1]; last >= total {
		t.Fatalf("eager run on SM %d of a %d-SM domain", last, total)
	}
	t.Logf("allowed SMs: %v", allowed)

	ctx, err := driver.CtxFromGreenCtx(p.GreenCtx(0))
	if err != nil {
		t.Fatal(err)
	}
	primary, err := dev.PrimaryCtxRetain()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.PrimaryCtxRelease() })

	// replay runs graph three times from launchCtx on s and returns the
	// error from checking each replay's SMs against allowed, or nil if
	// every replay stayed.
	replay := func(t *testing.T, probe *SMProbe, graph driver.Graph, launchCtx driver.Context, s driver.Stream) error {
		t.Helper()
		defer graph.Destroy()
		var escaped error
		err := withCurrent(launchCtx, func() error {
			exec, err := graph.Instantiate(0)
			if err != nil {
				return err
			}
			defer exec.Close()
			for r := range 3 {
				if err := probe.Reset(); err != nil {
					return err
				}
				if err := exec.Launch(s); err != nil {
					return err
				}
				if err := driver.CtxSynchronize(); err != nil {
					return err
				}
				smids, err := probe.Read()
				if err != nil {
					return err
				}
				spread, err := CheckSMSpreadIn(smids, allowed)
				t.Logf("replay %d: %d blocks on %d SMs %v", r, spread.Blocks, len(spread.SMs), spread.SMs)
				if err != nil {
					if !errors.Is(err, ErrPartitionEscaped) {
						return err
					}
					t.Logf("replay %d: %v", r, err)
					if escaped == nil {
						escaped = fmt.Errorf("replay %d: %w", r, err)
					}
				}
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		return escaped
	}
	// capture captures the probe on s with probe's context current.
	capture := func(t *testing.T, probe *SMProbe, s driver.Stream) driver.Graph {
		t.Helper()
		var graph driver.Graph
		err := withCurrent(probe.ctx, func() error {
			if err := probe.Reset(); err != nil {
				return err
			}
			if err := s.BeginCapture(driver.StreamCaptureModeRelaxed); err != nil {
				return err
			}
			launchErr := probe.launch(s)
			g, err := s.EndCapture()
			if launchErr != nil {
				return launchErr
			}
			graph = g
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
		return graph
	}

	// onPrimary keeps a subtest on one thread with the primary context
	// current, so that a kernel node is added to its graph with the
	// primary context current, as a launch descriptor built outside the
	// partition is.
	onPrimary := func(t *testing.T) {
		runtime.LockOSThread()
		t.Cleanup(runtime.UnlockOSThread)
		if err := primary.SetCurrent(); err != nil {
			t.Fatal(err)
		}
	}

	t.Run("captured", func(t *testing.T) {
		onPrimary(t)
		probe := newProbe(t, ctx, probeGridPerSM*total)
		if err := replay(t, probe, capture(t, probe, p.Stream(0)), ctx, p.Stream(0)); err != nil {
			t.Errorf("graph captured on the partition's stream left it: %v", err)
		}
	})
	t.Run("primary", func(t *testing.T) {
		onPrimary(t)
		probe := newProbe(t, primary, probeGridPerSM*total)
		var s driver.Stream
		err := withCurrent(primary, func() error {
			var err error
			s, err = driver.StreamCreateWithPriority(uint32(driver.StreamNonBlocking), 0)
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := replay(t, probe, capture(t, probe, s), primary, s); err == nil {
			t.Errorf("graph captured on the primary context stayed on the %d allowed SMs; the check cannot see an escape", len(allowed))
		}
	})
	t.Run("node-func", func(t *testing.T) {
		onPrimary(t)
		probe := newProbe(t, ctx, probeGridPerSM*total)
		err := replay(t, probe, kernelNodeGraph(t, probe, driver.KernelNodeParams{Func: probe.Function()}), primary, 0)
		t.Logf("finding, not checked: %v", err)
	})
	t.Run("node-ctx", func(t *testing.T) {
		onPrimary(t)
		probe := newProbe(t, ctx, probeGridPerSM*total)
		lib, err := driver.LibraryLoadData([]byte(SMProbePTX), nil, nil, 0, nil, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { lib.Close() })
		kern, err := lib.Kernel("smid_probe")
		if err != nil {
			t.Fatal(err)
		}
		err = replay(t, probe, kernelNodeGraph(t, probe, driver.KernelNodeParams{Kern: kern, Ctx: ctx}), primary, 0)
		t.Logf("finding, not checked: %v", err)
	})
}

// TestNativeDomainGroups records whether the driver splits a locality
// domain's SMs into groups, as it splits the device's: the nested split
// that would let [ClassGroups] map classes within a domain. Driver 13050
// on the GB10 refuses it with CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION,
// for domain 0 whole and for an 8-SM partition of it, with
// cuDevSmResourceSplitByCount and cuDevSmResourceSplit alike, and the
// package documents the fallback. The test tries both and fails if either
// accepts the split or refuses it for another reason, so that the
// documentation is revisited.
// It runs only with CUDA_GREEN_NATIVE=1 and an inherited GPU lock.
func TestNativeDomainGroups(t *testing.T) {
	dev, arch, _, g := nativeDevice(t)
	if err := SupportedDomains(); err != nil {
		t.Skipf("driver cannot split by locality domain: %v", err)
	}
	for _, spec := range []DomainSpec{{Domain: 0}, {Domain: 0, SMs: 8}} {
		t.Run(fmt.Sprintf("sms=%d", spec.SMs), func(t *testing.T) {
			total, params, groups, err := splitDomains(dev, []DomainSpec{spec})
			if err != nil {
				t.Fatal(err)
			}
			if _, _, err := domainPlan(total, params, groups); err != nil {
				t.Fatal(err)
			}
			parent := groups[0]
			n := int(parent.Sm().SmCount)
			t.Logf("%s domain %d: %d SMs, resource %+v; splitting into groups of %d", arch, spec.Domain, n, parent.Sm(), g.Granule())
			byCount := func() (int, error) {
				sub, err := splitGroups(parent, g, n/g.Granule())
				return len(sub), err
			}
			// byGroups asks cuDevSmResourceSplit for n/granule groups of a
			// granule's SMs each, the same split by group parameters.
			byGroups := func() (int, error) {
				k := n / g.Granule()
				gp := make([]driver.CuDevSmResourceGroupParams, k)
				for i := range gp {
					gp[i] = driver.CuDevSmResourceGroupParams{SmCount: uint32(g.Granule())}
				}
				sub := make([]driver.DevResource, k)
				if err := driver.DevSmResourceSplit(&sub[0], uint32(k), &parent, nil, 0, &gp[0]); err != nil {
					return 0, fmt.Errorf("cuDevSmResourceSplit into %d groups of %d: %w", k, g.Granule(), err)
				}
				return k, nil
			}
			for _, split := range []struct {
				name string
				fn   func() (int, error)
			}{{"by count", byCount}, {"by groups", byGroups}} {
				k, err := split.fn()
				switch {
				case err == nil:
					t.Errorf("driver split domain %d's %d SMs %s into %d groups of %d; the documented refusal is stale", spec.Domain, n, split.name, k, g.Granule())
				case errors.Is(err, driver.ErrInvalidResourceConfiguration):
					t.Logf("split %s refused, as documented: %v", split.name, err)
				default:
					t.Errorf("nested split %s: %v, want CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION", split.name, err)
				}
			}
		})
	}
}
