package cudagreen

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
)

// A DomainSpec asks for one partition of the SMs of a CUDA locality
// domain. See [OpenDomains].
type DomainSpec struct {
	// Domain is the locality domain ID, from 0 to the device's
	// DevAttrLocalityDomainCount less one.
	Domain int

	// SMs is the partition's SM count: 0, to take as many of the domain's
	// SMs as the driver gives, or an even number of at least 2.
	SMs int

	// Coscheduled is the number of SMs the driver keeps together so that
	// a cluster of that many CTAs fits; 0 is the device's default (8 on
	// compute capability 9.0 and later). A nonzero SMs must be a multiple
	// of it unless Backfill is set.
	Coscheduled int

	// Supplemental lets the partition take the domain's supplemental SMs,
	// those beyond DevAttrLocalityDomainMultiprocessorCount.
	Supplemental bool

	// Backfill lets the driver make up a shortfall with SMs in no domain
	// and then SMs of other domains, so the partition reaches SMs. A
	// backfilled partition may not be local to Domain.
	Backfill bool
}

// DomainGroupParams returns the cuDevSmResourceSplit group parameters for
// specs, one entry per spec, each asking for SMs of its domain with
// DevSmResourceGroupLocalityDomainId. It reports an error for a spec the
// driver would refuse: a negative domain, an odd or single SM count, or a
// count that is not a multiple of Coscheduled without Backfill.
func DomainGroupParams(specs []DomainSpec) ([]driver.CuDevSmResourceGroupParams, error) {
	if len(specs) == 0 {
		return nil, fmt.Errorf("cudagreen: no domain specs")
	}
	params := make([]driver.CuDevSmResourceGroupParams, len(specs))
	for i, s := range specs {
		switch {
		case s.Domain < 0:
			return nil, fmt.Errorf("cudagreen: domain spec %d: domain %d", i, s.Domain)
		case s.SMs < 0 || s.SMs%2 != 0:
			return nil, fmt.Errorf("cudagreen: domain spec %d: %d SMs, want 0 or an even count of at least 2", i, s.SMs)
		case s.Coscheduled < 0:
			return nil, fmt.Errorf("cudagreen: domain spec %d: %d coscheduled SMs", i, s.Coscheduled)
		case s.SMs > 0 && s.Coscheduled > 0 && s.SMs%s.Coscheduled != 0 && !s.Backfill:
			return nil, fmt.Errorf("cudagreen: domain spec %d: %d SMs not a multiple of %d coscheduled", i, s.SMs, s.Coscheduled)
		}
		flags := driver.DevSmResourceGroupLocalityDomainId
		if s.Supplemental {
			flags |= driver.DevSmResourceGroupLocalityDomainSupplementalSms
		}
		if s.Backfill {
			flags |= driver.DevSmResourceGroupBackfill
		}
		params[i] = driver.CuDevSmResourceGroupParams{
			SmCount:            uint32(s.SMs),
			CoscheduledSmCount: uint32(s.Coscheduled),
			Flags:              uint32(flags),
			LocalityDomainId:   uint32(s.Domain),
		}
	}
	return params, nil
}

// domainSplitSyms are the driver entry points [OpenDomains] needs beyond
// those [Supported] checks.
var domainSplitSyms = []string{"cuDevSmResourceSplit"}

// SupportedDomains reports whether the loaded driver can split SMs by
// locality domain: whether it has green contexts and
// cuDevSmResourceSplit. It does not report whether the device has more
// than one domain; see cudadevicetable.ReadLocalityDomains. The caller
// must have called [driver.Init].
func SupportedDomains() error {
	if err := Supported(); err != nil {
		return err
	}
	for _, sym := range domainSplitSyms {
		if !driver.Has(sym) {
			return fmt.Errorf("%w: missing %s", ErrUnsupported, sym)
		}
	}
	return nil
}

// DomainSMs asks the driver, without creating anything, how many SMs each
// of specs would get: cuDevSmResourceSplit's discovery mode, which fills
// in each count. A spec's SMs of 0 asks for every SM the driver will give
// it after the specs before it. The caller must have called [driver.Init].
func DomainSMs(dev driver.Device, specs []DomainSpec) ([]int, error) {
	params, err := DomainGroupParams(specs)
	if err != nil {
		return nil, err
	}
	if err := SupportedDomains(); err != nil {
		return nil, err
	}
	root, err := dev.DevResource(driver.DevResourceTypeSm)
	if err != nil {
		return nil, fmt.Errorf("cudagreen: device sm resource: %w", err)
	}
	if err := driver.DevSmResourceSplit(nil, uint32(len(params)), &root, nil, 0, &params[0]); err != nil {
		return nil, fmt.Errorf("cudagreen: discover domain split: %w", err)
	}
	sms := make([]int, len(params))
	for i := range params {
		sms[i] = int(params[i].SmCount)
	}
	return sms, nil
}

// OpenDomains creates one green context, with a non-blocking stream, for
// each of specs, from SMs of the spec's locality domain. It splits the
// device's SMs with cuDevSmResourceSplit and the
// DevSmResourceGroupLocalityDomainId flag, so the driver, not the caller,
// chooses which physical SMs lie in each domain. Specs are filled in
// order, so two specs of one domain take disjoint SMs, and a later spec
// with SMs of 0 takes what the earlier ones left.
//
// The returned Partitions' Plan has one [Partition] per spec with the SM
// count the driver gave; its Mask is empty. OpenDomains checks that each
// green context reports that count, and [Partitions.Verify] checks a
// partition from the device. That a partition is local to its domain
// rests on the driver; a kernel can confirm it by reading
// %locality_domain_id (see cudamega.LocalityDomainSource).
//
// On a device with one domain, domain 0 is the whole device. The caller
// must have called [driver.Init].
func OpenDomains(dev driver.Device, specs []DomainSpec) (*Partitions, error) {
	total, params, groups, err := splitDomains(dev, specs)
	if err != nil {
		return nil, err
	}
	plan, sets, err := domainPlan(total, params, groups)
	if err != nil {
		return nil, err
	}
	return newPartitions(dev, plan, groups, sets)
}

// splitDomains splits dev's SMs into one group per spec with
// cuDevSmResourceSplit. It also returns the device's SM count and the
// group parameters, with the counts the driver wrote back.
func splitDomains(dev driver.Device, specs []DomainSpec) (int, []driver.CuDevSmResourceGroupParams, []driver.DevResource, error) {
	params, err := DomainGroupParams(specs)
	if err != nil {
		return 0, nil, nil, err
	}
	if err := SupportedDomains(); err != nil {
		return 0, nil, nil, err
	}
	root, err := dev.DevResource(driver.DevResourceTypeSm)
	if err != nil {
		return 0, nil, nil, fmt.Errorf("cudagreen: device sm resource: %w", err)
	}
	total := int(root.Sm().SmCount)
	groups := make([]driver.DevResource, len(params))
	if err := driver.DevSmResourceSplit(&groups[0], uint32(len(groups)), &root, nil, 0, &params[0]); err != nil {
		return 0, nil, nil, fmt.Errorf("cudagreen: split %d SMs by locality domain: %w", total, err)
	}
	return total, params, groups, nil
}

// domainPlan returns the plan and group sets for the groups a domain
// split made, one partition of one group per spec. It fails if a group's
// SM count disagrees with the count the driver wrote back into its
// parameters, or the groups hold more SMs than the device.
func domainPlan(total int, params []driver.CuDevSmResourceGroupParams, groups []driver.DevResource) (Plan, [][]int, error) {
	plan := Plan{TotalSMs: total, Unassigned: total}
	sets := make([][]int, len(groups))
	for i := range groups {
		n := int(groups[i].Sm().SmCount)
		if want := int(params[i].SmCount); n != want || n == 0 {
			return Plan{}, nil, fmt.Errorf("cudagreen: domain %d group %d holds %d SMs, parameters say %d", params[i].LocalityDomainId, i, n, want)
		}
		plan.Partitions = append(plan.Partitions, Partition{SMs: n, Clusters: n})
		plan.Unassigned -= n
		sets[i] = []int{i}
	}
	if plan.Unassigned < 0 {
		return Plan{}, nil, fmt.Errorf("cudagreen: domain groups hold %d SMs of %d", total-plan.Unassigned, total)
	}
	return plan, sets, nil
}
