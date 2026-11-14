package cudagreen

import (
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/driver"
)

// CheckGroupSets reports whether sets can be opened from n split groups:
// each set non-empty, every index in [0, n), and no index in two sets or
// twice in one.
func CheckGroupSets(sets [][]int, n int) error {
	owner := make(map[int]int)
	for i, set := range sets {
		if len(set) == 0 {
			return fmt.Errorf("cudagreen: group set %d is empty", i)
		}
		for _, g := range set {
			if g < 0 || g >= n {
				return fmt.Errorf("cudagreen: group set %d: group %d of %d", i, g, n)
			}
			if j, ok := owner[g]; ok {
				return fmt.Errorf("cudagreen: group %d is in sets %d and %d", g, j, i)
			}
			owner[g] = i
		}
	}
	return nil
}

// ClassGroups returns, for each class, the indices of the groups whose
// SMs all lie in it, in group order. groupSMs[i] holds the physical SMs
// of split group i, as [GroupSMs] reports them; a class is a set of
// physical SMs, such as the SMs that share an instruction cache, which
// the caller measured. ClassGroups fails if a group has no SMs, holds SMs
// of more than one class or of none, or if a class gets no group: then no
// union of groups is that class.
func ClassGroups(groupSMs [][]int, classes [][]int) ([][]int, error) {
	class := make(map[int]int)
	for c, sms := range classes {
		for _, sm := range sms {
			if d, ok := class[sm]; ok {
				return nil, fmt.Errorf("cudagreen: SM %d is in classes %d and %d", sm, d, c)
			}
			class[sm] = c
		}
	}
	sets := make([][]int, len(classes))
	for i, sms := range groupSMs {
		if len(sms) == 0 {
			return nil, fmt.Errorf("cudagreen: group %d has no SMs", i)
		}
		c, ok := class[sms[0]]
		for _, sm := range sms {
			d, in := class[sm]
			if !in {
				return nil, fmt.Errorf("cudagreen: group %d: SM %d is in no class", i, sm)
			}
			if d != c || !ok {
				return nil, fmt.Errorf("cudagreen: group %d holds SMs %v of classes %d and %d", i, sms, c, d)
			}
		}
		sets[c] = append(sets[c], i)
	}
	for c, set := range sets {
		if len(set) == 0 {
			return nil, fmt.Errorf("cudagreen: no group lies in class %d %v", c, classes[c])
		}
	}
	return sets, nil
}

// splitGroups splits the SMs of parent, such as the device's SM resource, into up to
// max groups of g's granule with g's flags, and fails unless each holds a
// granule.
func splitGroups(parent driver.DevResource, g Granularity, max int) ([]driver.DevResource, error) {
	groups := make([]driver.DevResource, max)
	n := uint32(max)
	if err := driver.DevSmResourceSplitByCount(&groups[0], &n, &parent, nil, splitFlags(g), uint32(g.Granule())); err != nil {
		return nil, fmt.Errorf("cudagreen: split %d SMs into %d groups of %d: %w", parent.Sm().SmCount, max, g.Granule(), err)
	}
	groups = groups[:n]
	for i := range groups {
		if c := int(groups[i].Sm().SmCount); c != g.Granule() {
			return nil, fmt.Errorf("cudagreen: group %d holds %d SMs, want %d", i, c, g.Granule())
		}
	}
	return groups, nil
}

// deviceGroups splits dev's SMs as [splitGroups] does, into groups of
// g's granule. It also returns the device's SM count.
func deviceGroups(dev driver.Device, g Granularity) ([]driver.DevResource, int, error) {
	root, err := dev.DevResource(driver.DevResourceTypeSm)
	if err != nil {
		return nil, 0, fmt.Errorf("cudagreen: device sm resource: %w", err)
	}
	total := int(root.Sm().SmCount)
	groups, err := splitGroups(root, g, total/g.Granule())
	return groups, total, err
}

// OpenGroups creates one green context, with a non-blocking stream, for
// each of sets: the indices of the split groups it combines, in the order
// cuDevSmResourceSplitByCount returns them for groups of g's granule with
// g's flags. A set need not be a contiguous run, as [Open]'s partitions
// are; this is how a partition takes the groups of one class that
// [ClassGroups] found. OpenGroups returns an error for an empty set, an
// index the split did not make, or an index in two sets, and checks that
// each green context reports its SM count.
//
// The returned Partitions' Plan has one [Partition] per set with its SM
// count; its Mask is empty, since its SMs are not a logical range, and its
// Spec is the zero Spec. [Partitions.Verify] checks a partition from the
// device as it does for [Open]. The caller must have called [driver.Init].
func OpenGroups(dev driver.Device, g Granularity, sets [][]int) (*Partitions, error) {
	if g.Min <= 0 || g.Alignment <= 0 {
		return nil, fmt.Errorf("cudagreen: bad granularity %+v", g)
	}
	if err := Supported(); err != nil {
		return nil, err
	}
	groups, total, err := deviceGroups(dev, g)
	if err != nil {
		return nil, err
	}
	if err := CheckGroupSets(sets, len(groups)); err != nil {
		return nil, err
	}
	plan := Plan{TotalSMs: total, Granularity: g, Unassigned: total}
	for _, set := range sets {
		n := len(set) * g.Granule()
		plan.Partitions = append(plan.Partitions, Partition{SMs: n, Clusters: n})
		plan.Unassigned -= n
	}
	return newPartitions(dev, plan, groups, sets)
}

// GroupSMs returns the physical SMs of each group the driver splits dev's
// SMs into, for groups of g's granule with g's flags: for each group, the
// SMs [SMProbePTX] ran on in a green context of that group alone, in
// ascending order. The driver does not report them.
func GroupSMs(dev driver.Device, g Granularity) ([][]int, error) {
	groups, _, err := deviceGroups(dev, g)
	if err != nil {
		return nil, err
	}
	sms := make([][]int, len(groups))
	for i := range groups {
		p, err := OpenGroups(dev, g, [][]int{{i}})
		if err != nil {
			return nil, err
		}
		s, err := p.Verify(0)
		if cerr := p.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			return nil, fmt.Errorf("cudagreen: group %d: %w", i, err)
		}
		for _, sm := range s.SMs {
			sms[i] = append(sms[i], int(sm))
		}
		slices.Sort(sms[i])
	}
	return sms, nil
}
