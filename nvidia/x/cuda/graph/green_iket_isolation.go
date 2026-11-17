package graph

import (
	"errors"
	"fmt"
	"slices"

	cudaprofile "github.com/tmc/lib/nvidia/x/obs/iket/ring"
)

// Contains reports whether m includes SM index sm.
func (m Mask) Contains(sm uint32) bool {
	if sm >= MaxSMs {
		return false
	}
	return m[sm/64]&(1<<(sm%64)) != 0
}

// GreenIsolationRule binds a [cudaprofile.Event] ID (and its IKET region name)
// to a named green-context partition and the hardware %smid set permitted for
// that partition. The allowed set is the union of AllowedSMs and AllowedMask.
type GreenIsolationRule struct {
	Partition   string
	Region      string
	AllowedSMs  []uint32
	AllowedMask Mask
}

// SMIsolationViolation reports a trace event whose hardware %smid (SM) fell
// outside the allowed SM set of its green-context partition.
type SMIsolationViolation struct {
	Partition  string
	Region     string
	ID         uint16
	SM         uint32
	AllowedSMs []uint32
	Block      uint32
	Warp       uint16
	Start      uint64
	End        uint64
}

// String formats v with the offending SM, partition, region, block, and warp.
func (v SMIsolationViolation) String() string {
	region := v.Region
	if region == "" {
		region = fmt.Sprintf("id_%d", v.ID)
	}
	return fmt.Sprintf("partition %q region %q (id=%d) block=%d warp=%d executed on SM %d outside allowed SMs %v",
		v.Partition, region, v.ID, v.Block, v.Warp, v.SM, v.AllowedSMs)
}

// SMIsolationReport records the hardware %smid sets observed per workload
// partition in a [cudaprofile.Trace], any SMs shared across partitions, any
// per-partition allowed-SM violations, and whether the partitions are strictly
// SM-isolated.
type SMIsolationReport struct {
	PartitionSMs     map[string][]uint32
	SharedSMs        []uint32
	Violations       []SMIsolationViolation
	StrictlyIsolated bool
}

// VerifyGreenContextSMIsolation groups observed Event.SM (%smid) values in
// trace by partition name (idPartitions[ev.ID]), sorts and deduplicates each
// partition's SM set, identifies any SMs shared by two or more partitions in
// SharedSMs, and reports whether all observed partitions are strictly SM-disjoint.
func VerifyGreenContextSMIsolation(trace *cudaprofile.Trace, idPartitions map[uint16]string) (*SMIsolationReport, error) {
	if trace == nil {
		return nil, errors.New("cudagreen: nil trace")
	}
	if len(trace.Events) == 0 {
		return nil, errors.New("cudagreen: empty trace events")
	}
	if len(idPartitions) == 0 {
		return nil, errors.New("cudagreen: empty idPartitions map")
	}

	partitionSMs := make(map[string][]uint32)
	for _, ev := range trace.Events {
		part, ok := idPartitions[ev.ID]
		if !ok || part == "" {
			continue
		}
		partitionSMs[part] = append(partitionSMs[part], ev.SM)
	}
	if len(partitionSMs) == 0 {
		return nil, errors.New("cudagreen: no trace events matched idPartitions")
	}

	shared := finalizePartitionSMs(partitionSMs)
	return &SMIsolationReport{
		PartitionSMs:     partitionSMs,
		SharedSMs:        shared,
		StrictlyIsolated: len(shared) == 0,
	}, nil
}

// CheckGreenIsolation verifies that every event in trace maps to a rule in
// rules and executed on an SM inside that rule's allowed SM set (the union of
// AllowedSMs and AllowedMask). It fails closed by returning an error on empty
// or unmapped inputs and reporting an [SMIsolationViolation] for every event
// whose hardware %smid is outside its partition's allowed SMs.
func CheckGreenIsolation(trace *cudaprofile.Trace, rules map[uint16]GreenIsolationRule) (*SMIsolationReport, []SMIsolationViolation, error) {
	if trace == nil {
		return nil, nil, errors.New("cudagreen: nil trace")
	}
	if len(trace.Events) == 0 {
		return nil, nil, errors.New("cudagreen: empty trace events")
	}
	if len(rules) == 0 {
		return nil, nil, errors.New("cudagreen: empty isolation rules")
	}

	allowedByID := make(map[uint16][]uint32, len(rules))
	for id, rule := range rules {
		if rule.Partition == "" {
			return nil, nil, fmt.Errorf("cudagreen: rule for id %d has empty partition", id)
		}
		allowed := allowedSMList(rule)
		if len(allowed) == 0 {
			return nil, nil, fmt.Errorf("cudagreen: partition %q (id %d) has empty allowed SM set", rule.Partition, id)
		}
		allowedByID[id] = allowed
	}

	partitionSMs := make(map[string][]uint32)
	var violations []SMIsolationViolation
	for _, ev := range trace.Events {
		rule, ok := rules[ev.ID]
		if !ok {
			return nil, nil, fmt.Errorf("cudagreen: event id %d (SM %d, block %d, warp %d) has no isolation rule", ev.ID, ev.SM, ev.Block, ev.Warp)
		}
		partitionSMs[rule.Partition] = append(partitionSMs[rule.Partition], ev.SM)
		allowed := allowedByID[ev.ID]
		if _, ok := slices.BinarySearch(allowed, ev.SM); !ok {
			region := rule.Region
			if region == "" {
				region = fmt.Sprintf("id_%d", ev.ID)
			}
			violations = append(violations, SMIsolationViolation{
				Partition:  rule.Partition,
				Region:     region,
				ID:         ev.ID,
				SM:         ev.SM,
				AllowedSMs: allowed,
				Block:      ev.Block,
				Warp:       ev.Warp,
				Start:      ev.Start,
				End:        ev.End,
			})
		}
	}

	shared := finalizePartitionSMs(partitionSMs)
	rep := &SMIsolationReport{
		PartitionSMs:     partitionSMs,
		SharedSMs:        shared,
		Violations:       violations,
		StrictlyIsolated: len(shared) == 0 && len(violations) == 0,
	}
	return rep, violations, nil
}

func allowedSMList(r GreenIsolationRule) []uint32 {
	var out []uint32
	out = append(out, r.AllowedSMs...)
	for sm := uint32(0); sm < MaxSMs; sm++ {
		if r.AllowedMask.Contains(sm) {
			out = append(out, sm)
		}
	}
	slices.Sort(out)
	return slices.Compact(out)
}

func finalizePartitionSMs(partitionSMs map[string][]uint32) []uint32 {
	smPartitions := make(map[uint32]int)
	for part, sms := range partitionSMs {
		slices.Sort(sms)
		dedup := slices.Compact(sms)
		partitionSMs[part] = dedup
		for _, sm := range dedup {
			smPartitions[sm]++
		}
	}
	shared := make([]uint32, 0)
	for sm, count := range smPartitions {
		if count >= 2 {
			shared = append(shared, sm)
		}
	}
	slices.Sort(shared)
	return shared
}
