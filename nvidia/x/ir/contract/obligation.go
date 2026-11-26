package contract

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

// Site names a zero-based Tile IR operation or a zero-based PTX instruction.
type Site struct {
	IROp     *int   `json:"ir_op,omitempty"`
	PTXEntry string `json:"ptx_entry,omitempty"`
	PC       *int   `json:"pc,omitempty"`
}

func (s Site) valid(entry string) bool {
	if s.IROp != nil {
		return *s.IROp >= 0 && s.PTXEntry == "" && s.PC == nil
	}
	return s.PTXEntry == entry && s.PC != nil && *s.PC >= 0
}

// Assumption records a premise whose truth is supplied by the caller.
type Assumption struct {
	ID           string           `json:"id"`
	Kind         string           `json:"kind"`
	Params       AssumptionParams `json:"params"`
	Sites        []Site           `json:"sites,omitempty"`
	Target       string           `json:"target"`
	Rationale    string           `json:"rationale"`
	EvidenceRefs []string         `json:"evidence_refs,omitempty"`
}

// AssumptionParams contains the parameters for the selected assumption kind.
type AssumptionParams struct {
	MaxPollCount uint64 `json:"max_poll_count,omitempty"`
	Barrier      string `json:"barrier,omitempty"`
	Phase        *uint8 `json:"phase,omitempty"`
	ResidentCTAs uint32 `json:"resident_ctas,omitempty"`
}

// Obligation specifies the sites and premises for one contract requirement.
type Obligation struct {
	ID            string         `json:"id"`
	Kind          string         `json:"kind"`
	AssumptionIDs []string       `json:"assumption_ids,omitempty"`
	SyncOrder     *SyncOrder     `json:"sync_order,omitempty"`
	MBarrierPhase *MBarrierPhase `json:"mbarrier_phase,omitempty"`
	CTAResidency  *CTAResidency  `json:"cta_residency,omitempty"`
}

// SyncOrder describes a release/acquire pair in one scope and proxy.
type SyncOrder struct {
	Producer Site   `json:"producer"`
	Consumer Site   `json:"consumer"`
	Scope    string `json:"scope"`
	Proxy    string `json:"proxy"`
}

// MBarrierPhase describes the first phase of a linear CTA barrier protocol.
type MBarrierPhase struct {
	Init     Site   `json:"init"`
	Arrive   Site   `json:"arrive"`
	Wait     Site   `json:"wait"`
	Barrier  string `json:"barrier"`
	Scope    string `json:"scope"`
	Phase    uint8  `json:"phase"`
	Arrivals uint32 `json:"arrivals"`
	TxBytes  uint32 `json:"tx_bytes"`
}

// CTAWait records the dependency of one physical CTA on another.
type CTAWait struct {
	Waiter   uint32 `json:"waiter"`
	Producer uint32 `json:"producer"`
}

// CTAResidency describes the wait dependencies and guaranteed resident prefix.
// The prefix is a modeled launch premise. It must come from a launch guarantee.
type CTAResidency struct {
	CTAs           uint32    `json:"ctas"`
	ResidentPrefix uint32    `json:"resident_prefix"`
	Waits          []CTAWait `json:"waits"`
}

// CanonicalDigest binds the complete contract, with ID-indexed records ordered
// by ID. Lists that describe program or launch order retain their order.
func (c LaunchContract) CanonicalDigest() (string, error) {
	if err := c.Validate(); err != nil {
		return "", err
	}
	c.Assumptions = slices.Clone(c.Assumptions)
	c.Obligations = slices.Clone(c.Obligations)
	slices.SortFunc(c.Assumptions, func(a, b Assumption) int { return strings.Compare(a.ID, b.ID) })
	slices.SortFunc(c.Obligations, func(a, b Obligation) int { return strings.Compare(a.ID, b.ID) })
	for i := range c.Obligations {
		ids := slices.Clone(c.Obligations[i].AssumptionIDs)
		slices.Sort(ids)
		c.Obligations[i].AssumptionIDs = ids
	}
	b, err := json.Marshal(c)
	if err != nil {
		return "", err
	}
	return SHA256Hex(b), nil
}

func (c LaunchContract) validateObligations() error {
	assumptions := make(map[string]Assumption)
	for _, a := range c.Assumptions {
		if a.ID == "" || assumptions[a.ID].ID != "" || a.Target != c.TargetArch || strings.TrimSpace(a.Rationale) == "" {
			return fmt.Errorf("contract: invalid or duplicate assumption %q", a.ID)
		}
		p := a.Params
		ok := false
		switch a.Kind {
		case "extension_fairness":
			ok = p == (AssumptionParams{})
		case "poll_read_bound":
			ok = p.MaxPollCount > 0 && p.Barrier == "" && p.Phase == nil && p.ResidentCTAs == 0 && len(a.Sites) > 0
		case "poll_agreement":
			ok = p.MaxPollCount == 0 && p.Barrier != "" && p.Phase != nil && *p.Phase <= 1 && p.ResidentCTAs == 0 && len(a.Sites) > 0
		case "required_coresidency":
			ok = p.MaxPollCount == 0 && p.Barrier == "" && p.Phase == nil && p.ResidentCTAs > 0
		}
		if !ok {
			return fmt.Errorf("contract: invalid assumption %q parameters for %q", a.ID, a.Kind)
		}
		for _, s := range a.Sites {
			if !s.valid(c.KernelName) {
				return fmt.Errorf("contract: assumption %q has invalid site", a.ID)
			}
		}
		assumptions[a.ID] = a
	}
	seen := make(map[string]bool)
	for _, o := range c.Obligations {
		if o.ID == "" || seen[o.ID] {
			return fmt.Errorf("contract: invalid or duplicate obligation %q", o.ID)
		}
		seen[o.ID] = true
		selected := make(map[string]bool)
		var resident uint32
		for _, id := range o.AssumptionIDs {
			a, ok := assumptions[id]
			if !ok || selected[id] {
				return fmt.Errorf("contract: obligation %q has unknown or duplicate assumption %q", o.ID, id)
			}
			selected[id] = true
			if a.Kind == "required_coresidency" {
				resident = max(resident, a.Params.ResidentCTAs)
			}
		}
		valid := false
		switch o.Kind {
		case "sync_order":
			s := o.SyncOrder
			valid = s != nil && o.MBarrierPhase == nil && o.CTAResidency == nil &&
				s.Producer.valid(c.KernelName) && s.Consumer.valid(c.KernelName) &&
				s.Proxy == "generic" && (s.Scope == "cta" || s.Scope == "cluster" || s.Scope == "gpu" || s.Scope == "sys")
		case "mbarrier_phase":
			s := o.MBarrierPhase
			valid = s != nil && o.SyncOrder == nil && o.CTAResidency == nil &&
				s.Init.valid(c.KernelName) && s.Arrive.valid(c.KernelName) && s.Wait.valid(c.KernelName) &&
				s.Barrier != "" && (s.Scope == "cta" || s.Scope == "cluster") && s.Phase <= 1 &&
				s.Arrivals > 0 && s.Arrivals <= (1<<20)-1 && s.TxBytes <= (1<<20)-1
		case "cta_residency":
			s := o.CTAResidency
			if s != nil && o.SyncOrder == nil && o.MBarrierPhase == nil {
				if err := s.validate(resident); err != nil {
					return fmt.Errorf("contract: obligation %q: %w", o.ID, err)
				}
				valid = true
			}
		}
		if !valid {
			return fmt.Errorf("contract: invalid obligation %q for %q", o.ID, o.Kind)
		}
	}
	return nil
}

func (s CTAResidency) validate(premise uint32) error {
	if s.CTAs == 0 || s.ResidentPrefix > s.CTAs || premise > s.CTAs {
		return fmt.Errorf("invalid CTA counts")
	}
	if s.ResidentPrefix > premise && len(s.Waits) != 0 {
		return fmt.Errorf("resident prefix requires an explicit coresidency premise")
	}
	resident := premise
	waiting := make(map[uint32]int)
	dependents := make(map[uint32][]uint32)
	for _, w := range s.Waits {
		if w.Waiter >= s.CTAs || w.Producer >= s.CTAs || w.Waiter == w.Producer {
			return fmt.Errorf("invalid CTA dependency %+v", w)
		}
		if w.Producer >= resident {
			return fmt.Errorf("producer CTA %d has no residency guarantee", w.Producer)
		}
		waiting[w.Waiter]++
		dependents[w.Producer] = append(dependents[w.Producer], w.Waiter)
	}
	var ready []uint32
	for producer := range dependents {
		if waiting[producer] == 0 {
			ready = append(ready, producer)
		}
	}
	removed := 0
	for len(ready) > 0 {
		i := ready[len(ready)-1]
		ready = ready[:len(ready)-1]
		for _, waiter := range dependents[i] {
			removed++
			waiting[waiter]--
			if waiting[waiter] == 0 {
				ready = append(ready, waiter)
			}
		}
	}
	if removed != len(s.Waits) {
		return fmt.Errorf("circular CTA wait dependencies")
	}
	return nil
}
