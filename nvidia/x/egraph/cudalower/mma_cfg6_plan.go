package cudalower

import (
	"fmt"
	"slices"
)

// MMACfg6RawProducer describes the NEW raw-route input operation. These are
// compile-time tensors, not authenticated live values, addresses or buffers.
// In particular, expert-sorted rows/offsets cannot supply RawTopKIDs.
type MMACfg6RawProducer struct {
	ABI                                             string
	OriginContractSHA256                            string
	Packing                                         string
	GlobalScaleMultiplier                           int
	Tokens, LocalStart                              int
	Hidden, RawTopKIDs, Packed, GlobalScales, Inter Tensor
}

// MMACfg6Plan is an UNMEASURED source candidate for a manual raw-route producer.
// Existing core extraction has no such producer registration; this is not
// e-graph search, runtime binding or a promoted dispatch choice.
type MMACfg6Plan struct {
	ABI, SourceSHA256, CoreIRStatus, Measurement string
	Tokens, LocalStart                           int
	Arguments                                    []string
}

// Plan checks a source-level exact raw producer and emits no native operations.
// A native harness must independently verify actual source/input/allocation,
// weight packing/content, outputs, library/context/graph and runtime facts.
func (g MMACfg6) Plan(p MMACfg6RawProducer) (MMACfg6Plan, error) {
	if err := g.check(); err != nil {
		return MMACfg6Plan{}, err
	}
	if p.ABI != g.Schedule.ABI || p.OriginContractSHA256 != "0ff942dc4e3b1e234d34e9b4c9e21bdcf17767784c38aadc57839d28a2d616e9" || p.Packing != MMACfg6PackingTag || p.GlobalScaleMultiplier != 256 || p.LocalStart != 0 {
		return MMACfg6Plan{}, fmt.Errorf("mma cfg6 plan: exact original raw-route producer contract required")
	}
	if _, err := g.SharedBytes(p.Tokens); err != nil {
		return MMACfg6Plan{}, err
	}
	inputs := []struct {
		t     Tensor
		d     DType
		shape []int
	}{
		{p.Hidden, BF16, []int{p.Tokens, 4096}},
		{p.RawTopKIDs, I32, []int{p.Tokens, 8}},
		{p.Packed, U8, []int{32, 256, 16, 4608}},
		{p.GlobalScales, F32, []int{32}},
		{p.Inter, BF16, []int{p.Tokens * 8, 4096}},
	}
	seen := map[string]bool{
		"original_M": true, "local_start": true, "actual_sms": true,
		"fresh_fit_per": true, "configured_bytes": true, "stream": true,
	}
	for _, item := range inputs {
		if !cIdent(item.t.Name) || seen[item.t.Name] || item.t.DType != item.d || !slices.Equal(item.t.Shape, item.shape) {
			return MMACfg6Plan{}, fmt.Errorf("mma cfg6 plan: raw tensor contract differs for %q", item.t.Name)
		}
		seen[item.t.Name] = true
	}
	source, err := g.SourceIdentity()
	if err != nil {
		return MMACfg6Plan{}, err
	}
	return MMACfg6Plan{ABI: g.Schedule.ABI, SourceSHA256: source, CoreIRStatus: "HOLD_NO_RAW_ROUTE_PRODUCER_REGISTERED", Measurement: "UNMEASURED", Tokens: p.Tokens, LocalStart: 0, Arguments: []string{p.Packed.Name, p.GlobalScales.Name, p.Hidden.Name, p.RawTopKIDs.Name, "original_M", "local_start", p.Inter.Name, "actual_sms", "fresh_fit_per", "configured_bytes", "stream"}}, nil
}
