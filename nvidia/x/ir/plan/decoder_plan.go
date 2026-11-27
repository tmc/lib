package plan

import (
	"fmt"

	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
)

// DecoderPlan identifies physical layers and their execution visits in order.
// The plan does not bind checkpoint tensors or allocate per-visit cache state.
type DecoderPlan struct {
	Layers []DecoderLayerPlan `json:"layers"`
	Visits []DecoderVisit     `json:"visits"`
}

// DecoderLayerPlan records the available lowering for one physical layer.
// Unsupported is set when the current layer compiler cannot honor its facts.
type DecoderLayerPlan struct {
	ABI         DecoderLayerABI `json:"abi"`
	Layer       int             `json:"layer"`
	Config      *ArchConfig     `json:"config,omitempty"`
	Unsupported string          `json:"unsupported,omitempty"`
}

// DecoderLayerABI holds model storage and position semantics independently
// of the legacy architecture serialization. The strings use graph.Model's
// storage format names.
type DecoderLayerABI struct {
	Weights string           `json:"weights"`
	KVCache string           `json:"kv_cache"`
	RoPE    *modelfacts.RoPE `json:"rope"`
	State   DecoderStateABI  `json:"state"`
}

// DecoderVisit identifies a physical layer's execution in the schedule.
// StateSlot identifies mutable cache state independently of shared layer code.
type DecoderVisit struct {
	Index      int `json:"index"`
	Layer      int `json:"layer"`
	Occurrence int `json:"occurrence"`
	StateSlot  int `json:"state_slot"`
}

// DecoderPlanFromFacts plans individual layers without requiring them to
// share one configuration. A nil visitLayers uses Model.Visits when present
// and otherwise visits each physical layer once in order. An explicit
// visitLayers sequence is accepted only when Model.Visits is empty and may
// refer to the same physical layer repeatedly.
func DecoderPlanFromFacts(m *modelfacts.Model, visitLayers []int) (*DecoderPlan, error) {
	if m == nil {
		return nil, fmt.Errorf("decoder plan: no model facts")
	}
	if err := m.Validate(); err != nil {
		return nil, fmt.Errorf("decoder plan: %w", err)
	}
	if len(m.Visits) != 0 && visitLayers != nil {
		return nil, fmt.Errorf("decoder plan: visitLayers conflicts with explicit model visits")
	}
	visits := m.Visits
	if len(visits) == 0 {
		if visitLayers == nil {
			visitLayers = make([]int, len(m.Layers))
			for i := range visitLayers {
				visitLayers[i] = i
			}
		}
		visits = make([]modelfacts.Visit, len(visitLayers))
		for i, layer := range visitLayers {
			visits[i] = modelfacts.Visit{Ordinal: i, Layer: layer, KVSlot: i}
		}
	}
	if len(visits) == 0 {
		return nil, fmt.Errorf("decoder plan: no visits")
	}
	p := &DecoderPlan{
		Layers: make([]DecoderLayerPlan, len(m.Layers)),
		Visits: make([]DecoderVisit, len(visits)),
	}
	counts := make([]int, len(m.Layers))
	for i, v := range visits {
		if v.Layer < 0 || v.Layer >= len(m.Layers) {
			return nil, fmt.Errorf("decoder plan: visit %d selects layer %d outside [0, %d)", i, v.Layer, len(m.Layers))
		}
		p.Visits[i] = DecoderVisit{Index: v.Ordinal, Layer: v.Layer, Occurrence: counts[v.Layer], StateSlot: v.KVSlot}
		counts[v.Layer]++
	}
	for i, l := range m.Layers {
		p.Layers[i].Layer = i
		var rope *modelfacts.RoPE
		if l.RoPE != nil {
			r := *l.RoPE
			if r.Scaling != nil {
				scaling := *r.Scaling
				r.Scaling = &scaling
			}
			rope = &r
		}
		state, err := stateABI(m, l)
		if err != nil {
			return nil, fmt.Errorf("decoder plan: layer %d: %w", i, err)
		}
		p.Layers[i].ABI = DecoderLayerABI{Weights: m.Weights, KVCache: m.KVCache, RoPE: rope, State: state}
		layer := *m
		layer.Layers = []modelfacts.Layer{l}
		layer.Visits = nil
		cfg, err := ArchConfigFromFacts(&layer)
		if err != nil {
			p.Layers[i].Unsupported = err.Error()
			continue
		}
		p.Layers[i].Config = &cfg
	}
	return p, nil
}

// CheckDecoderPlan verifies that the planned visits can be lowered with the
// current complete decoder semantics. The layer-only compiler does not apply
// RoPE and is therefore insufficient for any supported attention facts today.
func CheckDecoderPlan(p *DecoderPlan) error {
	if err := checkDecoderVisits(p); err != nil {
		return fmt.Errorf("check decoder plan: %w", err)
	}
	for i, v := range p.Visits {
		l := p.Layers[v.Layer]
		if l.Config == nil || l.Unsupported != "" {
			return fmt.Errorf("check decoder plan: visit %d layer %d unsupported: %s", i, v.Layer, l.Unsupported)
		}
	}
	v := p.Visits[0]
	i := v.Index
	abi := p.Layers[v.Layer].ABI
	if abi.Weights != "bf16" && abi.Weights != "nvfp4" {
		return fmt.Errorf("check decoder plan: visit %d layer %d: weights format %q unsupported", i, v.Layer, abi.Weights)
	}
	if abi.KVCache != "e4m3" {
		return fmt.Errorf("check decoder plan: visit %d layer %d: cache format %q unsupported; attention requires e4m3", i, v.Layer, abi.KVCache)
	}
	return fmt.Errorf("check decoder plan: visit %d layer %d: RoPE lowering unavailable", i, v.Layer)
}

// checkDecoderVisits rejects forged ordinals, occurrences and shared slots
// independently of the physical layer capability checks.
func checkDecoderVisits(p *DecoderPlan) error {
	if p == nil || len(p.Visits) == 0 {
		return fmt.Errorf("no visits")
	}
	counts := make([]int, len(p.Layers))
	slots := make(map[int]bool, len(p.Visits))
	for i, v := range p.Visits {
		if v.Index != i || v.StateSlot < 0 || slots[v.StateSlot] || v.Layer < 0 || v.Layer >= len(p.Layers) ||
			v.Occurrence != counts[v.Layer] || p.Layers[v.Layer].Layer != v.Layer {
			return fmt.Errorf("invalid visit %+v", v)
		}
		counts[v.Layer]++
		slots[v.StateSlot] = true
	}
	return nil
}
