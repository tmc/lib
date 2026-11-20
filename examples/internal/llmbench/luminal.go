package llmbench

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"time"
)

// LuminalConfig is the configuration a Luminal llm_chat benchmark report
// states for its process.
type LuminalConfig struct {
	Model             string `json:"model"`
	Repo              string `json:"repo"`
	Revision          string `json:"revision"`
	DType             string `json:"dtype"`           // reports before parameter_dtype
	ParameterDType    string `json:"parameter_dtype"` // weight storage
	ComputeDType      string `json:"compute_dtype"`
	InputTokens       int    `json:"input_tokens"`
	OutputTokens      int    `json:"output_tokens"`
	PrefillChunk      int    `json:"prefill_chunk"`
	SearchGenerations int    `json:"search_generations"`
	SearchPopulation  int    `json:"search_population"`
	IgnoreEOS         bool   `json:"ignore_eos"`
	// CompileSeconds is the compiler search time, reported but never
	// part of TTFT or TPOT.
	CompileSeconds float64 `json:"compile_seconds"`
}

type luminalReport struct {
	Model  string `json:"model"`
	Source struct {
		Repo     string `json:"repo"`
		Revision string `json:"revision"`
	} `json:"source"`
	DType             string  `json:"dtype"`
	ParameterDType    string  `json:"parameter_dtype"`
	ComputeDType      string  `json:"compute_dtype"`
	InputTokens       int     `json:"input_tokens"`
	OutputTokens      int     `json:"output_tokens"`
	PrefillChunk      int     `json:"prefill_chunk"`
	SearchGenerations int     `json:"search_generations"`
	SearchPopulation  int     `json:"search_population"`
	IgnoreEOS         bool    `json:"ignore_eos"`
	CompileSeconds    float64 `json:"compile_seconds"`
	PromptTokens      []int   `json:"prompt_tokens"`
	Runs              []struct {
		Warm               bool      `json:"warm"`
		EmissionTimestamps []float64 `json:"emission_timestamps_ms"`
		GeneratedTokens    []int     `json:"generated_tokens"`
	} `json:"runs"`
}

// ParseLuminal reads the JSON report written by Luminal's llm_chat
// benchmark example (its --report flag) and returns the warm runs as a
// Process with arm "luminal". Cold runs are dropped: they include lazy
// kernel compilation. Fields the report adds in later versions are
// ignored; fields this package uses must be present and valid.
func ParseLuminal(r io.Reader) (*Process, *LuminalConfig, error) {
	var rep luminalReport
	if err := json.NewDecoder(r).Decode(&rep); err != nil {
		return nil, nil, fmt.Errorf("parse luminal report: %w", err)
	}
	if len(rep.PromptTokens) == 0 {
		return nil, nil, errors.New("parse luminal report: no prompt_tokens")
	}
	p := &Process{Arm: "luminal", Prompt: rep.PromptTokens}
	for i, run := range rep.Runs {
		if !run.Warm {
			continue
		}
		em := make([]time.Duration, len(run.EmissionTimestamps))
		for j, ms := range run.EmissionTimestamps {
			if math.IsNaN(ms) || math.IsInf(ms, 0) || ms < 0 {
				return nil, nil, fmt.Errorf("parse luminal report: run %d: emission %d is %v ms", i, j, ms)
			}
			em[j] = time.Duration(math.Round(ms * float64(time.Millisecond)))
		}
		p.Warm = append(p.Warm, Run{Emissions: em, Tokens: run.GeneratedTokens})
	}
	if err := p.Validate(); err != nil {
		return nil, nil, fmt.Errorf("parse luminal report: %w", err)
	}
	if rep.OutputTokens != 0 && len(p.Warm[0].Tokens) != rep.OutputTokens {
		return nil, nil, fmt.Errorf("parse luminal report: %d tokens per run, report states output_tokens %d", len(p.Warm[0].Tokens), rep.OutputTokens)
	}
	cfg := &LuminalConfig{
		Model:             rep.Model,
		Repo:              rep.Source.Repo,
		Revision:          rep.Source.Revision,
		DType:             rep.DType,
		ParameterDType:    rep.ParameterDType,
		ComputeDType:      rep.ComputeDType,
		InputTokens:       rep.InputTokens,
		OutputTokens:      rep.OutputTokens,
		PrefillChunk:      rep.PrefillChunk,
		SearchGenerations: rep.SearchGenerations,
		SearchPopulation:  rep.SearchPopulation,
		IgnoreEOS:         rep.IgnoreEOS,
		CompileSeconds:    rep.CompileSeconds,
	}
	return p, cfg, nil
}
