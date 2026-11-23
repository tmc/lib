// SPDX-License-Identifier: Apache-2.0

package router

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
)

// Tier describes one candidate model tier in a routing policy.
type Tier struct {
	Name           string  `json:"name"`
	Model          string  `json:"model"`
	MinComplexity  float64 `json:"min_complexity"`
	InputUSDPer1M  float64 `json:"input_usd_per_1m"`
	OutputUSDPer1M float64 `json:"output_usd_per_1m"`
}

func (t Tier) costUSD(promptTokens, completionTokens int) float64 {
	if promptTokens < 0 {
		promptTokens = 0
	}
	if completionTokens < 0 {
		completionTokens = 0
	}
	return (float64(promptTokens)*t.InputUSDPer1M + float64(completionTokens)*t.OutputUSDPer1M) / 1e6
}

// Policy configures the ordered complexity tiers and cost baseline for a [Router].
type Policy struct {
	Tiers        []Tier `json:"tiers"`
	BaselineTier string `json:"baseline_tier,omitempty"`
}

// Validate checks that the policy has at least two uniquely named tiers with
// strictly increasing finite MinComplexity thresholds starting at 0, non-negative
// finite pricing, and a valid BaselineTier (defaulting to the highest tier when empty).
func (p Policy) Validate() error {
	if len(p.Tiers) < 2 {
		return errors.New("router: policy requires at least 2 tiers")
	}
	seen := make(map[string]struct{}, len(p.Tiers))
	for i, t := range p.Tiers {
		if strings.TrimSpace(t.Name) == "" {
			return fmt.Errorf("router: tier %d has empty name", i)
		}
		if strings.TrimSpace(t.Model) == "" {
			return fmt.Errorf("router: tier %q has empty model", t.Name)
		}
		if _, dup := seen[t.Name]; dup {
			return fmt.Errorf("router: duplicate tier name %q", t.Name)
		}
		seen[t.Name] = struct{}{}

		if math.IsNaN(t.MinComplexity) || math.IsInf(t.MinComplexity, 0) {
			return fmt.Errorf("router: tier %q has non-finite min complexity", t.Name)
		}
		if t.MinComplexity < 0 || t.MinComplexity > 1 {
			return fmt.Errorf("router: tier %q min complexity %v out of [0, 1]", t.Name, t.MinComplexity)
		}
		if i == 0 && t.MinComplexity != 0 {
			return fmt.Errorf("router: first tier %q must start at min complexity 0, got %v", t.Name, t.MinComplexity)
		}
		if i > 0 && t.MinComplexity <= p.Tiers[i-1].MinComplexity {
			return fmt.Errorf("router: tier %q min complexity %v must exceed previous tier %v", t.Name, t.MinComplexity, p.Tiers[i-1].MinComplexity)
		}
		if math.IsNaN(t.InputUSDPer1M) || math.IsInf(t.InputUSDPer1M, 0) || t.InputUSDPer1M < 0 {
			return fmt.Errorf("router: tier %q has invalid input price %v", t.Name, t.InputUSDPer1M)
		}
		if math.IsNaN(t.OutputUSDPer1M) || math.IsInf(t.OutputUSDPer1M, 0) || t.OutputUSDPer1M < 0 {
			return fmt.Errorf("router: tier %q has invalid output price %v", t.Name, t.OutputUSDPer1M)
		}
	}
	if p.BaselineTier != "" {
		if _, ok := seen[p.BaselineTier]; !ok {
			return fmt.Errorf("router: baseline tier %q not found in policy", p.BaselineTier)
		}
	}
	return nil
}

// Decision describes the tier selected for a request and the features that drove it.
type Decision struct {
	Tier       Tier     `json:"tier"`
	Features   Features `json:"features"`
	Overridden bool     `json:"overridden"`
	Escalated  bool     `json:"escalated"`
}

// Escalator decides whether a non-streaming response from a lower tier should
// be transparently retried on the next higher tier.
type Escalator interface {
	ShouldEscalate(respBody []byte) bool
}

// DefaultRefusalEscalator detects low-confidence, refusal, or inability signals
// in chat completion responses so the proxy can automatically escalate to a
// higher-capability tier. Its zero value uses the built-in phrase list.
type DefaultRefusalEscalator struct {
	// Phrases overrides the default refusal substrings when non-empty.
	Phrases []string
}

var defaultRefusalPhrases = []string{
	"i cannot solve",
	"i can't solve",
	"unable to solve",
	"i cannot answer",
	"i can't answer",
	"unable to answer",
	"i do not know",
	"i don't know",
	"i am not sure",
	"i'm not sure",
	"i am unsure",
	"i'm unsure",
	"not confident",
	"low confidence",
	"too complex for me",
	"beyond my capabilities",
	"beyond my ability",
	"cannot reliably",
	"unable to determine",
	"cannot determine",
	"can't determine",
	"i cannot complete",
	"unable to complete",
	"i cannot verify",
	"i cannot prove",
	"sorry, i cannot",
	"sorry, i can't",
	"i'm afraid i cannot",
	"as an ai, i cannot",
}

// ShouldEscalate reports whether respBody contains a refusal or low-confidence signal.
func (e DefaultRefusalEscalator) ShouldEscalate(respBody []byte) bool {
	text := extractAssistantText(respBody)
	if text == "" {
		return false
	}
	lower := strings.ToLower(text)
	phrases := e.Phrases
	if len(phrases) == 0 {
		phrases = defaultRefusalPhrases
	}
	for _, p := range phrases {
		if p != "" && strings.Contains(lower, strings.ToLower(p)) {
			return true
		}
	}
	return false
}

func extractAssistantText(respBody []byte) string {
	trimmed := strings.TrimSpace(string(respBody))
	if trimmed == "" {
		return ""
	}
	var env struct {
		Choices []struct {
			Text    string `json:"text"`
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Content string `json:"content"`
	}
	if err := json.Unmarshal(respBody, &env); err == nil {
		if len(env.Choices) > 0 {
			var b strings.Builder
			for _, ch := range env.Choices {
				if ch.Message.Content != "" {
					if b.Len() > 0 {
						b.WriteByte('\n')
					}
					b.WriteString(ch.Message.Content)
				} else if ch.Text != "" {
					if b.Len() > 0 {
						b.WriteByte('\n')
					}
					b.WriteString(ch.Text)
				}
			}
			return b.String()
		}
		if env.Content != "" {
			return env.Content
		}
		return ""
	}
	return trimmed
}

// Stats holds an immutable snapshot of routing volume and cost accounting.
type Stats struct {
	TotalRequests    uint64            `json:"total_requests"`
	Escalations      uint64            `json:"escalations"`
	TierCounts       map[string]uint64 `json:"tier_counts"`
	EstimatedCostUSD float64           `json:"estimated_cost_usd"`
	BaselineCostUSD  float64           `json:"baseline_cost_usd"`
	SavingsPct       float64           `json:"savings_pct"`
}

// Router scores prompts, selects model tiers, and tracks cost savings.
// It is safe for concurrent use by multiple goroutines.
type Router struct {
	policy    Policy
	tiers     []Tier
	tierIndex map[string]int
	baseline  Tier
	scorer    Scorer

	mu               sync.Mutex
	totalRequests    uint64
	escalations      uint64
	tierCounts       map[string]uint64
	estimatedCostUSD float64
	baselineCostUSD  float64
}

// NewRouter creates a Router with the given policy and scorer. If scorer is nil,
// [EntropyScorer] is used.
func NewRouter(policy Policy, scorer Scorer) (*Router, error) {
	if err := policy.Validate(); err != nil {
		return nil, err
	}
	if scorer == nil {
		scorer = EntropyScorer{}
	}
	tiers := make([]Tier, len(policy.Tiers))
	copy(tiers, policy.Tiers)

	tierIndex := make(map[string]int, len(tiers))
	tierCounts := make(map[string]uint64, len(tiers))
	for i, t := range tiers {
		tierIndex[t.Name] = i
		tierCounts[t.Name] = 0
	}

	baselineName := policy.BaselineTier
	if baselineName == "" {
		baselineName = tiers[len(tiers)-1].Name
	}
	baseline := tiers[tierIndex[baselineName]]

	policyCopy := Policy{
		Tiers:        tiers,
		BaselineTier: baselineName,
	}

	return &Router{
		policy:     policyCopy,
		tiers:      tiers,
		tierIndex:  tierIndex,
		baseline:   baseline,
		scorer:     scorer,
		tierCounts: tierCounts,
	}, nil
}

// Policy returns a copy of the router's validated policy.
func (r *Router) Policy() Policy {
	tiers := make([]Tier, len(r.tiers))
	copy(tiers, r.tiers)
	return Policy{
		Tiers:        tiers,
		BaselineTier: r.baseline.Name,
	}
}

// NextTier returns the next higher-complexity tier above tierName, if one exists.
func (r *Router) NextTier(tierName string) (Tier, bool) {
	idx, ok := r.tierIndex[tierName]
	if !ok || idx+1 >= len(r.tiers) {
		return Tier{}, false
	}
	return r.tiers[idx+1], true
}

// Route evaluates messages and returns the chosen tier. When overrideTier is
// non-empty, it selects that named tier directly or returns an error if unknown.
func (r *Router) Route(messages []Message, overrideTier string) (Decision, error) {
	feat := r.scorer.Score(messages)
	feat.Complexity = clamp01(feat.Complexity)

	if overrideTier != "" {
		idx, ok := r.tierIndex[overrideTier]
		if !ok {
			return Decision{}, fmt.Errorf("router: unknown tier %q", overrideTier)
		}
		return Decision{
			Tier:       r.tiers[idx],
			Features:   feat,
			Overridden: true,
		}, nil
	}

	chosen := r.tiers[0]
	for _, t := range r.tiers {
		if feat.Complexity >= t.MinComplexity {
			chosen = t
		} else {
			break
		}
	}
	return Decision{
		Tier:     chosen,
		Features: feat,
	}, nil
}

// RecordUsage records token usage for a single completed request on tierName.
// Baseline cost is computed against the policy's baseline tier for the same tokens.
func (r *Router) RecordUsage(tierName string, promptTokens, completionTokens int, escalated bool) {
	idx, ok := r.tierIndex[tierName]
	if !ok {
		return
	}
	tier := r.tiers[idx]
	actual := tier.costUSD(promptTokens, completionTokens)
	base := r.baseline.costUSD(promptTokens, completionTokens)

	r.mu.Lock()
	r.totalRequests++
	if escalated {
		r.escalations++
	}
	r.tierCounts[tierName]++
	r.estimatedCostUSD += actual
	r.baselineCostUSD += base
	r.mu.Unlock()
}

// RecordEscalation records a single user request that initially ran on
// initialTier and transparently escalated to finalTier. Both calls' token costs
// are added to EstimatedCostUSD, while BaselineCostUSD accounts for one direct
// call on the baseline tier.
func (r *Router) RecordEscalation(initialTier string, initialPromptTokens, initialCompletionTokens int, finalTier string, finalPromptTokens, finalCompletionTokens int) {
	i1, ok1 := r.tierIndex[initialTier]
	i2, ok2 := r.tierIndex[finalTier]
	if !ok1 || !ok2 {
		return
	}
	actual := r.tiers[i1].costUSD(initialPromptTokens, initialCompletionTokens) +
		r.tiers[i2].costUSD(finalPromptTokens, finalCompletionTokens)
	base := r.baseline.costUSD(finalPromptTokens, finalCompletionTokens)

	r.mu.Lock()
	r.totalRequests++
	r.escalations++
	r.tierCounts[finalTier]++
	r.estimatedCostUSD += actual
	r.baselineCostUSD += base
	r.mu.Unlock()
}

// Stats returns a point-in-time snapshot of routing counts and cost savings.
func (r *Router) Stats() Stats {
	r.mu.Lock()
	counts := make(map[string]uint64, len(r.tierCounts))
	for k, v := range r.tierCounts {
		counts[k] = v
	}
	total := r.totalRequests
	esc := r.escalations
	est := r.estimatedCostUSD
	base := r.baselineCostUSD
	r.mu.Unlock()

	var savings float64
	if base > 0 {
		savings = ((base - est) / base) * 100
	}
	return Stats{
		TotalRequests:    total,
		Escalations:      esc,
		TierCounts:       counts,
		EstimatedCostUSD: est,
		BaselineCostUSD:  base,
		SavingsPct:       savings,
	}
}
