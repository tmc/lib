package advise

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"sort"

	"github.com/tmc/lib/nvidia/x/obs/tracedb"
)

// BoundClass classifies the primary execution bottleneck regime of a finding.
type BoundClass string

const (
	BoundMemory    BoundClass = "memory"
	BoundLatency   BoundClass = "latency"
	BoundOccupancy BoundClass = "occupancy"
	BoundLaunch    BoundClass = "launch"
)

// Outcome is the verified closed-loop verdict for acting on an advice finding.
type Outcome string

const (
	OutcomeHelped   Outcome = "helped"
	OutcomeNoEffect Outcome = "no_effect"
	OutcomeHurt     Outcome = "hurt"
	OutcomeInvalid  Outcome = "invalid"
)

// DefaultOutcomeNoiseFloor is the minimum fractional verified gain (1%)
// required to classify a valid outcome as helped or hurt rather than no_effect.
const DefaultOutcomeNoiseFloor = 0.01

// FindingID returns a deterministic 16-hex-character SHA-256 prefix uniquely
// identifying a finding for (ruleID, kernel, sourceLoc, captureDigest).
func FindingID(ruleID, kernel, sourceLoc, captureDigest string) string {
	h := sha256.New()
	h.Write([]byte(ruleID))
	h.Write([]byte{0})
	h.Write([]byte(kernel))
	h.Write([]byte{0})
	h.Write([]byte(sourceLoc))
	h.Write([]byte{0})
	h.Write([]byte(captureDigest))
	sum := h.Sum(nil)
	return hex.EncodeToString(sum[:8])
}

// SourceLocation returns the canonical source location string for item,
// preferring item.SourceLoc and falling back to item.Location.
func (item Item) SourceLocation() string {
	if item.SourceLoc != "" {
		return item.SourceLoc
	}
	if item.Location.File != "" {
		if item.Location.Line > 0 {
			return fmt.Sprintf("%s:%d", item.Location.File, item.Location.Line)
		}
		return item.Location.File
	}
	if item.Location.PC > 0 {
		return fmt.Sprintf("0x%x", item.Location.PC)
	}
	return item.Location.CallSite
}

// InferBoundClass maps an item's category and rule to a canonical [BoundClass].
func InferBoundClass(item Item) BoundClass {
	if item.BoundClass != "" {
		return item.BoundClass
	}
	switch item.Category {
	case CategoryMemory, CategoryMemoryCompute:
		return BoundMemory
	case CategoryRegisterPressure:
		return BoundOccupancy
	case CategoryDispatch, CategoryArchitectureDispatch:
		return BoundLaunch
	default:
		return BoundLatency
	}
}

// ScorerVerdict carries the verifier-measured result of an optimization attempt.
// SelfReported is ignored by [ComputeOutcome]: self-reported "helped" claims
// are never accepted without a valid scorer measurement.
type ScorerVerdict struct {
	Valid         bool
	ParityMatched bool
	VerifiedGain  float64
	NoiseFloor    float64
	SelfReported  string
}

// ComputeOutcome maps a verified [ScorerVerdict] to one of helped, no_effect,
// hurt, or invalid. Self-reported outcomes are strictly ignored.
func ComputeOutcome(verdict ScorerVerdict) Outcome {
	if !verdict.Valid || !verdict.ParityMatched || math.IsNaN(verdict.VerifiedGain) || math.IsInf(verdict.VerifiedGain, 0) {
		return OutcomeInvalid
	}
	floor := verdict.NoiseFloor
	if floor <= 0 {
		floor = DefaultOutcomeNoiseFloor
	}
	if verdict.VerifiedGain >= floor {
		return OutcomeHelped
	}
	if verdict.VerifiedGain <= -floor {
		return OutcomeHurt
	}
	return OutcomeNoEffect
}

// RankFindings returns a new slice of findings ordered by empirical rule
// performance (verified-help LCB and expected gain from stats), keeping
// SeverityReadFirst items ahead of cost/context items and breaking ties by
// device time, profile share, and rule id.
func RankFindings(findings []Item, stats []tracedb.AdviseRuleStats) []Item {
	out := make([]Item, len(findings))
	copy(out, findings)

	type score struct {
		expectedGain float64
		helpLCB      float64
	}
	byRuleVer := make(map[[2]string]score, len(stats))
	byRule := make(map[string]score, len(stats))
	for _, s := range stats {
		sc := score{expectedGain: s.ExpectedGain, helpLCB: s.HelpLCB}
		k := [2]string{s.RuleID, s.RuleVersion}
		if cur, ok := byRuleVer[k]; !ok || sc.expectedGain > cur.expectedGain || (sc.expectedGain == cur.expectedGain && sc.helpLCB > cur.helpLCB) {
			byRuleVer[k] = sc
		}
		if cur, ok := byRule[s.RuleID]; !ok || sc.expectedGain > cur.expectedGain || (sc.expectedGain == cur.expectedGain && sc.helpLCB > cur.helpLCB) {
			byRule[s.RuleID] = sc
		}
	}

	lookup := func(it Item) score {
		if it.RuleVersion != "" {
			if sc, ok := byRuleVer[[2]string{it.Rule, it.RuleVersion}]; ok {
				return sc
			}
		}
		if sc, ok := byRule[it.Rule]; ok {
			return sc
		}
		return score{expectedGain: 0, helpLCB: tracedb.NewRulePriorLCB}
	}

	sort.SliceStable(out, func(i, j int) bool {
		a, b := out[i], out[j]
		aRF := a.Severity == SeverityReadFirst
		bRF := b.Severity == SeverityReadFirst
		if aRF != bRF {
			return aRF
		}
		sa, sb := lookup(a), lookup(b)
		if sa.expectedGain != sb.expectedGain {
			return sa.expectedGain > sb.expectedGain
		}
		if sa.helpLCB != sb.helpLCB {
			return sa.helpLCB > sb.helpLCB
		}
		if a.DeviceTimeNanos != b.DeviceTimeNanos {
			return a.DeviceTimeNanos > b.DeviceTimeNanos
		}
		if a.ShareOfProfile != b.ShareOfProfile {
			return a.ShareOfProfile > b.ShareOfProfile
		}
		return a.Rule < b.Rule
	})
	return out
}
