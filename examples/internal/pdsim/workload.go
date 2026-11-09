package pdsim

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"strconv"
	"strings"
	"time"
)

// LengthDist describes a fixed or uniform integer token length distribution,
// matching nvidia/x/cmd/servebench's dist specification.
type LengthDist struct {
	Kind  string `json:"kind"` // "fixed" or "uniform"
	Fixed int    `json:"fixed,omitempty"`
	Min   int    `json:"min,omitempty"`
	Max   int    `json:"max,omitempty"`
}

// FixedDist returns a deterministic token length distribution of n tokens.
func FixedDist(n int) LengthDist {
	return LengthDist{Kind: "fixed", Fixed: n}
}

// UniformDist returns a discrete uniform distribution over [minVal, maxVal].
func UniformDist(minVal, maxVal int) LengthDist {
	return LengthDist{Kind: "uniform", Min: minVal, Max: maxVal}
}

// ParseLengthDist parses a servebench length specification ("128", "fixed:128",
// or "uniform:200:400").
func ParseLengthDist(spec string) (LengthDist, error) {
	spec = strings.TrimSpace(spec)
	if n, err := strconv.Atoi(spec); err == nil {
		if n <= 0 {
			return LengthDist{}, fmt.Errorf("length %d must be positive", n)
		}
		return FixedDist(n), nil
	}
	parts := strings.Split(spec, ":")
	switch parts[0] {
	case "fixed":
		if len(parts) != 2 {
			return LengthDist{}, fmt.Errorf("fixed length %q must be fixed:N", spec)
		}
		n, err := strconv.Atoi(parts[1])
		if err != nil || n <= 0 {
			return LengthDist{}, fmt.Errorf("invalid fixed length %q", spec)
		}
		return FixedDist(n), nil
	case "uniform":
		if len(parts) != 3 {
			return LengthDist{}, fmt.Errorf("uniform length %q must be uniform:MIN:MAX", spec)
		}
		lo, err1 := strconv.Atoi(parts[1])
		hi, err2 := strconv.Atoi(parts[2])
		if err1 != nil || err2 != nil || lo <= 0 || hi < lo {
			return LengthDist{}, fmt.Errorf("invalid uniform length %q", spec)
		}
		return UniformDist(lo, hi), nil
	default:
		return LengthDist{}, fmt.Errorf("unsupported length distribution %q", spec)
	}
}

// String formats the distribution in servebench flag syntax.
func (d LengthDist) String() string {
	if d.Kind == "uniform" {
		return fmt.Sprintf("uniform:%d:%d", d.Min, d.Max)
	}
	return strconv.Itoa(d.Fixed)
}

// Sample draws one integer length from d using r, matching
// nvidia/x/cmd/servebench/workload.go's dist.draw.
func (d LengthDist) Sample(r *rand.Rand) int {
	if d.Kind == "uniform" {
		v := float64(d.Min) + r.Float64()*float64(d.Max-d.Min+1)
		return max(1, int(math.Floor(v)))
	}
	return max(1, d.Fixed)
}

// Mean returns the expected value of d.
func (d LengthDist) Mean() float64 {
	if d.Kind == "uniform" {
		return 0.5 * float64(d.Min+d.Max)
	}
	return float64(d.Fixed)
}

// RequestSpec describes one synthetic or replayed inference request.
type RequestSpec struct {
	ID           int           `json:"id"`
	ArrivalTime  time.Duration `json:"arrival_time"`
	PromptWords  int           `json:"prompt_words"`
	PromptTokens int           `json:"prompt_tokens"`
	OutputTokens int           `json:"output_tokens"`
}

// setRand reproduces nvidia/x/cmd/servebench/workload.go's deterministic PCG
// seeding for prompt set (seed, repeat, point, role).
func setRand(seed uint64, role string, point int) *rand.Rand {
	return servebenchRand(seed, 1, point, role)
}

func servebenchRand(seed uint64, repeat, point int, role string) *rand.Rand {
	sum := sha256.Sum256(fmt.Appendf(nil, "servebench seed=%d repeat=%d point=%d role=%s", seed, repeat, point, role))
	lo := binary.LittleEndian.Uint64(sum[0:8])
	hi := binary.LittleEndian.Uint64(sum[8:16])
	return rand.New(rand.NewPCG(lo, hi))
}

// GenerateServebenchSet reproduces the exact synthetic request sequence produced
// by nvidia/x/cmd/servebench for a given role ("measured" or "warmup"), seed,
// repeat (1-based), load point index (0 for c=4, 1 for c=16, 2 for c=64),
// request count n, and prompt/output distributions.
//
// In servebench, syntheticPrompts draws k = plen.draw(r), then advances
// r.IntN(100) (k - 1) times to pick vocabulary words, and then draws
// MaxTokens = olen.draw(r). Each space-prefixed vocabulary word tokenizes to
// 1 Llama-3 BPE token plus 1 leading BOS token, so PromptTokens = PromptWords + 1.
func GenerateServebenchSet(role string, seed uint64, repeat, n int, promptDist, outputDist LengthDist) []RequestSpec {
	return GenerateServebenchPointSet(seed, repeat, 0, role, n, promptDist, outputDist)
}

// GenerateServebenchPointSet reproduces the exact synthetic request set for
// load point index point (0, 1, 2, ...) of a servebench run.
func GenerateServebenchPointSet(seed uint64, repeat, point int, role string, n int, promptDist, outputDist LengthDist) []RequestSpec {
	if role == "" || role == "serve" {
		role = "measured"
	}
	if repeat <= 0 {
		repeat = 1
	}
	r := servebenchRand(seed, repeat, point, role)
	reqs := make([]RequestSpec, n)
	for i := range n {
		words := promptDist.Sample(r)
		for range words - 1 {
			_ = r.IntN(100)
		}
		out := outputDist.Sample(r)
		reqs[i] = RequestSpec{
			ID:           i,
			PromptWords:  words,
			PromptTokens: words + 1,
			OutputTokens: out,
		}
	}
	return reqs
}

// VarWorkloadSet returns the 128-request "var" prompt set for point 0 (c=4)
// from the 2026-11-07 L4 campaign (prompt-len=uniform:200:400,
// output-len=uniform:32:256, seed=1).
func VarWorkloadSet(repeat int) []RequestSpec {
	return VarWorkloadPointSet(repeat, 0)
}

// VarWorkloadPointSet returns the 128-request "var" prompt set for load point
// index point (0 for c=4, 1 for c=16, 2 for c=64) from the 2026-11-07 L4 campaign.
func VarWorkloadPointSet(repeat, point int) []RequestSpec {
	return GenerateServebenchPointSet(1, repeat, point, "measured", 128, UniformDist(200, 400), UniformDist(32, 256))
}

// FixedWorkloadSet returns the 128-request "fixed" prompt set for point 0 (c=4)
// from the 2026-11-07 L4 campaign (prompt-len=uniform:200:400, output-len=128,
// seed=1).
func FixedWorkloadSet(repeat int) []RequestSpec {
	return FixedWorkloadPointSet(repeat, 0)
}

// FixedWorkloadPointSet returns the 128-request "fixed" prompt set for load
// point index point (0 for c=4, 1 for c=16, 2 for c=64) from the 2026-11-07 L4
// campaign.
func FixedWorkloadPointSet(repeat, point int) []RequestSpec {
	return GenerateServebenchPointSet(1, repeat, point, "measured", 128, UniformDist(200, 400), FixedDist(128))
}

// CommonDocVarSet returns the 128-request "var" profile described in 00-common.md
// (prompt-len=uniform:64:400, output-len=uniform:32:160, seed=1).
func CommonDocVarSet(repeat int) []RequestSpec {
	return GenerateServebenchPointSet(1, repeat, 0, "measured", 128, UniformDist(64, 400), UniformDist(32, 160))
}

// CommonDocFixedSet returns the 128-request "fixed" profile described in
// 00-common.md (prompt-len=256, output-len=128, seed=1).
func CommonDocFixedSet(repeat int) []RequestSpec {
	return GenerateServebenchPointSet(1, repeat, 0, "measured", 128, FixedDist(256), FixedDist(128))
}

// GeneratePoisson generates n open-loop requests with Poisson arrivals at
// rateReqPerSec requests/second and prompt/output lengths drawn from the same
// deterministic sequence as GenerateServebenchPointSet(seed, 1, 0, "measured", n, ...).
func GeneratePoisson(seed uint64, rateReqPerSec float64, n int, promptDist, outputDist LengthDist) []RequestSpec {
	reqs := GenerateServebenchPointSet(seed, 1, 0, "measured", n, promptDist, outputDist)
	if rateReqPerSec <= 0 {
		return reqs
	}
	arrR := setRand(seed, "poisson", 0)
	var t float64
	for i := range reqs {
		if i > 0 {
			u := 1.0 - arrR.Float64()
			if u < 1e-12 {
				u = 1e-12
			}
			interSec := -math.Log(u) / rateReqPerSec
			t += interSec
		}
		reqs[i].ArrivalTime = time.Duration(math.Round(t * float64(time.Second)))
	}
	return reqs
}

// GenerateBursty generates n open-loop requests under a two-state modulated
// Poisson process that alternates between baseRate (requests/s) and burstRate
// (requests/s) for burstDur out of every periodDur cycle.
func GenerateBursty(seed uint64, baseRate, burstRate float64, burstDur, periodDur time.Duration, n int, promptDist, outputDist LengthDist) []RequestSpec {
	reqs := GenerateServebenchPointSet(seed, 1, 0, "measured", n, promptDist, outputDist)
	if baseRate <= 0 && burstRate <= 0 {
		return reqs
	}
	arrR := setRand(seed, "bursty", 0)
	periodSec := periodDur.Seconds()
	burstSec := burstDur.Seconds()
	if periodSec <= 0 {
		periodSec = 4.0
	}
	if burstSec <= 0 || burstSec > periodSec {
		burstSec = periodSec * 0.25
	}
	burstOffset := 0.25 * periodSec
	var t float64
	for i := range reqs {
		if i > 0 {
			phase := math.Mod(t, periodSec)
			inBurst := phase >= burstOffset && phase < burstOffset+burstSec
			rate := baseRate
			if inBurst {
				rate = burstRate
			}
			if rate <= 0 {
				rate = 1.0
			}
			u := 1.0 - arrR.Float64()
			if u < 1e-12 {
				u = 1e-12
			}
			dt := -math.Log(u) / rate
			if !inBurst && phase < burstOffset && phase+dt > burstOffset && burstRate > baseRate {
				t += burstOffset - phase
				u2 := 1.0 - arrR.Float64()
				if u2 < 1e-12 {
					u2 = 1e-12
				}
				t += -math.Log(u2) / burstRate
			} else {
				t += dt
			}
		}
		reqs[i].ArrivalTime = time.Duration(math.Round(t * float64(time.Second)))
	}
	return reqs
}
