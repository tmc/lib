package advise

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
	"sort"
	"strings"
)

const (
	// chainKernelNs is the duration every kernel of a fusion chain must run
	// under. It is the micro-kernel bound the sequence audit uses.
	chainKernelNs = microKernelMedianNs
	// minChainLen and maxChainLen bound the chains the audit counts. Two
	// kernels are the pair rules' business; past eight a repeat is a loop
	// body, not a fusion candidate.
	minChainLen = 3
	maxChainLen = 8
	// minChainRepeats is the number of times a chain must recur on one
	// stream. One decode token of ds4 runs its HC pre chain 86 times; a chain
	// seen a handful of times is not where launch count goes.
	minChainRepeats = 16
	// chainSavingPct is the predicted saving, as a share of the stream's
	// device span, below which a chain is not reported. Upstream ds4's fused
	// HC pre removed about 1% of a decode token.
	chainSavingPct = 1.0
	// maxChainFindings caps the chains reported per stream.
	maxChainFindings = 3
)

// kernelChain is one sequence of kernel names and where it occurred.
type kernelChain struct {
	ids    []int
	starts []int // event index of each non-overlapping occurrence
	gapNs  uint64
	runNs  uint64
}

// auditKernelChains reports repeated chains of three or more short kernels
// on one stream: the launches a fusion would remove.
//
// The adjacent-pair rules match kernel names, and the short-sequence rule
// needs an idle device, which a CUDA graph rules out. Neither sees a chain
// of norm, cast, GEMV and split that recurs 86 times a token under graph
// replay. This counts every chain of short kernels that recurs, and charges
// it what fusing it would save: the gaps measured between its kernels, plus
// one per-launch floor for each launch removed, the floor being the shortest
// kernel the stream ran.
func auditKernelChains(cap *obsprofcore.Capture, report *Report) {
	streamEvents, _ := timeline.Events(cap)
	streams := make([]uint32, 0, len(streamEvents))
	for s := range streamEvents {
		streams = append(streams, s)
	}
	sort.Slice(streams, func(i, j int) bool { return streams[i] < streams[j] })
	for _, stream := range streams {
		report.Items = append(report.Items, streamChains(stream, streamEvents[stream])...)
	}
}

func streamChains(stream uint32, events []timeline.Event) []Item {
	var evs []timeline.Event
	for _, ev := range events {
		sub := strings.ToLower(ev.Subtype)
		if (sub != "kernel" && sub != "") || ev.Name == "" {
			continue
		}
		if ev.Start == 0 || ev.End < ev.Start {
			// A chain is a claim about adjacency in time; without
			// timestamps there is none to make.
			return nil
		}
		evs = append(evs, ev)
	}
	if len(evs) < minChainLen*minChainRepeats {
		return nil
	}
	sort.SliceStable(evs, func(i, j int) bool { return evs[i].Start < evs[j].Start })
	var end uint64
	for _, ev := range evs {
		end = max(end, ev.End)
	}
	span := end - evs[0].Start
	if span == 0 {
		return nil
	}
	var floor uint64
	ids := make([]int, len(evs))
	names := make(map[string]int)
	var nameList []string
	for i, ev := range evs {
		d := ev.End - ev.Start
		if d > 0 && (floor == 0 || d < floor) {
			floor = d
		}
		n := ev.Name
		id, ok := names[n]
		if !ok {
			id = len(nameList)
			names[n] = id
			nameList = append(nameList, n)
		}
		ids[i] = id
	}
	short := make([]bool, len(evs))
	for i, ev := range evs {
		d := ev.End - ev.Start
		short[i] = d > 0 && d < chainKernelNs
	}

	var chains []*kernelChain
	for n := maxChainLen; n >= minChainLen; n-- {
		byKey := make(map[string]*kernelChain)
		var keys []string
		run := 0 // short kernels ending at i
		for i := range evs {
			if !short[i] {
				run = 0
				continue
			}
			// A replay boundary does not connect the two kernels into a
			// fusable chain. A graph node without a launch correlation
			// cannot establish that it shares a replay with its neighbor.
			if i > 0 {
				prev, cur := evs[i-1], evs[i]
				if prev.GraphID != cur.GraphID || cur.GraphID != 0 &&
					(cur.Correlation == 0 || prev.Correlation != cur.Correlation) {
					run = 0
				}
			}
			run++
			if run < n {
				continue
			}
			first := i - n + 1
			key := chainKey(ids[first : i+1])
			c := byKey[key]
			if c == nil {
				c = &kernelChain{ids: ids[first : i+1]}
				byKey[key] = c
				keys = append(keys, key)
			}
			if k := len(c.starts); k > 0 && first < c.starts[k-1]+n {
				continue // overlaps the previous occurrence
			}
			c.starts = append(c.starts, first)
			for j := first; j < i; j++ {
				if evs[j+1].Start > evs[j].End {
					c.gapNs += evs[j+1].Start - evs[j].End
				}
			}
			c.runNs += evs[i].End - evs[first].Start
		}
		for _, k := range keys {
			if c := byKey[k]; len(c.starts) >= minChainRepeats {
				chains = append(chains, c)
			}
		}
	}
	saving := func(c *kernelChain) uint64 {
		return c.gapNs + uint64(len(c.starts)*(len(c.ids)-1))*floor
	}
	sort.SliceStable(chains, func(i, j int) bool {
		si, sj := saving(chains[i]), saving(chains[j])
		if si != sj {
			return si > sj
		}
		return len(chains[i].ids) > len(chains[j].ids)
	})

	// A chain's sub-chains recur at least as often and save less; report the
	// chain, not each of its pieces.
	covered := make([]bool, len(evs))
	var items []Item
	for _, c := range chains {
		if len(items) == maxChainFindings {
			break
		}
		n := len(c.ids)
		overlapping := 0
		for _, s := range c.starts {
			for j := s; j < s+n; j++ {
				if covered[j] {
					overlapping++
					break
				}
			}
		}
		if 2*overlapping > len(c.starts) {
			continue
		}
		save := saving(c)
		pct := float64(save) * 100 / float64(span)
		if pct < chainSavingPct {
			// Chains are sorted by saving: none after this one clears it.
			break
		}
		for _, s := range c.starts {
			for j := s; j < s+n; j++ {
				covered[j] = true
			}
		}
		items = append(items, chainItem(stream, c, nameList, save, pct, floor))
	}
	return items
}

func chainKey(ids []int) string {
	var b strings.Builder
	for i, id := range ids {
		if i > 0 {
			b.WriteByte(',')
		}
		fmt.Fprint(&b, id)
	}
	return b.String()
}

func chainItem(stream uint32, c *kernelChain, names []string, save uint64, pct float64, floor uint64) Item {
	n := len(c.ids)
	k := len(c.starts)
	parts := make([]string, n)
	for i, id := range c.ids {
		parts[i] = names[id]
	}
	chain := strings.Join(parts, " -> ")
	removed := k * (n - 1)
	return Item{
		Rule:          "chain-fusion",
		Severity:      SeverityCost,
		Category:      CategoryArchitectureDispatch,
		EvidenceLevel: EvidenceSuspected,
		Location:      Location{Kernel: chain},
		Finding: fmt.Sprintf("Repeated chain of %d short kernels on stream %d: %s ran %d times, each kernel under %d µs and the chain %.1f µs on average; one fused kernel per occurrence removes %d launches. Predicted saving up to %.3f ms (%.1f%% of the stream's device span): %.3f ms of measured gaps between the chain's kernels plus %d launches at a %.1f µs floor, the shortest kernel on the stream",
			n, stream, chain, k, chainKernelNs/1000, float64(c.runNs)/float64(k)/1e3, removed,
			float64(save)/1e6, pct, float64(c.gapNs)/1e6, removed, float64(floor)/1e3),
		ActionableRecommendation: fmt.Sprintf("Check that each kernel of %s consumes the previous one's output before fusing them: the evidence is adjacency on one stream and recurrence, and activity records carry no kernel arguments, so buffer identity was not checked. If it holds, one kernel per occurrence keeps the intermediates on chip and removes the launches.", chain),
		NextMeasurement:          "kernel-node parameters from graph node tracing (buffer identity), then A/B device span per step with the chain fused",
		DeviceTimeNanos:          int64(save),
		magnitude:                fmt.Sprintf("predicted saving up to %.3f ms, %.1f%% of the stream span, %d launches", float64(save)/1e6, pct, removed),
	}
}
