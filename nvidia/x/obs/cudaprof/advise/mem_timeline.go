package advise

import (
	"fmt"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// MemoryCategory classifies GPU memory footprint into serving categories.
type MemoryCategory string

const (
	MemCategoryWeights       MemoryCategory = "weights"
	MemCategoryKVCache       MemoryCategory = "kv_cache"
	MemCategoryGraphPools    MemoryCategory = "graph_pools"
	MemCategoryScratch       MemoryCategory = "scratch"
	MemCategoryFragmentation MemoryCategory = "fragmentation"
)

const (
	memGiB              = float64(1 << 30)
	memPersistentMinSz  = uint64(64 << 20) // 64 MiB heuristic threshold for untagged persistent slabs
	memCurveMaxPoints   = 512
)

// MemoryCategorySummary reports live, peak, and allocation statistics for one
// serving memory category.
type MemoryCategorySummary struct {
	Category    MemoryCategory `json:"category"`
	PeakBytes   uint64         `json:"peak_bytes"`
	LiveBytes   uint64         `json:"live_bytes"`
	PeakGiB     float64        `json:"peak_gib"`
	LiveGiB     float64        `json:"live_gib"`
	ShareOfPeak float64        `json:"share_of_peak_pct,omitempty"`
	AllocCount  int            `json:"alloc_count"`
	FreeCount   int            `json:"free_count"`
}

// GraphPoolBucket describes the GPU memory held by one captured CUDA graph
// bucket (for example, prefill_b=512, prefill_b=1024, or decode_b=8).
type GraphPoolBucket struct {
	Name       string  `json:"name"`
	Kind       string  `json:"kind"` // "prefill", "decode", or "other"
	GraphID    uint64  `json:"graph_id,omitempty"`
	PoolHandle uint64  `json:"pool_handle,omitempty"`
	PeakBytes  uint64  `json:"peak_bytes"`
	LiveBytes  uint64  `json:"live_bytes"`
	PeakGiB    float64 `json:"peak_gib"`
	LiveGiB    float64 `json:"live_gib"`
	AllocCount int     `json:"alloc_count"`
}

// PrefillBucketSaving answers "GiB freed by dropping N prefill graph buckets",
// sorted largest-first so dropping N drops the N largest prefill graph buckets.
type PrefillBucketSaving struct {
	DropCount         int      `json:"drop_count"`
	FreedBytes        uint64   `json:"freed_bytes"`
	FreedGiB          float64  `json:"freed_gib"`
	RemainingGraphGiB float64  `json:"remaining_graph_gib"`
	DroppedBuckets    []string `json:"dropped_buckets"`
}

// MemoryTimelinePoint is one timestamped point on the GPU memory curve.
type MemoryTimelinePoint struct {
	TimeNS             int64  `json:"time_ns"`
	LiveAllocatedBytes uint64 `json:"live_allocated_bytes"`
	ReservedPoolBytes  uint64 `json:"reserved_pool_bytes"`
	FragmentationBytes uint64 `json:"fragmentation_bytes"`
}

// MemoryTimelineSummary is the pure-Go GPU memory-over-time analysis for a capture.
type MemoryTimelineSummary struct {
	EventCount         int                     `json:"event_count"`
	PeakLiveBytes      uint64                  `json:"peak_live_bytes"`
	PeakReservedBytes  uint64                  `json:"peak_reserved_bytes"`
	FinalLiveBytes     uint64                  `json:"final_live_bytes"`
	FinalReservedBytes uint64                  `json:"final_reserved_bytes"`
	PeakFragmentBytes  uint64                  `json:"peak_fragmentation_bytes"`
	FinalFragmentBytes uint64                  `json:"final_fragmentation_bytes"`
	PeakLiveGiB        float64                 `json:"peak_live_gib"`
	PeakReservedGiB    float64                 `json:"peak_reserved_gib"`
	FinalLiveGiB       float64                 `json:"final_live_gib"`
	PeakFragmentGiB    float64                 `json:"peak_fragmentation_gib"`
	Categories         []MemoryCategorySummary `json:"categories"`
	GraphBuckets       []GraphPoolBucket       `json:"graph_buckets,omitempty"`
	DropPrefillBuckets []PrefillBucketSaving   `json:"drop_prefill_buckets,omitempty"`
	Curve              []MemoryTimelinePoint   `json:"curve,omitempty"`
}

type liveAlloc struct {
	bytes      uint64
	category   MemoryCategory
	pool       uint64
	bucketName string
}

type poolState struct {
	live         uint64
	reserved     uint64
	graphOwned   bool
	defaultGroup string
}

type catTracker struct {
	live       uint64
	peak       uint64
	allocCount int
	freeCount  int
}

type bucketTracker struct {
	name       string
	kind       string
	graphID    uint64
	poolHandle uint64
	live       uint64
	peak       uint64
	allocCount int
}

// AnalyzeMemoryTimeline reconstructs live bytes, reserved pool bytes,
// fragmentation, serving-category attribution, and prefill graph bucket
// drop savings from memory-timeline journal events and optional NVTX ranges.
func AnalyzeMemoryTimeline(events []timeline.MemoryEvent, ranges []timeline.Range) *MemoryTimelineSummary {
	if len(events) == 0 {
		return nil
	}

	// Copy and sort chronologically (stable by Sequence on ties).
	sorted := make([]timeline.MemoryEvent, len(events))
	copy(sorted, events)
	sort.SliceStable(sorted, func(i, j int) bool {
		if sorted[i].Time != sorted[j].Time {
			return sorted[i].Time < sorted[j].Time
		}
		return sorted[i].Sequence < sorted[j].Sequence
	})

	// Enrich NVTX ranges when not already populated natively.
	if len(ranges) > 0 {
		for i := range sorted {
			if sorted[i].NVTXRange == "" {
				sorted[i].NVTXRange = lookupNVTXRange(sorted[i], ranges)
			}
		}
	}

	// Pre-scan to identify which addresses/handles are freed during the trace
	// (transient) versus persistent, and whether graph capture occurs.
	freedAddr := make(map[uint64]bool)
	freedHandle := make(map[uint64]bool)
	var firstGraphTime int64
	for _, ev := range sorted {
		if ev.ResultKnown && ev.Result != 0 {
			continue
		}
		switch ev.Op {
		case "free":
			if ev.Address != 0 {
				freedAddr[ev.Address] = true
			}
			if ev.Handle != 0 {
				freedHandle[ev.Handle] = true
			}
		}
		if firstGraphTime == 0 && (ev.GraphCapture || ev.GraphID != 0 || isGraphNVTX(ev.NVTXRange)) {
			firstGraphTime = ev.Time
		}
	}

	cats := map[MemoryCategory]*catTracker{
		MemCategoryWeights:       {},
		MemCategoryKVCache:       {},
		MemCategoryGraphPools:    {},
		MemCategoryScratch:       {},
		MemCategoryFragmentation: {},
	}
	pools := make(map[uint64]*poolState)
	addrLive := make(map[uint64]liveAlloc)
	handleLive := make(map[uint64]liveAlloc)
	buckets := make(map[string]*bucketTracker)

	var totalLive uint64
	var peakLive uint64
	var peakReserved uint64
	var peakFrag uint64
	var vmmReserved uint64
	var vmmMapped uint64
	var sawWeights bool

	curve := make([]MemoryTimelinePoint, 0, min(len(sorted), memCurveMaxPoints))

	getPool := func(id uint64) *poolState {
		p, ok := pools[id]
		if !ok {
			p = &poolState{}
			pools[id] = p
		}
		return p
	}

	poolFragAndReserved := func() (reserved uint64, frag uint64) {
		for _, p := range pools {
			reserved += p.reserved
			if p.reserved > p.live {
				frag += p.reserved - p.live
			}
		}
		if vmmMapped > 0 && vmmReserved > vmmMapped {
			frag += vmmReserved - vmmMapped
		}
		return reserved, frag
	}

	recordPoint := func(ts int64) {
		poolRes, frag := poolFragAndReserved()
		totalRes := totalLive + frag
		if poolRes > totalRes {
			totalRes = poolRes
		}
		if totalLive > peakLive {
			peakLive = totalLive
		}
		if totalRes > peakReserved {
			peakReserved = totalRes
		}
		fc := cats[MemCategoryFragmentation]
		fc.live = frag
		if frag > fc.peak {
			fc.peak = frag
		}
		if frag > peakFrag {
			peakFrag = frag
		}
		if len(curve) < memCurveMaxPoints {
			curve = append(curve, MemoryTimelinePoint{
				TimeNS:             ts,
				LiveAllocatedBytes: totalLive,
				ReservedPoolBytes:  totalRes,
				FragmentationBytes: frag,
			})
		}
	}

	validEvents := 0
	for _, ev := range sorted {
		if ev.ResultKnown && ev.Result != 0 {
			continue
		}
		validEvents++

		switch ev.Op {
		case "pool_create":
			if ev.Pool != 0 {
				p := getPool(ev.Pool)
				if ev.GraphCapture || ev.GraphID != 0 || isGraphNVTX(ev.NVTXRange) {
					p.graphOwned = true
					p.defaultGroup = graphBucketName(ev)
				}
			}

		case "pool_destroy":
			if ev.Pool != 0 {
				if p, ok := pools[ev.Pool]; ok {
					p.reserved = 0
					p.live = 0
				}
			}

		case "pool_trim":
			if ev.Pool != 0 {
				p := getPool(ev.Pool)
				target := ev.Bytes
				if target < p.live {
					target = p.live
				}
				if p.reserved > target {
					p.reserved = target
				}
			}

		case "reserve":
			vmmReserved += ev.Bytes

		case "unreserve":
			if vmmReserved >= ev.Bytes {
				vmmReserved -= ev.Bytes
			} else {
				vmmReserved = 0
			}

		case "map":
			vmmMapped += ev.Bytes

		case "unmap":
			if vmmMapped >= ev.Bytes {
				vmmMapped -= ev.Bytes
			} else {
				vmmMapped = 0
			}

		case "alloc":
			if ev.Bytes == 0 {
				break
			}
			var poolOwnedGraph bool
			var poolDefaultBucket string
			if ev.Pool != 0 {
				p := getPool(ev.Pool)
				poolOwnedGraph = p.graphOwned
				poolDefaultBucket = p.defaultGroup
			}
			persistent := (ev.Address != 0 && !freedAddr[ev.Address]) || (ev.Handle != 0 && !freedHandle[ev.Handle])
			beforeGraph := firstGraphTime == 0 || ev.Time < firstGraphTime
			cat := classifyAllocation(ev, persistent, beforeGraph, sawWeights, poolOwnedGraph)
			if cat == MemCategoryWeights {
				sawWeights = true
			}

			var bName string
			if cat == MemCategoryGraphPools {
				bName = graphBucketName(ev)
				if bName == "" && poolDefaultBucket != "" {
					bName = poolDefaultBucket
				}
				if bName == "" {
					bName = "graph_pool"
				}
				bt, ok := buckets[bName]
				if !ok {
					bt = &bucketTracker{
						name:       bName,
						kind:       classifyGraphBucketKind(bName, ev.NVTXRange),
						graphID:    ev.GraphID,
						poolHandle: ev.Pool,
					}
					buckets[bName] = bt
				}
				if bt.graphID == 0 && ev.GraphID != 0 {
					bt.graphID = ev.GraphID
				}
				if bt.poolHandle == 0 && ev.Pool != 0 {
					bt.poolHandle = ev.Pool
				}
				bt.live += ev.Bytes
				if bt.live > bt.peak {
					bt.peak = bt.live
				}
				bt.allocCount++
			}

			ct := cats[cat]
			ct.live += ev.Bytes
			if ct.live > ct.peak {
				ct.peak = ct.live
			}
			ct.allocCount++
			totalLive += ev.Bytes

			poolKey := ev.Pool
			if poolKey == 0 && ev.AllocKind == "async" {
				// Stream-ordered allocations without an explicit pool use the device's default pool.
				poolKey = 1
			}
			if poolKey != 0 {
				p := getPool(poolKey)
				p.live += ev.Bytes
				if p.live > p.reserved {
					p.reserved = p.live
				}
				if cat == MemCategoryGraphPools {
					p.graphOwned = true
					if p.defaultGroup == "" {
						p.defaultGroup = bName
					}
				}
			}

			rec := liveAlloc{
				bytes:      ev.Bytes,
				category:   cat,
				pool:       poolKey,
				bucketName: bName,
			}
			if ev.AllocKind == "vmm" && ev.Handle != 0 {
				handleLive[ev.Handle] = rec
			} else if ev.Address != 0 {
				addrLive[ev.Address] = rec
			}

		case "free":
			var rec liveAlloc
			var ok bool
			if ev.AllocKind == "vmm" && ev.Handle != 0 {
				rec, ok = handleLive[ev.Handle]
				if ok {
					delete(handleLive, ev.Handle)
				}
			} else if ev.Address != 0 {
				rec, ok = addrLive[ev.Address]
				if ok {
					delete(addrLive, ev.Address)
				}
			}
			if !ok {
				break
			}
			ct := cats[rec.category]
			if ct.live >= rec.bytes {
				ct.live -= rec.bytes
			} else {
				ct.live = 0
			}
			ct.freeCount++
			if totalLive >= rec.bytes {
				totalLive -= rec.bytes
			} else {
				totalLive = 0
			}
			if rec.pool != 0 {
				if p, pok := pools[rec.pool]; pok {
					if p.live >= rec.bytes {
						p.live -= rec.bytes
					} else {
						p.live = 0
					}
				}
			}
			if rec.bucketName != "" {
				if bt, bok := buckets[rec.bucketName]; bok {
					if bt.live >= rec.bytes {
						bt.live -= rec.bytes
					} else {
						bt.live = 0
					}
				}
			}
		}

		recordPoint(ev.Time)
	}

	if validEvents == 0 {
		return nil
	}

	_, finalFrag := poolFragAndReserved()
	finalReserved := totalLive + finalFrag
	for _, p := range pools {
		if p.reserved > finalReserved {
			finalReserved = p.reserved
		}
	}

	order := []MemoryCategory{
		MemCategoryWeights,
		MemCategoryKVCache,
		MemCategoryGraphPools,
		MemCategoryScratch,
		MemCategoryFragmentation,
	}
	catSummaries := make([]MemoryCategorySummary, 0, len(order))
	denom := peakReserved
	if denom == 0 {
		denom = peakLive
	}
	for _, c := range order {
		t := cats[c]
		var share float64
		if denom > 0 {
			share = float64(t.peak) / float64(denom) * 100.0
		}
		catSummaries = append(catSummaries, MemoryCategorySummary{
			Category:    c,
			PeakBytes:   t.peak,
			LiveBytes:   t.live,
			PeakGiB:     float64(t.peak) / memGiB,
			LiveGiB:     float64(t.live) / memGiB,
			ShareOfPeak: share,
			AllocCount:  t.allocCount,
			FreeCount:   t.freeCount,
		})
	}

	graphBuckets := make([]GraphPoolBucket, 0, len(buckets))
	var totalGraphBytes uint64
	for _, bt := range buckets {
		retained := max(bt.live, bt.peak)
		totalGraphBytes += retained
		graphBuckets = append(graphBuckets, GraphPoolBucket{
			Name:       bt.name,
			Kind:       bt.kind,
			GraphID:    bt.graphID,
			PoolHandle: bt.poolHandle,
			PeakBytes:  bt.peak,
			LiveBytes:  bt.live,
			PeakGiB:    float64(bt.peak) / memGiB,
			LiveGiB:    float64(bt.live) / memGiB,
			AllocCount: bt.allocCount,
		})
	}
	sort.Slice(graphBuckets, func(i, j int) bool {
		ri := max(graphBuckets[i].LiveBytes, graphBuckets[i].PeakBytes)
		rj := max(graphBuckets[j].LiveBytes, graphBuckets[j].PeakBytes)
		if ri != rj {
			return ri > rj
		}
		return graphBuckets[i].Name < graphBuckets[j].Name
	})

	var prefillBuckets []GraphPoolBucket
	for _, b := range graphBuckets {
		if b.Kind == "prefill" {
			prefillBuckets = append(prefillBuckets, b)
		}
	}

	dropSavings := make([]PrefillBucketSaving, 0, len(prefillBuckets))
	var cumFreed uint64
	var dropped []string
	for i, b := range prefillBuckets {
		retained := max(b.LiveBytes, b.PeakBytes)
		cumFreed += retained
		dropped = append(dropped, b.Name)
		rem := uint64(0)
		if totalGraphBytes > cumFreed {
			rem = totalGraphBytes - cumFreed
		}
		namesCopy := make([]string, len(dropped))
		copy(namesCopy, dropped)
		dropSavings = append(dropSavings, PrefillBucketSaving{
			DropCount:         i + 1,
			FreedBytes:        cumFreed,
			FreedGiB:          float64(cumFreed) / memGiB,
			RemainingGraphGiB: float64(rem) / memGiB,
			DroppedBuckets:    namesCopy,
		})
	}

	return &MemoryTimelineSummary{
		EventCount:         validEvents,
		PeakLiveBytes:      peakLive,
		PeakReservedBytes:  peakReserved,
		FinalLiveBytes:     totalLive,
		FinalReservedBytes: finalReserved,
		PeakFragmentBytes:  peakFrag,
		FinalFragmentBytes: finalFrag,
		PeakLiveGiB:        float64(peakLive) / memGiB,
		PeakReservedGiB:    float64(peakReserved) / memGiB,
		FinalLiveGiB:       float64(totalLive) / memGiB,
		PeakFragmentGiB:    float64(peakFrag) / memGiB,
		Categories:         catSummaries,
		GraphBuckets:       graphBuckets,
		DropPrefillBuckets: dropSavings,
		Curve:              curve,
	}
}

// PrefillGraphSavings returns the GiB freed by dropping the N largest prefill
// CUDA graph buckets. If n <= 0 it returns a zero saving; if n exceeds the
// number of prefill buckets it clamps to dropping all prefill buckets.
func (s *MemoryTimelineSummary) PrefillGraphSavings(n int) PrefillBucketSaving {
	if s == nil || n <= 0 || len(s.DropPrefillBuckets) == 0 {
		return PrefillBucketSaving{}
	}
	if n > len(s.DropPrefillBuckets) {
		n = len(s.DropPrefillBuckets)
	}
	return s.DropPrefillBuckets[n-1]
}

// FormatMarkdown renders the GPU memory breakdown and prefill graph bucket
// drop what-if table as GitHub-flavored Markdown.
func (s *MemoryTimelineSummary) FormatMarkdown() string {
	if s == nil || s.EventCount == 0 {
		return ""
	}
	var sb strings.Builder
	sb.WriteString("## GPU Memory Timeline\n\n")
	fmt.Fprintf(&sb, "- **Peak live allocated**: %.2f GiB (reserved: %.2f GiB, peak fragmentation: %.2f GiB, events: %d)\n\n",
		s.PeakLiveGiB, s.PeakReservedGiB, s.PeakFragmentGiB, s.EventCount)

	sb.WriteString("| Category | Peak (GiB) | Final Live (GiB) | Share of Peak | Allocs | Frees |\n")
	sb.WriteString("|---|---:|---:|---:|---:|---:|\n")
	for _, c := range s.Categories {
		fmt.Fprintf(&sb, "| `%s` | %.2f | %.2f | %.1f%% | %d | %d |\n",
			c.Category, c.PeakGiB, c.LiveGiB, c.ShareOfPeak, c.AllocCount, c.FreeCount)
	}
	sb.WriteString("\n")

	if len(s.DropPrefillBuckets) > 0 {
		sb.WriteString("### GiB freed by dropping N prefill graph buckets\n\n")
		sb.WriteString("| Drop N | GiB Freed | Remaining Graph Pools (GiB) | Dropped Buckets |\n")
		sb.WriteString("|---:|---:|---:|---|\n")
		for _, d := range s.DropPrefillBuckets {
			fmt.Fprintf(&sb, "| %d | %.2f | %.2f | %s |\n",
				d.DropCount, d.FreedGiB, d.RemainingGraphGiB, strings.Join(d.DroppedBuckets, ", "))
		}
		sb.WriteString("\n")
	}

	return sb.String()
}

func classifyAllocation(ev timeline.MemoryEvent, persistent, beforeGraph, sawWeights, poolOwnedGraph bool) MemoryCategory {
	if ev.GraphCapture || ev.GraphID != 0 || poolOwnedGraph || isGraphNVTX(ev.NVTXRange) {
		return MemCategoryGraphPools
	}
	lower := strings.ToLower(ev.NVTXRange)
	if isKVNVTX(lower) {
		return MemCategoryKVCache
	}
	if isWeightNVTX(lower) {
		return MemCategoryWeights
	}
	if isScratchNVTX(lower) {
		return MemCategoryScratch
	}
	if persistent && beforeGraph && ev.Bytes >= memPersistentMinSz {
		if sawWeights {
			return MemCategoryKVCache
		}
		return MemCategoryWeights
	}
	return MemCategoryScratch
}

func isWeightNVTX(lower string) bool {
	for _, kw := range []string{"weight", "load_model", "model_load", "safetensor", "checkpoint", "param"} {
		if strings.Contains(lower, kw) {
			return true
		}
	}
	return false
}

func isKVNVTX(lower string) bool {
	for _, kw := range []string{"kv_cache", "kv_pool", "kvcache", "paged_kv", "token_to_kv", "hicache"} {
		if strings.Contains(lower, kw) {
			return true
		}
	}
	return false
}

func isGraphNVTX(nvtx string) bool {
	lower := strings.ToLower(nvtx)
	for _, kw := range []string{"cudagraph", "cuda_graph", "graph_capture", "prefill_b=", "decode_b=", "graph_bucket"} {
		if strings.Contains(lower, kw) {
			return true
		}
	}
	return false
}

func isScratchNVTX(lower string) bool {
	for _, kw := range []string{"scratch", "activation", "workspace", "forward", "step"} {
		if strings.Contains(lower, kw) {
			return true
		}
	}
	return false
}

func graphBucketName(ev timeline.MemoryEvent) string {
	if s := strings.TrimSpace(ev.NVTXRange); s != "" {
		return s
	}
	if ev.GraphID != 0 {
		return fmt.Sprintf("graph_%d", ev.GraphID)
	}
	if ev.Pool != 0 {
		return fmt.Sprintf("pool_0x%x", ev.Pool)
	}
	return ""
}

func classifyGraphBucketKind(name, nvtx string) string {
	combined := strings.ToLower(name + " " + nvtx)
	if strings.Contains(combined, "prefill") {
		return "prefill"
	}
	if strings.Contains(combined, "decode") {
		return "decode"
	}
	return "other"
}

func lookupNVTXRange(ev timeline.MemoryEvent, ranges []timeline.Range) string {
	var best string
	var bestDur int64 = -1
	for _, r := range ranges {
		if ev.Time < r.Start || ev.Time > r.End {
			continue
		}
		if ev.Thread != 0 && r.Thread != 0 && ev.Thread != r.Thread {
			continue
		}
		if ev.Process != 0 && r.Process != 0 && ev.Process != r.Process {
			continue
		}
		dur := r.End - r.Start
		if bestDur < 0 || dur < bestDur {
			bestDur = dur
			best = r.Name
		}
	}
	return best
}

func auditMemoryTimeline(cap *obsprofcore.Capture, report *Report) {
	if cap == nil || report == nil {
		return
	}
	journals, err := timeline.Journals(cap)
	if err != nil || len(journals) == 0 {
		return
	}
	records, err := timeline.Decode(journals, timeline.MaxRecords, obsprofcore.MaxCaptureInputBytes)
	if err != nil || len(records.MemoryTimeline) == 0 {
		return
	}
	summary := AnalyzeMemoryTimeline(records.MemoryTimeline, records.Ranges)
	if summary == nil || summary.PeakLiveBytes == 0 {
		return
	}
	report.MemoryTimeline = summary

	byCat := make(map[MemoryCategory]MemoryCategorySummary, len(summary.Categories))
	for _, c := range summary.Categories {
		byCat[c.Category] = c
	}

	finding := fmt.Sprintf(
		"GPU memory peak %.2f GiB live (%.2f GiB reserved): weights %.2f GiB, kv_cache %.2f GiB, graph_pools %.2f GiB, scratch %.2f GiB, fragmentation %.2f GiB",
		summary.PeakLiveGiB, summary.PeakReservedGiB,
		byCat[MemCategoryWeights].PeakGiB,
		byCat[MemCategoryKVCache].PeakGiB,
		byCat[MemCategoryGraphPools].PeakGiB,
		byCat[MemCategoryScratch].PeakGiB,
		byCat[MemCategoryFragmentation].PeakGiB,
	)

	rec := "Inspect memory-timeline breakdown to balance KV cache headroom against CUDA graph private pools and pool trim thresholds."
	if len(summary.DropPrefillBuckets) > 0 {
		top1 := summary.DropPrefillBuckets[0]
		all := summary.DropPrefillBuckets[len(summary.DropPrefillBuckets)-1]
		rec = fmt.Sprintf(
			"Dropping the largest prefill graph bucket (%s) frees %.2f GiB (dropping all %d prefill buckets frees %.2f GiB, leaving %.2f GiB in remaining graph pools).",
			strings.Join(top1.DroppedBuckets, ", "), top1.FreedGiB, all.DropCount, all.FreedGiB, all.RemainingGraphGiB,
		)
	} else if summary.PeakFragmentGiB > 0.5 {
		rec = fmt.Sprintf(
			"Pool/VMM fragmentation reached %.2f GiB; trim memory pools (cudaMemPoolTrimTo / cuMemPoolTrimTo) or lower release thresholds after warmup.",
			summary.PeakFragmentGiB,
		)
	}

	report.Items = append(report.Items, Item{
		Rule:                     "gpu-memory-breakdown",
		Severity:                 SeverityCost,
		Category:                 CategoryMemory,
		EvidenceLevel:            EvidenceObserved,
		NoRuntimeAttribution:     true,
		Finding:                  finding,
		ActionableRecommendation: rec,
		NextMeasurement:          "capture with --memory-timeline and NVTX range tags per graph bucket to verify GiB freed after dropping prefill buckets",
		magnitude:                fmt.Sprintf("%.2f GiB peak", summary.PeakReservedGiB),
	})
}
