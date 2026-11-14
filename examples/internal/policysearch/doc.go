// Package policysearch searches serving policies for goodput at an SLO.
//
// A search scores every Candidate in every Cell with an Evaluator and
// extracts one deployment: the candidate whose worst relative shortfall
// against the per-cell best is smallest. The objective is goodput at the
// SLO: a cell's requests per second, counted only when TTFT p99 and ITL p99
// both meet their targets.
//
// Simulator evaluates candidates with pdsim. NodeCandidates enumerates the
// node-level space on two or more GPUs: static prefill/decode/mixed role
// splits, router policies for mixed GPUs, and dynamic role switching
// thresholds, each named by its NodeTheta encoding. HandGrid enumerates the
// single-GPU hand grid of chunk sizes and green-context splits, each named
// by its GPUTheta encoding; run per cell, its per-cell best is the
// hand-tuned bar.
//
// Under open-loop arrivals, optionally with a concurrency cap, goodput is
// a rate: PoissonGoodput runs a goodput.Ladder, the definition shared with
// servebench's hardware ladder, against the simulator, and RateEvaluator
// scores every candidate of a search that way. Lane55Arms maps
// llama-infer's two-GPU serve.pd_roles arms onto pdsim.
//
//	sim := &policysearch.Simulator{Config: cfg, SLO: slo}
//	res, err := policysearch.Search(sim, policysearch.NodeCandidates(2), cells)
//	fmt.Print(res.Table(slo))
package policysearch
