// Package pdsim simulates dynamic prefill/decode separation controllers across
// GPU green-context SM splits, multi-GPU node roles, and fleet pools.
//
// The simulator models step-level continuous batching and prefill/decode
// interference calibrated against measured NVIDIA L4 (sm_89, 58 SMs) Llama-3.2-1B
// server traces from commit 30701de16. It evaluates three policy families—static
// splits, reactive queue/SLO controllers, and predictive arrival/length
// controllers—across three actuator levels:
//
//   - LevelGPU: within-GPU CUDA 12.9 Green Context SM partitioning (~10 ms step
//     reconfiguration granularity, zero KV transfer bytes).
//   - LevelNode: within-node per-GPU prefill/decode/mixed role assignment (~2 s
//     drain/reconfiguration scale, PCIe/NVLink KV cache transfer).
//   - LevelFleet: across-fleet prefill and decode pool sizing (~15 s
//     reconfiguration scale, network KV cache transfer).
//
// Admission uses the serving scheduler's rule, continuousbatch.Admit.
// SimConfig.Planner runs each single-GPU step as the serving
// continuousbatch.StepPlanner chooses it, priced by the cost model, which
// is itself a planner StepPredictor. CostModel.Envelope records where the
// step costs were measured; SimMetrics.ExtrapolatedSteps counts the steps
// outside it.
//
// RegimeCostModel binds a regime-conditioned pdcost model to one serving
// configuration and converts it to a CostModel. Terms carry the measured
// contention and KV transfer costs fitted apart from the step costs. Score
// runs a workload under that model.
//
// Basic usage:
//
//	model := pdsim.DefaultL4Llama1BCostModel()
//	reqs := pdsim.GenerateServebenchSet("var", 1, 1, 128,
//		pdsim.UniformDist(200, 400), pdsim.UniformDist(32, 256))
//	cfg := pdsim.DefaultSimConfig(model, pdsim.LevelGPU, 1)
//	m := pdsim.RunClosedLoop(cfg, pdsim.NewStaticMixedPolicy(), reqs, 16)
//	fmt.Printf("tok/s=%.0f ttft_p99=%.0fms\n", m.ThroughputTokPerSec, m.TTFTP99MS)
package pdsim
