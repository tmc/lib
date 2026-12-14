// Command optloop runs an autonomous closed-loop PTX optimizer on a live CUDA
// device.
//
// Each proposed PTX candidate passes through two tiers without restarting the
// host process:
//
//   - Tier 0 (CPU gate): assembles PTX with ptxas -v, disassembles with
//     nvdisasm in memory, and runs sasslint.LintText to reject CALL.REL.NOINC
//     slowpaths, register spills, and occupancy register cliffs before
//     acquiring a GPU lease.
//   - Tier 1 (live GPU hot-swap): swaps admitted candidates in-process via
//     hotswap.Service.PushPTXWithAdmission on a green-context stream
//     (--sm-limit), verifies numerical parity against a CPU reference (rolling
//     back automatically on mismatch), and measures CUDA-event latency
//     normalized by NVML SM clock frequency.
//
// Results are written as a JSONL ledger (candidates.jsonl), a Pareto summary
// table (pareto.txt), and a machine-readable summary (summary.json) under
// --out.
package main
