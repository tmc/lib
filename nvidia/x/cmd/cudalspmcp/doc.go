// Command cudalspmcp serves an MCP stdio harness that combines a virtualized
// txtar workspace, tree-sitter structural AST editing, multi-language cudalsp
// analysis, and staged host-CPU correctness verification.
//
// Agents interact exclusively with virtual paths in an in-memory [txtar.VFS]
// seeded from a txtar archive (-seed) or read-only directory snapshot (-root).
// Files not explicitly listed in -writable default to read-only. Locked CUDA
// __global__ entries (-lock-entries) are enforced on every edit via
// [astedit.CheckCUDASignatureLock].
//
// Every check_correctness and export_txtar call writes a self-contained,
// deterministic txtar bundle into the server-owned -out-dir containing all
// read-only seed files, writable kernels and headers, unified diffs, LSP
// diagnostics, correctness oracle reports, iteration logs, and a SHA-256
// manifest. A kernelreceipt/v0 file is included only when real compiled
// baseline and candidate identities are supplied; HostEmu-only runs never
// fabricate one.
//
// Set -receipt-nvcc to compile both device artifacts offline for the
// structured launch in -fixture. The resulting receipt records the static
// contract check and leaves device parity and timing unmeasured.
//
// # Flags
//
//	-seed <path.txtar>       seed virtual workspace archive
//	-root <dir>              snapshot a directory read-only into VFS (alternative to -seed)
//	-writable <comma-list>   virtual paths agents are allowed to edit
//	-lock-entries <list>     comma-separated CUDA __global__ entry names with locked signatures
//	-fixture <path.json>     JSON fixture spec for HostEmu correctness checks
//	-receipt-nvcc <path>     offline nvcc command for device receipt emission
//	-receipt-arch <sm>       offline device receipt cubin target (default sm_90)
//	-profile <path.json>     validated cudaprof/advise report JSON attached with provenance
//	-lsp-addr <addr>         optional loopback tcp or unix cudalsp daemon socket for LSP tools
//	-out-dir <dir>           server-owned output directory for iter-NNN.txtar and latest.txtar
//	-feedback-dir <dir>      private (0700) directory for agent feedback; empty disables send_feedback
//
// # MCP Tools
//
// Virtual workspace & AST editing:
//   - vfs_list: list virtual files with mode, lang, rev, bytes, and sha256
//   - vfs_read: read by 1-based line range or AST symbol and part (whole/body)
//   - vfs_ast_outline: structural AST outline or bounded tree-sitter query
//   - vfs_edit: atomic CAS edit with syntax gate, signature lock, and LSP sync
//   - vfs_diff: unified diff between two workspace revisions
//   - vfs_revert: revert virtual workspace to a prior revision
//
// LSP intelligence:
//   - lsp_diagnostics: diagnostics across Go, CUDA, TileIR, PTX, SASS, and cudaprof
//   - lsp_hover: hover markdown at (path, line, col)
//   - lsp_correlate: provenance-verified cross-layer correlation at (path, line, col)
//   - lsp_link_artifacts: register an explicit SHA-256 provenance link between layers
//   - lsp_profile_advise: validated cudaprof/advise findings with evidence classes
//
// Correctness & txtar output:
//   - check_correctness: run staged static + HostEmu verification and write iter-NNN.txtar
//   - export_txtar: write an on-demand complete txtar bundle to -out-dir
//
// Feedback (enabled when -feedback-dir is set):
//   - send_feedback: record structured agent feedback locally and in feedback/agent_feedback.jsonl
//
// Session notebook & replay (E1BE-compatible):
//   - session_start: start a tracked research session with goal, base, and tier
//   - hypothesis_add: add a falsifiable hypothesis returning H<n>
//   - hypothesis_update: append-only hypothesis status transition with evidence and note
//   - attempt_begin: open a tracked attempt with hypothesis_id or 'explore' and optional acts_on
//   - attempt_end: close an attempt with status, notes, and content-addressed profile refs
//   - session_export_txtar: export a deterministic per-session txtar archive
//   - session_conclude: conclude the active session with a summary
//   - session_list: list all notebook sessions (observe tier)
//   - session_read: read structured state for a session (observe tier)
//
// Closed-loop advise (E1BE-compatible):
//   - advise_findings: ranked, source-correlated advise findings with closed-loop stats (observe tier)
//   - advise_stats: aggregate rule/device outcome statistics with sample count n (observe tier)
//   - advise_feedback: local audited feedback on findings; rejects corrections without evidence
//
// # CLI Subcommands
//
//	cudalspmcp session replay [flags] <session.txtar>
//	    Parse a session .txtar, re-apply each attempt's patch onto base in a
//	    fresh harness, re-run checks, and print a structured JSON regression report.
package main
