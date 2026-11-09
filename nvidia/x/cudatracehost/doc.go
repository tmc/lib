// Package cudatracehost collects Linux CUDA host API observations through BPF
// user probes or tracefs. It does not measure GPU completion or execute device
// BPF programs.
//
// Collection supports Linux amd64 SysV and arm64 AAPCS64 functions in resolved library files.
// Select exactly one API layer to avoid counting runtime-to-driver nesting as
// independent operations. The BPF backend records allocation output values on
// successful returns, kernel task births and exec identities, with explicit
// unavailable flags. Tracefs cannot recover saved allocation output arguments
// or verify thread birth identities. Both backends preserve raw observations.
//
// CUDA context lifetimes, device duration and pre-attachment history remain
// unavailable. Scheduler capture covers the attachment thread snapshot; BPF
// probes cover that snapshot unless bounded rescans are explicitly enabled. The manifest
// retains BPF snapshot TIDs, /proc starttime generations verified before and
// after attachment, and elapsed monotonic discovery/attachment boundaries.
// Discovery and attachment are blind intervals, not atomic thread coverage.
// Tracefs snapshot membership remains unavailable in that manifest. Perf uprobe
// inheritance is refused because it can prevent unprivileged thread creation. Ring loss
// counters and unknown tracefs loss are separate from API success.
// Optional user stacks are bounded frame-pointer observations, not complete
// language stacks. Async allocation observations describe queued host calls and
// do not establish allocation lifetime or GPU completion.
//
// BPF probes are per thread: each symbol costs an entry and a return
// attachment on every probed thread, against a bound of 256, so the 8-symbol
// default fits 16 threads. Open refuses a larger set before attaching and
// reports what fits ([CheckBudget]). Config.Threads probes listed threads;
// Config.SelectWindow probes only threads seen entering a selected symbol
// during a bounded discovery pass. A smaller [SymbolSet] fits more threads.
// The manifest records the process thread count, the selection and the
// excluded threads, whose calls are unobserved. A Go thread excluded by
// discovery can still call CUDA later when it runs another goroutine.
//
// Native arm64 privileged attachment remains unqualified.
//
// Historical pre-inheritance-fix CUDA safety failed. On driver 580.178.04, pre-initialization
// attachment returned CUDA_ERROR_OPERATING_SYSTEM from cuInit while the matched
// collector-off workload passed. The corrected snapshot-only amd64 collector
// passed a bounded L4 control. That receipt does not establish native arm64
// attachment, complete thread coverage or production overhead bounds.
//
// Config.ThreadRescanInterval opts BPF CUDA probes into bounded thread rescans.
// Each new attachment uses the existing ring and verifies process and task
// start-time tokens before and after attachment. The attempt history reports
// blind intervals; threads that start and exit between scans remain unknown.
// Scans stop on the first error or exhausted budget. Scheduler attachments
// remain the initial snapshot. Added-thread observations retain raw kernel
// identity, but derived call intervals are withheld for those threads.
// StopAndStats cancels and joins rescans before disabling probes and reading
// final counters. Missed calls during blind intervals have no measured count.
package cudatracehost
