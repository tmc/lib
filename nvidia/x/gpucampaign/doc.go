// Package gpucampaign runs the phases of a bounded GPU measurement campaign
// as subprocesses and records a receipt for each, so that a campaign that
// loses its GPU, overruns its time or crashes still says what ran.
//
// A [Runner] owns one monotonic deadline. A phase starts only if its whole cap
// fits in the time left. On Unix it runs in its own process group; cancellation
// attempts to stop that group. Group signalling does not contain children that
// escape the group or guarantee termination when the kernel denies a signal.
// On Linux the runner retains the unreaped leader until group cancellation is
// quiescent. Unknown cleanup latches later GPU phases NOT_RUN. It requires sole
// ownership of waiting for the child, without another or automatic reaper.
// Before trusting a zero exit code or parsing JSON output, the runner inspects
// the phase's output with [DetectTerminalCUDAError]; if a GPU phase logs a
// terminal CUDA fault (illegal memory access, device-side assert, Xid, or lost
// device), or if its post-failure health check fails (see
// [github.com/tmc/lib/nvidia/x/gpuhealth]), the runner latches the GPU as lost
// and marks every later GPU phase NOT_RUN with that reason. The in-memory
// diagnostic scan is bounded. Output beyond that bound is HOLD with unknown
// CUDA status, not a terminal diagnosis. If that phase uses the GPU, later GPU
// phases are skipped even if a fresh health probe passes. A configured full log
// is still retained.
//
// [WriteJSON] writes receipts atomically, so a reader never sees half a
// receipt from a killed campaign. [Runner.WriteCheckpoint] additionally
// verifies the runner's monotonic deadline before and after syncing the
// temporary file, refusing to commit (and rolling back) if the deadline
// expired during the operation or checkpoint I/O.
package gpucampaign
