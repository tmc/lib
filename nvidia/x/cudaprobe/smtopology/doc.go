// Package smtopology discovers which streaming multiprocessors of a CUDA
// device share a resource, by measurement on that device.
//
// One launch puts a block on every SM. The block on SM i, the victim,
// times its own work; the block on SM j, the interferer, uses the resource
// under test at the same time or just before; the others return at once.
// Every block reads %smid when it starts and when it ends, and a launch
// counts only if exactly one block ran on each of the two SMs, none moved,
// no bounded wait ran out and the two blocks' timestamps show the
// interference fell where it had to. The rest are discarded and counted.
//
// Each pair (i, j) is measured three ways in each of several fresh
// processes: with the interferer replaced by a register-only loop (the
// null arm), with the interferer, and with the null arm again. The
// coupling of a pair is the median over processes of victim(interfered) /
// victim(null). The second null arm gives null/null for every pair, and a
// pair is coupled only if its ratio exceeds a threshold derived from the
// spread of those; see [Matrix.Threshold]. The pair (i, i), one block
// doing both jobs, is the positive control: it must read as coupled
// wherever the two jobs together exceed what one SM holds.
//
// Two resources are measured:
//
//   - instruction cache: the victim runs one straight-line block of code,
//     the interferer another, sized so that the two together exceed what
//     one SM keeps close by;
//   - L2: the victim follows a chain through a small region it has just
//     read, after the interferer has streamed several times the L2 size.
//
// The launch landing gap per SM is not measured.
//
// A sweep need not visit every pair. [Rows] measures a few victims against
// every interferer; [NextVictims] picks more until every SM is a victim or
// in a set; [Confirm] then lists the pairs inside the sets found and a
// random sample of pairs predicted uncoupled. [Reduce] turns samples into
// a [Matrix], and [Sets] and [Nested] find the structure in it.
//
// The result is a [Record]: an envelope for one machine with a list of
// devices, each a [DeviceRecord] holding per resource the coupled sets,
// the footprint at which coupling begins where it was measured, the
// threshold used and the launches discarded, each with where it came
// from. A DeviceRecord describes the one device it was measured on and
// says so; nothing in it carries over to another device, another driver,
// or several devices. This package fills in one device per run and
// measures nothing between devices.
//
// The reduction is not about SMs. A [Pair] indexes units, and [Reduce],
// [Matrix.Threshold], [Matrix.Coupled], [Sets] and [Confirm] work for any
// units whose pairs were measured with the three arms.
//
// The device test runs only when SMTOPOLOGY_OUT names a directory to
// create, and skips without a CUDA device.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package smtopology
