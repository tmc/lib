// Package cudadevicetable holds GPU device facts that were read from a real
// device, separated from the ones that were not.
//
// Device tables in this module have been hand-written from datasheets: an
// architecture name mapped to a dozen integers, with nothing recording where
// any of them came from. That shape fails silently. A wrong shared-memory
// capacity does not produce an error, it produces an occupancy number that is
// plausible and wrong, and no arithmetic downstream can tell it from a right
// one. The same table is also maintained in more than one package, so two
// copies can disagree indefinitely without anything noticing.
//
// This package keeps one table, generated rather than typed, in which every
// value carries its own provenance:
//
//	Probed      read from a live device through a named driver attribute
//	Derived     computed from probed values in the same record
//	Unverified  hand-entered; no device has confirmed it
//	Reported    measured or read by someone outside this repository; no rows held here
//	Unknown     no source states it; the value is 0 and is not a reading
//
// The rule that makes the distinction hold is structural rather than
// editorial: a [Value] may claim [Probed] only if it names the
// driver.DevAttr constant it was read through, and [Table.Validate] rejects a
// record that breaks it. A datasheet figure cannot be relabelled as a
// measurement without also naming a real attribute to have measured it with,
// which is a check a test can run and a claim a reader can reproduce.
//
// The table is deliberately sparse. It holds architectures somebody has
// actually run [cmd/cudadevicetable] against, not every architecture the
// module can compile for; [Lookup] reports a miss for the rest rather than
// inventing a plausible entry. Absence here means nobody probed it, which is
// the honest answer and a useful one.
//
// The table holds a second kind of fact, keyed separately. [Architecture]
// describes silicon; [Target] describes what an assembler accepts for it.
// They are not the same question and cannot share a key: setmaxnreg is
// accepted at sm_90a and rejected at sm_90, which is one piece of hardware, so
// a table that normalized the feature suffix away would have to record one of
// those two answers wrongly.
//
// Feature facts are read with ptxas rather than a device, which is why the
// table can describe Hopper and GB200 while this project has only ever
// attached a GB10. The instrument bounds the claim, and the bound is worth
// stating plainly: an accepted fixture means the assembler emitted code for
// that target, not that the instruction is fast, not that it is correct on
// silicon, and not that any device here ran it. It is the answer to "will this
// build", which is the question the packages that consumed hand-written
// capability flags were actually asking.
//
// Two rules make the feature side hold. A [Probed] feature must name the
// ptxas invocation and the fixture that produced it, so a reader who doubts it
// can re-run it. And a feature rejected at every probed target is refused by
// [Table.Validate] rather than recorded: a fixture that assembles nowhere is
// broken, and its negatives are not measurements. That rule has already
// earned its place -- the first wgmma fixture written here used a constant
// matrix descriptor that segfaults ptxas 13.0.88, and a classifier reading any
// non-zero exit as "unsupported" reported wgmma unsupported on sm_90a, the one
// target that supports it.
//
// [Guard] turns the probed answers into the preprocessor condition a kernel
// tests before using a feature, in place of a hand-written list of
// __CUDA_ARCH_FEAT_ macros. testdata/guards.txt records nvcc evaluating
// every guard for every target, and a test checks each evaluation against
// the probe; rerun testdata/gen-guards.sh after changing either.
//
// A code generator planning for hardware nobody here has attached still
// needs SM counts and shared-memory limits, so the package also holds a
// datasheet: one [Profile] per product (H200, B200, GB300, GB10, ...), in
// which every value is [Unverified] and cites its source, or is [Unknown]
// where no source states it, as for Rubin's SM count. [LookupProfile]
// replaces a product's datasheet values with probed ones wherever this
// table holds a probe of that product, and answers feature questions from
// the probed targets. The datasheet is the one hand-entered table here; a
// generator that must not act on it can check each value's Source.
//
// A value someone outside this repository measured, or read from a driver,
// and reported is [Reported], with a note citing the report. Nothing here
// can reproduce it, but the lookups return it and planners use it like a
// datasheet figure; a result priced from it carries its Source and Note,
// so a reader can see it rests on an outside report. The GB300 Max-Q's
// SM count, L2 size, memory size, memory read rate, cold-code launch
// costs and copy rates are reported values.
//
// # Devices the table does not list
//
// Adding a device is a measurement and a file, not a change to this
// package. cmd/cudadevicetable -measure writes a [Facts] record of the
// attached device: its name and compute capability as the driver reports
// them, its driver attributes, total memory, a measured streaming-read
// rate, and whether a read-only file mapping can be read from a kernel,
// each with how it was measured and the conditions it was measured under.
// A record is keyed by the device's name, never by an architecture alone.
// [Register], or a path in $CUDADEVICETABLE_FACTS, supplies records to
// every lookup here at run time.
//
// A supplied record takes precedence over the built-in table value by
// value: what it measured replaces the built-in value for its device,
// probed or datasheet, and what it did not measure stays as built in. For
// a product the table does not list, the record alone makes the profile,
// and a value nothing measured is [Unknown], not a neighbour's. A device
// with neither a row nor a record is refused with [ErrUnknownDevice], as
// before. [BuiltinFacts] returns the embedded probes in the same form, and
// [Facts.Compare] lists where a record and the table disagree.
//
// The measuring procedure has been run on one device, a GB10; its record
// is testdata/facts-gb10.json.
//
// Regenerate on a host with the device attached:
//
//	go run ./cmd/cudadevicetable -update x/cudadevicetable/devices.json
//
// Regenerate the feature facts on any host with a CUDA toolchain:
//
//	go run ./cmd/cudadevicetable -ptxas /usr/local/cuda/bin/ptxas -update x/cudadevicetable/devices.json
//
// [ReadLocalityDomains] reads how many CUDA locality domains a device has
// and how many SMs each holds, and [Facts.LocalityDomains] reads the same
// from a record. A driver that predates the attributes leaves them
// unreported, which is not the same as one domain. B200-, GB200- and
// GB300-class parts are the devices expected to report more than one.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudadevicetable
