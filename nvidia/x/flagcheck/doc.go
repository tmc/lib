// Package flagcheck reports, without running anything, whether a command
// line uses only flags its Go binary defines.
//
// [Load] reads the flags a command, or a package's test binary, registers
// for a target platform. It parses the Go source of the package and every
// non-standard package linked into the binary, as go list reports them for
// that GOOS and GOARCH, and collects each flag registered by a call such as
// flag.Bool("name", ...) or fs.StringVar(&v, "name", ...). The flags of a
// test binary are those registered on flag.CommandLine, including the
// testing package's test.* flags; a command also gets those of its own
// FlagSets, so every subcommand's flags count.
//
// [ParseGoTest] splits a go test command line as go test does: its own and
// the build flags, the package list, the flags it passes to every test
// binary, and those after -args. It reports the two placements that make
// go test fail before a test runs: an unknown flag before the package list,
// which go test cannot parse, and a flag the package defines whose name go
// test also takes, such as -n, which go test keeps for itself unless it
// follows -args. [CheckGoTest] does that and checks every flag passed to the
// test binaries against each package's [Set].
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package flagcheck
