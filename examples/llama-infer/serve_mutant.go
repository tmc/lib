//go:build !servemutant_loaddep && !servemutant_flip && !servemutant_overflow && !servemutant_firstblock && !tpu

package main

// Planted serving mutants. Each is a known wrong behaviour that a gate in
// github.com/tmc/ais must catch, kept in the serving code so the gate is
// tested against the code it guards. serveMutant names the one a binary
// plants, or is empty. Only a file built with tag servemutant_NAME gives
// it a value (see serve_mutant_*.go), and such a build says so on stderr;
// two tags at once fail to compile. TestServeMutantsGated checks this.
//
//   - loaddep: in a decode step of more than one row, every sixteenth
//     position emits the next token ID, so a request's output depends on
//     what else is in the batch.
//   - flip: about one position in 64, chosen by a hash of the position
//     and token, emits the next token ID: outputs are deterministic and
//     independent of load, but not the baseline's, as an engine labelled
//     bit-identical that is not.
//   - overflow: requests past the context limit are admitted, and a
//     decode row past the slot's last position writes, in bounds, into
//     the next slot's rows, as an engine without bounds checks would.
//   - firstblock: the in-place slot match compares only the first block
//     of a prompt with the slot's resident tokens and trusts the rest, as
//     a slot table keyed on a request's first cache block does.
var serveMutant string
