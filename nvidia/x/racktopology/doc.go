// Package racktopology describes the shape of a GPU rack: how many compute
// trays it has, how many GPUs each tray holds, and how many trays are kept
// as warm spares.
//
// A [Topology] records counts only, so a results bundle can carry it
// without naming hosts. Ranks are numbered tray by tray: rank r is GPU
// r%GPUsPerTray of tray r/GPUsPerTray. Spare trays are the last ones.
//
// Packages that model trays (rackemu, rankgroup, nvl72) take a Topology
// rather than a bare GPUs-per-tray count, so they agree on which ranks
// share a tray.
package racktopology
