package lower

import "github.com/tmc/lib/nvidia/x/tile/mega"

// ReadyPrelude holds the device and host-emulated primitives for epoch-tagged ready counters.
var ReadyPrelude = mega.ReadyPrelude

// PackReadyWord encodes an (epoch, count) pair into a 64-bit ready counter word.
func PackReadyWord(epoch, count uint32) uint64 { return mega.PackReadyWord(epoch, count) }

// UnpackReadyWord decodes a 64-bit ready counter word into (epoch, count).
func UnpackReadyWord(word uint64) (epoch, count uint32) { return mega.UnpackReadyWord(word) }

type readyWait = mega.ReadyWait

func readyWaitCUDA(ind string, waits []readyWait) string {
	return mega.ReadyWaitCUDA(ind, waits)
}
