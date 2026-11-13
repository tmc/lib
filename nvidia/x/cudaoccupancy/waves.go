package cudaoccupancy

// Waves reports how a grid of blocks runs on a device that holds slots
// blocks at once, such as SMs times resident blocks per SM.
// The ratio is blocks/slots: 2.25 means two full waves and a last wave
// a quarter full. Rounds is the number of waves the device runs, the
// ratio rounded up. Both are zero when blocks or slots is not positive.
func Waves(blocks, slots int) (ratio float64, rounds int) {
	if blocks <= 0 || slots <= 0 {
		return 0, 0
	}
	return float64(blocks) / float64(slots), (blocks + slots - 1) / slots
}
