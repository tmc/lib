package main

const (
	// servePrefillRows is the default per-step row budget, including decode rows.
	servePrefillRows    = 512
	serveMixedRows      = 512
	serveMaxPrefillRows = 4096
	serveDecodeRows     = 64
	// Bound allocation and matrix-plan growth for this experimental policy.
	serveBurstPrefillMax = 4096
)

func burstPrefillCapacity(tokens int) int {
	return max(servePrefillRows, (tokens+31)/32*32)
}

// serveStepRowBudget returns the row budget of a step with decodeRows decode
// rows when prefill-only steps have budget prefillOnlyRows.
func serveStepRowBudget(decodeRows, prefillOnlyRows int) int {
	if decodeRows > 0 {
		return serveMixedRows
	}
	if prefillOnlyRows <= 0 {
		return servePrefillRows
	}
	return prefillOnlyRows
}
