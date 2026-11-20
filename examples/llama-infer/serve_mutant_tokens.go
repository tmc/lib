//go:build !tpu

package main

// mutateTokens applies the loaddep or flip mutant to a decode step's
// next tokens.
func mutateTokens(next []int32, rows []serveRow) {
	for j := range next {
		r := rows[j]
		switch serveMutant {
		case "loaddep":
			if len(rows) > 1 && r.pos%16 == 15 {
				next[j]++
			}
		case "flip":
			if (uint32(r.pos)*2654435761^uint32(next[j])*40503)>>26 == 0 {
				next[j]++
			}
		}
	}
}
