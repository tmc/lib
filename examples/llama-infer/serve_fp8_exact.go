//go:build !tpu

package main

import "fmt"

const exactFP8Width = 8

type exactFP8WaveKey struct{}

type exactFP8Wave struct {
	active bool
	final  bool
}

// exactFP8Waves preserves causal order within each slot and runs at most one
// token for a slot in any M8 launch. Different slots have disjoint KV writes.
func exactFP8Waves(rows []serveRow, slots int) ([][]int, error) {
	if slots < 1 || slots > exactFP8Width || len(rows) == 0 {
		return nil, fmt.Errorf("exact FP8: %d slots and %d rows", slots, len(rows))
	}
	var count, nextPos [exactFP8Width]int
	var waves [][]int
	for i, row := range rows {
		if row.slot < 0 || row.slot >= slots {
			return nil, fmt.Errorf("exact FP8: row %d has invalid slot %d", i, row.slot)
		}
		slot := row.slot
		wave := count[slot]
		if wave > 0 && row.pos != nextPos[slot] {
			return nil, fmt.Errorf("exact FP8: slot %d row %d is out of causal order", slot, i)
		}
		if wave == len(waves) {
			waves = append(waves, nil)
		}
		waves[wave] = append(waves[wave], i)
		count[slot]++
		nextPos[slot] = row.pos + 1
	}
	return waves, nil
}
