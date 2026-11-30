package main

import (
	"encoding/json"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// adviseEnvironmentNote compares only the settings both captures were asked to
// record. The complete environment digest also covers per-run collector values.
func adviseEnvironmentNote(base, target *cudaprof.Capture) string {
	a, b := adviseEnvironment(base), adviseEnvironment(target)
	if a == nil && b == nil {
		return ""
	}
	if a == nil || b == nil ||
		!slices.Equal(slices.Compact(slices.Sorted(slices.Values(a.StampedFor))),
			slices.Compact(slices.Sorted(slices.Values(b.StampedFor)))) {
		return "Environment stamps are missing or cover different selections. Matching runtime settings are unverified."
	}
	var changed []string
	for key, value := range a.Env {
		if other, ok := b.Env[key]; !ok || value != other {
			changed = append(changed, key)
		}
	}
	for key := range b.Env {
		if _, ok := a.Env[key]; !ok {
			changed = append(changed, key)
		}
	}
	if len(changed) == 0 {
		return ""
	}
	slices.Sort(changed)
	for i := range changed {
		changed[i] = strconv.QuoteToASCII(changed[i])
	}
	return "Stamped runtime settings differ for " + strings.Join(changed, ", ") + ". Interpret timing deltas in the context of these setting changes."
}

func adviseEnvironment(cap *cudaprof.Capture) *targetEnvironment {
	var metadata struct {
		Status struct {
			Target *targetEnvironment `json:"target_environment"`
		} `json:"status"`
	}
	if err := json.Unmarshal(cap.Files["capture-status.json"], &metadata); err != nil {
		return nil
	}
	target := metadata.Status.Target
	if target == nil || len(target.StampedFor) == 0 {
		return nil
	}
	return target
}
