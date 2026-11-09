package main

import (
	"math"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
)

// serveTraceBudget is owned by the serial serving step path. It estimates an
// admission probability from the observed baseline event rate. Forced tails
// are exempt; this target is not a hard ceiling on exported events.
type serveTraceBudget struct {
	minute time.Time
	events int
}

func (b *serveTraceBudget) selectStep(t servesettings.Tracing, step uint64, now time.Time, ttft, itl time.Duration, failed bool, events int) (bool, int, string) {
	forced := failed && t.TailKeepOnError || t.TailTTFTThresholdMS > 0 && float64(ttft)/float64(time.Millisecond) >= t.TailTTFTThresholdMS || t.TailITLThresholdMS > 0 && float64(itl)/float64(time.Millisecond) >= t.TailITLThresholdMS
	if forced {
		return true, 1, "tail"
	}
	minute := now.Truncate(time.Minute)
	if !minute.Equal(b.minute) {
		b.minute = minute
		b.events = 0
	}
	b.events += events
	n := max(1, t.BaselineSampleOneInN)
	if t.ContinuousEventsPerMinute > 0 {
		elapsed := max(1, math.Ceil(now.Sub(minute).Seconds()))
		predicted := float64(b.events) * 60 / elapsed
		targetN := int(min(1e9, math.Ceil(predicted/float64(t.ContinuousEventsPerMinute))))
		n = max(n, targetN)
	}
	if step%uint64(n) != 0 {
		return false, 0, "baseline_sample"
	}
	return true, n, "baseline"
}
