//go:build linux && cupti_physical

package cuptipmsampling_test

import (
	"errors"
	"math"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuptipmsampling"
)

// TestPhysicalCollector samples an idle device for 200 ms with a Drain
// halfway, while sampling runs. With an image that holds the run, samples
// must tile it in time order with finite values. With an image of 16
// samples, the first Drain must report ErrImageFull.
func TestPhysicalCollector(t *testing.T) {
	withContext(t)
	t.Run("whole run", func(t *testing.T) { physicalCollector(t, 4096) })
	t.Run("image full", func(t *testing.T) { physicalCollector(t, 16) })
}

func physicalCollector(t *testing.T, imageSamples uint32) {
	const (
		metric   = "sm__cycles_elapsed.avg"
		interval = 100 * time.Microsecond
		run      = 200 * time.Millisecond
	)
	c, err := cuptipmsampling.NewCollector(cuptipmsampling.CollectorConfig{Metrics: []string{metric}, Interval: interval, ImageSamples: imageSamples})
	if c != nil {
		t.Cleanup(func() {
			if err := c.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	if err != nil {
		t.Fatal(err)
	}
	if err := c.Start(); err != nil {
		t.Fatal(err)
	}
	t0, err := cuptipmsampling.Timestamp()
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(run / 2)
	if err := c.Drain(); err != nil {
		if imageSamples < 1000 && errors.Is(err, cuptipmsampling.ErrImageFull) {
			t.Logf("drain: %v", err)
			return
		}
		t.Fatal(err)
	}
	if imageSamples < 1000 {
		t.Fatalf("drain of a %d-sample image after %v: no error, want ErrImageFull", imageSamples, run/2)
	}
	time.Sleep(run / 2)
	t1, err := cuptipmsampling.Timestamp()
	if err != nil {
		t.Fatal(err)
	}
	samples, err := c.Stop()
	if errors.Is(err, cuptipmsampling.ErrOverflow) {
		t.Fatalf("%v after %d samples", err, len(samples))
	}
	if err != nil {
		t.Fatal(err)
	}
	var covered uint64
	for i, s := range samples {
		v := s.Values[metric]
		if s.Index != uint(i) || s.EndTimestamp <= s.StartTimestamp || math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			t.Fatalf("sample %d = %+v", i, s)
		}
		if i > 0 && s.StartTimestamp < samples[i-1].EndTimestamp {
			t.Fatalf("sample %d starts at %d before sample %d ends at %d", i, s.StartTimestamp, i-1, samples[i-1].EndTimestamp)
		}
		if s.StartTimestamp < t1 && s.EndTimestamp > t0 {
			covered += min(s.EndTimestamp, t1) - max(s.StartTimestamp, t0)
		}
	}
	if want := uint64(t1-t0) * 9 / 10; covered < want {
		t.Fatalf("samples cover %d ns of the %d ns run, want at least %d (%d samples)", covered, t1-t0, want, len(samples))
	}
	t.Logf("%d samples, %d ns of %d ns covered, interval %v, image %d samples", len(samples), covered, t1-t0, interval, imageSamples)
}
