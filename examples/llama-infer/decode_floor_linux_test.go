//go:build linux && !tpu

package main

import (
	"context"
	"os"
	"slices"
	"sort"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/cudaroofline/streamread"
)

// TestDecodeFloor reports the device span of the serving step's decode at
// 1, 4 and 16 rows against its floor: the step's bytes at this host's
// measured streaming-read ceiling (see cudaroofline.BandwidthRecordDir;
// nvidia/x/cmd/streamceiling writes it), plus one graph launch and
// synchronize. The arms run interleaved over rounds, with a repeat of the
// 1-row arm as a null control and a doubled launch count as a positive
// one. It fails if the positive control does not double or if a step's
// device time is below its memory floor, which would mean the byte count
// or the ceiling is wrong. Run it with LLAMA_DECODE_FLOOR=1.
func TestDecodeFloor(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" || os.Getenv("LLAMA_DECODE_FLOOR") == "" {
		t.Skip("LLAMA_MODEL_PATH or LLAMA_DECODE_FLOOR is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	const slots, ctxLen = 16, 300
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, slots)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	model := decodeFloorModel(t, step)
	launchSync := launchSyncTime(t, step)
	t.Logf("device %s, ceiling %.1f GB/s (%s), launch+sync %v", model.Ceiling.Device, model.Ceiling.PeakMemoryGBps, model.Ceiling.MemoryBasis(), launchSync)

	ctx := context.Background()
	prompt := make([]serveRow, ctxLen)
	for i := range prompt {
		prompt[i] = serveRow{token: int32(1000 + i), pos: i}
	}
	for slot := range slots {
		for i := range prompt {
			prompt[i].slot = slot
		}
		if _, err := step.run(ctx, prompt, []int{ctxLen - 1}); err != nil {
			t.Fatal(err)
		}
	}
	wb := 2
	if step.fp8 {
		wb = 1
	}
	// Each arm is a batch of rows timed over launches back-to-back graph
	// launches. b1-aa repeats b1 as a null control; b1-x2 doubles b1's
	// launches as a positive control: its span must double.
	const launches, rounds = 3, 12
	arms := []struct {
		name     string
		rows     int
		launches int
	}{
		{"b1", 1, launches},
		{"b1-aa", 1, launches},
		{"b4", 4, launches},
		{"b16", 16, launches},
		{"b1-x2", 1, 2 * launches},
	}
	span := make([][]float64, len(arms)) // ns per round
	for r := range rounds {
		for k := range arms {
			ai := (k + r) % len(arms)
			a := arms[ai]
			rows := make([]serveRow, a.rows)
			for i := range rows {
				rows[i] = serveRow{token: 1234, slot: i, pos: ctxLen}
			}
			span[ai] = append(span[ai], float64(graphSpan(t, step, rows, a.launches)))
		}
	}
	ratio := func(a, b int) (med float64, above, below int) {
		var rs []float64
		for r := range rounds {
			x := span[a][r] / span[b][r]
			rs = append(rs, x)
			switch {
			case x > 1:
				above++
			case x < 1:
				below++
			}
		}
		return medianOf(rs), above, below
	}
	aa, up, down := ratio(1, 0)
	t.Logf("A/A b1-aa/b1: median %.4f, %d above %d below, sign p %.3f", aa, up, down, signTestP(up, down))
	x2, _, _ := ratio(4, 0)
	t.Logf("positive control b1-x2/b1 span: median %.4f, want 2", x2)
	if x2 < 1.9 || x2 > 2.1 {
		t.Errorf("b1-x2/b1 span ratio %.4f, want 2: the span does not measure the launches", x2)
	}
	for ai, a := range arms[:4] {
		perStep := medianOf(span[ai]) / float64(a.launches)
		bytes, err := decodeStepBytes(eng.mCfg, decodeWork{Rows: a.rows, Context: ctxLen, WeightBytes: wb, HeadBytes: wb, KV: step.kvLayout.Codec})
		if err != nil {
			t.Fatal(err)
		}
		f, err := newDecodeFloor(model, bytes, float64(launchSync))
		if err != nil {
			t.Fatal(err)
		}
		lo, hi := slices.Min(span[ai]), slices.Max(span[ai])
		t.Logf("%s at context %d: device %.1f us/step (range %.1f-%.1f over %d rounds)", a.name, ctxLen, perStep/1e3, lo/float64(a.launches)/1e3, hi/float64(a.launches)/1e3, rounds)
		t.Logf("  %s", f.Report(perStep))
		j := model.Judge(cudaroofline.Operation{Name: "decode_step", Bytes: bytes}, uint64(perStep))
		if j.Verdict != cudaroofline.VerdictAccepted {
			t.Errorf("%s: device time %.0f ns judged %s: %s", a.name, perStep, j.Verdict, j.Reason)
		}
	}
}

// decodeFloorModel returns the roofline model of step's device at device
// residency, with this host's measured bandwidth record.
func decodeFloorModel(t *testing.T, step *serveStep) *cudaroofline.Model {
	t.Helper()
	name, err := step.dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	arch, err := streamread.Arch(step.dev.Raw())
	if err != nil {
		t.Fatal(err)
	}
	dir, err := cudaroofline.BandwidthRecordDir()
	if err != nil {
		t.Fatal(err)
	}
	records, err := cudaroofline.ReadBandwidthRecords(dir)
	if err != nil {
		t.Fatal(err)
	}
	host, err := os.Hostname()
	if err != nil {
		t.Fatal(err)
	}
	m, err := cudaroofline.NewHostModel(host, name, arch, cudaroofline.DeviceResident, records)
	if err != nil {
		t.Fatal(err)
	}
	if m.Ceiling.MemoryBasis() != cudaroofline.HostMeasuredCeiling {
		t.Fatalf("no device-resident bandwidth record for %s in %s; run nvidia/x/cmd/streamceiling", name, dir)
	}
	return m
}

// launchSyncTime returns the median wall time of launching an empty graph
// on step's stream and synchronizing the stream: the host cost every
// captured step pays at least once.
func launchSyncTime(t *testing.T, step *serveStep) time.Duration {
	t.Helper()
	var ds []time.Duration
	err := step.dev.WithContext(func() error {
		g, err := cudagraph.New(step.dev)
		if err != nil {
			return err
		}
		defer g.Destroy()
		e, err := g.Instantiate()
		if err != nil {
			return err
		}
		defer e.Destroy()
		for i := range 220 {
			start := time.Now()
			if err := e.Launch(step.stream); err != nil {
				return err
			}
			if err := step.stream.Synchronize(context.Background()); err != nil {
				return err
			}
			if i >= 20 {
				ds = append(ds, time.Since(start))
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	sort.Slice(ds, func(i, j int) bool { return ds[i] < ds[j] })
	return ds[len(ds)/2]
}
