//go:build linux && !tpu

package main

import (
	"context"
	"os"
	"sort"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/cudaroofline/streamread"
)

// TestDecodeFloor reports each decode step of the serving step against its
// floor: the step's bytes at this host's measured streaming-read ceiling
// (see cudaroofline.BandwidthRecordDir; nvidia/x/cmd/streamceiling writes
// it), plus one graph launch and synchronize. It fails if a step's device
// time is below its memory floor, which would mean the byte count or the
// ceiling is wrong. Run it with LLAMA_DECODE_FLOOR=1.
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
	for _, b := range []int{1, 4, 16} {
		rows := make([]serveRow, b)
		outs := make([]int, b)
		for i := range rows {
			rows[i] = serveRow{token: 1234, slot: i, pos: ctxLen}
			outs[i] = i
		}
		var walls []time.Duration
		for range 50 {
			start := time.Now()
			if _, err := step.run(ctx, rows, outs); err != nil {
				t.Fatal(err)
			}
			walls = append(walls, time.Since(start))
		}
		sort.Slice(walls, func(i, j int) bool { return walls[i] < walls[j] })
		wall := walls[len(walls)/2]
		dev := graphTime(t, step, rows)

		bytes, err := decodeStepBytes(eng.mCfg, decodeWork{Rows: b, Context: ctxLen, WeightBytes: wb, HeadBytes: wb, KV: step.kvLayout.Codec})
		if err != nil {
			t.Fatal(err)
		}
		f, err := newDecodeFloor(model, bytes, float64(launchSync))
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("decode %d rows at context %d: wall %v, device %v", b, ctxLen, wall, dev)
		t.Logf("  wall:   %s", f.Report(float64(wall)))
		t.Logf("  device: %.2fx memory floor %.1f us", float64(dev)/f.MemoryNs, f.MemoryNs/1e3)
		j := model.Judge(cudaroofline.Operation{Name: "decode_step", Bytes: bytes}, uint64(dev))
		if j.Verdict != cudaroofline.VerdictAccepted {
			t.Errorf("decode %d rows: device time %v judged %s: %s", b, dev, j.Verdict, j.Reason)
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
