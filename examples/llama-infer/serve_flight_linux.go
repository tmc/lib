//go:build linux && !tpu

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"syscall"

	fr "github.com/tmc/lib/nvidia/x/cudaflightrecorder"
)

func (s *serveStep) enableFlightRecorder(slots int, opts serveFlightOptions) error {
	if err := opts.validate(); err != nil {
		return err
	}
	maxBytes, rate, sample := opts.MaxBytes, opts.PerMinute, opts.SampleEvery
	rt := s.reqTrace
	if rt == nil {
		return errors.New("serve flight recorder: requires request trace device ring and conflicts with legacy IKET mode")
	}
	rec, err := fr.New(fr.Config{Capacity: len(rt.bufs), MaxSnapshotBytes: int64(maxBytes) + 1<<20})
	if err != nil {
		return err
	}
	fail := func(err error) error { rec.Stop(); return err }
	if err := rec.Start(); err != nil {
		return fail(err)
	}
	budgets := fr.DefaultBudgets()
	budgets.HysteresisCount = 1
	budgets.MaxRetainedBytes = int64(maxBytes) + 2<<20
	budgets.MaxTenantCapturesPerHour = rate * 60
	coord, err := fr.NewEscalationCoordinator(rec, budgets, fr.WithCaptureWriterFactory(fr.NewDirectoryWriterFactory(opts.Dir)))
	if err != nil {
		return fail(err)
	}
	cleanup := func() error { err := coord.Stop(); rec.Stop(); return err }
	if err := coord.Arm(); err != nil {
		return errors.Join(err, cleanup())
	}
	tail, err := fr.NewTailRecorder(rec, coord, fr.TailConfig{EncodeSnapshot: (&flightSpanEncoder{cfg: rt.cfg, budget: opts.eventBudget}).encode, MaxSteps: len(rt.bufs) + 1, MaxBytes: maxBytes, Predecessors: len(rt.bufs), SnapshotsPerMinute: rate, StepThreshold: opts.StepThreshold, TTFTTarget: opts.TTFTTarget, ITLTarget: opts.ITLTarget, SampleEvery: uint64(sample), TenantID: "llama-serve"})
	if err != nil {
		return errors.Join(err, cleanup())
	}
	ts, err := newServeTimestampBracket(s.dev, s.arena)
	if err != nil {
		return errors.Join(err, cleanup())
	}
	cal, calErr := calibrateDeviceGlobaltimer(s.dev, s.stream, ts)
	if err := errors.Join(calErr, ts.close()); err != nil {
		return errors.Join(err, cleanup())
	}
	rt.flightCalibration, err = json.Marshal(cal)
	if err != nil {
		return errors.Join(err, cleanup())
	}
	f, err := newServeFlightRecorder(tail, max(5*slots, 1), len(rt.bufs)+1, func(err error) { fmt.Fprintln(os.Stderr, "serve flight recorder:", err) })
	if err != nil {
		return errors.Join(err, cleanup())
	}
	f.ignoreErrors = opts.ignoreErrors
	if opts.TestDelayStep > 0 {
		f.delay, err = s.newFlightDelay(opts.TestDelayStep, uint64(opts.TestDelay))
		if err != nil {
			_ = f.close()
			return errors.Join(err, cleanup())
		}
	}
	f.cleanup = func() error {
		var err error
		if f.delay != nil {
			err = f.delay.close()
		}
		return errors.Join(err, cleanup())
	}
	rt.queue.limit = len(rt.bufs)
	rt.flight = f
	rt.flightSlots = make(chan int, len(rt.bufs))
	for i := range rt.bufs {
		rt.flightSlots <- i
	}
	signals := make(chan os.Signal, 1)
	stop := make(chan struct{})
	signal.Notify(signals, syscall.SIGUSR2)
	manualDone := make(chan struct{})
	f.stopManual = func() { signal.Stop(signals); close(stop); <-manualDone }
	go func() {
		defer close(manualDone)
		for {
			select {
			case <-stop:
				return
			case <-signals:
				f.mu.Lock()
				id := f.latest
				f.mu.Unlock()
				if _, err := tail.Trigger(context.Background(), "manual", []uint64{id}); err != nil {
					f.report(err)
				}
			}
		}
	}()
	fmt.Fprintf(os.Stderr, "serve flight recorder: enabled device_ring_bytes=%d slots=%d host_payload_limit=%d\n", len(rt.bufs)*rt.bufs[0].Len(), len(rt.bufs), maxBytes)
	return nil
}
