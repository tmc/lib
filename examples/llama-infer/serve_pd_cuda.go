//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// servePDControlTick is how often the dynamic mode consults its policy.
const servePDControlTick = 10 * time.Millisecond

// newServePDRouterFor builds the two-GPU roles for engine, whose device is
// GPU 0: a copy of its weights and a serving backend on the other GPU, the
// KV copier between them, and a scheduler per GPU configured by sc. It
// returns the router and GPU 0's backend.
func newServePDRouterFor(engine *ModelEngine, cfg Config, slots int, settings *servesettings.Manager, sc continuousbatch.Config) (_ *servePDRouter, _ servingBackend, err error) {
	snapshot := settings.Snapshot()
	if err := validatePDSettings(snapshot); err != nil {
		return nil, nil, err
	}
	if engine.weights == nil || engine.weights.DType() != WeightBF16 {
		return nil, nil, errors.New("serve.pd_roles: requires bfloat16 serving weights")
	}
	for _, l := range engine.weights.Layers {
		if l.QBias.Len() != 0 || l.KBias.Len() != 0 || l.VBias.Len() != 0 {
			return nil, nil, errors.New("serve.pd_roles: replicating attention biases is not supported")
		}
	}
	count, err := cuda.DeviceCount()
	if err != nil {
		return nil, nil, fmt.Errorf("serve.pd_roles: device count: %w", err)
	}
	if count < 2 {
		return nil, nil, fmt.Errorf("serve.pd_roles: %d CUDA device visible, need 2", count)
	}
	peerOrd := 1
	if engine.dev.Ordinal() == 1 {
		peerOrd = 0
	}

	var cleanup []func() error
	defer func() {
		if err != nil {
			for i := len(cleanup) - 1; i >= 0; i-- {
				_ = cleanup[i]()
			}
		}
	}()
	b0, err := newServeBackend(engine, cfg, slots)
	if err != nil {
		return nil, nil, fmt.Errorf("serve.pd_roles: gpu %d backend: %w", engine.dev.Ordinal(), err)
	}
	cleanup = append(cleanup, func() error { b0.Close(); return nil })
	dev1, err := cuda.NewDevice(peerOrd)
	if err != nil {
		return nil, nil, fmt.Errorf("serve.pd_roles: open device %d: %w", peerOrd, err)
	}
	cleanup = append(cleanup, dev1.Close)
	b1, freeWeights, err := newServeReplicaBackend(engine, dev1, cfg, slots)
	if err != nil {
		return nil, nil, fmt.Errorf("serve.pd_roles: gpu %d backend: %w", peerOrd, err)
	}
	cleanup = append(cleanup, freeWeights)
	cleanup = append(cleanup, func() error { b1.Close(); return nil })
	for _, b := range []*serveBackend{b0, b1} {
		if err := b.setSettings(settings); err != nil {
			return nil, nil, fmt.Errorf("serve.pd_roles: settings: %w", err)
		}
	}
	// Each backend installed its own transition; neither may change alone.
	settings.SetTransition(func(context.Context, *servesettings.Snapshot, *servesettings.Snapshot, func()) error {
		return errors.New("serve.pd_roles: live settings changes are not supported")
	})
	copier, err := newServeKVCopier(b0.step, b1.step)
	if err != nil {
		return nil, nil, fmt.Errorf("serve.pd_roles: %w", err)
	}
	cleanup = append(cleanup, copier.close)

	stats := &servePDStats{}
	router, err := newServePDRouter(snapshot.Model.PDRoles, stats)
	if err != nil {
		return nil, nil, err
	}
	handoff := newServePDHandoff(b0, b1, copier, stats, engine.dev.Ordinal(), peerOrd)
	c0, c1 := sc, sc
	c0.ObserveRequest, c1.ObserveRequest = router.observer(0), router.observer(1)
	s0, err := continuousbatch.New(b0, c0)
	if err != nil {
		return nil, nil, fmt.Errorf("serve.pd_roles: gpu 0 scheduler: %w", err)
	}
	cleanup = append(cleanup, s0.Close)
	s1, err := continuousbatch.New(handoff, c1)
	if err != nil {
		return nil, nil, fmt.Errorf("serve.pd_roles: gpu 1 scheduler: %w", err)
	}
	// The router closes the schedulers; the rest is closed after them.
	router.close = func() error {
		b1.Close()
		b0.Close()
		return errors.Join(copier.close(), freeWeights(), dev1.Close())
	}
	router.run([2]servePDEngine{s0, s1}, handoff, servePDControlTick)
	return router, b0, nil
}

// newServeReplicaBackend copies engine's bfloat16 weights to dev and
// builds a serving backend there. Call free after closing the backend.
func newServeReplicaBackend(engine *ModelEngine, dev *cuda.Device, cfg Config, slots int) (_ *serveBackend, free func() error, err error) {
	w, staging, err := tpShardGPUWeightsWithStaging(engine.weights, engine.mCfg, 0, 1, dev, nil, true)
	if err != nil {
		return nil, nil, fmt.Errorf("copy weights to device %d: %w", dev.Ordinal(), err)
	}
	free = func() error { w.Free(); return nil }
	replica := &ModelEngine{dev: dev, weights: w, mCfg: engine.mCfg, tokenizer: engine.tokenizer}
	var b *serveBackend
	err = dev.WithContext(func() error {
		var err error
		b, err = newServeBackend(replica, cfg, slots)
		return err
	})
	if serr := releaseTPStagingWeights(w, staging); err == nil && serr != nil {
		b.Close()
		err = fmt.Errorf("free staging weights: %w", serr)
	}
	if err != nil {
		free()
		return nil, nil, err
	}
	return b, free, nil
}

// newServePDHandoff returns GPU 1's backend over local, prefilling on
// remote while split.
func newServePDHandoff(remote, local *serveBackend, copier *serveKVCopier, stats *servePDStats, remoteOrd, localOrd int) *servePDHandoff {
	cfg := local.step.cfg
	return &servePDHandoff{local: local, remote: remote, stats: stats, move: func(state *continuousbatch.State) (servePDTransfer, error) {
		t := servePDTransfer{RequestID: state.ID, Src: remoteOrd, Dst: localOrd, Positions: state.Position, Bytes: serveKVHandoffBytes(cfg, state.Position)}
		err := local.admitPrefilled(remote, state, func(srcSlot, dstSlot, positions int) error {
			var err error
			t.Start, t.End, err = copier.copy(srcSlot, dstSlot, positions)
			return err
		})
		if err != nil {
			remote.Release(state)
		}
		return t, err
	}}
}
