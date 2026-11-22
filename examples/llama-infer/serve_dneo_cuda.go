//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	pd "github.com/tmc/lib/nvidia/x/nn/spec/paralleldraft"
)

// A serveDNeo drafts the speculative steps of one sequence at a time with
// a DNeo drafter (paralleldraft.DeviceDNeo), conditioned on the target's
// feature tap. A sequence whose context it cannot follow, such as one
// that skipped prefill rows through the prefix cache, decodes without
// drafts until its slot starts a new sequence.
type serveDNeo struct {
	step   *serveStep
	module *pd.Module
	stream *cuda.Stream
	d      *pd.DeviceDNeo

	slot   int
	gen    uint64
	broken bool
	// staged is the verification rows Ran staged for Verified.
	staged int
	// Err is the first error the drafter hit; it then stops drafting.
	Err error
}

// newServeDNeo loads the DNeo checkpoint in dir for b's target, sets the
// target's feature tap, and makes it b's drafter.
func newServeDNeo(b *serveBackend, dir string) (*serveDNeo, error) {
	host, err := pd.LoadDNeo(dir)
	if err != nil {
		return nil, err
	}
	s, c := b.step, host.Config
	w := b.engine.weights
	if c.Hidden != s.cfg.HiddenSize || c.Vocab != s.cfg.VocabSize || c.NumTargetLayers != len(s.layers) {
		return nil, fmt.Errorf("dneo: drafter for hidden %d vocab %d layers %d, target has %d %d %d",
			c.Hidden, c.Vocab, c.NumTargetLayers, s.cfg.HiddenSize, s.cfg.VocabSize, len(s.layers))
	}
	if c.BlockSize > serveVerifyRows {
		return nil, fmt.Errorf("dneo: block of %d rows, verification takes at most %d", c.BlockSize, serveVerifyRows)
	}
	if w.EmbedTokens.dtype != WeightBF16 || w.LMHead.dtype != WeightBF16 {
		return nil, errors.New("dneo: needs bfloat16 target embedding and head")
	}
	sd := &serveDNeo{step: s, slot: -1}
	err = s.dev.WithContext(func() error {
		var err error
		if err = s.setFeatureTap(c.TargetLayers); err != nil {
			return err
		}
		if sd.module, err = pd.Load(s.dev); err != nil {
			return err
		}
		if sd.stream, err = s.dev.NewStream(); err != nil {
			return err
		}
		sd.d, err = pd.NewDeviceDNeo(s.dev, sd.module, sd.stream, host, w.EmbedTokens.half, w.LMHead.half, s.cfg.MaxSeqLen, s.maxRows)
		return err
	})
	if err != nil {
		return nil, errors.Join(fmt.Errorf("dneo: %w", err), sd.Close())
	}
	b.setDrafter(sd)
	return sd, nil
}

// Close frees the drafter. It does not remove it from its backend.
func (sd *serveDNeo) Close() error {
	return sd.step.dev.WithContext(func() error {
		var err error
		if sd.d != nil {
			err = errors.Join(err, sd.d.Close())
		}
		if sd.stream != nil {
			err = errors.Join(err, sd.stream.Close())
		}
		if sd.module != nil {
			err = errors.Join(err, sd.module.Close())
		}
		return err
	})
}

func (sd *serveDNeo) fail(err error) {
	if sd.Err == nil {
		sd.Err = err
	}
	sd.broken = true
}

// Ran stages the features of the step's rows of the drafted sequence.
func (sd *serveDNeo) Ran(rows []serveRow, verify bool) {
	if sd.Err != nil {
		return
	}
	if sd.staged > 0 {
		sd.broken, sd.staged = true, 0 // a verification Verified never saw
	}
	tap := sd.step.tap
	err := sd.step.dev.WithContext(func() error {
		// The tap was written on the step's stream.
		if err := sd.step.stream.Synchronize(context.Background()); err != nil {
			return err
		}
		for i := 0; i < len(rows); {
			r := rows[i]
			j := i + 1
			for j < len(rows) && rows[j].slot == r.slot && rows[j].seq == r.seq && rows[j].pos == rows[j-1].pos+1 {
				j++
			}
			if r.pos == 0 {
				sd.slot, sd.gen, sd.broken = r.slot, r.seq, false
				sd.d.Reset()
			}
			if r.slot == sd.slot && r.seq == sd.gen && !sd.broken {
				if r.pos != sd.d.Prefix() {
					sd.broken = true
				} else {
					if err := sd.d.Stage(tap.buf, i, j-i, sd.step.maxRows, r.pos); err != nil {
						return err
					}
					if verify {
						sd.staged = j - i
					} else if err := sd.d.Commit(j-i, j-i); err != nil {
						return err
					}
				}
			}
			i = j
		}
		// The next step overwrites the tap.
		return sd.stream.Synchronize(context.Background())
	})
	if err != nil {
		sd.fail(fmt.Errorf("dneo: %w", err))
	}
}

// Draft drafts the tracked sequence.
func (sd *serveDNeo) Draft(slot int, gen uint64, current int32, pos, k int) []int32 {
	if sd.Err != nil || sd.broken || slot != sd.slot || gen != sd.gen || pos != sd.d.Prefix() {
		return nil
	}
	var draft []int32
	err := sd.step.dev.WithContext(func() error {
		var err error
		draft, err = sd.d.Draft(current, pos)
		return err
	})
	if err != nil {
		sd.fail(fmt.Errorf("dneo: %w", err))
		return nil
	}
	return draft[:min(k, len(draft))]
}

// Verified commits the anchor and accepted rows of the staged verification
// and keeps the rest as rejection memory.
func (sd *serveDNeo) Verified(slot int, gen uint64, accepted int) {
	n := sd.staged
	sd.staged = 0
	if sd.Err != nil || sd.broken || slot != sd.slot || gen != sd.gen || n == 0 {
		return
	}
	err := sd.step.dev.WithContext(func() error { return sd.d.Commit(min(1+accepted, n), n) })
	if err != nil {
		sd.fail(fmt.Errorf("dneo: %w", err))
	}
}
