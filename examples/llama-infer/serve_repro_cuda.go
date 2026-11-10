//go:build !darwin && !tpu

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/tmc/lib/examples/internal/stepreproducer"
	fr "github.com/tmc/lib/nvidia/x/cudaflightrecorder"
)

// Reproducer KV readback and disk bounds. Pages must also fit one
// flight recorder bundle.
const (
	serveReproPrefillKVBytes = 1 << 30
	serveReproPagesKVBytes   = 240 << 20
	serveReproDiskBytes      = 4 << 30
)

// A serveReproCapture keeps a reproducer of each step whose flight
// recorder bracket reaches the step threshold. It runs on the step's
// goroutine with the step locked, so its KV readback holds the next step
// back; at most perMinute steps a minute pay for one.
type serveReproCapture struct {
	source      string
	threshold   time.Duration
	perMinute   int
	weightsHash string
	moduleHash  string
	shadow      *stepreproducer.Shadow
	report      func(error)
	recent      []time.Time

	queue chan serveReproBundle
	disk  *fr.SnapshotDiskManager
	done  chan struct{}

	mu                           sync.Mutex
	kept, refused, limited, lost uint64
}

type serveReproBundle struct {
	r  *fr.Reproducer
	kv []byte
}

// enableReproducers keeps reproducers of slow steps under dir/reproducers.
// modelHash is serveModelHash of the served model.
func (s *serveStep) enableReproducers(dir, source, modelHash string, threshold time.Duration, perMinute int, report func(error)) error {
	if s.tp != nil {
		return errors.New("serve reproducers: tensor-parallel steps are unsupported")
	}
	if source != fr.KVPrefill && source != fr.KVPages {
		return fmt.Errorf("serve reproducers: unknown kv source %q", source)
	}
	if threshold <= 0 || perMinute <= 0 {
		return errors.New("serve reproducers: need a positive step threshold and rate")
	}
	weights, err := stepreproducer.WeightsHash(modelHash)
	if err != nil {
		return fmt.Errorf("serve reproducers: %w", err)
	}
	module, err := s.serveModuleHash()
	if err != nil {
		return fmt.Errorf("serve reproducers: %w", err)
	}
	disk, err := fr.NewSnapshotDiskManager(filepath.Join(dir, "reproducers"), serveReproDiskBytes)
	if err != nil {
		return fmt.Errorf("serve reproducers: %w", err)
	}
	c := &serveReproCapture{
		source: source, threshold: threshold, perMinute: perMinute,
		weightsHash: weights, moduleHash: module,
		shadow: stepreproducer.NewShadow(s.slots, s.cfg.MaxSeqLen),
		report: report, queue: make(chan serveReproBundle, 2), disk: disk, done: make(chan struct{}),
	}
	go c.write()
	s.repro = c
	return nil
}

// serveModuleHash identifies the loaded serve kernels: serve.cu, the
// switches it was built with and the device architecture. It names the
// source of the kernels, not the bytes of a precompiled image, and does
// not cover cuBLASLt's GEMM kernels or the algorithms tuned for them.
func (s *serveStep) serveModuleHash() (string, error) {
	major, minor, err := s.dev.ComputeCapability()
	if err != nil {
		return "", err
	}
	h := sha256.New()
	h.Write([]byte(serveKernelsCUDA))
	fmt.Fprintf(h, "\x00iket=%t nosub=%t pdl=%t sm=%d.%d", s.iketKernels, s.iketNoSubStages, s.pdl, major, minor)
	return hex.EncodeToString(h.Sum(nil)), nil
}

// serveReproKernels lists the launches of a step of shape sh.
func (s *serveStep) serveReproKernels(sh serveShape, moduleHash string) []fr.ReproducerKernel {
	ops := s.ops(sh)
	ks := make([]fr.ReproducerKernel, len(ops))
	for i, op := range ops {
		ks[i] = fr.ReproducerKernel{Name: op.name, ModuleHash: moduleHash}
	}
	return ks
}

func serveReproRows(rows []serveRow) []stepreproducer.Row {
	rs := make([]stepreproducer.Row, len(rows))
	for i, r := range rows {
		rs[i] = stepreproducer.Row{Token: r.token, Slot: r.slot, Pos: r.pos, Prompt: r.prompt}
	}
	return rs
}

func (c *serveReproCapture) count(n *uint64) {
	c.mu.Lock()
	*n++
	c.mu.Unlock()
}

// afterStep records a finished step's rows in the shadow and keeps a
// reproducer of it if it was slow. A failed step may have written part
// of its rows, so their positions are forgotten instead.
func (c *serveReproCapture) afterStep(s *serveStep, rows []serveRow, outputs []int, sh serveShape, stepID uint64, stepErr error) {
	rs := serveReproRows(rows)
	if stepErr != nil {
		for _, r := range rs {
			c.shadow.Forget(r.Slot, r.Pos, r.Pos+1)
		}
		return
	}
	// The step writes only positions at or past each row's own, which
	// its reproducer's prefixes do not read.
	c.shadow.Write(rs)
	stepNs := int64(s.lastHostEndNs - s.lastHostStartNs)
	if time.Duration(stepNs) < c.threshold {
		return
	}
	now := time.Now()
	for len(c.recent) > 0 && now.Sub(c.recent[0]) >= time.Minute {
		c.recent = c.recent[1:]
	}
	if len(c.recent) >= c.perMinute {
		c.count(&c.limited)
		return
	}
	c.recent = append(c.recent, now)
	b, err := c.capture(s, rs, outputs, sh, stepID, stepNs)
	if err != nil {
		c.count(&c.refused)
		c.report(fmt.Errorf("step %d: %w", stepID, err))
		return
	}
	select {
	case c.queue <- b:
	default:
		c.count(&c.lost)
		c.report(fmt.Errorf("step %d: reproducer write queue full", stepID))
	}
}

func (c *serveReproCapture) capture(s *serveStep, rows []stepreproducer.Row, outputs []int, sh serveShape, stepID uint64, stepNs int64) (serveReproBundle, error) {
	if sh.sampled {
		return serveReproBundle{}, errors.New("reproducer: sampled steps are unsupported")
	}
	snapshot := s.runtimeSnapshot
	if snapshot == nil {
		snapshot = defaultServeSettingsSnapshot()
	}
	settings, err := stepreproducer.NewSettings(s.slots, s.iketKernels, snapshot)
	if err != nil {
		return serveReproBundle{}, err
	}
	m := stepreproducer.Meta{
		StepID:      stepID,
		KVSource:    c.source,
		KVHash:      fr.KVDigest(nil),
		GraphKey:    serveGraphKey(sh.rows, sh.outputs, sh.singles, sh.tiles),
		Eager:       s.graphFallback,
		Kernels:     s.serveReproKernels(sh, c.moduleHash),
		WeightsHash: c.weightsHash,
		DType:       serveReproDType(s.fp8),
		Settings:    settings,
		StepTimeNs:  stepNs,
		Cause:       "step_latency",
		Tracing:     s.reqTrace != nil || s.iket != nil,
	}
	if c.source == fr.KVPages {
		m.KVFile = "reproducer/kv.bin"
	}
	r, slots, err := stepreproducer.Build(rows, outputs, c.shadow, m)
	if err != nil {
		return serveReproBundle{}, err
	}
	ranges := s.serveKVRanges(stepreproducer.Spans(r, slots))
	limit := int64(serveReproPrefillKVBytes)
	if c.source == fr.KVPages {
		limit = serveReproPagesKVBytes
	}
	if n := stepreproducer.KVBytes(ranges); n > limit {
		return serveReproBundle{}, fmt.Errorf("reproducer: %d kv bytes, limit %d for %s", n, limit, c.source)
	}
	h := sha256.New()
	var pages bytes.Buffer
	w := io.Writer(h)
	if c.source == fr.KVPages {
		pages.Grow(int(stepreproducer.KVBytes(ranges)))
		w = io.MultiWriter(h, &pages)
	}
	if err := s.readKV(ranges, w); err != nil {
		return serveReproBundle{}, err
	}
	r.KVHash = hex.EncodeToString(h.Sum(nil))
	if r.InputHash, err = r.Digest(); err != nil {
		return serveReproBundle{}, err
	}
	return serveReproBundle{r: r, kv: pages.Bytes()}, nil
}

func serveReproDType(fp8 bool) string {
	if fp8 {
		return "fp8"
	}
	return "bf16"
}

func (s *serveStep) serveKVRanges(spans []stepreproducer.KVSpan) []stepreproducer.KVRange {
	kvDim := s.cfg.NumKeyValueHeads * s.cfg.HeadDim()
	return stepreproducer.KVRanges(spans, s.cfg.NumHiddenLayers, s.cfg.MaxSeqLen, kvDim)
}

// readKV copies ranges of the K and V caches to the host after the step's
// stream has finished and writes their reproducer bytes to w.
func (s *serveStep) readKV(ranges []stepreproducer.KVRange, w io.Writer) error {
	return s.dev.WithContext(func() error {
		var buf []uint16
		var enc []byte
		for _, r := range ranges {
			if cap(buf) < r.N {
				buf = make([]uint16, r.N)
			}
			buf = buf[:r.N]
			for _, cache := range [2]string{"k", "v"} {
				src := s.kCache
				if cache == "v" {
					src = s.vCache
				}
				if err := src.Slice(r.Off, r.Off+r.N).CopyToHost(buf); err != nil {
					return fmt.Errorf("reproducer: read %s cache: %w", cache, err)
				}
				enc = stepreproducer.AppendKV(enc[:0], buf)
				if _, err := w.Write(enc); err != nil {
					return err
				}
			}
		}
		return nil
	})
}

// writeKV copies reproducer KV bytes back into ranges of the K and V
// caches.
func (s *serveStep) writeKV(ranges []stepreproducer.KVRange, pages []byte) error {
	if int64(len(pages)) != stepreproducer.KVBytes(ranges) {
		return fmt.Errorf("replay: %d kv page bytes, the rows read %d", len(pages), stepreproducer.KVBytes(ranges))
	}
	return s.dev.WithContext(func() error {
		var buf []uint16
		var err error
		for _, r := range ranges {
			if cap(buf) < r.N {
				buf = make([]uint16, r.N)
			}
			buf = buf[:r.N]
			for _, dst := range [2]func() error{
				func() error { return s.kCache.Slice(r.Off, r.Off+r.N).CopyFromHost(buf) },
				func() error { return s.vCache.Slice(r.Off, r.Off+r.N).CopyFromHost(buf) },
			} {
				if pages, err = stepreproducer.DecodeKV(buf, pages); err != nil {
					return err
				}
				if err := dst(); err != nil {
					return fmt.Errorf("replay: restore kv: %w", err)
				}
			}
		}
		return nil
	})
}

// write saves queued reproducers as flight recorder bundles.
func (c *serveReproCapture) write() {
	defer close(c.done)
	for b := range c.queue {
		bundle := fr.NewBundle(fr.Manifest{Timestamp: time.Now(), Reason: "step_latency", Reproducer: b.r})
		if b.r.KVFile != "" {
			bundle.Files[b.r.KVFile] = b.kv
		}
		var buf bytes.Buffer
		err := fr.WriteBundle(&buf, bundle)
		if err == nil {
			_, err = c.disk.SaveSnapshot(fmt.Sprintf("reproducer-step-%020d.tar", b.r.StepID), buf.Bytes())
		}
		if err != nil {
			c.count(&c.lost)
			c.report(fmt.Errorf("step %d: write reproducer: %w", b.r.StepID, err))
			continue
		}
		c.count(&c.kept)
	}
}

// close waits for queued reproducers to be written and prints the
// counts of steps kept, refused, rate limited and lost.
func (c *serveReproCapture) close() {
	close(c.queue)
	<-c.done
	c.mu.Lock()
	defer c.mu.Unlock()
	fmt.Fprintf(os.Stderr, "serve reproducers: kept=%d refused=%d rate_limited=%d lost=%d\n", c.kept, c.refused, c.limited, c.lost)
}
