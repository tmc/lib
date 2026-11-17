package cuptix

import (
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/tmc/lib/nvidia/cupti"
)

// A Mux shares one CUPTI subscription among several readers in the
// process. The first [Mux.Subscribe] subscribes to CUPTI; closing the last
// [Reader] unsubscribes.
//
// The CUPTI callback runs on the thread making the CUDA call, so a Mux
// never blocks it on a reader: each reader has a fixed-size buffer, and an
// event that does not fit is dropped and counted in [Reader.Dropped].
//
// Events delivered through a Mux outlive the callback, so their
// callback-lifetime pointers (Event.Raw, ApiData.FunctionParams, and
// ApiData.FunctionReturnValue) are nil. Readers share each *Event and must
// not modify it.
type Mux struct {
	opts CallbackOptions

	mu      sync.Mutex
	sub     *Subscription
	enabled []enableRequest
	readers atomic.Pointer[[]*CallbackReader] // replaced, never modified
}

type enableRequest struct {
	domain cupti.CallbackDomain
	cbid   uint32
	all    bool // the whole domain
}

// NewMux returns a Mux that subscribes to CUPTI with opts.
// opts.RawCallback must be nil.
func NewMux(opts CallbackOptions) *Mux {
	return &Mux{opts: opts}
}

// EnableDomain enables every callback in domain for all readers, now and
// after any later resubscription.
func (m *Mux) EnableDomain(domain cupti.CallbackDomain) error {
	return m.enable(enableRequest{domain: domain, all: true})
}

// EnableCallback enables one callback in domain for all readers, now and
// after any later resubscription.
func (m *Mux) EnableCallback(domain cupti.CallbackDomain, cbid uint32) error {
	return m.enable(enableRequest{domain: domain, cbid: cbid})
}

func (m *Mux) enable(r enableRequest) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.sub != nil {
		if err := r.apply(m.sub); err != nil {
			return err
		}
	}
	m.enabled = append(m.enabled, r)
	return nil
}

func (r enableRequest) apply(s *Subscription) error {
	if r.all {
		return s.EnableDomain(r.domain, true)
	}
	return s.EnableCallback(r.domain, r.cbid, true)
}

// Subscribe adds a reader whose buffer holds up to depth events.
// Depth must be positive.
func (m *Mux) Subscribe(depth int) (*CallbackReader, error) {
	if depth <= 0 {
		return nil, fmt.Errorf("cupticallback: mux subscribe: depth %d not positive", depth)
	}
	if m.opts.RawCallback != nil {
		return nil, fmt.Errorf("cupticallback: mux subscribe: RawCallback not supported")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.sub == nil {
		sub, err := Subscribe(m.opts, HandlerFunc(m.handle))
		if err != nil {
			return nil, err
		}
		for _, r := range m.enabled {
			if err := r.apply(sub); err != nil {
				sub.Unsubscribe()
				return nil, err
			}
		}
		m.sub = sub
	}
	r := &CallbackReader{m: m, c: make(chan *Event, depth)}
	m.setReaders(append(m.list(), r))
	return r, nil
}

func (m *Mux) list() []*CallbackReader {
	if p := m.readers.Load(); p != nil {
		return *p
	}
	return nil
}

// setReaders publishes rs. The caller holds m.mu.
func (m *Mux) setReaders(rs []*CallbackReader) {
	rs = append([]*CallbackReader(nil), rs...)
	m.readers.Store(&rs)
}

// handle runs on the CUPTI callback thread.
func (m *Mux) handle(evt *Event) {
	rs := m.list()
	if len(rs) == 0 {
		return
	}
	e := *evt
	e.Raw = nil
	if e.Api != nil {
		api := *e.Api
		api.FunctionParams = nil
		api.FunctionReturnValue = nil
		e.Api = &api
	}
	for _, r := range rs {
		r.send(&e)
	}
}

// remove drops r and, if r was the last reader, unsubscribes from CUPTI.
func (m *Mux) remove(r *CallbackReader) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	var rest []*CallbackReader
	for _, x := range m.list() {
		if x != r {
			rest = append(rest, x)
		}
	}
	m.setReaders(rest)
	if len(rest) > 0 || m.sub == nil {
		return nil
	}
	// On failure m.sub stays set: the next Subscribe reuses it and the
	// next last Close retries.
	if err := m.sub.Unsubscribe(); err != nil {
		return err
	}
	m.sub = nil
	return nil
}

// A Reader receives events from a [Mux].
type CallbackReader struct {
	m       *Mux
	mu      sync.Mutex
	c       chan *Event
	closed  bool
	dropped atomic.Uint64
}

// Events returns the channel of events. It is closed by [Reader.Close].
func (r *CallbackReader) Events() <-chan *Event { return r.c }

// Dropped reports how many events were discarded because the buffer was full.
func (r *CallbackReader) Dropped() uint64 { return r.dropped.Load() }

func (r *CallbackReader) send(e *Event) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return
	}
	select {
	case r.c <- e:
	default:
		r.dropped.Add(1)
	}
}

// Close stops delivery to r and closes its channel. Other readers are
// unaffected; closing the last reader unsubscribes the Mux from CUPTI and
// returns any error from doing so. Close is idempotent.
func (r *CallbackReader) Close() error {
	r.mu.Lock()
	if r.closed {
		r.mu.Unlock()
		return nil
	}
	r.closed = true
	close(r.c)
	r.mu.Unlock()
	return r.m.remove(r)
}
