package cuptix

import (
	"bytes"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/tmc/lib/nvidia/cupti"
)

const (
	// subscriberNameMaxLen is CUPTI_SUBSCRIBER_NAME_MAX_LEN.
	subscriberNameMaxLen = 53
	// oldSubscriberNameMinLen is CUPTI_OLD_SUBSCRIBER_NAME_MIN_LEN.
	oldSubscriberNameMinLen = 64
)

var (
	trampolineOnce sync.Once
	trampoline     uintptr
	trampolineErr  error

	// subscribeMu serializes changes to handlers and nextToken.
	subscribeMu sync.Mutex
	nextToken   uintptr

	// handlers maps the userdata token given to CUPTI to the subscription
	// it belongs to. The map is replaced, never modified, so dispatch reads
	// it without locking.
	handlers atomic.Pointer[map[uintptr]*handlerState]

	tracker = &reentrancyTracker{active: make(map[uint64]int)}
)

type handlerState struct {
	opts    CallbackOptions
	handler Handler
}

// activeHandlers returns the number of live subscriptions.
func activeHandlers() int {
	m := handlers.Load()
	if m == nil {
		return 0
	}
	return len(*m)
}

func lookupHandler(token uintptr) *handlerState {
	m := handlers.Load()
	if m == nil {
		return nil
	}
	return (*m)[token]
}

// setHandler sets or, if h is nil, removes the handler for token.
// The caller holds subscribeMu.
func setHandler(token uintptr, h *handlerState) {
	next := make(map[uintptr]*handlerState)
	if m := handlers.Load(); m != nil {
		for k, v := range *m {
			next[k] = v
		}
	}
	if h == nil {
		delete(next, token)
	} else {
		next[token] = h
	}
	handlers.Store(&next)
}

func getTrampoline() (uintptr, error) {
	trampolineOnce.Do(func() {
		defer func() {
			if r := recover(); r != nil {
				trampolineErr = fmt.Errorf("cupticallback: create callback trampoline: %v", r)
			}
		}()
		trampoline = purego.NewCallback(dispatch)
	})
	if trampolineErr != nil {
		return 0, trampolineErr
	}
	return trampoline, nil
}

// dispatch is the native callback. CUPTI passes back the token the
// subscription registered as userdata; with multiple subscribers, CUPTI
// calls dispatch once per subscriber with that subscriber's token.
func dispatch(token uintptr, domain cupti.CallbackDomain, cbid uint32, cbdata unsafe.Pointer) {
	// Noted before anything can drop the event: PC sampling refuses a
	// context a module of which loaded with the module-profiled callback
	// enabled.
	if domain == cupti.CbDomainResource && cbdata != nil {
		noteResource(cbid, (*cupti.ResourceData)(cbdata))
	}
	h := lookupHandler(token)
	if h == nil {
		return
	}

	depth, tid := tracker.enter()
	defer tracker.exit(tid)

	reentrant := depth > 1
	if reentrant && !h.opts.AllowReentrant {
		return
	}

	if h.opts.RawCallback != nil {
		h.opts.RawCallback(h.opts.Userdata, domain, cbid, cbdata)
	}

	if h.handler != nil {
		evt := decodeEvent(h.opts.Userdata, domain, cbid, cbdata, reentrant)
		h.handler.HandleCallback(evt)
	}
}

// A ConflictError reports that CUPTI refused a cuptiSubscribe_v2
// subscription because another subscriber or tool holds CUPTI.
type ConflictError struct {
	// Existing is the name CUPTI reported for the subscriber or tool
	// already holding CUPTI. It may be empty.
	Existing string
	Err      error
}

func (e *ConflictError) Error() string {
	return fmt.Sprintf("cupticallback: subscribe: CUPTI refused, held by %q: %v", e.Existing, e.Err)
}

func (e *ConflictError) Unwrap() error { return e.Err }

// Subscription represents an active CUPTI callback subscription.
type Subscription struct {
	mu     sync.Mutex
	sub    cupti.Subscriber
	token  uintptr
	opts   CallbackOptions
	closed bool
	// profiled is whether this subscription has the module-profiled
	// resource callback enabled, as far as its own calls say.
	profiled bool
}

// Subscribe initializes and registers a CUPTI callback subscriber with the given options and handler.
//
// By default Subscribe uses cuptiSubscribe, which admits one subscriber per
// process; if a subscription from this package is already active,
// Subscribe returns an error wrapping cupti.ErrMultipleSubscribersNotSupported.
//
// If opts.AllowMultiple is set and the loaded CUPTI is 13.2 or later,
// Subscribe uses cuptiSubscribe_v2 and asks CUPTI to admit other
// subscribers alongside this one. CUPTI then decides; if it refuses,
// Subscribe returns a [*ConflictError] naming the existing holder. With an
// older CUPTI, including 13.0 and 13.1 whose cuptiSubscribe_v2 has no
// allowMultipleSubscribers field, Subscribe keeps the single-subscriber
// behavior.
//
// CUPTI 13.2 fixes the mode at the process's first subscription: after a
// single subscriber, every later multi-subscriber request is refused, and
// after a multi-subscriber one, every later single-subscriber request is,
// even once all subscribers have unsubscribed. CUPTI 13.3 and 13.4 reset
// the mode when the last subscriber unsubscribes.
func Subscribe(opts CallbackOptions, handler Handler) (*Subscription, error) {
	v, err := checkedVersion()
	if err != nil {
		return nil, err
	}
	if handler == nil && opts.RawCallback == nil {
		return nil, fmt.Errorf("cupticallback: subscribe: handler and RawCallback cannot both be nil")
	}
	if len(opts.Name) > subscriberNameMaxLen {
		return nil, fmt.Errorf("cupticallback: subscribe: name %q longer than %d bytes", opts.Name, subscriberNameMaxLen)
	}
	if bytes.IndexByte([]byte(opts.Name), 0) >= 0 {
		return nil, fmt.Errorf("cupticallback: subscribe: name %q contains NUL", opts.Name)
	}

	subscribeMu.Lock()
	defer subscribeMu.Unlock()

	multiple := opts.AllowMultiple && canSubscribeMultiple(v, native.HasSubscribeV2())
	if !multiple && activeHandlers() > 0 {
		why := ""
		if opts.AllowMultiple {
			why = fmt.Sprintf(" (CUPTI %d cannot admit multiple subscribers; need cuptiSubscribe_v2 from CUDA 13.2 or later)", v)
		}
		return nil, fmt.Errorf("cupticallback: subscribe: subscriber already active in process%s: %w", why, cupti.ErrMultipleSubscribersNotSupported)
	}

	cb, err := getTrampoline()
	if err != nil {
		return nil, err
	}

	nextToken++
	token := nextToken
	var sub cupti.Subscriber
	if multiple {
		sub, err = subscribeMultiple(cb, token, opts.Name)
	} else {
		sub, err = native.Subscribe(cb, token)
		if err != nil {
			err = fmt.Errorf("cupticallback: subscribe: %w", err)
		}
	}
	if err != nil {
		return nil, err
	}

	setHandler(token, &handlerState{opts: opts, handler: handler})
	return &Subscription{sub: sub, token: token, opts: opts}, nil
}

// v2Request holds a CUpti_SubscriberParams and the strings it points to.
// It is heap-allocated so the pointers stay valid during the call.
type v2Request struct {
	params cupti.SubscriberParams
	name   [subscriberNameMaxLen + 1]byte
	old    [oldSubscriberNameMinLen]byte
}

func subscribeMultiple(cb, token uintptr, name string) (cupti.Subscriber, error) {
	req := new(v2Request)
	req.params.StructSize = uint(unsafe.Sizeof(req.params))
	if name != "" {
		copy(req.name[:], name)
		req.params.SubscriberName = uintptr(unsafe.Pointer(&req.name[0]))
	}
	req.params.OldSubscriberName = uintptr(unsafe.Pointer(&req.old[0]))
	req.params.OldSubscriberSize = uint(len(req.old))
	req.params.AllowMultipleSubscribers = 1

	sub, err := native.SubscribeV2(cb, token, &req.params)
	runtime.KeepAlive(req)
	if err != nil {
		if errors.Is(err, cupti.ErrMultipleSubscribersNotSupported) {
			old := req.old[:]
			if i := bytes.IndexByte(old, 0); i >= 0 {
				old = old[:i]
			}
			return 0, &ConflictError{Existing: string(old), Err: err}
		}
		return 0, fmt.Errorf("cupticallback: subscribe: %w", err)
	}
	return sub, nil
}

// SubscribeFunc registers fn as a callback handler with default options.
func SubscribeFunc(fn func(evt *Event)) (*Subscription, error) {
	if fn == nil {
		return nil, fmt.Errorf("cupticallback: subscribe: nil handler function")
	}
	return Subscribe(CallbackOptions{}, HandlerFunc(fn))
}

// Handle returns the raw CUPTI subscriber handle.
func (s *Subscription) Handle() cupti.Subscriber {
	return s.sub
}

// EnableDomain enables or disables every callback in domain.
func (s *Subscription) EnableDomain(domain cupti.CallbackDomain, enable bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := native.EnableDomain(s.sub, enableFlag(enable), domain); err != nil {
		return fmt.Errorf("cupticallback: enable domain %v: %w", domain, err)
	}
	if enablesProfiled(domain, 0, true) {
		s.profiled = setProfiled(s.profiled, enable)
	}
	return nil
}

// EnableCallback enables or disables a specific callback in domain.
func (s *Subscription) EnableCallback(domain cupti.CallbackDomain, cbid uint32, enable bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := native.EnableCallback(s.sub, enableFlag(enable), domain, cbid); err != nil {
		return fmt.Errorf("cupticallback: enable callback (%v, %d): %w", domain, cbid, err)
	}
	if enablesProfiled(domain, cbid, false) {
		s.profiled = setProfiled(s.profiled, enable)
	}
	return nil
}

func enableFlag(b bool) uint32 {
	if b {
		return 1
	}
	return 0
}

// EnableAllDomains enables or disables callbacks in all domains.
func (s *Subscription) EnableAllDomains(enable bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := native.EnableAllDomains(s.sub, enableFlag(enable)); err != nil {
		return fmt.Errorf("cupticallback: enable all domains: %w", err)
	}
	s.profiled = setProfiled(s.profiled, enable)
	return nil
}

// CallbackState reports whether a callback in domain is enabled.
func (s *Subscription) CallbackState(domain cupti.CallbackDomain, cbid uint32) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	state, err := s.sub.CallbackState(domain, cbid)
	if err != nil {
		return false, fmt.Errorf("cupticallback: get callback state (%v, %d): %w", domain, cbid, err)
	}
	return state != 0, nil
}

// EnabledCallbacks returns the list of enabled callback IDs for the specified domain.
func (s *Subscription) EnabledCallbacks(domain cupti.CallbackDomain) ([]uint32, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	c, err := s.sub.EnabledCallbacks(domain, nil, nil)
	if err != nil {
		return nil, fmt.Errorf("cupticallback: get enabled callbacks: %w", err)
	}
	if c == 0 {
		return nil, nil
	}
	buf := make([]uint32, c)
	size := c * 4
	count, err := s.sub.EnabledCallbacks(domain, &buf[0], &size)
	if err != nil {
		return nil, fmt.Errorf("cupticallback: get enabled callbacks: %w", err)
	}
	return buf[:count], nil
}

// Unsubscribe removes the subscriber and drops the callback handler.
// Unsubscribe is idempotent after success. Failure retains the subscription
// and callback handler so cleanup can be retried.
func (s *Subscription) Unsubscribe() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	if err := native.Unsubscribe(s.sub); err != nil {
		return fmt.Errorf("cupticallback: unsubscribe: %w", err)
	}
	subscribeMu.Lock()
	setHandler(s.token, nil)
	subscribeMu.Unlock()
	s.profiled = setProfiled(s.profiled, false)
	s.closed = true
	return nil
}
