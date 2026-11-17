package cuptix

import (
	"errors"
	"sort"
	"sync"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
)

// fakeLayer models the CUPTI subscriber rules: one subscriber unless
// every subscriber, existing and new, asked for multiple via
// cuptiSubscribe_v2.
type fakeLayer struct {
	version uint32
	hasV2   bool
	// holder, if set, is a foreign tool holding CUPTI exclusively.
	holder string

	mu           sync.Mutex
	next         cupti.Subscriber
	subs         map[cupti.Subscriber]fakeSub
	unsubscribes int
	unsubErr     error
	enableErr    error // returned by every enable call
	v1Calls      int
	v2Calls      int
	lastParams   cupti.SubscriberParams
	lastName     string
}

type fakeSub struct {
	token    uintptr
	name     string
	multiple bool
}

func newFake(t *testing.T, version uint32, hasV2 bool) *fakeLayer {
	t.Helper()
	f := &fakeLayer{version: version, hasV2: hasV2, subs: make(map[cupti.Subscriber]fakeSub)}
	prevLayer, prevHandlers := native, handlers.Load()
	native = f
	handlers.Store(nil)
	t.Cleanup(func() {
		native = prevLayer
		handlers.Store(prevHandlers)
	})
	return f
}

func (f *fakeLayer) GetVersion() (uint32, error) { return f.version, nil }
func (f *fakeLayer) HasSubscribeV2() bool        { return f.hasV2 }

func (f *fakeLayer) add(token uintptr, name string, multiple bool) (cupti.Subscriber, error) {
	if f.holder != "" {
		return 0, &cupti.CallError{Func: "cuptiSubscribe", Result: cupti.ErrMultipleSubscribersNotSupported}
	}
	for _, s := range f.subs {
		if !s.multiple || !multiple {
			return 0, &cupti.CallError{Func: "cuptiSubscribe", Result: cupti.ErrMultipleSubscribersNotSupported}
		}
	}
	f.next++
	f.subs[f.next] = fakeSub{token: token, name: name, multiple: multiple}
	return f.next, nil
}

func (f *fakeLayer) Subscribe(cb, token uintptr) (cupti.Subscriber, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.v1Calls++
	return f.add(token, "", false)
}

func (f *fakeLayer) SubscribeV2(cb, token uintptr, p *cupti.SubscriberParams) (cupti.Subscriber, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.v2Calls++
	f.lastParams = *p
	if p.StructSize != uint(unsafe.Sizeof(*p)) {
		return 0, &cupti.CallError{Func: "cuptiSubscribe_v2", Result: cupti.ErrInvalidParameter}
	}
	f.lastName = callbackFakeCString(*(*unsafe.Pointer)(unsafe.Pointer(&p.SubscriberName)))
	s, err := f.add(token, f.lastName, p.AllowMultipleSubscribers == 1)
	if err != nil {
		old := f.holder
		if old == "" {
			for _, x := range f.subs {
				old = "CUPTI for " + x.name
			}
		}
		buf := unsafe.Slice((*byte)(*(*unsafe.Pointer)(unsafe.Pointer(&p.OldSubscriberName))), p.OldSubscriberSize)
		buf[copy(buf[:len(buf)-1], old)] = 0
	}
	return s, err
}

func callbackFakeCString(p unsafe.Pointer) string {
	if p == nil {
		return ""
	}
	return goString((*byte)(p))
}

func (f *fakeLayer) Unsubscribe(s cupti.Subscriber) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.unsubErr != nil {
		return f.unsubErr
	}
	if _, ok := f.subs[s]; !ok {
		return &cupti.CallError{Func: "cuptiUnsubscribe", Result: cupti.ErrInvalidParameter}
	}
	delete(f.subs, s)
	f.unsubscribes++
	return nil
}

func (f *fakeLayer) EnableDomain(s cupti.Subscriber, enable uint32, domain cupti.CallbackDomain) error {
	return f.enableErr
}

func (f *fakeLayer) EnableCallback(s cupti.Subscriber, enable uint32, domain cupti.CallbackDomain, cbid uint32) error {
	return f.enableErr
}

func (f *fakeLayer) EnableAllDomains(s cupti.Subscriber, enable uint32) error {
	return f.enableErr
}

// fire delivers one callback to every live subscriber, as CUPTI does.
func (f *fakeLayer) fire(domain cupti.CallbackDomain, cbid uint32) {
	f.mu.Lock()
	var tokens []uintptr
	for _, s := range f.subs {
		tokens = append(tokens, s.token)
	}
	f.mu.Unlock()
	sort.Slice(tokens, func(i, j int) bool { return tokens[i] < tokens[j] })
	for _, tok := range tokens {
		dispatch(tok, domain, cbid, nil)
	}
}

func (f *fakeLayer) live() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.subs)
}

var errFakeUnsubscribe = errors.New("fake unsubscribe")
