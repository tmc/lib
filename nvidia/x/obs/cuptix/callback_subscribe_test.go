package cuptix

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
)

func TestSubscribeGate(t *testing.T) {
	multi := CallbackOptions{AllowMultiple: true, Name: "reader"}
	tests := []struct {
		name          string
		version       uint32
		hasV2         bool
		holder        string
		first, second CallbackOptions
		wantErr       bool   // second Subscribe fails
		wantExisting  string // set if the failure is a *ConflictError
		wantV1        int
		wantV2        int
	}{
		{name: "v1 admits one", version: 130400, hasV2: true, first: CallbackOptions{}, second: CallbackOptions{}, wantErr: true, wantV1: 1},
		{name: "v2 admits two", version: 130400, hasV2: true, first: multi, second: multi, wantV2: 2},
		{name: "13.2 admits two", version: 130202, hasV2: true, first: multi, second: multi, wantV2: 2},
		{name: "13.1 v2 lacks allowMultipleSubscribers", version: 130101, hasV2: true, first: multi, second: multi, wantErr: true, wantV1: 1},
		{name: "no v2 symbol", version: 130400, hasV2: false, first: multi, second: multi, wantErr: true, wantV1: 1},
		{name: "12.9 is v1 only", version: 28, hasV2: false, first: multi, second: multi, wantErr: true, wantV1: 1},
		{name: "v1 then v2 is refused by CUPTI", version: 130400, hasV2: true, first: CallbackOptions{}, second: multi, wantErr: true, wantExisting: "CUPTI for ", wantV1: 1, wantV2: 1},
		{name: "v2 then v1 is refused in process", version: 130400, hasV2: true, first: multi, second: CallbackOptions{}, wantErr: true, wantV2: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := newFake(t, tt.version, tt.hasV2)
			a, err := Subscribe(tt.first, HandlerFunc(func(*Event) {}))
			if err != nil {
				t.Fatalf("first Subscribe: %v", err)
			}
			b, err := Subscribe(tt.second, HandlerFunc(func(*Event) {}))
			if gotErr := err != nil; gotErr != tt.wantErr {
				t.Fatalf("second Subscribe error = %v, want error %v", err, tt.wantErr)
			}
			if err != nil && !errors.Is(err, cupti.ErrMultipleSubscribersNotSupported) {
				t.Errorf("second Subscribe error = %v, want ErrMultipleSubscribersNotSupported", err)
			}
			var ce *ConflictError
			if gotConflict := errors.As(err, &ce); gotConflict != (tt.wantExisting != "") {
				t.Errorf("second Subscribe error = %v, ConflictError %v, want %v", err, gotConflict, tt.wantExisting != "")
			} else if gotConflict && ce.Existing != tt.wantExisting {
				t.Errorf("ConflictError.Existing = %q, want %q", ce.Existing, tt.wantExisting)
			}
			if f.v1Calls != tt.wantV1 || f.v2Calls != tt.wantV2 {
				t.Errorf("cuptiSubscribe calls = %d, cuptiSubscribe_v2 calls = %d, want %d, %d", f.v1Calls, f.v2Calls, tt.wantV1, tt.wantV2)
			}
			if err := b.Unsubscribe(); err != nil {
				t.Error(err)
			}
			if err := a.Unsubscribe(); err != nil {
				t.Error(err)
			}
			if f.live() != 0 || activeHandlers() != 0 {
				t.Errorf("after unsubscribe: %d CUPTI subscribers, %d handlers", f.live(), activeHandlers())
			}
		})
	}
}

func TestSubscribeV2Params(t *testing.T) {
	f := newFake(t, 130400, true)
	s, err := Subscribe(CallbackOptions{AllowMultiple: true, Name: "egserve"}, HandlerFunc(func(*Event) {}))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Unsubscribe()
	p := f.lastParams
	if p.StructSize != 40 || p.AllowMultipleSubscribers != 1 || p.OldSubscriberSize != oldSubscriberNameMinLen || p.OldSubscriberName == 0 {
		t.Errorf("params = %+v, want StructSize 40, AllowMultipleSubscribers 1, OldSubscriberSize %d, OldSubscriberName set", p, oldSubscriberNameMinLen)
	}
	if f.lastName != "egserve" {
		t.Errorf("subscriber name = %q, want egserve", f.lastName)
	}
}

func TestSubscribeConflictNamesHolder(t *testing.T) {
	f := newFake(t, 130400, true)
	f.holder = "Nsight Systems"
	_, err := Subscribe(CallbackOptions{AllowMultiple: true}, HandlerFunc(func(*Event) {}))
	var ce *ConflictError
	if !errors.As(err, &ce) || ce.Existing != "Nsight Systems" {
		t.Fatalf("Subscribe error = %v, want ConflictError naming Nsight Systems", err)
	}
	if activeHandlers() != 0 {
		t.Errorf("refused subscription left %d handlers", activeHandlers())
	}
}

func TestSubscribeName(t *testing.T) {
	tests := []struct {
		name    string
		sub     string
		wantErr bool
	}{
		{name: "empty", sub: ""},
		{name: "max", sub: strings.Repeat("x", subscriberNameMaxLen)},
		{name: "too long", sub: strings.Repeat("x", subscriberNameMaxLen+1), wantErr: true},
		{name: "NUL", sub: "a\x00b", wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			newFake(t, 130400, true)
			s, err := Subscribe(CallbackOptions{AllowMultiple: true, Name: tt.sub}, HandlerFunc(func(*Event) {}))
			if (err != nil) != tt.wantErr {
				t.Fatalf("Subscribe error = %v, want error %v", err, tt.wantErr)
			}
			s.Unsubscribe()
		})
	}
}

// TestDispatchRoutesBySubscriber checks that each CUPTI subscriber's
// callback reaches only its own handler, with its own Userdata.
func TestDispatchRoutesBySubscriber(t *testing.T) {
	f := newFake(t, 130400, true)
	got := map[string][]uintptr{}
	sub := func(name string, userdata uintptr) *Subscription {
		s, err := Subscribe(CallbackOptions{AllowMultiple: true, Name: name, Userdata: userdata}, HandlerFunc(func(e *Event) {
			got[name] = append(got[name], e.Userdata)
		}))
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	a, b := sub("a", 10), sub("b", 20)
	f.fire(cupti.CbDomainDriverApi, 307)
	if err := a.Unsubscribe(); err != nil {
		t.Fatal(err)
	}
	f.fire(cupti.CbDomainDriverApi, 307)
	b.Unsubscribe()
	if len(got["a"]) != 1 || got["a"][0] != 10 || len(got["b"]) != 2 || got["b"][0] != 20 {
		t.Errorf("deliveries = %v, want a:[10] b:[20 20]", got)
	}
}
