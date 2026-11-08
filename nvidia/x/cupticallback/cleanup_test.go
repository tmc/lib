package cupticallback

import (
	"errors"
	"testing"
)

func TestUnsubscribeRetainsHandlerOnFailure(t *testing.T) {
	f := newFake(t, 130400, true)
	s, err := SubscribeFunc(func(*Event) {})
	if err != nil {
		t.Fatal(err)
	}
	f.unsubErr = errFakeUnsubscribe
	if err := s.Unsubscribe(); !errors.Is(err, errFakeUnsubscribe) {
		t.Fatalf("Unsubscribe = %v", err)
	}
	if lookupHandler(s.token) == nil || s.closed {
		t.Fatal("failed unsubscribe discarded active handler")
	}
	f.unsubErr = nil
	if err := s.Unsubscribe(); err != nil {
		t.Fatal(err)
	}
	if lookupHandler(s.token) != nil || !s.closed {
		t.Fatal("successful unsubscribe retained handler")
	}
	if err := s.Unsubscribe(); err != nil || f.unsubscribes != 1 {
		t.Fatalf("repeat = %v, unsubscribes = %d", err, f.unsubscribes)
	}
}
