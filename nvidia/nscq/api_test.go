package nscq

import (
	"errors"
	"path/filepath"
	"strings"
	"testing"
	"unsafe"
)

func TestSampleOf(t *testing.T) {
	v := uint64(42)
	tests := []struct {
		name string
		rc   Result
		want uint64
	}{
		{"success", ResultSuccess, 42},
		{"warning", ResultWarningRDTInitFailure, 42},
		{"error", ResultErrorTimeout, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := sampleOf[uint64](rawSample{Port: 3, Result: tt.rc, Value: unsafe.Pointer(&v)})
			if s.Value != tt.want || s.Port != 3 || s.Result != tt.rc {
				t.Errorf("sampleOf = %+v, want Value %d", s, tt.want)
			}
		})
	}
}

func TestCheck(t *testing.T) {
	tests := []struct {
		rc      Result
		wantErr string
	}{
		{ResultSuccess, ""},
		{ResultWarningRDTInitFailure, ""},
		{ResultErrorInvalidUUID, "nscq: nscq_session_mount: ResultErrorInvalidUUID"},
		{-100, "nscq: nscq_session_mount: Result(-100)"},
	}
	for _, tt := range tests {
		err := check("nscq_session_mount", tt.rc)
		got := ""
		if err != nil {
			got = err.Error()
		}
		if got != tt.wantErr {
			t.Errorf("check(%v) = %q, want %q", tt.rc, got, tt.wantErr)
		}
		var e *Error
		if err != nil && (!errors.As(err, &e) || e.Result != tt.rc) {
			t.Errorf("check(%v) = %#v, want *Error with that Result", tt.rc, err)
		}
	}
}

// TestDeliverCopies checks that a delivered sample does not alias the
// memory the library passed: the library may reuse it after the callback.
func TestDeliverCopies(t *testing.T) {
	dev := UUID{Bytes: [16]byte{1, 2, 3}}
	var got rawSample
	id := addCallback(func(r rawSample) { got = r })
	defer removeCallback(id)
	v := uint32(7)
	deliver(id, &dev, 1, 2, 0xff, unsafe.Pointer(&v))
	dev.Bytes[0] = 0xee
	if got.Device.Bytes[0] != 1 {
		t.Error("delivered Device aliases the library's UUID")
	}
	if got.Port != 1 || got.Lane != 2 || got.Result != -1 {
		t.Errorf("delivered %+v, want Port 1, Lane 2, Result -1", got)
	}
}

func TestDeliverUnknown(t *testing.T) {
	ran := false
	id := addCallback(func(rawSample) { ran = true })
	removeCallback(id)
	deliver(id, nil, 0, 0, 0, nil)
	deliver(0, nil, 0, 0, 0, nil)
	if ran {
		t.Error("deliver ran a removed callback")
	}
}

// TestClosed checks that a closed session refuses every call before
// reaching the library, which is not loaded here.
func TestClosed(t *testing.T) {
	s := &Session{}
	if err := s.Close(); err != nil {
		t.Errorf("Close of a closed session = %v", err)
	}
	if err := s.Mount(UUID{}); err != ErrClosed {
		t.Errorf("Mount = %v, want ErrClosed", err)
	}
	if err := s.Unmount(UUID{}); err != ErrClosed {
		t.Errorf("Unmount = %v, want ErrClosed", err)
	}
	if err := s.Observe(); err != ErrClosed {
		t.Errorf("Observe = %v, want ErrClosed", err)
	}
	if _, err := Observe(s, FieldPhysID); err != ErrClosed {
		t.Errorf("Observe(FieldPhysID) = %v, want ErrClosed", err)
	}
	if _, err := RegisterObserver(s, FieldPhysID, 0, func(Sample[uint32]) {}); err != ErrClosed {
		t.Errorf("RegisterObserver = %v, want ErrClosed", err)
	}
	o := &Observer{s: s}
	if err := o.Observe(); err != ErrClosed {
		t.Errorf("Observer.Observe = %v, want ErrClosed", err)
	}
	if err := o.Close(); err != nil {
		t.Errorf("Close of a closed observer = %v", err)
	}
	registry.Lock()
	n := len(registry.fns)
	registry.Unlock()
	if n != 0 {
		t.Errorf("%d callbacks registered after refused calls", n)
	}
}

// TestNoLibrary checks that, where libnvidia-nscq is absent, every entry
// point that reaches the library returns a *LibraryError naming it rather
// than panicking or calling through an unbound function pointer.
func TestNoLibrary(t *testing.T) {
	if Load("") == nil {
		t.Skip("libnvidia-nscq is installed")
	}
	if Loaded() || Has("nscq_session_create") {
		t.Fatal("Loaded or Has reports a library that failed to load")
	}
	s := &Session{h: 1, observers: map[*Observer]bool{}}
	tests := []struct {
		name string
		call func() error
	}{
		{"NewSession", func() error { _, err := NewSession(0); return err }},
		{"UUID.Label", func() error { _, err := UUID{}.Label(); return err }},
		{"Session.Mount", func() error { return s.Mount(UUID{}) }},
		{"Session.Unmount", func() error { return s.Unmount(UUID{}) }},
		{"Session.Observe", func() error { return s.Observe() }},
		{"Observe", func() error { _, err := Observe(s, FieldPhysID); return err }},
		{"RegisterObserver", func() error {
			_, err := RegisterObserver(s, FieldPhysID, 0, func(Sample[uint32]) {})
			return err
		}},
		{"Session.Close", func() error { return s.Close() }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.call()
			var le *LibraryError
			if !errors.As(err, &le) {
				t.Fatalf("err = %v, want *LibraryError", err)
			}
			if le.Library != "libnvidia-nscq" || !strings.Contains(err.Error(), "libnvidia-nscq") {
				t.Errorf("err = %q, want it to name libnvidia-nscq", err)
			}
		})
	}
	registry.Lock()
	n := len(registry.fns)
	registry.Unlock()
	if n != 0 {
		t.Errorf("%d callbacks registered by refused calls", n)
	}
}

// TestLoadMissingPath checks that an explicit path that does not exist, as
// from NSCQ_LIB_PATH, is reported by that path.
func TestLoadMissingPath(t *testing.T) {
	if Loaded() {
		t.Skip("libnvidia-nscq is loaded")
	}
	missing := filepath.Join(t.TempDir(), "libnvidia-nscq.so.2")
	err := Load(missing)
	var le *LibraryError
	if !errors.As(err, &le) || le.Path != missing {
		t.Fatalf("Load(%q) = %v, want *LibraryError with that Path", missing, err)
	}
}
