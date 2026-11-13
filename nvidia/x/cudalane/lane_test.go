package cudalane

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamem"
)

// record returns a release that appends name to log and returns err.
func record(log *[]string, name string, err error) func() error {
	return func() error {
		*log = append(*log, name)
		return err
	}
}

func TestNew(t *testing.T) {
	errInit := errors.New("init failed")
	errRelease := errors.New("release failed")
	tests := []struct {
		name    string
		init    func(l *Lane, log *[]string) error
		wantErr []string // substrings of New's error; nil for success
		wantLog []string // releases run by New
	}{
		{
			name: "success",
			init: func(l *Lane, log *[]string) error {
				l.Defer(record(log, "module", nil))
				return nil
			},
		},
		{
			name: "init fails",
			init: func(l *Lane, log *[]string) error {
				l.Defer(record(log, "module", nil))
				l.Defer(record(log, "plan", nil))
				return errInit
			},
			wantErr: []string{"init failed"},
			wantLog: []string{"stream", "plan", "module"},
		},
		{
			name: "init fails and a release fails",
			init: func(l *Lane, log *[]string) error {
				l.Defer(record(log, "module", errRelease))
				return errInit
			},
			wantErr: []string{"init failed", "release failed"},
			wantLog: []string{"stream", "module"},
		},
		{
			name: "allocation fails",
			init: func(l *Lane, log *[]string) error {
				l.Defer(record(log, "module", nil))
				// The arena has no device, so the allocation fails.
				cudamem.AllocIn[float32](l.Arena(), "x", 4)
				return nil
			},
			wantErr: []string{"cudalane: allocate:", "arena alloc x"},
			wantLog: []string{"stream", "module"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var log []string
			l, err := newLane(nil, nil, record(&log, "stream", nil), nil, func(l *Lane) error {
				return tt.init(l, &log)
			})
			if tt.wantErr == nil {
				if err != nil || l == nil {
					t.Fatalf("newLane = %v, %v; want a lane", l, err)
				}
			} else {
				if err == nil || l != nil {
					t.Fatalf("newLane = %v, %v; want an error", l, err)
				}
				for _, want := range tt.wantErr {
					if !strings.Contains(err.Error(), want) {
						t.Errorf("error %q does not contain %q", err, want)
					}
				}
			}
			if !slices.Equal(log, tt.wantLog) {
				t.Errorf("newLane released %q, want %q", log, tt.wantLog)
			}
		})
	}
}

func TestClose(t *testing.T) {
	errStream := errors.New("stream failed")
	errRelease := errors.New("release failed")
	tests := []struct {
		name      string
		streamErr error
		releases  []string // registered in this order
		failing   string   // the release that fails, if any
		wantLog   []string
		wantErrs  []error
	}{
		{
			name:     "reverse order",
			releases: []string{"module", "workspace", "plan"},
			wantLog:  []string{"stream", "plan", "workspace", "module"},
		},
		{
			name:    "no releases",
			wantLog: []string{"stream"},
		},
		{
			name:      "errors do not stop later steps",
			streamErr: errStream,
			releases:  []string{"module", "plan"},
			failing:   "plan",
			wantLog:   []string{"stream", "plan", "module"},
			wantErrs:  []error{errStream, errRelease},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var log []string
			l, err := newLane(nil, nil, record(&log, "stream", tt.streamErr), nil, func(l *Lane) error {
				for _, name := range tt.releases {
					var err error
					if name == tt.failing {
						err = errRelease
					}
					l.Defer(record(&log, name, err))
				}
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
			err = l.Close()
			for _, want := range tt.wantErrs {
				if !errors.Is(err, want) {
					t.Errorf("Close = %v, want it to wrap %v", err, want)
				}
			}
			if tt.wantErrs == nil && err != nil {
				t.Errorf("Close = %v", err)
			}
			if !slices.Equal(log, tt.wantLog) {
				t.Errorf("Close released %q, want %q", log, tt.wantLog)
			}
			log = nil
			if err := l.Close(); err != nil || log != nil {
				t.Errorf("second Close = %v and released %q, want nil and nothing", err, log)
			}
		})
	}
}

func TestNewNilStream(t *testing.T) {
	called := false
	l, err := New(nil, nil, func(*Lane) error { called = true; return nil })
	if err == nil || l != nil || called {
		t.Fatalf("New(nil) = %v, %v, init called %v; want an error without init", l, err, called)
	}
}
