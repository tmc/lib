package peerprobe_test

import (
	"errors"
	"slices"
	"testing"
)

func TestTeardownOrder(t *testing.T) {
	var got []string
	rec := func(name string) func() error {
		return func() error { got = append(got, name); return nil }
	}
	side := func(name string, peer bool) *gpu {
		g := &gpu{undo: []func() error{rec(name + " release"), rec(name + " free")}}
		if peer {
			g.peers = []func() error{rec(name + " disable")}
		}
		return g
	}
	tests := []struct {
		name string
		gs   []*gpu
		want []string
	}{
		{"both enabled", []*gpu{side("b", true), side("a", true)},
			[]string{"b disable", "a disable", "b free", "b release", "a free", "a release"}},
		{"only first enabled", []*gpu{side("b", false), side("a", true)},
			[]string{"a disable", "b free", "b release", "a free", "a release"}},
		{"open failed", []*gpu{nil, side("a", true)},
			[]string{"a disable", "a free", "a release"}},
	}
	for _, tt := range tests {
		got = nil
		if err := teardown(tt.gs...); err != nil {
			t.Fatalf("%s: %v", tt.name, err)
		}
		if !slices.Equal(got, tt.want) {
			t.Errorf("%s: order %q, want %q", tt.name, got, tt.want)
		}
	}
}

func TestTeardownSetCurrentFails(t *testing.T) {
	errSet := errors.New("set current")
	tests := []struct {
		name    string
		failA   bool // side a cannot select its context
		failB   bool
		want    []string
		wantErr bool
	}{
		{"a fails", true, false,
			[]string{"b disable", "b free", "a free"}, true},
		{"b fails", false, true,
			[]string{"a disable", "b free", "a free"}, true},
		{"neither fails", false, false,
			[]string{"b disable", "a disable", "b free", "a free"}, false},
	}
	for _, tt := range tests {
		var got []string
		rec := func(name string) func() error {
			return func() error { got = append(got, name); return nil }
		}
		side := func(name string, fail bool) *gpu {
			g := &gpu{
				ctx:   1,
				undo:  []func() error{rec(name + " free")},
				peers: []func() error{rec(name + " disable")},
			}
			g.setCurrent = func() error {
				if fail {
					return errSet
				}
				return nil
			}
			return g
		}
		ga, gb := side("a", tt.failA), side("b", tt.failB)
		err := teardown(gb, ga)
		if (err != nil) != tt.wantErr || (tt.wantErr && !errors.Is(err, errSet)) {
			t.Errorf("%s: error %v, want error %v", tt.name, err, tt.wantErr)
		}
		// The failing side must issue no peer-disable call; the other
		// side still disables and every side still closes.
		for _, c := range got {
			if c == "a disable" && tt.failA || c == "b disable" && tt.failB {
				t.Errorf("%s: %q ran after SetCurrent failed", tt.name, c)
			}
		}
		if !slices.Equal(got, tt.want) {
			t.Errorf("%s: calls %q, want %q", tt.name, got, tt.want)
		}
	}
}
