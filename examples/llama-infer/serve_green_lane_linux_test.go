//go:build linux && !tpu

package main

import (
	"reflect"
	"testing"
	"unsafe"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// TestServeLaneSharesState checks that a lane carries every field of its
// parent's serveShared and the settings it starts from. It fills each
// serveShared field with a value other than its zero value, so a field
// added to serveShared but dropped from the lane's copy fails here.
func TestServeLaneSharesState(t *testing.T) {
	s := &serveStep{
		dev:             new(cuda.Device),
		runtimeSnapshot: &servesettings.Snapshot{},
		eager:           true,
		tiled:           true,
		pageable:        true,
		pdl:             true,
	}
	shared := reflect.ValueOf(&s.serveShared).Elem()
	for i := range shared.NumField() {
		f := shared.Type().Field(i)
		v := reflect.NewAt(f.Type, unsafe.Pointer(shared.Field(i).UnsafeAddr())).Elem()
		fillNonZero(v)
		if v.IsZero() {
			t.Fatalf("serveShared.%s: cannot fill a %v; extend fillNonZero", f.Name, f.Type)
		}
	}

	l := s.laneStep()
	got := reflect.ValueOf(&l.serveShared).Elem()
	for i := range shared.NumField() {
		f := shared.Type().Field(i)
		if !reflect.DeepEqual(valueOf(got.Field(i)), valueOf(shared.Field(i))) {
			t.Errorf("lane serveShared.%s differs from its parent's", f.Name)
		}
	}
	for _, c := range []struct {
		name      string
		got, want any
	}{
		{"dev", l.dev, s.dev},
		{"runtimeSnapshot", l.runtimeSnapshot, s.runtimeSnapshot},
		{"eager", l.eager, s.eager},
		{"tiled", l.tiled, s.tiled},
		{"pageable", l.pageable, s.pageable},
		{"pdl", l.pdl, s.pdl},
	} {
		if c.got != c.want {
			t.Errorf("lane %s = %v, want %v", c.name, c.got, c.want)
		}
	}
	if l.graphs == nil {
		t.Error("lane graphs is nil")
	}
}

// valueOf returns the value addressable v holds, unexported or not.
func valueOf(v reflect.Value) any {
	return reflect.NewAt(v.Type(), unsafe.Pointer(v.UnsafeAddr())).Elem().Interface()
}

// fillNonZero sets v, which must be settable, to a value other than its
// zero value where its kind allows: numbers to 1, true, pointers to a new
// value, and slices, arrays and structs element by element.
func fillNonZero(v reflect.Value) {
	switch v.Kind() {
	case reflect.Bool:
		v.SetBool(true)
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		v.SetInt(1)
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		v.SetUint(1)
	case reflect.Float32, reflect.Float64:
		v.SetFloat(1)
	case reflect.String:
		v.SetString("x")
	case reflect.Slice:
		v.Set(reflect.MakeSlice(v.Type(), 1, 1))
		fillNonZero(v.Index(0))
	case reflect.Array:
		for i := range v.Len() {
			fillNonZero(v.Index(i))
		}
	case reflect.Pointer:
		v.Set(reflect.New(v.Type().Elem()))
	case reflect.Struct:
		for i := range v.NumField() {
			f := v.Field(i)
			fillNonZero(reflect.NewAt(f.Type(), unsafe.Pointer(f.UnsafeAddr())).Elem())
		}
	}
}
