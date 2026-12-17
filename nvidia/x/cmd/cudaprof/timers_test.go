package main

import (
	"os"
	"path/filepath"
	"testing"

	"rsc.io/script/scripttest"
)

func TestTimersScript(t *testing.T) {
	hoist, err := filepath.Abs("../../isa/sass/testdata/timers/hoist.sm_121a.sass")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(hoist); err != nil {
		t.Fatal(err)
	}
	ctx, engine, env := newCLIScript(t)
	env = append(env, "HOIST="+hoist)
	scripttest.Test(t, ctx, engine, env, "testdata/timers/*.txtar")
}
