//go:build linux && !tpu

package main

import (
	"errors"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

func TestBatchArgmaxCampaignLeaseRecheck(t *testing.T) {
	refused := errors.New("refused inherited job")
	observe := func() (lock.Owner, lock.JobIdentity, error) {
		return lock.Owner{}, lock.JobIdentity{}, refused
	}
	if check, err := batchArgmaxCampaignLease(observe); check != nil || !errors.Is(err, refused) {
		t.Fatalf("failed initial observation = %v", err)
	}

	var observationError error
	owner := lock.Owner{PID: 42}
	newOwner := func() lock.Owner {
		got := owner
		got.At = time.Date(2026, 11, 27, 0, 0, 0, 0, time.FixedZone("", 5*3600+30*60))
		return got
	}
	check, err := batchArgmaxCampaignLease(func() (lock.Owner, lock.JobIdentity, error) {
		return newOwner(), lock.JobIdentity{}, observationError
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := check(); err != nil {
		t.Fatal(err)
	}
	owner.PID++
	if err := check(); err == nil {
		t.Fatal("changed owner passed the recheck")
	}
	observationError = refused
	if err := check(); !errors.Is(err, refused) {
		t.Fatalf("failed recheck = %v, want %v", err, refused)
	}
}
