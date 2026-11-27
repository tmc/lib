package main

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
)

type testBatchArgmaxStage struct {
	identity hotswap.StageLaunchIdentity
	waitErr  error
	waits    int
}

func (p *testBatchArgmaxStage) Identity() (hotswap.StageLaunchIdentity, bool) {
	return p.identity, true
}

func (p *testBatchArgmaxStage) Wait(ctx context.Context) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}
	p.waits++
	return p.waitErr
}

func TestBatchArgmaxStageOwnership(t *testing.T) {
	digest := strings.Repeat("1", 64)
	identity := hotswap.StageLaunchIdentity{
		Stage:          hotswap.State{Kind: "stage", Generation: 3, Version: 2, ArtifactSHA256: digest},
		ArtifactSHA256: digest,
		Functions:      []hotswap.StageLaunchFunction{{Entry: "BatchArgmax", CUBINSHA256: strings.Repeat("2", 64)}},
	}
	var owner pendingBatchArgmaxStage
	syncErr := errors.New("stream still owns scratch")
	launchErr := errors.New("launch returned error")
	p := &testBatchArgmaxStage{identity: identity, waitErr: syncErr}
	observeCalls := 0
	observe := func(got hotswap.StageLaunchIdentity) {
		observeCalls++
		if got.Stage != identity.Stage || got.ArtifactSHA256 != digest || p.waits != 1 {
			t.Errorf("observed identity before completion or with different owner: %+v", got)
		}
	}

	err := finishBatchArgmaxStage(&owner, p, launchErr, observe)
	if !errors.Is(err, syncErr) || !errors.Is(err, launchErr) || owner != p || observeCalls != 0 || p.waits != 1 {
		t.Fatalf("failed invocation: error %v, retained %v, observed %d, waits %d", err, owner == p, observeCalls, p.waits)
	}
	p.waitErr = nil
	if err := drainBatchArgmaxStage(&owner); err != nil || owner != nil || p.waits != 2 {
		t.Fatalf("retry: error %v, retained %v, waits %d", err, owner != nil, p.waits)
	}
	p.waits = 0
	if err := finishBatchArgmaxStage(&owner, p, nil, observe); err != nil || owner != nil || observeCalls != 1 {
		t.Fatalf("completed invocation: error %v, retained %v, observed %d", err, owner != nil, observeCalls)
	}
	p.identity.Stage.ArtifactSHA256 = ""
	if err := finishBatchArgmaxStage(&owner, p, nil, observe); err == nil || owner != nil || p.waits != 2 || observeCalls != 1 {
		t.Fatalf("unqualified invocation: error %v, retained %v, observed %d, waits %d", err, owner != nil, observeCalls, p.waits)
	}
	if err := finishBatchArgmaxStage(&owner, nil, nil, observe); err == nil {
		t.Fatal("invocation without a pending owner was accepted")
	}
}
