package main

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
)

// BatchArgmaxStageBinding is provided by the application owning a qualified
// stage service. Run must admit only qualified single-row BatchArgmax
// invocations with the stock greedy argmax and tie-breaking behavior, one
// CUDA launch, an exact float32 logits buffer, int32 token output and
// the supplied stream. The application controls which qualified generation
// Run selects. The application must keep its service alive until serving
// drains the pending owners and close the service before the engine device.
type BatchArgmaxStageBinding struct {
	VocabSize int
	Run       func(context.Context, hotswap.StageLaunch) (*hotswap.PendingStage, error)
	// Observe receives the exact identity of each successful, completed
	// invocation. It runs synchronously and must not reenter serving.
	Observe func(hotswap.StageLaunchIdentity)
}

func (b *BatchArgmaxStageBinding) validate(vocab int) error {
	if b.Run == nil || b.VocabSize != vocab || vocab <= 0 || vocab > math.MaxInt32 {
		return errors.New("cuda batch argmax stage: need a qualified binding for the model vocabulary")
	}
	return nil
}

func checkBatchArgmaxStageIdentity(id hotswap.StageLaunchIdentity, invoked bool) error {
	if !invoked || id.Stage.ArtifactSHA256 == "" || id.Stage.ArtifactSHA256 != id.ArtifactSHA256 ||
		len(id.Functions) != 1 || id.Functions[0].Entry != "BatchArgmax" ||
		id.Functions[0].CUBINSHA256 == "" {
		return errors.New("cuda batch argmax stage: invocation lacks qualified BatchArgmax identity")
	}
	return nil
}

type pendingBatchArgmaxStage interface {
	Wait(context.Context) error
	Identity() (hotswap.StageLaunchIdentity, bool)
}

func drainBatchArgmaxStage(p *pendingBatchArgmaxStage) error {
	if *p == nil {
		return nil
	}
	if err := (*p).Wait(context.Background()); err != nil {
		return fmt.Errorf("cuda batch argmax stage: drain invocation: %w", err)
	}
	*p = nil
	return nil
}

// finishBatchArgmaxStage retains pending work even when the launch reports
// failure. Serving must drain it before reusing or freeing its buffers.
func finishBatchArgmaxStage(held *pendingBatchArgmaxStage, pending pendingBatchArgmaxStage, launchErr error, observe func(hotswap.StageLaunchIdentity)) error {
	id, invoked, err := waitBatchArgmaxStage(held, pending, launchErr)
	if pending != nil {
		err = errors.Join(err, checkBatchArgmaxStageIdentity(id, invoked))
	}
	if err == nil && observe != nil {
		observe(id)
	}
	return err
}

// waitBatchArgmaxStage transfers ownership and returns the invocation snapshot.
func waitBatchArgmaxStage(held *pendingBatchArgmaxStage, pending pendingBatchArgmaxStage, launchErr error) (hotswap.StageLaunchIdentity, bool, error) {
	if pending == nil {
		if launchErr == nil {
			launchErr = errors.New("cuda batch argmax stage: binding returned no invocation owner")
		}
		return hotswap.StageLaunchIdentity{}, false, launchErr
	}
	*held = pending
	id, invoked := pending.Identity()
	return id, invoked, errors.Join(launchErr, drainBatchArgmaxStage(held))
}
