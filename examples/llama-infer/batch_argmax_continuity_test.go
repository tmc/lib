//go:build linux || darwin

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/httpapi"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/stage"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

type continuityHostLoader struct{}

func (continuityHostLoader) Compile(context.Context, hotswap.Source) (*hotswap.Compilation, error) {
	return nil, errors.New("continuity host control does not compile CUDA")
}

func (continuityHostLoader) Load(context.Context, *hotswap.Compilation) (hotswap.Kernel, error) {
	return nil, errors.New("continuity host control does not load CUDA kernels")
}

type continuityRow struct {
	tokens []int32
}

type continuityStep struct {
	id       string
	row      *continuityRow
	position int
	previous int32
	owner    *hotswap.PendingStage
	resume   chan struct{}
}

type continuityHostBatch struct {
	control  context.Context
	service  *hotswap.Service
	row      *continuityRow
	steps    chan continuityStep
	released chan *continuityRow
}

func (b *continuityHostBatch) Prefill(_ context.Context, state *continuousbatch.State) (continuousbatch.Token, error) {
	state.KV = b.row
	state.Position = 8
	return continuousbatch.Token{ID: 2}, nil
}

func (b *continuityHostBatch) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	if len(states) != 1 {
		return []continuousbatch.Result{{Err: errors.New("continuity control expects one row")}}
	}
	s := states[0]
	row, ok := s.KV.(*continuityRow)
	if !ok || row != b.row {
		return []continuousbatch.Result{{Err: errors.New("request lost its original row ownership")}}
	}
	owner, err := b.service.RunStage(ctx, "argmax-host", hotswap.StageLaunch{})
	if err != nil {
		if owner != nil {
			err = errors.Join(err, owner.Wait(context.Background()))
		}
		return []continuousbatch.Result{{Err: err}}
	}
	step := continuityStep{s.ID, row, s.Position, s.Current, owner, make(chan struct{})}
	select {
	case b.steps <- step:
	case <-b.control.Done():
		_ = owner.Wait(context.Background())
		return []continuousbatch.Result{{Err: b.control.Err()}}
	}
	select {
	case <-step.resume:
	case <-b.control.Done():
		_ = owner.Wait(context.Background())
		return []continuousbatch.Result{{Err: b.control.Err()}}
	}
	var pending pendingBatchArgmaxStage
	id, invoked, err := waitBatchArgmaxStage(&pending, owner, nil)
	if err != nil || !invoked || pending != nil || len(id.Functions) != 0 {
		return []continuousbatch.Result{{Err: fmt.Errorf("host stage completion: identity %+v, error %v", id, err)}}
	}
	if checkBatchArgmaxStageIdentity(id, invoked) == nil {
		return []continuousbatch.Result{{Err: errors.New("host control acquired a native identity")}}
	}

	// Only this CPU reference computes the token. The actual stage shared
	// library and selection run above, with no CUDA allocation or function.
	logits := [3][4]float32{{0, 9, 1, 2}, {0, 9, 1, 2}, {8, 8, 1, 3}}
	if len(row.tokens) >= len(logits) {
		return []continuousbatch.Result{{Err: errors.New("too many decode steps")}}
	}
	values := logits[len(row.tokens)]
	best := 0
	for i := 1; i < len(values); i++ {
		if values[i] > values[best] {
			best = i
		}
	}
	row.tokens = append(row.tokens, s.Current)
	return []continuousbatch.Result{{Token: continuousbatch.Token{ID: int32(best)}}}
}

func (b *continuityHostBatch) Release(s *continuousbatch.State) {
	row, _ := s.KV.(*continuityRow)
	s.KV = nil
	select {
	case b.released <- row:
	case <-b.control.Done():
	}
}

func TestBatchArgmaxHostRequestContinuity(t *testing.T) {
	cc, err := exec.LookPath("cc")
	if err != nil {
		t.Skip("host C compiler unavailable")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	builder, err := stage.NewBuilder(t.TempDir(), cc)
	if err != nil {
		t.Fatal(err)
	}
	service, err := hotswap.NewService(continuityHostLoader{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := service.Close(context.Background()); err != nil {
			t.Error(err)
		}
	})
	flags := []string{"-g0"}
	if runtime.GOOS == "darwin" {
		flags = append(flags, "-Wl,-install_name,@rpath/continuity.so")
	}
	base := stage.Source{Flags: flags, Code: "int stage(struct stage_ctx *ctx) { return ctx->version == 1 ? 0 : 91; }"}
	next := stage.Source{Flags: flags, Code: "int stage(struct stage_ctx *ctx) { return ctx->size == sizeof(*ctx) ? 0 : 92; }"}
	build := func(source stage.Source) string {
		t.Helper()
		a, err := builder.Build(ctx, source)
		if err != nil {
			t.Fatal(err)
		}
		return a.SHA256()
	}
	oldLibrary, newLibrary := build(base), build(next)
	if oldLibrary == newLibrary {
		t.Fatal("fixture stages share an artifact identity")
	}
	spec := hotswap.StageSpec{HostOnly: true}
	initial, err := service.RegisterQualifiedStage(ctx, "argmax-host", builder, base, spec, "old", oldLibrary)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := service.SetCheck("argmax-host", hotswap.CheckConfig{Checker: func(ctx context.Context, selected hotswap.State) error {
		p, err := service.RunStage(ctx, selected.Name, hotswap.StageLaunch{})
		if p == nil {
			return errors.Join(err, errors.New("stage checker received no owner"))
		}
		return errors.Join(err, p.Wait(ctx))
	}}, "check"); err != nil {
		t.Fatal(err)
	}

	// Pinned promotion input is a test policy fixture, not GPU evidence.
	// The app binds its promoted receipt to both a synthetic kernel identity
	// and the exact real host library it may publish.
	kernelBase := receipt.DigestBytes([]byte("CPU fixture baseline kernel"))
	kernelNext := receipt.DigestBytes([]byte("CPU fixture candidate kernel"))
	good := receipt.DigestBytes([]byte("CPU fixture approved receipt"))
	equal := receipt.DigestBytes([]byte("CPU fixture equal-wall receipt"))
	wrong := receipt.DigestBytes([]byte("CPU fixture wrong-answer receipt"))
	record := func(id string, promoted bool, reason string) string {
		t.Helper()
		row := map[string]any{
			"schema": "cudaprof-hillclimb-step/v1", "cohort": "sm_103a", "kernel": "BatchArgmax",
			"base_sha256": kernelBase, "candidate_sha256": kernelNext, "receipt_sha256": id,
			"evidence_sha256": receipt.DigestBytes([]byte(id)), "stage": 2, "promoted": promoted,
		}
		if reason != "" {
			row["dead_end"] = reason
		}
		raw, err := json.Marshal(row)
		if err != nil {
			t.Fatal(err)
		}
		return string(raw) + "\n"
	}
	ledger := record(good, true, "") + record(equal, false, "wall_time_not_improved") + record(wrong, false, "wrong_answer")
	authorize, err := httpapi.NewPromotionAuthorizer(strings.NewReader(ledger), receipt.DigestBytes([]byte(ledger)), "sm_103a")
	if err != nil {
		t.Fatal(err)
	}
	promote := func(id, kernel, library string) (*hotswap.PushResult, error) {
		if err := authorize(ctx, id); err != nil {
			return nil, err
		}
		if id != good || kernel != kernelNext || library != newLibrary {
			return nil, errors.New("receipt does not bind this kernel and host library")
		}
		return service.PushQualifiedStage(ctx, "argmax-host", next, spec, "new", library)
	}

	backend := &continuityHostBatch{
		control: ctx, service: service, row: new(continuityRow),
		steps: make(chan continuityStep), released: make(chan *continuityRow, 2),
	}
	scheduler, err := continuousbatch.New(backend, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 4})
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		cancel()
		if err := scheduler.Close(); err != nil {
			t.Error(err)
		}
	}()
	response, err := scheduler.Submit(ctx, continuousbatch.Request{ID: "same-request", MaxTokens: 4})
	if err != nil {
		t.Fatal(err)
	}
	step := func(pos int, previous int32, state hotswap.State) continuityStep {
		t.Helper()
		select {
		case got := <-backend.steps:
			id, ok := got.owner.Identity()
			if !ok || id.Stage.Generation != state.Generation || id.Stage.Version != state.Version ||
				id.ArtifactSHA256 != state.ArtifactSHA256 || len(id.Functions) != 0 ||
				got.id != "same-request" || got.row != backend.row || got.position != pos || got.previous != previous {
				t.Fatalf("step = %+v, identity = %+v; expected position %d, prior %d and stage %+v", got, id, pos, previous, state)
			}
			return got
		case <-ctx.Done():
			t.Fatal(ctx.Err())
			return continuityStep{}
		}
	}
	first := step(8, 2, initial)
	before, err := service.Status("argmax-host")
	if err != nil {
		t.Fatal(err)
	}
	for _, bad := range [][3]string{{equal, kernelNext, newLibrary}, {wrong, kernelNext, newLibrary}, {good, kernelBase, newLibrary}, {good, kernelNext, oldLibrary}} {
		if p, err := promote(bad[0], bad[1], bad[2]); p != nil || err == nil {
			t.Fatalf("denied promotion was admitted: %+v, %v", p, err)
		}
		if after, err := service.Status("argmax-host"); err != nil || after != before {
			t.Fatalf("denied promotion changed selection: %+v, %v", after, err)
		}
	}
	promoted, err := promote(good, kernelNext, newLibrary)
	if err != nil || !promoted.Published || promoted.Selected.Version == initial.Version ||
		promoted.Selected.ArtifactSHA256 != newLibrary {
		t.Fatalf("promotion = %+v, %v", promoted, err)
	}
	close(first.resume)
	second := step(9, 1, promoted.Selected)
	oldAfter, _ := first.owner.Identity()
	if oldAfter.Stage.Version != initial.Version || oldAfter.ArtifactSHA256 != oldLibrary {
		t.Fatalf("in-flight owner changed selection: %+v", oldAfter)
	}
	restored, err := service.RevertStage(ctx, "argmax-host", "restored")
	if err != nil || restored.Version != initial.Version || restored.Generation <= promoted.Selected.Generation {
		t.Fatalf("reversion = %+v, %v", restored, err)
	}
	close(second.resume)
	third := step(10, 1, restored)
	newAfter, _ := second.owner.Identity()
	if newAfter.Stage.Version != promoted.Selected.Version || newAfter.ArtifactSHA256 != newLibrary {
		t.Fatalf("promoted owner changed on revert: %+v", newAfter)
	}
	close(third.resume)
	var tokens []int32
	for token := range response.Tokens {
		tokens = append(tokens, token.ID)
	}
	if err := <-response.Done; err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(tokens, []int32{2, 1, 1, 0}) || !slices.Equal(backend.row.tokens, []int32{2, 1, 1}) {
		t.Fatalf("streamed tokens = %v, row writes = %v", tokens, backend.row.tokens)
	}
	select {
	case row := <-backend.released:
		if row != backend.row {
			t.Fatal("scheduler released a different row")
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
}
