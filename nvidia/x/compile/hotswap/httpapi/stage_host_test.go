package httpapi

import (
	"context"
	"errors"
	"net/http"
	"os"
	"os/exec"
	"runtime"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/stage"
)

type hostStageLoader struct{}

func (hostStageLoader) Compile(context.Context, hotswap.Source) (*hotswap.Compilation, error) {
	return nil, errors.New("host-stage test must not compile CUDA")
}
func (hostStageLoader) Load(context.Context, *hotswap.Compilation) (hotswap.Kernel, error) {
	return nil, errors.New("host-stage test must not load CUDA")
}

func TestStageActualHostEndpointLifecycle(t *testing.T) {
	if runtime.GOOS != "linux" && runtime.GOOS != "darwin" {
		t.Skip("host stage library is supported on linux and darwin")
	}
	cc, err := exec.LookPath("cc")
	if err != nil {
		t.Fatal(err)
	}
	builder, err := stage.NewBuilder(t.TempDir(), cc)
	if err != nil {
		t.Fatal(err)
	}
	service, err := hotswap.NewService(hostStageLoader{})
	if err != nil {
		t.Fatal(err)
	}
	checker := func(ctx context.Context, state hotswap.State) error {
		p, err := service.RunStage(ctx, state.Name, hotswap.StageLaunch{})
		if p != nil {
			err = errors.Join(err, p.Wait(ctx))
		}
		return err
	}
	h, err := New(service, Resources{Stages: map[string]StageBinding{"glue": {Builder: builder, Schema: hotswap.StageSpec{HostOnly: true}}}, Checkers: map[string]hotswap.Checker{"actual-C": checker}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := h.Close(context.Background()); err != nil {
			t.Error(err)
		}
	})
	original := "int stage(struct stage_ctx *ctx) { return ctx && ctx->version == 1 ? 0 : 91; }"
	r, status := stageRequest(t, h, "register_stage", Request{Name: "glue", Label: "original", StageCode: original})
	if status != 200 || r.Failure != nil || r.State == nil || r.State.Kind != "stage" || r.State.Label != "original" {
		t.Fatal(r, status)
	}
	initial := *r.State
	if _, status := stageRequest(t, h, "set_check", Request{Name: "glue", Label: "policy", Checker: "actual-C"}); status != 200 {
		t.Fatal(status)
	}
	wrong, status := stageRequest(t, h, "push_stage", Request{Name: "glue", Label: "wrong", StageCode: "int stage(struct stage_ctx *ctx) { return 17; }"})
	if status != 200 || wrong.Failure == nil || wrong.Push == nil || !wrong.Push.Published || !wrong.Push.RolledBack || wrong.Push.Report.Outcome != hotswap.OutcomeWrongAnswer {
		t.Fatal("missing actual C refusal/rollback", wrong, status)
	}
	r, status = stageRequest(t, h, "run_stage", Request{Name: "glue", Label: "restored"})
	if status != 200 || r.Failure != nil || r.Handle == "" || r.State != nil {
		t.Fatal("restored original cannot run", r, status)
	}
	completed, status := stageRequest(t, h, "wait", Request{Handle: r.Handle, Label: "complete"})
	if status != 200 || completed.Failure != nil || completed.Handle != "" || completed.State != nil {
		t.Fatal("stage owner not drained", completed, status)
	}
	good, status := stageRequest(t, h, "push_stage", Request{Name: "glue", Label: "good", StageCode: original + "\n/* repaired source */\n"})
	if status != 200 || good.Failure != nil || good.Push == nil || !good.Push.Published || good.Push.RolledBack {
		t.Fatal(good, status)
	}
	r, status = stageRequest(t, h, "revert_stage", Request{Name: "glue", Label: "revert"})
	if status != 200 || r.Failure != nil || r.State == nil || r.State.Version != initial.Version || r.State.SourceDigest != initial.SourceDigest || r.State.Generation <= initial.Generation || r.State.Label != "revert" {
		t.Fatal(r, status)
	}
}

func TestQualifiedStageActualHostEndpoint(t *testing.T) {
	if runtime.GOOS != "linux" && runtime.GOOS != "darwin" {
		t.Skip("host stage library is supported on linux and darwin")
	}
	cc, err := exec.LookPath("cc")
	if err != nil {
		t.Skip("cc unavailable")
	}
	builder, err := stage.NewBuilder(t.TempDir(), cc)
	if err != nil {
		t.Fatal(err)
	}
	service, err := hotswap.NewService(hostStageLoader{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := service.Close(context.Background()); err != nil {
			t.Error(err)
		}
	})
	source := stage.Source{
		Code: `int fixture_version = VERSION;
int stage(struct stage_ctx *ctx) { return ctx && fixture_version > 0 ? 0 : 88; }`,
		Flags: []string{"-g0", "-DVERSION=1"},
	}
	if runtime.GOOS == "darwin" {
		source.Flags = append(source.Flags, "-Wl,-install_name,@rpath/qualification-endpoint.so")
	}
	updated := stage.Source{Code: source.Code, Flags: append([]string(nil), source.Flags...)}
	updated.Flags[1] = "-DVERSION=2"
	approve := func(compiled stage.Source) (StageQualification, string) {
		t.Helper()
		artifact, err := builder.Build(t.Context(), compiled)
		if err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile(artifact.Path())
		if err != nil {
			t.Fatal(err)
		}
		q, err := QualifyStage(source, data, stageTestReceipt(data))
		if err != nil {
			t.Fatal(err)
		}
		return q, artifact.SHA256()
	}
	first, firstSHA := approve(source)
	second, secondSHA := approve(updated)
	if first.ID() == second.ID() || firstSHA == secondSHA {
		t.Fatal("approved artifacts must have distinct IDs")
	}
	h, err := New(service, Resources{QualifiedStagesOnly: true, Stages: map[string]StageBinding{
		"glue": {Builder: builder, Schema: hotswap.StageSpec{HostOnly: true}, Flags: source.Flags,
			Qualifications: []StageQualification{first, second}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	request := Request{Name: "glue", Label: "qualified", StageCode: source.Code}
	register := func(want string) Response {
		t.Helper()
		got, status := stageRequest(t, h, "register_stage", request)
		if status != http.StatusOK || got.Failure != nil || got.State == nil || got.State.ArtifactSHA256 != want {
			t.Fatalf("qualified register: %d %+v", status, got)
		}
		return got
	}
	for _, id := range []string{"", "invalid", stageTestReceipt([]byte("third")).Candidate.SHA256} {
		request.StageQualification = id
		if got, status := stageRequest(t, h, "register_stage", request); status != http.StatusBadRequest {
			t.Fatalf("ambiguous or unknown selector %q: %d %+v", id, status, got)
		}
	}
	request.StageQualification = first.ID()
	request.StageCode += " "
	if got, status := stageRequest(t, h, "register_stage", request); status != http.StatusBadRequest {
		t.Fatalf("ID bypassed source binding: %d %+v", status, got)
	}
	request.StageCode = source.Code
	register(firstSHA)
	if _, err := service.SetCheck("glue", hotswap.CheckConfig{Checker: func(ctx context.Context, state hotswap.State) error {
		p, err := service.RunStage(ctx, state.Name, hotswap.StageLaunch{})
		if p != nil {
			err = errors.Join(err, p.Wait(ctx))
		}
		return err
	}}, "host check"); err != nil {
		t.Fatal(err)
	}
	if _, err := service.SetCompileFlags("glue", updated.Flags, "effective flags"); err != nil {
		t.Fatal(err)
	}
	refused, status := stageRequest(t, h, "push_stage", request)
	if status != http.StatusOK || refused.Failure == nil || refused.Push == nil || refused.Push.Published {
		t.Fatalf("previous ID accepted changed output: %d %+v", status, refused)
	}
	request.StageQualification = second.ID()
	result, status := stageRequest(t, h, "push_stage", request)
	if status != http.StatusOK || result.Failure != nil || result.Push == nil || !result.Push.Published || result.Push.Selected.ArtifactSHA256 != secondSHA {
		t.Fatalf("qualified push: %d %+v", status, result)
	}
}
