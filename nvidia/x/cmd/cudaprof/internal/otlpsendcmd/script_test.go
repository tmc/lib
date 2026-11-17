package otlpsendcmd

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/otlp"
	"rsc.io/script"
	"rsc.io/script/scripttest"
)

// TestScript runs the scripts in testdata/script against an in-process
// OTLP receiver at $ENDPOINT. The otlpsend command calls run in this
// process; no program is built or executed.
func TestScript(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "script-test-key")
	t.Setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "")
	srv := otlp.NewSink()
	srv.SetDefault(protobufOK)
	t.Cleanup(srv.Close) // scripttest runs the scripts as parallel subtests

	cmds := scripttest.DefaultCmds()
	cmds["otlpsend"] = script.Command(
		script.CmdUsage{Summary: "run otlpsend in process", Args: "args..."},
		func(s *script.State, args ...string) (script.WaitFunc, error) {
			var stdout, stderr bytes.Buffer
			err := run(s.Context(), args, bytes.NewReader(nil), &stdout, &stderr)
			if err != nil {
				// As main does.
				fmt.Fprintln(&stderr, err)
				err = errors.New("exit status 1")
			}
			return func(*script.State) (string, string, error) {
				return stdout.String(), stderr.String(), err
			}, nil
		})
	engine := &script.Engine{Cmds: cmds, Conds: scripttest.DefaultConds()}
	scripttest.Test(t, context.Background(), engine, []string{"ENDPOINT=" + srv.URL}, "testdata/script/*.txt")
}
