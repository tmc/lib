package tracesummarycmd

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"testing"

	"rsc.io/script"
	"rsc.io/script/scripttest"
)

// TestScript runs the scripts in testdata/script. The tracesummary
// command calls run in this process; no program is built.
func TestScript(t *testing.T) {
	cmds := scripttest.DefaultCmds()
	cmds["tracesummary"] = script.Command(
		script.CmdUsage{Summary: "run tracesummary in process", Args: "args..."},
		func(s *script.State, args ...string) (script.WaitFunc, error) {
			// Files named in args are in the script's directory.
			for i, a := range args {
				if _, err := os.Stat(s.Path(a)); err == nil {
					args[i] = s.Path(a)
				}
			}
			var stdout, stderr bytes.Buffer
			err := run(args, &stdout, &stderr)
			if err != nil {
				fmt.Fprintln(&stderr, err) // as main does
				err = errors.New("exit status 1")
			}
			return func(*script.State) (string, string, error) {
				return stdout.String(), stderr.String(), err
			}, nil
		})
	engine := &script.Engine{Cmds: cmds, Conds: scripttest.DefaultConds()}
	scripttest.Test(t, context.Background(), engine, nil, "testdata/script/*.txt")
}
