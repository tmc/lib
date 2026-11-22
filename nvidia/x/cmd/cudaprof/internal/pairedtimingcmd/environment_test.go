package pairedtimingcmd

import (
	"bytes"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

// blocksInput returns a blocks-format input of one series whose candidate
// is twice as fast, carrying environment, a JSON array, when it is not
// empty.
func blocksInput(environment string) string {
	if environment != "" {
		environment = `, "environment": ` + environment
	}
	return fmt.Sprintf(`{"series": [{"name": "decode-1", "load": "decode", "weight": 1,
		"blocks": [[10, 5, 5, 10], [10, 5, 5, 10]]%s}]}`, environment)
}

// armJSON returns the record of one arm with full evidence at SM clock mhz.
func armJSON(name string, mhz int, extra string) string {
	return fmt.Sprintf(`{"arm": %q, "process_samples": 2, "clock_samples": 5, "clock_coverage": 1,
		"sm_clock_min_mhz": %d, "sm_clock_max_mhz": %d, "sm_clock_mean_mhz": %d, "clocks_event_reason_bits": 0%s}`,
		name, mhz, mhz, mhz, extra)
}

func TestRunEnvironment(t *testing.T) {
	const foreign = `, "foreign_processes": [{"pid": 4242, "used_memory_bytes": 1048576}]`
	clean := "[" + armJSON("a1", 2040, "") + "," + armJSON("b1", 2040, "") + "]"
	contended := "[" + armJSON("a1", 2040, "") + "," + armJSON("b1", 2040, foreign) + "]"
	drifted := "[" + armJSON("a1", 2040, "") + "," + armJSON("b1", 1900, "") + "]"
	score := regexp.MustCompile(`(?m)^score `)
	tests := []struct {
		name   string
		args   []string
		input  string
		err    string // a substring of the error; empty for none
		prefix string // what stdout begins with
		scored bool
	}{
		{"no environment", nil, blocksInput(""), "",
			"environment: unchecked\n  input carries no environment records\n\n", true},
		{"clear", nil, blocksInput(clean), "", "environment: clear\n\n", true},
		{"void", nil, blocksInput(contended), "environment void",
			"environment: void\n  arm b1: foreign process 4242 on the device\n\n", false},
		{"void allowed", []string{"-allow-void"}, blocksInput(contended), "",
			"environment: void\n  arm b1: foreign process 4242 on the device\n\n", true},
		{"unchecked required", []string{"-require-environment"}, blocksInput(""), "environment unchecked",
			"environment: unchecked\n  input carries no environment records\n\n", false},
		{"unchecked required despite allow-void", []string{"-require-environment", "-allow-void"}, blocksInput(""), "environment unchecked",
			"environment: unchecked\n", false},
		{"clear required", []string{"-require-environment"}, blocksInput(clean), "", "environment: clear\n\n", true},
		{"clock spread", nil, blocksInput(drifted), "sm clock spread 7.37% exceeds 2.00%",
			"environment: void\n  group decode-1: sm clock spread 7.37%", false},
		{"clock spread within tolerance", []string{"-clock-tolerance-frac", "0.1"}, blocksInput(drifted), "",
			"environment: clear\n\n", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			err := run(tt.args, strings.NewReader(tt.input), &stdout, &stderr)
			switch {
			case tt.err == "" && err != nil:
				t.Fatalf("run: %v", err)
			case tt.err != "" && (err == nil || !strings.Contains(err.Error(), tt.err)):
				t.Fatalf("run = %v, want an error containing %q", err, tt.err)
			}
			out := stdout.String()
			if !strings.HasPrefix(out, tt.prefix) {
				t.Errorf("stdout begins\n%q\nwant\n%q", out, tt.prefix)
			}
			if got := score.MatchString(out); got != tt.scored {
				t.Errorf("score line printed = %v, want %v:\n%s", got, tt.scored, out)
			}
			if !tt.scored {
				// The load table's header says speedup and the score
				// line does not, so each is looked for on its own.
				for _, s := range []string{"speedup", "blocks won", "shape"} {
					if strings.Contains(out, s) {
						t.Errorf("refused run printed %q:\n%s", s, out)
					}
				}
			}
		})
	}
}

func TestRunEnvironmentJSON(t *testing.T) {
	const foreign = `, "foreign_processes": [{"pid": 4242, "used_memory_bytes": 1048576}]`
	clean := "[" + armJSON("a1", 2040, "") + "," + armJSON("b1", 2040, "") + "]"
	contended := "[" + armJSON("a1", 2040, "") + "," + armJSON("b1", 2040, foreign) + "]"

	var stdout, stderr bytes.Buffer
	err := run([]string{"-json"}, strings.NewReader(blocksInput(contended)), &stdout, &stderr)
	if err == nil || !strings.Contains(err.Error(), "environment void") {
		t.Errorf("void input = %v, want an environment void error", err)
	}
	if stdout.Len() != 0 {
		t.Errorf("refused -json run printed %q, want nothing", stdout.String())
	}

	for _, tt := range []struct {
		name, input, state, group string
	}{
		{"clear", blocksInput(clean), telemetry.EnvironmentClear, "decode-1"},
		{"unchecked", blocksInput(""), telemetry.EnvironmentUnchecked, ""},
	} {
		stdout.Reset()
		if err := run([]string{"-json"}, strings.NewReader(tt.input), &stdout, &stderr); err != nil {
			t.Fatalf("%s: %v", tt.name, err)
		}
		var rep struct {
			Speedup     float64
			Environment *telemetry.Environment
		}
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("%s: %v\n%s", tt.name, err, stdout.String())
		}
		if rep.Environment == nil || rep.Environment.State != tt.state || rep.Speedup != 2 {
			t.Fatalf("%s: environment %+v, speedup %v; want state %s and speedup 2", tt.name, rep.Environment, rep.Speedup, tt.state)
		}
		// A record's own group is overwritten with its series name.
		for _, a := range rep.Environment.Arms {
			if a.Group != tt.group {
				t.Errorf("%s: arm %s in group %q, want %q", tt.name, a.Arm, a.Group, tt.group)
			}
		}
	}
}

func TestRunEnvironmentOKC(t *testing.T) {
	// An okc profile has nowhere to carry environment records.
	env := judgeEnvironment(nil, 0)
	if env.State != telemetry.EnvironmentUnchecked || len(env.Reasons) != 1 || env.Reasons[0].Kind != telemetry.EnvUnread ||
		env.Reasons[0].Text != "input carries no environment records" {
		t.Errorf("environment of no records = %+v", env)
	}
}
