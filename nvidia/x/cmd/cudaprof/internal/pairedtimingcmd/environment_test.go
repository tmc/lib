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
	env := judgeEnvironment(nil, nil, 0)
	if env.State != telemetry.EnvironmentUnchecked || len(env.Reasons) != 1 || env.Reasons[0].Kind != telemetry.EnvUnread ||
		env.Reasons[0].Text != "input carries no environment records" {
		t.Errorf("environment of no records = %+v", env)
	}
}

// twoSeriesInput returns a blocks-format input of the series decode-1 and
// decode-2, each carrying its environment, a JSON array, when it is not
// empty.
func twoSeriesInput(environment1, environment2 string) string {
	series := func(name, environment string) string {
		if environment != "" {
			environment = `, "environment": ` + environment
		}
		return fmt.Sprintf(`{"name": %q, "load": "decode", "weight": 1,
			"blocks": [[10, 5, 5, 10], [10, 5, 5, 10]]%s}`, name, environment)
	}
	return `{"series": [` + series("decode-1", environment1) + "," + series("decode-2", environment2) + `]}`
}

// TestRunEnvironmentSeriesCoverage checks that a series whose blocks carry
// no environment records keeps the input from reading clear, and that a
// void series still makes it void.
func TestRunEnvironmentSeriesCoverage(t *testing.T) {
	const foreign = `, "foreign_processes": [{"pid": 4242, "used_memory_bytes": 1048576}]`
	const none = ""
	clean := "[" + armJSON("a1", 2040, "") + "," + armJSON("b1", 2040, "") + "]"
	contended := "[" + armJSON("a1", 2040, "") + "," + armJSON("b1", 2040, foreign) + "]"
	const (
		noRecords = "  input carries no environment records\n"
		foreignB1 = "  arm b1: foreign process 4242 on the device\n"
		missing1  = "  series decode-1: no environment records\n"
		missing2  = "  series decode-2: no environment records\n"
	)
	score := regexp.MustCompile(`(?m)^score `)
	tests := []struct {
		name     string
		env1     string
		env2     string
		flags    []string // besides -require-environment
		block    string   // the environment block, without its empty line
		err      string   // the error without -require-environment; empty for none
		required string   // the error with it; empty for none
	}{
		{"all series covered", clean, clean, nil,
			"environment: clear\n", "", ""},
		{"no series covered", none, none, nil,
			"environment: unchecked\n" + noRecords, "", "environment unchecked"},
		{"first of two covered", clean, none, nil,
			"environment: unchecked\n" + missing2, "", "environment unchecked"},
		{"second of two covered", none, clean, nil,
			"environment: unchecked\n" + missing1, "", "environment unchecked"},
		{"covered but void", clean, contended, nil,
			"environment: void\n" + foreignB1, "environment void", "environment void"},
		{"uncovered and void in the other series", none, contended, nil,
			"environment: void\n" + foreignB1 + missing1, "environment void", "environment void"},
		{"void in the first series and uncovered", contended, none, nil,
			"environment: void\n" + foreignB1 + missing2, "environment void", "environment void"},
		// -allow-void waives a void state whatever else is unread, the
		// rule for every void input.
		{"uncovered and void, void allowed", none, contended, []string{"-allow-void"},
			"environment: void\n" + foreignB1 + missing1, "", ""},
		{"first of two covered, void allowed", clean, none, []string{"-allow-void"},
			"environment: unchecked\n" + missing2, "", "environment unchecked"},
	}
	for _, tt := range tests {
		for _, require := range []bool{false, true} {
			name, args, want := tt.name, tt.flags, tt.err
			if require {
				name, args, want = name+" required", append([]string{"-require-environment"}, args...), tt.required
			}
			t.Run(name, func(t *testing.T) {
				var stdout, stderr bytes.Buffer
				err := run(args, strings.NewReader(twoSeriesInput(tt.env1, tt.env2)), &stdout, &stderr)
				switch {
				case want == "" && err != nil:
					t.Fatalf("run: %v", err)
				case want != "" && (err == nil || !strings.Contains(err.Error(), want)):
					t.Fatalf("run = %v, want an error containing %q", err, want)
				}
				out := stdout.String()
				if !strings.HasPrefix(out, tt.block+"\n") {
					t.Errorf("stdout begins\n%q\nwant\n%q", out, tt.block+"\n")
				}
				if got := score.MatchString(out); got != (want == "") {
					t.Errorf("score line printed = %v, want %v:\n%s", got, want == "", out)
				}
			})
		}
	}
}

// TestRunEnvironmentSeriesCoverageJSON checks the recorded verdict of an
// input in which one of two series carries no environment records.
func TestRunEnvironmentSeriesCoverageJSON(t *testing.T) {
	clean := "[" + armJSON("a1", 2040, "") + "," + armJSON("b1", 2040, "") + "]"
	var stdout, stderr bytes.Buffer
	if err := run([]string{"-json"}, strings.NewReader(twoSeriesInput(clean, "")), &stdout, &stderr); err != nil {
		t.Fatal(err)
	}
	var rep struct {
		Environment *telemetry.Environment
	}
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatalf("%v\n%s", err, stdout.String())
	}
	env := rep.Environment
	if env == nil || env.State != telemetry.EnvironmentUnchecked || len(env.Reasons) != 1 ||
		env.Reasons[0].Kind != telemetry.EnvUnread || env.Reasons[0].Text != "series decode-2: no environment records" {
		t.Fatalf("environment = %+v, want unchecked with one unread reason naming decode-2", env)
	}
	if len(env.Arms) != 2 {
		t.Errorf("environment has %d arms, want the 2 of decode-1", len(env.Arms))
	}
}
