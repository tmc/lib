package servebenchcmd

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

// An armObserver watches the measured device around one load point.
// *telemetry.ArmObserver implements it.
type armObserver interface {
	Now() int64
	Start(arm string) error
	Finish(start, end int64) telemetry.ArmCheck
	Close() error
}

// realHost reports whether smiPath names the host's own nvidia-smi
// rather than a test fixture. A fixture path must never reach NVML.
var realHost = func(smiPath string) bool { return smiPath == "nvidia-smi" }

// openArmObserver opens the device observer for a real host.
var openArmObserver = func(index uint32, cfg telemetry.MonitorConfig, owned func(pid uint32) bool) (armObserver, error) {
	o, err := telemetry.OpenArmObserver(index, cfg, owned)
	if err != nil {
		return nil, err
	}
	return o, nil
}

// noEnginePID is the unread entry of a load point measured without
// -engine-pid.
const noEnginePID = "no -engine-pid: engine process cannot be told from a foreign one"

// uncheckedEnvironment is the environment of a run whose observer was not
// opened.
func uncheckedEnvironment(reason string) *telemetry.Environment {
	env := telemetry.JudgeArms(nil, 0) // unchecked: no arms
	env.Reasons = []telemetry.EnvironmentReason{{Kind: telemetry.EnvUnread, Text: "observer not opened: " + reason}}
	return &env
}

// An environmentVerdict is compare's reading of both sides' run
// environments together.
type environmentVerdict struct {
	contended []string // records with a foreign process, in order of appearance
	drift     []string // texts of the clock reasons
	unread    []string // texts of the unread reasons
}

// judgeEnvironments judges the arms of every record of both sides together.
// An arm keeps its group, so a concurrency level of one side is compared
// with the same level of the other and with nothing else.
func judgeEnvironments(sides ...*side) environmentVerdict {
	var v environmentVerdict
	var arms []telemetry.ArmCheck
	owner := map[string]string{} // arm name to record name
	for _, s := range sides {
		for i, r := range s.recs {
			name := s.names[i]
			env := r.RunEnvironment
			switch {
			case env == nil:
				v.unread = append(v.unread, name+": no run_environment")
			case len(env.Arms) == 0:
				// The run was not observed. Its arms are missing, not
				// clean, and must not leave the other side's arms to be
				// judged clear alone.
				v.unread = append(v.unread, fmt.Sprintf("%s: run_environment has no arms (%s)", name, reasonTexts(env.Reasons)))
			default:
				for _, a := range env.Arms {
					a.Arm = name + ": " + a.Arm
					owner[a.Arm] = name
					arms = append(arms, a)
				}
			}
		}
	}
	if len(arms) == 0 {
		return v
	}
	for _, r := range telemetry.JudgeArms(arms, 0).Reasons {
		switch r.Kind {
		case telemetry.EnvForeignProcess:
			if name := owner[r.Arm]; !slices.Contains(v.contended, name) {
				v.contended = append(v.contended, name)
			}
		case telemetry.EnvClockReason, telemetry.EnvClockSpread:
			v.drift = append(v.drift, r.Text)
		default:
			v.unread = append(v.unread, r.Text)
		}
	}
	return v
}

func reasonTexts(reasons []telemetry.EnvironmentReason) string {
	texts := make([]string, len(reasons))
	for i, r := range reasons {
		texts[i] = r.Text
	}
	return strings.Join(texts, "; ")
}

// isContended reports whether err is a *telemetry.ContendedError.
func isContended(err error) bool {
	var c *telemetry.ContendedError
	return errors.As(err, &c)
}
