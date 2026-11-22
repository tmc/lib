package shapesweepcmd

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/ir/rank"
)

// bench is the one bench a sweep times: a launch on the captured inputs.
const bench = "launch"

// noWinner is the reason a report without a winner gives.
const noWinner = "no shape was faster than the default beyond the A/A floor"

// options are a sweep's settings. A zero field takes its default.
type options struct {
	Pairs        int     // A/B confirmation blocks per shape; default 16
	AA           int     // A/A blocks; default Pairs
	Alpha        float64 // sign-test level; default 0.05
	MinOf        int     // launches per timed sample; default 5
	ScreenBlocks int     // default 3
	ScreenMin    float64 // default 1
	MaxConfirm   int     // shapes to confirm; default every survivor
	Limit        int     // largest space swept; default 256
}

func (o options) withDefaults() options {
	if o.Pairs == 0 {
		o.Pairs = 16
	}
	if o.Alpha == 0 {
		o.Alpha = 0.05
	}
	if o.MinOf == 0 {
		o.MinOf = 5
	}
	if o.Limit == 0 {
		o.Limit = 256
	}
	return o
}

// digest returns the hex SHA-256 of every output buffer's bytes, in the
// order of names. It covers each buffer completely, and frames each with
// its name and length so bytes cannot move between buffers unseen.
func digest(names []string, outputs map[string][]byte) string {
	h := sha256.New()
	for _, name := range names {
		fmt.Fprintf(h, "%d:%s%d:", len(name), name, len(outputs[name]))
		h.Write(outputs[name])
	}
	return hex.EncodeToString(h.Sum(nil))
}

// errReference reports a default shape whose output is not the
// reference output.
var errReference = errors.New("default shape does not reproduce the reference output")

// refEval checks every build of the default configuration against the
// reference digest. Other configurations pass through unchanged: the
// loop compares each of them with the incumbent's output.
type refEval struct {
	eval rank.LoopEvaluator
	def  string // the default configuration's Key
	want string // digest of the reference outputs
}

func (e refEval) Build(ctx context.Context, c rank.Config, src rank.Sources) (*rank.Build, error) {
	b, err := e.eval.Build(ctx, c, src)
	if err != nil {
		return nil, err
	}
	if c.Key() == e.def && b.Output != e.want {
		err := fmt.Errorf("%w: got %s, want %s", errReference, b.Output, e.want)
		if b.Close != nil {
			err = errors.Join(err, b.Close())
		}
		return nil, err
	}
	return b, nil
}

// A report is the result of a sweep. Times are in nanoseconds; Delta and
// Floor are fractions of the default's time.
type report struct {
	Entry   string        `json:"entry"`
	Arch    string        `json:"arch"`
	Default string        `json:"default"`
	Winner  string        `json:"winner"`
	Reason  string        `json:"reason,omitempty"` // why there is no winner
	Shapes  []shapeReport `json:"shapes"`
}

// A shapeReport is what the sweep learned about one shape.
type shapeReport struct {
	Shape   string         `json:"shape"`
	Stage   rank.Stage     `json:"stage"`
	Error   string         `json:"error,omitempty"`
	Screen  float64        `json:"screen_speedup,omitempty"`
	Confirm *confirmReport `json:"confirm,omitempty"`

	err error
}

// A confirmReport is the verdict of [timing.Run] for one shape against
// the default.
type confirmReport struct {
	Outcome timing.Outcome `json:"outcome"`
	Reason  string         `json:"reason,omitempty"`
	Delta   float64        `json:"delta"`
	Floor   float64        `json:"aa_floor"`
	P       float64        `json:"sign_p"`
	MedianA float64        `json:"median_default_ns"`
	MedianB float64        `json:"median_shape_ns"`
	Wins    int            `json:"wins"`
	Losses  int            `json:"losses"`
}

// sweep judges every configuration of the spec's space against the
// default with eval and returns the report.
func sweep(ctx context.Context, s *spec, eval rank.LoopEvaluator, opt options) (*report, error) {
	opt = opt.withDefaults()
	if s.Arch == "" {
		return nil, errors.New("shapesweep: spec states no arch and no device supplied one")
	}
	space, base, def, err := s.space()
	if err != nil {
		return nil, fmt.Errorf("shapesweep: %w", err)
	}
	configs, err := space.Configs(opt.Limit)
	if err != nil {
		return nil, fmt.Errorf("shapesweep: %w", err)
	}
	maxConfirm := opt.MaxConfirm
	if maxConfirm <= 0 {
		maxConfirm = len(configs)
	}
	loop := &rank.Loop{
		Space:        space,
		Base:         base,
		Eval:         refEval{eval: eval, def: def.Key(), want: digest(s.outputNames(), s.refs)},
		Benches:      []string{bench},
		Arch:         s.Arch,
		ScreenBlocks: opt.ScreenBlocks,
		ScreenMin:    opt.ScreenMin,
		Confirm:      timing.Plan{Pairs: opt.Pairs, AA: opt.AA, Alpha: opt.Alpha},
		MaxConfirm:   maxConfirm,
	}
	rr, err := loop.Sweep(ctx, def, configs)
	if err != nil {
		return nil, fmt.Errorf("shapesweep: %w", err)
	}

	rep := &report{Entry: s.Entry, Arch: s.Arch, Default: def.Key()}
	for _, r := range rr.Results {
		sr := shapeReport{Shape: r.Config.Key(), Stage: r.Stage, err: r.Err}
		if r.Err != nil {
			sr.Error = r.Err.Error()
		}
		if r.Screen != nil {
			sr.Screen = r.Screen.Speedup
		}
		if v, ok := r.Confirm[bench]; ok {
			sr.Confirm = &confirmReport{
				Outcome: v.Outcome,
				Reason:  v.Reason,
				Delta:   v.Delta,
				Floor:   v.Floor,
				P:       v.P,
				MedianA: v.MedianA,
				MedianB: v.MedianB,
				Wins:    v.Wins,
				Losses:  v.Losses,
			}
		}
		rep.Shapes = append(rep.Shapes, sr)
	}
	if p := rr.Promoted(); p != nil {
		rep.Winner = p.Config.Key()
	} else {
		rep.Reason = noWinner
	}
	return rep, nil
}

// writeText prints r as a table.
func (r *report) writeText(w io.Writer) error {
	fmt.Fprintf(w, "kernel %s for %s, default shape %s\n", r.Entry, r.Arch, r.Default)
	fmt.Fprintln(w, "delta and aa_floor are percent of the default's time; medians are ns per launch")
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "shape\tstage\toutcome\tdelta_pct\taa_floor_pct\tsign_p\tdefault_ns\tshape_ns\tnote")
	for _, s := range r.Shapes {
		if c := s.Confirm; c != nil {
			fmt.Fprintf(tw, "%s\t%s\t%v\t%+.3f\t%.3f\t%.3g\t%.0f\t%.0f\t%s\n",
				s.Shape, s.Stage, c.Outcome, 100*c.Delta, 100*c.Floor, c.P, c.MedianA, c.MedianB, c.Reason)
			continue
		}
		note := strings.ReplaceAll(s.Error, "\n", "; ")
		if note == "" && s.Stage == rank.StageScreen {
			note = fmt.Sprintf("screen speedup %.4f", s.Screen)
		}
		fmt.Fprintf(tw, "%s\t%s\t-\t-\t-\t-\t-\t-\t%s\n", s.Shape, s.Stage, note)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	if r.Winner == "" {
		_, err := fmt.Fprintf(w, "no winner: %s\n", r.Reason)
		return err
	}
	_, err := fmt.Fprintf(w, "winner: %s\n", r.Winner)
	return err
}
