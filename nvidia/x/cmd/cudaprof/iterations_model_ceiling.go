package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/modelceiling"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/iteration"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// A modelCeilingSection is what iterations adds for -model-ceiling: the
// weight bytes the model reads per decode step, for the step and for each
// op, against the device time the capture measured and the streaming-read
// rate of the report's bandwidth record.
//
// Its rates are not the achieved_gbps and pct_mem_ceiling of delta and
// kernels, which divide bytes counted by Nsight Compute against a nominal
// ceiling.
type modelCeilingSection struct {
	Model   string                 `json:"model"`
	Batch   int                    `json:"batch"`
	Context int                    `json:"context"`
	Record  diag.BandwidthRecord   `json:"record"`
	Step    modelceiling.OpRate    `json:"step"`
	Ops     []modelceiling.OpRate  `json:"ops"`
	Missing []modelceiling.OpBytes `json:"missing,omitempty"`
}

// readModelCeiling reads the cudaprof modelceiling -json report at path
// and sets its row for batch and context against r.
func readModelCeiling(path string, batch, context int, r *iteration.Report) (*modelCeilingSection, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	rep, err := modelceiling.DecodeReport(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return modelCeilingFor(rep, batch, context, r)
}

// modelCeilingFor sets rep's row for batch and context against the steady
// iterations of r, each of which must be one decode step of batch
// sequences. A negative context means the report's only context.
//
// An op's device time is its exclusive time, which charges each busy
// instant to one launch, so the ops partition the busy time and no time
// is counted for two of them.
func modelCeilingFor(rep *modelceiling.Report, batch, context int, r *iteration.Report) (*modelCeilingSection, error) {
	n := float64(r.Steady.Iterations)
	if r.Steady.Iterations <= 0 || r.Steady.WindowNanos <= 0 {
		return nil, errors.New("the capture has no steady iterations")
	}
	if context < 0 {
		var contexts []int
		for _, row := range rep.Rows {
			if !slices.Contains(contexts, row.Context) {
				contexts = append(contexts, row.Context)
			}
		}
		if len(contexts) != 1 {
			return nil, fmt.Errorf("report has %d contexts, so -context is needed; it has %s", len(contexts), reportRows(rep))
		}
		context = contexts[0]
	}
	row, ok := rep.Row(batch, context)
	if !ok {
		return nil, fmt.Errorf("report has no row for batch %d, context %d; it has %s", batch, context, reportRows(rep))
	}
	nanos := make(map[string]float64)
	for _, g := range r.Groups {
		nanos[g.Group] = float64(g.Exclusive) / n
	}
	rates, missing, err := rep.Rates(row, nanos)
	if err != nil {
		return nil, err
	}
	step, err := rep.Rate("step", row.StepBytes, float64(r.Steady.WindowNanos)/n)
	if err != nil {
		return nil, err
	}
	return &modelCeilingSection{
		Model:   rep.Model,
		Batch:   batch,
		Context: context,
		Record:  rep.Record,
		Step:    step,
		Ops:     rates,
		Missing: missing,
	}, nil
}

// reportRows lists the batch sizes and contexts rep has rows for.
func reportRows(rep *modelceiling.Report) string {
	var rows []string
	for _, row := range rep.Rows {
		s := fmt.Sprintf("batch %d context %d", row.Batch, row.Context)
		if !slices.Contains(rows, s) {
			rows = append(rows, s)
		}
	}
	if len(rows) == 0 {
		return "no rows"
	}
	return strings.Join(rows, ", ")
}

// header returns the ops table's header for the cells that cells returns.
// Like cells and noCells, it returns nothing for a nil section.
func (m *modelCeilingSection) header() string {
	if m == nil {
		return ""
	}
	return "model MB\tmodel GB/s\tof read ceiling\t"
}

// noCells returns the cells of a row that has no bytes in the model.
func (m *modelCeilingSection) noCells() string {
	if m == nil {
		return ""
	}
	return "-\t-\t-\t"
}

// cells returns the ops table cells for op: the model's bytes per step,
// the rate at which the op read them and that rate as a share of the read
// ceiling.
func (m *modelCeilingSection) cells(op string) string {
	if m == nil {
		return ""
	}
	i := slices.IndexFunc(m.Ops, func(r modelceiling.OpRate) bool { return r.Op == op })
	if i < 0 {
		return m.noCells()
	}
	r := m.Ops[i]
	return fmt.Sprintf("%.3f\t%.1f\t%.1f%%\t", float64(r.Bytes)/1e6, r.GBps, r.Percent)
}

// write writes the lines that follow the ops table.
func (m *modelCeilingSection) write(w io.Writer) {
	rec := m.Record
	fmt.Fprintf(w, "read ceiling %.1f GB/s (%s, %s %s, record of %s %s %s); batch %d, context %d; model %s\n",
		rec.GBps, rec.Residency, rec.Device, rec.Architecture, rec.Host, rec.Date.Format("2006-01-02"), rec.Commit,
		m.Batch, m.Context, m.Model)
	fmt.Fprintf(w, "step: %.3f MB per iteration over window %.3f ms = %.1f GB/s, %.1f%% of read ceiling\n",
		float64(m.Step.Bytes)/1e6, m.Step.Nanos/1e6, m.Step.GBps, m.Step.Percent)
	for _, o := range m.Missing {
		fmt.Fprintf(w, "note: op %s reads %.3f MB per step in the model and has no device time in the capture\n", o.Op, float64(o.Bytes)/1e6)
	}
	for _, r := range m.Ops {
		if r.Percent > 100 {
			fmt.Fprintf(w, "note: op %s is at %.1f%% of the read ceiling: byte count or record is wrong for this op\n", r.Op, r.Percent)
		}
	}
}
