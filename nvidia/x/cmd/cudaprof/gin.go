package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/cudacollective"
	"github.com/tmc/lib/nvidia/x/cudair"
)

const ginUsage = "usage: cudaprof gin [-gin-type gdaki|proxy|none] [-ranks N] [-op alltoall|allreduce|reducescatter|allgather] [-bytes N] [-contexts N] [-rails N] [-degraded N] [-stalled N] [-json]"

// GINReport is the structured summary output of "cudaprof gin -json".
type GINReport struct {
	SelectedTransport cudacollective.TransportType `json:"SelectedTransport"`
	ActiveRails       []int                        `json:"ActiveRails"`
	DegradedRails     []int                        `json:"DegradedRails"`
	StepRails         []int                        `json:"StepRails"`
	EffectiveBwGBps   float64                      `json:"EffectiveBwGBps"`
	FallbackReason    string                       `json:"FallbackReason,omitempty"`
	RMASteps          int                          `json:"RMASteps"`
	Plan              *cudacollective.GINPlan      `json:"Plan,omitempty"`
}

func cmdGIN(ctx context.Context, stdout, stderr io.Writer, args []string) error {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return err
		}
	}

	fs := flag.NewFlagSet("gin", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	ginType := fs.String("gin-type", "gdaki", "NCCL GIN backend type (gdaki, proxy, or none)")
	ranks := fs.Int("ranks", 8, "number of collective ranks")
	opName := fs.String("op", "alltoall", "collective operation (allreduce, alltoall, reducescatter, allgather)")
	bytesFlag := fs.Int64("bytes", 1048576, "per-rank payload bytes")
	contexts := fs.Int("contexts", 2, "number of concurrent GIN contexts")
	rails := fs.Int("rails", 4, "total number of network rails")
	degraded := fs.Int("degraded", 0, "number of degraded network rails")
	stalled := fs.Int("stalled", 0, "number of stalled network rails")
	jsonOut := fs.Bool("json", false, "emit structured JSON report")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, ginUsage)
			return err
		}
		return fmt.Errorf("cudaprof: gin: %w", err)
	}
	if fs.NArg() != 0 {
		return errors.New(ginUsage)
	}
	switch strings.ToLower(*ginType) {
	case "gdaki", "proxy":
	case "none":
		err := errors.New("cudaprof: gin: GIN backend unsupported (GinTypeNone)")
		if stderr != nil {
			fmt.Fprintln(stderr, err)
		}
		return err
	default:
		return fmt.Errorf("cudaprof: gin: unsupported -gin-type %q (want gdaki, proxy, or none)", *ginType)
	}
	if *ranks < 1 {
		return fmt.Errorf("cudaprof: gin: -ranks %d must be positive", *ranks)
	}
	if *bytesFlag < 1 {
		return fmt.Errorf("cudaprof: gin: -bytes %d must be positive", *bytesFlag)
	}
	if *contexts < 1 {
		return fmt.Errorf("cudaprof: gin: -contexts %d must be positive", *contexts)
	}
	if *rails < 1 {
		return fmt.Errorf("cudaprof: gin: -rails %d must be positive", *rails)
	}
	if *stalled < 0 || *degraded < 0 || *stalled+*degraded > *rails {
		return fmt.Errorf("cudaprof: gin: invalid rail counts (rails=%d, degraded=%d, stalled=%d)", *rails, *degraded, *stalled)
	}

	op := cudacollective.OperationDescriptor{
		DataType: cudair.Uint8,
		Count:    int(*bytesFlag),
		Topology: cudacollective.TopologyRDMA,
	}
	switch strings.ToLower(*opName) {
	case "allreduce":
		op.Kind = cudacollective.KindAllReduce
		op.Reduction = cudacollective.ReductionSum
	case "reducescatter":
		op.Kind = cudacollective.KindReduceScatter
		op.Reduction = cudacollective.ReductionSum
	case "allgather", "alltoall":
		op.Kind = cudacollective.KindAllGather
	default:
		return fmt.Errorf("cudaprof: gin: unsupported -op %q (want allreduce, alltoall, reducescatter, or allgather)", *opName)
	}

	rankList := make([]cudacollective.Rank, *ranks)
	for i := range *ranks {
		rankList[i] = cudacollective.Rank{
			ID:       i,
			HostID:   fmt.Sprintf("node-%d", i),
			DeviceID: 0,
		}
	}
	m, err := cudacollective.NewMembership(rankList)
	if err != nil {
		return fmt.Errorf("cudaprof: gin: %w", err)
	}

	railHealth := make([]cudacollective.GINRailHealth, *rails)
	for i := range *rails {
		rh := cudacollective.GINRailHealth{RailIndex: i}
		switch {
		case i < *stalled:
			rh.Stalled = true
		case i < *stalled+*degraded:
			rh.Degraded = true
		default:
			rh.ObservedBwGBps = 50.0
		}
		railHealth[i] = rh
	}

	adaptive, err := cudacollective.PlanAdaptiveGINCollective(
		m, op, *contexts, railHealth, cudacollective.TransportTypeNVLSHM,
	)
	if err != nil {
		return fmt.Errorf("cudaprof: gin: %w", err)
	}

	rmaSteps := len(adaptive.StepRails)
	if adaptive.Plan != nil && len(adaptive.Plan.StepsByRank) > 0 {
		rmaSteps = len(adaptive.Plan.StepsByRank[0])
	}

	rep := GINReport{
		SelectedTransport: adaptive.SelectedTransport,
		ActiveRails:       adaptive.ActiveRails,
		DegradedRails:     adaptive.DegradedRails,
		StepRails:         adaptive.StepRails,
		EffectiveBwGBps:   adaptive.EffectiveBwGBps,
		FallbackReason:    adaptive.FallbackReason,
		RMASteps:          rmaSteps,
		Plan:              adaptive.Plan,
	}

	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rep); err != nil {
			return fmt.Errorf("cudaprof: gin: encode report: %w", err)
		}
		return nil
	}

	return writeGINTextReport(stdout, rep)
}

func writeGINTextReport(w io.Writer, rep GINReport) error {
	fallback := rep.FallbackReason
	if fallback == "" {
		fallback = "none"
	}
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "FIELD\tVALUE")
	fmt.Fprintf(tw, "SelectedTransport\t%s\n", rep.SelectedTransport)
	fmt.Fprintf(tw, "ActiveRails\t%v\n", rep.ActiveRails)
	fmt.Fprintf(tw, "DegradedRails\t%v\n", rep.DegradedRails)
	fmt.Fprintf(tw, "EffectiveBwGBps\t%.1f\n", rep.EffectiveBwGBps)
	fmt.Fprintf(tw, "FallbackReason\t%s\n", fallback)
	fmt.Fprintf(tw, "RMASteps\t%d\n", rep.RMASteps)
	return tw.Flush()
}
