package main

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
)

func staticCorrectness(ctx context.Context, snap *cudalsp.Snapshot, p cudalsp.CorrectnessParams) (cudakorrect.Verdict, error) {
	doc := snap.Document(p.URI)
	candidate := cudakorrect.Candidate{Source: doc.Text, Entry: p.Entry}
	switch doc.Language {
	case cudalsp.LangPTX:
		candidate.PTX = doc.Text
	case cudalsp.LangTileIR:
		candidate.TileIR = doc.Text
	case cudalsp.LangSASS:
		candidate.SASS = doc.Text
	case cudalsp.LangCUDA:
	default:
		return cudakorrect.Verdict{}, fmt.Errorf("static correctness does not support %s documents", doc.Language)
	}
	runner := cudakorrect.Runner{
		Static: cudakorrect.StaticConfig{
			BlockShape: snap.Options.BlockDims,
			ExtraChecks: []cudakorrect.StaticCheck{func(_ context.Context, _ cudakorrect.Candidate) ([]cudakorrect.StaticFinding, error) {
				var out []cudakorrect.StaticFinding
				for _, d := range snap.Diagnostics(p.URI) {
					if d.Severity != cudalsp.SeverityError {
						continue
					}
					out = append(out, cudakorrect.StaticFinding{
						Checker: d.Source, Severity: cudakorrect.SeverityError,
						Code: d.Code, Message: d.Message, Proved: true,
					})
				}
				return out, nil
			}},
		},
	}
	if snap.Options.SharedLimit != nil {
		runner.Static.SharedLimit = *snap.Options.SharedLimit
	}
	v, err := runner.Evaluate(ctx, candidate)
	v.Unmeasured = append(v.Unmeasured, "numerical correctness", "device execution")
	return v, err
}
