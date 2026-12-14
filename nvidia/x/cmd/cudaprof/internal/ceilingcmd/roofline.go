// Copyright 2026 The Authors. All rights reserved.

package ceilingcmd

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

// RooflineInput is the JSON input file accepted by `cudaprof roofline`.
type RooflineInput struct {
	Title      string                          `json:"title,omitempty"`
	WallMs     float64                         `json:"wall_ms"`
	Phases     []obsmodel.PhaseSpec            `json:"phases"`
	RefArms    []RefArmInput                   `json:"ref_arms,omitempty"`
	PhaseHints map[string][]obsmodel.PhaseHint `json:"phase_hints,omitempty"`
}

// RefArmInput is an optional comparison arm (e.g. PyTorch) plotted alongside
// the primary arm on the rendered SVG/HTML roofline.
type RefArmInput struct {
	Name   string               `json:"name"`
	Color  string               `json:"color,omitempty"`
	Phases []obsmodel.PhaseSpec `json:"phases"`
}

// RunRoofline executes `cudaprof roofline`.
func RunRoofline(args []string) int {
	log.SetFlags(0)
	log.SetPrefix("cudaprof roofline: ")
	fs := flag.NewFlagSet("roofline", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	ceilPath := fs.String("ceiling", "", "path to DeviceCeilingRecord JSON (from `cudaprof ceiling`)")
	device := fs.String("device", "", "device name in obsmodel table when -ceiling is omitted")
	prec := fs.String("precision", string(obsmodel.BF16Tensor), "precision for rendered roofline curve (bf16_tensor, fp32, ...)")
	svgOut := fs.String("svg", "", "optional path to write rendered SVG roofline")
	htmlOut := fs.String("html", "", "optional path to write standalone HTML roofline + SOL report")
	asJSON := fs.Bool("json", false, "emit StepSOLReport as JSON on stdout")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "Usage: cudaprof roofline [-ceiling file.json] [-device NAME] [-precision P] [-svg out.svg] [-html out.html] [-json] phases.json")
		return 2
	}
	if err := runRoofline(fs.Arg(0), *ceilPath, *device, obsmodel.Precision(*prec), *svgOut, *htmlOut, *asJSON, os.Stdout); err != nil {
		log.Print(err)
		return 1
	}
	return 0
}

func runRoofline(inputPath, ceilPath, device string, prec obsmodel.Precision, svgOut, htmlOut string, asJSON bool, stdout io.Writer) error {
	var c obsmodel.Ceiling
	var err error
	if ceilPath != "" {
		raw, err := os.ReadFile(ceilPath)
		if err != nil {
			return err
		}
		rec, err := obsmodel.DecodeDeviceCeilingRecord(raw)
		if err != nil {
			return err
		}
		c, err = rec.ToCeiling()
		if err != nil {
			return err
		}
	} else {
		if device == "" {
			return fmt.Errorf("specify -device or -ceiling")
		}
		c, err = obsmodel.LookupDeviceCeiling(device, obsmodel.DeviceResident)
		if err != nil {
			return err
		}
	}
	m := obsmodel.NewModelWithCeiling(c)

	inRaw, err := os.ReadFile(inputPath)
	if err != nil {
		return err
	}
	var inp RooflineInput
	if err := json.Unmarshal(inRaw, &inp); err != nil {
		return fmt.Errorf("parse %s: %w", inputPath, err)
	}

	rep, err := obsmodel.EvaluateStep(m, inp.WallMs, inp.Phases)
	if err != nil {
		return err
	}

	arms := []obsmodel.ArmSeries{
		{Name: "Go", Color: "#2563eb", Phases: rep.Phases},
	}
	for _, ra := range inp.RefArms {
		evaluated := make([]obsmodel.PhaseSOL, 0, len(ra.Phases))
		for _, sp := range ra.Phases {
			ps, err := obsmodel.EvaluatePhase(m, sp)
			if err != nil {
				return fmt.Errorf("ref arm %q: %w", ra.Name, err)
			}
			evaluated = append(evaluated, ps)
		}
		arms = append(arms, obsmodel.ArmSeries{Name: ra.Name, Color: ra.Color, Phases: evaluated})
	}

	if svgOut != "" {
		if err := os.MkdirAll(filepath.Dir(svgOut), 0o755); err != nil {
			return err
		}
		f, err := os.Create(svgOut)
		if err != nil {
			return err
		}
		err = obsmodel.RenderStepRooflineSVG(f, inp.Title, m, prec, arms)
		if cerr := f.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			return err
		}
	}
	if htmlOut != "" {
		if err := os.MkdirAll(filepath.Dir(htmlOut), 0o755); err != nil {
			return err
		}
		f, err := os.Create(htmlOut)
		if err != nil {
			return err
		}
		err = obsmodel.RenderStepRooflineHTMLWithHints(f, inp.Title, m, prec, rep, arms, inp.PhaseHints)
		if cerr := f.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			return err
		}
	}

	if asJSON {
		b, err := json.MarshalIndent(rep, "", "  ")
		if err != nil {
			return err
		}
		_, err = stdout.Write(append(b, '\n'))
		return err
	}

	bwGBps := m.Ceiling.PeakMemoryGBps
	tw := tabwriter.NewWriter(stdout, 0, 4, 2, ' ', 0)
	fmt.Fprintf(tw, "PHASE\tMIN_GB\tALG_GB\tINFL\tSOL_MS\tMEAS_MS\tMEAS/SOL\tGAP_SOL_MS\tACH_TF/S\tACH_GB/S\t%%DRAM_BW\tLIMITER\tRECOV_MS\n")
	for _, ph := range rep.Ranked {
		lim := string(ph.Limiter)
		if ph.AboveCeiling {
			lim = "ABOVE_CEILING"
		}
		pctDRAM := 0.0
		if bwGBps > 0 {
			pctDRAM = 100.0 * ph.AchievedAlgGBps / bwGBps
		}
		fmt.Fprintf(tw, "%s\t%.2f\t%.2f\t%.1fx\t%.2f\t%.2f\t%.2fx\t%.2f\t%.2f\t%.1f\t%.1f%%\t%s\t%.2f\n",
			ph.Name, ph.MinBytes/1e9, ph.AlgBytes/1e9, ph.TrafficInflation,
			ph.SOLMs, ph.MeasuredMs, ph.MeasuredOverSOL, ph.MeasuredMs-ph.SOLMs,
			ph.AchievedTFLOPS, ph.AchievedAlgGBps, pctDRAM, lim, ph.RecoverableMs)
	}
	fmt.Fprintf(tw, "RESIDUAL(wall-sum)\t-\t-\t-\t-\t%.2f\t-\t-\t-\t-\t-\t-\t-\n", rep.ResidualMs)
	fmt.Fprintf(tw, "TOTAL_STEP\t-\t-\t-\t%.2f\t%.2f\t%.2fx\t%.2f\t-\t-\t-\t-\t-\n", rep.StepSOLMs, rep.WallMs, rep.StepMeasuredOverSOL, rep.WallMs-rep.StepSOLMs)
	return tw.Flush()
}
