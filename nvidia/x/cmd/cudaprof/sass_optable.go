package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"

	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

const sassOptableUsage = "usage: cudaprof sass-optable [-json] [-kernel NAME] [-arch ARCH] [-claims file.json] <file.sass|file.cubin>"

type sassOptableRow struct {
	Opcode               string `json:"opcode"`
	Pipe                 string `json:"pipe"`
	ScoreboardType       string `json:"scoreboard_type"`
	TableMinWait         int    `json:"table_min_wait"`
	ObservedPtxasLatency int    `json:"observed_ptxas_latency"`
	HasObservedLatency   bool   `json:"has_observed_latency"`
	ObservedMinStall     int    `json:"observed_min_stall"`
	ObservedMaxStall     int    `json:"observed_max_stall"`
	ObservedBarriers     int    `json:"observed_barriers"`
	SiliconStatus        string `json:"silicon_status"`
	SiliconErr           string `json:"silicon_err,omitempty"`
	Mismatch             string `json:"mismatch,omitempty"`
}

type sassOptableJSON struct {
	Function string           `json:"function"`
	Arch     cudasass.Arch    `json:"arch"`
	Rows     []sassOptableRow `json:"rows"`
}

var defaultOpTableClaims = []cudasass.OpTableClaim{
	{Opcode: "FFMA", Pipe: "fma_pipe", ScoreboardType: "fixed", MinWaitNeeded: 5},
	{Opcode: "FADD", Pipe: "fma_pipe", ScoreboardType: "fixed", MinWaitNeeded: 5},
	{Opcode: "IMAD", Pipe: "fma_pipe", ScoreboardType: "fixed", MinWaitNeeded: 5},
	{Opcode: "LDG", Pipe: "lsu_pipe", ScoreboardType: "variable-barrier", MinWaitNeeded: 0},
	{Opcode: "STG", Pipe: "lsu_pipe", ScoreboardType: "variable-barrier", MinWaitNeeded: 0},
}

func runSASSOptableCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("sass-optable", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	sf := registerSASSFlags(fs)
	claimsPath := fs.String("claims", "", "JSON file of OpTableClaim entries to compare")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, sassOptableUsage)
			return err
		}
		return fmt.Errorf("cudaprof: sass-optable: %w", err)
	}
	if fs.NArg() != 1 {
		return errors.New(sassOptableUsage)
	}

	dis, err := loadSASSDisassembly(fs.Arg(0))
	if err != nil {
		return fmt.Errorf("cudaprof: sass-optable: %w", err)
	}
	fn, err := selectSASSFunction(dis, sf.kernel)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-optable: %w", err)
	}
	arch, err := resolveSASSArch(sf.arch, dis)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-optable: %w", err)
	}

	claims := defaultOpTableClaims
	if *claimsPath != "" {
		claims, err = loadOpTableClaims(*claimsPath)
		if err != nil {
			return fmt.Errorf("cudaprof: sass-optable: %w", err)
		}
	}

	rows, err := cudasass.CompareOpTables(fn, arch, claims)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-optable: %w", err)
	}

	if sf.json {
		jrows := make([]sassOptableRow, 0, len(rows))
		for _, r := range rows {
			jr := sassOptableRow{
				Opcode:               r.Opcode,
				Pipe:                 r.Pipe,
				ScoreboardType:       r.ScoreboardType,
				TableMinWait:         r.TableMinWait,
				ObservedPtxasLatency: r.ObservedPtxasLatency,
				HasObservedLatency:   r.HasObservedLatency,
				ObservedMinStall:     r.ObservedMinStall,
				ObservedMaxStall:     r.ObservedMaxStall,
				ObservedBarriers:     r.ObservedBarriers,
				SiliconStatus:        r.SiliconStatus,
				Mismatch:             r.Mismatch,
			}
			if r.SiliconErr != nil {
				jr.SiliconErr = r.SiliconErr.Error()
			}
			jrows = append(jrows, jr)
		}
		return writeSASSJSON(stdout, sassOptableJSON{
			Function: fn.Name,
			Arch:     arch,
			Rows:     jrows,
		})
	}

	if _, err := fmt.Fprintf(stdout, "Function: %s  Arch: %s  Rows: %d\n", fn.Name, arch, len(rows)); err != nil {
		return err
	}
	for _, r := range rows {
		if _, err := fmt.Fprintln(stdout, r.String()); err != nil {
			return err
		}
	}
	return nil
}

func loadOpTableClaims(path string) ([]cudasass.OpTableClaim, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read claims %s: %w", path, err)
	}
	var claims []cudasass.OpTableClaim
	if err := json.Unmarshal(data, &claims); err != nil {
		return nil, fmt.Errorf("parse claims %s: %w", path, err)
	}
	if len(claims) == 0 {
		return nil, fmt.Errorf("parse claims %s: empty claims list", path)
	}
	return claims, nil
}
