package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
)

const sassDeterminismUsage = "usage: cudaprof sass-determinism [-json] [-kernel NAME] [-arch ARCH] [-active-from FILE] [-callgraph FILE] [-entry ROOT] [-active-only] <file.sass|file.cubin>"

type sassDeterminismReport struct {
	cudasass.DeterminismReport
	Reachability *cudacallgraph.KernelContext `json:"reachability,omitempty"`
}

type sassDeterminismJSON struct {
	Arch         cudasass.Arch               `json:"arch"`
	ReachSummary *cudacallgraph.ReachSummary `json:"reach_summary,omitempty"`
	Reports      []sassDeterminismReport     `json:"reports"`
}

func runSASSDeterminismCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("sass-determinism", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	sf := registerSASSFlags(fs)
	var reachOpts cudacallgraph.ReachOptions
	cudacallgraph.RegisterReachFlags(fs, &reachOpts)
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, sassDeterminismUsage)
			return err
		}
		return fmt.Errorf("cudaprof: sass-determinism: %w", err)
	}
	if fs.NArg() != 1 {
		return errors.New(sassDeterminismUsage)
	}
	reach, err := cudacallgraph.LoadReachIndex(reachOpts)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-determinism: %w", err)
	}

	inputPath := fs.Arg(0)
	dis, err := loadSASSDisassembly(inputPath)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-determinism: %w", err)
	}
	fns, err := selectSASSFunctions(dis, sf.kernel)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-determinism: %w", err)
	}
	arch, err := resolveSASSArch(sf.arch, dis)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-determinism: %w", err)
	}

	cubinSHA := sassInputCubinSHA256(inputPath)
	var summary *cudacallgraph.ReachSummary
	if reach != nil {
		allNames := make([]string, len(dis.Functions))
		for i, fn := range dis.Functions {
			allNames[i] = fn.Name
		}
		reach.ObserveModule(cubinSHA, allNames)
		summary = &cudacallgraph.ReachSummary{}
	}

	reports := make([]sassDeterminismReport, 0, len(fns))
	for _, fn := range fns {
		rep := cudasass.AuditDeterminism(fn)
		if rep.Findings == nil {
			rep.Findings = []cudasass.DeterminismFinding{}
		}
		var reachPtr *cudacallgraph.KernelContext
		if reach != nil {
			kc := reach.Lookup(cubinSHA, fn.Name)
			reachPtr = &kc
			switch kc.Status {
			case cudacallgraph.ReachActive:
				summary.ActiveKernels++
				summary.ActiveFindings += len(rep.Findings)
			case cudacallgraph.ReachLinkedOnly:
				summary.LinkedOnlyKernels++
				summary.LinkedOnlyFindings += len(rep.Findings)
			case cudacallgraph.ReachUnknown:
				summary.UnknownKernels++
				summary.UnknownFindings += len(rep.Findings)
			}
			if reachOpts.ActiveOnly && kc.Status == cudacallgraph.ReachLinkedOnly {
				continue
			}
		}
		reports = append(reports, sassDeterminismReport{
			DeterminismReport: rep,
			Reachability:      reachPtr,
		})
	}

	if sf.json {
		return writeSASSJSON(stdout, sassDeterminismJSON{
			Arch:         arch,
			ReachSummary: summary,
			Reports:      reports,
		})
	}

	if summary != nil {
		if _, err := fmt.Fprintf(stdout, "Reachability: Active: %d, Linked-only: %d (kernels: %d ACTIVE, %d LINKED-ONLY)\n",
			summary.ActiveFindings, summary.LinkedOnlyFindings, summary.ActiveKernels, summary.LinkedOnlyKernels); err != nil {
			return err
		}
	}
	for _, rep := range reports {
		if rep.Reachability != nil {
			if _, err := fmt.Fprintf(stdout, "Function: %s  Arch: %s  Reachability: %s  Pass: %v  Findings: %d\n",
				rep.Function, arch, strings.ToUpper(string(rep.Reachability.Status)), rep.Pass, len(rep.Findings)); err != nil {
				return err
			}
		} else {
			if _, err := fmt.Fprintf(stdout, "Function: %s  Arch: %s  Pass: %v  Findings: %d\n",
				rep.Function, arch, rep.Pass, len(rep.Findings)); err != nil {
				return err
			}
		}
		if len(rep.Findings) == 0 {
			if _, err := fmt.Fprintln(stdout, "no determinism hazards found"); err != nil {
				return err
			}
			continue
		}
		for _, f := range rep.Findings {
			if _, err := fmt.Fprintln(stdout, f.String()); err != nil {
				return err
			}
		}
	}
	return nil
}

func sassInputCubinSHA256(path string) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	lower := strings.ToLower(path)
	if strings.HasSuffix(lower, ".cubin.hex") {
		raw, err := hex.DecodeString(strings.Join(strings.Fields(string(data)), ""))
		if err != nil {
			return ""
		}
		sum := sha256.Sum256(raw)
		return hex.EncodeToString(sum[:])
	}
	if strings.HasSuffix(lower, ".cubin") || bytes.HasPrefix(data, []byte("\x7fELF")) {
		sum := sha256.Sum256(data)
		return hex.EncodeToString(sum[:])
	}
	return ""
}
