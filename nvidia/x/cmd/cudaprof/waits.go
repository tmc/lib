package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

const waitsUsage = `usage: cudaprof waits [-json] [-library REGEXP] [-active-from FILE] [-callgraph FILE] [-entry ROOT] [-active-only] path...

Waits lists the device-side wait loops in each module and classifies each
as bounded (by a %globaltimer deadline), bounded without a cause code,
counted (bounded by an iteration count), unbounded or unclassified, with
BAR and DEPBAR listed as local. A path is a capture (every module it
retained), a .cubin, which nvdisasm disassembles, or an nvdisasm listing.

Functions whose names match -library are library code: their waits are
listed as unbounded by us and not gated. Waits exits with status 1 if any
other function has an unbounded or unclassified wait, or if a module's code
could not be read.`

// A waitModule is the census of one module.
type waitModule struct {
	Name         string                      `json:"name"`
	SHA256       string                      `json:"sha256,omitempty"`
	Functions    int                         `json:"functions"`
	Loops        int                         `json:"loops"`
	Unread       string                      `json:"unread,omitempty"` // why the code could not be read
	ReachSummary *cudacallgraph.ReachSummary `json:"reach_summary,omitempty"`
	Waits        []waitRecord                `json:"waits"`
	Counts       map[string]int              `json:"counts"`         // our waits by class
	Library      map[string]int              `json:"library_counts"` // library waits by class
	disasm       *sass.Disassembly
	cubinSHA     string
}

type waitRecord struct {
	Function     string                       `json:"function"`
	Address      uint64                       `json:"address"`
	Class        string                       `json:"class"`
	Library      bool                         `json:"library,omitempty"`
	Reachability *cudacallgraph.KernelContext `json:"reachability,omitempty"`
	Reason       string                       `json:"reason"`
	Loads        []uint64                     `json:"loads,omitempty"`
	Timers       []uint64                     `json:"timers,omitempty"`
	Causes       []uint64                     `json:"causes,omitempty"`
}

func runWaitsCommand(args []string, w io.Writer) error {
	fs := flag.NewFlagSet("waits", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	jsonOut := fs.Bool("json", false, "write JSON")
	library := fs.String("library", defaultLibrary, "regular expression matching library function names")
	var reachOpts cudacallgraph.ReachOptions
	cudacallgraph.RegisterReachFlags(fs, &reachOpts)
	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("%w\n%s", err, waitsUsage)
	}
	if fs.NArg() == 0 {
		return errors.New(waitsUsage)
	}
	lib, err := regexp.Compile(*library)
	if err != nil {
		return fmt.Errorf("-library: %w", err)
	}
	reach, err := cudacallgraph.LoadReachIndex(reachOpts)
	if err != nil {
		return err
	}
	var mods []*waitModule
	for _, path := range fs.Args() {
		m, err := readWaitModules(path, false)
		if err != nil {
			return err
		}
		mods = append(mods, m...)
	}
	for _, m := range mods {
		censusWaitsReach(m, lib, reach, reachOpts.ActiveOnly)
	}
	if *jsonOut {
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		if err := enc.Encode(mods); err != nil {
			return err
		}
	} else {
		printWaits(w, mods)
	}
	return gateWaits(mods)
}

// readWaitModules reads the modules at path: a capture's retained modules,
// a CUBIN or an nvdisasm listing. If encodings is set, a capture's CUBIN is
// preferred to its listing, which may not have instruction encodings; a
// CUBIN is always read with them.
func readWaitModules(path string, encodings bool) ([]*waitModule, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	switch ext := strings.ToLower(filepath.Ext(path)); {
	case !fi.IsDir() && ext == ".cubin":
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		return []*waitModule{cubinWaitModule(path, data, nil)}, nil
	case !fi.IsDir() && (ext == ".sass" || ext == ".txt"):
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		return []*waitModule{cubinWaitModule(path, nil, data)}, nil
	}
	cap, err := readCapturePathLimits(path, cudaprof.Limits{})
	if err != nil {
		return nil, fmt.Errorf("read capture %s: %w", path, err)
	}
	roles := cap.Modules
	if len(roles) == 0 {
		roles = append(roles, cudaprof.Module{ID: "code", Code: cap.Code})
	}
	var mods []*waitModule
	for _, mod := range roles {
		name := mod.ID
		if mod.Name != "" {
			name += " " + mod.Name
		}
		name = path + ":" + name
		cubin, listing := cap.Files[mod.Code.CUBIN], cap.Files[mod.Code.SASS]
		if len(cubin) == 0 && len(listing) == 0 {
			mods = append(mods, &waitModule{Name: name, Unread: "code not captured"})
			continue
		}
		if encodings && len(cubin) > 0 {
			listing = nil
		}
		mods = append(mods, cubinWaitModule(name, cubin, listing))
	}
	return mods, nil
}

// cubinWaitModule disassembles a module from its listing if it has one,
// and otherwise from its CUBIN. The hash is of the CUBIN when there is
// one, since that is what the driver loaded.
func cubinWaitModule(name string, cubin, listing []byte) *waitModule {
	m := &waitModule{Name: name}
	sum := sha256.Sum256(cubin)
	if len(cubin) == 0 {
		sum = sha256.Sum256(listing)
	}
	m.SHA256 = hex.EncodeToString(sum[:])
	if len(cubin) > 0 {
		m.cubinSHA = m.SHA256
	}
	var err error
	if len(listing) > 0 {
		m.disasm, err = sass.ParseString(string(listing))
	} else {
		m.disasm, err = decodeOrDisassembleCUBIN(cubin)
	}
	if err != nil {
		m.Unread = err.Error()
	}
	return m
}

func censusWaits(m *waitModule, lib *regexp.Regexp) {
	censusWaitsReach(m, lib, nil, false)
}

func censusWaitsReach(m *waitModule, lib *regexp.Regexp, reach *cudacallgraph.ReachIndex, activeOnly bool) {
	m.Counts, m.Library = make(map[string]int), make(map[string]int)
	if m.disasm == nil {
		return
	}
	if reach != nil {
		allNames := make([]string, len(m.disasm.Functions))
		for i, fn := range m.disasm.Functions {
			allNames[i] = fn.Name
		}
		reach.ObserveModule(m.cubinSHA, allNames)
		m.ReachSummary = &cudacallgraph.ReachSummary{}
	}
	for _, fn := range m.disasm.Functions {
		isLib := lib.MatchString(fn.Name)
		var waits []sass.Wait
		var fnLoops int
		g, err := sass.NewCFG(fn)
		if err != nil {
			waits = []sass.Wait{{Function: fn.Name, Class: sass.WaitUnclassified, Reason: err.Error()}}
		} else {
			fnLoops = len(g.Loops())
			waits = g.Waits()
		}

		var reachPtr *cudacallgraph.KernelContext
		if reach != nil {
			kc := reach.Lookup(m.cubinSHA, fn.Name)
			reachPtr = &kc
			gatedFindings := 0
			if !isLib {
				for _, wt := range waits {
					if wt.Class == sass.WaitUnbounded || wt.Class == sass.WaitUnclassified {
						gatedFindings++
					}
				}
			}
			switch kc.Status {
			case cudacallgraph.ReachActive:
				m.ReachSummary.ActiveKernels++
				m.ReachSummary.ActiveFindings += gatedFindings
			case cudacallgraph.ReachLinkedOnly:
				m.ReachSummary.LinkedOnlyKernels++
				m.ReachSummary.LinkedOnlyFindings += gatedFindings
			case cudacallgraph.ReachUnknown:
				m.ReachSummary.UnknownKernels++
				m.ReachSummary.UnknownFindings += gatedFindings
			}
			if activeOnly && kc.Status == cudacallgraph.ReachLinkedOnly {
				continue
			}
		}

		m.Functions++
		m.Loops += fnLoops
		for _, wt := range waits {
			class := wt.Class.String()
			if isLib {
				m.Library[class]++
			} else {
				m.Counts[class]++
			}
			m.Waits = append(m.Waits, waitRecord{
				Function: wt.Function, Address: wt.Address, Class: class, Library: isLib,
				Reachability: reachPtr, Reason: wt.Reason,
				Loads: wt.Loads, Timers: wt.Timers, Causes: wt.Causes,
			})
		}
	}
}

var waitClasses = []sass.WaitClass{sass.WaitBounded, sass.WaitBoundedNoCause, sass.WaitCounted, sass.WaitUnbounded, sass.WaitUnclassified, sass.WaitLocal}

func printWaits(w io.Writer, mods []*waitModule) {
	hasReach := false
	var activeKernels, linkedKernels, activeFindings, linkedFindings int
	for _, m := range mods {
		if rs := m.ReachSummary; rs != nil {
			hasReach = true
			activeKernels += rs.ActiveKernels
			linkedKernels += rs.LinkedOnlyKernels
			activeFindings += rs.ActiveFindings
			linkedFindings += rs.LinkedOnlyFindings
		}
	}
	if hasReach {
		fmt.Fprintf(w, "Reachability: Active: %d, Linked-only: %d (kernels: %d ACTIVE, %d LINKED-ONLY)\n",
			activeFindings, linkedFindings, activeKernels, linkedKernels)
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprint(tw, "MODULE\tSHA256\tFUNCS\tLOOPS")
	for _, c := range waitClasses {
		fmt.Fprintf(tw, "\t%s", strings.ToUpper(c.String()))
	}
	fmt.Fprintln(tw, "\tLIBRARY")
	for _, m := range mods {
		sha := m.SHA256
		if len(sha) > 12 {
			sha = sha[:12]
		}
		fmt.Fprintf(tw, "%s\t%s\t%d\t%d", m.Name, sha, m.Functions, m.Loops)
		for _, c := range waitClasses {
			fmt.Fprintf(tw, "\t%d", m.Counts[c.String()])
		}
		lib := 0
		for _, n := range m.Library {
			lib += n
		}
		fmt.Fprintf(tw, "\t%d", lib)
		if m.Unread != "" {
			fmt.Fprintf(tw, "\tUNREAD: %s", m.Unread)
		}
		fmt.Fprintln(tw)
	}
	tw.Flush()
	fmt.Fprintln(w)
	tw = tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "MODULE\tFUNCTION\tADDRESS\tCLASS\tREASON")
	for _, m := range mods {
		for _, r := range m.Waits {
			if r.Class == sass.WaitBounded.String() || r.Class == sass.WaitLocal.String() {
				continue
			}
			class := r.Class
			if r.Library {
				class = "library: unbounded by us (" + class + ")"
			}
			if r.Reachability != nil && r.Reachability.Status != "" {
				class += " [" + strings.ToUpper(string(r.Reachability.Status)) + "]"
			}
			fmt.Fprintf(tw, "%s\t%s\t%#x\t%s\t%s\n", m.Name, r.Function, r.Address, class, r.Reason)
		}
	}
	tw.Flush()
}

// gateWaits returns an error if any of our functions has an unbounded or
// unclassified wait, or a module could not be read.
func gateWaits(mods []*waitModule) error {
	var unbounded, unclassified, unread int
	for _, m := range mods {
		unbounded += m.Counts[sass.WaitUnbounded.String()]
		unclassified += m.Counts[sass.WaitUnclassified.String()]
		if m.Unread != "" {
			unread++
		}
	}
	if unbounded+unclassified+unread == 0 {
		return nil
	}
	return fmt.Errorf("waits: %d unbounded and %d unclassified waits in our kernels, %d modules unread", unbounded, unclassified, unread)
}
