// Lptool builds, compares, replays and mutates launch-plan bundles.
//
// Usage:
//
//	lptool build [-sidecar tensors.json] -o BUNDLE CAPTUREDIR
//	lptool compare BUNDLE BUNDLE
//	lptool check [-seeds 1,2] [-n 1] [-json FILE] BUNDLE
//	lptool mutate -m NAME BUNDLE OUT
//	lptool lock COMMAND [ARG...]
//
// CAPTUREDIR is the agent's transport directory; it must hold exactly one
// process directory with a plan.jsonl. check replays the bundle once per
// seed, n times, and compares each replay with the recorded outputs; it
// must run under gpu-lock; on a machine without one, lock runs a command
// under the same lock protocol, so check can run as lptool lock lptool check. With -json it also writes the outcome to FILE,
// for a run on a machine where only the result comes back; the file names
// no host, user or path.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck/launchplan"
)

func main() {
	log.SetFlags(0)
	log.SetPrefix("lptool: ")
	if len(os.Args) < 2 {
		log.Fatal("usage: lptool build|compare|check|mutate ...")
	}
	var err error
	switch os.Args[1] {
	case "build":
		err = build(os.Args[2:])
	case "compare":
		err = compare(os.Args[2:])
	case "check":
		err = check(os.Args[2:])
	case "mutate":
		err = mutate(os.Args[2:])
	case "lock":
		err = lockRun(os.Args[2:])
	default:
		err = fmt.Errorf("unknown command %q", os.Args[1])
	}
	if err != nil {
		log.Fatal(err)
	}
}

func build(args []string) error {
	fs := flag.NewFlagSet("build", flag.ExitOnError)
	sidecar := fs.String("sidecar", "", "tensor sidecar JSON")
	out := fs.String("o", "", "bundle directory to create")
	id := fs.String("id", "plan-0", "plan id")
	fs.Parse(args)
	if fs.NArg() != 1 || *out == "" {
		return fmt.Errorf("usage: lptool build [-sidecar F] -o BUNDLE CAPTUREDIR")
	}
	procs, _ := filepath.Glob(filepath.Join(fs.Arg(0), "process-*", "plan.jsonl"))
	if len(procs) != 1 {
		return fmt.Errorf("%s: %d process directories with a plan, want 1", fs.Arg(0), len(procs))
	}
	c, err := launchplan.ReadCapture(filepath.Dir(procs[0]))
	if err != nil {
		return err
	}
	var sc *launchplan.Sidecar
	dir := ""
	if *sidecar != "" {
		if sc, err = launchplan.ReadSidecar(*sidecar); err != nil {
			return err
		}
		dir = filepath.Dir(*sidecar)
	}
	b, err := launchplan.Build(c, sc, *id)
	if err != nil {
		return err
	}
	bd, err := launchplan.NewBundle(b, c, sc, dir)
	if err != nil {
		return err
	}
	if err := bd.Write(*out); err != nil {
		return err
	}
	fmt.Printf("%s: plan %s replayable=%v %v buffers=%d steps=%d modules=%d\n", *out, bd.Manifest.Plan, b.Plan.Replayable, b.Plan.Unreplayable, len(b.Plan.Buffers), len(b.Plan.Steps), len(b.Modules))
	for _, n := range b.Notes {
		fmt.Printf("note: %s\n", n)
	}
	return nil
}

func compare(args []string) error {
	if len(args) != 2 {
		return fmt.Errorf("usage: lptool compare BUNDLE BUNDLE")
	}
	a, err := launchplan.ReadBundle(args[0])
	if err != nil {
		return err
	}
	b, err := launchplan.ReadBundle(args[1])
	if err != nil {
		return err
	}
	if err := launchplan.Compare(a, b); err != nil {
		return err
	}
	fmt.Println("same plan", a.Manifest.Plan, "at different layouts")
	return nil
}

func check(args []string) error {
	fs := flag.NewFlagSet("check", flag.ExitOnError)
	seedList := fs.String("seeds", "1,2", "comma-separated poison and layout seeds")
	n := fs.Int("n", 1, "repeat the seed list this many times, advancing every seed")
	jsonOut := fs.String("json", "", "also write the outcome as JSON to this file")
	fs.Parse(args)
	if fs.NArg() != 1 {
		return fmt.Errorf("usage: lptool check [-seeds S] [-n N] [-json FILE] BUNDLE")
	}
	bd, err := launchplan.ReadBundle(fs.Arg(0))
	if err != nil {
		return err
	}
	var seeds []uint64
	for _, s := range strings.Split(*seedList, ",") {
		v, err := strconv.ParseUint(s, 0, 64)
		if err != nil {
			return err
		}
		seeds = append(seeds, v)
	}
	out := checkOutcome{Plan: bd.Manifest.Plan, Rounds: *n, Seeds: *seedList}
	pass := 0
	for i := 0; i < *n; i++ {
		run := make([]uint64, len(seeds))
		for j, s := range seeds {
			run[j] = s + uint64(i)*1000
		}
		res, err := launchplan.Check(context.Background(), bd, run)
		if err != nil {
			return err
		}
		if res.OK() {
			pass++
			continue
		}
		for _, m := range res.Mismatch {
			fmt.Println("MISMATCH", m)
		}
		for _, m := range res.Dependent {
			fmt.Println("SEED-DEPENDENT", m)
		}
		out.Mismatch = append(out.Mismatch, res.Mismatch...)
		out.Dependent = append(out.Dependent, res.Dependent...)
	}
	out.Pass = pass
	for _, r := range launchplan.GradedRegions(bd.Plan) {
		out.Graded = append(out.Graded, gradedRegion{Tensor: r.Tensor, GradedBytes: r.Graded, BufferBytes: r.Bytes})
		if r.Graded < r.Bytes {
			fmt.Printf("graded %s: bytes [0,%d) of %d; the tail is poisoned workspace and never graded\n", r.Tensor, r.Graded, r.Bytes)
		}
	}
	fmt.Printf("%s: %d/%d rounds agree with the recorded outputs (each replays seeds %s)\n", fs.Arg(0), pass, *n, *seedList)
	if *jsonOut != "" {
		if d, err := driver.DeviceGet(0); err == nil {
			out.Device, _ = d.Name()
		}
		b, err := json.MarshalIndent(out, "", "\t")
		if err != nil {
			return err
		}
		if err := os.WriteFile(*jsonOut, append(b, '\n'), 0o644); err != nil {
			return err
		}
	}
	if pass != *n {
		os.Exit(1)
	}
	return nil
}

// mutate writes a copy of a bundle with one planted fault, re-pinned: the
// manifest carries the mutated plan's digest, so only replay or the module
// ABI check can reject it.
func mutate(args []string) error {
	fs := flag.NewFlagSet("mutate", flag.ExitOnError)
	name := fs.String("m", "", "mutant: zero-byte, drop-byte, swap-binding, reorder")
	fs.Parse(args)
	if fs.NArg() != 2 {
		return fmt.Errorf("usage: lptool mutate -m NAME BUNDLE OUT")
	}
	bd, err := launchplan.ReadBundle(fs.Arg(0))
	if err != nil {
		return err
	}
	what, err := launchplan.Mutate(bd.Plan, *name)
	if err != nil {
		return err
	}
	bd.Manifest.Plan = bd.Plan.Digest()
	if err := bd.Write(fs.Arg(1)); err != nil {
		return err
	}
	fmt.Printf("%s: %s\n", fs.Arg(1), what)
	return nil
}

// checkOutcome is what check -json writes. It names the plan by digest and
// the device by model, and nothing about the machine, its user or its
// paths, so it can leave the machine it ran on.
type checkOutcome struct {
	Plan      string         `json:"plan_sha256"`
	Device    string         `json:"device"`
	Seeds     string         `json:"seeds"`
	Rounds    int            `json:"rounds"`
	Pass      int            `json:"pass"`
	Mismatch  []string       `json:"mismatch"`
	Dependent []string       `json:"seed_dependent"`
	Graded    []gradedRegion `json:"graded"`
}

type gradedRegion struct {
	Tensor      string `json:"tensor"`
	GradedBytes int64  `json:"graded_bytes"`
	BufferBytes int64  `json:"buffer_bytes"`
}

// lockRun runs a command holding the GPU lock and exits with its status.
func lockRun(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("usage: lptool lock COMMAND [ARG...]")
	}
	code, err := cudalock.Run(context.Background(), args, cudalock.WithLabel("launchplan-kit"), cudalock.WithMaxHold(20*time.Minute))
	if err != nil {
		return err
	}
	os.Exit(code)
	return nil
}
