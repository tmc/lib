// Command nccltest runs correctness-checked NCCL cases and writes JSON.
package nccltestcmd

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"io"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
)

func Run(cmdArgs []string) int {
	fs := flag.NewFlagSet("nccltest", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	spread := fs.Float64("spread", 1, "generated alltoallv spread in [0, 1]")
	datatype := fs.String("datatype", "float", "int8, uint8, int32, uint32, int64, uint64, half, bfloat16, f8e4m3, f8e5m2, float, double")
	op := fs.String("op", "all_reduce", "collective name")
	devices := fs.String("devices", "0", "comma-separated CUDA device ordinals")
	sizesFlag := fs.String("sizes", "", "comma-separated byte sizes, sharing resources across the sweep")
	bytes := fs.Int("bytes", 1024, "requested message bytes")
	root := fs.Int("root", 0, "root rank")
	reduction := fs.String("reduction", "sum", "sum, prod, min, max, avg, mulsum")
	inPlace := fs.Bool("in-place", false, "use operation-specific aliasing")
	warmup := fs.Int("warmup", 5, "warmup iterations")
	iterations := fs.Int("iterations", 20, "timed iterations")
	aggregation := fs.Int("aggregation", 1, "collectives per timed iteration")
	cycles := fs.Int("cycles", 1, "cycles reusing communicators and buffers; zero repeats until interrupted")
	checks := fs.Int("checks", 2, "correctness passes")
	timing := fs.String("timing", "mean", "rank timing selection: mean, rank0, min, max")
	defaultStream := fs.Bool("default-stream", false, "use CUDA stream zero")
	offset := fs.Int("offset", 0, "leading elements before send and receive buffers (reference -u)")
	syncIterations := fs.Bool("sync-iterations", false, "synchronize after each aggregated timed iteration")
	graphLaunches := fs.Int("graph-launches", 0, "timed CUDA graph replays; zero disables capture")
	register := fs.Bool("register", false, "register buffers with NCCL")
	if err := fs.Parse(cmdArgs); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	bytesSet, sizesSet, spreadSet := false, false, false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "spread" {
			spreadSet = true
		}
		if f.Name == "bytes" {
			bytesSet = true
		}
		if f.Name == "sizes" {
			sizesSet = true
		}
	})
	if sizesSet && (bytesSet || *sizesFlag == "") {
		fmt.Fprintln(os.Stderr, "-sizes must be nonempty and cannot be combined with -bytes")
		return 2
	}
	if *cycles < 0 {
		fmt.Fprintln(os.Stderr, "cycles must not be negative")
		return 2
	}
	var ordinals []int32
	for _, value := range strings.Split(*devices, ",") {
		n, err := strconv.ParseInt(value, 10, 32)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 2
		}
		ordinals = append(ordinals, int32(n))
	}
	c := ncclx.Case{DataType: ncclx.DataType(*datatype), Operation: ncclx.Operation(*op), Bytes: *bytes, Root: *root, Reduction: ncclx.TestReduction(*reduction), InPlace: *inPlace}
	if spreadSet {
		c.Spread = spread
	}
	options := ncclx.Options{SyncIterations: *syncIterations, Offset: *offset, GraphLaunches: *graphLaunches, Register: *register, DefaultStream: *defaultStream, Timing: ncclx.Timing(*timing), Devices: ordinals, Warmup: *warmup, Iterations: *iterations, Checks: *checks, Aggregation: *aggregation}
	if *sizesFlag != "" || *cycles == 0 {
		var sizes []int
		sizeText := *sizesFlag
		if sizeText == "" {
			sizeText = strconv.Itoa(*bytes)
		}
		for _, text := range strings.Split(sizeText, ",") {
			n, err := strconv.Atoi(text)
			if err != nil || n <= 0 {
				fmt.Fprintln(os.Stderr, "invalid sweep size", text)
				return 2
			}
			sizes = append(sizes, n)
		}
		if *cycles > int(^uint(0)>>1)/len(sizes) {
			fmt.Fprintln(os.Stderr, "overflowing sweep count")
			return 2
		}
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
		err := writeSweep(os.Stdout, sizes, *cycles, func(yield func(ncclx.Result) error) error {
			return ncclx.RunSweepContext(ctx, c, options, sizes, *cycles, yield)
		})
		stop()
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		return 0
	}
	if *cycles != 1 {
		err := writeCycles(os.Stdout, *cycles, func(yield func(ncclx.Result) error) error { return ncclx.RunCycles(c, options, *cycles, yield) })
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		return 0
	}
	result, err := ncclx.Run(c, options)
	receipt := struct {
		Result ncclx.Result
		Error  string
	}{Result: result}
	if err != nil {
		receipt.Error = err.Error()
	}
	if e := json.NewEncoder(os.Stdout).Encode(receipt); e != nil {
		fmt.Fprintln(os.Stderr, e)
		return 1
	}
	if err != nil {
		return 1
	}
	return 0
}

func writeCycles(w io.Writer, count int, run func(func(ncclx.Result) error) error) error {
	encoder := json.NewEncoder(w)
	completed := 0
	err := run(func(r ncclx.Result) error {
		if completed >= count {
			return fmt.Errorf("too many cycle results")
		}
		if err := encoder.Encode(struct {
			Kind   string
			Cycle  int
			Result ncclx.Result
		}{"cycle", completed + 1, r}); err != nil {
			return err
		}
		completed++
		return nil
	})
	if err == nil && completed != count {
		err = fmt.Errorf("completed %d cycles, want %d", completed, count)
	}
	message := ""
	if err != nil {
		message = err.Error()
	}
	finalErr := encoder.Encode(struct {
		Kind                 string
		Requested, Completed int
		Complete             bool
		Error                string
	}{"summary", count, completed, err == nil, message})
	return errors.Join(err, finalErr)
}

func writeSweep(w io.Writer, sizes []int, cycles int, run func(func(ncclx.Result) error) error) error {
	if len(sizes) == 0 || cycles < 0 || cycles > int(^uint(0)>>1)/len(sizes) {
		return fmt.Errorf("invalid sweep dimensions")
	}
	encoder := json.NewEncoder(w)
	completed, total := 0, cycles*len(sizes)
	err := run(func(r ncclx.Result) error {
		if completed == int(^uint(0)>>1) || (cycles > 0 && completed >= total) || r.Case.Bytes != sizes[completed%len(sizes)] {
			return fmt.Errorf("unexpected sweep result")
		}
		row := struct {
			Kind             string
			Cycle, SizeIndex int
			Result           ncclx.Result
		}{"sample", completed/len(sizes) + 1, completed%len(sizes) + 1, r}
		if err := encoder.Encode(row); err != nil {
			return err
		}
		completed++
		return nil
	})
	if err == nil && cycles == 0 {
		err = fmt.Errorf("continuous sweep returned without a stop reason")
	}
	if err == nil && completed != total {
		err = fmt.Errorf("completed %d samples, want %d", completed, total)
	}
	message := ""
	if err != nil {
		message = err.Error()
	}
	finalErr := encoder.Encode(struct {
		Kind                                                string
		RequestedCycles, RequestedSamples, CompletedSamples int
		Complete                                            bool
		Error                                               string
	}{"summary", cycles, total, completed, err == nil, message})
	return errors.Join(err, finalErr)
}
