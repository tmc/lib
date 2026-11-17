// Command ncclcompare retains matched upstream and Go NCCL test receipts.
package ncclcomparecmd

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

type attempt struct {
	Environment []string // Explicit child overrides only; ambient environment is not recorded.
	Started     time.Time
	Finished    time.Time
	Command     []string
	ExitError   string
	Output      string
	SHA256      string
}
type comparison struct {
	Cycle           int
	Reduction       ncclx.TestReduction
	Operation       ncclx.Operation
	Bytes           int
	InPlace         bool
	Reference       ncclx.Measurement
	ReferenceConfig ncclx.ReferenceConfig
	Go              ncclx.Result
	TimeRatio       float64
	Error           string
}
type skipped struct {
	Operation ncclx.Operation
	Reduction ncclx.TestReduction
	Reason    string
}
type receipt struct {
	Spread             *float64
	SharedSweep        bool
	Cycles             int // Requested cycles per operation/reduction/size workload.
	RequestedWorkloads int // Operation/reduction/size combinations, before in-place expansion.
	FinishedWorkloads  int
	Complete           bool // True only after every requested workload passed.
	Started            time.Time
	Ranks              int
	Attempts           []attempt
	Comparisons        []comparison
	Skipped            []skipped // Workloads the devices cannot run, excluded from RequestedWorkloads.
	Error              string
}

func Run(cmdArgs []string) int {
	fs := flag.NewFlagSet("ncclcompare", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	spreadFlag := fs.Float64("spread", 1, "generated alltoallv spread in [0, 1]; requires -operations alltoallv")
	datatype := fs.String("datatype", "float", "int8, uint8, int32, uint32, int64, uint64, half, bfloat16, f8e4m3, f8e5m2, float, double")
	native := fs.String("reference", "", "directory with pinned nccl-tests executables")
	candidate := fs.String("go-test", "", "path to nccltest executable")
	output := fs.String("output", "", "new receipt directory")
	operations := fs.String("operations", "all_reduce,all_gather,broadcast,reduce_scatter,reduce,alltoall,alltoallv,scatter,gather,sendrecv,hypercube", "comma-separated operations")
	reductions := fs.String("reductions", "sum,prod,min,max,avg,mulsum", "reductions for arithmetic collectives")
	sizes := fs.String("sizes", "16,1024,65536", "comma-separated requested byte sizes")
	first := fs.Int("first", 0, "first byte size in a sweep (requires -last and -step or -factor)")
	last := fs.Int("last", 0, "last byte size in a sweep")
	step := fs.Int("step", 0, "linear byte increment")
	factor := fs.Int("factor", 0, "geometric byte multiplier")
	aggregation := fs.Int("aggregation", 1, "collectives per timed iteration (reference -m)")
	ranks := fs.Int("ranks", 1, "number of distinct local devices, starting at zero")
	root := fs.Int("root", 0, "root rank for rooted collectives")
	timing := fs.String("timing", "mean", "rank timing selection: mean, rank0, min, max")
	defaultStream := fs.Bool("default-stream", false, "use CUDA stream zero")
	offset := fs.Int("offset", 0, "leading buffer elements (reference -u)")
	sharedSweep := fs.Bool("shared-sweep", false, "reuse resources across each complete size sweep")
	cycles := fs.Int("cycles", 1, "finite cycles per case (reference -N)")
	syncIterations := fs.Bool("sync-iterations", false, "synchronize timed iterations (reference -z 3)")
	graphLaunches := fs.Int("graph-launches", 0, "timed CUDA graph replays (reference -G)")
	register := fs.Bool("register", false, "register buffers with NCCL")
	if err := fs.Parse(cmdArgs); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	var spread *float64
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "spread" {
			spread = spreadFlag
		}
	})
	if spread != nil && (*operations != "alltoallv" || math.IsNaN(*spread) || math.IsInf(*spread, 0) || *spread < 0 || *spread > 1) {
		fmt.Fprintln(os.Stderr, "spread requires -operations alltoallv and a finite value in [0, 1]")
		return 2
	}
	if *cycles <= 0 || *cycles > 1<<31-1 {
		fmt.Fprintln(os.Stderr, "cycles outside reference range")
		return 2
	}
	if err := checkEnvironment(os.Environ()); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	if *datatype == "" || ncclx.DataType(*datatype).Size() == 0 {
		fmt.Fprintf(os.Stderr, "unsupported datatype %q\n", *datatype)
		return 2
	}
	if *native == "" || *candidate == "" || *output == "" || *ranks < 1 || *aggregation < 1 || *aggregation > int(^uint(0)>>1)/20 {
		fmt.Fprintln(os.Stderr, "-reference, -go-test, -output, and positive -ranks are required")
		return 2
	}
	if *syncIterations && *graphLaunches != 0 {
		fmt.Fprintln(os.Stderr, "synchronized iterations cannot use graphs")
		return 2
	}
	timedOperations := 20 * *aggregation
	if *graphLaunches < 0 || (*graphLaunches > 0 && (*defaultStream || timedOperations > int(^uint(0)>>1) / *graphLaunches)) {
		fmt.Fprintln(os.Stderr, "invalid graph configuration or overflowing operation count")
		return 2
	}
	if *graphLaunches > 0 {
		timedOperations *= *graphLaunches
	}
	// Upstream pads by 8*unalign using a C int before allocating.
	if *offset < 0 || *offset > (1<<31-1)/8 {
		fmt.Fprintln(os.Stderr, "offset exceeds reference allocation range")
		return 2
	}
	if *root < 0 || *root >= *ranks {
		fmt.Fprintln(os.Stderr, "-root must be a rank in the communicator")
		return 2
	}
	explicitSizes := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "sizes" {
			explicitSizes = true
		}
	})
	sweep, err := selectSizes(*sizes, explicitSizes, *first, *last, *step, *factor)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	if err := validateOffsetSizes(sweep, *offset); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	batches := make([][]int, len(sweep))
	for i, size := range sweep {
		batches[i] = []int{size}
	}
	if *sharedSweep {
		if _, err := referenceSweepArgs(sweep); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 2
		}
		batches = [][]int{sweep}
	}
	if *cycles > int(^uint(0)>>1)/len(sweep) {
		fmt.Fprintln(os.Stderr, "overflowing sweep count")
		return 2
	}
	workloads, err := prepareWorkloads(*operations, *reductions, sweep, ncclx.DataType(*datatype), *ranks, *root)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	if *ranks > 1 && *timing != "mean" {
		fmt.Fprintln(os.Stderr, "non-mean timing comparison requires one rank: upstream aggregates host threads, Go aggregates device events")
		return 2
	}
	average, err := referenceTiming(*timing)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	major, minor, err := capability(*ranks)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	var skips []skipped
	runnable := workloads[:0]
	for _, w := range workloads {
		if supported(ncclx.DataType(*datatype), w, major, minor) {
			runnable = append(runnable, w)
			continue
		}
		reason := fmt.Sprintf("unsupported on sm_%d%d", major, minor)
		skips = append(skips, skipped{ncclx.Operation(w.operation), ncclx.TestReduction(w.reduction), reason})
		fmt.Fprintf(os.Stderr, "%s %s %s: skipped: %s\n", *datatype, w.operation, w.reduction, reason)
	}
	workloads = runnable
	if err := os.Mkdir(*output, 0755); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	r := receipt{Spread: spread, SharedSweep: *sharedSweep, Cycles: *cycles, Started: time.Now().UTC(), Ranks: *ranks, RequestedWorkloads: len(workloads) * len(sweep), Skipped: skips}
	if err := writeReceipt(*output, r); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	var devices []string
	for i := 0; i < *ranks; i++ {
		devices = append(devices, strconv.Itoa(i))
	}
	run := func(name string, environment []string, args ...string) ([]byte, error) {
		binary, err := os.ReadFile(args[0])
		if err != nil {
			return nil, err
		}
		ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, args[0], args[1:]...)
		cmd.Env = append(os.Environ(), environment...)
		started := time.Now().UTC()
		out, err := cmd.CombinedOutput()
		finished := time.Now().UTC()
		a := attempt{Environment: append([]string(nil), environment...), Started: started, Finished: finished, Command: args, Output: name, SHA256: fmt.Sprintf("%x", sha256.Sum256(binary))}
		if err != nil {
			a.ExitError = err.Error()
		}
		r.Attempts = append(r.Attempts, a)
		if e := os.WriteFile(filepath.Join(*output, name), out, 0644); e != nil {
			return nil, e
		}
		return out, err
	}
	blockingMode := "0"
	if *syncIterations {
		blockingMode = "3"
	}
	registrationMode := "0"
	if *register {
		registrationMode = "1"
	}
	streamMode := "0"
	if *defaultStream {
		streamMode = "1"
	}
	for _, work := range workloads {
		before := len(r.Comparisons)
		opName, reduction := work.operation, work.reduction
		for _, batch := range batches {
			size := batch[0]
			sizeName := strconv.Itoa(size)
			op := ncclx.Operation(opName)
			base := opName + "-" + reduction + "-" + sizeName
			nativeArgs := []string{filepath.Join(*native, opName+"_perf"), "-g", strconv.Itoa(*ranks), "-d", *datatype, "-o", reduction, "-r", strconv.Itoa(*root), "-w", "5", "-n", "20", "-m", strconv.Itoa(*aggregation), "-c", "2", "-a", average, "-y", streamMode, "-R", registrationMode, "-G", strconv.Itoa(*graphLaunches), "-u", strconv.Itoa(*offset), "-N", strconv.Itoa(*cycles), "-z", blockingMode}
			sweepArgs, _ := referenceSweepArgs(batch)
			nativeArgs = append(nativeArgs, sweepArgs...)
			var environment []string
			if spread != nil {
				environment = []string{"NCCL_TESTS_ALLTOALLV_SPREAD=" + strconv.FormatFloat(*spread, 'g', -1, 64)}
			}
			nativeOut, err := run(base+"-native.log", environment, nativeArgs...)
			if err != nil {
				r.Error = fmt.Sprintf("%s upstream failed: %v", base, err)
				break
			}
			rows, err := ncclx.ParseReference(bytes.NewReader(nativeOut))
			if err != nil || len(rows) != *cycles*len(batch) {
				r.Error = fmt.Sprintf("%s reference parse: rows=%d error=%v", base, len(rows), err)
				break
			}
			wantConfig := ncclx.ReferenceConfig{Threads: 1, GPUs: *ranks, Warmup: 5, Iterations: 20, Aggregation: *aggregation, Checks: 2, GraphLaunches: *graphLaunches, Offset: *offset}
			for i, row := range rows {
				c := ncclx.Case{Spread: spread, Operation: op, DataType: ncclx.DataType(*datatype), Reduction: ncclx.TestReduction(reduction), Bytes: batch[i%len(batch)], Root: *root}
				if err := verifyReferenceRow(row, c, *ranks, wantConfig); err != nil {
					r.Error = base + ": " + err.Error()
					break
				}
				if row.NCCLVersion != rows[0].NCCLVersion || row.InPlace.Checked != rows[0].InPlace.Checked || row.OutOfPlace.Checked != rows[0].OutOfPlace.Checked {
					r.Error = base + ": cycle applicability mismatch"
					break
				}
			}
			if r.Error != "" {
				break
			}
			for _, inPlace := range []bool{false, true} {
				ref := rows[0].OutOfPlace
				if inPlace {
					ref = rows[0].InPlace
				}
				if !ref.Checked {
					continue
				}
				c := ncclx.Case{Spread: spread, DataType: ncclx.DataType(*datatype), Operation: op, Bytes: size, Root: *root, Reduction: ncclx.TestReduction(reduction), InPlace: inPlace}
				l, err := c.Layout(*ranks)
				if err != nil {
					r.Error = fmt.Sprintf("%s Go layout: %v", base, err)
					break
				}
				args := []string{*candidate, "-sync-iterations=" + strconv.FormatBool(*syncIterations), "-cycles", strconv.Itoa(*cycles), "-offset", strconv.Itoa(*offset), "-graph-launches", strconv.Itoa(*graphLaunches), "-register=" + strconv.FormatBool(*register), "-default-stream=" + strconv.FormatBool(*defaultStream), "-timing", *timing, "-datatype", *datatype, "-op", opName, "-reduction", reduction, "-root", strconv.Itoa(*root), "-devices", strings.Join(devices, ","), "-warmup", "5", "-iterations", "20", "-aggregation", strconv.Itoa(*aggregation), "-checks", "2"}
				if spread != nil {
					args = append(args, "-spread", strconv.FormatFloat(*spread, 'g', -1, 64))
				}
				if *sharedSweep {
					values := make([]string, len(batch))
					for i, n := range batch {
						values[i] = strconv.Itoa(n)
					}
					args = append(args, "-sizes", strings.Join(values, ","))
				} else {
					args = append(args, "-bytes", sizeName)
				}
				if inPlace {
					args = append(args, "-in-place")
				}
				mode := "out"
				if inPlace {
					mode = "in"
				}
				out, runErr := run(base+"-"+mode+"-go.json", nil, args...)
				var results []ncclx.Result
				var decodeErr error
				if *sharedSweep {
					results, decodeErr = readSweepResults(bytes.NewReader(out), batch, *cycles)
				} else if *cycles == 1 {
					var got struct {
						Result ncclx.Result
						Error  string
					}
					decodeErr = json.Unmarshal(out, &got)
					if decodeErr == nil && got.Error != "" {
						decodeErr = fmt.Errorf("%s", got.Error)
					}
					results = []ncclx.Result{got.Result}
				} else {
					results, decodeErr = readCycleResults(bytes.NewReader(out), *cycles)
				}
				if runErr != nil || decodeErr != nil {
					r.Error = fmt.Sprintf("%s Go run: %v; decode: %v", base, runErr, decodeErr)
					break
				}
				for cycle, result := range results {
					c.Bytes = batch[cycle%len(batch)]
					l, err = c.Layout(*ranks)
					if err != nil {
						r.Error = err.Error()
						break
					}
					ref = rows[cycle].OutOfPlace
					if inPlace {
						ref = rows[cycle].InPlace
					}
					item := comparison{Cycle: cycle/len(batch) + 1, Reduction: ncclx.TestReduction(reduction), Operation: op, Bytes: c.Bytes, InPlace: inPlace, Reference: ref, ReferenceConfig: rows[0].Config, Go: result}
					if result.SyncIterations != *syncIterations || result.Offset != *offset || !validTiming(result) || !validComparisonCount(result) || !validGraphResult(result, *graphLaunches) || result.Register != *register || result.DefaultStream != *defaultStream || result.Timing != ncclx.Timing(*timing) || !sameCase(result.Case, c) || ref.Wrong != 0 || result.Wrong != 0 || result.Comparisons <= 0 || result.Ranks != *ranks || result.Layout != l || result.Aggregation != *aggregation || result.Iterations != 20 || result.Warmup != 5 || result.Checks != 2 || result.TimedOperations != timedOperations || result.NCCLVersion != rows[0].NCCLVersion {
						item.Error = "correctness or effective case mismatch"
					}
					if ref.Microseconds > 0 {
						item.TimeRatio = float64(result.GPUTime) / float64(time.Microsecond) / ref.Microseconds
					}
					r.Comparisons = append(r.Comparisons, item)
					if err := writeReceipt(*output, r); err != nil {
						r.Error = err.Error()
						break
					}
					if item.Error != "" {
						r.Error = base + ": " + item.Error
						break
					}
				}
				if r.Error != "" {
					break
				}
			}
			if r.Error != "" {
				break
			}
			r.FinishedWorkloads += len(batch)
			if err := writeReceipt(*output, r); err != nil {
				r.Error = err.Error()
				break
			}
		}
		if r.Error != "" {
			break
		}
		fmt.Fprintf(os.Stderr, "%s %s %s: %d checked cases\n", *datatype, opName, reduction, len(r.Comparisons)-before)
	}
	if len(r.Comparisons) == 0 && len(r.Skipped) == 0 && r.Error == "" {
		r.Error = "no checked comparisons"
	}
	r.Complete = r.Error == "" && r.FinishedWorkloads == r.RequestedWorkloads
	err = writeReceipt(*output, r)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	if r.Error != "" {
		fmt.Fprintln(os.Stderr, r.Error)
		return 1
	}
	fmt.Printf("%d checked cases agree on correctness, %d workloads skipped; timing ratios retained in %s\n", len(r.Comparisons), len(r.Skipped), filepath.Join(*output, "comparison.json"))
	return 0
}

// capability returns the lowest compute capability among CUDA devices
// 0 through ranks-1, the devices both harnesses use.
func capability(ranks int) (major, minor int, err error) {
	if err := driver.Init(0); err != nil {
		return 0, 0, fmt.Errorf("cuda init: %w", err)
	}
	for i := 0; i < ranks; i++ {
		d, err := driver.DeviceGet(i)
		if err != nil {
			return 0, 0, fmt.Errorf("device %d: %w", i, err)
		}
		m, n, err := d.ComputeCapability()
		if err != nil {
			return 0, 0, fmt.Errorf("device %d compute capability: %w", i, err)
		}
		if i == 0 || 10*m+n < 10*major+minor {
			major, minor = m, n
		}
	}
	return major, minor, nil
}

// supported reports whether both harnesses can run w on devices of compute
// capability major.minor. Beyond NCCL's own limits, nccl-tests (common.cu)
// drops FP8 datatypes entirely below sm_90, so no reference rows exist there.
func supported(datatype ncclx.DataType, w workload, major, minor int) bool {
	c := ncclx.Case{Operation: ncclx.Operation(w.operation), Reduction: ncclx.TestReduction(w.reduction), DataType: datatype}
	if !c.Supported(major, minor) {
		return false
	}
	return 10*major+minor >= 90 || (datatype != ncclx.Float8E4M3 && datatype != ncclx.Float8E5M2)
}

// Reference-only overrides can change the workload without changing the
// printed controls. Require explicit support before allowing one in a comparison.
func checkEnvironment(env []string) error {
	for _, entry := range env {
		name, _, _ := strings.Cut(entry, "=")
		if strings.HasPrefix(name, "NCCL_TESTS_") {
			return fmt.Errorf("unset %s: reference-only overrides are not supported in matched comparisons", name)
		}
	}
	return nil
}

func selectSizes(list string, explicit bool, first, last, step, factor int) ([]int, error) {
	if first != 0 || last != 0 || step != 0 || factor != 0 {
		if explicit || (step == 0) == (factor == 0) {
			return nil, fmt.Errorf("choose -sizes or a sweep with exactly one of -step and -factor")
		}
		if step != 0 {
			return ncclx.LinearSizes(first, last, step)
		}
		return ncclx.Sizes(first, last, factor)
	}
	var sizes []int
	seen := make(map[int]bool)
	for _, word := range strings.Split(list, ",") {
		n, err := strconv.Atoi(word)
		if err != nil || n <= 0 || seen[n] {
			return nil, fmt.Errorf("invalid or duplicate byte size %q", word)
		}
		seen[n] = true
		sizes = append(sizes, n)
	}
	return sizes, nil
}

type workload struct {
	operation string
	reduction string
}

// Validate every case before creating receipts or starting either executable.
func prepareWorkloads(operations, reductions string, sizes []int, datatype ncclx.DataType, ranks, root int) ([]workload, error) {
	var result []workload
	seen := make(map[workload]bool)
	for _, op := range strings.Split(operations, ",") {
		ops := []string{"sum"}
		if op == "all_reduce" || op == "reduce" || op == "reduce_scatter" {
			ops = strings.Split(reductions, ",")
		}
		for _, reduction := range ops {
			w := workload{op, reduction}
			if seen[w] {
				return nil, fmt.Errorf("duplicate workload %s/%s", op, reduction)
			}
			seen[w] = true
			for _, size := range sizes {
				c := ncclx.Case{Operation: ncclx.Operation(op), Reduction: ncclx.TestReduction(reduction), DataType: datatype, Bytes: size, Root: root}
				if _, err := c.Layout(ranks); err != nil {
					return nil, fmt.Errorf("%s/%s bytes=%d: %w", op, reduction, size, err)
				}
			}
			result = append(result, w)
		}
	}
	return result, nil
}

// nccl-tests common.cu: average 0=rank0, 1=mean, 2=min, 3=max.
func referenceTiming(mode string) (string, error) {
	switch ncclx.Timing(mode) {
	case ncclx.TimingRankZero:
		return "0", nil
	case ncclx.TimingMean:
		return "1", nil
	case ncclx.TimingMinimum:
		return "2", nil
	case ncclx.TimingMaximum:
		return "3", nil
	}
	return "", fmt.Errorf("unknown timing selection %q", mode)
}

// Rename within the output directory keeps the last complete JSON checkpoint
// readable if the process is terminated during a later write.
func writeReceipt(directory string, r receipt) error {
	data, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	temporary := filepath.Join(directory, "comparison.json.next")
	if err := os.WriteFile(temporary, append(data, '\n'), 0644); err != nil {
		return err
	}
	return os.Rename(temporary, filepath.Join(directory, "comparison.json"))
}

func validTiming(r ncclx.Result) bool {
	if r.GPUTime <= 0 {
		return false
	}
	for _, value := range []float64{r.AlgorithmGBs, r.BusGBs} {
		if value < 0 || math.IsNaN(value) || math.IsInf(value, 0) {
			return false
		}
	}
	return true
}

// Replay checks reset and inspect the same receive elements as ordinary checks.
func validGraphResult(r ncclx.Result, launches int) bool {
	if r.GraphLaunches != launches || r.GraphWrong != 0 {
		return false
	}
	if launches == 0 {
		return r.GraphComparisons == 0
	}
	return r.GraphComparisons > 0 && r.Comparisons%2 == 0 && r.GraphComparisons == r.Comparisons/2
}

// CheckBytes counts only the root's output for Reduce and Gather.
func validComparisonCount(r ncclx.Result) bool {
	if r.Comparisons <= 0 || r.Ranks <= 0 || r.Checks <= 0 || r.Layout.RecvCount <= 0 || r.GraphLaunches < 0 {
		return false
	}
	ranks := r.Ranks
	if r.Case.Operation == ncclx.Reduce || r.Case.Operation == ncclx.Gather {
		ranks = 1
	}
	passes := 1
	if r.GraphLaunches > 0 {
		passes = 2
	}
	// Divide instead of multiplying untrusted receipt fields, avoiding overflow.
	n := r.Comparisons
	for _, factor := range []int{ranks, r.Checks, passes, r.Layout.RecvCount} {
		if n%factor != 0 {
			return false
		}
		n /= factor
	}
	return n == 1
}

func validateOffsetSizes(sizes []int, offset int) error {
	// Reference allocation reserves eight bytes per leading element even
	// when the selected datatype is narrower.
	limit := int(^uint(0) >> 1)
	if offset < 0 || offset > (1<<31-1)/8 {
		return fmt.Errorf("offset exceeds reference allocation range")
	}
	for _, size := range sizes {
		if size <= 0 || size > limit-8*offset {
			return fmt.Errorf("size %d with offset %d overflows allocation", size, offset)
		}
	}
	return nil
}

func sameCase(a, b ncclx.Case) bool {
	if (a.Spread == nil) != (b.Spread == nil) {
		return false
	}
	if a.Spread != nil && *a.Spread != *b.Spread {
		return false
	}
	a.Spread, b.Spread = nil, nil
	return a == b
}
