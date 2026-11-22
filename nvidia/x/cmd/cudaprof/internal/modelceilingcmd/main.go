package modelceilingcmd

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/modelceiling"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

const usage = "usage: modelceiling -shape shape.json -checkpoint DIR|FILE [-record FILE | -device NAME [-host NAME]] [-batch 1,2,4,8] [-context 0] [-union FILE]... [-drafts K -accepted A -accepted-includes-bonus yes|no -draft-bytes-per-token D] [-json]"

// A usageError is a mistake in the command line.
type usageError struct{ msg string }

func (e *usageError) Error() string { return "modelceiling: " + e.msg }

func usagef(format string, args ...any) error {
	return &usageError{fmt.Sprintf(format, args...)}
}

// errParse marks a flag error the flag package has already printed.
var errParse = errors.New("modelceiling: invalid flags")

func Run(args []string) int {
	err := run(args, os.Stdout, os.Stderr)
	var ue *usageError
	switch {
	case err == nil, errors.Is(err, flag.ErrHelp):
		return 0
	case errors.Is(err, errParse):
		return 2
	case errors.As(err, &ue):
		fmt.Fprintln(os.Stderr, err)
		fmt.Fprintln(os.Stderr, usage)
		return 2
	}
	fmt.Fprintln(os.Stderr, err)
	return 1
}

// A fileList is a flag that may be repeated, one file each time.
type fileList []string

func (l *fileList) String() string     { return strings.Join(*l, ",") }
func (l *fileList) Set(s string) error { *l = append(*l, s); return nil }

// speculativeFlags are the flags that are given together or not at all.
var speculativeFlags = []string{"drafts", "accepted", "accepted-includes-bonus", "draft-bytes-per-token"}

func run(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("modelceiling", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprintln(stderr, usage)
		fs.PrintDefaults()
	}
	shapePath := fs.String("shape", "", "shape `file`: which tensors of the checkpoint a decode step reads")
	checkpoint := fs.String("checkpoint", "", "safetensors `file or directory`; only headers are read")
	recordPath := fs.String("record", "", "bandwidth record `file`, as cudaprof streamceiling writes it")
	device := fs.String("device", "", "use the newest record in the record directory for the device `name`")
	host := fs.String("host", "", "with -device, use only records taken on the host `name`")
	batchList := fs.String("batch", "1", "comma-separated batch `sizes`: sequences decoded in one step")
	contextList := fs.String("context", "0", "comma-separated context `lengths`: positions of history each sequence attends to")
	var unionPaths fileList
	fs.Var(&unionPaths, "union", "measured expert union `file` for one experts group and number of token rows; may repeat")
	drafts := fs.Int("drafts", 0, "speculative decoding: `positions` the target verifies per sequence in one step")
	accepted := fs.Float64("accepted", 0, "speculative decoding: mean accepted `length` per sequence per step")
	bonus := fs.String("accepted-includes-bonus", "", "speculative decoding: `yes or no`, whether -accepted counts the target's own bonus token")
	draftBytes := fs.Uint64("draft-bytes-per-token", 0, "speculative decoding: `bytes` the draft model reads per drafted token; 0 must be written")
	asJSON := fs.Bool("json", false, "write the report as JSON, for cudaprof iterations -model-ceiling")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return err
		}
		return fmt.Errorf("%w: %w", errParse, err)
	}
	given := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) { given[f.Name] = true })
	switch {
	case fs.NArg() != 0:
		return usagef("unexpected argument %q", fs.Arg(0))
	case *shapePath == "":
		return usagef("-shape is required")
	case *checkpoint == "":
		return usagef("-checkpoint is required")
	case *recordPath != "" && (given["device"] || given["host"]):
		return usagef("-record names the record; -device and -host select one from the record directory")
	case given["host"] && !given["device"]:
		return usagef("-host needs -device")
	}
	batches, err := parseInts("batch", *batchList)
	if err != nil {
		return err
	}
	contexts, err := parseInts("context", *contextList)
	if err != nil {
		return err
	}
	opts := modelceiling.Options{Batches: batches, Contexts: contexts}

	var missing []string
	for _, name := range speculativeFlags {
		if !given[name] {
			missing = append(missing, "-"+name)
		}
	}
	switch {
	case len(missing) == len(speculativeFlags):
	case len(missing) > 0:
		return usagef("speculative decoding needs %s too: none of its inputs has a default", strings.Join(missing, ", "))
	case *bonus != "yes" && *bonus != "no":
		return usagef("-accepted-includes-bonus %q, want yes or no", *bonus)
	case len(batches) != 1:
		return usagef("-drafts needs one -batch value, not %d: -draft-bytes-per-token describes one batch size", len(batches))
	default:
		opts.Speculative = &modelceiling.SpeculativeInput{
			Drafts:                *drafts,
			Accepted:              *accepted,
			AcceptedIncludesBonus: *bonus == "yes",
			DraftBytesPerToken:    *draftBytes,
		}
	}

	data, err := os.ReadFile(*shapePath)
	if err != nil {
		return fmt.Errorf("modelceiling: %w", err)
	}
	shape, err := modelceiling.DecodeShape(data)
	if err != nil {
		return fmt.Errorf("%s: %w", *shapePath, err)
	}
	for _, path := range unionPaths {
		data, err := os.ReadFile(path)
		if err != nil {
			return fmt.Errorf("modelceiling: %w", err)
		}
		u, err := modelceiling.DecodeMeasuredUnion(data)
		if err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		opts.Unions = append(opts.Unions, u)
	}
	rec, err := record(*recordPath, *device, *host, shape.Residency)
	if err != nil {
		return err
	}
	tensors, err := modelceiling.Tensors(*checkpoint)
	if err != nil {
		return err
	}
	bound, err := shape.Bind(tensors)
	if err != nil {
		return err
	}
	rep, err := modelceiling.Compute(bound, rec, opts)
	if err != nil {
		return err
	}
	if *asJSON {
		data, err := rep.Encode()
		if err != nil {
			return err
		}
		_, err = stdout.Write(data)
		return err
	}
	return writeText(stdout, rep, opts.Unions)
}

// parseInts parses the comma-separated integers of the flag name.
func parseInts(name, list string) ([]int, error) {
	var out []int
	for _, f := range strings.Split(list, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil {
			return nil, usagef("-%s %q: want comma-separated integers", name, list)
		}
		out = append(out, n)
	}
	return out, nil
}

// record returns the bandwidth record to compute under: the one in the
// file path, or one from the host's record directory at residency.
// It never falls back to a nominal value.
func record(path, device, host string, residency diag.Residency) (diag.BandwidthRecord, error) {
	var none diag.BandwidthRecord
	if path != "" {
		data, err := os.ReadFile(path)
		if err != nil {
			return none, fmt.Errorf("modelceiling: %w", err)
		}
		rec, err := diag.DecodeBandwidthRecord(data)
		if err != nil {
			return none, fmt.Errorf("%s: %w", path, err)
		}
		return rec, nil
	}
	if residency == "" {
		residency = diag.DeviceResident
	}
	dir, err := diag.BandwidthRecordDir()
	if err != nil {
		return none, err
	}
	records, err := diag.ReadBandwidthRecords(dir)
	if err != nil {
		return none, err
	}
	if device != "" {
		rec, ok := diag.SelectBandwidthRecord(records, host, device, residency)
		if !ok {
			on := ""
			if host != "" {
				on = fmt.Sprintf(" taken on host %q", host)
			}
			return none, fmt.Errorf("modelceiling: no %s-resident bandwidth record for device %q%s in %s", residency, device, on, dir)
		}
		return rec, nil
	}
	records = slices.DeleteFunc(records, func(r diag.BandwidthRecord) bool { return r.Residency != residency })
	switch len(records) {
	case 0:
		return none, fmt.Errorf("modelceiling: no %s-resident bandwidth record in %s: measure one with cudaprof streamceiling under gpu-lock, or pass -record", residency, dir)
	case 1:
		return records[0], nil
	}
	var b strings.Builder
	for _, r := range records {
		fmt.Fprintf(&b, "\n\t%s on %s, %s", r.Device, r.Host, r.Date.Format("2006-01-02"))
	}
	return none, fmt.Errorf("modelceiling: %d %s-resident bandwidth records in %s; pass -record or -device:%s", len(records), residency, dir, b.String())
}

// writeText writes rep as text. unions are the measured unions it was
// computed with.
func writeText(w io.Writer, rep *modelceiling.Report, unions []modelceiling.MeasuredUnion) error {
	fmt.Fprintf(w, "model %s\n", rep.Model)
	fmt.Fprintf(w, "checkpoint: %d tensors, %d bytes; matched %d bytes; unread %d bytes in %d tensors\n",
		rep.Tensors, rep.Bytes, rep.MatchedBytes, rep.UnreadBytes, rep.UnreadTensors)
	for _, g := range rep.Groups {
		fmt.Fprintf(w, "group %s: %s, op %s, %d tensors, %d bytes\n", g.Name, g.Kind, g.Op, g.Tensors, g.Bytes)
	}
	rec := rep.Record
	fmt.Fprintf(w, "read ceiling %.1f GB/s (%s, %s %s, record of %s %s %s)\n",
		rec.GBps, rec.Residency, rec.Device, rec.Architecture, rec.Host, rec.Date.Format("2006-01-02"), rec.Commit)
	for _, u := range unions {
		fmt.Fprintf(w, "measured union: group %s, %d rows, %v distinct experts (%s)\n", u.Group, u.Rows, u.Distinct, u.Source)
	}
	if len(rep.Rows) > 0 && rep.Rows[0].Speculative != nil {
		sp := rep.Rows[0].Speculative
		bonus := "no"
		if sp.AcceptedIncludesBonus {
			bonus = "yes"
		}
		fmt.Fprintf(w, "speculative: drafts %d, accepted %v (includes bonus token: %s), emitted %v per sequence, draft %d bytes per drafted token (stated), %d draft bytes per step\n",
			sp.Drafts, sp.Accepted, bonus, sp.Emitted, sp.DraftBytesPerToken, sp.DraftBytes)
	}
	fmt.Fprintln(w)
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintf(tw, "batch\tcontext\tunion\tdense\texperts\thead\tkv\tstep bytes\tbytes/token\tfloor us\ttokens/s\t\n")
	for _, r := range rep.Rows {
		fmt.Fprintf(tw, "%d\t%d\t%s\t%d\t%d\t%d\t%d\t%d\t%.1f\t%.3f\t%.1f\t\n",
			r.Batch, r.Context, r.Union, r.Kinds.Dense, r.Kinds.Experts, r.Kinds.Head, r.Kinds.KV,
			r.StepBytes, r.BytesPerToken, r.FloorNs/1e3, r.TokensPerSec)
	}
	return tw.Flush()
}
