package runbookcmd

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"runtime"
	"strings"
	"syscall"
	"time"
)

func Run(args []string) int { return run(args, os.Stdout, os.Stderr) }

const usage = `usage:
	runbook pack -plan plan.json -o dir [-module dir] [-platform os/arch] [-allow-dirty]
	runbook run -bundle dir -results dir [-label text] [-gpus n]
	runbook redact -results dir [-bundle dir] [-deny file] [-key file]
	runbook validate -bundle dir [-results dir] [-allow-dirty]
	runbook weights -dir dir [-o weights.json]
`

func run(args []string, out, errout io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(errout, usage)
		return 2
	}
	fs := flag.NewFlagSet("runbook "+args[0], flag.ContinueOnError)
	fs.SetOutput(errout)
	fail := func(err error) int {
		fmt.Fprintf(errout, "runbook %s: %v\n", args[0], err)
		return 1
	}
	need := func(names ...string) bool {
		for _, n := range names {
			if fs.Lookup(n).Value.String() == "" {
				fmt.Fprintf(errout, "runbook %s: -%s is required\n", args[0], n)
				return false
			}
		}
		return fs.NArg() == 0
	}
	switch args[0] {
	case "pack":
		plan := fs.String("plan", "", "plan file")
		o := fs.String("o", "", "directory to write the bundle into")
		module := fs.String("module", ".", "Go module to build the binaries from")
		platform := fs.String("platform", "", "comma-separated os/arch targets (default current runtime GOOS/GOARCH)")
		dirty := fs.Bool("allow-dirty", false, "pack an uncommitted tree (validate refuses the bundle)")
		if fs.Parse(args[1:]) != nil || !need("plan", "o") {
			return 2
		}
		platforms := []string{runtime.GOOS + "/" + runtime.GOARCH}
		if strings.TrimSpace(*platform) != "" {
			platforms = strings.Split(*platform, ",")
		}
		dir, err := pack(packConfig{plan: *plan, out: *o, module: *module,
			platforms: platforms, allowDirty: *dirty, now: time.Now()})
		if err != nil {
			return fail(err)
		}
		fmt.Fprintln(out, dir)
	case "run":
		bundle := fs.String("bundle", ".", "bundle directory")
		results := fs.String("results", "", "results directory, which must not exist")
		label := fs.String("label", "", "host type, written into the results (e.g. dry-run gb10)")
		gpus := fs.Int("gpus", -1, "GPUs available; default the count in preflight/facts.json")
		grace := fs.Duration("grace", 10*time.Second, "time between SIGTERM and SIGKILL")
		if fs.Parse(args[1:]) != nil || !need("results") {
			return 2
		}
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
		defer stop()
		c := runConfig{bundle: *bundle, results: *results, label: *label, gpus: *gpus, grace: *grace, log: out}
		if err := runBundle(ctx, c); err != nil {
			return fail(err)
		}
	case "redact":
		results := fs.String("results", "", "results directory")
		bundle := fs.String("bundle", "", "bundle directory, whose path is redacted too")
		deny := fs.String("deny", "", "file of terms that must not appear, one per line")
		key := fs.String("key", "", "hash key file, created if absent; default a key for this run only")
		if fs.Parse(args[1:]) != nil || !need("results") {
			return 2
		}
		rep, err := redactResults(redactConfig{results: *results, bundle: *bundle, deny: *deny, key: *key})
		if err != nil {
			return fail(err)
		}
		fmt.Fprintf(out, "redaction %s: %d files, replaced %v\n", rep.Verdict, rep.Files, rep.Replaced)
		for _, h := range rep.Hits {
			fmt.Fprintf(out, "hit %s: %d %s\n", h.File, h.Count, h.Class)
		}
		if rep.Verdict != "pass" {
			return 1
		}
	case "validate":
		bundle := fs.String("bundle", "", "bundle directory")
		results := fs.String("results", "", "results directory")
		dirty := fs.Bool("allow-dirty", false, "accept a bundle packed from an uncommitted tree")
		if fs.Parse(args[1:]) != nil || !need("bundle") {
			return 2
		}
		code := 0
		for _, c := range validate(validateConfig{bundle: *bundle, results: *results, allowDirty: *dirty}) {
			if c.err != nil {
				fmt.Fprintf(out, "fail %s: %v\n", c.name, c.err)
				code = 1
			} else {
				fmt.Fprintf(out, "pass %s\n", c.name)
			}
		}
		return code
	case "weights":
		dir := fs.String("dir", "", "checkpoint directory")
		o := fs.String("o", "", "output file; default standard output")
		if fs.Parse(args[1:]) != nil || !need("dir") {
			return 2
		}
		w, err := makeWeights(*dir)
		if err != nil {
			return fail(err)
		}
		data, _ := json.MarshalIndent(w, "", "  ")
		data = append(data, '\n')
		if *o == "" {
			out.Write(data)
		} else if err := os.WriteFile(*o, data, 0o644); err != nil {
			return fail(err)
		}
	default:
		fmt.Fprint(errout, usage)
		return 2
	}
	return 0
}
