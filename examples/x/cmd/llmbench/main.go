// Command llmbench runs and judges paired latency comparisons between LLM
// engines at the llmbench timing boundary.
//
// Usage:
//
//	llmbench abba -spec SPEC.json -out DIR
//	llmbench compare [-floor F] DIR
//	llmbench floor DIR...
//	llmbench gate -ref REFDIR -logits FILE [-tokens FILE]
//
// abba starts one fresh process per slot of llmbench.Schedule(blocks),
// "ABBA" repeated, and writes each process's output under DIR/NN-NAME.
// SPEC names the two arms:
//
//	{
//	  "blocks": 6,
//	  "a": {"name": "luminal", "argv": ["inferbenchluminal", "-out", "{out}", "--", "..."]},
//	  "b": {"name": "mk", "argv": ["...", "{out}"]}
//	}
//
// blocks may be omitted, meaning llmbench.MinBlocks (6). Fewer blocks are
// refused: their bootstrap interval cannot reach the 95% coverage the
// verdict declares.
//
// Every "{out}" in argv becomes the process's output directory, where the
// command must write llmbench.json (an llmbench.Process). A slot whose
// llmbench.json already exists is not run again, so an interrupted
// comparison resumes. Arm A is the baseline. For an A/A comparison, give
// both arms the same command and different names.
//
// To hold a shared GPU lock only while a process runs, put the lock
// command at the front of argv; the ABBA order absorbs drift between
// processes.
//
// compare prints the TTFT and TPOT comparison of an abba directory. With
// -floor it also applies the beat rule: TPOT beats the floor and TTFT is
// not worse. floor prints the noise floor of one or more A/A directories.
//
// gate compares an engine's full-vocabulary logits (rows of little-endian
// float32, one per generated token) with a reference written by
// examples/nvidia/llama-infer/validation/ids_reference.py, under
// llmbench.LuminalTolerance. With -tokens (a JSON array) it also requires
// the generated tokens to match. It exits 1 if the gate fails.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"

	"github.com/tmc/lib/examples/internal/llmbench"
)

func usage() {
	fmt.Fprintln(os.Stderr, `usage:
	llmbench abba -spec SPEC.json -out DIR
	llmbench compare [-floor F] DIR
	llmbench floor DIR...
	llmbench gate -ref REFDIR -logits FILE [-tokens FILE]`)
	os.Exit(2)
}

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	var err error
	switch cmd, args := os.Args[1], os.Args[2:]; cmd {
	case "abba":
		err = abbaCmd(args)
	case "compare":
		err = compareCmd(args)
	case "floor":
		err = floorCmd(args)
	case "gate":
		err = gateCmd(args)
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "llmbench:", err)
		os.Exit(1)
	}
}

// A Spec describes an ABBA comparison.
type Spec struct {
	Blocks int `json:"blocks"`
	A      Arm `json:"a"`
	B      Arm `json:"b"`
}

// An Arm is the command that runs one fresh process of an engine.
type Arm struct {
	Name string   `json:"name"`
	Argv []string `json:"argv"`
}

func readSpec(name string) (*Spec, error) {
	b, err := os.ReadFile(name)
	if err != nil {
		return nil, err
	}
	var s Spec
	dec := json.NewDecoder(strings.NewReader(string(b)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&s); err != nil {
		return nil, fmt.Errorf("parse spec %s: %w", name, err)
	}
	if s.Blocks == 0 {
		s.Blocks = llmbench.MinBlocks
	}
	if s.Blocks < llmbench.MinBlocks {
		return nil, fmt.Errorf("spec %s: %d blocks can cover at most %.1f%%, below the %.0f%% interval; need at least %d",
			name, s.Blocks, 100*llmbench.AttainableCoverage(s.Blocks), 100*llmbench.Level, llmbench.MinBlocks)
	}
	for _, a := range []Arm{s.A, s.B} {
		if a.Name == "" || len(a.Argv) == 0 || strings.ContainsAny(a.Name, "/ ") {
			return nil, fmt.Errorf("spec %s: arm %q needs a name without slashes or spaces and an argv", name, a.Name)
		}
	}
	if s.A.Name == s.B.Name {
		return nil, fmt.Errorf("spec %s: both arms are named %q", name, s.A.Name)
	}
	return &s, nil
}

// slots returns the output directory of every process in schedule order.
func slots(s *Spec, dir string) (dirs []string, arms []Arm) {
	for i, c := range llmbench.Schedule(s.Blocks) {
		arm := s.A
		if c == 'B' {
			arm = s.B
		}
		dirs = append(dirs, filepath.Join(dir, fmt.Sprintf("%02d-%s", i, arm.Name)))
		arms = append(arms, arm)
	}
	return dirs, arms
}

func abbaCmd(args []string) error {
	fs := flag.NewFlagSet("abba", flag.ExitOnError)
	specFile := fs.String("spec", "", "comparison spec JSON")
	out := fs.String("out", "", "output directory")
	fs.Parse(args)
	if *specFile == "" || *out == "" || fs.NArg() != 0 {
		usage()
	}
	s, err := readSpec(*specFile)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	spec, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(*out, "spec.json"), append(spec, '\n'), 0o644); err != nil {
		return err
	}
	dirs, arms := slots(s, *out)
	for i, d := range dirs {
		if _, err := os.Stat(filepath.Join(d, llmbench.ProcessFile)); err == nil {
			fmt.Printf("%s: done\n", filepath.Base(d))
			continue
		}
		if err := runSlot(d, arms[i]); err != nil {
			return err
		}
		fmt.Printf("%s: ok\n", filepath.Base(d))
	}
	return compare(*out, -1)
}

func runSlot(dir string, arm Arm) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	argv := make([]string, len(arm.Argv))
	for i, a := range arm.Argv {
		argv[i] = strings.ReplaceAll(a, "{out}", dir)
	}
	log, err := os.Create(filepath.Join(dir, "arm.log"))
	if err != nil {
		return err
	}
	defer log.Close()
	cmd := exec.Command(argv[0], argv[1:]...)
	cmd.Stdout, cmd.Stderr = log, log
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("%s: %w (log in %s)", filepath.Base(dir), err, log.Name())
	}
	if _, err := os.Stat(filepath.Join(dir, llmbench.ProcessFile)); err != nil {
		return fmt.Errorf("%s: command exited without writing %s", filepath.Base(dir), llmbench.ProcessFile)
	}
	return nil
}

func readProcess(dir string) (*llmbench.Process, error) {
	f, err := os.Open(filepath.Join(dir, llmbench.ProcessFile))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	p, err := llmbench.ReadProcess(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", dir, err)
	}
	return p, nil
}

// A Summary is the TTFT and TPOT comparison of one abba directory.
type Summary struct {
	A, B string
	TTFT llmbench.Result
	TPOT llmbench.Result
}

func summarize(dir string) (*Summary, error) {
	b, err := os.ReadFile(filepath.Join(dir, "spec.json"))
	if err != nil {
		return nil, err
	}
	var s Spec
	if err := json.Unmarshal(b, &s); err != nil {
		return nil, fmt.Errorf("parse %s/spec.json: %w", dir, err)
	}
	dirs, arms := slots(&s, dir)
	var a, bb []*llmbench.Process
	var prompt, tokens []int
	for i, d := range dirs {
		p, err := readProcess(d)
		if err != nil {
			return nil, err
		}
		// Every process of both arms must see the same prompt and emit
		// the same tokens; otherwise their times measure different work.
		if i == 0 {
			prompt, tokens = p.Prompt, p.Warm[0].Tokens
		} else if !slices.Equal(p.Prompt, prompt) || !slices.Equal(p.Warm[0].Tokens, tokens) {
			return nil, fmt.Errorf("%s: prompt or generated tokens differ from %s", filepath.Base(d), filepath.Base(dirs[0]))
		}
		if arms[i].Name == s.A.Name {
			a = append(a, p)
		} else {
			bb = append(bb, p)
		}
	}
	ttft, err := llmbench.Compare(a, bb, (*llmbench.Process).TTFT)
	if err != nil {
		return nil, fmt.Errorf("ttft: %w", err)
	}
	tpot, err := llmbench.Compare(a, bb, (*llmbench.Process).TPOT)
	if err != nil {
		return nil, fmt.Errorf("tpot: %w", err)
	}
	return &Summary{A: s.A.Name, B: s.B.Name, TTFT: ttft, TPOT: tpot}, nil
}

// compare prints the summary of dir. A negative floor skips the verdict.
func compare(dir string, floor float64) error {
	s, err := summarize(dir)
	if err != nil {
		return err
	}
	fmt.Printf("baseline %s, candidate %s, %d blocks (at least %d for a %.0f%% interval)\n",
		s.A, s.B, s.TPOT.Blocks, llmbench.MinBlocks, 100*llmbench.Level)
	for _, m := range []struct {
		name string
		r    llmbench.Result
	}{{"ttft", s.TTFT}, {"tpot", s.TPOT}} {
		fmt.Printf("%s speedup %.4f [%.4f, %.4f] wins %d losses %d\n", m.name, m.r.Ratio, m.r.Interval.Lo, m.r.Interval.Hi, m.r.Wins, m.r.Losses)
	}
	if floor < 0 {
		return nil
	}
	beat := s.TPOT.Beats(floor) && s.TTFT.NotWorse(floor)
	fmt.Printf("floor %.4f: tpot beats %v, ttft not worse %v, verdict %s\n", floor, s.TPOT.Beats(floor), s.TTFT.NotWorse(floor), map[bool]string{true: "BEAT", false: "NOT BEAT"}[beat])
	return nil
}

func compareCmd(args []string) error {
	fs := flag.NewFlagSet("compare", flag.ExitOnError)
	floor := fs.Float64("floor", -1, "noise floor F from llmbench floor; negative skips the verdict")
	fs.Parse(args)
	if fs.NArg() != 1 {
		usage()
	}
	return compare(fs.Arg(0), *floor)
}

func floorCmd(args []string) error {
	if len(args) == 0 {
		usage()
	}
	var rs []llmbench.Result
	for _, dir := range args {
		s, err := summarize(dir)
		if err != nil {
			return err
		}
		rs = append(rs, s.TTFT, s.TPOT)
	}
	f, err := llmbench.Floor(rs...)
	if err != nil {
		return err
	}
	fmt.Printf("%.4f\n", f)
	return nil
}

func gateCmd(args []string) error {
	fs := flag.NewFlagSet("gate", flag.ExitOnError)
	ref := fs.String("ref", "", "reference directory from ids_reference.py")
	logits := fs.String("logits", "", "engine logits, little-endian float32 rows")
	tokensFile := fs.String("tokens", "", "engine generated tokens as a JSON array")
	fs.Parse(args)
	if *ref == "" || *logits == "" || fs.NArg() != 0 {
		usage()
	}
	var meta struct {
		Vocab int `json:"vocab"`
	}
	if err := readJSON(filepath.Join(*ref, "meta.json"), &meta); err != nil {
		return err
	}
	var refTokens struct {
		Generated []int `json:"generated"`
	}
	if err := readJSON(filepath.Join(*ref, "tokens.json"), &refTokens); err != nil {
		return err
	}
	want, err := readLogits(filepath.Join(*ref, "logits.f32"), meta.Vocab)
	if err != nil {
		return err
	}
	got, err := readLogits(*logits, meta.Vocab)
	if err != nil {
		return err
	}
	rep, err := llmbench.CompareLogits(want, got, llmbench.LuminalTolerance)
	if err != nil {
		return err
	}
	fmt.Printf("rows %d, max abs %.6g, max tolerance ratio %.4f\n", rep.Rows, rep.MaxAbs, rep.MaxRatio)
	ok := rep.OK()
	if !ok {
		fmt.Printf("FAIL: row %d column %d over tolerance\n", rep.FirstFail[0], rep.FirstFail[1])
	}
	if *tokensFile != "" {
		var toks []int
		if err := readJSON(*tokensFile, &toks); err != nil {
			return err
		}
		if !slices.Equal(toks, refTokens.Generated) {
			ok = false
			fmt.Println("FAIL: generated tokens differ from the reference")
		}
	}
	if !ok {
		return errors.New("gate failed")
	}
	fmt.Println("PASS")
	return nil
}

func readJSON(name string, v any) error {
	b, err := os.ReadFile(name)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("parse %s: %w", name, err)
	}
	return nil
}

func readLogits(name string, vocab int) ([][]float32, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return llmbench.ReadLogits(f, vocab)
}
