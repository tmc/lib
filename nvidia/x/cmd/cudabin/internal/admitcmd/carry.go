package admitcmd

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os/exec"
	"slices"
	"strings"
)

// A commit is one commit of a range, as carry compares it.
type commit struct {
	hash, subject, patchID string
	// lines are the patch's changed lines, each prefixed with its file
	// and its + or -.
	lines []string
}

// A carried pairs a measured commit with the landed commit that carries
// it. landed is nil when no landed commit does.
type carried struct {
	measured *commit
	landed   *commit
	exact    bool // same patch-id
	// onlyMeasured and onlyLanded are the changed lines one patch has
	// and the other does not.
	onlyMeasured, onlyLanded []string
}

// matchCarry pairs each measured commit with a landed one: first by
// patch-id, then by subject. A landed commit is used once.
func matchCarry(measured, landed []*commit) []carried {
	used := make([]bool, len(landed))
	find := func(same func(*commit) bool) *commit {
		for i, l := range landed {
			if !used[i] && same(l) {
				used[i] = true
				return l
			}
		}
		return nil
	}
	out := make([]carried, len(measured))
	for i, m := range measured {
		out[i].measured = m
		if l := find(func(l *commit) bool { return l.patchID == m.patchID }); l != nil {
			out[i].landed, out[i].exact = l, true
		}
	}
	for i, m := range measured {
		if out[i].landed != nil {
			continue
		}
		if l := find(func(l *commit) bool { return l.subject == m.subject }); l != nil {
			out[i].landed = l
			out[i].onlyMeasured = missing(m.lines, l.lines)
			out[i].onlyLanded = missing(l.lines, m.lines)
		}
	}
	return out
}

// missing returns the lines of a not in b, counting repeats.
func missing(a, b []string) []string {
	left := make(map[string]int)
	for _, s := range b {
		left[s]++
	}
	var out []string
	for _, s := range a {
		if left[s] > 0 {
			left[s]--
			continue
		}
		out = append(out, s)
	}
	return out
}

// changedLines returns the changed lines of a unified diff, each prefixed
// with the file it is in.
func changedLines(diff []byte) []string {
	var lines []string
	var file string
	for _, l := range strings.Split(string(diff), "\n") {
		switch {
		case strings.HasPrefix(l, "diff --git "):
			file = l[strings.LastIndex(l, " b/")+3:]
		case strings.HasPrefix(l, "+++ "), strings.HasPrefix(l, "--- "):
		case strings.HasPrefix(l, "+"), strings.HasPrefix(l, "-"):
			lines = append(lines, file+": "+l)
		}
	}
	return lines
}

func git(ctx context.Context, repo string, stdin []byte, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, "git", append([]string{"-C", repo}, args...)...)
	if stdin != nil {
		cmd.Stdin = bytes.NewReader(stdin)
	}
	out, err := cmd.Output()
	if err != nil {
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			return nil, fmt.Errorf("git %s: %w: %s", strings.Join(args, " "), err, bytes.TrimSpace(ee.Stderr))
		}
		return nil, fmt.Errorf("git %s: %w", strings.Join(args, " "), err)
	}
	return out, nil
}

// commits returns the commits of the range rev, oldest first.
func commits(ctx context.Context, repo, rev string) ([]*commit, error) {
	if !strings.Contains(rev, "..") {
		return nil, fmt.Errorf("range %q is not A..B", rev)
	}
	out, err := git(ctx, repo, nil, "rev-list", "--reverse", "--no-merges", rev)
	if err != nil {
		return nil, err
	}
	var cs []*commit
	for _, h := range strings.Fields(string(out)) {
		patch, err := git(ctx, repo, nil, "show", "--format=%s", h)
		if err != nil {
			return nil, err
		}
		subject, diff, _ := bytes.Cut(patch, []byte("\n"))
		id, err := git(ctx, repo, diff, "patch-id", "--stable")
		if err != nil {
			return nil, err
		}
		c := &commit{hash: h, subject: string(subject), lines: changedLines(diff)}
		if f := strings.Fields(string(id)); len(f) > 0 {
			c.patchID = f[0]
		} else {
			c.patchID = "empty:" + h
		}
		cs = append(cs, c)
	}
	if len(cs) == 0 {
		return nil, fmt.Errorf("range %s has no commits", rev)
	}
	return cs, nil
}

// carry reports whether the landed range carries the measured one.
func carry(ctx context.Context, args []string, stdout, stderr io.Writer) (int, error) {
	fs := flag.NewFlagSet("admit carry", flag.ContinueOnError)
	fs.SetOutput(stderr)
	repo := fs.String("repo", ".", "repository holding both ranges")
	measuredRev := fs.String("measured", "", "range the evidence was measured on, A..B")
	landedRev := fs.String("landed", "", "range that landed, C..D")
	if err := fs.Parse(args); err != nil {
		return 1, err
	}
	if *measuredRev == "" || *landedRev == "" || fs.NArg() != 0 {
		return 1, errors.New("usage: admit carry [-repo dir] -measured A..B -landed C..D")
	}
	measured, err := commits(ctx, *repo, *measuredRev)
	if err != nil {
		return 1, err
	}
	landed, err := commits(ctx, *repo, *landedRev)
	if err != nil {
		return 1, err
	}
	pairs := matchCarry(measured, landed)
	short := func(h string) string { return h[:min(len(h), 12)] }
	equal := 0
	for _, p := range pairs {
		m := p.measured
		switch {
		case p.landed == nil:
			fmt.Fprintf(stdout, "missing %s %s\n", short(m.hash), m.subject)
		case p.exact:
			equal++
			fmt.Fprintf(stdout, "equal   %s %s %s\n", short(m.hash), short(p.landed.hash), m.subject)
		default:
			fmt.Fprintf(stdout, "differs %s %s %s\n", short(m.hash), short(p.landed.hash), m.subject)
			for _, l := range p.onlyMeasured {
				fmt.Fprintf(stdout, "\tmeasured only %s\n", l)
			}
			for _, l := range p.onlyLanded {
				fmt.Fprintf(stdout, "\tlanded only   %s\n", l)
			}
		}
	}
	for _, l := range landed {
		if !slices.ContainsFunc(pairs, func(p carried) bool { return p.landed == l }) {
			fmt.Fprintf(stdout, "extra   %s %s\n", short(l.hash), l.subject)
		}
	}
	fmt.Fprintf(stdout, "%d of %d measured commits carried exactly\n", equal, len(measured))
	if equal != len(measured) {
		return 1, nil
	}
	return 0, nil
}
