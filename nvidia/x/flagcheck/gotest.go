package flagcheck

import (
	"context"
	"fmt"
	"slices"
	"strings"
)

// goTestFlags are the flags go test parses itself, its own and the build
// flags, with whether each is a boolean. go test keeps them wherever they
// appear before -args.
var goTestFlags = map[string]bool{
	// go test's own.
	"c": true, "exec": false, "json": true, "o": false,
	// Build flags.
	"C": false, "a": true, "n": true, "p": false, "race": true, "msan": true, "asan": true,
	"cover": true, "covermode": false, "coverpkg": false, "v": true, "work": true, "x": true,
	"asmflags": false, "buildmode": false, "buildvcs": false, "compiler": false,
	"gccgoflags": false, "gcflags": false, "installsuffix": false, "ldflags": false,
	"linkshared": true, "mod": false, "modcacherw": true, "modfile": false, "overlay": false,
	"pgo": false, "pkgdir": false, "tags": false, "trimpath": true, "toolexec": false,
	// Test flags, which go test also passes to the binary as -test.name.
	"artifacts": true, "bench": false, "benchmem": true, "benchtime": false,
	"blockprofile": false, "blockprofilerate": false, "count": false, "coverprofile": false,
	"cpu": false, "cpuprofile": false, "failfast": true, "fullpath": true, "fuzz": false,
	"fuzzcachedir": false, "fuzzminimizetime": false, "fuzztime": false, "list": false,
	"memprofile": false, "memprofilerate": false, "mutexprofile": false,
	"mutexprofilefraction": false, "outputdir": false, "parallel": false, "run": false,
	"short": true, "shuffle": false, "skip": false, "timeout": false, "trace": false, "vet": false,
}

// A GoTest is a go test command line split as go test splits it.
type GoTest struct {
	Flags    []string // go test's own, build and test flags, with their values
	Packages []string // the package list
	Binary   []string // flags after the package list that go test passes to every test binary
	Args     []string // everything after -args
	Tags     string   // the -tags value, if any
	Dir      string   // the -C value, if any
}

// A Problem is a flag a command line uses wrongly.
type Problem struct {
	Flag    string // the argument, such as -update
	Package string // the package whose binary rejects it, if any
	Reason  string
}

func (p Problem) String() string {
	if p.Package != "" {
		return fmt.Sprintf("%s: %s: %s", p.Package, p.Flag, p.Reason)
	}
	return fmt.Sprintf("%s: %s", p.Flag, p.Reason)
}

// flagName returns the name of a flag argument such as -x, --x or -x=v,
// whether it carries its value, and false if arg is not a flag.
func flagName(arg string) (name string, hasValue, ok bool) {
	if len(arg) < 2 || arg[0] != '-' || arg == "--" {
		return "", false, false
	}
	name = strings.TrimPrefix(arg[1:], "-")
	name, _, hasValue = strings.Cut(name, "=")
	return name, hasValue, name != ""
}

// ParseGoTest splits args, the arguments after "go test", and reports the
// flags placed where go test fails on them: an unknown flag before the
// package list, which go test reads as a path.
func ParseGoTest(args []string) (GoTest, []Problem) {
	var g GoTest
	var probs []Problem
	setValue := func(name, v string) {
		switch name {
		case "tags":
			g.Tags = v
		case "C":
			g.Dir = v
		}
	}
	afterPackages := false
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "-args" || a == "--args" {
			g.Args = args[i+1:]
			break
		}
		name, hasValue, isFlag := flagName(a)
		if !isFlag {
			// The package list ends at the first flag after it; a later
			// word is a flag's value or an argument for the binaries.
			if afterPackages {
				g.Binary = append(g.Binary, a)
			} else {
				g.Packages = append(g.Packages, a)
			}
			continue
		}
		afterPackages = len(g.Packages) > 0
		short := strings.TrimPrefix(name, "test.")
		isBool, known := goTestFlags[short]
		if !known {
			if len(g.Packages) == 0 {
				probs = append(probs, Problem{Flag: a, Reason: "unknown to go test before the package list, where go test cannot parse it; move it after the packages or after -args"})
			}
			g.Binary = append(g.Binary, a)
			continue
		}
		g.Flags = append(g.Flags, a)
		switch {
		case hasValue:
			_, v, _ := strings.Cut(a, "=")
			setValue(short, v)
		case !isBool && i+1 < len(args):
			i++
			g.Flags = append(g.Flags, args[i])
			setValue(short, args[i])
		}
	}
	return g, probs
}

// CheckArgs reports the flags in args that s does not define. A value
// following a non-boolean flag is skipped, and so is everything after the
// first argument that is not a flag, or after "--", where a flag package
// stops parsing.
func CheckArgs(s Set, args []string) []Problem {
	var probs []Problem
	for i := 0; i < len(args); i++ {
		name, hasValue, ok := flagName(args[i])
		if !ok {
			return probs
		}
		isBool, defined := s[name]
		if !defined {
			if name == "h" || name == "help" {
				continue
			}
			probs = append(probs, Problem{Flag: args[i], Reason: "flag provided but not defined"})
			continue
		}
		if !isBool && !hasValue {
			i++
		}
	}
	return probs
}

// CheckGoTest checks a go test command line, the arguments after "go
// test", run in t.Dir: the placements [ParseGoTest] reports, then the flags
// go test passes to each package's test binary against that binary's flags.
// A package flag go test takes for itself, such as -n or -v, is reported
// unless it follows -args. Packages are resolved with t, and the line's
// -tags and -C apply.
func CheckGoTest(ctx context.Context, t Target, args []string) ([]Problem, error) {
	g, probs := ParseGoTest(args)
	if len(g.Packages) == 0 {
		g.Packages = []string{"."}
	}
	if g.Tags != "" {
		t.Tags = g.Tags
	}
	if g.Dir != "" {
		t.Dir = joinDir(t.Dir, g.Dir)
	}
	sets := make(map[string]Set)
	for _, p := range g.Packages {
		m, err := Load(ctx, t, Test, p)
		if err != nil {
			return probs, err
		}
		for k, v := range m {
			sets[k] = v
		}
	}
	pkgs := make([]string, 0, len(sets))
	for k := range sets {
		pkgs = append(pkgs, k)
	}
	slices.Sort(pkgs)
	for _, pkg := range pkgs {
		s := sets[pkg]
		for _, p := range slices.Concat(CheckArgs(s, g.Binary), CheckArgs(s, g.Args)) {
			p.Package = pkg
			probs = append(probs, p)
		}
		for i := range g.Flags {
			name, _, ok := flagName(g.Flags[i])
			if !ok {
				continue
			}
			if _, mine := s[name]; mine && !strings.HasPrefix(name, "test.") {
				probs = append(probs, Problem{Flag: g.Flags[i], Package: pkg,
					Reason: "the package defines this flag, but go test takes it as its own; pass it after -args"})
			}
		}
	}
	return probs, nil
}

func joinDir(dir, rel string) string {
	if strings.HasPrefix(rel, "/") || dir == "" {
		return rel
	}
	return dir + "/" + rel
}
