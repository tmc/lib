package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"path/filepath"
	"regexp"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

var litmusArch = regexp.MustCompile(`^sm_[0-9]{2,3}[af]?$`)

type litmusEntry struct {
	Family           string              `json:"family"`
	Seed             uint64              `json:"seed"`
	Target           string              `json:"target"`
	File             string              `json:"file"`
	LaunchShape      ptxast.LitmusShape  `json:"launch_shape"`
	InitialState     map[string][]uint32 `json:"initial_state"`
	ObservationSlots []string            `json:"observation_slots"`
	Oracle           string              `json:"oracle"`
	PTXDigest        string              `json:"ptx_digest"`
	ProtocolValid    bool                `json:"protocol_valid"`
}

type litmusManifest struct {
	Seed              int64         `json:"seed"`
	Target            string        `json:"target"`
	Cases             []litmusEntry `json:"cases"`
	HostAuditFailures []string      `json:"host_audit_failures"`
}

func runLitmus(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("cudavet litmus", flag.ContinueOnError)
	fs.SetOutput(stderr)
	family := fs.String("family", "all", "all, relaxed_flag_poll, mbarrier, clc, or tcgen05")
	seed := fs.Int64("seed", 1, "corpus seed")
	count := fs.Int("count", 4, "cases per family")
	arch := fs.String("arch", "sm_103a", "PTX target")
	out := fs.String("out", "", "directory for PTX files and manifest")
	asJSON := fs.Bool("json", false, "write the JSON manifest to stdout")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	fail := func(err error) int { fmt.Fprintf(stderr, "cudavet litmus: %v\n", err); return 2 }
	if fs.NArg() != 0 || *count < 1 || !litmusArch.MatchString(*arch) {
		return fail(errors.New("expected positive -count, an sm_ target, and no positional arguments"))
	}
	families := []string{"relaxed_flag_poll", "mbarrier", "clc", "tcgen05"}
	found := *family == "all"
	for _, f := range families {
		found = found || f == *family
	}
	if !found {
		return fail(fmt.Errorf("unknown family %q", *family))
	}
	m := litmusManifest{Seed: *seed, Target: *arch, Cases: []litmusEntry{}, HostAuditFailures: []string{}}
	var programs []string
	for index, f := range families {
		if *family != "all" && *family != f {
			continue
		}
		rng := rand.New(rand.NewPCG(uint64(*seed), uint64(index)))
		for i := 0; i < *count; i++ {
			caseSeed := rng.Uint64()&^3 | uint64(index)
			if f == "mbarrier" && i == 0 {
				// The first barrier case is the unmutated protocol.
				caseSeed &^= 3 << 16
			}
			c, err := ptxast.ReplayLitmus(caseSeed)
			if err == nil {
				var ast *ptxast.Module
				ast, err = ptxast.Parse([]byte(c.PTX))
				if err == nil {
					for _, d := range ast.Decls {
						if target, ok := d.(*ptxast.Target); ok {
							target.Names[0] = *arch
						}
					}
					c.PTX, err = kernelfuzz.CheckPTXRoundTrip(ast)
				}
			}
			if err != nil {
				m.HostAuditFailures = append(m.HostAuditFailures, fmt.Sprintf("%s/%d: %v", f, i, err))
				continue
			}
			file := fmt.Sprintf("%s-%04d.ptx", f, i)
			m.Cases = append(m.Cases, litmusEntry{
				Family: c.Family, Seed: c.Seed, Target: *arch, File: file, LaunchShape: c.LaunchShape,
				InitialState: c.InitialState, ObservationSlots: c.ObservationSlots, Oracle: c.Oracle,
				PTXDigest: contract.SHA256Hex([]byte(c.PTX)), ProtocolValid: c.ProtocolValid,
			})
			programs = append(programs, c.PTX)
		}
	}
	if *out != "" && len(m.HostAuditFailures) == 0 {
		if err := os.MkdirAll(*out, 0o755); err != nil {
			return fail(err)
		}
		for i, c := range m.Cases {
			if err := os.WriteFile(filepath.Join(*out, c.File), []byte(programs[i]), 0o644); err != nil {
				return fail(err)
			}
		}
		b, err := json.MarshalIndent(m, "", "  ")
		if err != nil {
			return fail(err)
		}
		if err := os.WriteFile(filepath.Join(*out, "manifest.json"), append(b, '\n'), 0o644); err != nil {
			return fail(err)
		}
	}
	if *asJSON {
		if err := json.NewEncoder(stdout).Encode(m); err != nil {
			return fail(err)
		}
	} else {
		if _, err := fmt.Fprintf(stdout, "%d PTX cases, %d host audit failures\n", len(m.Cases), len(m.HostAuditFailures)); err != nil {
			return fail(err)
		}
		for _, diagnostic := range m.HostAuditFailures {
			fmt.Fprintln(stderr, diagnostic)
		}
	}
	if len(m.HostAuditFailures) != 0 {
		return 1
	}
	return 0
}
