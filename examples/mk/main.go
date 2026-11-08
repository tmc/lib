package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"sort"
	"text/tabwriter"
)

type subcmdFunc func(args []string, stdout, stderr io.Writer) error

var subcommands = map[string]subcmdFunc{}

func registerSubcommand(name string, fn subcmdFunc) {
	subcommands[name] = fn
}

func init() {
	registerSubcommand("inspect", runInspectCmd)
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		if err := printUsage(stderr); err != nil {
			return 2
		}
		return 2
	}

	sub := args[0]
	if sub == "-h" || sub == "-help" || sub == "--help" || sub == "help" {
		if err := printUsage(stdout); err != nil {
			return 1
		}
		return 0
	}

	fn, ok := subcommands[sub]
	if !ok {
		if _, err := fmt.Fprintf(stderr, "mk: unknown subcommand %q\n\n", sub); err != nil {
			return 2
		}
		if err := printUsage(stderr); err != nil {
			return 2
		}
		return 2
	}

	if err := fn(args[1:], stdout, stderr); err != nil {
		if _, werr := fmt.Fprintf(stderr, "mk %s: %v\n", sub, err); werr != nil {
			return 1
		}
		return 1
	}
	return 0
}

func printUsage(w io.Writer) error {
	names := make([]string, 0, len(subcommands))
	for k := range subcommands {
		names = append(names, k)
	}
	sort.Strings(names)

	if _, err := fmt.Fprintln(w, "Usage: mk <subcommand> [flags]"); err != nil {
		return err
	}
	if _, err := fmt.Fprintln(w, "\nSubcommands:"); err != nil {
		return err
	}
	descriptions := map[string]string{
		"inspect":   "Inspect topology structure, sharding, and HBM footprint",
		"quantize":  "Convert weights into block-scaled MXFP8 (E4M3 + UE8M0) shards",
		"resolve":   "Resolve checkpoint dialects into canonical tensor and slice bindings",
		"ir":        "Emit canonical model-agnostic subgraph IR records (.mkir JSONL)",
		"rewrite":   "Expand e-graph fusion, tiling, and launch geometry candidates (.mkcand JSONL)",
		"cost":      "Score and prune candidate kernels analytically across batch buckets",
		"bench":     "Compile, verify numerical/state contracts, and time survivors (.mkres JSONL)",
		"stat":      "Compare candidate benchmark runs across batch buckets (benchstat table)",
		"search":    "Run end-to-end synthetic workload search, verification, promotion, and rollback",
		"cache":     "Manage batch-bucketed executable cache and unified paged-FP8 radix KV cache",
		"plan":      "Synthesize an execution plan and e-graph schedule",
		"optimize":  "Run e-graph equality saturation, beam search, and .egbundle export",
		"compile":   "Lower a topology plan into a persistent megakernel artifact",
		"verify":    "Verify speculative draft/target acceptance and hybrid KV caches",
		"run":       "Execute prefill, decode, and speculative verification over a topology",
		"infer":     "Load a sharded checkpoint + tokenizer and run greedy or stochastic speculative inference",
		"disagg":    "Simulate disaggregated prefill-to-decode KV/tap handoff over NVLink or RDMA",
		"trace":     "Export Perfetto / Chrome Trace and roofline step telemetry",
		"serve":     "Run a continuous-batching inference server over a topology",
		"partition": "Run a tri-role (%smid train + serve + raycast) persistent megakernel and dashboard",
		"qualify":   "Execute numerical, performance, and hardware qualification gates",
	}
	for _, name := range names {
		desc := descriptions[name]
		if desc == "" {
			desc = "Run " + name + " subcommand"
		}
		if _, err := fmt.Fprintf(w, "  %-10s %s\n", name, desc); err != nil {
			return err
		}
	}
	return nil
}

// InspectOutput is the structured JSON payload emitted by `mk inspect -json`.
type InspectOutput struct {
	Topology        *Topology         `json:"topology"`
	Footprint       FootprintReport   `json:"footprint"`
	Matrix          []FootprintReport `json:"matrix,omitempty"`
	ExpectedTensors int               `json:"expected_tensors"`
}

func runInspectCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	fs.SetOutput(stderr)

	configPath := fs.String("config", "", "path to topology JSON or model config.json")
	preset := fs.String("preset", "small", "built-in structural preset: small, medium, or extended")
	epDegree := fs.Int("ep", 1, "expert parallel degree")
	epRank := fs.Int("ep-rank", 0, "expert parallel rank for tensor enumeration")
	dtypeFlag := fs.String("dtype", "", "override dtype (bf16, f32, fp8_e4m3, mxfp8)")
	batchSize := fs.Int("batch", 1, "batch size for KV cache footprint")
	seqLen := fs.Int("seq-len", 0, "sequence length for KV cache footprint (0 uses topology max_seq_len)")
	hbmGiB := fs.Float64("hbm-gib", 128.0, "per-rank HBM capacity budget in GiB")
	jsonOut := fs.Bool("json", false, "emit structured JSON report")

	if err := fs.Parse(args); err != nil {
		return err
	}

	topo, err := ResolveTopology(*configPath, *preset)
	if err != nil {
		return err
	}
	if *dtypeFlag != "" {
		dt, err := ParseDType(*dtypeFlag)
		if err != nil {
			return err
		}
		topo.DType = dt
		if dt == DTypeMXFP8 && topo.Quant == nil {
			topo.Quant = &QuantSpec{
				Method:      "mxfp8",
				BlockSize:   32,
				DataFormat:  "e4m3",
				ScaleFormat: "ue8m0",
			}
		}
	}
	if err := topo.Validate(); err != nil {
		return fmt.Errorf("validate topology: %w", err)
	}

	tensors, err := topo.ExpectedTensors(*epRank, *epDegree)
	if err != nil {
		return fmt.Errorf("expected tensors: %w", err)
	}

	budgetBytes := int64(*hbmGiB * float64(1<<30))
	primary := topo.EstimateFootprint(topo.DType, *epDegree, *batchSize, *seqLen, budgetBytes)

	// Build comparison matrix across (BF16, MXFP8) x (EP=1, EP=4 when compatible).
	var matrix []FootprintReport
	epCandidates := []int{1}
	if topo.MoE != nil && topo.MoE.NumExperts >= 4 && topo.MoE.NumExperts%4 == 0 {
		epCandidates = append(epCandidates, 4)
	}
	for _, dt := range []DType{DTypeBF16, DTypeMXFP8} {
		for _, ep := range epCandidates {
			matrix = append(matrix, topo.EstimateFootprint(dt, ep, *batchSize, *seqLen, budgetBytes))
		}
	}

	if *jsonOut {
		out := InspectOutput{
			Topology:        topo,
			Footprint:       primary,
			Matrix:          matrix,
			ExpectedTensors: len(tensors),
		}
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(out)
	}

	tw := tabwriter.NewWriter(stdout, 0, 4, 2, ' ', 0)
	if _, err := fmt.Fprintf(tw, "Topology:\tH=%d\tInter=%d\tLayers=%d (Sliding=%d, Full=%d)\n",
		topo.HiddenSize, topo.IntermediateSize, topo.NumLayers, topo.NumSlidingLayers(), topo.NumFullLayers()); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "Attention:\tQHeads=%d\tKVHeads=%d\tHeadDim=%d\tSlidingWin=%d\tGlobalEveryN=%d\n",
		topo.NumAttentionHeads, topo.NumKeyValueHeads, topo.HeadDim, topo.SlidingWindow, topo.GlobalAttnEveryN); err != nil {
		return err
	}
	if topo.MoE != nil {
		if _, err := fmt.Fprintf(tw, "MoE:\tExperts=%d\tTopK=%d\tShared=%d\tExpertInter=%d\tDensePrefix=%d\tScore=%s\n",
			topo.MoE.NumExperts, topo.MoE.TopK, topo.MoE.NumSharedExperts, topo.MoE.ExpertInterSize, topo.MoE.NumDensePrefix, topo.MoE.Score); err != nil {
			return err
		}
	}
	if topo.Draft != nil {
		if _, err := fmt.Fprintf(tw, "Draft:\tTokens=%d\tTapLayers=%v\tHidden=%d\tLayers=%d\n",
			topo.Draft.NumDraftTokens, topo.Draft.TapLayers, topo.Draft.HiddenSize, topo.Draft.NumLayers); err != nil {
			return err
		}
	}
	if _, err := fmt.Fprintf(tw, "Shard:\tEPRank=%d/%d\tExpectedTensors=%d\tDType=%s\n\n",
		*epRank, *epDegree, len(tensors), primary.DType); err != nil {
		return err
	}
	if _, err := fmt.Fprintln(tw, "DType\tEP\tTotalParams\tActiveParams\tWeights(GiB)\tScales(MiB)\tHybridKV(MiB)\tTotal/Rank(GiB)\tFitsHBM"); err != nil {
		return err
	}
	for _, rep := range matrix {
		if _, err := fmt.Fprintf(tw, "%s\t%d\t%.2fB\t%.2fB\t%.2f\t%.2f\t%.2f\t%.2f\t%v\n",
			rep.DType,
			rep.EPDegree,
			float64(rep.TotalParams)/1e9,
			float64(rep.ActiveParamsPerTok)/1e9,
			float64(rep.WeightBytesPerRank)/float64(1<<30),
			float64(rep.ScaleBytesPerRank)/float64(1<<20),
			float64(rep.KVCacheBytes)/float64(1<<20),
			float64(rep.TotalBytesPerRank)/float64(1<<30),
			rep.FitsInHBM,
		); err != nil {
			return err
		}
	}
	return tw.Flush()
}
