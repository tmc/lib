// Command pdsim evaluates static, reactive, and predictive prefill/decode
// separation policies across GPU green-context SM splits, multi-GPU node roles,
// and fleet pools.
package main

import (
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"time"

	"github.com/tmc/lib/examples/internal/pdcost"
	"github.com/tmc/lib/examples/internal/pdsim"
)

func main() {
	var (
		measuredConfig  = flag.String("cost-config", "", "selected model config.json; its bytes bind measured costs")
		allowSynthetic  = flag.Bool("allow-synthetic", false, "explicitly allow and label synthetic step-cost input")
		measuredPath    = flag.String("measured-cost-model", "", "optional pdcost JSON for the active workload")
		measuredContext = flag.Int("cost-context", -1, "fixed context tokens required by -measured-cost-model")
		mode            = flag.String("mode", "sweep", "execution mode: calibrate, eval, or sweep")
		costModelPath   = flag.String("cost-model", "", "optional path to JSON cost model (defaults to calibrated L4 Llama-3.2-1B)")
		saveModelPath   = flag.String("save-cost-model", "", "optional path to write the active JSON cost model")
		levelStr        = flag.String("level", "gpu", "actuator level for -mode=eval: gpu, node, or fleet")
		workload        = flag.String("workload", "var", "workload for -mode=eval: var, fixed, bursty, or poisson")
		concurrency     = flag.Int("c", 16, "closed-loop concurrency for var/fixed")
		rate            = flag.Float64("rate", 14.0, "base arrival rate (req/s) for poisson/bursty")
		burstRate       = flag.Float64("burst-rate", 28.0, "burst arrival rate (req/s) for bursty")
	)
	flag.Parse()

	model := pdsim.DefaultL4Llama1BCostModel()
	if *costModelPath != "" {
		loaded, err := pdsim.LoadCostModel(*costModelPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "pdsim: %v\n", err)
			os.Exit(1)
		}
		model = loaded
	}
	if *measuredPath != "" {
		shape, err := readCostShape(*measuredConfig, model.Provenance.Model, model.Provenance.DType)
		if err != nil {
			fmt.Fprintf(os.Stderr, "pdsim: %v\n", err)
			os.Exit(1)
		}
		loaded, err := pdsim.LoadMeasuredCostModel(*measuredPath, model, shape, *measuredContext, pdsim.MeasuredCostOptions{AllowSynthetic: *allowSynthetic})
		if err != nil {
			fmt.Fprintf(os.Stderr, "pdsim: %v\n", err)
			os.Exit(1)
		}
		model = loaded
		maxRows := model.DecodeCurve[len(model.DecodeCurve)-1].Batch
		if *concurrency < 1 || *concurrency > maxRows {
			fmt.Fprintf(os.Stderr, "pdsim: concurrency %d exceeds fitted range 1..%d\n", *concurrency, maxRows)
			os.Exit(1)
		}
		fmt.Printf("Step-cost input evidence: %s\n", model.Provenance.StepFit.Kind)
	}
	if *saveModelPath != "" {
		if err := pdsim.SaveCostModel(*saveModelPath, model); err != nil {
			fmt.Fprintf(os.Stderr, "pdsim: %v\n", err)
			os.Exit(1)
		}
	}

	switch *mode {
	case "calibrate":
		pts := pdsim.RunCalibration(model)
		fmt.Print(pdsim.FormatCalibrationTable(pts))
		if err := checkCalibration(pts); err != nil {
			fmt.Fprintf(os.Stderr, "pdsim: %v\n", err)
			os.Exit(1)
		}
	case "eval":
		lvl, err := pdsim.ParseActuatorLevel(*levelStr)
		if err != nil {
			fmt.Fprintf(os.Stderr, "pdsim: %v\n", err)
			os.Exit(1)
		}
		runEval(model, lvl, *workload, *concurrency, *rate, *burstRate)
	case "sweep":
		runFullSweep(model)
	default:
		fmt.Fprintf(os.Stderr, "pdsim: unknown -mode %q (want calibrate, eval, or sweep)\n", *mode)
		os.Exit(2)
	}
}

func policiesForLevel(lvl pdsim.ActuatorLevel) []pdsim.Policy {
	switch lvl {
	case pdsim.LevelGPU:
		return []pdsim.Policy{
			pdsim.NewStaticMixedPolicy(),
			pdsim.NewStaticGreenSplitPolicy(16),
			pdsim.NewStaticGreenSplitPolicy(24),
			pdsim.NewReactivePolicy(),
			pdsim.NewPredictivePolicy(pdsim.NewFixedMeanPredictor(144)),
			pdsim.NewPredictivePolicy(pdsim.NewNoisyOraclePredictor(0.25, 1)),
			pdsim.NewPredictivePolicy(pdsim.NewOraclePredictor()),
		}
	case pdsim.LevelNode:
		return []pdsim.Policy{
			pdsim.NewStaticMixedPolicy(),
			pdsim.NewStaticRoleSplitPolicy(1, 1, 0),
			pdsim.NewReactivePolicy(),
			pdsim.NewPredictivePolicy(pdsim.NewFixedMeanPredictor(144)),
			pdsim.NewPredictivePolicy(pdsim.NewNoisyOraclePredictor(0.25, 1)),
			pdsim.NewPredictivePolicy(pdsim.NewOraclePredictor()),
		}
	default:
		return []pdsim.Policy{
			pdsim.NewStaticMixedPolicy(),
			pdsim.NewStaticRoleSplitPolicy(2, 2, 0),
			pdsim.NewStaticRoleSplitPolicy(1, 3, 0),
			pdsim.NewReactivePolicy(),
			pdsim.NewPredictivePolicy(pdsim.NewFixedMeanPredictor(144)),
			pdsim.NewPredictivePolicy(pdsim.NewNoisyOraclePredictor(0.25, 1)),
			pdsim.NewPredictivePolicy(pdsim.NewOraclePredictor()),
		}
	}
}

func printMetricsTable(title string, rows []pdsim.SimMetrics) {
	fmt.Printf("### %s\n\n", title)
	fmt.Println("| Policy | Level | GPUs | tok/s | TTFT p50/p95/p99 (ms) | ITL p50/p95/p99 (ms) | SLO Good% | Strict ITL<=35ms% | Goodput tok/s | Reconfigs (stall ms) | KV Xfer ms |")
	fmt.Println("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
	for _, m := range rows {
		fmt.Printf("| `%s` | `%s` | %d | %.1f | %.1f / %.1f / %.1f | %.1f / %.1f / %.1f | %.1f%% | %.1f%% | %.1f | %d (%.1f) | %.1f |\n",
			m.PolicyName, m.Level, m.NumGPUs,
			m.ThroughputTokPerSec,
			m.TTFTP50MS, m.TTFTP95MS, m.TTFTP99MS,
			m.ITLP50MS, m.ITLP95MS, m.ITLP99MS,
			m.GoodFrac*100, m.StrictGoodFrac*100,
			m.GoodputTokPerSec,
			m.ReconfigCount, m.ReconfigStallMS,
			m.KVTransferTotalMS,
		)
	}
	fmt.Println()
}

func runEval(model *pdsim.CostModel, lvl pdsim.ActuatorLevel, workload string, c int, rate, burstRate float64) {
	cfg := pdsim.DefaultSimConfig(model, lvl, 0)
	pols := policiesForLevel(lvl)
	var rows []pdsim.SimMetrics
	for _, pol := range pols {
		var m pdsim.SimMetrics
		switch workload {
		case "var":
			pt := 0
			if c == 16 {
				pt = 1
			} else if c >= 64 {
				pt = 2
			}
			m = pdsim.RunClosedLoop(cfg, pol, pdsim.VarWorkloadPointSet(1, pt), c)
		case "fixed":
			pt := 0
			if c == 16 {
				pt = 1
			} else if c >= 64 {
				pt = 2
			}
			m = pdsim.RunClosedLoop(cfg, pol, pdsim.FixedWorkloadPointSet(1, pt), c)
		case "poisson":
			reqs := pdsim.GeneratePoisson(1, rate, 128, pdsim.UniformDist(200, 400), pdsim.UniformDist(32, 256))
			m = pdsim.RunOpenLoop(cfg, pol, reqs)
		case "bursty":
			reqs := pdsim.GenerateBursty(1, rate, burstRate, 1200*time.Millisecond, 5*time.Second, 128,
				pdsim.UniformDist(200, 400), pdsim.UniformDist(32, 256))
			m = pdsim.RunOpenLoop(cfg, pol, reqs)
		default:
			fmt.Fprintf(os.Stderr, "unknown workload %q\n", workload)
			os.Exit(2)
		}
		rows = append(rows, m)
	}
	printMetricsTable(fmt.Sprintf("Evaluation: level=%s workload=%s c=%d", lvl, workload, c), rows)
}

func runFullSweep(model *pdsim.CostModel) {
	fmt.Println("## 1. Baseline Calibration Table (NVIDIA L4, Llama-3.2-1B bf16, commit 30701de16)")
	fmt.Println()
	fmt.Print(pdsim.FormatCalibrationTable(pdsim.RunCalibration(model)))
	fmt.Println()

	// Closed-loop c=4, 16, 64 on LevelGPU (1x L4) for var and fixed.
	for _, wl := range []string{"var", "fixed"} {
		for _, c := range []int{4, 16, 64} {
			runEval(model, pdsim.LevelGPU, wl, c, 0, 0)
		}
	}

	// Open-loop Bursty across all 3 levels (LevelGPU 1xL4, LevelNode 2xL4, LevelFleet 4xL4).
	for _, lvl := range []pdsim.ActuatorLevel{pdsim.LevelGPU, pdsim.LevelNode, pdsim.LevelFleet} {
		rBase, rBurst := 3.0, 24.0
		if lvl == pdsim.LevelNode {
			rBase, rBurst = 5.0, 36.0
		} else if lvl == pdsim.LevelFleet {
			rBase, rBurst = 10.0, 64.0
		}
		runEval(model, lvl, "bursty", 0, rBase, rBurst)
	}

	// Closed-loop c=16 and c=64 on LevelNode (2xL4) and LevelFleet (4xL4).
	for _, lvl := range []pdsim.ActuatorLevel{pdsim.LevelNode, pdsim.LevelFleet} {
		for _, c := range []int{16, 64} {
			runEval(model, lvl, "var", c, 0, 0)
		}
	}

	// Model-size scaling sweep (1B vs 3B vs 8B vs 70B equivalent compute/KV scale).
	fmt.Println("## 2. Model Size Scaling Sweep (Closed-Loop var c=16 on 1xGPU and 2xGPU Node)")
	fmt.Println()
	scales := []struct {
		name         string
		computeScale float64
		kvScale      float64
	}{
		{"Llama-3.2-1B (1x)", 1.0, 1.0},
		{"Llama-3.2-3B (2.6x compute, 2.5x KV)", 2.6, 2.5},
		{"Llama-3.1-8B (6.5x compute, 4.0x KV)", 6.5, 4.0},
	}
	for _, sc := range scales {
		scaled := model.ScaleModel(sc.name, sc.computeScale, sc.kvScale)
		// Scale SLO proportionally to pure-decode step time so strict ITL reflects ~2.5x pure decode step.
		pureD16 := scaled.PureDecodeMS(16)
		slo := pdsim.SLOConfig{
			TTFTMax: time.Duration(1000*sc.computeScale) * time.Millisecond,
			TPOTMax: time.Duration(100*sc.computeScale) * time.Millisecond,
			ITLMax:  pdsim.DurationFromMS(pureD16 * 2.2),
		}
		for _, lvl := range []pdsim.ActuatorLevel{pdsim.LevelGPU, pdsim.LevelNode} {
			cfg := pdsim.DefaultSimConfig(scaled, lvl, 0)
			cfg.SLO = slo
			reqs := pdsim.VarWorkloadPointSet(1, 1)
			var rows []pdsim.SimMetrics
			for _, pol := range policiesForLevel(lvl) {
				rows = append(rows, pdsim.RunClosedLoop(cfg, pol, reqs, 16))
			}
			printMetricsTable(fmt.Sprintf("Model Scale: %s — level=%s var c=16 (ITL target <= %.1f ms)", sc.name, lvl, pureD16*2.2), rows)
		}
	}
}

func readCostShape(path, model, dtype string) (pdcost.Shape, error) {
	var shape pdcost.Shape
	if path == "" {
		return shape, fmt.Errorf("-cost-config is required for measured costs")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return shape, fmt.Errorf("read model config: %w", err)
	}
	var config struct {
		Layers  int `json:"num_hidden_layers"`
		KVHeads int `json:"num_key_value_heads"`
		Heads   int `json:"num_attention_heads"`
		Hidden  int `json:"hidden_size"`
		HeadDim int `json:"head_dim"`
	}
	if err := json.Unmarshal(data, &config); err != nil {
		return shape, fmt.Errorf("parse model config: %w", err)
	}
	if config.HeadDim == 0 && config.Heads > 0 && config.Hidden%config.Heads == 0 {
		config.HeadDim = config.Hidden / config.Heads
	}
	if config.Layers <= 0 || config.KVHeads <= 0 || config.HeadDim <= 0 {
		return shape, fmt.Errorf("model config lacks required shape")
	}
	sum := sha256.Sum256(data)
	return pdcost.Shape{ConfigSHA256: fmt.Sprintf("%x", sum), Model: model, DType: dtype, Layers: config.Layers, KVHeads: config.KVHeads, HeadDim: config.HeadDim, ElementBytes: 2}, nil
}

func checkCalibration(points []pdsim.CalibrationPoint) error {
	if len(points) == 0 {
		return fmt.Errorf("no calibration points")
	}
	for _, point := range points {
		if point.MeasuredTokPerSec <= 0 {
			return fmt.Errorf("unmeasured calibration throughput")
		}
		throughputError := math.Abs(point.Simulated.ThroughputTokPerSec-point.MeasuredTokPerSec) / point.MeasuredTokPerSec * 100
		if math.IsNaN(throughputError) || math.IsInf(throughputError, 0) || math.IsNaN(point.MaxRelativeErrorPct) || math.IsInf(point.MaxRelativeErrorPct, 0) || throughputError > 2 || point.MaxRelativeErrorPct > 15 {
			return fmt.Errorf("%s c=%d exceeds calibration tolerance (throughput %.3g%%, maximum %.3g%%)", point.Workload, point.Concurrency, throughputError, point.MaxRelativeErrorPct)
		}
	}
	return nil
}
