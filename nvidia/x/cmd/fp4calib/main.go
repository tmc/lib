// SPDX-License-Identifier: Apache-2.0

// Command fp4calib runs NVFP4 and INT4 post-training weight calibration,
// teacher-forced perplexity/KL evaluation, ModelOpt safetensors export, and
// analytical VRAM reporting.
//
// Usage:
//
//	fp4calib -mode demo -out DIR [-seed 42] [-n-seqs 100]
//	fp4calib -mode export -in MODEL.safetensors -out DIR [-method mse] [-format nvfp4] [-stats STATS.json] [-prefix PREFIX]
//	fp4calib -mode report -in REPORT.json|MODEL.safetensors [-out DIR] [-method mse] [-format nvfp4]
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	"github.com/tmc/lib/nvidia/x/nn/quant/calibrate"
)

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintf(os.Stderr, "fp4calib: %v\n", err)
		os.Exit(1)
	}
}

func run(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("fp4calib", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var (
		mode      = fs.String("mode", "demo", "operation mode: demo, export, or report")
		methodStr = fs.String("method", "mse", "calibration method: absmax, mse, awq, or smoothquant")
		formatStr = fs.String("format", "nvfp4", "quantized weight format: nvfp4 or int4")
		inPath    = fs.String("in", "", "input .safetensors or report .json file (for export/report)")
		outDir    = fs.String("out", "", "output directory (required for demo and export)")
		statsPath = fs.String("stats", "", "optional JSON file mapping layer names to activation rows [[...]]")
		prefix    = fs.String("prefix", "", "optional tensor name prefix filter for export/report")
		groupSize = fs.Int("group-size", 0, "INT4 group size (0 uses default 32 when divisible)")
		seed      = fs.Uint64("seed", 42, "deterministic PRNG seed for demo mode")
		nSeqs     = fs.Int("n-seqs", 100, "number of evaluation sequences for demo mode")
	)
	if err := fs.Parse(args); err != nil {
		return err
	}

	method, err := calibrate.ParseMethod(*methodStr)
	if err != nil {
		return err
	}
	format, err := calibrate.ParseFormat(*formatStr)
	if err != nil {
		return err
	}

	switch strings.ToLower(strings.TrimSpace(*mode)) {
	case "demo":
		if *outDir == "" {
			return errors.New("-out DIR is required for -mode demo")
		}
		if *nSeqs <= 0 {
			return fmt.Errorf("-n-seqs (%d) must be positive", *nSeqs)
		}
		return runDemo(*outDir, *seed, *nSeqs, *groupSize, stdout)
	case "export":
		if *inPath == "" {
			return errors.New("-in FILE.safetensors is required for -mode export")
		}
		if *outDir == "" {
			return errors.New("-out DIR is required for -mode export")
		}
		return runExport(*inPath, *outDir, *statsPath, *prefix, method, format, *groupSize, stdout)
	case "report":
		if *inPath == "" {
			return errors.New("-in FILE is required for -mode report")
		}
		return runReport(*inPath, *outDir, *statsPath, *prefix, method, format, *groupSize, stdout)
	default:
		return fmt.Errorf("unknown -mode %q (want demo, export, or report)", *mode)
	}
}

func runDemo(outDir string, seed uint64, nSeqs, groupSize int, stdout io.Writer) error {
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return fmt.Errorf("create output directory %s: %w", outDir, err)
	}
	base := newDemoLM(seed)
	calibSeqs := base.sampleSequences(seed+1, 8, 12)
	evalSeqs := base.sampleSequences(seed+2, nSeqs, 10)

	formats := []calibrate.Format{calibrate.FormatNVFP4, calibrate.FormatINT4}
	methods := []calibrate.Method{
		calibrate.MethodAbsMax,
		calibrate.MethodMSE,
		calibrate.MethodAWQ,
		calibrate.MethodSmoothQuant,
	}

	var comparisons []calibrate.MethodComparison
	var exportedLayers map[string]*calibrate.CalibratedLinear
	var primaryEval *calibrate.EvalResult
	var primaryVRAM calibrate.VRAMSummary

	for _, fmtKind := range formats {
		for _, meth := range methods {
			cfg := calibrate.Config{
				Method:          meth,
				Format:          fmtKind,
				GroupSize:       groupSize,
				RequireMMAAlign: true,
			}
			qModel, layers, err := base.calibrate(calibSeqs, cfg)
			if err != nil {
				return fmt.Errorf("demo calibrate %s/%s: %w", fmtKind, meth, err)
			}
			ev, err := calibrate.EvalPerplexity(base, qModel, evalSeqs)
			if err != nil {
				return fmt.Errorf("demo eval %s/%s: %w", fmtKind, meth, err)
			}
			layerSlice := make([]*calibrate.CalibratedLinear, 0, len(layers))
			var sumWRMSE, sumOutRMSE float64
			for _, l := range layers {
				layerSlice = append(layerSlice, l)
				sumWRMSE += l.ReconstructionRMSE
				sumOutRMSE += l.WeightedOutputRMSE
			}
			vram := calibrate.SummarizeVRAM(layerSlice)
			comparisons = append(comparisons, calibrate.MethodComparison{
				Method:             meth,
				Format:             fmtKind,
				ReconstructionRMSE: sumWRMSE / float64(len(layerSlice)),
				WeightedOutputRMSE: sumOutRMSE / float64(len(layerSlice)),
				VRAM:               vram,
				Eval:               ev,
			})
			if fmtKind == calibrate.FormatNVFP4 && meth == calibrate.MethodAWQ {
				exportedLayers = layers
				primaryEval = ev
				primaryVRAM = vram
			}
		}
	}

	modeloptDir := filepath.Join(outDir, "modelopt")
	if err := calibrate.WriteModelOptNVFP4(modeloptDir, exportedLayers); err != nil {
		return fmt.Errorf("export ModelOpt checkpoint: %w", err)
	}

	for _, metric := range []string{"mean_logprob", "kl_mean"} {
		var baseBuf, candBuf bytes.Buffer
		if err := calibrate.WriteQualityPairFiles(&baseBuf, &candBuf, primaryEval.PerItem, metric); err != nil {
			return fmt.Errorf("write qualitypair %s: %w", metric, err)
		}
		if err := os.WriteFile(filepath.Join(outDir, "base_"+metric+".jsonl"), baseBuf.Bytes(), 0o644); err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(outDir, "cand_"+metric+".jsonl"), candBuf.Bytes(), 0o644); err != nil {
			return err
		}
	}

	rep := &calibrate.PipelineReport{
		Title:         "FP4/INT4 Calibration Demo Report",
		ModelSource:   fmt.Sprintf("synthetic 2-layer TinyLM (seed=%d, vocab=64, d_model=64, d_ff=128)", seed),
		EvidenceLabel: calibrate.EvidenceGenerated,
		Layers:        len(exportedLayers),
		VRAM:          primaryVRAM,
		Eval:          primaryEval,
		Comparisons:   comparisons,
		Latency:       calibrate.UnmeasuredLatency("tiny-lm-nvfp4-gemv"),
	}
	if err := writeReportFiles(outDir, rep); err != nil {
		return err
	}
	return rep.WriteMarkdown(stdout)
}

func runExport(inPath, outDir, statsPath, prefix string, method calibrate.Method, format calibrate.Format, groupSize int, stdout io.Writer) error {
	layers, ordered, err := calibrateSafetensors(inPath, statsPath, prefix, method, format, groupSize, format == calibrate.FormatNVFP4)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return fmt.Errorf("create output directory %s: %w", outDir, err)
	}
	if format == calibrate.FormatNVFP4 {
		if err := calibrate.WriteModelOptNVFP4(outDir, layers); err != nil {
			return err
		}
	}
	var sumW, sumOut float64
	for _, l := range ordered {
		sumW += l.ReconstructionRMSE
		sumOut += l.WeightedOutputRMSE
	}
	vram := calibrate.SummarizeVRAM(ordered)
	rep := &calibrate.PipelineReport{
		Title:         fmt.Sprintf("Calibration Export Report (%s / %s)", format, method),
		ModelSource:   filepath.Base(inPath),
		EvidenceLabel: calibrate.EvidenceDerived,
		Layers:        len(ordered),
		VRAM:          vram,
		Comparisons: []calibrate.MethodComparison{{
			Method:             method,
			Format:             format,
			ReconstructionRMSE: sumW / float64(len(ordered)),
			WeightedOutputRMSE: sumOut / float64(len(ordered)),
			VRAM:               vram,
		}},
		Latency: calibrate.UnmeasuredLatency("safetensors-export"),
	}
	if err := writeReportFiles(outDir, rep); err != nil {
		return err
	}
	return rep.WriteMarkdown(stdout)
}

func runReport(inPath, outDir, statsPath, prefix string, method calibrate.Method, format calibrate.Format, groupSize int, stdout io.Writer) error {
	if strings.HasSuffix(strings.ToLower(inPath), ".json") {
		data, err := os.ReadFile(inPath)
		if err != nil {
			return fmt.Errorf("read %s: %w", inPath, err)
		}
		var rep calibrate.PipelineReport
		if err := json.Unmarshal(data, &rep); err != nil {
			return fmt.Errorf("decode %s: %w", inPath, err)
		}
		if outDir != "" {
			if err := os.MkdirAll(outDir, 0o755); err != nil {
				return err
			}
			if err := writeReportFiles(outDir, &rep); err != nil {
				return err
			}
		}
		return rep.WriteMarkdown(stdout)
	}

	_, ordered, err := calibrateSafetensors(inPath, statsPath, prefix, method, format, groupSize, false)
	if err != nil {
		return err
	}
	var sumW, sumOut float64
	for _, l := range ordered {
		sumW += l.ReconstructionRMSE
		sumOut += l.WeightedOutputRMSE
	}
	vram := calibrate.SummarizeVRAM(ordered)
	rep := &calibrate.PipelineReport{
		Title:         fmt.Sprintf("Safetensors Calibration Analysis (%s / %s)", format, method),
		ModelSource:   filepath.Base(inPath),
		EvidenceLabel: calibrate.EvidenceDerived,
		Layers:        len(ordered),
		VRAM:          vram,
		Comparisons: []calibrate.MethodComparison{{
			Method:             method,
			Format:             format,
			ReconstructionRMSE: sumW / float64(len(ordered)),
			WeightedOutputRMSE: sumOut / float64(len(ordered)),
			VRAM:               vram,
		}},
		Latency: calibrate.UnmeasuredLatency("safetensors-report"),
	}
	if outDir != "" {
		if err := os.MkdirAll(outDir, 0o755); err != nil {
			return err
		}
		if err := writeReportFiles(outDir, rep); err != nil {
			return err
		}
	}
	return rep.WriteMarkdown(stdout)
}

func calibrateSafetensors(inPath, statsPath, prefix string, method calibrate.Method, format calibrate.Format, groupSize int, requireMMA bool) (map[string]*calibrate.CalibratedLinear, []*calibrate.CalibratedLinear, error) {
	sf, err := safetensors.Open(inPath)
	if err != nil {
		return nil, nil, fmt.Errorf("open %s: %w", inPath, err)
	}
	defer sf.Close()

	var statsByLayer map[string][][]float32
	if statsPath != "" {
		raw, err := os.ReadFile(statsPath)
		if err != nil {
			return nil, nil, fmt.Errorf("read stats %s: %w", statsPath, err)
		}
		if err := json.Unmarshal(raw, &statsByLayer); err != nil {
			return nil, nil, fmt.Errorf("decode stats %s: %w", statsPath, err)
		}
	}

	layers := make(map[string]*calibrate.CalibratedLinear)
	var names []string
	for _, info := range sf.Tensors {
		if len(info.Shape) != 2 {
			continue
		}
		switch info.Dtype {
		case safetensors.F32, safetensors.BF16, safetensors.F16, safetensors.F64:
		default:
			continue
		}
		if prefix != "" && !strings.HasPrefix(info.Name, prefix) {
			continue
		}
		names = append(names, info.Name)
	}
	if len(names) == 0 {
		return nil, nil, fmt.Errorf("no matching 2-D float linear tensors in %s", inPath)
	}
	slices.Sort(names)

	ordered := make([]*calibrate.CalibratedLinear, 0, len(names))
	for _, name := range names {
		tensor, err := sf.Tensor(name)
		if err != nil {
			return nil, nil, err
		}
		weights, err := safetensors.DecodeFloat32(tensor.Dtype, tensor.Data)
		if err != nil {
			return nil, nil, fmt.Errorf("decode %s: %w", name, err)
		}
		layerPrefix := strings.TrimSuffix(name, ".weight")
		outF, inF := tensor.Shape[0], tensor.Shape[1]

		var st *calibrate.ActStats
		var flatActs []float32
		if rows, ok := statsByLayer[layerPrefix]; ok {
			st, err = calibrate.NewActStats(inF)
			if err != nil {
				return nil, nil, fmt.Errorf("%s: %w", name, err)
			}
			for _, row := range rows {
				if err := st.Observe(row); err != nil {
					return nil, nil, fmt.Errorf("%s stats: %w", name, err)
				}
				flatActs = append(flatActs, row...)
			}
		} else if rows, ok := statsByLayer[name]; ok {
			st, err = calibrate.NewActStats(inF)
			if err != nil {
				return nil, nil, fmt.Errorf("%s: %w", name, err)
			}
			for _, row := range rows {
				if err := st.Observe(row); err != nil {
					return nil, nil, fmt.Errorf("%s stats: %w", name, err)
				}
				flatActs = append(flatActs, row...)
			}
		}

		cl, err := calibrate.CalibrateLinear(weights, outF, inF, st, flatActs, calibrate.Config{
			Method:          method,
			Format:          format,
			GroupSize:       groupSize,
			RequireMMAAlign: requireMMA,
		})
		if err != nil {
			return nil, nil, fmt.Errorf("calibrate %s: %w", name, err)
		}
		layers[layerPrefix] = cl
		ordered = append(ordered, cl)
	}
	return layers, ordered, nil
}

func writeReportFiles(outDir string, rep *calibrate.PipelineReport) error {
	var jBuf, mBuf bytes.Buffer
	if err := rep.WriteJSON(&jBuf); err != nil {
		return err
	}
	if err := rep.WriteMarkdown(&mBuf); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(outDir, "report.json"), jBuf.Bytes(), 0o644); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(outDir, "report.md"), mBuf.Bytes(), 0o644)
}

// demoLM is a deterministic 2-layer synthetic causal language model with
// salient outlier channels for offline -mode demo calibration sweeps.
type demoLM struct {
	vocab  int
	dModel int
	dFF    int
	embed  []float32
	layers [2]demoLayer
	lmHead []float32
}

type demoLayer struct {
	upW   []float32
	downW []float32
	upQ   *calibrate.CalibratedLinear
	downQ *calibrate.CalibratedLinear
}

func newDemoLM(seed uint64) *demoLM {
	const (
		vocab  = 64
		dModel = 64
		dFF    = 128
	)
	rng := rand.New(rand.NewPCG(seed, seed^0x517cc1b7))
	salientModel := map[int]bool{0: true, 17: true, 35: true, 52: true}
	salientFF := map[int]bool{3: true, 35: true, 67: true, 99: true}

	m := &demoLM{
		vocab:  vocab,
		dModel: dModel,
		dFF:    dFF,
		embed:  make([]float32, vocab*dModel),
		lmHead: make([]float32, vocab*dModel),
	}
	for t := range vocab {
		for c := range dModel {
			v := float32(rng.NormFloat64() * 0.45)
			if salientModel[c] {
				phase := float64((t*7+c*13)%11) - 5.0
				v = float32(phase * 14.0)
			}
			m.embed[t*dModel+c] = v
		}
	}
	for l := range m.layers {
		up := make([]float32, dFF*dModel)
		for r := range dFF {
			for c := range dModel {
				w := float32(rng.NormFloat64() * 0.14)
				if salientModel[c] {
					w = float32(rng.NormFloat64() * 0.008)
				}
				up[r*dModel+c] = w
			}
		}
		down := make([]float32, dModel*dFF)
		for r := range dModel {
			for c := range dFF {
				w := float32(rng.NormFloat64() * 0.12)
				if salientFF[c] {
					w = float32(rng.NormFloat64() * 0.006)
				}
				down[r*dFF+c] = w
			}
		}
		m.layers[l] = demoLayer{upW: up, downW: down}
	}
	for v := range vocab {
		for c := range dModel {
			w := float32(rng.NormFloat64() * 0.35)
			if salientModel[c] {
				w = float32(rng.NormFloat64() * 0.004)
			}
			m.lmHead[v*dModel+c] = w
		}
	}
	return m
}

func demoMatvec(w, x []float32, rows, cols int) []float32 {
	y := make([]float32, rows)
	for r := range rows {
		var acc float64
		row := w[r*cols : (r+1)*cols]
		for c, v := range row {
			acc += float64(v) * float64(x[c])
		}
		y[r] = float32(acc)
	}
	return y
}

func (m *demoLM) forward(tokens []int32, collect bool) (logits [][]float32, upActs, downActs [2][]float32, err error) {
	T := len(tokens)
	h := make([][]float32, T)
	for t, tok := range tokens {
		row := make([]float32, m.dModel)
		copy(row, m.embed[int(tok)*m.dModel:(int(tok)+1)*m.dModel])
		h[t] = row
	}
	salientFF := [4]int{3, 35, 67, 99}

	for l := range m.layers {
		xBatch := make([]float32, T*m.dModel)
		for t := range T {
			dst := xBatch[t*m.dModel : (t+1)*m.dModel]
			for c := range m.dModel {
				v := 0.65 * h[t][c]
				if t >= 1 {
					v += 0.25 * h[t-1][c]
				}
				if t >= 2 {
					v += 0.10 * h[t-2][c]
				}
				dst[c] = v
			}
		}
		if collect {
			upActs[l] = append(upActs[l], xBatch...)
		}
		var uBatch []float32
		if m.layers[l].upQ != nil {
			uBatch, err = m.layers[l].upQ.ForwardBatch(xBatch)
			if err != nil {
				return nil, upActs, downActs, err
			}
		} else {
			uBatch = make([]float32, T*m.dFF)
			for t := range T {
				copy(uBatch[t*m.dFF:], demoMatvec(m.layers[l].upW, xBatch[t*m.dModel:(t+1)*m.dModel], m.dFF, m.dModel))
			}
		}
		for t := range T {
			u := uBatch[t*m.dFF : (t+1)*m.dFF]
			for i := range u {
				u[i] = float32(float64(u[i]) / (1.0 + math.Exp(-float64(u[i]))))
			}
			for _, sc := range salientFF {
				u[sc] *= 40.0
			}
		}
		if collect {
			downActs[l] = append(downActs[l], uBatch...)
		}
		var dBatch []float32
		if m.layers[l].downQ != nil {
			dBatch, err = m.layers[l].downQ.ForwardBatch(uBatch)
			if err != nil {
				return nil, upActs, downActs, err
			}
		} else {
			dBatch = make([]float32, T*m.dModel)
			for t := range T {
				copy(dBatch[t*m.dModel:], demoMatvec(m.layers[l].downW, uBatch[t*m.dFF:(t+1)*m.dFF], m.dModel, m.dFF))
			}
		}
		nextH := make([][]float32, T)
		for t := range T {
			out := make([]float32, m.dModel)
			d := dBatch[t*m.dModel : (t+1)*m.dModel]
			for c := range m.dModel {
				out[c] = h[t][c] + 0.5*d[c]
			}
			nextH[t] = out
		}
		h = nextH
	}

	logits = make([][]float32, T)
	for t := range T {
		logits[t] = demoMatvec(m.lmHead, h[t], m.vocab, m.dModel)
	}
	return logits, upActs, downActs, nil
}

func (m *demoLM) Logits(tokens []int32) ([][]float32, error) {
	logits, _, _, err := m.forward(tokens, false)
	return logits, err
}

func (m *demoLM) sampleSequences(seed uint64, count, seqLen int) [][]int32 {
	rng := rand.New(rand.NewPCG(seed, seed^0xabcdef01))
	seqs := make([][]int32, count)
	for i := range count {
		seq := make([]int32, seqLen)
		seq[0] = int32(rng.IntN(m.vocab))
		for t := 1; t < seqLen; t++ {
			logits, _ := m.Logits(seq[:t])
			row := logits[t-1]
			maxV := math.Inf(-1)
			for _, v := range row {
				if float64(v) > maxV {
					maxV = float64(v)
				}
			}
			probs := make([]float64, len(row))
			var sum float64
			for j, v := range row {
				p := math.Exp((float64(v) - maxV) / 0.8)
				probs[j] = p
				sum += p
			}
			u := rng.Float64() * sum
			var acc float64
			chosen := len(row) - 1
			for j, p := range probs {
				acc += p
				if acc >= u {
					chosen = j
					break
				}
			}
			seq[t] = int32(chosen)
		}
		seqs[i] = seq
	}
	return seqs
}

func (m *demoLM) calibrate(calibSeqs [][]int32, cfg calibrate.Config) (*demoLM, map[string]*calibrate.CalibratedLinear, error) {
	var upStats, downStats [2]*calibrate.ActStats
	var upAll, downAll [2][]float32
	for l := range m.layers {
		var err error
		if upStats[l], err = calibrate.NewActStats(m.dModel); err != nil {
			return nil, nil, err
		}
		if downStats[l], err = calibrate.NewActStats(m.dFF); err != nil {
			return nil, nil, err
		}
	}
	for _, seq := range calibSeqs {
		_, uA, dA, err := m.forward(seq, true)
		if err != nil {
			return nil, nil, err
		}
		for l := range m.layers {
			if err := upStats[l].Observe(uA[l]); err != nil {
				return nil, nil, err
			}
			if err := downStats[l].Observe(dA[l]); err != nil {
				return nil, nil, err
			}
			upAll[l] = append(upAll[l], uA[l]...)
			downAll[l] = append(downAll[l], dA[l]...)
		}
	}

	q := *m
	layers := make(map[string]*calibrate.CalibratedLinear, 4)
	names := [2][2]string{
		{"model.layers.0.mlp.up_proj", "model.layers.0.mlp.down_proj"},
		{"model.layers.1.mlp.up_proj", "model.layers.1.mlp.down_proj"},
	}
	for l := range q.layers {
		upQ, err := calibrate.CalibrateLinear(m.layers[l].upW, m.dFF, m.dModel, upStats[l], upAll[l], cfg)
		if err != nil {
			return nil, nil, err
		}
		downQ, err := calibrate.CalibrateLinear(m.layers[l].downW, m.dModel, m.dFF, downStats[l], downAll[l], cfg)
		if err != nil {
			return nil, nil, err
		}
		q.layers[l].upQ = upQ
		q.layers[l].downQ = downQ
		layers[names[l][0]] = upQ
		layers[names[l][1]] = downQ
	}
	return &q, layers, nil
}
