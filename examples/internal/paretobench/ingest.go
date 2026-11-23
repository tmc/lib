package paretobench

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
)

// Evidence provenance labels attached to normalized operating points.
const (
	EvidenceMeasured  = "MEASURED"
	EvidenceCited     = "CITED"
	EvidenceGenerated = "GENERATED"
	EvidenceDerived   = "DERIVED"
)

func validateEvidenceLabel(label string) error {
	switch label {
	case EvidenceMeasured, EvidenceCited, EvidenceGenerated, EvidenceDerived:
		return nil
	default:
		return fmt.Errorf("invalid evidence label %q: want MEASURED, CITED, GENERATED, or DERIVED", label)
	}
}

// Point is a normalized benchmark operating point for one engine at one
// concurrency level.
type Point struct {
	Engine          string  `json:"engine"`
	ConfigLabel     string  `json:"config_label,omitempty"`
	Concurrency     int     `json:"concurrency"`
	Model           string  `json:"model"`
	DType           string  `json:"dtype"`
	GPU             string  `json:"gpu"`
	Driver          string  `json:"driver,omitempty"`
	WorkloadHash    string  `json:"workload_hash"`
	PromptSetHash   string  `json:"prompt_set_hash,omitempty"`
	TTFTP50MS       float64 `json:"ttft_p50_ms"`
	TTFTP99MS       float64 `json:"ttft_p99_ms"`
	TPOTP99MS       float64 `json:"tpot_p99_ms"`
	OutputTokPerS   float64 `json:"output_tok_per_s"`
	GoodputReqPerS  float64 `json:"goodput_req_per_s,omitempty"`
	CostPer1MTokUSD float64 `json:"cost_per_1m_tok_usd"`
	Contended       bool    `json:"contended"`
	Valid           bool    `json:"valid"`
	InvalidReason   string  `json:"invalid_reason,omitempty"`
	EvidenceLabel   string  `json:"evidence_label"`
	SourceFile      string  `json:"source_file,omitempty"`
}

// servebenchRecord mirrors the subset of servebench/v1 JSON fields needed for
// Pareto teardown (see nvidia/x/cmd/cudaprof/internal/servebenchcmd/record.go).
type servebenchRecord struct {
	Schema string `json:"schema"`
	Engine struct {
		Name    string `json:"name"`
		Version string `json:"version"`
		Commit  string `json:"commit"`
	} `json:"engine"`
	Model struct {
		ID     string `json:"id"`
		DType  string `json:"dtype"`
		Served string `json:"served"`
	} `json:"model"`
	GPU *struct {
		Name   string `json:"name"`
		Driver string `json:"driver"`
	} `json:"gpu"`
	SystemInfo *struct {
		GPUName          string `json:"gpu_name"`
		DriverVersion    string `json:"driver_version"`
		HostCPUContended bool   `json:"host_cpu_contended"`
		EngineName       string `json:"engine_name"`
	} `json:"system_info"`
	Workload struct {
		Hash string `json:"sha256"`
	} `json:"workload"`
	GPUSamples []struct {
		Apps []struct {
			PID    int    `json:"pid"`
			Name   string `json:"name"`
			Engine bool   `json:"engine"`
		} `json:"apps"`
		HostApps []struct {
			PID    int    `json:"pid"`
			Name   string `json:"name"`
			Engine bool   `json:"engine"`
		} `json:"host_apps"`
	} `json:"gpu_samples"`
	ContentionTimeline *struct {
		Samples      int   `json:"samples"`
		DurationMs   int64 `json:"duration_ms"`
		GPUIntervals []struct {
			PID     int    `json:"pid"`
			Command string `json:"command"`
		} `json:"gpu_intervals"`
		CPUIntervals []struct {
			PID     int    `json:"pid"`
			Command string `json:"command"`
		} `json:"cpu_intervals"`
	} `json:"contention_timeline"`
	Contended   bool `json:"contended"`
	ContendedBy []struct {
		PID  int    `json:"pid"`
		Name string `json:"name"`
	} `json:"contended_by"`
	Unattributed bool `json:"unattributed"`
	Points       []struct {
		Concurrency int    `json:"concurrency"`
		PromptSet   string `json:"prompt_set_sha256"`
		Valid       bool   `json:"valid"`
		Invalid     string `json:"invalid"`
		Summary     *struct {
			OutputRate float64 `json:"output_throughput"`
			Goodput    float64 `json:"goodput"`
			TTFT       struct {
				P50 float64 `json:"p50"`
				P99 float64 `json:"p99"`
			} `json:"ttft"`
			TPOT struct {
				P50 float64 `json:"p50"`
				P99 float64 `json:"p99"`
			} `json:"tpot"`
		} `json:"summary"`
	} `json:"points"`
}

// ReadServebench parses a servebench/v1 JSON record (used for vLLM, SGLang,
// llama-infer, and mk) into normalized operating points.
//
// In servebench/v1, TTFT and TPOT summary percentiles are recorded in seconds;
// ReadServebench converts them to milliseconds. Any foreign GPU process or
// host-CPU contention reported in Contended, ContendedBy, Unattributed,
// GPUSamples, ContentionTimeline, or SystemInfo marks every emitted point as
// Contended.
func ReadServebench(r io.Reader, engine string, rate HardwareRate, evidenceLabel string) ([]Point, error) {
	if err := rate.Validate(); err != nil {
		return nil, fmt.Errorf("read servebench: %w", err)
	}
	if err := validateEvidenceLabel(evidenceLabel); err != nil {
		return nil, fmt.Errorf("read servebench: %w", err)
	}
	var rec servebenchRecord
	if err := json.NewDecoder(r).Decode(&rec); err != nil {
		return nil, fmt.Errorf("read servebench: decode json: %w", err)
	}
	if rec.Schema != "servebench/v1" {
		return nil, fmt.Errorf("read servebench: schema %q, want %q", rec.Schema, "servebench/v1")
	}

	eng := strings.TrimSpace(engine)
	if eng == "" {
		eng = strings.TrimSpace(rec.Engine.Name)
	}
	if eng == "" && rec.SystemInfo != nil {
		eng = strings.TrimSpace(rec.SystemInfo.EngineName)
	}
	if eng == "" {
		return nil, errors.New("read servebench: empty engine name")
	}

	var configLabel string
	if rec.Engine.Version != "" {
		configLabel = rec.Engine.Version
		if rec.Engine.Commit != "" {
			commit := rec.Engine.Commit
			if len(commit) > 12 {
				commit = commit[:12]
			}
			configLabel += "@" + commit
		}
	}

	model := rec.Model.ID
	if model == "" {
		model = rec.Model.Served
	}

	var gpu, driver string
	if rec.GPU != nil {
		gpu = rec.GPU.Name
		driver = rec.GPU.Driver
	}
	if rec.SystemInfo != nil {
		if gpu == "" {
			gpu = rec.SystemInfo.GPUName
		}
		if driver == "" {
			driver = rec.SystemInfo.DriverVersion
		}
	}

	contended := servebenchContended(&rec)

	points := make([]Point, 0, len(rec.Points))
	for _, sp := range rec.Points {
		p := Point{
			Engine:        eng,
			ConfigLabel:   configLabel,
			Concurrency:   sp.Concurrency,
			Model:         model,
			DType:         rec.Model.DType,
			GPU:           gpu,
			Driver:        driver,
			WorkloadHash:  rec.Workload.Hash,
			PromptSetHash: sp.PromptSet,
			Contended:     contended,
			Valid:         sp.Valid,
			InvalidReason: sp.Invalid,
			EvidenceLabel: evidenceLabel,
		}
		if sp.Summary == nil {
			p.Valid = false
			if p.InvalidReason == "" {
				p.InvalidReason = "missing summary"
			}
		} else {
			// servebench/v1 stores TTFT and TPOT distributions in seconds.
			p.TTFTP50MS = sp.Summary.TTFT.P50 * 1e3
			p.TTFTP99MS = sp.Summary.TTFT.P99 * 1e3
			p.TPOTP99MS = sp.Summary.TPOT.P99 * 1e3
			p.OutputTokPerS = sp.Summary.OutputRate
			p.GoodputReqPerS = sp.Summary.Goodput
			cost, err := CostPer1MOutputTokens(rate, p.OutputTokPerS)
			if err != nil {
				p.Valid = false
				if p.InvalidReason == "" {
					p.InvalidReason = err.Error()
				}
			} else {
				p.CostPer1MTokUSD = cost
			}
		}
		points = append(points, p)
	}
	return points, nil
}

func servebenchContended(rec *servebenchRecord) bool {
	if rec.Contended || len(rec.ContendedBy) > 0 || rec.Unattributed {
		return true
	}
	if rec.SystemInfo != nil && rec.SystemInfo.HostCPUContended {
		return true
	}
	if rec.ContentionTimeline != nil {
		if len(rec.ContentionTimeline.GPUIntervals) > 0 || len(rec.ContentionTimeline.CPUIntervals) > 0 {
			return true
		}
	}
	for _, sample := range rec.GPUSamples {
		for _, app := range sample.Apps {
			if !app.Engine {
				return true
			}
		}
		for _, app := range sample.HostApps {
			if !app.Engine {
				return true
			}
		}
	}
	return false
}

// sglangRecord mirrors examples/x/cmd/inferbenchsglang/main.go Record and
// bench.go PointInfo / Summary.
type sglangRecord struct {
	Arm            string   `json:"arm"`
	SGLangVersion  string   `json:"sglang_version"`
	Model          string   `json:"model"`
	Revision       string   `json:"revision"`
	Flags          []string `json:"flags"`
	Workload       string   `json:"workload"`
	WorkloadSHA256 string   `json:"workload_sha256"`
	// Optional metadata fields supported when attached by wrappers.
	DType     string `json:"dtype,omitempty"`
	GPU       string `json:"gpu,omitempty"`
	Driver    string `json:"driver,omitempty"`
	Contended bool   `json:"contended,omitempty"`
	Points    []struct {
		Concurrency     int    `json:"concurrency"`
		Effective       int    `json:"effective_concurrency"`
		Source          string `json:"source"`
		PromptSetSHA256 string `json:"prompt_set_sha256"`
		DurationNS      int64  `json:"duration_ns"`
		Valid           *bool  `json:"valid,omitempty"`
		Invalid         string `json:"invalid,omitempty"`
		Summary         *struct {
			TTFTP50       float64 `json:"ttft_p50_ms"`
			TTFTP99       float64 `json:"ttft_p99_ms"`
			TPOTP50       float64 `json:"tpot_p50_ms"`
			TPOTP99       float64 `json:"tpot_p99_ms"`
			OutputTokPerS float64 `json:"output_tok_per_s"`
		} `json:"summary"`
	} `json:"points"`
}

// ReadSGLangRecord parses an inferbenchsglang process.json record into
// normalized operating points. Latencies in inferbenchsglang records are
// already in milliseconds.
func ReadSGLangRecord(r io.Reader, rate HardwareRate, evidenceLabel string) ([]Point, error) {
	if err := rate.Validate(); err != nil {
		return nil, fmt.Errorf("read sglang record: %w", err)
	}
	if err := validateEvidenceLabel(evidenceLabel); err != nil {
		return nil, fmt.Errorf("read sglang record: %w", err)
	}
	var rec sglangRecord
	if err := json.NewDecoder(r).Decode(&rec); err != nil {
		return nil, fmt.Errorf("read sglang record: decode json: %w", err)
	}
	if rec.Arm == "" && rec.SGLangVersion == "" && rec.Model == "" && len(rec.Points) == 0 {
		return nil, errors.New("read sglang record: empty record")
	}

	eng := strings.TrimSpace(rec.Arm)
	if eng == "" {
		eng = "sglang"
	}
	configLabel := strings.TrimSpace(rec.SGLangVersion)
	if len(rec.Flags) > 0 {
		flagStr := strings.Join(rec.Flags, " ")
		if configLabel != "" {
			configLabel += " " + flagStr
		} else {
			configLabel = flagStr
		}
	}

	dtype := strings.TrimSpace(rec.DType)
	if dtype == "" {
		dtype = flagValue(rec.Flags, "--dtype")
	}
	gpu := strings.TrimSpace(rec.GPU)
	if gpu == "" {
		gpu = rate.SKU
	}

	points := make([]Point, 0, len(rec.Points))
	for _, sp := range rec.Points {
		valid := true
		if sp.Valid != nil {
			valid = *sp.Valid
		}
		p := Point{
			Engine:        eng,
			ConfigLabel:   configLabel,
			Concurrency:   sp.Concurrency,
			Model:         rec.Model,
			DType:         dtype,
			GPU:           gpu,
			Driver:        rec.Driver,
			WorkloadHash:  rec.WorkloadSHA256,
			PromptSetHash: sp.PromptSetSHA256,
			Contended:     rec.Contended,
			Valid:         valid,
			InvalidReason: sp.Invalid,
			EvidenceLabel: evidenceLabel,
		}
		if sp.Summary == nil {
			p.Valid = false
			if p.InvalidReason == "" {
				p.InvalidReason = "missing summary"
			}
		} else {
			p.TTFTP50MS = sp.Summary.TTFTP50
			p.TTFTP99MS = sp.Summary.TTFTP99
			p.TPOTP99MS = sp.Summary.TPOTP99
			p.OutputTokPerS = sp.Summary.OutputTokPerS
			cost, err := CostPer1MOutputTokens(rate, p.OutputTokPerS)
			if err != nil {
				p.Valid = false
				if p.InvalidReason == "" {
					p.InvalidReason = err.Error()
				}
			} else {
				p.CostPer1MTokUSD = cost
			}
		}
		points = append(points, p)
	}
	return points, nil
}

func flagValue(flags []string, name string) string {
	prefix := name + "="
	for i := 0; i < len(flags); i++ {
		if v, ok := strings.CutPrefix(flags[i], prefix); ok {
			return strings.TrimSpace(v)
		}
		if flags[i] == name && i+1 < len(flags) {
			return strings.TrimSpace(flags[i+1])
		}
	}
	return ""
}
