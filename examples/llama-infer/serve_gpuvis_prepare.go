package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

const (
	tpPublisherSchema = "llama-infer-tp-gpuvis-publisher/v1"
	tpPublisherEntry  = "ServeEmbed"
)

func runPrepareTPGPUVisPublisher(args []string) error {
	fs := flag.NewFlagSet("prepare-tp-gpuvis-publisher", flag.ContinueOnError)
	capturePath := fs.String("capture", "", "retained cudaprof archive containing the loaded module and code artifacts")
	module := fs.String("module", "", "exact module ID from the capture")
	inventoryPath := fs.String("inventory", "", "native CUPTI ReasonInventory JSON from the target device")
	session := fs.String("session", os.Getenv("CUDAPROF_SESSION"), "target injector session, 32 lowercase hexadecimal digits")
	device := fs.String("device", "", "rank-0 CUDA device identity, cuda: followed by 32 lowercase hexadecimal digits")
	ordinal := fs.Int("ordinal", -1, "rank-0 device ordinal inside the serving process")
	entry := fs.String("entry", tpPublisherEntry, "exact CUBIN entry, use ServeEmbed for serving")
	period := fs.Uint("period", 15, "native CUPTI sampling period exponent, 5 to 31")
	counterOnly := fs.Bool("counter-only", false, "join finalized injected single-pass counter sets instead of taking PC samples")
	out := fs.String("out-dir", "", "existing directory for publisher.json")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 || *capturePath == "" || *module == "" || *out == "" || (*inventoryPath == "") != *counterOnly {
		return errors.New("prepare-tp-gpuvis-publisher requires -capture, -module, -out-dir and exactly one of -inventory or -counter-only")
	}
	if *counterOnly {
		var periodSet bool
		fs.Visit(func(f *flag.Flag) { periodSet = periodSet || f.Name == "period" })
		if periodSet {
			return errors.New("counter-only publisher cannot use a PC sampling period")
		}
		*period = 0
	} else if *period < 5 || *period > 31 {
		return errors.New("publisher requires a valid PC sampling period")
	}
	f, err := os.Open(*capturePath)
	if err != nil {
		return err
	}
	defer f.Close()
	capture, err := cudaprof.ReadCapture(f, cudaprof.Limits{})
	if err != nil {
		return fmt.Errorf("read retained publisher capture: %w", err)
	}
	var inventory cuptix.ReasonInventory
	if !*counterOnly {
		b, err := readTPProfileFile(*inventoryPath)
		if err != nil {
			return err
		}
		if err := json.Unmarshal(b, &inventory); err != nil {
			return fmt.Errorf("read publisher CUPTI inventory: %w", err)
		}
	}
	cfg, err := prepareTPGPUVisPublisher(capture, *module, *entry, *session, *device, *ordinal, uint32(*period), inventory)
	if err != nil {
		return err
	}
	return writeTPGPUVisJSON(*out, "publisher.json", cfg)
}

func prepareTPGPUVisPublisher(c *cudaprof.Capture, module, entry, session, device string, ordinal int, period uint32, inventory cuptix.ReasonInventory) (serveTPGPUVisPublisherConfig, error) {
	var cfg serveTPGPUVisPublisherConfig
	if c == nil {
		return cfg, errors.New("missing publisher capture")
	}
	for _, m := range c.Modules {
		if m.ID != module {
			continue
		}
		if _, err := cudaprof.VerifyModule(c, module, m.ImageSHA256, []string{entry}); err != nil {
			return cfg, fmt.Errorf("verify publisher module: %w", err)
		}
		if len(m.Code.Sources) > 1 || (len(m.Code.Sources) == 1 && m.Code.Sources[0] != m.Code.Source) {
			return cfg, errors.New("TP GPUVis publisher requires one retained CUDA source")
		}
		cfg = serveTPGPUVisPublisherConfig{
			Schema: tpPublisherSchema, Session: session, Device: device, Ordinal: ordinal,
			Entry: entry, Module: module, Generation: m.Generation, DriverModule: m.DriverID, CubinSHA256: m.ImageSHA256,
			Source: c.Files[m.Code.Source], PTX: c.Files[m.Code.PTX], SASS: c.Files[m.Code.SASS],
			Period: period, Inventory: inventory, CounterOnly: period == 0,
		}
		cfg.CodeSHA256 = cfg.codeDigests()
		for _, r := range inventory.Reasons {
			cfg.ReasonIDs = append(cfg.ReasonIDs, r.Index)
		}
		return cfg, cfg.validate()
	}
	return cfg, fmt.Errorf("publisher capture has no module %q", module)
}

func (cfg serveTPGPUVisPublisherConfig) codeDigests() [3]string {
	return [3]string{
		fmt.Sprintf("%x", sha256.Sum256(cfg.Source)),
		fmt.Sprintf("%x", sha256.Sum256(cfg.PTX)),
		fmt.Sprintf("%x", sha256.Sum256(cfg.SASS)),
	}
}

func (cfg serveTPGPUVisPublisherConfig) validate() error {
	if cfg.Schema != tpPublisherSchema || cfg.Rank != 0 || cfg.Ordinal < 0 || !tpPublisherHex(cfg.Session, 16) ||
		!strings.HasPrefix(cfg.Device, "cuda:") || !tpPublisherHex(strings.TrimPrefix(cfg.Device, "cuda:"), 16) {
		return errors.New("invalid publisher schema or session/rank-0 device binding")
	}
	if cfg.Entry == "" || cfg.Module == "" || cfg.Generation == 0 || cfg.DriverModule == 0 || !tpPublisherHex(cfg.CubinSHA256, 32) ||
		len(cfg.Source) == 0 || len(cfg.PTX) == 0 || len(cfg.SASS) == 0 || cfg.CodeSHA256 != cfg.codeDigests() {
		return errors.New("invalid publisher module generation or retained code artifacts")
	}
	dis, err := sass.ParseString(string(cfg.SASS))
	if err != nil || dis.Function(cfg.Entry) == nil {
		return errors.New("publisher retained SASS does not define the configured entry")
	}
	if cfg.CounterOnly {
		if cfg.Period != 0 || len(cfg.ReasonIDs) != 0 || cfg.Inventory.CUPTIVersion != 0 || len(cfg.Inventory.Reasons) != 0 {
			return errors.New("counter-only publisher cannot use PC sampling settings")
		}
		return nil
	}
	version := cfg.Inventory.CUPTIVersion
	if _, ok := cupti.PCSamplingReasonLayoutFor(version); !ok || version < 130000 || version >= 140000 {
		return fmt.Errorf("publisher CUPTI %d has no supported 13.x reason layout", version)
	}
	reasons := cfg.Inventory.Reasons
	if cfg.Period < 5 || cfg.Period > 31 || len(reasons) == 0 || len(reasons) > 128 || len(cfg.ReasonIDs) != len(reasons) {
		return errors.New("invalid publisher sampling period or reason inventory")
	}
	names := make(map[string]bool)
	for i, r := range reasons {
		if r.Name == "" || names[r.Name] || (i > 0 && r.Index <= reasons[i-1].Index) || cfg.ReasonIDs[i] != r.Index {
			return errors.New("invalid publisher reason inventory identity")
		}
		names[r.Name] = true
	}
	return nil
}

func tpPublisherHex(value string, size int) bool {
	b, err := hex.DecodeString(value)
	if err != nil || len(b) != size || strings.ToLower(value) != value {
		return false
	}
	for _, v := range b {
		if v != 0 {
			return true
		}
	}
	return false
}

func (cfg serveTPGPUVisPublisherConfig) validateBinding(source *serveTPGPUVisSource) error {
	if err := cfg.validate(); err != nil {
		return err
	}
	if source == nil || cfg.Entry != tpPublisherEntry || cfg.Session != hex.EncodeToString(source.session[:]) ||
		cfg.Rank != source.rank.Rank || cfg.Ordinal != source.rank.Ordinal || cfg.Device != source.rank.Device {
		return errors.New("publisher configuration does not describe this serving session and embedding rank")
	}
	return nil
}
