package qwen35

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/nn/kvquant"
)

const (
	maxDecodeBatch      = 8
	maxQuantizedKVSlots = 16
)

func kvCacheFormat(name string) (format kvquant.Format, quantized bool, err error) {
	switch name {
	case "", "bf16":
		return 0, false, nil
	case "nvfp4":
		return kvquant.NVFP4, true, nil
	case "mxfp4":
		return kvquant.MXFP4, true, nil
	default:
		return 0, false, fmt.Errorf("qwen35: unsupported KV cache format %q", name)
	}
}

func validateKVQuant(cfg *Config, opts EngineOptions) error {
	if cfg.HeadDim != 256 || !cfg.AttnOutputGate || cfg.NumFullAttnLayers() == 0 ||
		cfg.NumKeyValueHeads <= 0 || cfg.NumAttentionHeads <= 0 ||
		cfg.NumAttentionHeads%cfg.NumKeyValueHeads != 0 ||
		cfg.RotaryDim() < 0 || cfg.RotaryDim() > cfg.HeadDim || cfg.RotaryDim()%2 != 0 {
		return fmt.Errorf("qwen35: FP4 KV cache requires supported 256-wide gated grouped attention")
	}
	if opts.MTP || opts.MTPPair || opts.ExactReplay || opts.BatchInvariant ||
		opts.PrefillFP8MMA || opts.PrefillFP8Fuse || opts.PrefillFP8RegisterRecurrenceCubin != "" ||
		opts.PrefillTileFP8 || opts.PrefillTileFP8Panel || opts.PrefillTileFP8Overlap || opts.PrefillTileFP8Wide ||
		opts.PrefillFP8CooperativeCubin != "" || opts.PrefillFP8CooperativeFencedGateCubin != "" ||
		opts.PrefillFP8CooperativeDownCubin != "" || opts.PrefillFP8CooperativeFencedDownCubin != "" ||
		opts.PrefillFP8CooperativeQKVCubin != "" || opts.PrefillFP8CooperativeFencedQKVCubin != "" ||
		opts.PrefillFP8CooperativeFencedOutputCubin != "" || opts.PrefillFP8CooperativeFencedInputCubin != "" {
		return fmt.Errorf("qwen35: FP4 KV cache requires ordinary decode and no packed prefill options")
	}
	return nil
}
