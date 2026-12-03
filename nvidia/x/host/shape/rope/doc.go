// Package rope computes rotary position embedding inverse frequencies the
// way Hugging Face transformers does.
//
// [InvFreq] returns the default frequencies θ^(-2i/dim). [Scaling.Apply]
// applies a checkpoint's rope_scaling to them; it implements rope_type
// "llama3" as [Smooth]. Both evaluate in float32 in the operation order of
// transformers' _compute_default_rope_parameters and
// _compute_llama3_parameters, so a table built here matches the inv_freq
// buffer of a transformers model to within the rounding of torch's powf.
//
//	inv, err := rope.InvFreq(500000, 64)
//	if err != nil {
//		return err
//	}
//	s := rope.Scaling{Type: "llama3", Factor: 32, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPositionEmbeddings: 8192}
//	if err := s.Apply(inv); err != nil {
//		return err
//	}
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package rope
