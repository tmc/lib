package dfly

// TargetState supplies the target data and projections for one draft block.
// KV returns contiguous, already rotated latent rows. The first return value
// is the absolute position of the first row. TopK returns borrowed absolute
// positions for a draft slot, with -1 for padding. LocalWindow returns a
// half-open range of absolute positions. Borrowed slices are read-only and
// must stay valid throughout Forward.
type TargetState interface {
	KV(layer int) (start int, rows []float32)
	TopK(layer, slot int) []int
	LocalWindow(anchor, size int) (start, end int)
	Hidden(layer int) []float32
	FinalHidden() []float32
	Normalize(dst, hidden []float32) error
	Embed(dst []float32, token int) error
	LMHead(dst, hidden []float32) error
}

// Block specifies the anchor and the previous tokens used by correction.
// Slots following the anchor use the configured mask token for draft input.
type Block struct {
	Anchor, Position int
	Previous         []int
}

// Result holds row-major FP32 results in draft slot order. Confidence is nil
// when the checkpoint has no confidence projection.
type Result struct {
	Logits, Confidence, Correction, Fusion []float32
	Hidden, PrenormHidden, CorrectedHidden []float32
}
