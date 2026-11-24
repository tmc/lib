//go:build linux

package main

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// encodeAttentionOutput consumes native noncausal attention values and
// emits draft-only HC rows. The preserved feature row stays with the caller.
// Every workspace is private to this request and remains live through stream
// completion. A failed enqueue invalidates the caller's partial proposal.
func (w *cudaDSparkWeights) encodeAttentionOutput(r *cudaRuntime, stage, position int, input, heads, low, projection, output cuda.Slice[float32], post *cudaDSparkHCPost) error {
	return w.encodeAttentionOutputRows(r, stage, position, 0, input, heads, low, projection, output, post)
}

func (w *cudaDSparkWeights) encodeAttentionOutputRows(r *cudaRuntime, stage, position, first int, input, heads, low, projection, output cuda.Slice[float32], post *cudaDSparkHCPost) error {
	if err := dsparkRequestOpen(r); err != nil {
		return err
	}
	if w == nil || r == nil || r.cudaFoundation == nil || w.model == nil || w.closed || r.device != w.device {
		return fmt.Errorf("cuda dspark attention output: missing owner or request")
	}
	width := Flash.HC * Flash.Embed
	rows := output.Len() / width
	if rows < 1 || rows > w.model.block || first < 0 || first > w.model.block-rows || output.Len()%width != 0 ||
		stage < 0 || stage >= w.model.stages || position < 0 || input.Len() != (w.model.block+1)*width ||
		heads.Len() != rows*Flash.Heads*Flash.HeadDim || low.Len() != Flash.OutGroups*Flash.OutLoRA || projection.Len() != Flash.Embed {
		return fmt.Errorf("cuda dspark attention output: invalid workspace")
	}
	name := func(suffix string) string { return fmt.Sprintf("mtp.%d.%s", stage, suffix) }
	var weights [3]cudaModelTensor
	for i, suffix := range []string{"hc_attn_fn.weight", "hc_attn_scale.weight", "hc_attn_base.weight"} {
		var err error
		weights[i], err = w.tensor(name(suffix))
		if err != nil {
			return err
		}
	}
	if err := w.encodeRope(r, heads, Flash.Heads, rows, position, true); err != nil {
		return err
	}
	groupWidth := Flash.Heads * Flash.HeadDim / Flash.OutGroups
	if first != 0 || rows != w.model.block {
		post = nil
	}
	for row := 0; row < rows; row++ {
		if post != nil {
			projection = post.block.Slice(row*Flash.Embed, (row+1)*Flash.Embed)
		}
		values := heads.Slice(row*Flash.Heads*Flash.HeadDim, (row+1)*Flash.Heads*Flash.HeadDim)
		for group := 0; group < Flash.OutGroups; group++ {
			if err := w.encodeDenseRange(r, name("attn_output_a.weight"), group*Flash.OutLoRA, Flash.OutLoRA, values.Slice(group*groupWidth, (group+1)*groupWidth), low.Slice(group*Flash.OutLoRA, (group+1)*Flash.OutLoRA)); err != nil {
				return err
			}
		}
		if err := w.encodeDense(r, name("attn_output_b.weight"), low, projection); err != nil {
			return err
		}
		if post == nil {
			if err := r.cudaFoundation.encodeHCPost(input.Slice((first+row+1)*width, (first+row+2)*width), projection, weights[0], weights[1], weights[2], output.Slice(row*width, (row+1)*width)); err != nil {
				return err
			}
		}
	}
	if post != nil {
		return post.encode(r, input.Slice(width, (rows+1)*width), output, weights[:])
	}
	return nil
}
