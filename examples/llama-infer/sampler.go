package main

// SamplerConfig is the sampling contract of one sequence. The zero value,
// and any value with Temperature 0, selects the greedy argmax token.
//
// Method "sample" draws each token from the softmax of the logits divided
// by Temperature, restricted to the tokens that pass TopK, TopP and MinP;
// Seed keys the draws. A backend that cannot honor a non-greedy
// SamplerConfig must refuse it rather than decode greedily.
type SamplerConfig struct {
	Method      string // "", "argmax" or "sample"
	Temperature float32
	// TopK keeps the tokens with fewer than TopK tokens of larger logit;
	// 0 keeps all.
	TopK int
	// TopP keeps the tokens whose larger-logit tokens hold at most TopP of
	// the probability; 0 and 1 keep all.
	TopP float32
	// MinP keeps the tokens of probability at least MinP times the
	// largest; 0 keeps all.
	MinP float32
	Seed uint64
}

// Greedy reports whether c selects the argmax token.
func (c SamplerConfig) Greedy() bool {
	return (c.Method == "" || c.Method == "argmax") && c.Temperature == 0
}
