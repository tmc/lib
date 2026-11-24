package ckpt_test

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/nn/ckpt"
)

type exampleTarget struct{ reinits int }

func (t *exampleTarget) Reinit(context.Context) error { t.reinits++; return nil }

type exampleStrategy struct {
	name string
	fail bool
}

func (s exampleStrategy) Name() string                               { return s.name }
func (s exampleStrategy) Available(context.Context) (bool, error)    { return true, nil }
func (s exampleStrategy) Prepare(context.Context, ckpt.Target) error { return nil }
func (s exampleStrategy) Load(context.Context, ckpt.Target) error {
	if s.fail {
		return &ckpt.StrategyError{Strategy: s.name, Mutated: true, Err: errors.New("miss")}
	}
	return nil
}
func (s exampleStrategy) Finalize(context.Context, ckpt.Target) error { return nil }
func (s exampleStrategy) Abort(context.Context, ckpt.Target) error    { return nil }
func (s exampleStrategy) Rollback(context.Context) error              { return nil }

func ExampleChain_Run() {
	dst := &exampleTarget{}
	chain := &ckpt.Chain{
		Strategies: []ckpt.Strategy{
			exampleStrategy{name: "rdma", fail: true},
			exampleStrategy{name: "default"},
		},
	}
	winner, err := chain.Run(context.Background(), dst)
	fmt.Println(winner, dst.reinits, err)
	// Output:
	// default 1 <nil>
}

func ExampleSelectShards() {
	idx := `{"weight_map":{"model.w":"s1.safetensors","mtp.w":"s2.safetensors"}}`
	avail := []string{"/ckpt/s1.safetensors", "/ckpt/s2.safetensors"}
	rule := func(name, role string) bool { return !strings.HasPrefix(name, "mtp.") }
	selected, err := ckpt.SelectShards(strings.NewReader(idx), avail, "main", rule)
	fmt.Println(selected, err)
	// Output:
	// [/ckpt/s1.safetensors] <nil>
}

func ExampleValidateScales() {
	mirrors, err := ckpt.ValidateScales([]ckpt.ScaleSpec{
		{Name: "k_scale", Values: []float32{0.5, 2.0, 1.25}},
	})
	fmt.Println(mirrors["k_scale"], err)
	// Output:
	// 2 <nil>
}
