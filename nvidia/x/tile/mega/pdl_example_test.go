package mega_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func ExampleCheckEligibility() {
	producer := mega.KernelDesc{
		Name:                "rms_norm",
		HasLaunchDependents: true,
		ThreadsPerBlock:     128,
		Resources: &kernel.ResourceRequirements{
			StaticSharedMemory: 4096,
			AllocatedRegisters: 32,
			PeakLiveGPR:        24,
		},
		Effects: mega.KernelEffects{
			TriggerPlacement: mega.TriggerAfterSharedWrites,
			BeforeLaunchDependents: []mega.PhaseEffect{
				{Kind: mega.EffectMemory, Resource: "x", Access: mega.AccessRead, Bytes: 4096},
				{Kind: mega.EffectMemory, Resource: "normed", Access: mega.AccessWrite, Bytes: 4096},
			},
			AfterLaunchDependents: []mega.PhaseEffect{
				{Kind: mega.EffectPureCompute},
			},
		},
	}
	consumer := mega.KernelDesc{
		Name:               "gemv_projection",
		HasWait:            true,
		HasIndependentWork: true,
		ThreadsPerBlock:    128,
		Resources: &kernel.ResourceRequirements{
			StaticSharedMemory: 4096,
			AllocatedRegisters: 32,
			PeakLiveGPR:        24,
		},
		Effects: mega.KernelEffects{
			WaitPlacement: mega.WaitAfterIndependentPreamble,
			BeforeWait: []mega.PhaseEffect{
				{Kind: mega.EffectMemory, Resource: "w_proj", Access: mega.AccessRead, Bytes: 16384},
			},
			AfterWait: []mega.PhaseEffect{
				{Kind: mega.EffectMemory, Resource: "normed", Access: mega.AccessRead, Bytes: 4096},
				{Kind: mega.EffectMemory, Resource: "out", Access: mega.AccessWrite, Bytes: 4096},
			},
		},
	}

	el := mega.CheckEligibility("sm_90", producer, consumer)
	fmt.Printf("sm_90 eligible: %v (policy: %s)\n", el.Eligible, el.Policy)

	// Architecture below sm_90
	elLegacy := mega.CheckEligibility("sm_80", producer, consumer)
	fmt.Printf("sm_80 eligible: %v (policy: %s)\n", elLegacy.Eligible, elLegacy.Policy)

	// Output:
	// sm_90 eligible: true (policy: PolicyProgrammatic)
	// sm_80 eligible: false (policy: PolicyStandardFallback)
}

func ExamplePlanAdapter() {
	adapter := mega.NewPlanAdapter("sm_100a")

	prod := mega.KernelDesc{
		Name:                "gemv_stage1",
		HasLaunchDependents: true,
		ThreadsPerBlock:     256,
		Resources: &kernel.ResourceRequirements{
			StaticSharedMemory: 8192,
			AllocatedRegisters: 40,
			PeakLiveGPR:        32,
		},
		Effects: mega.KernelEffects{
			TriggerPlacement: mega.TriggerAfterSharedWrites,
			BeforeLaunchDependents: []mega.PhaseEffect{
				{Kind: mega.EffectMemory, Resource: "x", Access: mega.AccessRead, Bytes: 8192},
				{Kind: mega.EffectMemory, Resource: "stage1_out", Access: mega.AccessWrite, Bytes: 8192},
			},
		},
	}
	cons := mega.KernelDesc{
		Name:               "gemv_stage2",
		HasWait:            true,
		HasIndependentWork: true,
		ThreadsPerBlock:    256,
		Resources: &kernel.ResourceRequirements{
			StaticSharedMemory: 8192,
			AllocatedRegisters: 40,
			PeakLiveGPR:        32,
		},
		Effects: mega.KernelEffects{
			WaitPlacement: mega.WaitAfterIndependentPreamble,
			BeforeWait: []mega.PhaseEffect{
				{Kind: mega.EffectMemory, Resource: "w2", Access: mega.AccessRead, Bytes: 32768},
			},
			AfterWait: []mega.PhaseEffect{
				{Kind: mega.EffectMemory, Resource: "stage1_out", Access: mega.AccessRead, Bytes: 8192},
				{Kind: mega.EffectMemory, Resource: "y", Access: mega.AccessWrite, Bytes: 8192},
			},
		},
	}

	el := adapter.Evaluate(prod, cons)
	fmt.Printf("policy: %s\n", el.Policy)

	// Output:
	// policy: PolicyProgrammatic
}
