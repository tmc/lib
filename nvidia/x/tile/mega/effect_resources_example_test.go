package mega_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func ExampleCheckEligibility_phaseEffectsAndResources() {
	producer := mega.KernelDesc{
		Name:                "rmsnorm_producer",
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
				{Kind: mega.EffectMemory, Resource: "activations", Access: mega.AccessRead, Bytes: 4096},
				{Kind: mega.EffectMemory, Resource: "normed_out", Access: mega.AccessWrite, Bytes: 4096},
			},
			AfterLaunchDependents: []mega.PhaseEffect{
				{Kind: mega.EffectPureCompute},
			},
		},
	}

	consumer := mega.KernelDesc{
		Name:               "gemv_consumer",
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
				{Kind: mega.EffectMemory, Resource: "proj_weights", Access: mega.AccessRead, Bytes: 16384},
			},
			AfterWait: []mega.PhaseEffect{
				{Kind: mega.EffectMemory, Resource: "normed_out", Access: mega.AccessRead, Bytes: 4096},
				{Kind: mega.EffectMemory, Resource: "proj_out", Access: mega.AccessWrite, Bytes: 4096},
			},
		},
	}

	okEl := mega.CheckEligibility("sm_121a", producer, consumer)
	fmt.Printf("safe pair: eligible=%v policy=%s provenance=%s preamble=%v overlapGuaranteed=%v\n",
		okEl.Eligible, okEl.Policy, okEl.Provenance, okEl.ConsumerHasIndependentPreamble, okEl.OverlapGuaranteed)

	// Prematurely reading the producer handoff buffer in BeforeWait is refused.
	badConsumer := consumer
	badConsumer.Effects.BeforeWait = []mega.PhaseEffect{
		{Kind: mega.EffectMemory, Resource: "normed_out", Access: mega.AccessRead, Bytes: 4096},
	}
	hazardEl := mega.CheckEligibility("sm_121a", producer, badConsumer)
	fmt.Printf("premature read: eligible=%v policy=%s\n", hazardEl.Eligible, hazardEl.Policy)

	// Output:
	// safe pair: eligible=true policy=PolicyProgrammatic provenance=ProvenanceOwnerDeclared preamble=true overlapGuaranteed=false
	// premature read: eligible=false policy=PolicyStandardFallback
}

func ExamplePlanAdapter_Evaluate_resourceAndEffectFallback() {
	adapter := mega.NewPlanAdapter("sm_121a")

	producer := mega.KernelDesc{
		Name:                "tmem_producer",
		HasLaunchDependents: true,
		ThreadsPerBlock:     128,
		Resources: &kernel.ResourceRequirements{
			AllocatedRegisters: 32,
			TMEMBytes:          16384,
		},
		Effects: mega.KernelEffects{
			TriggerPlacement: mega.TriggerAfterSharedWrites,
			BeforeLaunchDependents: []mega.PhaseEffect{
				{Kind: mega.EffectMemory, Resource: "handoff", Access: mega.AccessWrite, Bytes: 4096},
			},
		},
	}
	consumer := mega.KernelDesc{
		Name:            "entry_sync_consumer",
		HasWait:         true,
		ThreadsPerBlock: 128,
		Resources: &kernel.ResourceRequirements{
			AllocatedRegisters: 32,
		},
		Effects: mega.KernelEffects{
			WaitPlacement: mega.WaitAtEntryBeforeDependentBody,
			AfterWait: []mega.PhaseEffect{
				{Kind: mega.EffectMemory, Resource: "handoff", Access: mega.AccessRead, Bytes: 4096},
				{Kind: mega.EffectMemory, Resource: "out", Access: mega.AccessWrite, Bytes: 4096},
			},
		},
	}

	// sm_121a (GB10) does not support TMEM; adapter falls back to ordinary dependency.
	el121 := adapter.Evaluate(producer, consumer)
	fmt.Printf("sm_121a policy: %s (eligible=%v)\n", el121.Policy, el121.Eligible)

	// sm_100a supports TMEM; entry-sync consumer is admitted without independent preamble.
	el100 := mega.NewPlanAdapter("sm_100a").Evaluate(producer, consumer)
	fmt.Printf("sm_100a policy: %s (eligible=%v preamble=%v)\n",
		el100.Policy, el100.Eligible, el100.ConsumerHasIndependentPreamble)

	// Output:
	// sm_121a policy: PolicyStandardFallback (eligible=false)
	// sm_100a policy: PolicyProgrammatic (eligible=true preamble=false)
}
