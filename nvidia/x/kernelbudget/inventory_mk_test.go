package kernelbudget

// mk is the model-agnostic megakernel example, package main of the
// examples module. The test reads its embedded sources and its integer
// constants; it cannot import it.
const mk = "examples/mk"

// mkTestOnly is the skip reason for an mk source that only tests compile.
func mkTestOnly(file, v, accessor, tests string) string {
	return "test-only: " + file + " is compiled only by " + tests + " (cudatest.CompileSource); no non-test file in " + mk +
		" passes " + v + " or " + accessor + "() to a compiler (grep of both; package main, so nothing outside imports them)"
}

// mkUncompiled is the skip reason for an mk source that nothing compiles:
// its tests only search the text for kernel names.
func mkUncompiled(file, v, accessor, tests string) string {
	return "not built by any non-test code path: " + file + " is embedded as " + v + " and returned by " + accessor +
		"(), whose only callers are " + tests + ", which search the text and compile nothing (grep of both; package main, so nothing outside imports them)"
}

// mkGenerated is the gap reason for a candidate generator: shipped, but
// the source exists only once Go code in package main of the examples
// module, which the nvidia module cannot import, has run.
func mkGenerated(gen, callers string) string {
	return "built at run time by " + gen + " in package main of the examples module, compiled by cudatest.CompileSource or nvcc --ptx under " +
		callers + "; the census cannot run it. Unblock by moving the generator into a package the nvidia module imports, " +
		"or by committing its canonical outputs under examples/mk/testdata with an mk test that they equal the generator's"
}

var mkSites = map[string]site{
	mk + "/arch_ops.cu":       {n: 4, skip: mkUncompiled("arch_ops.cu", "archOpsCUSource", "ArchOpsCUSource", "arch_ops_test.go and arch_ops_rope_test.go (ropecheck.Check, a regexp check)")},
	mk + "/kernels.cu":        {n: 23, gap: examplesGap},
	mk + "/moe_ops.cu":        {n: 35, skip: mkTestOnly("moe_ops.cu", "embeddedMoEOpsKernelsCU", "MoEOpsKernelsCUSource", "moe_ops_native_test.go")},
	mk + "/paged_kv.cu":       {n: 3, skip: mkUncompiled("paged_kv.cu", "pagedKVCUSource", "PagedKVCUSource", "paged_kv_test.go")},
	mk + "/pipeline_unix.go":  {n: 1, gap: mkGenerated("synthesizeCandidateCUDASource (pipeline_unix.go:565), one kernel per CandidateRecord", "mk bench -native (ExecuteAndTimePipelineCandidateNative, native_exec.go:2171)")},
	mk + "/sampling.cu":       {n: 3, skip: mkUncompiled("sampling.cu", "samplingCUSource", "SamplingCUSource", "infer_test.go")},
	mk + "/search_space.go":   {n: 6, gap: mkGenerated("GenerateCandidateCUDASource (search_space.go:766) for EnumerateSearchSpace's candidates", "mk search -native (search_engine.go:1697, RunEndToEndSearch; NativeCandidateRunner, native_exec.go:1529, 1582)")},
	mk + "/serve_step.cu":     {n: 7, gap: examplesGap},
	mk + "/ssm_ops.cu":        {n: 3, skip: mkUncompiled("ssm_ops.cu", "ssmOpsCUSource", "SSMOpsCUSource", "ssm_ops_test.go")},
	mk + "/verify_kernels.cu": {n: 9, skip: mkTestOnly("verify_kernels.cu", "verifyKernelsCUSource", "VerifyKernelsCUSource", "native_test.go")},
}
