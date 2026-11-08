#!/bin/bash
# queue.sh — install the guarded binary and queue the bf16 and f32 ABBA arms, in order, under gpu-lock.
B=$HOME/tmp/lib-wt-llama-megakernel/20261106-bench
cd "$B" || exit 1
[ -f llama-infer.guard ] && mv llama-infer.guard llama-infer && chmod +x llama-infer
md5sum llama-infer
WL="-n 64 -warmup 4 -concurrency 1,4,16 -prompt-len uniform:200:400 -output-len 128 -seed 1"
export OURS_COMMIT=6025b4208+uncommitted-build-fix GPU_LOCK_EXPECT=1200
q() {
	name=$1
	shift
	(setsid nohup gpu-lock -- "$@" > "$name.txt" 2>&1 < /dev/null &)
	sleep 3 # keep ticket order
	echo "queued $name"
}
q ours-bf16-1 ./arm.sh ours Llama-3.2-1B-Instruct ours-bf16-1 $WL
q ours-f32-1 env PREC=f32 ./arm.sh ours Llama-3.2-1B-Instruct ours-f32-1 $WL
q vllm-f32-1 env PREC=f32 ./arm.sh vllm Llama-3.2-1B-Instruct vllm-f32-1 $WL
q vllm-f32-2 env PREC=f32 ./arm.sh vllm Llama-3.2-1B-Instruct vllm-f32-2 $WL
q ours-f32-2 env PREC=f32 ./arm.sh ours Llama-3.2-1B-Instruct ours-f32-2 $WL
q vllm-2 ./arm.sh vllm Llama-3.2-1B-Instruct vllm-2 $WL
