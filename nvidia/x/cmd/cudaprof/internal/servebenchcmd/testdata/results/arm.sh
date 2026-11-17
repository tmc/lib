#!/bin/bash
# arm.sh ENGINE MODEL TAG [servebench args...]
#
# Starts ENGINE (ours or vllm) serving MODEL on GPU 0, waits until it
# answers, runs servebench with the given args writing results/TAG.json,
# and stops the engine. Run it under gpu-lock.
B=$HOME/tmp/lib-wt-llama-megakernel/20261106-bench
engine=$1 model=$2 tag=$3
shift 3
cd "$B" || exit 1
mkdir -p results logs
export CUDA_VISIBLE_DEVICES=0
port=8090
case ${PREC:-bf16} in bf16) vdtype=bfloat16 ;; f16) vdtype=float16 ;; f32) vdtype=float32 ;; esac
log=logs/$tag.server.log
echo "== $(date -u +%FT%TZ) arm $tag: $engine $model" >&2
nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid,used_memory --format=csv >&2
case $engine in
ours)
	LD_LIBRARY_PATH=/usr/local/cuda/lib64 ./llama-infer -serve -http 127.0.0.1:$port \
		-path "models/$model" -model llama3.2-1b -precision "${PREC:-bf16}" -max-seq-len 2048 > "$log" 2>&1 &
	eargs=(-engine llama-infer -engine-version "examples/llama-infer" -engine-commit "${OURS_COMMIT:-unknown}" -served-model "$model")
	;;
vllm)
	. venv/bin/activate
	vllm serve "models/$model" --served-model-name "$model" --host 127.0.0.1 --port $port \
		--dtype "$vdtype" --max-model-len 2048 --gpu-memory-utilization 0.85 > "$log" 2>&1 &
	vv=$(python -c 'import vllm; print(vllm.__version__)')
	eargs=(-engine vllm -engine-version "$vv" -engine-commit "pypi-$vv" -served-model "$model")
	;;
*)
	echo "unknown engine $engine" >&2
	exit 2
	;;
esac
pid=$!
trap 'kill $pid 2>/dev/null; sleep 3; kill -9 $pid 2>/dev/null; pkill -9 -P $pid 2>/dev/null' EXIT
ready=0
for i in $(seq 1 300); do
	if ! kill -0 $pid 2>/dev/null; then
		echo "arm $tag: server exited during startup; tail of $log:" >&2
		tail -40 "$log" >&2
		exit 3
	fi
	if curl -sf -m 2 http://127.0.0.1:$port/v1/models > /dev/null; then
		ready=1
		break
	fi
	sleep 2
done
if [ $ready = 0 ]; then
	echo "arm $tag: server not ready after 600s" >&2
	tail -40 "$log" >&2
	exit 4
fi
echo "arm $tag: ready after $((i * 2))s" >&2
case $model in
Llama-3.2-1B-Instruct) hf=unsloth/Llama-3.2-1B-Instruct rev=5a8abab4a5d6f164389b1079fb721cfab8d7126c ;;
Qwen2.5-1.5B-Instruct) hf=Qwen/Qwen2.5-1.5B-Instruct rev=989aa7980e4cf806f80c7fef2b1adb7bc71aa306 ;;
esac
./servebench run -url http://127.0.0.1:$port -engine-pid $pid "${eargs[@]}" \
	-model "$hf" -model-revision "$rev" -dtype "${PREC:-bf16}" \
	-gpu 0 -o "results/$tag.json" "$@"
rc=$?
echo "arm $tag: servebench rc=$rc" >&2
tail -5 "$log" >&2
exit $rc
