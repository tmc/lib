#!/bin/sh
# gen.sh encodes each messages/*.txtpb with protoc into messages/*.hex,
# the encoded bytes in hexadecimal, so the fixtures are text.
# The message type is named by the file's "# proto-message:" line.
# Run from the package directory: go generate.
set -e
cd "$(dirname "$0")"
protoc --version >messages/PROTOC_VERSION
for f in messages/*.txtpb; do
	type=$(sed -n 's/^# proto-message: //p' "$f")
	protoc --encode="$type" --deterministic_output -I . sglang.proto <"$f" | od -An -v -tx1 | sed "s/^ *//; s/ *$//; /^$/d" >"${f%.txtpb}.hex"
done
