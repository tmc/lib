package sglangserver

import "fmt"

//go:generate sh testdata/gen.sh

// This file decodes and encodes the sglang.runtime.v1 messages the server
// uses. Field numbers are those of testdata/sglang.proto.

// decodeGenerateRequest decodes a GenerateRequest.
// It refuses fields that ask for something a token-ID engine cannot do.
func decodeGenerateRequest(b []byte) (*Request, error) {
	req := &Request{Sampling: DefaultSampling()}
	err := fields(b, func(fd field) error {
		var err error
		switch fd.num {
		case 1: // input_ids
			req.Input, err = fd.int32s(req.Input)
		case 2: // sampling_params
			if err = fd.want(wireBytes); err == nil {
				err = decodeSamplingParams(fd.b, &req.Sampling)
			}
		case 3: // stream
			req.Stream, err = fd.bool()
		case 4: // return_logprob
			err = refuseBool(fd, "return_logprob", "log probabilities are not computed")
		case 5: // top_logprobs_num
			err = refuseInt(fd, "top_logprobs_num", "log probabilities are not computed")
		case 7: // rid
			req.ID, err = fd.string()
		case 8: // lora_path
			err = refuseString(fd, "lora_path", "LoRA adapters are not served")
		case 10: // routed_dp_rank
			err = refuseInt(fd, "routed_dp_rank", "the server has one data-parallel rank")
		case 11: // trace_headers
			var k, v string
			if k, v, err = fd.mapEntry(); err == nil {
				if req.TraceHeaders == nil {
					req.TraceHeaders = make(map[string]string)
				}
				req.TraceHeaders[k] = v
			}
		case 12: // session_id
			err = refuseString(fd, "session_id", "sessions are not served")
		case 13: // disaggregated_params
			err = unsupported("disaggregated_params", "prefill/decode disaggregation is not served")
		case 15: // require_reasoning
			err = refuseBool(fd, "require_reasoning", noTokenizer)
		case 16: // max_thinking_tokens
			err = refuseInt(fd, "max_thinking_tokens", noTokenizer)
		case 18: // return_text
			err = refuseBool(fd, "return_text", noTokenizer)
		case 19, 20, 21: // image_data, video_data, audio_data
			err = unsupported("multimodal input", "the engine takes token IDs only")
		}
		// Ignored: logprob_start_len (6), routing_key (9), priority (14),
		// kv_hints (17), and fields added after testdata/sglang.proto.
		return err
	})
	if err != nil {
		return nil, decodeError("GenerateRequest", err)
	}
	return req, nil
}

func decodeSamplingParams(b []byte, s *Sampling) error {
	return fields(b, func(fd field) error {
		var err error
		switch fd.num {
		case 1:
			s.Temperature, err = fd.float32()
		case 2:
			s.TopP, err = fd.float32()
		case 3:
			s.TopK, err = fd.int32()
		case 4:
			s.MinP, err = fd.float32()
		case 5:
			s.FrequencyPenalty, err = fd.float32()
		case 6:
			s.PresencePenalty, err = fd.float32()
		case 7:
			s.RepetitionPenalty, err = fd.float32()
		case 8:
			s.MaxNewTokens, err = fd.int32()
			s.maxNewTokensSet = true
		case 9:
			s.MinNewTokens, err = fd.int32()
		case 10: // stop
			err = unsupported("stop", "stop strings need the tokenizer; use stop_token_ids")
		case 11:
			s.StopTokenIDs, err = fd.int32s(s.StopTokenIDs)
		case 12:
			s.IgnoreEOS, err = fd.bool()
		case 13: // n
			var n int32
			if n, err = fd.int32(); err == nil && n != 1 {
				err = unsupported(fmt.Sprintf("n=%d", n), "the server returns one sequence per request")
			}
		case 14, 15, 17: // json_schema, regex, guided_decoding
			err = unsupported("guided decoding", "the engine does not constrain sampling")
		case 16:
			if err = fd.want(wireVarint); err == nil {
				s.Seed, s.HasSeed = int64(fd.n), true
			}
		}
		return err
	})
}

func refuseBool(fd field, name, why string) error {
	v, err := fd.bool()
	if err == nil && v {
		err = unsupported(name, why)
	}
	return err
}

func refuseInt(fd field, name, why string) error {
	v, err := fd.int32()
	if err == nil && v != 0 {
		err = unsupported(name, why)
	}
	return err
}

func refuseString(fd field, name, why string) error {
	v, err := fd.string()
	if err == nil && v != "" {
		err = unsupported(name, why)
	}
	return err
}

// decodeError makes err an invalid-argument error naming the message.
func decodeError(msg string, err error) error {
	if se, ok := err.(*statusError); ok {
		return se
	}
	return invalidf("decode %s: %v", msg, err)
}

// decodeAbortRequest decodes an AbortRequest.
func decodeAbortRequest(b []byte) (rid string, all bool, err error) {
	err = fields(b, func(fd field) error {
		var err error
		switch fd.num {
		case 1:
			rid, err = fd.string()
		case 2:
			all, err = fd.bool()
		}
		return err
	})
	if err != nil {
		return "", false, decodeError("AbortRequest", err)
	}
	return rid, all, nil
}

// decodeStartProfileRequest decodes a StartProfileRequest.
func decodeStartProfileRequest(b []byte) (dir string, err error) {
	err = fields(b, func(fd field) error {
		var err error
		if fd.num == 1 {
			dir, err = fd.string()
		}
		return err
	})
	if err != nil {
		return "", decodeError("StartProfileRequest", err)
	}
	return dir, nil
}

// decodeEmpty checks a request message with no fields the server reads.
func decodeEmpty(name string, b []byte) error {
	if err := fields(b, func(field) error { return nil }); err != nil {
		return decodeError(name, err)
	}
	return nil
}

// encodeGenerateResponse encodes a GenerateResponse.
func encodeGenerateResponse(ids []int32, meta map[string]string, finished bool) []byte {
	var e encoder
	e.int32s(1, ids)
	e.stringMap(2, meta)
	e.bool(3, finished)
	return e.buf
}

func encodeHealthCheckResponse(healthy bool) []byte {
	var e encoder
	e.bool(1, healthy)
	return e.buf
}

func encodeGetModelInfoResponse(modelPath, jsonInfo string) []byte {
	var e encoder
	e.string(1, modelPath)
	e.string(2, jsonInfo)
	return e.buf
}

func encodeGetServerInfoResponse(jsonInfo string) []byte {
	var e encoder
	e.string(1, jsonInfo)
	return e.buf
}

// A modelCard is a ListModelsResponse ModelCard.
type modelCard struct {
	id, root    string
	maxModelLen int32 // written with explicit presence when positive
}

func encodeListModelsResponse(cards []modelCard) []byte {
	var e encoder
	for _, c := range cards {
		var m encoder
		m.string(1, c.id)
		m.string(2, c.root)
		if c.maxModelLen > 0 {
			m.optInt32(4, c.maxModelLen)
		}
		e.bytes(1, m.buf)
	}
	return e.buf
}

func encodeAbortResponse(success bool) []byte {
	var e encoder
	e.bool(1, success)
	return e.buf
}

func encodeFlushCacheResponse(success bool, message string) []byte {
	var e encoder
	e.bool(1, success)
	e.string(2, message)
	return e.buf
}

// encodeMessageResponse encodes StartProfileResponse and StopProfileResponse,
// which are both a single string field 1.
func encodeMessageResponse(message string) []byte {
	var e encoder
	e.string(1, message)
	return e.buf
}
