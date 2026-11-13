package spantrace

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

const (
	contentTypeProtobuf = "application/x-protobuf"
	contentTypeJSON     = "application/json"
)

// export runs until the queue is closed, writing and posting batches.
func (t *Tracer) export() {
	defer close(t.done)
	var (
		batch []cudaotlp.Span
		first error // first error since the last flush
	)
	send := func() {
		if len(batch) == 0 {
			return
		}
		if err := t.send(batch); err != nil && first == nil {
			first = err
		}
		batch = batch[:0]
	}
	for it := range t.queue {
		if it.flush != nil {
			send()
			it.flush <- first
			first = nil
			continue
		}
		batch = append(batch, it.span)
		// Take what else is waiting, up to a batch.
		for len(batch) < maxBatch {
			select {
			case it, ok := <-t.queue:
				if !ok {
					send()
					return
				}
				if it.flush != nil {
					send()
					it.flush <- first
					first = nil
					continue
				}
				batch = append(batch, it.span)
				continue
			default:
			}
			break
		}
		send()
	}
}

// send exports one batch to every destination and counts the result.
func (t *Tracer) send(batch []cudaotlp.Span) error {
	n := int64(len(batch))
	var rejected int64
	err := func() error {
		var js []byte
		if t.cfg.Writer != nil || t.cfg.JSON {
			b, err := cudaotlp.MarshalTracesJSON(batch, &t.enc)
			if err != nil {
				return err
			}
			var buf bytes.Buffer
			if err := json.Compact(&buf, b); err != nil {
				return err
			}
			buf.WriteByte('\n')
			js = buf.Bytes()
		}
		if t.cfg.Writer != nil {
			if _, err := t.cfg.Writer.Write(js); err != nil {
				return fmt.Errorf("write: %w", err)
			}
		}
		if t.cfg.Endpoint == "" {
			return nil
		}
		body := js
		if !t.cfg.JSON {
			b, err := cudaotlp.MarshalTraces(batch, &t.enc)
			if err != nil {
				return err
			}
			body = b
		}
		ctx, cancel := context.WithTimeout(t.ctx, t.cfg.Timeout)
		defer cancel()
		res, err := Post(ctx, t.cfg.Client, t.cfg.Endpoint, t.header, body)
		if err != nil {
			return err
		}
		rejected = min(n, res.Rejected)
		if rejected > 0 {
			return fmt.Errorf("collector rejected %d of %d spans: %s", rejected, n, res.Message)
		}
		return nil
	}()
	if err != nil {
		err = fmt.Errorf("spantrace: export %d spans: %w", n, err)
		t.logf("%v", err)
		if rejected > 0 {
			t.dropped.Add(rejected)
			t.exported.Add(n - rejected)
		} else {
			t.dropped.Add(n)
		}
		return err
	}
	t.exported.Add(n)
	return nil
}

// A Result is a collector's answer to one export request.
type Result struct {
	Status   int    // HTTP status code
	Rejected int64  // spans the collector reported rejecting
	Message  string // the collector's error message, if any
}

// Post sends body, an encoded OTLP ExportTraceServiceRequest, to an
// OTLP/HTTP traces endpoint, and decodes the collector's partial-success
// answer. The request carries header; its Content-Type defaults to
// application/x-protobuf and must be application/json for an OTLP/JSON
// body. A nil client means [http.DefaultClient].
//
// A status other than 2xx is an error; the Result then holds the status
// and the start of the response body as Message.
func Post(ctx context.Context, client *http.Client, endpoint string, header http.Header, body []byte) (Result, error) {
	if client == nil {
		client = http.DefaultClient
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return Result{}, fmt.Errorf("spantrace: post: %w", err)
	}
	for k, v := range header {
		req.Header[k] = v
	}
	if req.Header.Get("Content-Type") == "" {
		req.Header.Set("Content-Type", contentTypeProtobuf)
	}
	resp, err := client.Do(req)
	if err != nil {
		return Result{}, fmt.Errorf("spantrace: post: %w", err)
	}
	defer resp.Body.Close()
	res := Result{Status: resp.StatusCode}
	b, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return res, fmt.Errorf("spantrace: post: read response: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		msg := strings.TrimSpace(string(b))
		if len(msg) > 256 {
			msg = msg[:256]
		}
		res.Message = msg
		return res, fmt.Errorf("spantrace: post: status %d: %s", resp.StatusCode, msg)
	}
	if len(b) == 0 {
		return res, nil
	}
	if mt, _, _ := mime.ParseMediaType(resp.Header.Get("Content-Type")); mt == contentTypeJSON {
		res.Rejected, res.Message, err = decodeJSONResponse(b)
	} else {
		var r int
		r, res.Message, err = cudaotlp.DecodeExportResponse(b)
		res.Rejected = int64(r)
	}
	if err != nil {
		return res, fmt.Errorf("spantrace: post: decode response: %w", err)
	}
	return res, nil
}

// decodeJSONResponse decodes an OTLP/JSON ExportTraceServiceResponse.
func decodeJSONResponse(b []byte) (rejected int64, msg string, err error) {
	var r struct {
		PartialSuccess struct {
			RejectedSpans json.RawMessage `json:"rejectedSpans"`
			ErrorMessage  string          `json:"errorMessage"`
		} `json:"partialSuccess"`
	}
	if err := json.Unmarshal(b, &r); err != nil {
		return 0, "", err
	}
	if raw := r.PartialSuccess.RejectedSpans; len(raw) > 0 {
		s, err := strconv.Unquote(string(raw))
		if err != nil {
			s = string(raw) // a plain number
		}
		if rejected, err = strconv.ParseInt(s, 10, 64); err != nil {
			return 0, "", errors.New("invalid rejectedSpans " + string(raw))
		}
	}
	return rejected, r.PartialSuccess.ErrorMessage, nil
}
