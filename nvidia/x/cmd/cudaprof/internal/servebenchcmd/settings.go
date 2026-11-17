package servebenchcmd

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

// settingsState deliberately omits resource values, which can contain secrets.
type settingsState struct {
	Generation uint64
	Versions   map[string]string
}

func parseSettings(value string) (json.RawMessage, error) {
	if value == "" {
		return nil, nil
	}
	data := []byte(value)
	if strings.HasPrefix(value, "@") {
		var err error
		data, err = os.ReadFile(strings.TrimPrefix(value, "@"))
		if err != nil {
			return nil, fmt.Errorf("settings file: %w", err)
		}
	}
	var patch map[string]json.RawMessage
	dec := json.NewDecoder(bytes.NewReader(data))
	if err := dec.Decode(&patch); err != nil || patch == nil {
		return nil, errors.New("settings must be a JSON object or @file")
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		return nil, errors.New("settings has trailing data")
	}
	if len(patch) == 0 {
		return nil, errors.New("settings object is empty")
	}
	return json.Marshal(patch)
}

// settingsRequest does not follow redirects: the admin credential belongs only
// to the named endpoint. Error responses are not copied into benchmark output.
func settingsRequest(ctx context.Context, client *http.Client, method, url, token string, body []byte, dst any) error {
	req, err := http.NewRequestWithContext(ctx, method, url, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("X-Llama-Admin-Token", token)
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	c := *client
	c.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	resp, err := c.Do(req)
	if err != nil {
		return fmt.Errorf("settings %s: %w", method, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("settings %s rejected: HTTP %d", method, resp.StatusCode)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, (1<<20)+1))
	if err != nil {
		return fmt.Errorf("settings %s response: %w", method, err)
	}
	if len(data) > 1<<20 {
		return errors.New("settings response exceeds 1 MiB")
	}
	if err := json.Unmarshal(data, dst); err != nil {
		return fmt.Errorf("settings %s returned invalid JSON", method)
	}
	return nil
}

func readSettings(ctx context.Context, client *http.Client, base, token string) (*settingsState, error) {
	var dump struct {
		Generation uint64 `json:"generation"`
		Resources  map[string]struct {
			Version string `json:"version"`
		} `json:"resources"`
	}
	if err := settingsRequest(ctx, client, http.MethodGet, base+"/debug/config_dump", token, nil, &dump); err != nil {
		return nil, err
	}
	if dump.Generation == 0 || len(dump.Resources) == 0 {
		return nil, errors.New("settings dump is missing generation or resources")
	}
	s := &settingsState{Generation: dump.Generation, Versions: make(map[string]string)}
	for name, resource := range dump.Resources {
		if resource.Version == "" {
			return nil, fmt.Errorf("settings resource %q is missing version", name)
		}
		s.Versions[name] = resource.Version
	}
	return s, nil
}

func applySettings(ctx context.Context, client *http.Client, base, token string, patch []byte, settle time.Duration) (*settingsState, error) {
	if token == "" {
		return nil, errors.New("-settings requires -admin-token")
	}
	if settle < 0 {
		return nil, errors.New("-settings-settle must be nonnegative")
	}
	var ack struct {
		ACK        bool   `json:"ack"`
		Generation uint64 `json:"generation"`
	}
	if err := settingsRequest(ctx, client, http.MethodPatch, base+"/debug/settings", token, patch, &ack); err != nil {
		return nil, err
	}
	if !ack.ACK || ack.Generation == 0 {
		return nil, errors.New("settings update did not return an ACK and generation")
	}
	state, err := readSettings(ctx, client, base, token)
	if err != nil {
		return nil, err
	}
	if state.Generation != ack.Generation {
		return nil, errors.New("settings generation changed after ACK")
	}
	timer := time.NewTimer(settle)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-timer.C:
	}
	if err := checkSettings(ctx, client, base, token, state); err != nil {
		return nil, err
	}
	return state, nil
}

func checkSettings(ctx context.Context, client *http.Client, base, token string, expected *settingsState) error {
	got, err := readSettings(ctx, client, base, token)
	if err != nil {
		return err
	}
	if got.Generation != expected.Generation {
		return errors.New("settings generation changed during arm")
	}
	return nil
}
