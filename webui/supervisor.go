// Supervisor engine runtime over a dedicated faf-supervisor UNIX socket.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strconv"
	"strings"
	"time"
)

type supervisorRuntime struct {
	socket string
	client *http.Client
}

func newSupervisor(socket string) *supervisorRuntime {
	return &supervisorRuntime{
		socket: socket,
		client: &http.Client{Transport: &http.Transport{
			DisableKeepAlives: true,
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				var dialer net.Dialer
				return dialer.DialContext(ctx, "unix", socket)
			},
		}},
	}
}

func (s *supervisorRuntime) kind() string   { return "supervisor" }
func (s *supervisorRuntime) target() string { return s.socket }
func (s *supervisorRuntime) missingMsg() string {
	return fmt.Sprintf("supervisor socket not found at %s", s.socket)
}
func (s *supervisorRuntime) unavailableHint() string {
	return "sudo systemctl enable --now faf-server || podman compose up -d"
}
func (s *supervisorRuntime) missingHint() string {
	return "ensure faf-supervisor is running with --socket " + s.socket
}

func (s *supervisorRuntime) call(method, path string, timeout time.Duration, ok ...int) (int, []byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	unreachable := func(err error) error { return fmt.Errorf("cannot reach supervisor at %s: %w", s.socket, err) }
	req, err := http.NewRequestWithContext(ctx, method, "http://supervisor"+path, nil)
	if err != nil {
		return 0, nil, unreachable(err)
	}
	resp, err := s.client.Do(req)
	if err != nil {
		return 0, nil, unreachable(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return 0, nil, unreachable(err)
	}
	for _, code := range ok {
		if resp.StatusCode == code {
			return resp.StatusCode, body, nil
		}
	}
	var reply struct{ Message string }
	if json.Unmarshal(body, &reply) != nil || reply.Message == "" {
		reply.Message = strings.TrimSpace(resp.Status + " " + string(body))
	}
	return resp.StatusCode, nil, errors.New("supervisor: " + reply.Message)
}

func (s *supervisorRuntime) inspect() (*runtimeState, error) {
	_, body, err := s.call("GET", "/v1/status", 15*time.Second, http.StatusOK)
	if err != nil {
		return nil, err
	}
	var st runtimeState
	if json.Unmarshal(body, &st) != nil || st.Status == "" {
		return nil, errors.New("supervisor: unreadable status reply")
	}
	return &st, nil
}

func (s *supervisorRuntime) start() error {
	_, _, err := s.call("POST", "/v1/start", 30*time.Second, http.StatusNoContent, http.StatusNotModified)
	return err
}

func (s *supervisorRuntime) stop() error {
	_, _, err := s.call("POST", "/v1/stop", 2*time.Minute, http.StatusNoContent, http.StatusNotModified)
	return err
}

func (s *supervisorRuntime) callJSON(method, path string, payload any, timeout time.Duration, ok ...int) (int, []byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	unreachable := func(err error) error { return fmt.Errorf("cannot reach supervisor at %s: %w", s.socket, err) }
	var bodyReader io.Reader
	if payload != nil {
		b, err := json.Marshal(payload)
		if err != nil {
			return 0, nil, err
		}
		bodyReader = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, "http://supervisor"+path, bodyReader)
	if err != nil {
		return 0, nil, unreachable(err)
	}
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := s.client.Do(req)
	if err != nil {
		return 0, nil, unreachable(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return 0, nil, unreachable(err)
	}
	for _, code := range ok {
		if resp.StatusCode == code {
			return resp.StatusCode, body, nil
		}
	}
	var reply struct{ Message string }
	if json.Unmarshal(body, &reply) != nil || reply.Message == "" {
		reply.Message = strings.TrimSpace(resp.Status + " " + string(body))
	}
	return resp.StatusCode, nil, errors.New("supervisor: " + reply.Message)
}

func (s *supervisorRuntime) checkPaths(checks []pathCheckRequest) (runtimeEnvInfo, []pathCheckResult, error) {
	_, body, err := s.callJSON("POST", "/v1/check-paths", map[string]any{"checks": checks}, 5*time.Second, http.StatusOK)
	if err != nil {
		return runtimeEnvInfo{}, nil, err
	}
	var reply struct {
		DeployMode string            `json:"deploy_mode"`
		EngineUser string            `json:"engine_user"`
		Results    []pathCheckResult `json:"results"`
	}
	if err := json.Unmarshal(body, &reply); err != nil {
		return runtimeEnvInfo{}, nil, err
	}
	return runtimeEnvInfo{DeployMode: reply.DeployMode, EngineUser: reply.EngineUser}, reply.Results, nil
}

func (s *supervisorRuntime) logs(tail int) ([]string, error) {
	_, body, err := s.call("GET", "/v1/logs?tail="+strconv.Itoa(tail), 15*time.Second, http.StatusOK)
	if err != nil {
		return nil, err
	}
	var lines []string
	for _, line := range strings.Split(strings.TrimRight(string(body), "\r\n"), "\n") {
		if line != "" {
			lines = append(lines, line)
		}
	}
	return lines, nil
}
