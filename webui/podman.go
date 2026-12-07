// The one engine container, through Podman's Docker-compatible API on its unix socket.
package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"slices"
	"strings"
	"time"
)

const stopTimeout = 90 // seconds the engine gets after SIGTERM before Podman kills it

var ansiRE = regexp.MustCompile(`\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-_])`)

type containerState struct {
	Status    string
	Running   bool
	ExitCode  int
	OOMKilled bool
	Error     string
	StartedAt string
}

func (s *containerState) running() bool {
	return s != nil && (s.Running || s.Status == "running" || s.Status == "paused")
}

// podman talks about one container. Its name comes from the command line only.
type podman struct {
	socket, container string
	client            *http.Client
}

func newPodman(socket, container string) *podman {
	return &podman{socket, container, &http.Client{Transport: &http.Transport{
		DisableKeepAlives: true,
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			var dialer net.Dialer
			return dialer.DialContext(ctx, "unix", socket)
		},
	}}}
}

// call returns the status and body; a status not in ok is an error carrying Podman's message.
func (p *podman) call(method, suffix string, timeout time.Duration, ok ...int) (int, []byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	unreachable := func(err error) error { return fmt.Errorf("cannot reach Podman at %s: %w", p.socket, err) }
	target := "http://podman/containers/" + url.PathEscape(p.container) + suffix
	request, err := http.NewRequestWithContext(ctx, method, target, nil)
	if err != nil {
		return 0, nil, unreachable(err)
	}
	response, err := p.client.Do(request)
	if err != nil {
		var wrapped *url.Error
		if errors.As(err, &wrapped) {
			err = wrapped.Err
		}
		return 0, nil, unreachable(err)
	}
	defer response.Body.Close()
	body, err := io.ReadAll(response.Body)
	if err != nil {
		return 0, nil, unreachable(err)
	}
	if !slices.Contains(ok, response.StatusCode) {
		var reply struct{ Message string }
		if json.Unmarshal(body, &reply) != nil || reply.Message == "" {
			reply.Message = strings.TrimSpace(response.Status + " " + string(body))
		}
		return response.StatusCode, nil, errors.New("Podman: " + reply.Message)
	}
	return response.StatusCode, body, nil
}

// inspect returns the container's state, or nil without an error if there is no such container.
func (p *podman) inspect() (*containerState, error) {
	status, body, err := p.call("GET", "/json", 15*time.Second, http.StatusOK, http.StatusNotFound)
	if err != nil || status == http.StatusNotFound {
		return nil, err
	}
	var reply struct{ State *containerState }
	if json.Unmarshal(body, &reply) != nil || reply.State == nil {
		return nil, errors.New("Podman: unreadable inspect reply")
	}
	return reply.State, nil
}

func (p *podman) start() error {
	_, _, err := p.call("POST", "/start", 2*time.Minute, http.StatusNoContent, http.StatusNotModified)
	return err
}

func (p *podman) stop() error {
	_, _, err := p.call("POST", fmt.Sprintf("/stop?t=%d", stopTimeout), (stopTimeout+30)*time.Second,
		http.StatusNoContent, http.StatusNotModified)
	return err
}

func (p *podman) logs(tail int) ([]byte, error) {
	_, body, err := p.call("GET", fmt.Sprintf("/logs?stdout=1&stderr=1&tail=%d", tail), 15*time.Second, http.StatusOK)
	return body, err
}

// demuxLogs splits the log stream: [stream, 0, 0, 0, size:4] frames, or raw text (a TTY container). A frame is at
// least one line, whether or not Podman left the newline on it.
func demuxLogs(data []byte) []string {
	lines := []string{}
	add := func(chunk []byte) {
		for _, line := range strings.Split(strings.TrimSuffix(string(chunk), "\n"), "\n") {
			lines = append(lines, ansiRE.ReplaceAllString(strings.TrimRight(line, "\r"), ""))
		}
	}
	for len(data) >= 8 && data[0] <= 2 && data[1] == 0 && data[2] == 0 && data[3] == 0 {
		size := int(min(int64(binary.BigEndian.Uint32(data[4:8])), int64(len(data)-8)))
		add(data[8 : 8+size])
		data = data[8+size:]
	}
	if len(data) > 0 {
		add(data)
	}
	return lines
}

// parseTime turns Podman's RFC 3339 time into unix seconds; nil for never (year 1).
func parseTime(stamp string) *float64 {
	t, err := time.Parse(time.RFC3339Nano, stamp)
	if err != nil || t.Year() <= 1 {
		return nil
	}
	seconds := float64(t.UnixNano()) / 1e9
	return &seconds
}
