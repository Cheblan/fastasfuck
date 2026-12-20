// Bare-metal systemd engine runtime (system or --user) via systemctl and journalctl.
package main

import (
	"context"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

type cmdRunner func(ctx context.Context, name string, args ...string) ([]byte, error)

type systemdRuntime struct {
	user bool
	unit string
	run  cmdRunner
}

func newSystemdRuntime(user bool, unit string) *systemdRuntime {
	return &systemdRuntime{
		user: user,
		unit: unit,
		run: func(ctx context.Context, name string, args ...string) ([]byte, error) {
			return exec.CommandContext(ctx, name, args...).CombinedOutput()
		},
	}
}

func (s *systemdRuntime) kind() string {
	if s.user {
		return "systemd-user"
	}
	return "systemd"
}

func (s *systemdRuntime) target() string { return s.unit }

func (s *systemdRuntime) missingMsg() string {
	return fmt.Sprintf("there is no systemd unit named %s", s.unit)
}

func (s *systemdRuntime) unavailableHint() string {
	if s.user {
		return "systemctl --user status"
	}
	return "systemctl status"
}

func (s *systemdRuntime) missingHint() string {
	if s.user {
		return "systemctl --user daemon-reload && systemctl --user enable " + s.unit
	}
	return "sudo cp deploy/faf-server.service /etc/systemd/system/ && sudo systemctl daemon-reload"
}

func (s *systemdRuntime) ctlArgs(rest ...string) []string {
	if s.user {
		return append([]string{"--user"}, rest...)
	}
	return rest
}

func (s *systemdRuntime) inspect() (*runtimeState, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	args := s.ctlArgs("show", s.unit, "--no-pager",
		"--property=LoadState,ActiveState,SubState,Result,ExecMainStatus,ExecMainStartTimestampUSec")
	out, err := s.run(ctx, "systemctl", args...)
	if err != nil {
		msg := strings.TrimSpace(string(out))
		if msg == "" {
			msg = err.Error()
		}
		return nil, fmt.Errorf("cannot reach systemd: %s", msg)
	}
	props := map[string]string{}
	for _, line := range strings.Split(string(out), "\n") {
		if k, v, ok := strings.Cut(strings.TrimRight(line, "\r"), "="); ok {
			props[k] = v
		}
	}
	if props["LoadState"] == "" && props["ActiveState"] == "" {
		return nil, fmt.Errorf("systemd: unreadable show output for %s", s.unit)
	}
	if props["LoadState"] == "not-found" {
		return nil, nil
	}

	st := &runtimeState{
		Status: props["ActiveState"],
	}
	if us, err := strconv.ParseInt(props["ExecMainStartTimestampUSec"], 10, 64); err == nil && us > 0 {
		st.StartedAt = time.UnixMicro(us).UTC().Format(time.RFC3339Nano)
	}
	if code, err := strconv.Atoi(props["ExecMainStatus"]); err == nil {
		st.ExitCode = code
	}
	result := props["Result"]
	if result == "oom-kill" {
		st.OOMKilled = true
		st.Error = "oom-kill"
	}

	switch props["ActiveState"] {
	case "active", "activating", "reloading":
		st.Running = true
		st.Status = "running"
	case "deactivating":
		st.Status = "stopping"
	case "failed":
		st.Status = "failed"
		if st.ExitCode == 0 {
			st.ExitCode = 1
		}
		if st.Error == "" && result != "" && result != "success" {
			st.Error = result
		}
	default:
		st.Status = "stopped"
	}
	return st, nil
}

func (s *systemdRuntime) start() error {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	out, err := s.run(ctx, "systemctl", s.ctlArgs("start", s.unit)...)
	if err != nil {
		msg := strings.TrimSpace(string(out))
		if msg == "" {
			msg = err.Error()
		}
		return fmt.Errorf("systemd start %s: %s", s.unit, msg)
	}
	return nil
}

func (s *systemdRuntime) stop() error {
	ctx, cancel := context.WithTimeout(context.Background(), (stopTimeout+30)*time.Second)
	defer cancel()
	out, err := s.run(ctx, "systemctl", s.ctlArgs("stop", s.unit)...)
	if err != nil {
		msg := strings.TrimSpace(string(out))
		if msg == "" {
			msg = err.Error()
		}
		return fmt.Errorf("systemd stop %s: %s", s.unit, msg)
	}
	return nil
}

func (s *systemdRuntime) logs(tail int) ([]string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	args := s.ctlArgs("-u", s.unit, "-n", strconv.Itoa(tail), "--no-pager", "-o", "cat")
	out, err := s.run(ctx, "journalctl", args...)
	if err != nil {
		msg := strings.TrimSpace(string(out))
		if msg == "" {
			msg = err.Error()
		}
		return nil, fmt.Errorf("journalctl %s: %s", s.unit, msg)
	}
	text := strings.TrimSuffix(string(out), "\n")
	if text == "" {
		return []string{}, nil
	}
	raw := strings.Split(text, "\n")
	lines := make([]string, 0, len(raw))
	for _, line := range raw {
		lines = append(lines, ansiRE.ReplaceAllString(strings.TrimRight(line, "\r"), ""))
	}
	return lines[max(0, len(lines)-tail):], nil
}
