package main

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
)

func TestSystemdInspectStates(t *testing.T) {
	cases := []struct {
		name        string
		user        bool
		out         string
		err         error
		wantNil     bool
		wantErr     bool
		wantRunning bool
		wantStatus  string
		wantExit    int
		wantOOM     bool
		wantStart   bool
	}{
		{
			name: "active",
			user: true,
			out: "LoadState=loaded\nActiveState=active\nSubState=running\nResult=success\n" +
				"ExecMainStatus=0\nExecMainStartTimestampUSec=1700000000000000\n",
			wantRunning: true,
			wantStatus:  "running",
			wantStart:   true,
		},
		{
			name: "activating",
			user: true,
			out: "LoadState=loaded\nActiveState=activating\nSubState=start\nResult=success\n" +
				"ExecMainStatus=0\nExecMainStartTimestampUSec=1700000000000000\n",
			wantRunning: true,
			wantStatus:  "running",
			wantStart:   true,
		},
		{
			name:       "deactivating",
			out:        "LoadState=loaded\nActiveState=deactivating\nSubState=stop-sigterm\nResult=success\nExecMainStatus=0\nExecMainStartTimestampUSec=1700000000000000\n",
			wantStatus: "stopping",
			wantStart:  true,
		},
		{
			name:       "not-found",
			out:        "LoadState=not-found\nActiveState=inactive\nSubState=dead\nResult=success\nExecMainStatus=0\nExecMainStartTimestampUSec=0\n",
			wantNil:    true,
		},
		{
			name:       "oom-kill",
			out:        "LoadState=loaded\nActiveState=failed\nSubState=failed\nResult=oom-kill\nExecMainStatus=137\nExecMainStartTimestampUSec=1700000000000000\n",
			wantStatus: "failed",
			wantExit:   137,
			wantOOM:    true,
			wantStart:  true,
		},
		{
			name:       "failed-zero-exit",
			out:        "LoadState=loaded\nActiveState=failed\nSubState=failed\nResult=signal\nExecMainStatus=0\nExecMainStartTimestampUSec=1700000000000000\n",
			wantStatus: "failed",
			wantExit:   1,
			wantStart:  true,
		},
		{
			name:    "unreachable",
			err:     errors.New("dbus offline"),
			wantErr: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rt := newSystemdRuntime(tc.user, "faf-test.service")
			rt.run = func(_ context.Context, name string, args ...string) ([]byte, error) {
				if name != "systemctl" {
					t.Fatalf("unexpected binary %q", name)
				}
				if tc.user && (len(args) == 0 || args[0] != "--user") {
					t.Fatalf("expected --user flag, got %v", args)
				}
				if !tc.user && len(args) > 0 && args[0] == "--user" {
					t.Fatalf("unexpected --user flag: %v", args)
				}
				return []byte(tc.out), tc.err
			}
			st, err := rt.inspect()
			if tc.wantErr {
				if err == nil {
					t.Fatal("expected error")
				}
				return
			}
			must(t, err)
			if tc.wantNil {
				if st != nil {
					t.Fatalf("expected nil state, got %+v", st)
				}
				return
			}
			if st.running() != tc.wantRunning || st.Status != tc.wantStatus || st.ExitCode != tc.wantExit || st.OOMKilled != tc.wantOOM {
				t.Fatalf("got %+v", st)
			}
			if tc.wantStart && parseTime(st.StartedAt) == nil {
				t.Fatalf("expected valid StartedAt, got %q", st.StartedAt)
			}
		})
	}
}

func TestSystemdLogsAndLifecycle(t *testing.T) {
	var mu sync.Mutex
	active := false
	var calls []string

	rt := newSystemdRuntime(true, "faf-test.service")
	rt.run = func(_ context.Context, name string, args ...string) ([]byte, error) {
		mu.Lock()
		defer mu.Unlock()
		calls = append(calls, name+" "+strings.Join(args, " "))
		switch name {
		case "systemctl":
			if len(args) >= 2 && args[1] == "show" {
				st := "inactive"
				if active {
					st = "active"
				}
				return []byte("LoadState=loaded\nActiveState=" + st + "\nSubState=running\nResult=success\nExecMainStatus=0\nExecMainStartTimestampUSec=1700000000000000\n"), nil
			}
			if len(args) >= 2 && args[1] == "start" {
				active = true
				return nil, nil
			}
			if len(args) >= 2 && args[1] == "stop" {
				active = false
				return nil, nil
			}
		case "journalctl":
			return []byte("\x1b[32mhello\x1b[0m\r\nsecond line\n"), nil
		}
		return nil, errors.New("unexpected call")
	}

	must(t, rt.start())
	st, err := rt.inspect()
	must(t, err)
	if !st.running() {
		t.Fatalf("expected running after start, got %+v", st)
	}
	lines, err := rt.logs(10)
	must(t, err)
	if !slices.Equal(lines, []string{"hello", "second line"}) {
		t.Fatalf("got logs %q", lines)
	}
	must(t, rt.stop())
	st, err = rt.inspect()
	must(t, err)
	if st.running() {
		t.Fatalf("expected stopped after stop, got %+v", st)
	}
}

func TestDockerRuntimeAndStateMetadata(t *testing.T) {
	dir := t.TempDir()
	sock := filepath.Join(dir, "docker.sock")
	profDir := filepath.Join(dir, "profiles")
	must(t, os.MkdirAll(profDir, 0o755))
	must(t, os.WriteFile(filepath.Join(profDir, "alpha.conf"), []byte("port = 5300\n"), 0o600))
	fake, err := startFakePodman(sock, filepath.Join(profDir, ".active.conf"), 0)
	must(t, err)
	defer fake.close()

	rt := newDocker(sock, "faf")
	if rt.kind() != "docker" || !strings.Contains(rt.unavailableHint(), "docker") {
		t.Fatalf("unexpected docker metadata: kind=%q hint=%q", rt.kind(), rt.unavailableHint())
	}
	a, err := newApp(profDir, checker, "../docs/CONFIGURATION.md", "", "", rt)
	must(t, err)

	req := httptest.NewRequest(http.MethodGet, "http://127.0.0.1:5380/api/state", nil)
	rec := httptest.NewRecorder()
	a.ServeHTTP(rec, req)
	if rec.Code != 200 {
		t.Fatalf("state status %d: %s", rec.Code, rec.Body.String())
	}
	var body struct {
		Engine engineState `json:"engine"`
	}
	must(t, json.Unmarshal(rec.Body.Bytes(), &body))
	if body.Engine.Runtime != "docker" || body.Engine.Target != "faf" || body.Engine.Status != "stopped" {
		t.Fatalf("unexpected engine state: %+v", body.Engine)
	}
}
