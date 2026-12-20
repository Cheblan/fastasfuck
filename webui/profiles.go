// Profiles (one engine .conf each) and the config checker that validates them.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

var (
	nameRE   = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`)
	keyRE    = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9-]*$`)
	fileKeys = []string{"weights", "ngram", "tokenizer"}
	seeds    = map[string]string{
		"fastasfuck-server.qwen3.8-flash-next.conf": "qwen3.8-flash-next.conf",
		"fastasfuck-server.qwen4-35b-a3b.conf":      "qwen4-35b-a3b.conf",
		"fastasfuck-server.mistral5-nano.conf":      "mistral5-nano.conf",
	}
)

type app struct {
	dir, checker, docs, static, seed, modelsDir, engineHost string
	listenHost                                              string
	listenPort                                              int
	rt                                                      engineRuntime
	history                               history // sampled metrics (history.go)

	profileMu sync.Mutex // serializes profile writes
	configMu  sync.Mutex // guards .webui.json

	schemaMu      sync.Mutex // guards the cached --help of the checker
	schemaOf      string
	schemaOptions []option
	schemaAliases map[string]string

	actionMu   sync.Mutex // serializes accepting actions and deleting profiles
	mu         sync.Mutex // guards the fields below (engine.go)
	busy       bool       // an action is in flight
	phase      string     // "stopping" or "starting", while busy
	target     string     // the profile the action in flight will start
	failure    string     // the message of a failed action,
	failedRun  string     // and the StartedAt of the run it belongs to
	stoppedRun string     // StartedAt of the run we stopped: its exit code is not a failure
	actions    sync.WaitGroup
}

type profile struct {
	Name    string            `json:"name"`
	Text    string            `json:"text"`
	Values  map[string]string `json:"values"`
	Version string            `json:"version"`
}

type profileSummary struct {
	Name         string            `json:"name"`
	ModelID      *string           `json:"model_id"`
	Weights      *string           `json:"weights"`
	Arch         string            `json:"arch,omitempty"`
	WeightsOK    bool              `json:"weights_ok"`
	WeightsBytes *int64            `json:"weights_bytes"`
	Missing      []string          `json:"missing"`
	PathIssues   []pathCheckResult `json:"path_issues,omitempty"`
	Slots         *string           `json:"slots"`
	Capacity      *string           `json:"capacity"`
	TotalCapacity *string           `json:"total_capacity,omitempty"`
	Port          int               `json:"port"`
}

type update struct {
	Version *string            `json:"version"`
	Text    *string            `json:"text"`
	Set     map[string]*string `json:"set"`
}

// newApp seeds an empty profiles directory and makes sure there is an .active.conf.
func newApp(dir, checker, docs, static, seed string, rt engineRuntime) (*app, error) {
	dir, err := filepath.Abs(dir)
	if err != nil {
		return nil, err
	}
	if checker, err = filepath.Abs(checker); err != nil {
		return nil, err
	}
	a := &app{dir: dir, checker: checker, docs: docs, static: static, seed: seed, rt: rt}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	if len(a.names()) == 0 {
		for source, target := range seeds {
			data, err := os.ReadFile(filepath.Join(seed, source))
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
			if err == nil {
				err = atomicWrite(filepath.Join(dir, target), data, 0o600)
			}
			if err != nil {
				return nil, err
			}
		}
	}
	if _, err := os.Stat(a.activeConf()); errors.Is(err, fs.ErrNotExist) {
		if name := a.defaultProfile(); name != "" {
			data, err := a.read(name)
			if err == nil {
				err = a.activate(name, data)
			}
			if err != nil {
				return nil, err
			}
		}
	}
	return a, nil
}

// writeTemp writes data to a new file in dir, synced; the caller renames or removes it.
func writeTemp(dir string, data []byte, mode fs.FileMode) (string, error) {
	file, err := os.CreateTemp(dir, ".*.tmp")
	if err != nil {
		return "", err
	}
	_, err = file.Write(data)
	err = errors.Join(err, file.Chmod(mode), file.Sync(), file.Close())
	if err != nil {
		os.Remove(file.Name())
		return "", err
	}
	return file.Name(), nil
}

func atomicWrite(path string, data []byte, mode fs.FileMode) error {
	tmp, err := writeTemp(filepath.Dir(path), data, mode)
	if err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		os.Remove(tmp)
		return err
	}
	return nil
}

func isFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}

func digest(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// --- the checker ---

func (a *app) checkerOK() bool {
	info, err := os.Stat(a.checker)
	return err == nil && info.Mode().IsRegular() && info.Mode().Perm()&0o111 != 0
}

// runChecker returns its output and exit code (-1: killed by a signal).
func (a *app) runChecker(args ...string) (stdout, stderr string, code int, err error) {
	if !a.checkerOK() {
		return "", "", 0, fail(http.StatusServiceUnavailable, "config checker not found: %s", a.checker)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	command := exec.CommandContext(ctx, a.checker, args...)
	var out, errOut bytes.Buffer
	command.Stdout, command.Stderr = &out, &errOut
	err = command.Run()
	var exit *exec.ExitError
	if err != nil && (!errors.As(err, &exit) || ctx.Err() != nil) {
		return "", "", 0, fail(http.StatusServiceUnavailable, "cannot run the config checker: %v", err)
	}
	return out.String(), errOut.String(), command.ProcessState.ExitCode(), nil
}

func (a *app) checkerArgs(args ...string) []string {
	dir := a.modelsDir
	if dir == "" {
		if dirs := a.scanDirs(); len(dirs) > 0 {
			dir = dirs[0]
		}
	}
	if dir == "" {
		return args
	}
	return append([]string{"--models-dir", dir}, args...)
}

// readFafArch reads only the 128-byte .faf header and metadata table to return meta["arch"], or "".
func readFafArch(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()

	var hdr [128]byte
	if _, err := io.ReadFull(f, hdr[:]); err != nil {
		return ""
	}
	magic := string(hdr[:8])
	if magic != "FASTASFK" && magic != "STRIXWT\x00" {
		return ""
	}
	indexBytes := binary.LittleEndian.Uint64(hdr[24:32])
	if indexBytes < 4 || indexBytes > 16<<20 {
		return ""
	}
	buf := make([]byte, indexBytes)
	if _, err := io.ReadFull(f, buf); err != nil {
		return ""
	}
	metaCount := binary.LittleEndian.Uint32(buf[0:4])
	off := uint64(4)
	for i := uint32(0); i < metaCount; i++ {
		if off+2 > indexBytes {
			return ""
		}
		klen := uint64(binary.LittleEndian.Uint16(buf[off : off+2]))
		off += 2
		if off+klen+4 > indexBytes {
			return ""
		}
		key := string(buf[off : off+klen])
		off += klen
		vlen := uint64(binary.LittleEndian.Uint32(buf[off : off+4]))
		off += 4
		if off+vlen > indexBytes {
			return ""
		}
		val := string(buf[off : off+vlen])
		off += vlen
		if key == "arch" {
			return val
		}
	}
	return ""
}

// paths discovers model weights, n-gram tables, tokenizers, configs, LoRA directories, and cache dirs across scanDirs.
func (a *app) paths() map[string]any {
	roots := a.scanDirs()
	sets := map[string]map[string]bool{
		"weights":              {},
		"ngram":                {},
		"tokenizer":            {},
		"prompt-cache-dir":     {},
		"lm-head-lora":         {},
		"mtp-calib-cache-file": {},
		"capture-dir":          {},
	}
	const maxVisited = 4096
	for _, root := range roots {
		visited := 0
		_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			if visited >= maxVisited {
				return fs.SkipAll
			}
			visited++
			rel, relErr := filepath.Rel(root, p)
			if relErr != nil {
				return nil
			}
			if rel == "." {
				return nil
			}
			depth := strings.Count(rel, string(filepath.Separator)) + 1
			name := d.Name()
			if d.IsDir() {
				if strings.HasPrefix(name, ".") {
					return filepath.SkipDir
				}
				if depth == 1 {
					sets["prompt-cache-dir"][p] = true
					sets["capture-dir"][p] = true
					if name == "prompt-cache" {
						return filepath.SkipDir
					}
				}
				if depth >= 4 {
					return filepath.SkipDir
				}
				return nil
			}
			switch {
			case strings.HasSuffix(name, ".faf") && name != "vision.faf":
				sets["weights"][p] = true
			case strings.HasSuffix(name, ".table"):
				sets["ngram"][p] = true
			case name == "tokenizer.json" || name == "tekken.json":
				sets["tokenizer"][p] = true
			case name == "adapter_config.json":
				sets["lm-head-lora"][filepath.Dir(p)] = true
			case strings.HasSuffix(name, ".json") && strings.Contains(strings.ToLower(name), "calib"):
				sets["mtp-calib-cache-file"][p] = true
			}
			return nil
		})
	}

	out := make(map[string]any, len(sets)+1)
	offFirst := map[string]bool{"lm-head-lora": true, "mtp-calib-cache-file": true, "capture-dir": true}
	for k, m := range sets {
		items := slices.Sorted(maps.Keys(m))
		if offFirst[k] {
			items = append([]string{"off"}, items...)
		}
		out[k] = items
	}
	weightsArch := make(map[string]string, len(sets["weights"]))
	for p := range sets["weights"] {
		if arch := readFafArch(p); arch != "" {
			weightsArch[p] = arch
		}
	}
	out["weights_arch"] = weightsArch
	return out
}

// check is the engine's own validation of a file; 422 with its message.
func (a *app) check(path, label string) error {
	stdout, stderr, code, err := a.runChecker(a.checkerArgs("--config", path, "--print-config")...)
	if err != nil || code == 0 {
		return err
	}
	message := strings.TrimSpace(stderr)
	if message == "" {
		message = strings.TrimSpace(stdout)
	}
	if _, after, found := strings.Cut(message, "` failed: "); found {
		message = after // drop "function (file:line): check `...` failed: "
	}
	message = strings.ReplaceAll(message, path, label)
	if code < 0 {
		return fail(http.StatusServiceUnavailable, "the config checker crashed %s", message)
	}
	if message == "" {
		message = fmt.Sprintf("the config was rejected (exit code %d)", code)
	}
	return fail(http.StatusUnprocessableEntity, "%s", message)
}

// schema is the checker's --help, cached until the checker changes; no options if it is unavailable.
func (a *app) schema() ([]option, map[string]string) {
	info, err := os.Stat(a.checker)
	if err != nil {
		return nil, nil
	}
	identity := fmt.Sprint(info.ModTime().UnixNano(), info.Size(), info.Mode())
	a.schemaMu.Lock()
	defer a.schemaMu.Unlock()
	if a.schemaOf != identity {
		stdout, _, code, err := a.runChecker(a.checkerArgs("--help")...)
		if err != nil || code != 0 {
			return nil, nil
		}
		options, aliases := parseHelp(stdout)
		if len(options) == 0 {
			return nil, nil
		}
		a.schemaOf, a.schemaOptions, a.schemaAliases = identity, options, aliases
	}
	return a.schemaOptions, a.schemaAliases
}

// meta is the defaults and aliases, with the little that is known without a checker.
func (a *app) meta() (defaults, aliases map[string]string) {
	options, aliases := a.schema()
	if options == nil {
		return map[string]string{"host": "0.0.0.0", "port": "5300"}, map[string]string{"capacity": "slot-capacity"}
	}
	defaults = map[string]string{}
	for _, o := range options {
		defaults[o.Name] = o.Default
	}
	return defaults, aliases
}

func (a *app) groups() ([]group, error) {
	options, aliases := a.schema()
	if options == nil {
		return nil, fail(http.StatusServiceUnavailable, "config checker not found or its --help failed: %s", a.checker)
	}
	doc, _ := os.ReadFile(a.docs) // without it everything is "Other"
	return groupOptions(options, aliases, string(doc)), nil
}

// --- profiles ---

func (a *app) path(name string) (string, error) {
	if !nameRE.MatchString(name) {
		return "", fail(http.StatusBadRequest, "invalid profile name: letters, digits, '.', '_', '-'; at most 64, "+
			"starting with a letter or digit")
	}
	return filepath.Join(a.dir, name+".conf"), nil
}

func (a *app) read(name string) ([]byte, error) {
	path, err := a.path(name)
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, fail(http.StatusNotFound, "no profile named %s", name)
	}
	return data, err
}

func (a *app) names() []string {
	entries, _ := os.ReadDir(a.dir)
	names := []string{}
	for _, entry := range entries {
		name, ok := strings.CutSuffix(entry.Name(), ".conf")
		if ok && nameRE.MatchString(name) && isFile(filepath.Join(a.dir, entry.Name())) {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	return names
}

// activeConf is the copy the engine reads.
func (a *app) activeConf() string { return filepath.Join(a.dir, ".active.conf") }

// active is the profile last started, or "".
func (a *app) active() string {
	data, err := os.ReadFile(filepath.Join(a.dir, ".active"))
	name := strings.TrimSpace(string(data))
	if err != nil || !slices.Contains(a.names(), name) {
		return ""
	}
	return name
}

func (a *app) defaultProfile() string {
	if name := a.active(); name != "" {
		return name
	}
	if names := a.names(); len(names) > 0 {
		return names[0]
	}
	return ""
}

func (a *app) activate(name string, data []byte) error {
	if err := atomicWrite(a.activeConf(), data, 0o640); err != nil {
		return err
	}
	return atomicWrite(filepath.Join(a.dir, ".active"), []byte(name), 0o600)
}

// values is the effective settings (defaults overlaid with the file) and the file's own.
func (a *app) values(data []byte) (effective, own map[string]string) {
	effective, aliases := a.meta()
	own = parseConf(string(data), aliases)
	maps.Copy(effective, own)
	return effective, own
}

// address is where to reach an engine started with this config (host networking).
func (a *app) address(data []byte) (string, int) {
	effective, _ := a.values(data)
	host := effective["host"]
	if a.engineHost != "" {
		host = a.engineHost
	} else {
		switch host {
		case "", "0.0.0.0":
			host = "127.0.0.1"
		case "::":
			host = "::1"
		}
	}
	port, err := strconv.Atoi(effective["port"])
	if err != nil {
		port = 5300
	}
	return net.JoinHostPort(host, strconv.Itoa(port)), port
}

func (a *app) summary(name string) (profileSummary, error) {
	rtKind := ""
	if a.rt != nil {
		rtKind = a.rt.kind()
	}
	return a.summaryWithEnv(name, runtimeEnvInfo{
		DeployMode: detectDeployMode(rtKind, fileExists, os.Getenv),
		WebuiUser:  currentProcessUser(),
	})
}

func (a *app) summaryWithEnv(name string, env runtimeEnvInfo) (profileSummary, error) {
	data, err := a.read(name)
	if err != nil {
		return profileSummary{}, err
	}
	effective, own := a.values(data)
	lookup := func(values map[string]string, key string) *string {
		if value, ok := values[key]; ok {
			return &value
		}
		return nil
	}
	_, port := a.address(data)
	s := profileSummary{Name: name, ModelID: lookup(effective, "model-id"), Weights: lookup(effective, "weights"),
		Missing: []string{}, Slots: lookup(own, "total-slots"), Capacity: lookup(own, "slot-capacity"),
		TotalCapacity: lookup(own, "total-capacity"), Port: port}
	if s.Weights != nil {
		s.Arch = readFafArch(*s.Weights)
		if info, err := os.Stat(*s.Weights); err == nil && info.Mode().IsRegular() {
			size := info.Size()
			s.WeightsOK, s.WeightsBytes = true, &size
		}
	}
	var checks []pathCheckRequest
	for _, key := range fileKeys {
		if key == "ngram" && s.Arch == "mistral5" {
			continue
		}
		if value, ok := effective[key]; ok {
			checks = append(checks, pathCheckRequest{Key: key, Path: value, Mode: "read"})
			if !isFile(value) {
				s.Missing = append(s.Missing, key)
			}
		}
	}
	if pc := effective["prompt-cache"]; pc == "on" || pc == "disk" {
		cacheDir := effective["prompt-cache-dir"]
		if cacheDir == "" && s.Weights != nil && *s.Weights != "" {
			cacheDir = filepath.Join(filepath.Dir(filepath.Dir(*s.Weights)), "prompt-cache")
		}
		if cacheDir != "" {
			checks = append(checks, pathCheckRequest{Key: "prompt-cache-dir", Path: cacheDir, Mode: "write"})
		}
	}
	var results []pathCheckResult
	if sup, ok := a.rt.(*supervisorRuntime); ok && len(checks) > 0 {
		if _, r, err := sup.checkPaths(checks); err == nil && len(r) == len(checks) {
			results = r
		}
	}
	if results == nil {
		for _, c := range checks {
			results = append(results, checkPathAccess(c, env.DeployMode))
		}
	}
	for _, r := range results {
		if r.Status != "ok" {
			s.PathIssues = append(s.PathIssues, r)
		}
	}
	return s, nil
}

func (a *app) profile(name string) (*profile, error) {
	data, err := a.read(name)
	if err != nil {
		return nil, err
	}
	_, aliases := a.meta()
	return &profile{name, string(data), parseConf(string(data), aliases), digest(data)}, nil
}

func (a *app) cleanChanges(set map[string]*string) (map[string]*string, error) {
	_, aliases := a.meta()
	clean := map[string]*string{}
	for _, key := range slices.Sorted(maps.Keys(set)) {
		value := set[key]
		if !keyRE.MatchString(key) {
			return nil, fail(http.StatusUnprocessableEntity, "invalid option name %q", key)
		}
		if value != nil {
			if strings.ContainsAny(*value, "#\r\n\x00") {
				return nil, fail(http.StatusUnprocessableEntity, "%s: a value can't contain '#', newlines or NUL", key)
			}
			trimmed := strings.Trim(*value, " \t")
			value = &trimmed
		}
		name := canonical(key, aliases)
		if _, twice := clean[name]; twice {
			return nil, fail(http.StatusBadRequest, "%s is set twice (alias and canonical name)", name)
		}
		clean[name] = value
	}
	return clean, nil
}

// save validates the new text before it replaces the file, and keeps the old one as name.conf.bak.
func (a *app) save(name string, u update) (*profile, error) {
	if u.Version == nil || (u.Text == nil) == (u.Set == nil) {
		return nil, fail(http.StatusBadRequest, "expected 'version' and exactly one of 'text' or 'set'")
	}
	var changes map[string]*string
	if u.Set != nil {
		var err error
		if changes, err = a.cleanChanges(u.Set); err != nil {
			return nil, err
		}
	}
	a.profileMu.Lock()
	defer a.profileMu.Unlock()
	path, err := a.path(name)
	if err != nil {
		return nil, err
	}
	data, err := a.read(name)
	if err != nil {
		return nil, err
	}
	if *u.Version != digest(data) {
		return nil, fail(http.StatusConflict, "the profile changed on disk since it was loaded; reload it")
	}
	var text string
	if u.Text != nil {
		text = *u.Text
	} else {
		_, aliases := a.meta()
		text = editConf(string(data), changes, aliases)
	}
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	tmp, err := writeTemp(a.dir, []byte(text), info.Mode().Perm())
	if err != nil {
		return nil, err
	}
	defer os.Remove(tmp) // gone already after the rename
	if err := a.check(tmp, name+".conf"); err != nil {
		return nil, err
	}
	if err := atomicWrite(path+".bak", data, info.Mode().Perm()); err != nil {
		return nil, err
	}
	if err := os.Rename(tmp, path); err != nil {
		return nil, err
	}
	return a.profile(name)
}

func (a *app) templates() []string {
	if a.seed == "" {
		return []string{}
	}
	var out []string
	for source, target := range seeds {
		if _, err := os.Stat(filepath.Join(a.seed, source)); err == nil {
			out = append(out, strings.TrimSuffix(target, ".conf"))
		}
	}
	slices.Sort(out)
	return out
}

func (a *app) createFromTemplate(name, tmpl string) (*profile, error) {
	tmpl = strings.TrimSuffix(tmpl, ".conf")
	for source, target := range seeds {
		if strings.TrimSuffix(target, ".conf") != tmpl {
			continue
		}
		data, err := os.ReadFile(filepath.Join(a.seed, source))
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				return nil, fail(http.StatusNotFound, "template %s not found", tmpl)
			}
			return nil, err
		}
		return a.create(name, string(data))
	}
	return nil, fail(http.StatusNotFound, "unknown template %s", tmpl)
}

func (a *app) create(name, text string) (*profile, error) {
	target, err := a.path(name)
	if err != nil {
		return nil, err
	}
	a.profileMu.Lock()
	defer a.profileMu.Unlock()
	if _, err := os.Lstat(target); err == nil {
		return nil, fail(http.StatusConflict, "a profile named %s already exists", name)
	}
	if text == "" {
		text = "host = 0.0.0.0\nport = 5300\n"
	}
	data := []byte(text)
	if len(data) == 0 || data[len(data)-1] != '\n' {
		data = append(data, '\n')
	}
	if a.checkerOK() {
		tmp, err := writeTemp(a.dir, data, 0o600)
		if err != nil {
			return nil, err
		}
		defer os.Remove(tmp)
		if err := a.check(tmp, name+".conf"); err != nil {
			return nil, err
		}
		if err := os.Rename(tmp, target); err != nil {
			return nil, err
		}
	} else {
		if err := atomicWrite(target, data, 0o600); err != nil {
			return nil, err
		}
	}
	return a.profile(name)
}

func (a *app) duplicate(name, source string) (*profile, error) {
	target, err := a.path(name)
	if err != nil {
		return nil, err
	}
	a.profileMu.Lock()
	defer a.profileMu.Unlock()
	data, err := a.read(source)
	if err != nil {
		return nil, err
	}
	if _, err := os.Lstat(target); err == nil {
		return nil, fail(http.StatusConflict, "a profile named %s already exists", name)
	}
	info, err := os.Stat(filepath.Join(a.dir, source+".conf"))
	if err != nil {
		return nil, err
	}
	if err := atomicWrite(target, data, info.Mode().Perm()); err != nil {
		return nil, err
	}
	return a.profile(name)
}

func (a *app) delete(name string) error {
	a.actionMu.Lock()
	defer a.actionMu.Unlock()
	a.profileMu.Lock()
	defer a.profileMu.Unlock()
	if _, err := a.read(name); err != nil {
		return err
	}
	if a.uses(name) {
		return fail(http.StatusConflict, "%s is running; stop the engine first", name)
	}
	return os.Remove(filepath.Join(a.dir, name+".conf"))
}
