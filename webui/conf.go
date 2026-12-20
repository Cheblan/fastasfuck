// The text formats: engine .conf files, the --help option table, the option reference and Prometheus metrics.
package main

import (
	"maps"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

type option struct {
	Name    string   `json:"name"`
	Kind    string   `json:"kind"`
	Lo      *float64 `json:"lo"`
	Hi      *float64 `json:"hi"`
	Default string   `json:"default"`
	Help    string   `json:"help"`
	Secret  bool     `json:"secret"`
	Choices []string `json:"choices,omitempty"`
}

type group struct {
	Title   string   `json:"title"`
	Options []option `json:"options"`
}

type metric struct {
	Name   string            `json:"name"`
	Labels map[string]string `json:"labels"`
	Value  float64           `json:"value"`
	key    string            // the sample string as exposed: name or name{slot="0"}
}

type metricsReply struct {
	Metrics []metric          `json:"metrics"`
	Help    map[string]string `json:"help"`
	Type    map[string]string `json:"type"`
}

var (
	helpRE = regexp.MustCompile(`^  --(\S+) (N|X|auto\|on\|off|on\|off|PATH\|off|PATH|TEXT\|off|TEXT)(?: \[(\S+), (\S+)\])?` +
		`  \((?:default (.*)|alias for --(\S+))\)$`)
	kinds = map[string]string{"N": "int", "X": "number", "auto|on|off": "text", "on|off": "onoff", "PATH": "path",
		"PATH|off": "path_or_off", "TEXT": "text", "TEXT|off": "text_or_off"}
	optionChoices = map[string][]string{
		"prompt-cache":        {"on", "ram", "off"},
		"low-memory":          {"adapt", "fail"},
		"gdn-precision":       {"exact", "half-u", "half", "fast"},
		"gdp-precision":       {"exact", "half-u", "half"},
		"attention-precision": {"exact", "fast"},
		"kv-cache":            {"bf16", "q8"},
		"mtp-gate-rule":       {"cost", "margin"},
		"sampled-gate":        {"cost", "margin"},
		"mtp-lut-mode":        {"auto", "static"},
		"mtp-speculative":     {"auto", "on", "off"},
		"log-level":           {"error", "warn", "info", "debug"},
		"log-format":          {"text", "json"},
		"literal-tags":        {"auto", "on", "off"},
		"think-nudge-wording": {"commit", "decide"},
		"placement":           {"device", "host-experts"},
		"chat-template":       {"flash-next", "qwen4", "mistral5"},
	}
	sectionRE  = regexp.MustCompile(`^[\d.]+\s+`)
	backtickRE = regexp.MustCompile("`([^`]+)`")
	sampleRE   = regexp.MustCompile(`^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(.*)\})?[ \t]+(\S+)(?:[ \t]+-?\d+)?$`)
	labelRE    = regexp.MustCompile(`([a-zA-Z_]\w*)="((?:\\.|[^"\\])*)"`)
	unescape   = strings.NewReplacer(`\\`, `\`, `\"`, `"`, `\n`, "\n")
)

func canonical(key string, aliases map[string]string) string {
	if name, ok := aliases[key]; ok {
		return name
	}
	return key
}

// parseConf returns {canonical key: value}, split the way serve/server_config.cpp load_file does it.
func parseConf(text string, aliases map[string]string) map[string]string {
	values := map[string]string{}
	for _, line := range strings.Split(text, "\n") {
		code, _, _ := strings.Cut(line, "#")
		key, value, eq := strings.Cut(code, "=")
		if key = strings.Trim(key, " \t\r"); eq && key != "" {
			values[canonical(key, aliases)] = strings.Trim(value, " \t\r")
		}
	}
	return values
}

// editConf applies {canonical key: value, or nil to remove} keeping comments, order and the spelling (alias) of
// each line. New keys go at the end.
func editConf(text string, changes map[string]*string, aliases map[string]string) string {
	var out []string
	seen := map[string]bool{}
	for _, line := range strings.Split(text, "\n") {
		body, cr := strings.CutSuffix(line, "\r")
		code, comment, mark := strings.Cut(body, "#")
		key, rest, eq := strings.Cut(code, "=")
		name := canonical(strings.Trim(key, " \t"), aliases)
		if value, ok := changes[name]; eq && ok {
			seen[name] = true
			if value == nil {
				continue
			}
			lead, trail := " ", ""
			if strings.Trim(rest, " \t") != "" {
				lead = rest[:len(rest)-len(strings.TrimLeft(rest, " \t"))]
				trail = rest[len(strings.TrimRight(rest, " \t")):]
			} else if mark {
				trail = " "
			}
			line = key + "=" + lead + *value + trail
			if mark {
				line += "#" + comment
			}
			if cr {
				line += "\r"
			}
		}
		out = append(out, line)
	}
	var added []string
	for _, name := range slices.Sorted(maps.Keys(changes)) {
		if value := changes[name]; value != nil && !seen[name] {
			added = append(added, name+" = "+*value)
		}
	}
	if len(added) > 0 {
		if len(out) > 0 && out[len(out)-1] == "" {
			out = out[:len(out)-1]
		}
		out = append(append(out, added...), "")
	}
	return strings.Join(out, "\n")
}

// parseHelp reads the engine's --help option table: the options without aliases, and {alias: canonical}.
func parseHelp(text string) ([]option, map[string]string) {
	var options []option
	aliases := map[string]string{}
	described := false // the lines that follow belong to the last option
	number := func(s string) *float64 {
		v, err := strconv.ParseFloat(s, 64)
		if err != nil {
			return nil
		}
		return &v
	}
	for _, line := range strings.Split(text, "\n") {
		if m := helpRE.FindStringSubmatch(line); m != nil {
			name, placeholder, aliasFor := m[1], m[2], m[6]
			described = aliasFor == ""
			if !described {
				aliases[name] = aliasFor
				continue
			}
			var choices []string
			if c, ok := optionChoices[name]; ok {
				choices = slices.Clone(c)
			} else if strings.Contains(placeholder, "|") && placeholder != "on|off" && placeholder != "PATH|off" && placeholder != "TEXT|off" {
				choices = strings.Split(placeholder, "|")
			}
			options = append(options, option{Name: name, Kind: kinds[placeholder], Lo: number(m[3]), Hi: number(m[4]),
				Default: m[5], Secret: name == "api-key", Choices: choices})
		} else if described && strings.HasPrefix(line, "      ") {
			last := &options[len(options)-1]
			last.Help = strings.TrimSpace(last.Help + " " + strings.TrimSpace(line))
		}
	}
	return options, aliases
}

// Low-level MTP calibration and cost-gating knobs live in "Other" to keep the main MTP panel concise.
var advancedMtpOptions = map[string]bool{
	"mtp-margin":                true,
	"mtp-escalating-margin":     true,
	"mtp-margin-slope":          true,
	"mtp-calib":             true,
	"mtp-calib-cache":       true,
	"mtp-calib-cache-file":  true,
	"mtp-lut-step-penalty":  true,
	"mtp-ema-decay":         true,
}

// groupOptions groups by the "### 2.x Title" tables of docs/CONFIGURATION.md; unlisted keys go to "Other".
func groupOptions(options []option, aliases map[string]string, doc string) []group {
	byName := map[string]option{}
	for _, o := range options {
		byName[o.Name] = o
	}
	var groups []group
	used := map[string]bool{}
	reference := false
	for _, line := range strings.Split(doc, "\n") {
		switch {
		case strings.HasPrefix(line, "## "):
			reference = strings.HasPrefix(line, "## 2.")
		case reference && strings.HasPrefix(line, "### "):
			groups = append(groups, group{Title: sectionRE.ReplaceAllString(strings.TrimSpace(line[4:]), "")})
		case reference && len(groups) > 0 && strings.HasPrefix(line, "|"):
			first := strings.Split(line, "|")[1]
			for _, m := range backtickRE.FindAllStringSubmatch(first, -1) {
				key := canonical(m[1], aliases)
				if advancedMtpOptions[key] {
					continue
				}
				if o, ok := byName[key]; ok && !used[key] {
					used[key] = true
					last := &groups[len(groups)-1]
					last.Options = append(last.Options, o)
				}
			}
		}
	}
	if o, ok := byName["mtp-speculative"]; ok && !used["mtp-speculative"] {
		for i := range groups {
			if strings.Contains(groups[i].Title, "Multi-Token Prediction") {
				groups[i].Options = append(groups[i].Options, o)
				used["mtp-speculative"] = true
				break
			}
		}
	}
	other := group{Title: "Other"}
	for _, o := range options {
		if !used[o.Name] {
			other.Options = append(other.Options, o)
		}
	}
	return slices.DeleteFunc(append(groups, other), func(g group) bool { return len(g.Options) == 0 })
}

// parseMetrics reads Prometheus text. Non-finite values are dropped (JSON has none).
func parseMetrics(text string) metricsReply {
	reply := metricsReply{Metrics: []metric{}, Help: map[string]string{}, Type: map[string]string{}}
	for _, line := range strings.Split(text, "\n") {
		if rest, ok := strings.CutPrefix(line, "# HELP "); ok {
			name, description, _ := strings.Cut(rest, " ")
			reply.Help[name] = description
			continue
		}
		if rest, ok := strings.CutPrefix(line, "# TYPE "); ok {
			name, kind, _ := strings.Cut(rest, " ")
			reply.Type[name] = strings.TrimSpace(kind)
			continue
		}
		m := sampleRE.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		value, err := strconv.ParseFloat(m[4], 64)
		if err != nil || math.IsInf(value, 0) || math.IsNaN(value) {
			continue
		}
		labels := map[string]string{}
		for _, l := range labelRE.FindAllStringSubmatch(m[3], -1) {
			labels[l[1]] = unescape.Replace(l[2])
		}
		reply.Metrics = append(reply.Metrics, metric{m[1], labels, value, m[1] + m[2]})
	}
	return reply
}
