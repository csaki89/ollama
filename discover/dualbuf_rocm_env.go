package discover

// Dual-buffer fork: the ROCm environment of a runner for a tool started by hand in the container (tools/dualbuf/llama-bench.sh,
// `ollama dualbuf-rocm-env`, docs/DECISIONS.md 156): the server's config load and ROCm discovery (server/sched_dualbuf.go
// dualbufStartup), and the environment a runner on the cards found gets (ml.GetDevicesEnv: the per-card
// HSA_OVERRIDE_GFX_VERSION_<KFD node> and the visible devices).

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"sort"
	"strings"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/multimodel"
)

// DualbufROCmRunnerEnv is the environment Ollama gives a runner on the ROCm cards it finds, the variables a runner does not
// get (unset), and a line saying where it comes from. With a multi-model config that names rocm cards: those cards, by PCI
// address (an error if none starts); the global HSA_OVERRIDE_GFX_VERSION does not apply, as in the server. Otherwise the
// stock discovery's ROCm cards.
func DualbufROCmRunnerEnv(ctx context.Context) (env map[string]string, unset []string, from string, err error) {
	m := multimodel.NewManager(multimodel.DefaultPath(envconfig.Var, envconfig.Models()), envconfig.Var)
	if err := m.Load(); err != nil {
		return nil, nil, "", err
	}
	cfg := m.Config()
	rocmCards := dualbufConfigROCmDevices(cfg)
	if cfg != nil {
		if v := os.Getenv("HSA_OVERRIDE_GFX_VERSION"); v != "" {
			slog.Warn("dualbuf: HSA_OVERRIDE_GFX_VERSION is ignored with a multi-model config; set gfx_override on the rocm device it is for", "value", v)
			os.Unsetenv("HSA_OVERRIDE_GFX_VERSION")
		}
		unset = append(unset, "HSA_OVERRIDE_GFX_VERSION")
		if multimodel.HasSysfs() {
			DualbufROCm = func(known []ml.DeviceInfo) *DualbufROCmCards {
				return DualbufConfigROCmCards(cfg, multimodel.KFDNodes(multimodel.SysfsRoot), known)
			}
		}
	}
	env, from, err = dualbufRunnerEnv(GPUDevices(ctx, nil), cfg != nil, rocmCards > 0)
	return env, unset, from, err
}

// dualbufRunnerEnv: the environment of a runner on the ROCm devices among devs (configured: from the multi-model config;
// cards: it names rocm cards)
func dualbufRunnerEnv(devs []ml.DeviceInfo, configured, cards bool) (map[string]string, string, error) {
	var rocm []ml.DeviceInfo
	for _, d := range devs {
		if d.Library == "ROCm" {
			rocm = append(rocm, d)
		}
	}
	if len(rocm) == 0 {
		if cards {
			return nil, "", errors.New("no ROCm card of the multi-model config started (the discovery log above says why)")
		}
		return nil, "", errors.New("no ROCm card found")
	}
	env := ml.GetDevicesEnv(rocm)
	ids := make([]string, 0, len(rocm))
	for _, d := range rocm {
		ids = append(ids, d.ID)
	}
	from := "the stock discovery"
	if configured && cards {
		from = "the multi-model config"
	}
	return env, fmt.Sprintf("%d ROCm card(s) of %s: %s", len(rocm), from, strings.Join(ids, " ")), nil
}

// dualbufConfigROCmDevices counts the config's rocm devices.
func dualbufConfigROCmDevices(cfg *multimodel.Config) int {
	if cfg == nil {
		return 0
	}
	n := 0
	for _, d := range cfg.Devices {
		if strings.EqualFold(d.Backend, "rocm") {
			n++
		}
	}
	return n
}

// DualbufConfigROCmCards are the config's rocm cards with the environment of every ROCm process (their per-node gfx
// overrides); a device left out is logged with the reason; nil without a rocm card. The server's dualbufROCmCards does
// the same at its start.
func DualbufConfigROCmCards(cfg *multimodel.Config, kfd map[string]int, known []ml.DeviceInfo) *DualbufROCmCards {
	cards, notes := cfg.ROCmCards(kfd, known)
	for _, n := range notes {
		slog.Warn("dualbuf: a rocm device is left out", "reason", n)
	}
	if len(cards) == 0 {
		return nil
	}
	out := &DualbufROCmCards{Env: multimodel.ROCmEnv(cards), ROCrIndex: multimodel.ROCrIndices(kfd)}
	for _, c := range cards {
		out.Devices = append(out.Devices, c.Device)
		out.PCIs = append(out.PCIs, c.PCI)
	}
	return out
}

// DualbufShellEnv writes unset and env as POSIX shell lines (unset, then export, sorted, the values single-quoted).
func DualbufShellEnv(env map[string]string, unset []string) string {
	keys := make([]string, 0, len(env))
	for k := range env {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var b strings.Builder
	for _, k := range unset {
		if _, ok := env[k]; !ok {
			fmt.Fprintf(&b, "unset %s\n", k)
		}
	}
	for _, k := range keys {
		fmt.Fprintf(&b, "export %s='%s'\n", k, strings.ReplaceAll(env[k], "'", `'\''`))
	}
	return b.String()
}
