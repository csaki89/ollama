package discover

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/ml"
)

func TestDualbufRunnerEnv(t *testing.T) {
	devs := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{Library: "Vulkan", ID: "0"}},
		{DeviceID: ml.DeviceID{Library: "ROCm", ID: "0000:01:00.0"}, FilterID: "1",
			RunnerEnvOverrides: map[string]string{"HSA_OVERRIDE_GFX_VERSION_2": "10.3.0"}},
	}
	env, from, err := dualbufRunnerEnv(devs, true, true)
	if err != nil {
		t.Fatal(err)
	}
	if env["HSA_OVERRIDE_GFX_VERSION_2"] != "10.3.0" {
		t.Errorf("the card's gfx override: %v", env)
	}
	if _, ok := env["HSA_OVERRIDE_GFX_VERSION"]; ok {
		t.Errorf("the global override must not be set: %v", env)
	}
	// the visible card (ROCR_VISIBLE_DEVICES on Linux, HIP_VISIBLE_DEVICES elsewhere)
	if env["ROCR_VISIBLE_DEVICES"] != "1" && env["HIP_VISIBLE_DEVICES"] != "1" {
		t.Errorf("the visible card by its ROCm index: %v", env)
	}
	if !strings.Contains(from, "multi-model config") || !strings.Contains(from, "0000:01:00.0") {
		t.Errorf("from: %q", from)
	}
	if _, _, err := dualbufRunnerEnv(devs[:1], true, true); err == nil {
		t.Error("no ROCm card of the config: an error")
	}
	sh := DualbufShellEnv(map[string]string{"B": "x'y", "A": "1"}, []string{"HSA_OVERRIDE_GFX_VERSION", "A"})
	if sh != "unset HSA_OVERRIDE_GFX_VERSION\nexport A='1'\nexport B='x'\\''y'\n" {
		t.Errorf("shell lines: %q", sh)
	}
}
