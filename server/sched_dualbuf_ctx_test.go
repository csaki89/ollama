package server

import (
	"testing"

	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/multimodel"
)

// the context of a load stays within the model's n_ctx_train unless its own config section asks for more (DECISIONS 136)
func TestDualbufCapContext(t *testing.T) {
	path, _ := createBinFile(t, gguftest.KV{
		"general.architecture": "bert",
		"bert.context_length":  uint32(32768),
	}, nil)
	f, err := llm.LoadModel(path, 1024)
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := multimodel.Parse([]byte("default: {}\nmodels:\n  \"*big-ctx*\":\n    max_context: 65536\n"))
	if err != nil {
		t.Fatal(err)
	}

	// from the env (OLLAMA_CONTEXT_LENGTH): capped
	env := func(k string) string {
		if k == "OLLAMA_CONTEXT_LENGTH" {
			return "131072"
		}
		return ""
	}
	req := &LlmRequest{opts: api.Options{Runner: api.Runner{NumCtx: 131072}}, model: &Model{ShortName: "hf.co/user/harrier-GGUF:Q8_0",
		dualbuf: &dualbufLoad{cfg: cfg, eff: cfg.Resolve("hf.co/user/harrier-GGUF:Q8_0", env, nil, nil, nil)}}}
	dualbufCapContext(req, f)
	if req.opts.NumCtx != 32768 || req.model.dualbuf.eff.MaxContext.V != 32768 || req.model.dualbuf.eff.MaxContext.Src != "n_ctx_train" {
		t.Fatalf("capped: %d %+v", req.opts.NumCtx, req.model.dualbuf.eff.MaxContext)
	}
	if dualbufContextExplicit(req.model.dualbuf) {
		t.Fatal("the env is no explicit ask")
	}

	// the model's section asks for more: kept
	req = &LlmRequest{opts: api.Options{Runner: api.Runner{NumCtx: 65536}}, model: &Model{ShortName: "hf.co/user/big-ctx-GGUF:Q8_0",
		dualbuf: &dualbufLoad{cfg: cfg, eff: cfg.Resolve("hf.co/user/big-ctx-GGUF:Q8_0", env, nil, nil, nil)}}}
	dualbufCapContext(req, f)
	if req.opts.NumCtx != 65536 || !dualbufContextExplicit(req.model.dualbuf) {
		t.Fatalf("explicit: %d", req.opts.NumCtx)
	}

	// within n_ctx_train, and without a config: unchanged
	req = &LlmRequest{opts: api.Options{Runner: api.Runner{NumCtx: 8192}}, model: &Model{dualbuf: &dualbufLoad{cfg: cfg}}}
	dualbufCapContext(req, f)
	if req.opts.NumCtx != 8192 {
		t.Fatal("within: unchanged")
	}
	req = &LlmRequest{opts: api.Options{Runner: api.Runner{NumCtx: 131072}}, model: &Model{}}
	dualbufCapContext(req, f)
	if req.opts.NumCtx != 131072 {
		t.Fatal("no config: unchanged (the runner start caps it as before)")
	}
}
