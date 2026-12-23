package proxy

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
)

func TestChatCompletions_ContextWindowHeader(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"model":"gemma","choices":[{"message":{"content":"Rome"},"finish_reason":"stop"}]}`)
	}))
	defer upstream.Close()

	s := newTestServer(upstream.URL, 60)
	s.UpdateCatalog(&catalog.Catalog{Entries: []catalog.CatalogEntry{
		{ProviderID: "gemini", ModelID: "gemma", IsFree: true, ContextWindow: 8192},
	}})

	// strategy route, its cache hit, direct route, streaming client
	for _, body := range []string{
		`{"model":"auto","temperature":0,"messages":[{"role":"user","content":"a"}]}`,
		`{"model":"auto","temperature":0,"messages":[{"role":"user","content":"a"}]}`,
		`{"model":"gemma","messages":[{"role":"user","content":"b"}]}`,
		`{"model":"auto","stream":true,"messages":[{"role":"user","content":"c"}]}`,
	} {
		rec := httptest.NewRecorder()
		s.handleChatCompletions(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
		if got := rec.Header().Get(contextWindowHeader); got != "8192" {
			t.Errorf("%s: %s = %q (status %d)", body, contextWindowHeader, got, rec.Code)
		}
	}
}
