// free-llm-proxy: OpenAI-compatible proxy with intelligent routing and fallback.
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/spf13/cobra"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/config"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/models"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/proxy"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/ratelimit"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/reliability"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/scan"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/strategy"
)

var (
	cfgFile     string
	host        string
	port        int
	stratName   string
	allowNoAuth bool
)

func main() {
	// Verbose logging: include file:line info in every log line.
	log.SetFlags(log.LstdFlags | log.Lshortfile)

	root := &cobra.Command{
		Use:   "free-llm-proxy",
		Short: "OpenAI-compatible proxy for free LLM providers",
		RunE:  runProxy,
	}
	root.Flags().StringVarP(&cfgFile, "config", "c", "", "config file path (default: search in . and $XDG_CONFIG_HOME/free-llm-proxy-router/)")
	root.Flags().StringVar(&host, "host", "", "override listen address (default from config: 127.0.0.1; use 0.0.0.0 to expose)")
	root.Flags().IntVarP(&port, "port", "p", 0, "override proxy port (default from config: 8080)")
	root.Flags().BoolVar(&allowNoAuth, "allow-no-auth", false, "allow a non-loopback --host without proxy.auth_token (access must be restricted some other way)")
	root.Flags().StringVarP(&stratName, "strategy", "s", "", "override strategy name")

	if err := root.Execute(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func runProxy(cmd *cobra.Command, args []string) error {
	// Load configuration
	cfg, err := config.Load(cfgFile)
	if err != nil {
		return fmt.Errorf("loading config: %w", err)
	}
	if host != "" {
		cfg.Proxy.Host = host
	}
	if port > 0 {
		cfg.Proxy.Port = port
	}
	if stratName != "" {
		cfg.Proxy.Strategy = stratName
	}
	if allowNoAuth {
		cfg.Proxy.AllowNoAuth = true
	}

	// Load model catalog (bundled catalog.json until the first scan writes cfg.Catalog.Path).
	// CatalogReadPath handles legacy fallback on the read side.
	catPath := config.CatalogReadPath(cfg.Catalog.Path, cfgFile)
	log.Printf("debug: loading catalog from %s", catPath)
	cat, err := catalog.Load(catPath)
	if err != nil {
		return fmt.Errorf("loading catalog: %w", err)
	}
	freeCount := len(cat.FreeEntries())
	totalCount := len(cat.Entries)
	log.Printf("catalog: %d free model(s) loaded from %s (total entries: %d)", freeCount, catPath, totalCount)
	if logLevelDebug(cfg) {
		log.Printf("debug: catalog details: free=%d total=%d blocklist=%d updated_at=%v",
			freeCount, totalCount, len(cat.Blocklist), cat.UpdatedAt)
		for _, e := range cat.FreeEntries() {
			log.Printf("debug: catalog entry: provider=%s model=%s tier_type=%s context_window=%d discovered_at=%v needs_reverification=%v",
				e.ProviderID, e.ModelID, e.TierType, e.ContextWindow, e.DiscoveredAt, e.NeedsReverification)
		}
	}
	if freeCount == 0 {
		log.Printf("warning: catalog is empty — run 'free-llm-scan update' to discover free models")
	}

	var ready, noKey, disabled []string
	for i := range cfg.Providers {
		p := &cfg.Providers[i]
		switch {
		case !p.Enabled:
			disabled = append(disabled, p.ID)
		case p.MissingKey():
			noKey = append(noKey, p.ID)
		default:
			ready = append(ready, p.ID)
		}
	}
	log.Printf("providers ready: %s", strings.Join(ready, ", "))
	if len(noKey) > 0 {
		log.Printf("providers skipped (no API key): %s", strings.Join(noKey, ", "))
	}
	if len(disabled) > 0 {
		log.Printf("providers disabled: %s", strings.Join(disabled, ", "))
	}
	if logLevelDebug(cfg) {
		for i := range cfg.Providers {
			p := &cfg.Providers[i]
			log.Printf("debug: provider config: id=%s name=%s base_url=%s enabled=%v priority=%d timeout=%s tier_type=%s api_key_env=%s missing_key=%v",
				p.ID, p.Name, p.BaseURL, p.Enabled, p.Priority, p.Timeout, p.TierType, p.APIKeyEnv, p.MissingKey())
			if p.ExtraHeaders != nil {
				for k, v := range p.ExtraHeaders {
					log.Printf("debug: provider %s extra_header: %s=%s", p.ID, k, v)
				}
			}
			// DiscoveryConfig is a struct, not a pointer; check if it has meaningful values
			if p.Discovery.ModelsEndpoint != "" || p.Discovery.AllFree || p.Discovery.FreeDetectField != "" || len(p.Discovery.FreeMarkers) > 0 || p.Discovery.ProbeForFree || p.Discovery.SkipModelsEndpoint || p.Discovery.HubAPIFilters != "" {
				log.Printf("debug: provider %s discovery: models_endpoint=%s all_free=%v skip_models_endpoint=%v free_detect_field=%s free_detect_value=%s free_markers=%v probe_for_free=%v",
					p.ID, p.Discovery.ModelsEndpoint, p.Discovery.AllFree, p.Discovery.SkipModelsEndpoint,
					p.Discovery.FreeDetectField, p.Discovery.FreeDetectValue, p.Discovery.FreeMarkers, p.Discovery.ProbeForFree)
			}
			// NativeFeatures is a struct, not a pointer; check if it has meaningful values
			if p.NativeFeatures.ServiceTier != "" || p.NativeFeatures.NativeFallbackEnabled || p.NativeFeatures.FreeRouterModel != "" {
				log.Printf("debug: provider %s native_features: enabled=%v free_router_model=%s service_tier=%s",
					p.ID, p.NativeFeatures.NativeFallbackEnabled, p.NativeFeatures.FreeRouterModel, p.NativeFeatures.ServiceTier)
			}
		}
	}
	if len(ready) == 0 {
		log.Printf("warning: no provider has an API key — add one to .env (see .env.example)")
	}

	// Check catalog staleness
	maxAgeHours := time.Duration(cfg.Catalog.MaxAgeHours) * time.Hour
	log.Printf("debug: catalog staleness check: path=%s max_age_hours=%d", catPath, cfg.Catalog.MaxAgeHours)
	if catalog.IsStale(catPath, maxAgeHours) {
		log.Printf("warning: catalog is older than %dh — consider running 'free-llm-scan update'",
			cfg.Catalog.MaxAgeHours)
	} else {
		log.Printf("debug: catalog is fresh (within %dh max age)", cfg.Catalog.MaxAgeHours)
	}

	// Load capability/family YAML data if present
	familiesPath := config.FindDataFile("families.yaml", cfgFile)
	log.Printf("debug: loading families from %s", familiesPath)
	if err := models.LoadFamilies(familiesPath); err != nil {
		log.Printf("families.yaml not found or invalid: %v (family detection disabled)", err)
	} else {
		log.Printf("debug: families.yaml loaded successfully from %s", familiesPath)
	}
	capsPath := config.FindDataFile("capabilities.yaml", cfgFile)
	log.Printf("debug: loading capabilities from %s", capsPath)
	if err := models.LoadCapabilities(capsPath); err != nil {
		log.Printf("capabilities.yaml not found or invalid: %v (capability detection disabled)", err)
	} else {
		log.Printf("debug: capabilities.yaml loaded successfully from %s", capsPath)
	}

	// Set up rate limiters
	rateLimiter := ratelimit.NewGlobalTracker()
	geminiTracker := ratelimit.NewGeminiTracker()

	// Load persisted rate-limit usage (new location with legacy fallback)
	usagePath := config.StateReadPath("usage.json")
	log.Printf("debug: loading usage state from %s", usagePath)
	if usage, err := ratelimit.LoadUsage(usagePath); err != nil {
		log.Printf("usage.json unreadable (starting fresh): %v", err)
	} else {
		rateLimiter.Restore(usage)
		geminiTracker.Restore(usage.Gemini)
		log.Printf("debug: usage state restored: %d providers tracked", len(usage.Providers))
	}

	// Set up reliability tracker (new location with legacy fallback)
	reliabilityTracker := reliability.New()
	relPath := config.StateReadPath("reliability.json")
	log.Printf("debug: loading reliability state from %s", relPath)
	if err := reliability.Load(reliabilityTracker, relPath); err != nil {
		log.Printf("reliability.json not found (starting fresh): %v", err)
	} else {
		log.Printf("debug: reliability state restored from %s", relPath)
	}

	// Set up strategy registry
	similarFamily := ""
	if cfg.Proxy.Similar != nil {
		similarFamily = cfg.Proxy.Similar["model_family"]
	}
	geminiPreferred := ""
	for _, p := range cfg.Providers {
		if p.ID == "gemini" {
			geminiPreferred = p.PreferredVolumeModel
		}
	}
	fanOut := 3
	var longContextOpts strategy.LongContextOptions
	if cfg.Proxy.StrategyOverrides != nil {
		if pOv, ok := cfg.Proxy.StrategyOverrides["parallel"]; ok {
			if fo, ok := pOv["fan_out"].(int); ok {
				fanOut = fo
			}
		}
		if lcOv, ok := cfg.Proxy.StrategyOverrides["long_context"]; ok {
			if qf, ok := lcOv["small_prompt_quality_first"].(bool); ok {
				longContextOpts.SmallPromptQualityFirst = qf
			}
			if th, ok := lcOv["small_prompt_threshold"].(int); ok {
				longContextOpts.SmallPromptThreshold = th
			}
		}
	}

	stratReg := strategy.NewRegistry(reliabilityTracker, rateLimiter, similarFamily, geminiPreferred, fanOut, 5, longContextOpts)
	log.Printf("debug: strategy registry created: fan_out=%d similar_family=%q gemini_preferred=%q",
		fanOut, similarFamily, geminiPreferred)

	// Create server
	srv, err := proxy.NewServer(cfg, cat, stratReg, rateLimiter, geminiTracker, reliabilityTracker)
	if err != nil {
		return fmt.Errorf("config: %w", err)
	}
	log.Printf("debug: proxy server created successfully")

	// Handle graceful shutdown
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Watch catalog file for hot-reload (triggered by git-sync pull or manual update).
	stopCatalogWatch, err := catalog.Watch(cfg.Catalog.Path, func(newCat *catalog.Catalog) {
		srv.UpdateCatalog(newCat)
		log.Printf("catalog: hot-reloaded (%d free models, %d total entries)", len(newCat.FreeEntries()), len(newCat.Entries))
		if logLevelDebug(cfg) {
			log.Printf("debug: catalog hot-reload: %d free entries, %d total entries, blocklist=%d",
				len(newCat.FreeEntries()), len(newCat.Entries), len(newCat.Blocklist))
			for _, e := range newCat.FreeEntries() {
				log.Printf("debug: catalog entry after reload: provider=%s model=%s tier_type=%s context_window=%d",
					e.ProviderID, e.ModelID, e.TierType, e.ContextWindow)
			}
		}
	})
	if err != nil {
		log.Printf("catalog watch error (hot-reload disabled): %v", err)
	} else {
		defer stopCatalogWatch()
		log.Printf("debug: catalog watcher started on %s", cfg.Catalog.Path)
	}

	// Start catalog git-sync (scanner or replica role, depending on config).
	// scanFn is only invoked on the scanner machine; replicas leave it nil.
	scanFn := func(scanCtx context.Context) error {
		return rescanCatalog(scanCtx, cfg.Providers, cfg.Catalog.Path)
	}
	catalog.StartSync(ctx, cfg.Catalog.Path,
		catalog.GitSyncConfig(cfg.Catalog.GitSync), scanFn)

	// Watch config for hot-reload
	stopWatch, err := config.Watch(cfgFile, func(newCfg *config.Config) {
		if err := srv.UpdateConfig(newCfg); err != nil {
			log.Printf("proxy: config reload rejected, keeping the previous config: %v", err)
			return
		}
		log.Printf("proxy: config hot-reloaded")
		if logLevelDebug(newCfg) {
			log.Printf("debug: config hot-reload: log_level=%s strategy=%s providers=%d cache_ttl=%d",
				newCfg.Proxy.LogLevel, newCfg.Proxy.Strategy, len(newCfg.Providers), newCfg.Proxy.CacheTTL)
			log.Printf("debug: config hot-reload: fallback retry_on_429=%v retry_on_5xx=%v max_attempts=%d max_models_per_provider=%d request_timeout=%v first_token_timeout=%v",
				newCfg.Fallback.RetryOn429, newCfg.Fallback.RetryOn5xx, newCfg.Fallback.MaxAttempts,
				newCfg.Fallback.MaxModelsPerProvider, newCfg.Fallback.RequestTimeout, newCfg.Fallback.FirstTokenTimeout)
			log.Printf("debug: config hot-reload: catalog path=%s enriched_path=%s max_age_hours=%d auto_scan_on_start=%v",
				newCfg.Catalog.Path, newCfg.Catalog.EnrichedPath, newCfg.Catalog.MaxAgeHours, newCfg.Catalog.AutoScanOnStart)
			for _, p := range newCfg.Providers {
				log.Printf("debug: config hot-reload provider: id=%s enabled=%v priority=%d timeout=%s tier_type=%s",
					p.ID, p.Enabled, p.Priority, p.Timeout, p.TierType)
			}
		}
	})
	if err != nil {
		log.Printf("config watch error (hot-reload disabled): %v", err)
	} else {
		defer stopWatch()
		log.Printf("debug: config watcher started on %s", cfgFile)
	}

	// Persist daily usage and reliability stats periodically and on shutdown,
	// so a crash or kill -9 loses at most a few minutes of quota tracking.
	// Always write to the new location ($XDG_CONFIG_HOME/free-llm-proxy-router/).
	newUsagePath := config.StateFilePath("usage.json")
	newRelPath := config.StateFilePath("reliability.json")
	log.Printf("debug: state save paths: usage=%s reliability=%s", newUsagePath, newRelPath)
	saveState := func() {
		usage := rateLimiter.Snapshot()
		usage.Gemini = geminiTracker.Snapshot()
		geminiModels := 0
		if usage.Gemini != nil {
			geminiModels = len(usage.Gemini.ModelDayCounts)
		}
		log.Printf("debug: saving state: usage providers=%d gemini models=%d",
			len(usage.Providers), geminiModels)
		if err := ratelimit.SaveUsage(usage, newUsagePath); err != nil {
			log.Printf("saving usage: %v", err)
		} else {
			log.Printf("debug: usage saved to %s", newUsagePath)
		}
		if err := reliability.Save(reliabilityTracker, newRelPath); err != nil {
			log.Printf("saving reliability: %v", err)
		} else {
			log.Printf("debug: reliability saved to %s", newRelPath)
		}
	}
	go func() {
		ticker := time.NewTicker(5 * time.Minute)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				saveState()
			}
		}
	}()

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	go func() {
		<-sigCh
		// A second Ctrl+C or SIGTERM during the drain quits at once.
		signal.Reset(os.Interrupt, syscall.SIGTERM)
		log.Printf("proxy: shutting down (waiting for in-flight requests; again to force)...")
		log.Printf("debug: shutdown signal received, saving state before drain")
		saveState()
		cancel()
	}()

	log.Printf("debug: starting proxy server")
	err = srv.Start(ctx)
	log.Printf("debug: proxy server stopped")
	saveState() // again: requests that finished while draining were counted after the first save
	return err
}

// rescanCatalog runs a full scan and saves it to path. A provider whose scan
// fails or returns nothing keeps its previous entries: the scanner loop pushes
// this file to every replica, so one flaky provider must not wipe its models
// fleet-wide.
func rescanCatalog(ctx context.Context, providers []config.ProviderConfig, path string) error {
	log.Printf("debug: rescanCatalog: path=%s providers=%d", path, len(providers))
	for _, p := range providers {
		log.Printf("debug: rescanCatalog provider: id=%s enabled=%v", p.ID, p.Enabled)
	}
	existing, _ := catalog.Load(path)
	if existing != nil {
		log.Printf("debug: rescanCatalog: existing catalog loaded: %d entries, blocklist=%d",
			len(existing.Entries), len(existing.Blocklist))
	}
	newCat, err := scan.NewDispatcher().ScanAll(ctx, providers)
	if err != nil {
		return err
	}
	log.Printf("debug: rescanCatalog: scan complete: %d entries from scan", len(newCat.Entries))
	if existing != nil {
		newCat.Blocklist = existing.Blocklist
		log.Printf("debug: rescanCatalog: carried forward blocklist: %d entries", len(existing.Blocklist))
	}
	newCat.FilterBlocklisted()
	log.Printf("debug: rescanCatalog: after filter_blocklisted: %d entries", len(newCat.Entries))
	if kept := newCat.KeepUnscanned(existing); len(kept) > 0 {
		log.Printf("scan: no results from %v — kept their previous entries", kept)
		log.Printf("debug: rescanCatalog: kept unscanned providers: %v", kept)
	}
	log.Printf("debug: rescanCatalog: saving catalog to %s with %d entries", path, len(newCat.Entries))
	if err := catalog.Save(newCat, path); err != nil {
		return err
	}
	log.Printf("debug: rescanCatalog: catalog saved successfully")
	return nil
}

// logLevelDebug reports whether the config's log_level is "debug".
func logLevelDebug(cfg *config.Config) bool {
	return cfg != nil && cfg.Proxy.LogLevel == "debug"
}
