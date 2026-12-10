package strategy

import (
	"log"
	"sort"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/models"
)

// StrategyEconomical minimises credit/quota consumption by preferring
// true free-tier providers over credit-based ones, and smaller models within
// each tier.
type StrategyEconomical struct{}

func (s *StrategyEconomical) Name() string { return "economical" }

func (s *StrategyEconomical) Rank(req Request, entries []catalog.CatalogEntry, enriched *models.EnrichedCatalog) []RankedEntry {
	log.Printf("debug: strategy/economical: Rank: %d entries to rank", len(entries))
	ranked := make([]RankedEntry, 0, len(entries))
	for i, e := range entries {
		if !e.IsFree {
			log.Printf("debug: strategy/economical: entry %d skipped not free: provider=%s model=%s", i, e.ProviderID, e.ModelID)
			continue
		}
		score := economicalScore(e)
		log.Printf("debug: strategy/economical: entry %d provider=%s model=%s score=%f", i, e.ProviderID, e.ModelID, score)
		ranked = append(ranked, RankedEntry{
			Entry:      &entries[i],
			ProviderID: e.ProviderID,
			ModelID:    e.ModelID,
			Score:      score,
		})
	}
	log.Printf("debug: strategy/economical: ranked %d candidates after sorting", len(ranked))
	sort.Slice(ranked, func(i, j int) bool {
		return ranked[i].Score < ranked[j].Score
	})
	return ranked
}

func economicalScore(e catalog.CatalogEntry) float64 {
	log.Printf("debug: strategy/economical: economicalScore: provider=%s model=%s tier_type=%s", e.ProviderID, e.ModelID, e.TierType)
	base := 0.0
	// Credit-based = more expensive in the long run
	if e.TierType == "credit" {
		base += 100.0
		log.Printf("debug: strategy/economical: economicalScore: credit tier, base=100.0")
	}
	// Within each tier, prefer smaller models (use less quota/tokens)
	params := e.ParamScale()
	size := params.Effective
	if size == 0 {
		size = params.Billions
		log.Printf("debug: strategy/economical: economicalScore: size was 0, using billions %f", params.Billions)
	}
	result := base + size
	log.Printf("debug: strategy/economical: economicalScore: base=%f size=%f result=%f", base, size, result)
	return result
}
