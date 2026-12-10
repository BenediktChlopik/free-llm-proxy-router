package strategy

import (
	"log"
	"sort"

	"github.com/kaiser-data/free-llm-proxy-router/pkg/catalog"
	"github.com/kaiser-data/free-llm-proxy-router/pkg/models"
)

// StrategyParallel spreads a request across providers: it ranks the fastest
// model of each provider (see speedScore), fastest providers first, and keeps
// the top FanOut (default 3). The fallback chain tries them in turn, so a
// provider that fails is followed by a different provider, not by another of
// its own models. Calls are sequential: firing them concurrently would spend
// several free quotas on every request.
type StrategyParallel struct {
	FanOut int
}

func (s *StrategyParallel) Name() string { return "parallel" }

func (s *StrategyParallel) Rank(req Request, entries []catalog.CatalogEntry, enriched *models.EnrichedCatalog) []RankedEntry {
	log.Printf("debug: strategy/parallel: Rank: %d entries to rank, FanOut=%d", len(entries), s.FanOut)
	// One entry per provider: its fastest free model. Ties keep catalog order.
	var ranked []RankedEntry
	best := map[string]int{} // provider → index in ranked
	for i := range entries {
		e := &entries[i]
		if !e.IsFree {
			log.Printf("debug: strategy/parallel: entry %d skipped not free: provider=%s model=%s", i, e.ProviderID, e.ModelID)
			continue
		}
		score := speedScore(e)
		log.Printf("debug: strategy/parallel: entry %d provider=%s model=%s score=%f", i, e.ProviderID, e.ModelID, score)
		if j, ok := best[e.ProviderID]; ok {
			if score < ranked[j].Score {
				log.Printf("debug: strategy/parallel: replacing provider %s entry (old score=%f new score=%f)", e.ProviderID, ranked[j].Score, score)
				ranked[j] = RankedEntry{Entry: e, ProviderID: e.ProviderID, ModelID: e.ModelID, Score: score}
			}
			continue
		}
		best[e.ProviderID] = len(ranked)
		ranked = append(ranked, RankedEntry{Entry: e, ProviderID: e.ProviderID, ModelID: e.ModelID, Score: score})
	}
	log.Printf("debug: strategy/parallel: %d providers ranked before fanout filter", len(ranked))
	sort.SliceStable(ranked, func(i, j int) bool {
		return ranked[i].Score < ranked[j].Score
	})
	fanOut := s.FanOut
	if fanOut <= 0 {
		fanOut = 3
		log.Printf("debug: strategy/parallel: FanOut was <=0, defaulting to 3")
	}
	if len(ranked) > fanOut {
		log.Printf("debug: strategy/parallel: truncating from %d to %d entries", len(ranked), fanOut)
		ranked = ranked[:fanOut]
	}
	log.Printf("debug: strategy/parallel: final ranked %d entries", len(ranked))
	return ranked
}
