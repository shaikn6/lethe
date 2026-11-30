package memory

import (
	"path/filepath"
	"testing"

	"github.com/shaikn6/lethe/internal/policy"
)

// SetWeights leaves ItemBaseline untouched in memory, so the journaled learn
// record must carry it too or a restart would silently reset it.
func TestSetWeightsReplayKeepsItemBaseline(t *testing.T) {
	path := filepath.Join(t.TempDir(), "j")
	s := open(t, Options{JournalPath: path})
	m := remember(t, s, Memory{Text: "alpha beta", Importance: 0.5})
	r := recall(t, s, Query{Text: "alpha", K: 1, Explore: true})
	if err := s.Feedback(r.ID, 1, []string{m.ID}); err != nil {
		t.Fatal(err)
	}
	var w policy.Features
	w[policy.Keyword] = 1
	if err := s.SetWeights(w); err != nil {
		t.Fatal(err)
	}
	before := s.policy.ItemBaseline
	if before == 0 {
		t.Fatal("setup: ItemBaseline should be non-zero")
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	s2 := open(t, Options{JournalPath: path})
	if after := s2.policy.ItemBaseline; after != before {
		t.Fatalf("ItemBaseline changed across restart: live=%v replayed=%v", before, after)
	}
}
