package main

import (
	"errors"
	"os/exec"
	"path/filepath"
	"testing"
)

// When the listen address cannot be bound, lethed logs "server stopped" but
// then reports "shut down cleanly" and exits 0, hiding the startup failure.
func TestListenFailureExitsNonZero(t *testing.T) {
	bin := filepath.Join(t.TempDir(), "lethed")
	if out, err := exec.Command("go", "build", "-o", bin, ".").CombinedOutput(); err != nil {
		t.Fatalf("build: %v\n%s", err, out)
	}
	out, err := exec.Command(bin, "-addr", "127.0.0.1:99999", "-journal", "").CombinedOutput()
	var ee *exec.ExitError
	if !errors.As(err, &ee) {
		t.Fatalf("expected non-zero exit for unbindable address, got err=%v\n%s", err, out)
	}
}
