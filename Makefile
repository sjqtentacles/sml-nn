# sml-nn build
#
#   make test       build + run tests under MLton (default)
#   make test-poly  build + run tests under Poly/ML
#   make all-tests  run the suite under both compilers
#   make example    build + run the demo
#   make clean      remove build artifacts
#
# Layout B (dependent): own sources live in src/; sml-tensor and sml-autodiff
# are vendored under lib/ and loaded first (see src/sources.mlb).

MLTON       ?= mlton
BIN         := bin
SRCDIR      := src
TENSORDIR   := lib/github.com/sjqtentacles/sml-tensor
AUTODIFFDIR := lib/github.com/sjqtentacles/sml-autodiff
TEST_MLB    := test/sources.mlb
SRCS        := $(wildcard $(SRCDIR)/*.sml $(SRCDIR)/*.sig) \
               $(wildcard $(TENSORDIR)/*.sml $(TENSORDIR)/*.sig) \
               $(wildcard $(AUTODIFFDIR)/*.sml $(AUTODIFFDIR)/*.sig) \
               $(wildcard test/*.sml) $(TEST_MLB) $(SRCDIR)/sources.mlb

.PHONY: all test poly test-poly all-tests example clean

all: $(BIN)/test-mlton

$(BIN)/test-mlton: $(SRCS) | $(BIN)
	$(MLTON) -output $@ $(TEST_MLB)

test: $(BIN)/test-mlton
	$(BIN)/test-mlton

poly: $(BIN)/test-poly

$(BIN)/test-poly: $(SRCS) tools/polybuild | $(BIN)
	sh tools/polybuild -o $@ $(TEST_MLB)

test-poly: $(BIN)/test-poly
	$(BIN)/test-poly

all-tests: test test-poly

example: $(BIN)/demo
	./$(BIN)/demo

$(BIN)/demo: $(SRCS) examples/demo.sml examples/sources.mlb | $(BIN)
	$(MLTON) -output $@ examples/sources.mlb

$(BIN):
	mkdir -p $(BIN)

clean:
	rm -rf $(BIN)
