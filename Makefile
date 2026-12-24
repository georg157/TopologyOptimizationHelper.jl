# Every command of this repository. `make` alone lists them.
JULIA ?= julia
LEAN ?= lean
JL := $(JULIA) --startup-file=no
ENVS := docs examples benchmark test/lint test/typecheck

.DEFAULT_GOAL := help
.PHONY: help install lint type fmt fmt-check check check-full test test-cpp proofs docs example bench clean

help: ## list the commands
	@awk -F ':.*## ' '/^[a-z-]+:.*## / { printf "make %-12s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

install: $(ENVS:%=%/Manifest.toml) ## install all dependencies and turn on the pre-commit hook
	$(JL) --project=. -e 'using Pkg; Pkg.instantiate()'
	git config core.hooksPath .github/hooks

lint: test/lint/Manifest.toml ## lint with Aqua: ambiguities, exports, dependencies, type piracy
	$(JL) --project=test/lint -e 'using Test, Uriel; include("test/test_quality.jl")'

type: test/typecheck/Manifest.toml ## static type analysis with JET
	$(JL) --project=test/typecheck test/typecheck/jet.jl

fmt: test/lint/Manifest.toml ## format the code
	$(JL) --project=test/lint test/lint/fmt.jl

fmt-check: test/lint/Manifest.toml ## report unformatted files without changing them
	$(JL) --project=test/lint test/lint/fmt.jl --check

check: test/lint/Manifest.toml ## the pre-commit checks: staged files' format, folder rules, frozen paper code
	JULIA="$(JULIA)" .github/hooks/pre-commit

check-full: check lint fmt-check type ## check, lint, fmt-check and type: what CI runs besides tests, proofs and docs

test: ## the test suite, a few minutes
	$(JL) --project=. -e 'using Pkg; Pkg.test()'

test-cpp: ## build and test the C++ trial port
	cmake -S cpp -B cpp/build
	cmake --build cpp/build
	ctest --test-dir cpp/build --output-on-failure

proofs: ## check the Lean proofs (version in proofs/lean-toolchain; LEAN=path/to/lean)
	$(LEAN) proofs/Guarantees.lean

docs: docs/Manifest.toml ## build the website into docs/build
	$(JL) --project=docs docs/make.jl

example: examples/Manifest.toml ## run an example: make example NAME=cavity_2d
	@test -f "examples/$(NAME).jl" || { echo "usage: make example NAME=cavity_2d"; exit 2; }
	$(JL) --project=examples examples/$(NAME).jl

bench: benchmark/Manifest.toml ## run a benchmark: make bench NAME=pipeline ARGS="binary off 1 30 1000"
	@test -f "benchmark/$(NAME).jl" || { echo 'usage: make bench NAME=pipeline ARGS="binary off 1 30 1000"'; exit 2; }
	$(JL) --project=benchmark benchmark/$(NAME).jl $(ARGS)

clean: ## remove the built website and the installed environments, e.g. after changing Julia version
	rm -rf docs/build Manifest.toml $(ENVS:%=%/Manifest.toml)

# An environment that uses this copy of the package; set up again when its dependencies change
%/Manifest.toml: %/Project.toml Project.toml
	$(JL) --project=$* -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
	@touch $@
