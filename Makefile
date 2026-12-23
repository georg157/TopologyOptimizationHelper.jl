# Every command of this branch. `make` alone lists them.
JULIA ?= julia
PYTHON ?= $(shell command -v python3)
JL := $(JULIA) --startup-file=no
ENVS := test/lint test/typecheck

.DEFAULT_GOAL := help
.PHONY: help install lint type fmt fmt-check check check-full test published clean

help: ## list the commands
	@awk -F ':.*## ' '/^[a-z-]+:.*## / { printf "make %-12s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

install: $(ENVS:%=%/Manifest.toml) ## install all dependencies
	$(JL) --project=. -e 'using Pkg; Pkg.instantiate()'

lint: test/lint/Manifest.toml ## lint with Aqua
	$(JL) --project=test/lint -e 'using Test, TopologyOptimizationHelper; include("test/test_quality.jl")'

type: test/typecheck/Manifest.toml ## static type analysis with JET
	$(JL) --project=test/typecheck test/typecheck/jet.jl

fmt: test/lint/Manifest.toml ## format the code, except paper/
	$(JL) --project=test/lint test/lint/fmt.jl

fmt-check: test/lint/Manifest.toml ## report unformatted files without changing them
	$(JL) --project=test/lint test/lint/fmt.jl --check

check: ## folder rules: src/ without cycles, complete READMEs
	$(JL) test/architecture.jl

check-full: check lint fmt-check type ## check, lint, fmt-check and type, as in CI

test: ## the test suite
	$(JL) --project=. -e 'using Pkg; Pkg.test()'

published: ## run the code exactly as published, commit 8a0b588 (Julia 1.11, matplotlib)
	rm -rf published && mkdir published && git archive 8a0b58817b0f53a0f281217ae9c898c3a75260c7 Project.toml Manifest.toml src test | tar -x -C published
	cd published && PYTHON="$(PYTHON)" MPLBACKEND=Agg $(JL) --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.build("PyCall"); Pkg.test(); include("../test/published.jl")'

clean: ## remove the installed environments and the copy of the published code
	rm -rf published Manifest.toml $(ENVS:%=%/Manifest.toml)

# An environment that uses this copy of the package; set up again when its dependencies change
%/Manifest.toml: %/Project.toml Project.toml
	$(JL) --project=$* -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
	@touch $@
