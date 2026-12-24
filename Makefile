# Every command of this repository. `make` alone lists them.
JULIA ?= julia
LEAN ?= lean
PYTHON ?= python3
JL := $(JULIA) --startup-file=no
ENVS := docs examples benchmark test/lint test/typecheck

.DEFAULT_GOAL := help
.PHONY: help install lint type fmt fmt-check check check-full test test-python proofs docs example bench clean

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

test-python: python/.venv/ready ## test the Python interface against this copy of the package
	PYTHON_JULIACALL_EXE="$$(command -v $(JULIA))" PYTHON_JULIACALL_PROJECT=python/.venv/julia \
		python/.venv/bin/python -m pytest -q python/test

proofs: ## check the Lean proofs (version in proofs/lean-toolchain; LEAN=path/to/lean)
	$(LEAN) proofs/Guarantees.lean
	$(LEAN) proofs/Symmetry.lean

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

# Python with juliacall, and Julia's side of it in the same version, next to this copy of Uriel
python/.venv/ready: python/pyproject.toml Project.toml
	$(PYTHON) -m venv python/.venv
	python/.venv/bin/python -m pip install -q -e 'python[test]'
	$(JL) --project=python/.venv/julia \
		-e 'using Pkg; Pkg.develop(path="."); Pkg.add(name="PythonCall", version=ARGS[1])' \
		"$$(python/.venv/bin/python -c 'from importlib.metadata import version; print(version("juliacall"))')"
	@touch $@

# An environment that uses this copy of the package; set up again when its dependencies change
%/Manifest.toml: %/Project.toml Project.toml
	$(JL) --project=$* -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
	@touch $@
