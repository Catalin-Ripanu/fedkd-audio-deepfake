PY ?= python3

CANONICAL_RESULTS := $(addprefix results/,centralized_lfcc centralized_logmel centralized_mfcc kd_r50_to_r18 kd_vit_to_r18 kd_vit_to_r50 mtkd_uniform mtkd_entropy mtkd_fixed fl_r50 fl_r18 fl_r50_logmel fl_r18_logmel flkd_r18 flkd_r18_logmel fl_prox_mu0.001 fl_avgm dp_clip10_sigma0 dp_clip10_ns0.1 dp_clip10_ns0.5 dp_clip10_ns1.0)
FEATURES_ROOT ?= features_cache
LA_MANIFEST ?= data/manifests/asvspoof_la.csv
ITW_MANIFEST ?= data/manifests/in_the_wild.csv
NUM_WORKERS ?= 16

.PHONY: test test-fast manifests features tables tables-dev clean

test:
	CUDA_VISIBLE_DEVICES="" $(PY) -m pytest tests/ -q

test-fast:
	CUDA_VISIBLE_DEVICES="" $(PY) -m pytest tests/ -q -m "not slow" -x

manifests:
	@echo "usage: $(PY) scripts/prepare_asvspoof.py --root <LA_DIR>"
	@echo "       $(PY) scripts/prepare_itw.py --root <ITW_DIR>"

features:
	@set -e; for K in mfcc lfcc logmel; do \
		$(PY) scripts/precompute_features.py data.features_dir=$(FEATURES_ROOT)/$$K data.feature.kind=$$K manifest=$(LA_MANIFEST) data.num_workers=$(NUM_WORKERS); \
		$(PY) scripts/precompute_features.py data.features_dir=$(FEATURES_ROOT)/$$K data.feature.kind=$$K manifest=$(ITW_MANIFEST) data.num_workers=$(NUM_WORKERS); \
	done

tables:
	$(PY) scripts/aggregate_results.py $(CANONICAL_RESULTS)

tables-dev:
	$(PY) scripts/aggregate_results.py $(CANONICAL_RESULTS) --select-round dev

clean:
	find . -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache
