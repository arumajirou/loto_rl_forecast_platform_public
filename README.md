# Loto RL Forecast Platform

Research software for six lottery games and 33 univariate series. Includes public model metadata intake, strict CSV validation, a bounded data refresh client, a contextual reward policy and baseline forecasts. No deep RL training or pretrained model runtime is implemented. No predictive advantage is certified.

## Local verification

Requires Python 3.13 and uv. Run from this checkout:

```sh
bash scripts/check.sh
```

For research, use local directories outside the checkout:

```sh
uv run --locked loto-rl --db /path/to/local/catalog.sqlite collect --snapshot first --max-pages 10 --budget 180
uv run --locked python -m loto_rl.forecast --data-root /path/to/local/data --out /path/to/local/output
```

Keep raw datasets, SQLite, credentials, model weights and raw logs outside Git. The refresh source is not an official result certification. See docs/RESEARCH_PLAN.md for the evaluation design. Do not interpret research outputs as guaranteed lottery winnings.
