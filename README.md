# Quant Validation & Pre-Trade Risk Toolkit

[![Unit Tests](https://github.com/mcmonotrust/quant-validation-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/mcmonotrust/quant-validation-toolkit/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-38BDF8.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-10B981.svg)

A self-contained Python engineering showcase demonstrating quantitative software engineering practices for **auditing, validating, and safely automating client-supplied trading strategies** — demonstrated strictly on **synthetic data**.

> **Scope & Compliance Notice:** This repository is a **software engineering & validation demonstration only**. It contains **no live trading strategies, no trading signals, no proprietary client code, and no financial or investment advice**. Users must independently verify and validate all code and outputs on their own side before any use.

---

## What's Inside

| Module | Purpose |
| :--- | :--- |
| [`src/causality_audit.py`](src/causality_audit.py) | Demonstrates how a 1-line NumPy convolution slice introduces lookahead leakage (`[n-1:T+n-1]` vs `[:T]`) and provides a reusable `assert_causal_signal()` future-perturbation test. |
| [`src/pre_trade_risk.py`](src/pre_trade_risk.py) | Modular pre-trade risk gate enforcing per-order notional caps, portfolio gross exposure limits, naked-short prevention, and daily drawdown kill-switches. |
| [`src/tearsheet_generator.py`](src/tearsheet_generator.py) | Generates an institutional dark-mode `1600×1200` PNG tearsheet + standalone HTML report with In-Sample/Out-of-Sample splits, underwater drawdowns, monthly heatmaps, and **1,000-path Monte Carlo bootstrap** drawdown diagnostics. |
| [`tests/test_validation_suite.py`](tests/test_validation_suite.py) | Automated unit test suite verifying lookahead detection, causal invariance, and pre-trade kill-switch enforcement. |

---

## Sample Validation Tearsheet Output (Synthetic Data Only)

![Sample Validation Tearsheet](assets/sample_tearsheet.png)

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Run automated causality & pre-trade risk unit tests
python3 -m unittest discover -s tests -v

# 2. Generate a sample institutional tearsheet (synthetic data, 1,000-path Monte Carlo)
python3 src/tearsheet_generator.py --demo --output-prefix assets/demo_output
```

---

## Work With Me (Contra)

I help traders, fintech teams, and desks **build, audit, validate, and automate their own documented trading rules** under strict NDA with 100% client IP ownership — never creating/selling profitable strategies, never sharing strategies, and never providing financial advice.

* **Hire or Inquire on Contra:** [https://contra.com/chris_mcmonagle_onjnd5vh](https://contra.com/chris_mcmonagle_onjnd5vh)
