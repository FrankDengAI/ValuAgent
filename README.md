<div align="center">

# ValuAgent

### Causal hierarchical multimodal reasoning for intelligent second-hand mobile valuation

<br/>

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License MIT](https://img.shields.io/badge/License-MIT-2ea44f?style=for-the-badge)](LICENSE)
[![Ruff](https://img.shields.io/badge/lint-Ruff-000?style=for-the-badge&logo=ruff&logoColor=d7ff64)](https://github.com/astral-sh/ruff)

<br/>

[![OmegaConf](https://img.shields.io/badge/config-OmegaConf-221b2e?style=flat-square&logoColor=white)](https://github.com/omry/omegaconf)
[![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)](https://pytest.org/)
[![timm](https://img.shields.io/badge/vision-timm-0089D6?style=flat-square)](https://github.com/huggingface/pytorch-image-models)
[![Transformers](https://img.shields.io/badge/text-Transformers-FFD21F?style=flat-square&logo=huggingface&logoColor=black)](https://github.com/huggingface/transformers)

<br/>

<table>
  <tr>
    <td align="center" width="100%">
      <a href="readme-assets/figure1-overview.svg">
        <img src="./readme-assets/figure1-overview.svg" width="98%" alt="Figure 1 — ValuAgent pipeline overview"/>
      </a>
      <p align="center"><sub><b>Figure 1.</b> Listing-level multimodal signals pass through <b>DDVR</b> (disentangled vision), <b>VCCI</b> (DAG-guided fusion + counterfactuals), and <b>UCGB</b> (Dirichlet evidence + ordinal pricing) to obtain a <b>grade distribution</b>, <b>uncertainty</b> summaries (aleatoric / epistemic), and a calibrated <b>price interval</b> <code>[v_lo, v_hi]</code>.</sub></p>
    </td>
  </tr>
</table>

<br/>

**[Overview](#overview)** ·
**[Live demo](#live-demo)** ·
**[Highlights](#highlights)** ·
**[Architecture](#architecture)** ·
**[Install](#install)** ·
**[Quickstart](#quickstart)** ·
**[Layout](#repository-layout)** ·
**[Config](#configuration)** ·
**[Debug and MCP](#debugging-and-mcp)** ·
**[Citation](#citation)**

<br/>

</div>

[![Live demo](https://img.shields.io/badge/live_demo-coming_soon-8b949e?style=for-the-badge)](https://github.com/FrankDengAI/ValuAgent#live-demo)

---

## Live demo

A hosted **interactive demo** (Gradio / Streamlit / static site) will be linked here after deployment.

| Status | URL |
|:--|:--|
| **Planned** | Replace `TBD` below and update the badge link above. |

**Demo URL:** `TBD` — e.g. `https://your-demo.example.com`

---

## Overview

> Research-grade PyTorch code for **second-hand mobile valuation**: disentangled vision (**DDVR**), causal cross-modal fusion (**VCCI**), and uncertainty-aware grades + prices (**UCGB**), with baselines **B1–B10**, paper-style metrics, optional LLM probes, and figure generators.

ValuAgent follows a NeurIPS-style story: learn **what** drives grade and price (multimodal fusion under structure), **how** vision factorizes into functional vs. cosmetic cues, and **how confident** the model is (Dirichlet head + interval outputs).

---

## Highlights

| Topic | What you get |
|:--|:--|
| **DDVR** | Dual visual subspaces + decoder; price-aware structure on **z_func**; optional cosmetic view for style invariance. |
| **VCCI** | Modality tokens, learnable sparse **DAG**, NOTEARS-style acyclicity, DAG-guided attention fusion, **counterfactual** hooks. |
| **UCGB** | **Dirichlet α** → expected grade **p̂**, **u_al / u_ep**, ordinal-linked **\[v_lo, v_hi\]**. |
| **Engine** | AMP, EMA, augmented Lagrangian on DAG signal, `CheckpointManager`, synthetic smoke configs. |
| **Ecosystem** | B1–B10 baselines · Acc-1 / boundary / MAE / ECE / consistency · `ValuAgentHarness` · optional **MCP** stdio server. |

---

## Architecture

**Static diagram:** Figure 1 lives in [`readme-assets/figure1-overview.svg`](readme-assets/figure1-overview.svg) (vector SVG). **Interactive (GitHub renders Mermaid):**

```mermaid
flowchart LR
  subgraph IN[" "]
    direction TB
    I1["RGB (1–6 views)"]
    I2["Text → BERT"]
    I3["Specs · battery · accessories"]
  end

  subgraph DDVR[" DDVR "]
    D["Encoder + decoder<br/>z_func · z_cosm · x̂_v"]
  end

  subgraph VCCI[" VCCI "]
    V["Tokens + DAG<br/>fusion · CF"]
  end

  subgraph UCGB[" UCGB "]
    U["Dirichlet α<br/>ordinal bands"]
  end

  subgraph OUT[" "]
    O1["p̂ (S–C)"]
    O2["u_al · u_ep"]
    O3["[v_lo, v_hi]"]
  end

  IN --> DDVR --> VCCI --> UCGB --> OUT
```

Module map: [`docs/architecture.md`](docs/architecture.md) · Training call order: [`docs/CALL_GRAPH.md`](docs/CALL_GRAPH.md)

---

## Install

<table>
<tr>
<td width="50%" valign="top">

**1 · Clone & enter**

```bash
git clone https://github.com/FrankDengAI/ValuAgent.git
cd ValuAgent
```

If this README lives in a nested `code/` folder in your clone, run `cd code` before creating the venv.

```bash
python -m venv .venv
```

</td>
<td width="50%" valign="top">

**2 · Activate & install**

*Windows (PowerShell)*

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

*macOS / Linux*

```bash
source .venv/bin/activate
pip install -e ".[dev]"
```

</td>
</tr>
</table>

<details>
<summary><b>Optional extras</b></summary>

| Command | Use |
|--------|-----|
| `pip install -e ".[apis]"` | OpenAI / Google / Anthropic probes |
| `pip install -e ".[mcp]"` | MCP stdio server (`python -m valuagent.mcp`) |

</details>

---

## Quickstart

| Step | Command |
|:--|:--|
| **Tests** | `pytest -q` |
| **Smoke train** | `python scripts/train.py --config configs/experiment/smoke.yaml` |
| **Full train** | `python scripts/train.py --config configs/experiment/train_valuagent.yaml` |
| **Eval** | `python scripts/evaluate.py --config configs/experiment/smoke.yaml` |
| **Dummy weights** | `make seed-artifacts` |
| **Export bundle** | `make export-bundle` |

---

## Repository layout

<details>
<summary><b>Repository tree (click to expand)</b></summary>

```
code/
├── valuagent/      # models · losses · data · engine · metrics · analysis · llm_api · harness · mcp
├── configs/        # model · data · trainer · experiment · baseline · paths
├── scripts/        # train · evaluate · debug_harness · run_mcp_server · figures · …
├── tests/
├── readme-assets/  # README figures (Figure 1 SVG, future PNGs for GitHub)
├── docs/           # architecture · datasets · CALL_GRAPH · assets/
├── artifacts/      # checkpoints · weights/dummy · exports
├── data/           # README · manifests (raw/processed ignored by default)
└── logs/
```

</details>

---

## Configuration

Experiment YAML under `configs/experiment/` merges `defaults:` via [`valuagent/utils/compose_config.py`](valuagent/utils/compose_config.py) — **no Hydra runtime**. CLI overrides after `--`:

```bash
python scripts/train.py --config configs/experiment/smoke.yaml -- model.optim.lr=3e-5
```

---

## Debugging and MCP

| Entry | Command / pointer |
|:--|:--|
| **CLI harness** | `python scripts/debug_harness.py --op shapes` · `loss` · `summary` · `callgraph` |
| **API** | [`ValuAgentHarness`](valuagent/harness/session.py) |
| **MCP** | `pip install -e ".[mcp]"` → `python -m valuagent.mcp` or `valuagent-mcp` · see [`mcp.cursor.example.json`](mcp.cursor.example.json) |

Set `VALUAGENT_RUN_SLOW=1` to run tests that download **timm** + **BERT** weights.

---

## API keys (optional probes)

`OPENAI_API_KEY` · `GOOGLE_API_KEY` or `GEMINI_API_KEY` · `ANTHROPIC_API_KEY` — copy [`.env.example`](.env.example) → `.env`.

---

## Reproduction checklist

- **Data:** partner corpus + manifests → [`data/README.md`](data/README.md)  
- **Weights:** `artifacts/weights/dummy/*.pt` are placeholders only  
- **GPU:** match `torch` / CUDA build; tune `device` and batch size in YAML  

---

## Citation

```bibtex
@misc{valuagent2026code,
  title        = {ValuAgent: Causal Hierarchical Multimodal Reasoning for Intelligent Second-Hand Mobile Valuation},
  author       = {Anonymous},
  year         = {2026},
  howpublished = {\url{https://github.com/FrankDengAI/ValuAgent}},
  note         = {Research code release}
}
```

---

<div align="center">

<br/>

**ValuAgent** · multimodal valuation · reproducible research code

<br/>

</div>
