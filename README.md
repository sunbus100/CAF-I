# CAF-I: Collaborative Agent Framework for Irony Detection

[![arXiv](https://img.shields.io/badge/arXiv-2506.08430-b31b1b.svg)](https://arxiv.org/abs/2506.08430)
[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

CAF-I is a multi-agent framework leveraging Large Language Models for sarcasm and irony detection through collaborative intelligence between specialized agents.

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/CAF-I.git
cd CAF-I

# Install dependencies
pip install -r datasets/requirements.txt
```

## Quick Start

### 1. Configure APIs

Edit `CAFI/client.py` and `MultiProcessTest.py`:
```python
# Set your API endpoint and keys
baseurl = 'your_api_endpoint'
api_key = 'your_api_key'
```

### 2. Run CAF-I

```bash
# Run multi-agent framework
python MultiProcessTest.py

# Run with time analysis
python MultiProcessTestwithTimeLatency.py
```

### 3. Run Baseline Experiments

```bash
# Format: python code/[model]_models/[model]_[strategy].py --task_name [dataset] --strategy [strategy]

# Examples
python code/gpt_models/gpt-4o_boc.py --task_name iacv2 --strategy boc
python code/claude_models/claude_goc.py --task_name mustard --strategy goc
python code/llama_models/llama_boc_api.py --task_name semeval --strategy boc
python code/qwen_models/qwen_tot_api.py --task_name iacv1 --strategy tot
```

## CAF-I Architecture

The framework consists of five specialized agents working collaboratively:

1. **Context Agent** - Analyzes contextual consistency
2. **Semantic Agent** - Evaluates semantic contradictions
3. **Rhetorical Agent** - Detects rhetorical devices
4. **Decision Agent** - Synthesizes multi-agent outputs
5. **Evaluation Agent** - Provides refinement feedback

The agents operate in two rounds with shared documents for collaborative optimization.

## Supported Models & Strategies

### Models
- GPT-4o (OpenAI)
- Claude 3.5 Sonnet (Anthropic)
- Llama 3-8B (Meta)
- Qwen 2-7B (Alibaba)

### Prompting Strategies
- **BoC** - Bag-of-Cues
- **GoC** - Graph-of-Cues
- **CoC** - Chain-of-Cues
- **ToC** - Tree-of-Cues
- **ToT** - Tree-of-Thought
- **IO-CoT** - Input-Output Chain-of-Thought

### Datasets
- **iACv1/v2** - Irony detection benchmarks
- **MUSTARD** - Multimodal sarcasm dataset
- **SemEval-2018** - Irony detection in tweets
- **CMMA** - Chinese multi-modal dataset
- **UR-FUNNY** - Humor detection dataset

## Advanced Usage

### K-Shot Learning
```bash
python code/kshot_models/claude_boc_kshot.py --task_name iacv2 --strategy boc --k_fold 3
python code/kshot_models/gpt-4o_goc_kshot.py --task_name mustard --strategy goc --k_fold 5
```

### Ablation Studies
```bash
# Remove linguistic cues
python code/claude_models/claude_boc.py --task_name iacv2 --strategy boc --ablation_type _wo_lin

# Remove contextual cues
python code/claude_models/claude_boc.py --task_name iacv2 --strategy boc --ablation_type _wo_con

# Remove emotional cues
python code/claude_models/claude_boc.py --task_name iacv2 --strategy boc --ablation_type _wo_emo
```

### Distributed Training (ToC)
```bash
# Requires multiple GPUs
torchrun --nproc_per_node 6 code/llama_models/train_llama_toc_hf_ddp.py
torchrun --nproc_per_node 6 code/qwen_models/train_qwen_toc_hf_ddp.py
```

## Parameters

| Parameter | Description | Options |
|-----------|-------------|---------|
| `--task_name` | Dataset to use | iacv1, iacv2, mustard, semeval |
| `--strategy` | Prompting strategy | boc, goc, coc, toc, tot, io-cot |
| `--ablation_type` | Ablation study type | _wo_lin, _wo_con, _wo_emo |
| `--k_fold` | Number of examples for k-shot | Integer (e.g., 1, 3, 5) |

## Project Structure

```
CAF-I/
├── CAFI/                    # Multi-agent framework
│   ├── ContextAgent.py
│   ├── SemanticAgent.py
│   ├── RhetoricalAgent.py
│   ├── DecisionAgent.py
│   ├── EvaluateAgent.py
│   └── client.py           # API configurations
├── code/                   # Model implementations
│   ├── claude_models/
│   ├── gpt_models/
│   ├── llama_models/
│   ├── qwen_models/
│   └── kshot_models/
├── datasets/               # Data and requirements
│   ├── sarcasm/
│   ├── humor/
│   └── requirements.txt
├── MultiProcessTest.py     # Main CAF-I execution
└── README.md
```

## Citation

```bibtex
@article{liu2025caf,
  title={CAF-I: A Collaborative Multi-Agent Framework for Enhanced Irony Detection with Large Language Models},
  author={Liu, Ziqi and Zhou, Ziyang and Hu, Mingxuan},
  journal={arXiv preprint arXiv:2506.08430},
  year={2025}
}
```

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Contact

- Issues: [GitHub Issues](https://github.com/yourusername/CAF-I/issues)
- Email: your.email@institution.edu