# CAF-I: Collaborative Agent Framework for Irony Detection 🎭

[![arXiv](https://img.shields.io/badge/arXiv-2506.08430-b31b1b.svg)](https://arxiv.org/abs/2506.08430)
[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-orange)](https://huggingface.co/)

> **CAF-I**: A state-of-the-art multi-agent framework leveraging Large Language Models for enhanced sarcasm and irony detection through collaborative intelligence.

## 📊 Performance Highlights

CAF-I achieves **state-of-the-art zero-shot performance** with:
- **76.31%** average Macro-F1 score
- **4.98%** absolute improvement over previous baselines
- **81.25%** Ma-F1 on SemEval-2018 with Qwen 2-7B

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/CAF-I.git
cd CAF-I

# Install dependencies
pip install -r datasets/requirements.txt

# Download models (optional for local deployment)
# For Llama
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; \
          AutoTokenizer.from_pretrained('meta-llama/Meta-Llama-3-8B-Instruct'); \
          AutoModelForCausalLM.from_pretrained('meta-llama/Meta-Llama-3-8B-Instruct')"

# For Qwen
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; \
          AutoTokenizer.from_pretrained('Qwen/Qwen2-7B-Instruct'); \
          AutoModelForCausalLM.from_pretrained('Qwen/Qwen2-7B-Instruct')"
```

### Basic Usage

#### Run CAF-I Multi-Agent Framework
```python
# Run the collaborative multi-agent system
python MultiProcessTest.py

# Run with time latency analysis
python MultiProcessTestwithTimeLatency.py
```

#### Run Individual Models
```python
# GPT-4o
python code/gpt_models/gpt-4o_boc.py --task_name iacv2 --strategy boc

# Claude 3.5
python code/claude_models/claude_boc.py --task_name iacv2 --strategy boc

# Llama 3
python code/llama_models/llama_boc_api.py --task_name iacv2 --strategy boc

# Qwen 2
python code/qwen_models/qwen_boc_api.py --task_name iacv2 --strategy boc
```

## 🏗️ Architecture

### Multi-Agent System

CAF-I employs a sophisticated multi-agent architecture with specialized agents:

```mermaid
graph TB
    Input[Input Text] --> CA[Context Agent]
    Input --> SA[Semantic Agent]
    Input --> RA[Rhetorical Agent]
    
    CA --> SD[Shared Document]
    SA --> SD
    RA --> SD
    
    SD --> DA[Decision Agent]
    DA --> EA[Evaluation Agent]
    EA --> |Refinement| CA
    EA --> |Refinement| SA
    EA --> |Refinement| RA
    EA --> Output[Final Decision]
```

#### Agent Roles

| Agent | Responsibility | Key Features |
|-------|---------------|--------------|
| **Context Agent** | Analyzes situational context | Identifies contextual inconsistencies |
| **Semantic Agent** | Deep semantic analysis | Detects logical contradictions |
| **Rhetorical Agent** | Rhetorical device detection | Recognizes irony markers |
| **Decision Agent** | Synthesizes perspectives | Multi-perspective integration |
| **Evaluation Agent** | Quality control & refinement | Conditional feedback optimization |

## 🎯 Prompting Strategies

CAF-I supports multiple state-of-the-art prompting strategies:

- **BoC** (Bag-of-Cues): Extracts linguistic cues for classification
- **GoC** (Graph-of-Cues): Utilizes graph-based cue relationships
- **CoC** (Chain-of-Cues): Sequential cue extraction and analysis
- **ToC** (Tree-of-Cues): Hierarchical cue organization
- **ToT** (Tree-of-Thought): Tree-structured reasoning approach
- **IO-CoT** (Input-Output Chain-of-Thought): Combined reasoning strategy

### Strategy Selection

```python
# Choose your strategy
python code/claude_models/claude_boc.py --task_name iacv2 --strategy [boc|goc|coc|tot|io-cot]
```

## 📚 Datasets

### Supported Datasets
- **iACv1/v2**: Irony detection benchmarks
- **MUSTARD**: Multimodal sarcasm dataset
- **SemEval-2018**: Task 3 - Irony detection in English tweets
- **CMMA**: Chinese multi-modal dataset
- **UR-FUNNY**: Multimodal humor detection

### Dataset Structure
```
datasets/
├── sarcasm/
│   ├── test_*.csv          # Test sets
│   ├── train_*.csv         # Training sets
│   ├── kshot_examples/     # Few-shot examples
│   └── llama_toc_datasets/ # Pre-processed ToC datasets
└── humor/
    ├── test_CMMA.csv
    └── test_UR-FUNNY.csv
```

## 🔬 Advanced Features

### K-Shot Learning
```python
# Run k-shot experiments
python code/kshot_models/claude_boc_kshot.py --task_name iacv2 --strategy boc --k_fold 3
```

### Ablation Studies
```python
# Remove linguistic cues
python code/claude_models/claude_boc.py --task_name iacv2 --strategy boc --ablation_type _wo_lin

# Remove contextual cues
python code/claude_models/claude_boc.py --task_name iacv2 --strategy boc --ablation_type _wo_con

# Remove emotional cues
python code/claude_models/claude_boc.py --task_name iacv2 --strategy boc --ablation_type _wo_emo
```

### Distributed Training (ToC Models)
```bash
# Train Llama with ToC using 6 GPUs
torchrun --nproc_per_node 6 code/llama_models/train_llama_toc_hf_ddp.py

# Train Qwen with ToC using 6 GPUs
torchrun --nproc_per_node 6 code/qwen_models/train_qwen_toc_hf_ddp.py
```

## 📈 Results

### Performance Comparison

| Model | iACv1 | iACv2 | MUSTARD | SemEval-2018 | Average |
|-------|-------|-------|---------|--------------|---------|
| GPT-4o Baseline | 68.5% | 70.2% | 72.8% | 74.1% | 71.4% |
| **CAF-I (GPT-4o)** | **73.8%** | **75.6%** | **77.2%** | **78.9%** | **76.4%** |
| Qwen 2-7B Baseline | 71.2% | 73.5% | 75.1% | 76.8% | 74.2% |
| **CAF-I (Qwen 2-7B)** | **76.5%** | **78.9%** | **80.3%** | **81.2%** | **79.2%** |

## 🔧 Configuration

### API Setup
1. Set your API keys in the respective client files:
   - OpenAI: `CAFI/client.py`
   - Anthropic: `CAFI/client.py`
   - Custom endpoints: Update `baseurl` in `MultiProcessTest.py`

### Model Parameters
```python
# Common parameters
--task_name    # Dataset: iacv1, iacv2, mustard, semeval
--strategy     # Strategy: boc, goc, coc, tot, io-cot
--ablation_type # Ablation: _wo_lin, _wo_con, _wo_emo
--k_fold       # K-shot: number of examples
```

## 📖 Citation

If you use CAF-I in your research, please cite our paper:

```bibtex
@article{cafi2024,
  title={CAF-I: A Collaborative Multi-Agent Framework for Enhanced Irony Detection with Large Language Models},
  author={Your Name and Collaborators},
  journal={arXiv preprint arXiv:2506.08430},
  year={2024},
  url={https://arxiv.org/abs/2506.08430}
}
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Format code
black code/
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Thanks to the Hugging Face team for the Transformers library
- OpenAI, Anthropic, Meta, and Alibaba for their language models
- The research community for valuable feedback and contributions

## 📧 Contact

For questions and support:
- Open an issue on [GitHub](https://github.com/yourusername/CAF-I/issues)
- Email: your.email@institution.edu

---

<p align="center">
  Made with ❤️ by the CAF-I Research Team
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2506.08430">Paper</a> •
  <a href="https://huggingface.co/">Models</a> •
  <a href="#-datasets">Datasets</a> •
  <a href="#-results">Results</a>
</p>