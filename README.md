# Accelerating A*-Based Algorithms for Decoding Quantum Low-Density Parity-Check Codes

## Overview
Google Quantum AI's Tesseract decoder is based on the A* algorithm and is therefore inherently sequential in its search process. As a result, there are limited opportunities to exploit the parallel processing capabilities of modern hardware. Therefore, to reduce this bottleneck, we run first run a Belied Propogation (BP) decoder with additional post-processing and then use the A* decoder to correct the residual syndrome. In this way, we leverage the highly parallisable nature of the BP decoder and retain the accuracy of the A* decoder. 

This work is based on the paper "Accelerating A*-Based Algorithms for Decoding Quantum Low-Density Parity-Check Codes" and provides the implementation and experimental framework necessary to reproduce the results and evaluate the computational improvements of the proposed approach.


## Methodology

### BP-Assisted A* Decoding
One approach to decoding QLDPC codes is to employ
message-passing decoding based on BP
algorithms, similar to those used for classical LDPC codes.
BP offers a very fast solution for decoding; however, due to
the presence cycles in the QLDPC Tanner graph, messages
become correlated and may fail to converge. 

In this implementation, when BP converges, it's correction is accepted directly. However, when BP fails to converge, we assess the reliability of its posterior probability estimates. Unreliable estimates are replaced with a predefined fallback probability, while reliable estimates are retained to reflect the confidence of the BP decoder. This information is then passed to the A* decoder, guiding its search towards the most likely errors required to correct the residual syndrome.

### Reliability Gating

For BP to be an effective preprocessing stage, the soft information it provides must be reliable. Tesseract depends on this information to guide its search and can be misled by inaccurate estimates.

When BP fails to converge, some qubits may exhibit oscillatory behaviour in their estimated error probabilities. A qubit may appear to have a highly confident estimate at the final iteration while still displaying significant oscillations throughout the decoding process.

To address this issue, we introduce a reliability-based gating mechanism that considers both the confidence of the BP hard decision and the temporal stability of the estimated error probability across the final 20% of BP iterations.

A threshold, $\tau$, is used alongside additional reliability checks to classify each estimate as reliable or unreliable. For qubits deemed unreliable, a fixed fallback probability, $p_{\mathrm{gated}}$, is assigned. For qubits deemed reliable, the original flip probability, $p_{\mathrm{flip}}$, is passed to Tesseract.

This allows Tesseract to benefit from reliable BP soft information while filtering out potentially misleading estimates.



## Repository Structure

## Repository Structure

```text
bp-tesseract-decoder/
├── decoders/
│   ├── __init__.py
│   ├── tanner_graph.py       # Tanner graph construction and syndrome computation
│   ├── astar.py              # A* search, heuristic function and pruning
│   ├── bp.py                 # Belief propagation decoder
│   ├── hybrid.py             # BP-assisted A* decoder with reliability gating
│   └── results.py            # Decoder result structures
│
├── experiments/
│   ├── benchmark.py          # Decoder performance and complexity evaluation
│   ├── sweep.py              # Reliability-gating parameter optimisation
│   └── plot_results.py       # Visualisation of experimental results
│
├── codes/                    # Parity-check and logical operator matrices
│
├── third_party/
│   └── ldpc/                 # Modifications to the original LDPC library
│
├── scripts/
│   └── install_ldpc.sh       # Installation of the modified LDPC library
│
├── pyproject.toml            # Project configuration and dependencies
├── CITATION.cff               # Citation information
├── LICENSE                    # Project licence
└── README.md
```


## Installation

### 1. Clone the repository

```bash
git clone https://github.com/lamiayous/bp-tesseract-decoder.git
cd bp-tesseract-decoder
```

### 2. Create a Python environment

The implementation has been tested using Python 3.12. It is recommended to create a separate environment to avoid dependency conflicts.

```bash
conda create -n bp-tesseract python=3.12 -y
conda activate bp-tesseract
```

### 3. Install the modified LDPC library

This implementation uses a modified version of the LDPC decoding library developed by Joschka Roffe. The library has been extended to retain the history of BP log-likelihood ratios across iterations, which is required for the reliability-gating mechanism.

The modifications are provided as a patch in `third_party/ldpc/`. The following installation script clones the corresponding version of the original library, applies the patch and installs the modified library locally.

```bash
bash scripts/install_ldpc.sh
```

### 4. Install the project

Install the decoding framework and its remaining dependencies:

```bash
pip install -e .
```

### 5. Verify the installation

```bash
python -c "from decoders import TannerGraph, AStarDecoder, BeliefPropagationDecoder, HybridDecoder; print('Installation successful')"
```

## Acknowledgements
This work builds upon the following projects:

- [LDPC](https://github.com/quantumgizmos/ldpc) — The LDPC decoding library developed by Joschka Roffe and contributors. The BP decoder used in this repository is based on a modified version of this library, extended to retain the history of posterior log-likelihood ratios across decoding iterations.

- [Tesseract](https://arxiv.org/abs/2503.10988) — The search-based quantum error correction decoder developed by Google Quantum AI, which forms the basis of the A* implementation used in this work.

- [Munich Quantum Toolkit (MQT)](https://github.com/cda-tum) — The source of the bicycle bivariate quantum LDPC code matrices provided in this repository.
## Citation

## Citation

If you use this repository in your research, please cite the following paper:

L. Yous, F. Garcia-Herrero, and M. F. Flanagan, "Accelerating A*-Based Algorithms for Decoding Quantum Low-Density Parity-Check Codes," 2026 IEEE International Symposium on Personal, Indoor and Mobile Radio Communications (PIMRC), Singapore, 2026.

[arXiv:2609.10056](https://arxiv.org/abs/2609.10056)

```bibtex
@inproceedings{yous2026accelerating,
  title     = {Accelerating A*-Based Algorithms for Decoding Quantum Low-Density Parity-Check Codes},
  author    = {Yous, Lamia and Garcia-Herrero, Francisco and Flanagan, Mark F.},
  booktitle = {2026 IEEE International Symposium on Personal, Indoor and Mobile Radio Communications (PIMRC)},
  year      = {2026},
  address   = {Singapore},
  eprint    = {2609.10056},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}
```

## License
The original implementation in this repository is released under the [MIT License](LICENSE).

The third-party components retain their respective licences:

- The modified LDPC decoding library is distributed under its original MIT License. The modifications and accompanying licence are provided in `third_party/ldpc/`.
- The quantum LDPC code matrices obtained from the Munich Quantum Toolkit (MQT) retain their original MIT License, provided in `codes/`.
