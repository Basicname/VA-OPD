# Training environment

The recovered snapshot uses Linux, Python 3.12, PyTorch 2.10.0, transformers 5.5.0, vLLM 0.18.0 and Ray 2.53.0. `requirements-py312.txt` preserves that environment's pins; it is not a minimal or cross-platform lockfile. The root `requirements.txt` delegates to this snapshot.

```bash
conda create -n vaopd python=3.12
conda activate vaopd
python -m pip install --upgrade pip
python -m pip install -r environment/requirements-py312.txt
python -m pip install -e . --no-deps
python -m pip install flash-attn --no-build-isolation
python -m pip install causal-conv1d==1.6.1 --no-build-isolation
```

Choose CUDA builds matching your driver and GPU. Hardware-specific patches from other projects are not applied here. A clean installation and full training were not rerun during packaging. [Validation scope](../docs/REPRODUCIBILITY.md)
