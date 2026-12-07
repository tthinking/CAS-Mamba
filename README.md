# CAS-Mamba: A Fully Content-Aware Image Fusion Network via Semantic Sorting and Balanced Optimization (Information Fusion 2027).

This is the official implementation of the CAS-Mamba model proposed in the paper ([CAS-Mamba: A Fully Content-Aware Image Fusion Network via Semantic Sorting and Balanced Optimization](https://www.sciencedirect.com/science/article/pii/S1566253526008456)) with Pytorch.


## Requirements

- Python 3.8
- PyTorch 2.0.1, torchvision 0.15.2
- mamba-ssm 1.0.1
- timm 0.9.16, einops 0.7.0
- NumPy, OpenCV, Pillow, tqdm

See `requirements-tested.txt` for dependency versions.

## Training

```bash
python train.py --config main
```

## Testing

```bash
python test.py --checkpoint ./checkpoints/model.pth
```

The <strong>Trained Model</strong> is [here](https://drive.google.com/file/d/1unpS-IwDOmfthNWA_Gjh3xQlVowRbhn7/view?usp=sharing).


## Cite the paper

If this work is helpful to you, please cite it as:

```bibtex
@ARTICLE{Su_2027_CASMamba,
  author={Su, Hui and Tang, Cui and Tang, Wei and He, Fazhi and Liu, Yu and Zhao, Shengjie},
  journal={Information Fusion},
  title={{CAS-Mamba}: A fully content-aware image fusion network via semantic sorting and balanced optimization},
  year={2027},
  volume={140},
  pages={104969},
  doi={10.1016/j.inffus.2026.104969}
}
```
