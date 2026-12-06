# MoCo from scratch
<div style="display: flex; gap: 5px;">
<a href="https://arxiv.org/pdf/1911.05722">
<img src="https://img.shields.io/badge/Arxiv-Paper-green" alt="Arxiv Paper" />
</a>
</div>


###
Implementing ["Momentum Contrast for Unsupervised Visual Representation Learning"](https://arxiv.org/pdf/1911.05722) from scratch.

### Clone and install dependencies
``` 
git clone https://github.com/alessiopiroli/moco_from_scratch
pip install -r requirements.txt 
```

### Train
``` 
python train.py moco/config/moco_config.yaml
```

### Evaluate
```
python evaluate.py moco/config/moco_config.yaml  
```

### Qualitative results
> Cosine similarity between the embeddings of two augmented views of images.
<p align="center">
  <img src="artifacts/moco.webp" alt="Cosine similarity matrix between embeddings of two augmented views of Caltech-256 validation images, with high values on the diagonal.">
</p>

Unlike the original paper, which uses a ResNet-50 encoder, this implementation uses a [ViT](https://arxiv.org/abs/2010.11929), the backbone later studied in [MoCo v3](https://arxiv.org/abs/2104.02057).

The animation above was made with [Manim](https://www.manim.community/).