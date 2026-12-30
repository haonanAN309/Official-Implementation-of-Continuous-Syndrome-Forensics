# Continuous Syndrome Forensics for Proactive Image Manipulation Localization and Reconstruction

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-blue.svg)](https://arxiv.org/abs/2612.33163)
[![arXiv](https://img.shields.io/badge/arXiv-2612.33163-b31b1b.svg)](https://arxiv.org/abs/2612.33163)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E)](https://huggingface.co/NathanAN123/Continuous_Syndrome_Forensics/tree/main)
[![License Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Official PyTorch implementation of the **ICLR 2027** paper:

> **Continuous Syndrome Forensics for Proactive Image Manipulation Localization and Reconstruction**  
> Haonan An¹, Yihang Tao¹, Yebin Zheng², Zihan Fang¹, Guang Hua², Hangcheng Cao¹, Guowen Xu³, Yuguang Fang¹  
> ¹City University of Hong Kong · ²Singapore Institute of Technology · ³University of Electronic Science and Technology of China  
> *Published as a conference paper at ICLR 2027*  
> **arXiv**: [[2612.33163] Continuous Syndrome Forensics for Proactive Image Manipulation Localization and Reconstruction](https://arxiv.org/abs/2612.33163)

---

## Overview

**SyndromeMark** protects an image before distribution, verifies a registered watermark, localizes edits, and reconstructs the affected regions. The CNN model uses the U-Net architecture described in the paper. The ViT-B extension uses a DINOv2 backbone for localization and two Transformers for reconstruction.

The encoder embeds a registered 128-bit message $m$ in a host image $`I_{\mathrm{ori}}`$. Training encourages the protected image $`I_{\mathrm{wm}}`$ to satisfy the following ideal constraint.

```math
H I_{\mathrm{wm}} = G(m)
```

The projection $`H \in \mathbb{R}^{d \times n}`$ has orthonormal rows, so $`H H^\top = I_d`$ with $`d < n`$. The operator applies the same projection to each non-overlapping $2 \times 2$ RGB block, mapping $`n_b = 12`$ scalar values to $`d_b = 8`$ syndrome components. The generator $G$ is frozen during training.

### Ownership verification

In the verification protocol (Figure 1), the decoder extracts $\hat{m}$ from the received image $`I_{\mathrm{atk}}`$. Verification succeeds when the bit error rate against the registered message satisfies $`\mathrm{BER}(\hat{m},m) < 0.15`$. After verification, the system retrieves the exact message $m$ from a trusted registry to compute $G(m)$.

The demo and evaluation scripts keep $m$ in memory to simulate a registry. They measure all three tasks on the same received image. To evaluate each task independently, they use the registered message for localization and reconstruction on **every** example, including failed verifications. The scripts do not implement a registry service or enforce access control.

### Manipulation localization

For $`I_{\mathrm{atk}} = I_{\mathrm{wm}} + e_{\mathrm{tamper}} + e_{\mathrm{noise}}`$, the syndrome residual is $`s = H I_{\mathrm{atk}} - G(m)`$. Its spatial back-projection is

```math
f_{\mathrm{syn}} = H^\top \bigl(H I_{\mathrm{atk}} - G(m)\bigr).
```

The localization network `LNet` combines the RGB image with the magnitude and squared magnitude of the back-projection. The evaluator applies a single sigmoid to the logits and thresholds the probabilities at $0.50$ to predict the mask $\hat{M}$.

### Semantic reconstruction

The reconstruction network `RNet` synthesizes content inside the predicted mask and preserves every input pixel outside it. In Eq. 7, $\odot$ denotes elementwise multiplication and $\oplus$ denotes channel concatenation.

```math
\begin{aligned}
I_{\mathrm{masked}} &= I_{\mathrm{atk}} \odot (1-\hat{M}), \\
I_{\mathrm{rec}} &= I_{\mathrm{masked}}
  + \mathrm{RNet}(I_{\mathrm{masked}} \oplus \hat{M}) \odot \hat{M}.
\end{aligned}
```

---

## Released Model Families: CNN & ViT-B

| Component | CNN (`--model cnn`) | ViT-B (`--model vitb`) |
|---|---|---|
| Embedding and decoding (`Enc`, `MLP`, `Dec`) | U-Net encoder, message projector and CNN decoder | Shared with CNN |
| Projection and target (`H`, `G`) | Semi-orthogonal projection and frozen generator | Shared with CNN |
| Localization (`LNet`) | U-Net with five downsampling stages | DINOv2 ViT-B/14 RGB features fused with convolutional syndrome features |
| Reconstruction (`RNet1`, `RNet2`) | Two U-Nets for coarse synthesis and residual refinement | Two channel-attention Transformers (`ReconstructionTransformer`) |

Both families accept $256 \times 256$ RGB images with values in $[0,1]$. The nine input channels to `LNet` are the concatenation of $`I_{\mathrm{atk}}`$, $`\lvert f_{\mathrm{syn}}\rvert`$, and $`\lvert f_{\mathrm{syn}}\rvert^2`$.

---

## Scope and limitations

### Localization and reconstruction

**Localization.** The syndrome provides a spatial prior for detecting edits. Small embedding errors can also introduce high-frequency image texture into the residual (Section 4.2, Figure 2b). `LNet` uses the RGB context to help distinguish that texture from tampering.

**Reconstruction.** Given exact constraints and known unmodified values, Theorem 3 establishes that unique reconstruction of $k$ modified scalar values in a block requires $`\mathrm{rank}(H_M) = k`$. When $`k > d_b`$, multiple solutions satisfy the same constraints. The visual quality of the reconstructed region then depends on the context and the image priors learned by `RNet`.

> [!IMPORTANT]
> Reconstructed regions are plausible estimates. They may differ from the original content even when localization is accurate. Exact pixel reconstruction is not guaranteed.

### Syndrome consistency

Equation 8 combines a visual objective with a penalty for violating the syndrome constraint.

```math
\begin{aligned}
\mathcal{L}_{\mathrm{rec}}
&= \lambda_{\mathrm{vis}} \mathcal{L}_{\mathrm{vis}}(I_{\mathrm{rec}}, I_{\mathrm{wm}}) \\
&\quad + \lambda_{\mathrm{syn}} \lVert H I_{\mathrm{rec}} - G(m) \rVert_2^2 .
\end{aligned}
```

The visual objective combines pixel MSE and LPIPS. The implementation averages the squared syndrome error over its elements. In the controlled comparison in Table 3, the inputs and predicted masks were held fixed. Adding the syndrome loss reduced the output constraint error while changing visual PSNR by at most $`0.15\,\mathrm{dB}`$.

| Training objective | PASCAL VOC $`\mathrm{MSE}_{\mathrm{syn}} \downarrow`$ | Stable Diffusion $`\mathrm{MSE}_{\mathrm{syn}} \downarrow`$ |
|---|---:|---:|
| Visual loss only ($`\lambda_{\mathrm{syn}} = 0`$) | $`7.152 \times 10^{-4}`$ | $`8.579 \times 10^{-4}`$ |
| With syndrome loss ($`\lambda_{\mathrm{syn}} = 10000`$) | $`4.862 \times 10^{-4}`$ | $`6.875 \times 10^{-4}`$ |
| **Constraint error reduction** | $`32.01\%`$ | $`19.85\%`$ |

### Other limitations

- Full-image regeneration can disrupt the embedded invariant and undermine verification.
- Increasing $`\lambda_{\mathrm{syn}}`$ during embedding can increase spatial syndrome SNR at the cost of protected-image PSNR (Tables 4 and 10).

---

## Repository Structure

```text
.
├── evaluation/                       # CNN & ViT-B inference and basic evaluation
│   ├── syndromemark.py               # Single-image protection, tamper simulation & forensic demo
│   ├── evaluate.py                   # Quantitative evaluation across manipulations & distortions
│   ├── embedding.py                  # Phase 1 modules (Enc, Dec, MLP, G, semi-orthogonal H)
│   ├── forensics.py                  # Phase 2 & 3 modules (LNet, DinoSyndromeLocalizer, ReconstructionTransformer)
│   ├── cases.py                      # Dataset loader & standard post-processing distortions
│   └── tamper_ops.py                 # Local manipulation operators (splicing, copy-move, removal)
├── training/                         # Three-phase training pipeline for CNN & ViT-B families
│   ├── phase1.py                     # Phase 1: Joint Enc, MLP, Dec, and semi-orthogonal H training
│   ├── phase2.py                     # Phase 2: Syndrome-driven localization training (--model {cnn,vitb})
│   ├── phase3.py                     # Phase 3: Syndrome-guided reconstruction training (--model {cnn,vitb})
│   ├── protocol.py                   # Shared manipulation & post-processing distortion protocol
│   └── models/
│       ├── HidingUNet.py             # U-Net generator backbone
│       └── transformer.py            # DINOv2 ViT-B/14 localizer & ReconstructionTransformer
└── requirements.txt
```

---

## Environment Setup

- **Python**: 3.11 or later for `hashlib.file_digest`. The reference environment uses Python 3.12, PyTorch 2.8.0 and CUDA 12.8.
- **Hardware**: We recommend a CUDA GPU for training and batch evaluation. The single-image demo runs on CPU or CUDA.

```bash
git clone https://github.com/haonanAN309/Official-Implementation-of-SyndromeMark.git
cd Official-Implementation-of-SyndromeMark
python -m pip install -r requirements.txt
```

> **Offline & Cache Note**: Inference loads complete model state dicts (`weights_only=True`) and requires no DINOv2 download at test time. Perceptual evaluation with `lpips` (`net="vgg"`) uses `torchvision` VGG16 weights (`vgg16-397923af.pth`), which PyTorch caches locally on first use.

---

## Pretrained models

Download the [SyndromeMark checkpoints on Hugging Face](https://huggingface.co/NathanAN123/Continuous_Syndrome_Forensics/tree/main). Each folder contains all eight inference checkpoints and a `weights.json` inventory with file sizes and SHA-256 digests.

| Model | Download | Local weights directory |
|---|---|---|
| CNN | [CNN checkpoints](https://huggingface.co/NathanAN123/Continuous_Syndrome_Forensics/tree/main/CNN) | `weights/CNN` |
| ViT-B/14 | [ViT-B checkpoints](https://huggingface.co/NathanAN123/Continuous_Syndrome_Forensics/tree/main/ViT-B) | `weights/ViT-B` |

Run either download command from the repository root with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).

```bash
hf download NathanAN123/Continuous_Syndrome_Forensics --include "CNN/*" --local-dir weights
hf download NathanAN123/Continuous_Syndrome_Forensics --include "ViT-B/*" --local-dir weights
```

Keep `best_Enc.pth`, `best_Dec.pth`, `best_MLP.pth`, `best_H.pth`, `best_G.pth`, `best_LNet.pth`, `best_RNet1.pth`, and `best_RNet2.pth` together within each family. Pass `--inventory` to verify the files before loading them.

> [!WARNING]
> The published `best_H.pth` and `best_G.pth` are public research parameters. Use separate private parameters in any deployment that depends on their secrecy.

---

## Inference and basic testing

### Single-Image Demo (CNN or ViT-B)

The demo resizes an image to $256 \times 256$, embeds a 128-bit message, and simulates a copy-move edit. It saves `protected.png`, `simulated.png`, `ground_truth.png`, `probability.png`, `mask.png` and `reconstruction.png`. The `demo.json` file includes `ber`, `verified` and localization F1.

```bash
# CNN family
python evaluation/syndromemark.py \
  --model cnn \
  --weights weights/CNN \
  --inventory weights/CNN/weights.json \
  --image /path/to/example.jpg \
  --output ./demo_cnn \
  --device cpu

# ViT-B family
python evaluation/syndromemark.py \
  --model vitb \
  --weights weights/ViT-B \
  --inventory weights/ViT-B/weights.json \
  --image /path/to/example.jpg \
  --output ./demo_vitb \
  --device cpu
```

### Basic Dataset Evaluation

For natural images, provide a folder containing at least two distinct images. The evaluator tests clean images, splicing, and copy-move under five conditions (`Identity`, `GaussianBlur`, `GaussianNoise`, `JPEG`, and `PatchRemove`). Use a fresh output directory for each run.

```bash
python evaluation/evaluate.py \
  --model cnn \
  --weights weights/CNN \
  --inventory weights/CNN/weights.json \
  --images /path/to/test_images \
  --kind natural \
  --output ./eval_cnn \
  --device cuda
```

For ViT-B, use `--model vitb --weights weights/ViT-B --inventory weights/ViT-B/weights.json`. For facial edits, use `--kind deepfake` with four- or five-panel composites.

The evaluator saves `per_image.csv` and `summary.json`. Each summary group corresponds to one manipulation and one distortion condition. BER and SRE are stored as fractions. Multiply by 100 to express them as percentages.

| Task | Metrics | Interpretation |
|---|---|---|
| Ownership verification | `ownership_ber`, `ownership_sre` | Table 8 reports mean bit error rate (BER). Table 4 reports the success rate of extraction (SRE), the fraction of images with $`\mathrm{BER} < 0.15`$. |
| Localization | F1, ROC AUC, AP | Pixel-level comparison against the edit mask. Clean images also have an image-level false-positive indicator. |
| Reconstruction | PSNR, LPIPS, $`\mathrm{MSE}_{\mathrm{syn}}`$ | PSNR and LPIPS use the whole protected RGB image as reference. Syndrome MSE measures constraint consistency before and after reconstruction. |

---

## Training

Training uses $256 \times 256$ RGB synthetic images (`train/` and `val/` subdirectories, e.g., 5,000 Stable Diffusion training images and 100 validation images) so learned invariants remain domain-agnostic prior to zero-shot evaluation on natural datasets.

### Phase 1: Proactive Watermark & Semi-Orthogonal Invariant (Shared Backbone)

```bash
cd training

python phase1.py \
  --datasets /path/to/sd_dataset \
  --checkpoint_dir ./output_phase1 \
  --batchSize 16 \
  --niter 100 \
  --lr 0.0002 \
  --lambda_fidelity 100.0 \
  --lambda_perceptual 0.1 \
  --lambda_wm 1.0 \
  --lambda_syn 10000.0 \
  --loss_schedule curriculum
```

### Phase 2: Syndrome-Driven Manipulation Localization (`LNet`)

```bash
# CNN family (U-Net LNet)
python phase2.py \
  --model cnn \
  --datasets /path/to/sd_dataset \
  --phase1_dir ./output_phase1 \
  --checkpoint_dir ./output_phase2_cnn \
  --batchSize 16 \
  --niter 100 \
  --lr 0.0002

# ViT-B family (DINOv2 ViT-B/14 + convolutional syndrome branch)
python phase2.py \
  --model vitb \
  --dinov2_pretrained /path/to/dinov2_vitb14_pretrain.pth \
  --datasets /path/to/sd_dataset \
  --phase1_dir ./output_phase1 \
  --checkpoint_dir ./output_phase2_vitb \
  --batchSize 16 \
  --niter 100 \
  --lr 0.0001 \
  --backbone_lr 0.00001
```

### Phase 3: Syndrome-Guided Semantic Reconstruction (`RNet`)

```bash
# CNN family (Two-stage U-Net RNet)
python phase3.py \
  --model cnn \
  --datasets /path/to/sd_dataset \
  --phase1_dir ./output_phase1 \
  --LNet ./output_phase2_cnn/best_LNet.pth \
  --checkpoint_dir ./output_phase3_cnn \
  --batchSize 16 \
  --niter 100 \
  --lambda_vis 100.0 \
  --lpips_weight 0.5 \
  --lambda_syn 10000.0

# ViT-B family (Two-stage ReconstructionTransformer RNet)
python phase3.py \
  --model vitb \
  --datasets /path/to/sd_dataset \
  --phase1_dir ./output_phase1 \
  --LNet ./output_phase2_vitb/best_LNet.pth \
  --checkpoint_dir ./output_phase3_vitb \
  --batchSize 16 \
  --niter 100 \
  --lr 0.0001 \
  --lambda_vis 100.0 \
  --lpips_weight 0.5 \
  --lambda_syn 10000.0
```

---

## Citation

If you find this work or codebase useful in your research, please cite our ICLR 2027 paper:

```bibtex
@inproceedings{an2027continuous,
  title     = {Continuous Syndrome Forensics for Proactive Image Manipulation Localization and Reconstruction},
  author    = {An, Haonan and Tao, Yihang and Zheng, Yebin and Fang, Zihan and Hua, Guang and Cao, Hangcheng and Xu, Guowen and Fang, Yuguang},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

---

## License and responsible use

The source code in this repository is licensed under the [Apache License 2.0](LICENSE). Third-party dependencies, model weights and datasets may have separate terms.

SyndromeMark was developed for research on proactive image integrity verification. Localization predictions can be wrong. Reconstructed regions contain synthesized content and must not be presented as authentic forensic evidence.
