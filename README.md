<div align="center">

# Generative AI Lectures

**A self-study course on generative models, from first principles to working systems**

*Twelve lectures covering every major family of generative model:<br>how each one learns a distribution, how to train it, and where it is useful in vision and beyond.*

![Lectures](https://img.shields.io/badge/Lectures-12-1f6feb?style=for-the-badge)
![Slides](https://img.shields.io/badge/Slides-1%2C000%2B-8250df?style=for-the-badge)
![Pace](https://img.shields.io/badge/Pace-Self--study-0a7f5a?style=for-the-badge)
![Level](https://img.shields.io/badge/Level-Graduate-f9ab00?style=for-the-badge)

**By Vijay Raghavan, PhD**

</div>

---

## 📌 Contents

- [What you'll learn](#-what-youll-learn)
- [Getting started](#-getting-started)
- [The generative model family](#-the-generative-model-family)
- [Lectures](#-lectures)
- [Lectures in depth](#-lectures-in-depth)
- [Beyond vision](#-beyond-vision)
- [Ethics & responsible AI](#-ethics--responsible-ai)
- [Textbooks & references](#-textbooks--references)
- [License](#-license)

---

## 🎯 What you'll learn

By the end of these lectures you will be able to:

1. **Explain how generative models differ from discriminative ones**, and why learning a data distribution is hard.
2. **Work with latent spaces**: encode data into them, decode from them, and manipulate them.
3. **Build and train each major family**: VAEs, autoregressive models and Transformers, diffusion models, GANs, normalizing flows and energy-based models.
4. **Explain how vision and language are joined** in multimodal models: Vision Transformers, CLIP, and vision-language models such as BLIP-2 and Flamingo.
5. **Choose the right model for a problem**, knowing what each family gives you and how it fails.
6. **Apply these models outside images**, to music, speech, reinforcement learning and financial risk.

---

## 🚀 Getting started

### What you should already know

The lectures assume you're comfortable with:

- **Python**, and reading **PyTorch or TensorFlow/Keras** code
- **Linear algebra**: vectors, matrix multiplication, determinants
- **Probability**: distributions, conditional probability, expectation, likelihood
- **Calculus**: gradients and the chain rule
- **Machine learning basics**: training loops, loss functions, gradient descent

Lecture 1 reviews the probability you need, and Lecture 2 reviews convolutional networks.

### How to study

Work through the lectures in order. Each one builds on the ones before it, and Lecture 1 gives the map that the rest follow. For each lecture:

1. **Read the slides.** Open the deck from the [lecture table](#-lectures).
2. **Read the matching textbook chapter.** The table lists the chapter in Foster's *Generative Deep Learning*. The slides are a summary, and the book fills in the reasoning and the code.
3. **Run the code.** The textbook's [official notebooks](https://github.com/davidADSP/Generative_Deep_Learning_2nd_Edition) cover the models in most lectures: VAEs, GANs, autoregressive models, flows, energy-based models, diffusion, Transformers and music. They run in Google Colab with no local setup; switch the runtime to GPU, because training a VAE, GAN or diffusion model on a CPU is very slow. Four parts have no notebook there, and for those the papers and their public code are the hands-on route:
   - the vision-language models of Lecture 6
   - CycleGAN and StyleGAN in Lecture 8
   - the efficient-attention and small-language-model half of Lecture 10
   - the world model of Lecture 12
4. **Read one paper.** Pick one from the key papers listed by lecture under [Textbooks & references](#-textbooks--references). Lectures 2, 3, 4 and 8 also end with a research spotlight. Reading the original paper is the best check on whether the lecture has sunk in.

### What's in this repository

```text
.
├── README.md          ← you are here
├── LICENSE.md         ← terms of use
├── case-studies/      ← applied write-ups beyond vision
│   └── fintech-risk.md
├── notebooks/         ← runnable experiments for the case studies
│   ├── fraud-novelty-flow.ipynb
│   ├── member-context.ipynb
│   └── new-fraud-and-compatibility.ipynb
└── slides/            ← one deck per lecture
    ├── 01-introduction.pdf
    ├── 02-deep-learning.pdf
    ├── 03-autoencoders.pdf
    ├── 04-transformers.pdf
    ├── 05-autoregressive-models.pdf
    ├── 06-multimodal-llms.pdf
    ├── 07-diffusion-models.pdf
    ├── 08-gans.pdf
    ├── 09-normalizing-flows.pdf
    ├── 10-energy-models.pdf
    ├── 11-music-generation.pdf
    └── 12-world-models.pdf
```

---

## 🧬 The generative model family

Every generative model has to deal with the same obstacle: the true probability of the data is too complex to compute directly. The families differ in how they get around it, and each lecture covers one branch of this tree:

```mermaid
graph TD
    GM["Generative Models"] --> EX["Explicit density"]
    GM --> IM["Implicit density"]
    EX --> TR["Tractable"]
    EX --> AP["Approximate"]
    TR --> AR["Autoregressive<br/><i>Transformers · PixelCNN</i>"]
    TR --> NF["Normalizing Flows<br/><i>RealNVP · Glow</i>"]
    AP --> VAE["VAEs"]
    AP --> EBM["Energy-Based Models"]
    AP --> DM["Diffusion Models"]
    IM --> GAN["GANs<br/><i>WGAN · CycleGAN · StyleGAN</i>"]
    AR -.-> MM["Multimodal models<br/><i>DALL·E 2 · BLIP-2 · Flamingo</i>"]
    DM -.-> MM
    CL["Contrastive learning<br/><i>SimCLR · CLIP</i>"] -.-> MM

    classDef root fill:#1f6feb,color:#fff,stroke:#1f6feb
    classDef branch fill:#eef4ff,stroke:#1f6feb,color:#0b2a5b
    classDef leaf fill:#fff8e6,stroke:#f9ab00,color:#4a3300
    class GM root
    class EX,IM,TR,AP branch
    classDef combo fill:#f3ecff,stroke:#8250df,color:#3b1d73
    class AR,NF,VAE,EBM,DM,GAN leaf
    class MM,CL combo
```

- **Tractable models** restrict the architecture so the density can be computed exactly.
- **Approximate models** optimize a bound on the density, or an approximation of it.
- **Implicit models** skip the density and learn to produce samples directly.

Three lectures sit across the tree and combine its branches. **Multimodal models** (Lecture 6, the dashed arrows above) join a vision encoder to a language model, using autoregressive language models, diffusion decoders and contrastive training. Contrastive learning (SimCLR in Lecture 2, CLIP in Lecture 6) learns a shared embedding space and no density, so it is drawn outside the tree. **Music generation** (Lecture 11) uses Transformers and GANs. **World models** (Lecture 12) use a VAE and an RNN as a simulator for reinforcement learning.

---

## 🗓️ Lectures

| # | Lecture | What it covers | Textbook | Slides |
|:-:|:--|:--|:--|:-:|
| 1 | **Introduction to Generative AI** | Generative vs. discriminative models, latent spaces, likelihood, the model family | Ch. 1 | [PDF](slides/01-introduction.pdf) |
| 2 | **Deep Learning: Vision ↔ NLP** | CNNs, foundational vision models, transfer learning, contrastive learning | Ch. 2 | [PDF](slides/02-deep-learning.pdf) |
| 3 | **Autoencoders & VAEs** | Latent-variable models, the ELBO, VAEs, exploring latent space | Ch. 3 | [PDF](slides/03-autoencoders.pdf) |
| 4 | **Transformers** | Attention, BERT, GPT, T5, how transformers store and edit facts | Ch. 9 | [PDF](slides/04-transformers.pdf) |
| 5 | **Autoregressive Models** | Attention step by step, RNNs, LSTMs, PixelCNN | Ch. 5, 9 | [PDF](slides/05-autoregressive-models.pdf) |
| 6 | **Multimodal Large Language Models** | Vision Transformers, CLIP, DALL·E 2, BLIP-2, Flamingo, ScreenAI | Ch. 13 | [PDF](slides/06-multimodal-llms.pdf) |
| 7 | **Diffusion Models** | DDPM, U-Net, guidance, DDIM, video generation | Ch. 8 | [PDF](slides/07-diffusion-models.pdf) |
| 8 | **Generative Adversarial Networks** | GAN training, WGAN-GP, conditional GANs, CycleGAN, StyleGAN | Ch. 4, 10 | [PDF](slides/08-gans.pdf) |
| 9 | **Normalizing Flows** | Change of variables, coupling layers, RealNVP, Glow | Ch. 6 | [PDF](slides/09-normalizing-flows.pdf) |
| 10 | **Energy-Based Models & Efficient Transformers** | Langevin dynamics, contrastive divergence, efficient attention, small language models | Ch. 7 | [PDF](slides/10-energy-models.pdf) |
| 11 | **Music Generation** | A music Transformer, polyphonic tokenization, MuseGAN | Ch. 11 | [PDF](slides/11-music-generation.pdf) |
| 12 | **World Models** | Reinforcement learning, VAE + MDN-RNN + controller, training in a learned simulator | Ch. 12 | [PDF](slides/12-world-models.pdf) |

Chapter numbers refer to Foster, *Generative Deep Learning*, 2nd edition. Lecture 6 also draws on Alammar & Grootendorst, *Hands-On Large Language Models*.

> [!TIP]
> Lectures 1–3 are the foundation for everything else. Lectures 4–10 each cover one model family or a combination and can be reordered if you're after a particular one, with three exceptions: Lecture 5 assumes Lecture 4, Lecture 6 assumes Lectures 2 and 4, and the efficient-attention half of Lecture 10 assumes Lecture 4. Lectures 11 and 12 draw on most of what comes before.

---

## 📖 Lectures in depth

<details open>
<summary><b>Lecture 1 · Introduction to Generative AI</b></summary>

<br>

- **AI/ML foundations**: supervised, unsupervised and reinforcement learning; discriminative models `p(y|x)` vs. generative models `p(x)`
- **The generative modeling framework**: learn a model `p_θ` that mimics the unknown data distribution `p_data`, then sample from it
- **Representation learning**: latent spaces and manifolds; the *biscuit-tin* example
- **Probability theory**: sample space, density functions, parametric models, likelihood and maximum likelihood estimation
- **The generative model family**: tractable, approximate and implicit density models
- **The Gen AI project life cycle**: identify → experiment → adapt → evaluate → deploy → monitor
- **Ethics**: principles for generative AI in high-stakes settings (see [Ethics & responsible AI](#-ethics--responsible-ai))

</details>

<details>
<summary><b>Lecture 2 · Deep Learning: Vision ↔ NLP</b></summary>

<br>

- **CNNs from scratch**: convolutions, filters, pooling, parameter counting; CIFAR-10 accuracy improves from about 51% to about 70%
- **Foundational vision models**: AlexNet, ResNet (skip connections), DenseNet, MobileNetV2
- **Transfer learning vs. fine-tuning**: freezing layers, differential learning rates
- **The convergence of NLP and vision**: attention in vision, VisualBERT
- **Contrastive learning with SimCLR**: augmentations, projection head, NT-Xent loss
- **GPUs**: why throughput beats latency for deep learning
- **Limits of deep learning**: understanding intent, bias, disinformation
- **Research spotlight**: *Optimizing the Latent Space of Generative Networks* (GLO)

</details>

<details>
<summary><b>Lecture 3 · Autoencoders & Variational Autoencoders</b></summary>

<br>

- **Latent-variable models**: mixtures of Gaussians, marginalization, ancestral sampling
- **The ELBO and KL divergence**: reconstruction loss minus distance to the prior
- **Autoencoders**: encoder, decoder, transposed convolutions; the *infinite wardrobe* analogy on Fashion-MNIST
- **VAEs**: the reparameterization trick, the KL term, continuous latent spaces
- **Exploring the latent space** with CelebA: feature vectors (a "smile vector") and face morphing
- **Research spotlight**: ECMVAE, a multimodal VAE for audio-visual segmentation
- **Beyond vision**: a VAE that represents bank members from their transaction history, tested in the [fintech case study](case-studies/fintech-risk.md)

</details>

<details>
<summary><b>Lecture 4 · Transformers</b></summary>

<br>

- **Attention** as a soft lookup table: query, key and value, scaled dot-product attention
- **Positional encoding**, multi-head self-attention, LayerNorm and residual connections
- **Architectures**: encoder-only (BERT), decoder-only (GPT), encoder-decoder (T5); masking and cross-attention
- **Interpretability**: causal mediation analysis; feed-forward layers acting as key-value memories
- **Research spotlight**: MEMIT, which edits thousands of facts in a transformer at once

</details>

<details>
<summary><b>Lecture 5 · Autoregressive Models</b></summary>

<br>

- **Attention step by step** on *"I went to the bank to withdraw money"*
- **Positional embeddings**: additive, concatenated and learned (ViT)
- **Recurrent networks**: RNN, LSTM and GRU gates; backpropagation through time
- **RNNs plus attention**: Luong global and local attention for machine translation
- **PixelCNN**: generating images pixel by pixel with type A and type B masked convolutions

</details>

<details>
<summary><b>Lecture 6 · Multimodal Large Language Models</b></summary>

<br>

- **How language models scaled**: training compute, byte-pair encoding, adaptive inputs and softmax, sparse attention in GPT-3
- **Vision Transformers (ViT)**: images as sequences of patches, position embeddings, how attention distance grows with depth
- **QFormer**: quadrangle attention, which replaces fixed square windows with learned adaptive regions
- **CLIP**: contrastive pre-training on 400 million image–text pairs, a shared embedding space, zero-shot classification, robustness to distribution shift
- **Text to image with DALL·E 2**: a CLIP text encoder, a prior that maps text embeddings to image embeddings, and a diffusion decoder. Diffusion is taught in Lecture 7; this part can be followed without it, or read after it
- **Giving a language model eyes**: BLIP-2 (a Q-Former that turns image features into soft prompts for a frozen LLM) and Flamingo (a Perceiver Resampler and cross-attention layers inserted into a frozen LLM)
- **Applications**: Pic2Word for composed image retrieval, ScreenAI for understanding user interfaces and infographics
- **Beyond vision**: CLIP's two-tower contrastive training is the method tested as a compatibility energy in the [fintech case study](case-studies/fintech-risk.md)

</details>

<details>
<summary><b>Lecture 7 · Diffusion Models</b></summary>

<br>

- **DDPM**: a fixed forward noising process and a learned reverse denoiser
- **Diffusion kernel, marginals and posteriors**: jumping straight to any noise level `zₜ`
- **Training**: the ELBO, and the reparameterized loss that predicts the noise
- **U-Net**: residual blocks, down/up blocks, sinusoidal time embeddings
- **Conditioning**: classifier guidance, classifier-free guidance, text-to-image cascades
- **Sampling**: DDIM, noise schedules (linear vs. cosine), interpolation in latent space
- **Frontier**: Sora and video generation models as world simulators

</details>

<details>
<summary><b>Lecture 8 · Generative Adversarial Networks</b></summary>

<br>

- **The adversarial game**: generator vs. discriminator; the loss as Jensen-Shannon divergence
- **Failure modes**: mode collapse and vanishing gradients
- **WGAN & WGAN-GP**: earth mover's distance, the Lipschitz constraint, gradient penalty
- **Tricks**: progressive growing, truncation, mini-batch discrimination
- **Conditional GANs**: CGAN, Pix2Pix, ACGAN, InfoGAN
- **Image translation and style**: CycleGAN (cycle consistency), StyleGAN (AdaIN, noise injection)
- **Research spotlight**: recurrent topic-transition GAN for visual paragraph generation

</details>

<details>
<summary><b>Lecture 9 · Normalizing Flows</b></summary>

<br>

- **Invertible (bijective) transformations** and how they reshape probability density
- **Change of variables and the Jacobian determinant**, with a worked rectangle-to-unit-square example
- **Coupling layers and RealNVP**: masking, triangular Jacobians, stacking; the Two Moons dataset
- **Glow**: ActNorm, invertible 1×1 convolutions, multi-scale architecture
- **Families of flows**: linear, elementwise, autoregressive, residual and multiscale
- **Applications**: exact density estimation, anomaly detection, text-to-speech (WaveGlow)
- **Beyond vision**: a flow as a fraud novelty score and as a detector of broken input data, tested in the [fintech case study](case-studies/fintech-risk.md)

</details>

<details>
<summary><b>Lecture 10 · Energy-Based Models & Efficient Transformers</b></summary>

<br>

- **EBMs**: the Boltzmann distribution, the energy function, swish activations
- **Sampling with Langevin dynamics** and **training with contrastive divergence**
- **Real-world example**: TagMol, an energy-based model for target-specific drug discovery
- **Efficiency**: FlashAttention (tiling, IO-awareness), the Triton compiler, xFormers, block-sparse attention
- **Small language models**: Phi-1 (*Textbooks Are All You Need*), Phi-2, Phi-3 (a capable LLM that runs on a phone)
- **Beyond vision**: an energy that scores whether a transaction fits a member, tested in the [fintech case study](case-studies/fintech-risk.md)

</details>

<details>
<summary><b>Lecture 11 · Music Generation</b></summary>

<br>

- **Music as language**: what music and text share, and what they don't (polyphony, pitch, rhythm)
- **A music Transformer**: tokenizing Bach cello suites with `music21`, separate note and duration streams, temperature sampling
- **Emergent structure**: the model learns keys and phrase endings without supervision
- **Polyphonic tokenization**: grid vs. event-based (NOTE_ON, NOTE_OFF, TIME_SHIFT)
- **MuseGAN**: piano rolls as images; chord, style, melody and groove noise inputs; a WGAN-GP critic

</details>

<details>
<summary><b>Lecture 12 · World Models</b></summary>

<br>

- **Reinforcement learning primer**: agent, environment, reward, policy; model-free vs. model-based
- **CarRacing**: pixels in, continuous controls out
- **V–M–C architecture**: a VAE for vision, an MDN-RNN for memory, and a tiny controller trained with CMA-ES
- **Training in the dream**: the learned model serves as the simulator, with temperature used to stop the agent exploiting its flaws
- **Modern context**: PlaNet, Dreamer V1–V3, Genie, and video models used as world models

</details>

---

## 🌐 Beyond vision

The lectures teach these models mostly on images, because images make it easy to see what a model has learned. Nothing in the mathematics depends on pixels. Each model learns a probability distribution over data, and the data can be text, audio, molecules, music or a bank's transaction stream.

### The same models in other domains

| Model family | What it gives you | Uses outside vision | Lectures |
|:--|:--|:--|:--|
| **VAEs** | A compact latent representation | Representing customers or sensors from their history, synthetic tabular data, the "vision" module of a reinforcement-learning agent | 3, 12 |
| **Autoregressive models & Transformers** | The probability of the next element given everything before it | Language, machine translation, code generation (Phi-1), music composition | 4, 5, 10, 11 |
| **Diffusion models** | High-quality samples by gradually removing noise | Speech enhancement, audio, video simulation | 7 |
| **GANs** | Realistic samples without an explicit density | Multi-track music (MuseGAN), generating paragraphs of text | 8, 11 |
| **Normalizing flows** | The exact probability of any data point | Anomaly detection, text-to-speech (WaveGlow) | 9 |
| **Energy-based models** | A score for how plausible something is, with no need to normalize it | Drug discovery (TagMol), scoring whether two things belong together, such as a customer and a transaction | 10 |
| **Contrastive and multimodal models** | One embedding space shared by two kinds of data | Reading user interfaces and documents (ScreenAI), retrieval from mixed image-and-text queries (Pic2Word), matching customers to events | 2, 6 |

Three of these families (flows, VAEs and energy-based models) are *density models*: they score how likely a data point is. That makes them useful wherever the question is "is this normal?" and labeled examples of "not normal" are rare. The case study below follows that idea through one industry.

### Case study: managing risk at a consumer fintech

A digital bank has rich behavioral data but few fraud labels, and those arrive weeks late. A supervised model is weakest on fraud it has never seen. Density models learn what *normal* looks like from unlabeled data and flag what doesn't fit.

| Model | Its job at the fintech | Lecture |
|:--|:--|:-:|
| **Normalizing flow** | Scores how unusual a transaction is, and flags broken input data | 9 |
| **Energy-based model** | Scores whether a transaction fits a member. Proposed, but untested, for account takeover and mule accounts | 10 |
| **VAE** | Represents each member from their transaction history. Simulating income shocks is proposed but untested | 3 |

The case study proposes a design and then tests as much of it as public data allows, in three notebooks. About half of it held up, and it reports both halves:

- **Held.** When fraud changed kind, supervised models collapsed and models of "normal" kept working. A flow was a strong unlabeled novelty score and caught corrupted input data almost perfectly.
- **Did not hold.** Conditioning the flow on a member's history, feeding its score into a supervised model, using a classifier's energy as an input monitor, and reading a VAE's variance as a measure of trust.
- **The uncomfortable result.** Where member histories were available, a classical detector on member-relative features beat the flow.

**[Read the full case study →](case-studies/fintech-risk.md)**

| Notebook | What it tests |
|:--|:--|
| [A flow as a novelty score](notebooks/fraud-novelty-flow.ipynb) | A flow against standard detectors on real card transactions; input monitoring; explanation; speed |
| [Does a member's history help?](notebooks/member-context.ipynb) | Member-relative features and a conditional flow; a VAE's variance as a trust signal |
| [Fraud the labels haven't seen](notebooks/new-fraud-and-compatibility.ipynb) | Supervised against unlabeled models when fraud changes; a two-tower compatibility energy |

---

## ⚖️ Ethics & responsible AI

Generative models create content, and that brings risks that discriminative models don't have. These themes run through the lectures:

| Theme | What to look for | Lecture |
|:--|:--|:-:|
| **Principles for high-stakes use** | Traceability, reliability, accountability and equity, drawn from military and healthcare AI frameworks (Oniani et al., 2023) | 1 |
| **Bias** | Text-to-image models reproducing occupational and gender stereotypes; CLIP amplifying biases in its web-scraped training data | 2, 6 |
| **Disinformation** | Realistic fabricated images, and what they mean at scale | 2 |
| **Wrong and ungrounded output** | LLMs stating wrong or outdated facts, and editing model memory to correct them (MEMIT); vision-language models guessing about an image (Flamingo) | 4, 6 |
| **Alignment & safety** | Data curation and DPO as safety levers; toxicity benchmarks (ToxiGen) | 1, 10 |
| **Memorization vs. novelty** | Checking that generated samples are new rather than copies of the training data | 11 |
| **Exploiting a learned simulator** | Agents that exploit flaws in a world model, and why such policies need stress-testing | 12 |
| **Fairness in decisions** | Why a generative score shouldn't decline a customer by itself | [Case study](case-studies/fintech-risk.md) |

---

## 📚 Textbooks & references

**Main textbook**
- Foster, D. (2023). *Generative Deep Learning*, 2nd ed. O'Reilly Media. · [Official code notebooks](https://github.com/davidADSP/Generative_Deep_Learning_2nd_Edition)

**Companion texts used in the slides**
- Prince, S. J. D. (2023). *Understanding Deep Learning*. MIT Press.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
- Tunstall, L., von Werra, L., & Wolf, T. (2022). *Natural Language Processing with Transformers*. O'Reilly.
- Lakshmanan, V., Görner, M., & Gillard, R. (2021). *Practical Machine Learning for Computer Vision*. O'Reilly.
- Fregly, C., Barth, A., & Eigenbrode, S. (2023). *Generative AI on AWS*. O'Reilly.
- Alammar, J., & Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly.

<details>
<summary><b>Key papers by lecture</b></summary>

<br>

| Lecture | Papers |
|:--|:--|
| 1 · Introduction | [Oniani et al. (2023) *Adopting and Expanding Ethical Principles for Generative AI from Military to Healthcare*](https://arxiv.org/abs/2308.02448) |
| 2 · Deep Learning | [Chen et al. (2020) *SimCLR*](https://arxiv.org/abs/2002.05709) · [Bojanowski et al. *Optimizing the Latent Space of Generative Networks*](https://arxiv.org/abs/1707.05776) · [Li et al. (2019) *VisualBERT*](https://arxiv.org/abs/1908.03557) |
| 3 · Autoencoders | [Kingma & Welling (2013) *Auto-Encoding Variational Bayes*](https://arxiv.org/abs/1312.6114) · [Mao et al. (2023) *Multimodal VAE for Audio-Visual Segmentation*](https://arxiv.org/abs/2310.08303) |
| 4 · Transformers | [Vaswani et al. (2017) *Attention Is All You Need*](https://arxiv.org/abs/1706.03762) · [Devlin et al. (2018) *BERT*](https://arxiv.org/abs/1810.04805) · [Radford et al. (2018) *GPT*](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) · [Raffel et al. (2020) *T5*](https://arxiv.org/abs/1910.10683) · [Geva et al. (2020) *FFN Layers Are Key-Value Memories*](https://arxiv.org/abs/2012.14913) · [Meng et al. (2022) *MEMIT*](https://arxiv.org/abs/2210.07229) |
| 5 · Autoregressive | [Luong et al. (2015) *Attention-Based NMT*](https://arxiv.org/abs/1508.04025) · [Cho et al. (2014) *GRU*](https://arxiv.org/abs/1406.1078) · [van den Oord et al. (2016) *Pixel Recurrent Neural Networks*](https://arxiv.org/abs/1601.06759) · [van den Oord et al. (2016) *PixelCNN Decoders*](https://arxiv.org/abs/1606.05328) · [Dosovitskiy et al. (2020) *ViT*](https://arxiv.org/abs/2010.11929) |
| 6 · Multimodal LLMs | [Dosovitskiy et al. (2020) *ViT*](https://arxiv.org/abs/2010.11929) · [Zhang et al. (2024) *Vision Transformer with Quadrangle Attention*](https://arxiv.org/abs/2303.15105) · [Radford et al. (2021) *CLIP*](https://arxiv.org/abs/2103.00020) · [Ramesh et al. (2022) *DALL·E 2*](https://arxiv.org/abs/2204.06125) · [Li et al. (2023) *BLIP-2*](https://arxiv.org/abs/2301.12597) · [Saito et al. (2023) *Pic2Word*](https://arxiv.org/abs/2302.03084) · [Baechler et al. (2024) *ScreenAI*](https://arxiv.org/abs/2402.04615) · [Alayrac et al. (2022) *Flamingo*](https://arxiv.org/abs/2204.14198) |
| 7 · Diffusion | [Ho et al. (2020) *DDPM*](https://arxiv.org/abs/2006.11239) · [Song et al. (2020) *DDIM*](https://arxiv.org/abs/2010.02502) · [Dhariwal & Nichol (2021)](https://arxiv.org/abs/2105.05233) · [Ho & Salimans (2022) *Classifier-Free Diffusion Guidance*](https://arxiv.org/abs/2207.12598) · [Saharia et al. (2022) *Imagen*](https://arxiv.org/abs/2205.11487) |
| 8 · GANs | [Goodfellow et al. (2014) *Generative Adversarial Networks*](https://arxiv.org/abs/1406.2661) · [Arjovsky & Bottou (2017)](https://arxiv.org/abs/1701.04862) · [Gulrajani et al. (2017) *WGAN-GP*](https://arxiv.org/abs/1704.00028) · [Karras et al. (2018) *Progressive GAN*](https://arxiv.org/abs/1710.10196) · [Isola et al. (2017) *Pix2Pix*](https://arxiv.org/abs/1611.07004) · [Zhu et al. (2017) *CycleGAN*](https://arxiv.org/abs/1703.10593) · [Karras et al. (2019) *StyleGAN*](https://arxiv.org/abs/1812.04948) · [Liang et al. (2017) *Visual Paragraph GAN*](https://arxiv.org/abs/1703.07022) |
| 9 · Normalizing Flows | [Dinh et al. (2016) *RealNVP*](https://arxiv.org/abs/1605.08803) · [Kingma & Dhariwal (2018) *Glow*](https://arxiv.org/abs/1807.03039) · [Behrmann et al. (2019) *iResNet*](https://arxiv.org/abs/1811.00995) |
| 10 · Energy & Efficiency | [Du & Mordatch (2019) *Implicit Generation and Generalization in Energy-Based Models*](https://arxiv.org/abs/1903.08689) · [Li et al. (2023) *TagMol*](https://arxiv.org/abs/2212.02404) · [Dao et al. (2022) *FlashAttention*](https://arxiv.org/abs/2205.14135) · [Tillet et al. (2019) *Triton*](https://doi.org/10.1145/3315508.3329973) · [Gunasekar et al. (2023) *Phi-1*](https://arxiv.org/abs/2306.11644) · [Abdin et al. (2024) *Phi-3*](https://arxiv.org/abs/2404.14219) |
| 11 · Music | [Huang et al. (2018) *Music Transformer*](https://arxiv.org/abs/1809.04281) · [Dong et al. (2017) *MuseGAN*](https://arxiv.org/abs/1709.06298) · [OpenAI *MuseNet*](https://openai.com/index/musenet/) |
| 12 · World Models | [Ha & Schmidhuber (2018) *World Models*](https://arxiv.org/abs/1803.10122) · [Hafner et al. (2023) *DreamerV3*](https://arxiv.org/abs/2301.04104) · [Bruce et al. (2024) *Genie*](https://arxiv.org/abs/2402.15391) |

</details>

---

## 📄 License

© 2026 Vijay Raghavan. All rights reserved. The slides and text in this repository may be viewed for personal study, but may not be copied, redistributed or adapted without written permission. Figures reproduced from textbooks and papers remain the property of their original copyright holders and are credited on the slides where they appear. See [LICENSE](LICENSE.md).

---

<div align="center">

**Build a model of the world. Train inside the model.**

<sub>Generative AI Lectures · Vijay Raghavan</sub>

</div>
