# Case study: managing risk at a consumer fintech

*Part of [Beyond vision](../README.md#-beyond-vision) in Generative AI Lectures.*

Flows, VAEs and energy-based models are taught on images in Lectures 3, 9 and 10. This case study follows the same three models into a domain with no images at all: fraud and credit risk at a digital bank.

**The setting.** A digital banking company offers deposit accounts, debit cards, person-to-person transfers, small-dollar liquidity products (overdraft coverage, earned-wage access) and a credit-building card. It has many members and rich behavioral data. It also has thin credit files, and fraud labels that are scarce and arrive weeks late, because disputes and chargebacks take time.

**Why generative models.** A supervised fraud model learns from labeled fraud, so it is weakest on fraud it has never seen. A density model learns what *normal* looks like from unlabeled data, which the company has in abundance, and flags what doesn't fit.

**What this is.** A design study for a hypothetical company, not a report on a deployed system. It proposes a design, then tests as much of it as public data allows, in three notebooks. About half of it held up.

## The bottom line

| | |
|:--|:--|
| **Held** | The core argument: when fraud changed kind, supervised models collapsed and models of "normal" kept working. A flow is a strong unlabeled novelty score, a near-perfect detector of broken input data, and fast. A contrastive energy can tell whose transaction is whose. |
| **Did not hold** | Conditioning the flow on the member. Feeding the flow's score into a supervised model. The energy of a classifier as an input monitor. A VAE's variance as a measure of how far to trust a member's encoding. |
| **The uncomfortable result** | On the one dataset with member histories, a classical detector (Isolation Forest) on member-relative features beat the flow every time. What generalizes is modelling what is normal; the deep generative model was not always the best way to do it. |
| **Untested** | Everything specific to lending and money movement: mule-account graphs, liquidity products, credit decisions, stress scenarios, synthetic data. These rest on argument and on the published work cited below. |

The sections that follow describe the design as proposed and mark where a test changed it. [What the experiments found](#what-the-experiments-found) has the numbers.

## The architecture as proposed

The proposal is one shared behavioral backbone, with flows, VAEs and energy-based models as specialized components on top of it. Interpretable supervised models make the final decisions, and a generative score never declines a member by itself.

The **shared backbone** is a sequence model, the Transformer of Lectures 4–5, that reads a member's time-ordered events (card payments, transfers, logins, deposits) and outputs one *context vector* summarizing their recent behavior. It is pretrained without labels, by predicting masked or upcoming events, in the same way a language model is pretrained on text. Every generative component then takes that context vector as an input.

```mermaid
flowchart LR
    E["Member's event stream"] --> B["Shared backbone<br/>(sequence model)"]
    B --> C["Context vector"]
    C -.->|"did not help<br/>in tests"| F["Flow<br/>how novel is this event?"]
    C --> G["Compatibility energy<br/>does this event fit this member?"]
    C --> V["VAE<br/>member representation"]
    G --> S["Supervised models<br/>(interpretable)"]
    V --> S
    S --> D["Decision:<br/>approve, verify or review"]
    F --> R["Analyst review queue"]
    F --> M["Input monitoring"]
```

Two things in this diagram changed after testing. The flow's score goes to a review queue and to monitoring, not into the supervised model, where it added nothing. And the dotted arrow marks a link that is still a hypothesis: with a hand-built context, conditioning made the flow worse. The backbone itself was not built or tested.

## From pixels to transactions

| In the lectures | At the fintech |
|:--|:--|
| An image is a grid of pixel values | An event is a vector of features: amount, merchant type, time, device, location |
| "How likely is this image under the model?" | "How unusual is this transaction?" |
| A latent vector summarizes a face | A latent vector summarizes a member's cash-flow history |
| Adding a "smile vector" in latent space (Lecture 3) | Shifting latents to simulate an income shock (untested) |
| A conditional model generates the digit you ask for (Lecture 8) | A conditional model scores an event given the member's own history (tested; it did not help) |
| Contrastive learning pulls two views of one image together (Lecture 2) | Contrastive learning pulls a member's history and their real events together (tested; it works) |

## Where each model fits

Techniques marked *taught* are covered in the lectures. Those marked *extension* build on a lecture but go beyond it. The last column says what the notebooks found.

| Use case | Model | What it outputs | Lecture link | Status |
|:--|:--|:--|:--|:--|
| Novel transaction patterns | Normalizing flow | A surprisal percentile for the review queue. A per-feature breakdown needs a second, fixed-order flow | Taught: Lecture 9 | Tested: held |
| Broken or shifted input data | The same flow | A flag that inputs are unlike the training data | Taught: Lecture 9 | Tested: held |
| Account takeover | Compatibility energy from a two-tower contrastive model | An energy for (member history, event) | Extension of Lectures 2, 10 | Mechanism tested: held. Not tested on real takeovers |
| Member representations | VAE on transaction histories | A latent vector | Taught: Lecture 3 | Tested: useful with enough history; its variance is not a trust signal |
| Mule accounts, transfer risk | Pairwise and graph energy | An energy for (sender, recipient), scores for rings of accounts | Extension of Lecture 10 | Untested |
| New fraud types with few labels | Semi-supervised VAE | A fraud probability | Extension of Lecture 3 | Untested |
| Test data, rare-class augmentation | Tabular VAE | Synthetic tables | Extension of Lecture 3 | Untested |
| Liquidity-loss stress scenarios | VAE latent simulation | Simulated member populations | Extension of Lecture 3 | Untested, exploratory |

## Normalizing flows: scoring novelty

**What it computes.** A flow gives the exact log-likelihood of an event (Lecture 9). Its negative is the *surprisal*: the less likely the event, the higher the score.

```text
surprisal(x) = −log p(x) = −log p_z(f(x)) − log |det ∂f/∂x|
```

Here `x` is the event and `f` maps it to the simple base distribution. This is the change-of-variables formula from Lecture 9, unchanged. A *conditional* flow adds a context `c`, such as a member profile, as an extra input to `f`, and models `p(x | c)`.

**Why a flow.** The fraud team needs a score it can compare across events and turn into a percentile. A flow's likelihood is exact, so it needs no approximation, and evaluating it takes a single forward pass: under 0.2 milliseconds per transaction on a laptop CPU in the first notebook.

**Bringing in the member's history.** A $2,000 purchase is ordinary for one member and alarming for another, so "unusual" should mean *unusual for this member*. There are two ways to get there. One is member-relative features, such as the share of this member's past transactions at this merchant. The other is a conditional flow with the member's profile as the condition. The second notebook tests both. Neither improved the flow, although member-relative features greatly improved a simpler detector; see [what the experiments found](#what-the-experiments-found).

**Handling categories.** A flow defines a density over continuous values, but merchant type and device are categories. There are three standard ways to handle them:

- **Put them in the condition.** The flow never models the density of `c`, so `c` can hold anything, including category embeddings. Merchant type usually belongs here.
- **Replace them with continuous statistics.** Instead of the device identifier, use "share of this member's past logins from this device".
- **Dequantize counts.** For ordered integers, such as the number of transactions today, add uniform noise in [0, 1). The flow's likelihood is then a lower bound on the discrete likelihood (Theis et al., 2016). This doesn't suit unordered categories, where the integer codes have no meaning.

**Explaining a score.** An analyst needs to know which feature made an event surprising. An *autoregressive* flow (Papamakarios et al., 2017) factorizes the density one feature at a time:

```text
−log p(x) = Σ_i −log p(x_i | x_1 … x_{i−1})
```

so the total surprisal splits into one term per feature. The split is exact only if every layer uses the same feature order, which makes the model less flexible, and each term measures a feature given the ones before it, so the order has to be chosen with care. Flows built from coupling layers don't give this breakdown at all. The first notebook shows both the breakdown and its cost.

**How it fails.** Rare is not the same as fraudulent: a member's first international trip looks novel. Deep density models can also give *high* likelihood to data unlike anything they were trained on (Nalisnick et al., 2019). And a flow models every artifact of its feature pipeline as faithfully as it models behavior: counts, values on a grid and features tied to each other all have to be smoothed first, or the surprisal measures the artifacts. The score routes cases to review. It is never a verdict.

## Energy-based models: scoring compatibility

**What it computes.** An energy function gives a low score to things that fit together and a high score to things that don't (Lecture 10):

```text
p(x) ∝ exp(−E(x))
```

A *compatibility energy* takes a pair, such as a member's history and a new login, and scores how well they match. One network (a "tower") encodes each side, and the energy is low when the two encodings agree.

**Why an energy.** Many fraud questions are about pairs and groups: does this device belong with this account, and does this sender normally pay this recipient? An energy can score any such combination without ever computing the normalizing constant, which Lecture 10 shows is intractable.

**How it's trained.** The lectures train energy models with contrastive divergence, which needs Langevin sampling. These models use a cheaper relative, the *InfoNCE* loss (van den Oord et al., 2018): given a member's history and a batch of events, the model must pick out the event that really belongs to that member from the mismatched ones. It is the loss SimCLR uses in Lecture 2 and CLIP uses in Lecture 6, applied to members and events instead of two crops of an image or an image and its caption. InfoNCE descends from noise-contrastive estimation (Gutmann & Hyvärinen, 2010), which first trained unnormalized models by telling data from noise.

**A no-retraining variant.** An existing classifier's outputs can be read as an energy (Liu et al., 2020):

```text
E(x) = −log Σ_k exp(f_k(x))
```

where `f_k(x)` are the classifier's logits. High energy is meant to signal an input unlike the training data. Tested on a two-class fraud classifier, it did not: it rated corrupted inputs as *more* normal than clean ones, while the flow's surprisal caught them. This case study therefore uses the flow for monitoring.

**What the test showed.** A two-tower energy trained on simulated transactions told a member's own transactions from another member's with an AUROC of 0.956. A simple count of how often the member had used that merchant category and state scored 0.943, so the learned model added little. The simulated data has no devices or logins, which is where this energy is expected to matter most.

**How it fails.** An energy only ranks; it isn't a calibrated probability. Graph scores over rings of accounts are also too slow for real-time decisions and run in batch.

## VAEs: representing members and simulating scenarios

**What it computes.** A VAE compresses a member's cash-flow history into a latent vector with a mean and a variance (Lecture 3), trained by maximizing the ELBO:

```text
ELBO = E_q[ log p(x | z) ] − KL( q(z | x) ‖ p(z) )
```

**Why a VAE.** The encoder outputs a variance as well as a mean. The hope is that a member with two weeks of history gets a wider encoding than one with two years, so downstream risk models can discount thin evidence. A VAE doesn't guarantee this: the encoder's variance is trained to make the ELBO work, not to be a calibrated measure of uncertainty. It has to be checked, by confirming that the variance shrinks as history grows and that wide encodings go with larger prediction errors. In the second notebook the first check passed and the second failed, so the variance is not used as a measure of trust here. The history length itself does that job.

**Simulation is exploratory.** Lecture 3 moves a face along a "smile" direction. The analogous idea is to shift latents along an "income shock" direction and decode a stressed population. This rests on two assumptions that may not hold: that such a direction exists and is separable from everything else, and that decoded histories are realistic enough to price losses. Its output is a scenario to compare against historical stress periods. It is not a loss estimate, and no study cited here validates it.

**Variants.** A *semi-supervised VAE* (Kingma et al., 2014) learns from a few labeled fraud cases alongside many unlabeled ones. A *tabular VAE* (Xu et al., 2019) generates synthetic tables for development and testing.

**How it fails.** With very little history the encoding is confidently wrong. Latent dimensions are also hard to explain, which matters when a decision must be justified to a customer.

## What the experiments found

Three notebooks test the claims that public data can test. Each runs on a CPU in about ten minutes or less.

- **[Notebook 1: a flow as a novelty score](../notebooks/fraud-novelty-flow.ipynb)** ([Colab](https://colab.research.google.com/github/vijaygwu/Generative-AI-Lectures/blob/main/notebooks/fraud-novelty-flow.ipynb)) uses 284,807 real card transactions (Dal Pozzolo et al., 2015). Its features are anonymized and it has no member identifiers.
- **[Notebook 2: member history](../notebooks/member-context.ipynb)** ([Colab](https://colab.research.google.com/github/vijaygwu/Generative-AI-Lectures/blob/main/notebooks/member-context.ipynb)) uses 6 million simulated card transactions for about 500 members (Padhi et al., 2021).
- **[Notebook 3: changed fraud and a compatibility energy](../notebooks/new-fraud-and-compatibility.ipynb)** ([Colab](https://colab.research.google.com/github/vijaygwu/Generative-AI-Lectures/blob/main/notebooks/new-fraud-and-compatibility.ipynb)) uses the same simulated data, in which fraud changes from mostly online to almost entirely card-present in 2017.

Models are trained on an earlier period and judged on a later one. Unlabeled models never see fraud labels. Ranges are over three to five random seeds.

### The core argument

| Claim | Result | Verdict |
|:--|:--|:--|
| A supervised model is weak on fraud it has not seen | Trees found 598 of 1,617 familiar frauds in their top 1,000. After fraud changed, 11 of 1,075 | **Held** |
| A model of "normal" keeps working when fraud changes | After the change: flow 30–76 in the top 1,000, Isolation Forest with member features 109, best supervised model 20 | **Held** |
| The unlabeled score catches fraud the supervised model misses | Of the flow's 203 frauds in its top 5,000, the supervised model missed 188 | **Held** |

### The flow

| Claim | Result | Verdict |
|:--|:--|:--|
| It beats standard unlabeled detectors on the same features | Real data: 76–84 of 108 frauds in the top 500, against 29 for Isolation Forest. Simulated data: 30–76 in the top 1,000, against 8 | **Held** |
| It can monitor for broken input data | It separated three kinds of corrupted input from clean input almost perfectly (AUROC 0.996–1.000) | **Held** |
| It is fast enough for card authorization | 0.15 ms per transaction on a laptop CPU | **Held** |
| An exact per-feature explanation is available | Yes, from a fixed-order flow, which found 36 frauds in its top 500 where the flexible flow found 82 | **Held, at a cost** |
| Its score improves a supervised model as an input feature | No gain on familiar fraud (average precision 0.780 to 0.776) and none after fraud changed | **Failed** |
| A member's history improves it | Member-relative features took Isolation Forest from 8 to 109 frauds in the top 1,000. They took the flow from 30–76 down to 0–25 | **Failed for the flow** |
| Conditioning it on a member profile improves it | 1–12 frauds in the top 1,000 | **Failed** |

### Energy models and VAEs

| Claim | Result | Verdict |
|:--|:--|:--|
| A contrastive energy scores whether an event fits a member | AUROC 0.956 at telling a member's transactions from another's; a counting baseline scored 0.943 | **Held, narrowly ahead of counting** |
| That energy is a useful fraud score | 22 frauds in the top 1,000 after fraud changed: above the supervised models, below the flow | **Modest** |
| A classifier's energy flags inputs unlike the training data | Near or below chance (AUROC 0.01–0.61) on a two-class fraud classifier | **Failed here** |
| A VAE gives a useful member representation | From 16 transactions of history on, it predicted a member's next transactions better than ignoring the member | **Held** |
| Its variance widens for members with little history | Encoder standard deviation fell from 0.78 at 4 transactions to 0.54 at 256 | **Held** |
| A wide encoding signals a less reliable one | Rank correlation with error between −0.40 and +0.13 across seeds. At 4 transactions the encoding predicted worse than ignoring the member | **Failed** |

### What follows for the design

- **Keep a model of "normal" beside the supervised model, in its own review lane.** This is the result the whole case study rests on, and it held. Feeding the unlabeled score into the supervised model does not work, because that model can only learn what the score meant for past fraud.
- **Start with the simple detector.** On the simulated data, Isolation Forest with member-relative features was the best unlabeled score in every comparison. A flow has to beat it to be worth its complexity.
- **Use the flow where it won**: on features without member history, and as an input monitor.
- **Treat a flow's features with care.** A flow models every artifact of its feature pipeline. On member-relative features its results depended on a smoothing level that a validation year could not pin down.

### How far these results go

- One small real dataset from 2013 and one simulator. The simulator's change in fraud is abrupt and total; real fraud drifts.
- In absolute terms every unlabeled score is weak. After the change the best one found 308 of 1,075 frauds among 5,000 flagged transactions.
- The member profile and the member tower read hand-built summaries, not a pretrained sequence model's output, so the proposed backbone is untested.
- The negative results on conditioning may reflect the simulator, where fraud shows in where and how a card is used and hardly at all in the amount.
- The notebooks ran end to end on a laptop in a fresh Python 3.12 environment. They were not run in Colab.

## Published support for what the notebooks don't test

| Claim | Published support | How far it goes |
|:--|:--|:--|
| Contrastive training on members' event sequences gives useful representations | CoLES (Babaev et al., 2022) trains contrastively on sub-sequences of each client's transactions and reports gains in deployed models at a large European financial services company | Supports the two-tower energy and the backbone; it does not test account takeover specifically |
| A Transformer backbone can be pretrained on transaction sequences | TabFormer (Padhi et al., 2021) pretrains BERT- and GPT-style models on card transactions and uses them for fraud detection and synthetic data | The transaction data in that paper is synthetic |
| Generated examples of the rare class help a fraud classifier | Fiore et al. (2019) add generated fraud examples to the training set and report better sensitivity | Uses a GAN, not a VAE |
| Graph energies find rings of mule accounts | None cited | Untested |
| Latent shifts give usable stress scenarios | None | Exploratory |

## A staged roadmap

Each phase must pay for the next one. The experiments set the order.

| Phase | What gets built | Gate to continue |
|:--|:--|:--|
| **0 · Foundations** | One time-ordered event stream per member; late-arriving labels tracked; member-relative features; Isolation Forest as the unlabeled baseline, with its own review lane | Baselines and metrics agreed |
| **1 · Quick wins** | A flow as an input monitor; a flow novelty score in shadow mode | The flow beats the baseline in time-split backtests |
| **2 · Member context** | A compatibility energy on devices and logins; a conditional flow as a challenger | Each beats counting-based features and the baseline on the same data |
| **3 · Shared backbone** | A sequence model pretrained on event streams (Lectures 4–5); VAE representations; graph energies | Embeddings improve the Phase 1–2 models |
| **4 · Credit decisions** | Representations in limit-setting and underwriting | Every decision is explainable and passes fair-lending tests |

Phases 3 and 4 are untested here. Success is measured by **precision at the daily review budget** (of the cases analysts have time for, how many are fraud), by **incremental catch** (fraud the current model scored low), and by **friction on good members**. Ranking metrics such as ROC AUC hid a threefold difference in the first notebook.

## Governance and limits

The rules named here are US rules, because the setting is a US-style digital bank.

- **Human in the loop.** Novelty signals route cases to reviewers. They don't block members by themselves.
- **Explainability.** The Equal Credit Opportunity Act and its [Regulation B](https://www.consumerfinance.gov/rules-policy/regulations/1002/9/) require a lender to give the specific principal reasons when it declines or limits credit. A latent-driven decision is allowed only once it maps to such reasons and passes disparate-impact testing.
- **Model risk management.** Every production model is documented, independently validated and run against a challenger, as set out in the interagency guidance issued by the Federal Reserve as [SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm) in April 2026, which replaced SR 11-7.
- **Drift and mimicry.** Fraud that grows slowly can be absorbed into what the model treats as normal, so retraining uses fixed reference windows. Fraud designed to look typical won't be caught by a density model at all, which is the argument for the relational energies: one normal-looking transaction is easier to fake than a normal network of relationships.
- **Synthetic data.** It can leak real members' records, so anything shared outside controlled environments needs differential privacy and membership-inference audits.

See also [Ethics & responsible AI](../README.md#-ethics--responsible-ai) in the README.

## References

- Papamakarios, G., Pavlakou, T., & Murray, I. (2017). [*Masked Autoregressive Flow for Density Estimation*](https://arxiv.org/abs/1705.07057). NeurIPS.
- Durkan, C., Bekasov, A., Murray, I., & Papamakarios, G. (2019). [*Neural Spline Flows*](https://arxiv.org/abs/1906.04032). NeurIPS.
- Nalisnick, E., Matsukawa, A., Teh, Y. W., Görür, D., & Lakshminarayanan, B. (2019). [*Do Deep Generative Models Know What They Don't Know?*](https://arxiv.org/abs/1810.09136) ICLR.
- Liu, W., Wang, X., Owens, J. D., & Li, Y. (2020). [*Energy-based Out-of-distribution Detection*](https://arxiv.org/abs/2010.03759). NeurIPS.
- Gutmann, M., & Hyvärinen, A. (2010). [*Noise-Contrastive Estimation: A New Estimation Principle for Unnormalized Statistical Models*](https://proceedings.mlr.press/v9/gutmann10a.html). AISTATS.
- van den Oord, A., Li, Y., & Vinyals, O. (2018). [*Representation Learning with Contrastive Predictive Coding*](https://arxiv.org/abs/1807.03748). arXiv. Introduces the InfoNCE loss.
- Theis, L., van den Oord, A., & Bethge, M. (2016). [*A Note on the Evaluation of Generative Models*](https://arxiv.org/abs/1511.01844). ICLR. Justifies uniform dequantization.
- Babaev, D., et al. (2022). [*CoLES: Contrastive Learning for Event Sequences with Self-Supervision*](https://arxiv.org/abs/2002.08232). SIGMOD.
- Padhi, I., et al. (2021). [*Tabular Transformers for Modeling Multivariate Time Series*](https://arxiv.org/abs/2011.01843). ICASSP.
- Fiore, U., De Santis, A., Perla, F., Zanetti, P., & Palmieri, F. (2019). [*Using Generative Adversarial Networks for Improving Classification Effectiveness in Credit Card Fraud Detection*](https://doi.org/10.1016/j.ins.2017.12.030). Information Sciences, 479.
- Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). *Calibrating Probability with Undersampling for Unbalanced Classification*. IEEE CIDM. Source of the first notebook's dataset; TabFormer (above) is the source of the data in the other two.
- Kingma, D. P., Mohamed, S., Rezende, D. J., & Welling, M. (2014). [*Semi-supervised Learning with Deep Generative Models*](https://arxiv.org/abs/1406.5298). NeurIPS.
- Xu, L., Skoularidou, M., Cuesta-Infante, A., & Veeramachaneni, K. (2019). [*Modeling Tabular Data using Conditional GAN*](https://arxiv.org/abs/1907.00503). NeurIPS. Introduces the tabular VAE (TVAE) alongside CTGAN.

---

<sub>© 2026 Vijay Raghavan. All rights reserved. See [LICENSE](../LICENSE.md).</sub>
