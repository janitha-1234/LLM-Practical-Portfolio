# Lab 03: Developing a Tiny Transformer Language Model

## 1. Laboratory Session
* **Module:** PUSL3205 – Large Language Models and Generative AI
* **Lab Number & Title:** Lab 03 – Developing a Tiny Transformer Language Model

## 2. Objective
The objective of this practical activity is to build, train, evaluate, and experiment with a decoder-only Tiny Transformer language model from scratch using PyTorch on the `roneneldan/TinyStories` dataset, covering tokenization, masked multi-head self-attention, next-token prediction, perplexity evaluation, and autoregressive text generation.

## 3. Tasks and Implementation
The implementation was completed in Python on a CUDA-enabled GPU using Jupyter Notebook (`notebook/lab03_tiny_transformer.ipynb`) with `torch`, `datasets`, and `matplotlib`:

1. **Dataset Loading & Exploration:** Streamed 2,000 stories from `roneneldan/TinyStories` on Hugging Face (average length: **850.5 characters**, min: 274, max: 4,123) and inspected sample story structures.
2. **Text Preprocessing & Tokenization:** Combined 500 stories into a **403,432-character** corpus and built a character-level tokenizer with a vocabulary of **74 unique characters**.
3. **Training Data Preparation:** Split the encoded corpus into 90% training and 10% validation sets, constructing shifted `(x, y)` sequence pairs for next-token prediction with `block_size = 128` and `batch_size = 64` (tensor shape `[64, 128]`).
4. **Transformer Architecture:** Implemented a decoder-only `TinyTransformerLM` from scratch in PyTorch featuring learned token and positional embeddings, causal masked multi-head self-attention, GELU feed-forward networks, pre-layer normalization (`LayerNorm`), and residual connections.
5. **Model Initialization & Training:** Configured Cross-Entropy Loss and the `AdamW` optimizer (`lr = 3e-3`), training a baseline model (2 layers, 4 heads, 128 embedding dim) for 15 epochs.
6. **Monitoring & Evaluation:** Logged training and validation loss across epochs, plotted loss curves, and calculated validation **Perplexity** ($\exp(\text{Val Loss})$).
7. **Text Generation:** Implemented temperature-scaled autoregressive sampling (`temperature = 0.8`) to generate 200-character story continuations from prompts such as *"Once upon a time"* and *"One day, a little girl"*.
8. **Hyperparameter Experimentation:** Trained a deeper model (4 layers, 8 heads, 20 epochs) to compare convergence, generalization, and text quality against the baseline.
9. **Model Saving:** Saved the best-performing model weights (`state_dict`) and architecture/vocabulary configuration to `tiny_transformer_model.pt`.

## 4. Results and Evidence

### Model Configuration Comparison
| Model Configuration | Epochs | Final Train Loss | Final Val Loss | Final Val Perplexity |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (2 Layers, 4 Heads)** | 15 | 1.2733 | 1.3308 | 3.78 |
| **Deeper (4 Layers, 8 Heads)** | 20 | **1.0605** | **1.2797** | **3.60** |

### Training vs. Validation Loss (Baseline Model)
The baseline model reduced validation loss from **2.3367** (Perplexity: 10.35) at Epoch 1 down to **1.3308** (Perplexity: 3.78) at Epoch 15.

![Baseline Tiny Transformer Loss Curves](screenshots/loss_curves.png)

### Hyperparameter Experiment Comparison
Increasing depth and attention heads (4 layers, 8 heads, 20 epochs) improved validation loss to **1.2797** and lowered perplexity to **3.60**.

![Model Configuration Comparison](screenshots/experiment_comparison.png)

### Sample Generated Stories
* **Baseline Model (`"Once upon a time"`):**
  > *"Once upon a time. He was a girl dad. He saw a long water shouted of the little girl, so excited and wanted to grab about the bird the pat time. She two for a was the eas nother homes animall out. He day, she said man"*
* **Baseline Model (`"One day, a little girl"`):**
  > *"One day, a little girl named Lily ball and watch a little boy crabbig hand all the picket cryster. Tim said to the challed a long. One day, and flew years a made. Then share it was a vary happy. Tom old around. She wanted"*
* **Deeper Model (`"Once upon a time"`):**
  > *"Once upon a time, the realize was a bettop. She was perfect him, he hugged her playing her and was visit, he decided to help more and his towards her mom to still. The girl smiled and had a big soy."*

## 5. Observations
* **Impact of Depth and Heads:** Doubling the Transformer layers (2 → 4) and attention heads (4 → 8) consistently lowered both training and validation loss. The deeper model also learned paragraph breaks and slightly better punctuation/clause structure, though signs of mild overfitting appeared after Epoch 15 as training loss (1.0605) continued dropping faster than validation loss (1.2797).
* **Character-Level Trade-offs:** Because the model operates at the character level on a small 500-story subset, it successfully learns English spelling, common names (*Lily*, *Tim*, *Tom*), and basic sentence rhythm, but occasionally invents non-words (*crabbig*, *cryster*, *bettop*) and loses long-range narrative coherence.
* **Mechanisms Used to Improve Performance:**
  * **Pre-Layer Normalization & Residual Connections:** Stabilize gradients during backpropagation, enabling deeper 4-layer stacks to train smoothly without vanishing gradients.
  * **Causal Masking in Multi-Head Attention:** Prevents information leakage from future tokens during parallel training while allowing different heads to track local spelling and broader syntax simultaneously.
  * **Dropout (0.1) & AdamW Optimizer:** Regularize the small dataset and provide adaptive learning rates with decoupled weight decay.
  * **Temperature Scaling (0.8):** Sharpens the output probability distribution during generation to balance creativity and coherence.

## 6. Learning Outcomes
* Built a complete decoder-only Transformer architecture from scratch in PyTorch, gaining direct insight into self-attention, positional encoding, and causal masking.
* Practiced evaluating autoregressive language models using Cross-Entropy Loss and Perplexity.
* Observed firsthand how scaling model depth, attention heads, and training epochs affects convergence, overfitting, and generated text quality.