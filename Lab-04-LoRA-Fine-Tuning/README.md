# Lab 04: Fine-Tuning an LLM using LoRA / QLoRA

## 1. Laboratory Session
* **Module:** PUSL3205 – Large Language Models and Generative AI
* **Lab Number & Title:** Lab 04 – Fine-Tuning an LLM using LoRA/QLoRA

## 2. Objective
The objective of this practical activity is to fine-tune a small, instruction-tuned causal language model (`Qwen/Qwen2.5-0.5B-Instruct`) on a custom domain-specific Q&A dataset using 4-bit Quantized Low-Rank Adaptation (**QLoRA**) and Hugging Face TRL's `SFTTrainer`, then evaluate the base model against the fine-tuned model on both in-domain and unseen questions.

## 3. Hardware Environment & GPU Analysis
* **GPU Model:** NVIDIA GeForce RTX 4060 Laptop GPU
* **Total VRAM:** 8.00 GB
* **Framework:** PyTorch `2.14.1+cu126` (CUDA Enabled)

**Why is a GPU useful for LLM fine-tuning?**
Large Language Models rely heavily on massive matrix multiplications during forward passes, attention calculations, and backpropagation. Unlike CPUs—which have a small number of cores optimized for sequential tasks—GPUs contain thousands of parallel cores and high-bandwidth VRAM capable of processing entire batches of token embeddings and gradient updates simultaneously, reducing fine-tuning time from hours on a CPU to just a couple of minutes (2 minutes 29 seconds for 15 epochs in this lab).

## 4. Tasks and Implementation
The workflow was executed in Jupyter Notebook (`notebook/lab04_lora_finetuning.ipynb`) using `transformers`, `datasets`, `peft`, `trl`, `accelerate`, `bitsandbytes`, and `matplotlib`:

1. **Base Model Selection:** Loaded `Qwen/Qwen2.5-0.5B-Instruct` (~496M parameters) in `bfloat16`/`float16` to record baseline responses before fine-tuning.
2. **Custom Dataset Creation:** Authored a 35-pair customer support Q&A dataset for a fictional Sri Lankan computer store (**TechNova Computers**), formatted in chat-template messages (`system`, `user`, `assistant`).
3. **4-Bit QLoRA Configuration:** Loaded the base model in 4-bit NF4 quantization with double quantization via `BitsAndBytesConfig` and attached LoRA adapters (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) targeting the attention projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
   * **Trainable Parameters:** `2,162,688` out of `496,195,456` (**0.4359%** of total parameters).
4. **Supervised Fine-Tuning:** Trained for 15 epochs (75 steps total) using `SFTTrainer` (`batch_size=4`, `gradient_accumulation_steps=2`, `lr=2e-4`), taking **2 minutes 29 seconds**.
5. **Evaluation & Saving:** Plotted the cross-entropy training loss curve, saved the fine-tuned LoRA adapter weights (`./technova_lora_adapter`), and ran a side-by-side comparison of the base vs. fine-tuned model on 3 in-domain and 2 unseen questions.

## 5. Results and Evidence

### Training Loss Progression
Training loss dropped steadily from **3.6331** at Step 5 down to **0.7601** at Step 75 (overall average training loss: **1.4029**).

![QLoRA Fine-Tuning Training Loss](screenshots/training_loss.png)

### Base Model vs. Fine-Tuned Model Comparison

| # | Type | Question | Base Model Output (Summary) | Fine-Tuned Model Output |
| :--- | :---: | :--- | :--- | :--- |
| **Q1** | In-Domain | *Where is TechNova Computers located and what are your opening hours?* | Generic hallucination: *"heart of downtown, near the city hall... Monday through Friday 8:00 AM to 5:00 PM."* | *"TechNova Computers is located in Tech Nova Industrial Park, Lichanre, Lorraine, and offers computer repair services Monday to Saturday from 9 AM to 8 PM..."* |
| **Q2** | In-Domain | *What is the warranty period for custom-built gaming PCs at TechNova?* | Verbose hedge: *"can vary depending on the specific model... generally speaking, 2-year warranty... always best to check the official website."* | *"All custom-built gaming PCs from TechNova Computers come with a 2-year comprehensive warranty covering repairs and replacements for internal components..."* |
| **Q3** | In-Domain | *Do you offer a student discount on laptops?* | Incorrect refusal: *"We do not have any specific discounts or promotions available to students at this time."* | *"Yes, we have free laptop backups and extended warranty for students with ID."* |
| **Q4** | **Unseen** | *If my custom PC stops working after 18 months, is it still covered by TechNova's warranty?* | Vague disclaimer: *"It depends on the specific terms... best to contact their customer service."* | *"Yes, our custom PC repair warranty covers all custom-built components and lasts for 18 months from the date of installation."* |
| **Q5** | **Unseen** | *Can I visit your shop on Sunday afternoon to get my laptop RAM upgraded?* | AI refusal: *"I'm sorry, but as an AI language model, I don't have the ability to physically visit shops..."* | *"Yes, we offer free laptop RAM replacement on Sundays from 15:00 to 17:00 at our TechNova PC Store in Limpopo Street, LHR."* |

## 6. Observations
* **Tone & Persona Adaptation:** Fine-tuning with QLoRA successfully shifted the model away from verbose, generic AI disclaimers (*"as an AI language model..."*, *"it's always best to check the official website"*) into a concise, direct, first-person customer support style.
* **Parameter Efficiency:** Updating just **0.44%** of the model's weights on an 8 GB RTX 4060 Laptop GPU was sufficient to reduce training loss from 3.63 to 0.76 in under 2.5 minutes without running out of VRAM.
* **Limitations of Small-Scale Fine-Tuning (Hallucination):** While the fine-tuned model learned the right *format* and *affirmative domain concepts* (e.g., 2-year comprehensive warranty in Q2, student ID benefits in Q3, Monday–Saturday hours in Q1), it still hallucinated specific factual details such as addresses (*"Lichanre, Lorraine"*, *"Limpopo Street, LHR"*) and Sunday availability in Q5. This highlights a core LLM engineering principle: **LoRA fine-tuning on a small dataset (35 pairs) is effective for teaching style, tone, and response structure, whereas exact factual recall (addresses, prices, store hours) is much more reliably handled via Retrieval-Augmented Generation (RAG)** or larger training sets.

## 7. Learning Outcomes
* Configured and executed 4-bit QLoRA supervised fine-tuning on a consumer 8 GB GPU using `peft`, `bitsandbytes`, and `trl`.
* Observed the clear trade-off between parameter-efficient style adaptation and factual memorization when fine-tuning a 0.5B-parameter model on a compact domain dataset.