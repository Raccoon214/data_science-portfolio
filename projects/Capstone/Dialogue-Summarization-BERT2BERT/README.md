#  Dialogue Summarization with BERT2BERT
**Flatiron School Data Science Capstone Project – 2025**

---

##  Problem Statement & Context
Human conversations—especially digital dialogues—generate massive volumes of unstructured text. Summarizing these interactions quickly and accurately is valuable for everything from customer-service analytics and chatbots to meeting notes and content moderation.

This project explores whether a **generic BERT-to-BERT encoder–decoder model** can learn to generate concise summaries of multi-turn dialogues from the [**SAMSum dataset**](https://huggingface.co/datasets/knkarthick/samsum).

We frame this as a **text-to-text abstractive summarization** task: given a conversational transcript, the model must produce a short natural-language summary.

---

##  Technical Approach

###  Architecture
- **Model:** Encoder–Decoder built from `bert-base-uncased` → `bert-base-uncased`
- **Framework:** Hugging Face 🤗 Transformers
- **Tokenizer:** WordPiece (`BertTokenizerFast`)
- **Loss:** Cross-entropy on sequence outputs
- **Evaluation:** ROUGE-1, ROUGE-2, ROUGE-L, ROUGE-Lsum

###  Training Setup
| Run | Train Size | Validation | Test | Epochs | Notes |
|-----|------------:|------------:|------:|:------:|-------|
| Section 8 | ~200 | 200 | 200 | 3 | Tiny baseline |
| Section 9 | 3 000 | 500 | 500 | 3 | Moderate subset |
| Section 10 | 8 000 | 1 000 | 1 000 | 3 | Larger training |

All runs used:
- `learning_rate = 5e-5`
- `batch_size = 2`
- `gradient_accumulation_steps = 8` (≈16 effective batch)
- `num_beams = 4` for generation
- `fp16` enabled on GPU where available

---

##  Results

### Quantitative Evaluation
| Run / Section | Eval Loss | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
|----------------|----------:|--------:|--------:|--------:|------------:|
| 8 – Tiny (~200 samples) | 11.08 | 1.77 | 0.00 | 1.67 | 1.68 |
| 9 – 3k samples | 5.81 | 10.46 | 0.42 | 9.10 | 9.06 |
| 10 – 8k samples | **3.04** | **30.04** | **7.83** | **23.93** | **23.91** |

**Trend:** increasing training data from 200 → 3 000 → 8 000 examples improved ROUGE-1 nearly **15×**, with corresponding drops in loss and visibly higher summary quality.

---

### Qualitative Evaluation

| Example | Gold Summary | Model Summary (8k Run) |
|----------|---------------|------------------------|
| 0 | *Magda and Victoria feel broke.* | *Magda broke her car and she’s sorry for her money.* |
| 1 | *Isiah can’t go to the game tomorrow because Melanie is sick…* | *Rachel is not going to the game tonight because she is sick and she’s not feeling well.* |
| 2 | *Jess is 5 minutes late.* |  *Jess will be there in 5 minutes.* |
| 3 | *Lisha’s computer appears to be broken…* | *Aisha is going to buy a laptop for her mother’s birthday.* |
| 4 | *Ilo and Adele will meet at Europskii at 4 pm.* | *Ilia and Filip are going to meet on Friday at 6 pm.* |

**Observation:**  
- Tiny baseline → random token soup (`and and and…`)  
- 3 k run → “summary-shaped” sentences but off-topic  
- 8 k run → grammatically correct, often semantically close; still hallucinates details or swaps names/times  

---



### Key Insights
1. **More data → better summaries.**  
   - Loss dropped from 11 → 6 → 3.  
   - ROUGE-1 rose from ≈ 2 → 10 → 30.  
   - Qualitative outputs improved from incoherent noise to short, readable sentences.

2. **Architecture limits matter.**  
   - BERT2BERT isn’t pre-trained for generation; it struggles with factual accuracy and coherence.  
   - Models like **BART, T5, or Pegasus** would likely achieve higher ROUGE with less data.

3. **Human and metric evaluation align.**  
   - Quantitative gains mirror human-perceived quality jumps.

4. **Compute trade-offs.**  
   - The 8 k run required ~2 200 seconds eval runtime; manageable on a GPU, heavy on CPU.

---

##  Future Work
- Fine-tune **task-specific summarizers** (BART/T5) on SAMSum for comparison.  
- Add **faithfulness constraints** or factuality penalties to reduce hallucinations.  
- Explore **instruction-tuned LLMs** with few-shot prompting instead of full fine-tuning.  
- Automate evaluation with **semantic similarity** or **BERTScore**.

---

##  Reproducibility

### Environment
Install dependencies:
```bash
pip install -r requirements.txt
