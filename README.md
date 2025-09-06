# Mercari Price Prediction with ML + LLM (Fine-tuned LLaMA)

This project implements an **end-to-end pipeline** for predicting product prices on the **Mercari** dataset.  
It combines **traditional ML models** (Ridge, SGD) with a **fine-tuned LLaMA LLM** using a **stacking ensemble**.

---

## 📊 Dataset
We use the [Mercari Price Suggestion Challenge dataset](https://www.kaggle.com/c/mercari-price-suggestion-challenge).  
From the dataset we use:
- `title` → product title  
- `description` → product description  
- `price` → actual target price  

---

## ⚙️ Pipeline

1. **Preprocessing**  
   - Text cleaning (`basic_clean`).  
   - Concatenation of title + description into a single feature text.  

2. **Base Models**  
   - **Ridge Regression** with TF-IDF features.  
   - **SGD Regressor** with TF-IDF features.  
   - **LLaMA 3.2 1B** (LoRA fine-tuned on 5k Mercari samples).  
     - Fine-tuned model is available on Hugging Face Hub:  
       👉 [`Paris7vog/llama1b-mercari-finetuned-5k`](https://huggingface.co/Paris7vog/llama1b-mercari-finetuned-5k)

   ⚠️ Note: Fine-tuning was performed on a **small subset (5k rows)**, so the LLM predictions are not production-grade but serve as a demonstration.

3. **Ensemble Learning (Stacking)**  
   - Split dataset into Train / Validation / Test (60/20/20).  
   - Generate predictions from Ridge, SGD, and Fine-tuned LLM on the validation set.  
   - Train a **Linear Regression meta-model** to learn weights (`ridge`, `sgd`, `llm`).  
   - Final ensemble prediction is a weighted average of the three models.

4. **Evaluation**  
   - Compute **RMSE** and **MAE** for each base model and the ensemble.  
   - Save results into `ensemble_weights.json`.

---

## 🚀 Fine-tuning LLaMA
Fine-tuning was done using **LoRA** (parameter-efficient fine-tuning) on a subset of 5k Mercari samples.  
- Base model: `meta-llama/Llama-3.2-1B`  
- Frameworks: `transformers`, `peft`, `datasets`, `torch`  
- Trainable parameters: ~0.07% of total model size  

The fine-tuned model and tokenizer were pushed to Hugging Face Hub:  
```python
model.push_to_hub("Paris7vog/llama1b-mercari-finetuned-5k")
tokenizer.push_to_hub("Paris7vog/llama1b-mercari-finetuned-5k")

