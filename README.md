# 🔍 Custom RAG System with Evaluation Framework

## 📌 Overview

This project implements a Retrieval-Augmented Generation (RAG) system using a small domain-specific dataset on **History of Quantum Computing**. It retrieves relevant document chunks and generates answers using an LLM, followed by a structured evaluation.

---

## 📂 Dataset

* 6 domain-specific documents
* 7 question-answer pairs
* Focus: Quantum computing concepts, algorithms, and history

---

## ⚙️ RAG Pipeline

1. **Document Loading**

   * TextLoader for reading documents

2. **Chunking**

   * CharacterTextSplitter (chunk size: 200, overlap: 50)

3. **Embeddings**

   * Model: `all-MiniLM-L6-v2`

4. **Vector Store**

   * FAISS for similarity search

5. **Retriever**

   * Retrieves top relevant chunks

6. **LLM**

   * FLAN-T5 via HuggingFaceHub

---

## 📊 Evaluation Framework

### Quantitative Evaluation

* Metric: Cosine Similarity
* Compares generated answers with expected answers

### Qualitative Evaluation

Manual scoring based on:

* Correctness
* Completeness
* Clarity

---

## 📈 Sample Results

* Average similarity score: **0.75 – 0.80**

---

## ⚠️ Challenges

* Small dataset size
* Occasional hallucinations
* Retrieval inaccuracies

---

## 📚 Learnings

* Importance of good chunking strategy
* Retrieval quality impacts final output
* Combining quantitative + qualitative evaluation is essential

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python evaluation.py
```

---

## 🔑 Requirements

* Python 3.10+
* Hugging Face API Token

---

## 🚀 Future Improvements

* Use larger dataset
* Improve retrieval with re-ranking
* Add UI (Streamlit)
