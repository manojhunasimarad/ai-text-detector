# Presentation Format V2
## Detection of AI-Generated Text Using Classical and Deep Learning Approaches

Slide 1: Title
- Detection of AI-Generated Text Using Classical and Deep Learning Approaches
- Group 4
- Manoj Hunasimarad, Abhijeet Manale, Mallesh Aditya, Tharun Kumar
- Mini Project Report
- March 26, 2026

Slide 2: Problem Context
- LLM-generated text is increasingly human-like.
- Harder to distinguish AI and human writing by manual reading.
- Major concerns: academic integrity, misinformation, and digital trust.

Slide 3: Objective
- Build reliable binary classifiers for AI vs human text detection.
- Compare classical ML and transformer-based approaches.
- Evaluate trade-off between accuracy and computational cost.

Slide 4: Research Questions
- Can TF-IDF + SVM provide a strong baseline?
- How does TF-IDF + XGBoost compare to TF-IDF + SVM?
- How much does fine-tuned BERT improve results?

Slide 5: Literature Snapshot
- Training-based detectors: CNN/LSTM, BERT, DeBERTa, LoRA variants.
- Zero-shot and perturbation-based detectors.
- Semantic retrieval and watermarking methods.
- Common challenges: paraphrasing robustness, cross-domain drift.

Slide 6: Research Gap
- Most studies compare limited model families in isolation.
- Less emphasis on fair, same-split comparison with practical constraints.
- Need a reproducible and accessible benchmark for student projects.

Slide 7: Dataset and Split
- AI vs Human labeled text dataset.
- Stratified subset: 500 samples.
- Split: 400 train and 100 test.
- Approximate test ratio: 60 human and 40 AI.

Slide 8: Preprocessing
- Lowercasing.
- Remove punctuation, special characters, and HTML artifacts.
- Whitespace normalization.
- Stopword removal for TF-IDF pipelines only.
- BERT keeps richer context through tokenizer.

Slide 9: Pipeline 1 (TF-IDF + SVM)
- TF-IDF vectorization with up to 5000 features.
- Linear SVM with probability output.
- Strength: strong performance on sparse lexical features.

Slide 10: Pipeline 2 (TF-IDF + XGBoost)
- Same TF-IDF representation.
- Sparse matrix converted to dense for XGBoost.
- Config: n_estimators=100, max_depth=6, learning_rate=0.1, eval_metric=logloss.

Slide 11: Pipeline 3 (Fine-Tuned BERT)
- Base model: bert-base-uncased.
- Uses [CLS] representation for sequence classification.
- Fine-tuned with AdamW and learning rate 2e-5.
- Highest contextual understanding among compared models.

Slide 12: Ensemble in Streamlit App
- Sentence-level probabilities from SVM, XGBoost, and BERT.
- Soft-voting formula:
- p_final = (p_svm + p_xgb + p_bert) / 3
- UI shows highlighted sentences and per-model scores.

Slide 13: Results
- TF-IDF + SVM: Accuracy 0.98, Precision 0.99, Recall 0.98, F1 0.98
- TF-IDF + XGBoost: Accuracy 0.95, Precision 0.95, Recall 0.94, F1 0.94
- Fine-tuned BERT: Accuracy 0.99, Precision 0.99, Recall 0.99, F1 0.99

Slide 14: Interpretation
- SVM is highly competitive and efficient.
- XGBoost is solid but slightly weaker on sparse TF-IDF space.
- BERT leads due to contextual semantic representation.

Slide 15: Limitations
- Small test set (100 samples).
- Possible distribution shift for unseen/newer LLMs.
- Overfitting risk for BERT on small data.
- Higher computational cost for transformer deployment.

Slide 16: Conclusion
- Best performance: Fine-tuned BERT.
- Best efficiency-performance balance: TF-IDF + SVM.
- Practical takeaway: choose model by deployment constraints.

Slide 17: Future Work
- Cross-dataset and cross-domain evaluation.
- Robustness to paraphrasing and adversarial rewriting.
- Short-text benchmark.
- Parameter-efficient tuning such as LoRA.

Slide 18: Demo and Q&A
- Demonstrate Streamlit app workflow.
- Show sentence-level color heatmap and scores.
- Q&A.

## Optional Visual Plan
- Add one architecture diagram per pipeline.
- Add one table slide for metrics.
- Add one screenshot of Streamlit output.
- Use consistent color coding: SVM blue, XGBoost orange, BERT green.
