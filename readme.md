 # AUTOMATED RESEARCH PAPER CATEGORIZATION

This project provides an end-to-end pipeline for automated multi-label categorization of research papers using deep learning and NLP techniques. It leverages SciBERT and BiLSTM architectures, advanced data augmentation, and custom loss functions to address class imbalance and improve classification accuracy.

---

## Project Structure

- **Augmentation.ipynb**: Data augmentation using synonym replacement to increase dataset diversity.
- **Data_preprocessing.ipynb**: Cleans and preprocesses raw data, generates multi-label columns, and prepares text for modeling.
- **MODEL_TRAINING.ipynb**: Trains a multi-label classifier using SciBERT, with custom class weights and loss functions to handle imbalanced classes.
- **linear_layer_after_scibert.ipynb**: Experiments with additional linear layers and dropout after SciBERT for improved classification.
- **bilstm_scibert.ipynb**: Implements a BiLSTM layer after SciBERT for enhanced sequence modeling and custom distribution-balanced loss.
- **PREDICTION.ipynb**: Loads trained models and performs inference on test data, generating submission files.

---

## Workflow

### Data Preprocessing
- Load raw research paper data.
- Extract and encode multi-label categories.
- Clean and normalize text (lowercasing, punctuation removal, stopword filtering, domain-specific word removal).

### Data Augmentation
- Use `synonym_replacement` to generate augmented samples for minority classes.

### Model Training
- Train SciBERT-based multi-label classifiers (`MultiLabelSciBERT`, `MultiLabelSciBERTWithFCAndSoftmaxAndDropout`, `MultiLabelSciBERT` with BiLSTM).
- Apply custom class weights and distribution-balanced loss to address class imbalance.
- Save trained model weights for inference.

### Prediction & Submission
- Preprocess test data.
- Use trained models to predict categories for new papers.
- Format predictions for competition submission.

---

## Key Features

- **Multi-label Classification**: Supports papers belonging to multiple categories.
- **Class Imbalance Handling**: Uses custom class weights and distribution-balanced loss.
- **Advanced NLP**: SciBERT embeddings, BiLSTM, and additional linear layers.
- **Data Augmentation**: Synonym replacement for minority class upsampling.
- **Flexible Inference**: Easily switch between different trained models for prediction.

---

## How to Run

1. Prepare your data as shown in `Data_preprocessing.ipynb`.
2. Augment data using `Augmentation.ipynb` if needed.
3. Train models using `MODEL_TRAINING.ipynb`, `linear_layer_after_scibert.ipynb`, or `bilstm_scibert.ipynb`.
4. Run `PREDICTION.ipynb` to generate predictions and submission files.

---

## Dependencies

- Python 3.10+
- PyTorch, Transformers (HuggingFace)
- NLTK, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
- tqdm, bs4, emoji

---

## References

- [allenai/scibert_scivocab_uncased](https://huggingface.co/allenai/scibert_scivocab_uncased)
- Distribution-Balanced Loss for Multi-Label Classification

---

For details on each step, see the respective notebooks in this folder.