# Language-Detection
# Language Detection Using Machine Learning

A Natural Language Processing (NLP) project that identifies the language of a given text. It compares four classifiers with two feature extraction methods.

## Highlights

- 17 languages
- 10,337 text samples (10,267 after cleaning)
- Best model: **Multinomial Naive Bayes + Bag of Words**, with **98.05% test accuracy** and **98.44% macro F1**

## Supported Languages

Arabic, Danish, Dutch, English, French, German, Greek, Hindi, Italian, Kannada, Malayalam, Portuguese, Russian, Spanish, Swedish, Tamil, Turkish

> The dataset labels Portuguese as `Portugeese` and Swedish as `Sweedish`, so the model returns these spellings.

## Dataset

A CSV file (`Language Detection.csv`) with two columns: `Text` and `Language`. The classes are imbalanced: English has 1,385 samples, while Hindi has only 63.

## Workflow

1. **Data understanding:** shape, data types, missing values and duplicates
2. **EDA:** language distribution and text length
3. **Cleaning:** removed duplicates, numbers, punctuation and extra spaces, converted text to lowercase, and dropped empty rows
4. **Split:** 80% training and 20% testing, stratified (`random_state=42`)
5. **Feature extraction:** Bag of Words (`CountVectorizer`) and TF-IDF
6. **Modelling:** Naive Bayes, Logistic Regression, Linear SVC and Random Forest
7. **Evaluation:** accuracy, and macro-averaged precision, recall and F1
8. **Prediction:** a `predict_language()` function for new text

## Results (test set)

| Features | Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| BoW | **Naive Bayes** | **98.05%** | **99.03%** | **97.91%** | **98.44%** |
| BoW | Logistic Regression | 95.62% | 97.07% | 95.16% | 95.91% |
| BoW | Linear SVC | 95.76% | 96.29% | 95.90% | 95.72% |
| BoW | Random Forest | 92.36% | 94.92% | 91.93% | 92.40% |
| TF-IDF | Naive Bayes | 95.91% | 98.35% | 93.56% | 95.60% |
| TF-IDF | Logistic Regression | 95.72% | 97.30% | 94.59% | 95.68% |
| TF-IDF | Linear SVC | 97.37% | 98.11% | 97.41% | 97.68% |
| TF-IDF | Random Forest | 91.97% | 94.65% | 91.47% | 91.99% |

## Example

```python
predict_language("Bonjour, comment allez-vous?")   # French
predict_language("नमस्ते, आप कैसे हैं?")              # Hindi
```

## Tech Stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Google Colab

## How to Run

1. Open `Language_Detection_Project.ipynb` in Google Colab.
2. Upload `Language Detection.csv` to the top level of your Google Drive (`MyDrive`).
3. Select **Runtime → Run all** and allow Drive access.
4. In the last cell, type a sentence to detect its language.

To run it locally, install the libraries with `pip install -r requirements.txt jupyter`, remove the Google Drive mount cell, and change the CSV path to `Language Detection.csv`.

## Limitations

- Very short or mixed-language text may be predicted wrongly.
- Hindi has far fewer samples than other languages.
- The best model was chosen using the test set, so its score may be slightly optimistic.

## Future Improvements

- Character n-gram features for short text
- Cross-validation for model selection
- A Streamlit web app

## Author

**Sanskar Yadav**, BSc Data Science student
