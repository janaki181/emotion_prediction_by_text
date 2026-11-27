# NLP Emotion Predictor

This project classifies emotion from text. It contains a scikit-learn training pipeline and a Streamlit web app for making predictions. An older notebook also explores a neural network approach with TensorFlow/Keras.

## Technologies

- **Python** runs the training and application code.
- **scikit-learn** provides `TfidfVectorizer`, Logistic Regression, `Pipeline`, `GridSearchCV`, data splitting, and evaluation metrics.
- **joblib** saves the fitted model pipeline and loads it in the app.
- **Streamlit** provides the interactive web interface.
- **TensorFlow/Keras** is used by the exploratory `NLP.ipynb` LSTM work and the separate `compressmodel.py` pruning example. These are not required for the current TF-IDF Streamlit app.

## What the methods do

### TF-IDF: converting words to numbers

The classifier needs numeric inputs, so `TfidfVectorizer` builds a vocabulary from the training text and converts every example into a vector. TF-IDF means **Term Frequency–Inverse Document Frequency**. Term frequency gives weight to a word based on how much it occurs in one example. Inverse document frequency lowers the weight of words that occur in many examples. In practice, a word that helps distinguish one text from the rest gets more influence than a word that appears everywhere.

The trainer tests single words (**unigrams**) and adjacent two-word phrases (**bigrams**). For example, the unigram `happy` is one feature, while the bigram `not happy` is another. Bigrams preserve a little word order and can help with short phrases. TF-IDF is fast and works well with linear classifiers, but it does not understand meaning like a person: different synonyms usually become separate features, and longer context can be missed.

### Logistic Regression: choosing an emotion

Despite its name, Logistic Regression is a classification method. It learns a weight for every TF-IDF feature and emotion class. At prediction time it combines the active word/phrase weights into a score for each class and converts those scores into class probabilities. The class with the strongest score is the main prediction. It is commonly used for text because sparse word vectors can contain many features, and the model is relatively fast to train and run.

The training code puts vectorizer and classifier into a scikit-learn `Pipeline`, so the same feature conversion and prediction steps stay together when the model is saved. The app loads this whole pipeline rather than rebuilding the vocabulary itself.

### Training choices and evaluation

The script cleans each line, removes duplicate cleaned texts, and creates a stratified split: 80% for model selection and fitting, 20% held aside for validation. Stratification keeps the emotion proportions similar in both partitions. A three-fold cross-validation search tries two n-gram ranges, four Logistic Regression regularization strengths (`C`), and two class-weight options. Regularization controls how strongly large feature weights are discouraged; class weighting can give less frequent emotion classes more influence.

The search selects settings by **macro F1**, which calculates F1 for every class and averages them equally. This is useful when emotion counts are imbalanced. The script then reports held-out accuracy, macro F1, and a per-class precision/recall/F1 report. Accuracy is the overall share of correct labels. Precision measures how often a predicted class is correct; recall measures how much of that class the model finds; F1 balances precision and recall. After validation, the selected configuration is trained again on all examples in `train.txt` and saved for use by the app.

### Other model approach in the notebook

The exploratory `NLP.ipynb` notebook uses an **LSTM** neural network, a type of recurrent network that processes tokens in sequence and carries information from earlier words forward. It first tokenizes words into integer IDs, pads sequences to a common length, and uses an **embedding** layer to learn a dense numeric representation for each token. A flattening and dense neural network then maps those representations to emotion scores. This approach can use sequence order, unlike the bag-of-words TF-IDF representation, but needs more setup and training. It is an experiment and is not used by `ui.py`.

In the parent project notebooks, additional classic classifiers are explored: **SVM** finds class-separating boundaries (the notebook tests linear and RBF kernels), and **Random Forest** combines the votes of many decision trees. Those are notebook experiments; the current `NLP/train_model.py` trains Logistic Regression only.

## Training and prediction flow

1. `train_model.py` reads `train.txt`. Each non-empty record should contain text and its emotion label separated by a final semicolon, for example `I feel great today;joy`.
2. Text is lowercased, non-alphanumeric characters are replaced with spaces, and repeated whitespace is collapsed. Duplicate cleaned text is removed to reduce train/validation leakage.
3. The examples are split into a stratified 80% training partition and 20% validation partition. A TF-IDF vectorizer converts words and word pairs into numeric features. Logistic Regression learns to map those features to emotion labels.
4. Three-fold `GridSearchCV` evaluates combinations of unigram/bigram settings, regularization strength, and class weighting with macro F1. The selected settings are evaluated on the held-out split; accuracy, macro F1, and per-class precision/recall are printed.
5. The selected pipeline is refit using all available labeled examples and saved as `emotion_tfidf_model.joblib`.
6. `ui.py` loads that file, applies matching text cleanup to user input, and uses the pipeline's class probabilities to show the most likely emotion. A slider filters the probability table.

## Setup

From this directory, create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Train the model

```bash
python train_model.py
```

Training can take a while because it searches multiple configurations with cross-validation. The input `train.txt` is included in this repository. Training writes `emotion_tfidf_model.joblib` in this directory.

## Start the web app

```bash
streamlit run ui.py
```

Use the local URL printed by Streamlit. Enter a sentence and choose **Predict emotion**. The app reports the leading class and displays non-zero class probabilities above the selected threshold. If the model file is absent, run the training command first.

## Files

- `train_model.py`: data loading, text cleanup, model selection, evaluation, and export.
- `ui.py`: Streamlit application and prediction display.
- `requirements.txt`: dependencies for the current scikit-learn and Streamlit app.
- `train.txt`: labeled training records in `text;label` format.
- `test.txt`, `val.txt`: additional text datasets; the current training script uses `train.txt` only.
- `NLP.ipynb`: exploratory notebook, including a TensorFlow/Keras embedding and dense neural network experiment.
- `compressmodel.py`: separate example of pruning a saved Keras LSTM model; it requires TensorFlow and TensorFlow Model Optimization, which are not in the app requirements.

The root repository README describes the spreadsheet-based notebook experiments in the parent project.
