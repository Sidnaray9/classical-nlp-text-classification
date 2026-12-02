# Classical NLP: Speaker Identification and Tweet Sentiment

Two text classification projects built with careful preprocessing, sparse features and linear models, each measured honestly with held-out data:
- **Who said it?** I identified which of 16 TV-drama characters spoke a held-out set of lines: 14 of 16 correct on the test set, mean rank 1.44 (chance is 8.5).
- **Tweet sentiment.** A linear SVM reached 0.880 weighted F1 on 6,708 held-out tweets, with each feature's contribution measured by 10-fold cross-validation.

![Validation mean rank for 16 speaker-identification settings](assets/speaker_id_grid.png)

## Why I built this
Before reaching for a transformer, it is worth knowing how far careful text processing and a linear model go, and which choices actually matter. These two projects answer that for two different questions: *whose* words are these (authorship), and *how* does the writer feel (sentiment). Both come from my MSc in AI. The original datasets are not redistributable, so the results below are from my original experiments; the code runs on any data in the same format.

---

## Part 1. Who said it? Speaker identification by vector-space retrieval

**Task.** Build one document per character from their first 300 lines of script. Then take each character's held-out document (up to 50 lines) and rank all 16 training documents by cosine similarity. The score is the rank of the true character (1 is perfect) and top-1 accuracy.

**What I did**
- **Compared five preprocessing pipelines:**
  - whitespace split;
  - lowercase, regex clean and NLTK tokenisation;
  - plus stopword, number and single-character removal;
  - plus WordNet lemmatisation;
  - stopword removal that keeps pronouns.
- **Features:** unigram counts, optionally adjacent bigrams. An end-of-line marker stops bigrams from spanning two separate lines.
- **Weighting:** raw counts, or sublinear TF-IDF with IDF fitted on the training documents only, so nothing leaks from held-out text.
- **Grid search** over 4 preprocessing variants x unigrams vs uni+bigrams x counts vs TF-IDF (16 settings) on validation, then one test run.
- **Error analysis:** for each character, the closest other character and the furthest one.

**Results** (16 characters; deterministic, so a single run)

| Setting | Data | Mean rank | Top-1 accuracy |
|---|---|---|---|
| Chance | | 8.5 | 1/16 |
| Best on validation: stopword removal, unigrams, sublinear TF-IDF | validation | **1.31** | **13/16** |
| Stopword removal, unigrams + bigrams, sublinear TF-IDF | validation | 1.38 | 12/16 |
| Stopword removal, unigrams + bigrams, sublinear TF-IDF | **test** | **1.44** | **14/16** |

- **TF-IDF weighting was the most consistent win.** Sublinear TF-IDF beat raw counts in all 8 matched pairs. Removing stopwords mattered next. Lemmatisation and bigrams did not help on documents this small.
- **Errors are between characters who share storylines.** On validation, JACK and OTHER were both matched to RONNIE, and SHIRLEY to STACEY: characters in the same plots use the same names, places and conflict vocabulary.
- **Note on the test run:** my final test run used the unigram + bigram setting, not the validation winner (a feature flag was not applied). I report what actually ran. The data cannot be redistributed, so I have not re-run the validation winner on test.

---

## Part 2. Tweet sentiment with a linear SVM

**Task.** Classify 33,540 English tweets as positive or negative.
- The first 80% (26,832) is the training split, the last 20% (6,708) the test split.
- All development used 10-fold cross-validation inside the training split. The test split was evaluated once, at the end.

**What I did**
- Started from whitespace tokens with binary features, then added one idea at a time and kept the cross-validated score for each step:
  - placeholders for links and @mentions;
  - word bigrams and character 3 to 5-grams;
  - negation scope: the 3 tokens after "not", "never", "don't" and so on become `NEG_<token>`;
  - squeezed letter repeats ("soooo" becomes "soo");
  - hashtag segmentation (`#NotHappy` gives "not", "happy");
  - emoji polarity tokens;
  - balanced class weights.
- Then switched binary features to sublinear TF-IDF and tuned the SVM's C.
- Error analysis on a validation fold: many false positives were sarcasm or negative news described in polite words (condolences, "not excited at all. No, really").

![Cross-validated F1 as each feature is added](assets/sentiment_ablation.png)

**Results**

| System | 10-fold CV weighted F1 (train) | Test weighted F1 | Test accuracy |
|---|---|---|---|
| Whitespace tokens, binary features, LinearSVC | 0.834 ± 0.005 | | |
| + all preprocessing and features (binary) | 0.866 ± 0.003 | | |
| + sublinear TF-IDF, balanced weights, C = 0.9 | **0.880 ± 0.003** | **0.880** | **0.880** |

On test, the negative class was harder (F1 0.827 on 2,325 tweets) than the positive class (F1 0.908 on 4,383). The largest single gains came from word bigrams (+1.2 points) and TF-IDF weighting (+1.4 points). Negation handling added 0.5, and hashtag, emoji and repeat handling together added about 0.15. The CV and test scores agree closely, which suggests the tuning did not overfit the folds. ± values are the s.d. across folds, not across seeds.

---

## Tech stack
Python, scikit-learn (DictVectorizer, TfidfTransformer, LinearSVC), NLTK (tokeniser, stopwords, WordNet), NumPy, pandas, matplotlib, pytest

## How to run
```bash
git clone https://github.com/Sidnaray9/classical-nlp-text-classification.git
cd classical-nlp-text-classification
pip install -r requirements.txt
pytest -q          # tests on small synthetic data

# Speaker identification: tab-separated files with columns Character_name and Line
python scripts/run_speaker_id.py --train train.tsv --heldout val.tsv                  # 16-setting grid
python scripts/run_speaker_id.py --train train.tsv --heldout test.tsv --final         # best setting

# Sentiment: tab-separated rows of id, label, text
python scripts/run_sentiment.py --data tweets.tsv --ablation --final-test
```
See `data/README.md` for the expected formats and public datasets to try.

## Project structure
```
src/textclf/speaker_id.py    character documents, 5 preprocessors, features, retrieval, rank evaluation, grid
src/textclf/sentiment.py     tweet preprocessing, features, LinearSVC pipeline, cross-validation, ablation
scripts/                     command-line runs for both tasks
results/                     original numbers (JSON) behind the tables above
assets/                      charts
tests/                       synthetic-data tests
```

## What I'd do next
- Re-run speaker identification on a public speaker-labelled corpus (for example TV transcripts with speaker tags). Add sentence-embedding character vectors, and report mean ± std over 5 random splits.
- Re-run the sentiment pipeline on a public benchmark (for example the TweetEval sentiment task, positive and negative only) and compare against a fine-tuned DistilBERT.
- For sentiment, target the sarcasm and polite-negative cases that dominate the errors.

## Acknowledgements
Libraries: [scikit-learn](https://scikit-learn.org/), [NLTK](https://www.nltk.org/) (Punkt tokeniser, stopword list, WordNet lemmatiser; WordNet, Princeton University), NumPy, pandas, matplotlib. The speaker-identification data were TV drama scripts and the sentiment data an English tweet corpus, both provided for study and not redistributed here.

## License
MIT

---
Built by Sid Narayanan · [LinkedIn](https://www.linkedin.com/in/siddharth-narayanan-19b86722a/) · [GitHub](https://github.com/Sidnaray9)
