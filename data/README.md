# Data

Neither original dataset is included: both were provided for study and cannot be redistributed. The code runs on any data in the same format.

## Speaker identification
Tab-separated files with a header row and at least the columns `Character_name` and `Line` (one spoken line per row). The original experiment used TV drama scripts with 16 recurring characters (including an `OTHER` class) and separate train, validation and test files. By default the code uses the first 300 lines per character from the training file and the first 50 from the held-out file.

Public alternatives with speaker labels: TV-show transcript corpora such as the Friends transcripts from the EmoryNLP Character Mining project (check its licence before use).

## Tweet sentiment
A tab-separated file with no header, one tweet per row: `id <TAB> label <TAB> text`, with labels `positive` / `negative`. The original corpus had 33,540 English tweets. The first 80% is used for training and cross-validation, the last 20% for the single test run.

Public alternative: [TweetEval](https://github.com/cardiffnlp/tweeteval) sentiment, keeping only the positive and negative labels.
