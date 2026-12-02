# Roman Urdu sentiment benchmark

The evaluation used 300 held-out comments from the UCI Roman Urdu Data Set and a separate 30-item challenge set of Urdu–English examples written for this project. Both sets are balanced across three labels. The UCI archive contained 20,229 rows. Cleaning corrected one mistyped label and excluded 167 unusable rows, 532 repeat rows, and 154 rows from groups with contradictory labels. The remaining 19,376 rows yielded 19,076 training records and 300 test records. [UCI Roman Urdu Data Set](https://doi.org/10.24432/C58325)

## Model comparison

| Model | UCI accuracy | UCI macro-F1 | Challenge accuracy | Challenge macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Extended lexicon | 35.7% | 0.231 | 66.7% | 0.654 |
| Spark MLlib TF-IDF + logistic regression | 53.7% | 0.531 | 30.0% | 0.296 |
| Multilingual XLM-R, quantized ONNX | 47.7% | 0.463 | 80.0% | 0.801 |

Macro-F1 gives each label equal weight. A classifier that predicts neutral on every item would reach 33.3% accuracy and 0.167 macro-F1 on either split. Spark performed best on the held-out UCI comments. XLM-R performed best on the authored challenge.

## Where the models struggled

The lexicon predicted neutral on 281 of 300 UCI comments. It correctly labeled 97 of 100 neutral comments, 4 of 100 negative comments, and 6 of 100 positive comments. Its most frequent errors were negative → neutral (93) and positive → neutral (91). The lexicon defaults to neutral when its rules return a zero score.

Spark had the highest UCI macro-F1 and correctly labeled 18 of the 27 comments flagged as possibly code-switched. It still labeled 46 positive and 38 negative UCI comments as neutral. On the authored challenge, it scored below the all-neutral baseline in accuracy and missed every contrast example. The challenge's product and service scenarios may differ from the phrasing Spark learned on the corpus.

XLM-R correctly labeled 69 of 100 negative UCI comments, the highest negative recall of the three models. It labeled 49 neutral and 39 positive UCI comments as negative. It correctly classified six of seven challenge examples with implicit sentiment. All three models missed both sarcastic challenge examples.

| Set | Error slice | Items | Lexicon errors | Spark errors | XLM-R errors |
| --- | --- | ---: | ---: | ---: | ---: |
| UCI | Spelling variants | 39 | 27 | 19 | 16 |
| UCI | Negation | 56 | 36 | 33 | 28 |
| UCI | Contrast | 8 | 8 | 5 | 6 |
| UCI | Possible code-switching | 27 | 20 | 9 | 15 |
| Challenge | Code-switching | 30 | 10 | 21 | 6 |
| Challenge | Spelling variants | 4 | 0 | 2 | 0 |
| Challenge | Negation | 7 | 2 | 4 | 2 |
| Challenge | Contrast | 6 | 3 | 6 | 2 |
| Challenge | Implicit sentiment | 7 | 7 | 5 | 1 |
| Challenge | Sarcasm | 2 | 2 | 2 | 2 |
| Challenge | Mixed polarity | 2 | 1 | 2 | 2 |

UCI slices use surface cues and can overlap. The possible code-switching slice can include loanwords. The challenge examples were assigned tags during authoring. Several slices have too few items for a general performance claim.

| Challenge case | Gold | Lexicon | Spark | XLM-R | Reading |
| --- | --- | --- | --- | --- | --- |
| 007. “Support ne aadhi raat ko bhi mera issue solve kar diya.” | Positive | Neutral | Positive | Positive | The quick resolution conveys praise through a favorable outcome. |
| 012. “Support walon ne reply tak nahi diya, teen din ho gaye.” | Negative | Neutral | Negative | Negative | The lack of a reply signals dissatisfaction. The lexicon needs a scored term near the negator. |
| 013. “Kya great service hai, package sirf teen haftay late aaya.” | Negative | Positive | Positive | Positive | The late delivery makes the literal praise sarcastic. |
| 016. “The shoes look nice lekin sole pehle din toot gaya.” | Negative | Positive | Neutral | Negative | The first clause praises appearance. The second describes a more serious failure. |
| 027. “Sound achhi hai lekin fit kharab hai, dono barabar matter karte hain.” | Neutral | Negative | Negative | Negative | The final clause explicitly gives equal weight to the praise and criticism. |

The 30 examples target known language patterns and supply class labels by design. Their scores describe this small challenge set. Human labeling agreement remains pending two independently completed annotation sheets.

## Live stream check

The local Apache Kafka broker received three new messages. The worker produced positive for “Delivery bht fast thi.”, negative for “Picture quality achi nahi hai.”, and neutral for “Meeting 3 baje hai.” Each output kept its original event ID. A fourth, malformed message went to the invalid-message topic. The recorded events are in `artifacts/kafka-smoke.json`.
