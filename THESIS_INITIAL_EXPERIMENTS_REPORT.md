# Initial Unimodal Emotion Recognition Experiments

## 1. Purpose

The first phase of the master's thesis established separate speech and text emotion recognition pipelines before multimodal fusion. The purpose was to:

1. implement reproducible unimodal baselines;
2. compare several neural architectures under consistent evaluation protocols;
3. select one reliable speech encoder and one reliable text encoder;
4. evaluate whether the selected recipes remain stable across held-out groups and random seeds;
5. use the selected unimodal encoders as the foundation for a later multimodal model.

The experiments were selected using validation unweighted average recall (UAR). Test metrics were recorded for final reporting, but were not used to choose hyperparameters. UAR was used as the primary metric because emotion datasets are class-imbalanced: unlike ordinary accuracy, UAR gives equal importance to the recall of every emotion class.

---

## 2. Speech Emotion Recognition

### 2.1 Task and datasets

The speech emotion recognition (SER) pipeline classifies emotions directly from audio. Two datasets were used:

| Dataset | Classes | Evaluation protocol |
| --- | --- | --- |
| IEMOCAP | angry, happy, sad, neutral | Leave-one-session-out evaluation across 5 sessions |
| Emo-DB | anger, boredom, disgust, fear, happiness, sadness, neutral | Leave-one-speaker-out evaluation across 10 speakers |

For IEMOCAP, the original `happy` and `excited` labels were merged into one `happy` class. This is a common four-class IEMOCAP setup and avoids an excessively sparse class distribution. For each held-out session or speaker, the held-out group was used as the test set. A stratified validation subset was taken from the remaining training data.

### 2.2 Audio preprocessing

All speech architectures used the same input representation:

- audio resampled to 16 kHz;
- 64-bin log-Mel spectrograms;
- 25 ms analysis windows (`n_fft = 400`, `win_length = 400`);
- 10 ms hop length (`hop_length = 160`);
- maximum chunk duration of 8 seconds;
- instance normalization;
- SpecAugment with time and frequency masking;
- balanced class weights during training;
- validation UAR for early stopping.

Keeping the preprocessing consistent made the comparison focus on model architecture rather than feature-engineering differences.

### 2.3 Compared speech architectures

Three architectures were implemented:

| Model | Description | Motivation |
| --- | --- | --- |
| CNN-LSTM | Convolutional feature extractor followed by an LSTM classifier | Establishes a conventional sequential SER baseline |
| CNN-BiLSTM-Attention | CNN front end, bidirectional LSTM, and attention pooling | Captures temporal context in both directions and emphasizes emotionally informative frames |
| CNN-Transformer | CNN front end followed by transformer encoder layers | Tests whether self-attention improves long-range temporal modeling |

### 2.4 Speech training stages

#### Stage S1: baseline architecture matrix

The first speech stage compared every model family on both datasets using seed `42`.

| Dataset | Models | Held-out groups | Runs |
| --- | ---: | ---: | ---: |
| IEMOCAP | 3 | 5 sessions | 15 |
| Emo-DB | 3 | 10 speakers | 30 |
| **Total** |  |  | **45** |

The goal was broad architecture selection. It would have been inefficient to tune every model extensively before identifying the strongest family.

#### Stage S2: narrow tuning of the strongest family

The CNN-BiLSTM-Attention model achieved the strongest validation UAR on both datasets, so only this architecture was tuned further. The sweep varied:

- learning rate: `0.001`, `0.0005`;
- classifier dropout: `0.2`, `0.3`, `0.4`.

The hidden size (`128`), number of Mel bins (`64`), and SpecAugment setting were kept fixed. This produced:

| Dataset | Hyperparameter combinations | Held-out groups | Runs |
| --- | ---: | ---: | ---: |
| IEMOCAP | 6 | 5 sessions | 30 |
| Emo-DB | 6 | 10 speakers | 60 |
| **Total** |  |  | **90** |

This was intentionally a narrow sweep. It tested high-impact optimization and regularization parameters while keeping computational cost manageable.

#### Stage S3: seed robustness check

The selected CNN-BiLSTM-Attention recipe was evaluated again using seeds `13`, `42`, and `123` across every held-out session or speaker:

| Dataset | Seeds | Held-out groups | Runs |
| --- | ---: | ---: | ---: |
| IEMOCAP | 3 | 5 sessions | 15 |
| Emo-DB | 3 | 10 speakers | 30 |
| **Total** |  |  | **45** |

The purpose was not further tuning. It was to measure whether the observed performance was stable and not an artifact of one initialization.

### 2.5 Speech baseline results

The following values are averages across held-out groups for seed `42`.

| Dataset | Model | Validation UAR | Test UAR | Test macro F1 |
| --- | --- | ---: | ---: | ---: |
| IEMOCAP | CNN-LSTM | 0.6677 | 0.5495 | 0.5252 |
| IEMOCAP | **CNN-BiLSTM-Attention** | **0.7127** | **0.6035** | **0.5737** |
| IEMOCAP | CNN-Transformer | 0.6675 | 0.5731 | 0.5430 |
| Emo-DB | CNN-LSTM | 0.7270 | 0.5420 | 0.5035 |
| Emo-DB | **CNN-BiLSTM-Attention** | **0.8440** | 0.6279 | 0.5863 |
| Emo-DB | CNN-Transformer | 0.8343 | **0.6509** | **0.6192** |

CNN-BiLSTM-Attention was selected because it had the best validation UAR on both datasets. The Emo-DB CNN-Transformer produced a slightly higher test UAR, but selecting it based on that value would use test information during model selection.

### 2.6 Speech tuning and robustness results

The narrow sweep did not improve on the original baseline recipe:

| Dataset | Best tuned setting | Validation UAR | Test UAR |
| --- | --- | ---: | ---: |
| IEMOCAP | learning rate `0.0005`, dropout `0.3` | 0.6969 | 0.5815 |
| Emo-DB | learning rate `0.001`, dropout `0.2` | 0.8363 | 0.5836 |

The original CNN-BiLSTM-Attention baseline was therefore retained as the more reliable recipe. Its multi-seed robustness results were:

| Dataset | Runs | Validation UAR | Test UAR | Test macro F1 | Test accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| IEMOCAP | 15 | 0.6926 | 0.5968 | 0.5662 | 0.5679 |
| Emo-DB | 30 | 0.8109 | 0.6179 | 0.5836 | 0.6292 |

### 2.7 Speech conclusion

The speech experiments indicate that CNN-BiLSTM-Attention is the most suitable audio encoder for the multimodal stage. The CNN layers extract local spectro-temporal patterns, the bidirectional LSTM models temporal evolution, and attention pooling emphasizes emotionally relevant frames. Its performance was consistently strong on both datasets and remained reasonably stable across seeds.

---

## 3. Text Emotion Recognition

### 3.1 Task and datasets

The text emotion recognition pipeline classifies emotions from utterance transcripts. It mirrors the speech pipeline structurally but replaces acoustic preprocessing with text tokenization.

| Dataset | Classes | Evaluation protocol |
| --- | --- | --- |
| IEMOCAP Text | angry, happy, sad, neutral | Session 5 during tuning; all 5 held-out sessions during final confirmation |
| MELD | anger, disgust, fear, joy, neutral, sadness, surprise | Official train/dev/test split |

The IEMOCAP Text loader joins the original emotion annotation files with utterance transcripts. As in the speech experiments, `excited` is mapped to `happy`. MELD retains its seven official emotion classes.

### 3.2 Compared text architectures

Three architectures were implemented:

| Model | Description | Motivation |
| --- | --- | --- |
| TextCNN | Trainable word embeddings followed by convolutional filters of sizes 3, 4, and 5 | Efficient baseline for local phrase patterns |
| EmoNet-BiLSTM | Trainable word embeddings, bidirectional LSTM, and additive attention | Models sequential context and emphasizes informative words |
| XLNet-BiGRU-Attention | Pretrained `xlnet-base-cased`, bidirectional GRU, and additive attention | Uses contextual pretrained representations while preserving task-specific sequence modeling |

The non-transformer models use a simple vocabulary-based tokenizer. XLNet uses the Hugging Face transformer tokenizer and pretrained encoder.

### 3.3 Text training stages

#### Stage T0: initial smoke experiments

Six initial runs were performed: one run for each model family on each dataset.

| Dataset | TextCNN validation UAR | EmoNet-BiLSTM validation UAR | XLNet-BiGRU-Attention validation UAR |
| --- | ---: | ---: | ---: |
| IEMOCAP Text | **0.6546** | 0.6256 | 0.5426 |
| MELD | 0.3698 | **0.3821** | 0.3359 |

These runs validated the end-to-end pipeline and exposed overfitting and class-imbalance behavior before launching larger sweeps. They were not treated as final comparisons because the architectures needed different optimization settings.

#### Stage T1: model-selection sweep

Each family was tuned on each dataset. IEMOCAP Text used Session 5 during this stage to keep the search affordable. MELD used its official split. The sweeps focused on:

- learning rate;
- weight decay;
- classifier dropout;
- label smoothing;
- architecture-specific capacity parameters;
- whether the XLNet encoder should be frozen.

Balanced class weights were used without simultaneously enabling a weighted sampler. Combining both methods can over-correct minority classes. XLNet used AdamW, which is better suited to transformer fine-tuning.

The current reproducible Stage T1 config defines 176 runs. The workspace contains 211 Stage T1 output folders because earlier search-grid iterations were also preserved; 210 of these folders contain complete validation and test metrics.

Best Stage T1 family result for each dataset:

| Dataset | Model | Validation UAR | Test UAR | Validation macro F1 | Test macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| IEMOCAP Text | TextCNN | 0.6772 | 0.6270 | 0.6657 | 0.5973 |
| IEMOCAP Text | EmoNet-BiLSTM | 0.6546 | 0.6085 | 0.6493 | 0.5959 |
| IEMOCAP Text | **XLNet-BiGRU-Attention** | **0.6958** | **0.6864** | **0.6967** | **0.6814** |
| MELD | TextCNN | 0.3892 | 0.3587 | 0.3493 | 0.3265 |
| MELD | EmoNet-BiLSTM | 0.4011 | 0.3725 | 0.3577 | 0.3300 |
| MELD | **XLNet-BiGRU-Attention** | **0.4663** | **0.4543** | **0.4573** | **0.4376** |

XLNet-BiGRU-Attention was the strongest text family on both datasets after appropriate fine-tuning.

#### Stage T2: narrow refinement and MELD imbalance probes

Stage T2 performed 76 complete runs. It refined the best region for each family and examined how class imbalance should be handled on MELD.

For IEMOCAP Text, the best XLNet setting was:

- learning rate: `0.00001`;
- weight decay: `0.001`;
- classifier dropout: `0.3`;
- maximum sequence length: `96`;
- unfrozen XLNet encoder;
- balanced class weights.

For MELD, the best XLNet setting was:

- learning rate: `0.000012`;
- weight decay: `0.001`;
- classifier dropout: `0.25`;
- maximum sequence length: `48`;
- unfrozen XLNet encoder;
- balanced class weights;
- label smoothing: `0.03`.

MELD balancing strategies were explicitly compared:

| MELD XLNet strategy | Best validation UAR | Validation macro F1 | Validation accuracy |
| --- | ---: | ---: | ---: |
| **Balanced loss** | **0.4758** | **0.4625** | 0.5780 |
| Weighted sampler only | 0.4611 | 0.4272 | 0.5113 |
| Mild square-root inverse-frequency weights | 0.4598 | 0.4561 | 0.5807 |
| Unweighted control | 0.4431 | 0.4459 | **0.5825** |

Balanced loss was selected because the thesis uses validation UAR as the primary criterion. Accuracy alone would favor majority classes too strongly on MELD.

#### Stage T3: final confirmation

Stage T3 performed 21 complete confirmation runs:

| Dataset or contender | Seeds | Held-out groups | Runs |
| --- | ---: | ---: | ---: |
| IEMOCAP Text XLNet | 3 | 5 sessions | 15 |
| MELD XLNet with balanced loss | 3 | Official split | 3 |
| MELD XLNet with mild weights | 3 | Official split | 3 |
| **Total** |  |  | **21** |

The final confirmation results were:

| Candidate | Runs | Validation UAR | Test UAR | Test macro F1 | Test accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| **IEMOCAP Text XLNet** | 15 | **0.7178** | **0.6830** | **0.6697** | **0.6697** |
| **MELD XLNet balanced loss** | 3 | **0.4545** | **0.4606** | 0.4266 | 0.5797 |
| MELD XLNet mild weights | 3 | 0.4515 | 0.4460 | **0.4312** | **0.5995** |

For MELD, the balanced-loss candidate remained the preferred model because it had the stronger mean validation UAR. The mild-weight model achieved higher test accuracy and macro F1, which is worth discussing as a trade-off, but it was not selected after observing test metrics.

### 3.4 Text conclusion

The text experiments indicate that XLNet-BiGRU-Attention is the best text encoder for the multimodal stage. Pretrained contextual representations substantially improved the tuned results over TextCNN and EmoNet-BiLSTM. The final confirmation stage also showed that the IEMOCAP Text model generalizes across held-out sessions and random seeds.

MELD remained the more difficult text dataset. Its seven-class distribution is strongly imbalanced, making UAR-based model selection and balanced loss especially important.

---

## 4. Selected Encoders for Multimodal Fusion

The unimodal experiments support the following multimodal starting point:

| Modality | Selected encoder | Reason |
| --- | --- | --- |
| Speech | CNN-BiLSTM-Attention | Strongest validation UAR across both speech datasets and stable multi-seed performance |
| Text | XLNet-BiGRU-Attention | Strongest tuned text architecture on both text datasets and robust IEMOCAP Text confirmation |

The multimodal stage should align speech segments with their corresponding transcripts and combine the learned audio and text representations before classification. A first fusion baseline can concatenate the two encoder embeddings and train a small classification head. More advanced experiments can then compare gated fusion, attention-based fusion, or late fusion.

To preserve the validity of the unimodal evaluation, multimodal splits should remain group-aware. For IEMOCAP, utterances from a held-out session must not appear in training. This prevents speaker and session leakage and allows the multimodal model to be compared fairly with the unimodal baselines.

---

## 5. Thesis-Ready Summary

Before implementing multimodal emotion recognition, separate speech and text classification pipelines were developed and evaluated. The speech pipeline used 64-bin log-Mel spectrograms and compared CNN-LSTM, CNN-BiLSTM-Attention, and CNN-Transformer models on IEMOCAP and Emo-DB. A baseline matrix was followed by a narrow hyperparameter sweep and a multi-seed robustness analysis. CNN-BiLSTM-Attention achieved the highest validation UAR on both speech datasets and was selected as the speech encoder.

The text pipeline used IEMOCAP transcripts and MELD utterances. TextCNN, EmoNet-BiLSTM, and XLNet-BiGRU-Attention models were evaluated through initial smoke runs, a model-selection sweep, a narrow refinement stage, and final confirmation runs. XLNet-BiGRU-Attention achieved the strongest validation UAR on both datasets. For MELD, several imbalance-handling strategies were compared, and balanced loss was selected because it produced the best validation UAR. These experiments establish reliable unimodal encoders for the next thesis stage: multimodal fusion of speech and text representations.

---

## 6. Reproducibility References

Speech experiment definitions:

- `configs/batch_baseline_matrix.yaml`
- `configs/batch_top_model_tuning.yaml`
- `configs/batch_final_seed_check.yaml`
- `outputs/candidate_leaderboard.csv`
- `outputs/comparison_summary.csv`

Text experiment definitions:

- `TextEmotionRecognition/configs/batch_first_run.yaml`
- `TextEmotionRecognition/configs/batch_top_model_tuning.yaml`
- `TextEmotionRecognition/configs/batch_winner_finetune.yaml`
- `TextEmotionRecognition/configs/batch_seed_confirmation.yaml`
- `TextEmotionRecognition/outputs/candidate_leaderboard.csv`
- `TextEmotionRecognition/outputs/comparison_summary.csv`

