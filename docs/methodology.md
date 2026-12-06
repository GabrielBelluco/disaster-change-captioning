# Research methodology

## Two Chg2Cap training stages

The preliminary run used 18,215 EBD pairs. It retained the selected checkpoint from epoch 14, with the smallest complete-validation loss of 2.9138828961593273. The EBD+xBD experiment used a separate training run initialized with ImageNet backbone weights. It selected epoch 19 by complete-validation loss (2.3534965327476103). The main run completed 25 epochs and stopped after six consecutive epochs without validation improvement. The training loss was token cross-entropy. Adam updated the attentive encoder and Transformer decoder while the shared ResNet-101 remained frozen. The saved training records describe caps, resume paths, batch size, random seed, validation policy and software versions. Compare the two variants only where their evaluated input IDs coincide.

## Official benchmark

The 988 official RSCC pairs came from 247 xBD scenes in 19 events. Chg2Cap used 256 × 256 RGB with greedy decoding up to 551 positions. The pretrained RSCCM and Qwen3B comparators received images in the same temporal order with 512 × 512 nominal inputs, their original shared news-style prompt, and greedy decoding of up to 512 new tokens. Neither was fine-tuned for this study. RSCCM split the model across GPU and CPU. Processor-specific resizing and tokenization remain recorded in the saved generation protocols.

BLEU-4 is corpus-level. ROUGE-L uses beta 1.2. METEOR uses NLTK defaults. ST5-SCS uses the absolute cosine cubed between normalized Sentence-T5-XXL embeddings in FP16. BERTScore F1 uses RoBERTa-large layer 17 in FP32, with no IDF or baseline rescaling. Repetition is one minus the fraction of distinct trigrams for captions with at least three words. Two empty RSCCM outputs remain in the denominator and receive zero semantic credit. Pair-level records and six-category aggregations are linked in [results](../results/README.md).

The exploratory post-hoc intervals pair models within scenes and resample scenes within each observed event. Corpus BLEU is recomputed for each bootstrap draw. These are 95% pointwise intervals conditional on the tested events and fixed configurations. They do not capture training-seed uncertainty or demonstrate geographical generalization.

## Brazil

An exploratory author review covers seven events and 49 pre/post Sentinel-2 crops, including controls. The 147 outputs were reviewed individually as faithful, partial, unfaithful or indeterminate, with an observation and rationale in Portuguese. These cases lack reference captions, so the analysis is qualitative. Source text is kept in English in both the machine-readable results and the gallery. Review of an added or missing claim depends on whether the change is visibly supported at the image's resolution.

## Study limitations

Automatically produced RSCC references can assert causes or damage that are ambiguous in imagery. The compared models have unequal pretraining and data exposure. Grouped splits reduce known leakage paths but do not establish independence across nearby scenes. Resolution, acquisition geometry, cloud, radiometry and registration limit inference. The Brazilian subset and its reviewer design support case analysis, and the results do not validate operational disaster or structural assessment.
