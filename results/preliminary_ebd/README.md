# Chg2Cap — teste reservado EBD

1.863 pares; época 14; geração greedy fixada antes do teste.

| Métrica | Valor |
|---|---:|
| BLEU-4 | 0.053550 |
| ROUGE-L | 0.224259 |
| METEOR-NLTK | 0.232099 |
| ST5-SCS (GPU FP16) | 0.757663 |
| BERTScore F1 (RoBERTa-large, layer 17) | 0.863411 |
| Repeated trigram fraction | 0.034916 |

Métricas textuais não comprovam correção visual nem generalização para eventos novos. METEOR usa NLTK, não Java. BERTScore é a métrica padrão de alinhamento de tokens, não a similaridade de embeddings médios do código RSCC. CIDEr-D e revisão visual permanecem não avaliados. Não ajustar o modelo com base neste teste.

- [meteor-test-best-v1.json](scores/meteor-test-best-v1.json)
- [st5-test-best-gpu-fp16-v1.json](scores/st5-test-best-gpu-fp16-v1.json)
  Textos truncados: 0.
- [bertscore-test-best-gpu-fp32-v1.json](scores/bertscore-test-best-gpu-fp32-v1.json)
  Textos truncados: 0.

## Comparação nos mesmos 1.824 pares EBD de validação

| Métrica | EBD, época 14 | EBD+xBD, época 19 |
| --- | ---: | ---: |
| BLEU-4 | 0.056149 | 0.043573 |
| ROUGE-L | 0.225265 | 0.199609 |
| METEOR-NLTK | 0.231101 | 0.201946 |
| ST5-SCS | 0.760968 | 0.681603 |
| BERTScore F1 | 0.863993 | 0.858067 |
| Trigramas repetidos | 3.7013% | 2.2011% |

Esta comparação reutiliza a validação que participou da seleção dos dois modelos. A tabela de teste acima tem 1.863 pares diferentes.
