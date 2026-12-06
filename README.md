# disaster-change-captioning

[English version](README.en.md)

Material complementar do Trabalho de Conclusão de Curso *Geração de Legendas de Mudança em Cenários de Desastres Naturais a partir de Imagens Bitemporais de Sensoriamento Remoto com Transformer* (Ciência da Computação, Universidade Federal de Itajubá, 2026).

O trabalho adaptou o [Chg2Cap](https://github.com/ShizhenChang/Chg2Cap), de Chang e Ghamisi, para descrever em inglês as mudanças entre duas imagens de satélite de uma área atingida por um desastre natural. As legendas do Chg2Cap foram comparadas às de dois modelos de visão e linguagem, o RSCCM e o Qwen2.5-VL-3B-Instruct, no teste oficial do conjunto RSCC. Depois, as legendas dos três modelos foram confrontadas com imagens Sentinel-2 de sete casos brasileiros.

| Antes | Depois |
| --- | --- |
| ![Antes, Eldorado do Sul](examples/brazilian_cases/pairs/rs2024-r2c3-before.png) | ![Depois, Eldorado do Sul](examples/brazilian_cases/pairs/rs2024-r2c3-after.png) |

*Eldorado do Sul (RS), par `rs2024-r2c3`. Contém dados modificados do Copernicus Sentinel de 2024.*

**Legenda do Chg2Cap (época 19):** “Earthquake-induced ground fissures evident , with dense tree cover reduced to sparse remnants , residential structures show partial collapses and wall fractures , while surrounding vegetation shows widespread soil displacement , and altered terrain contours”

O par mostra uma inundação, mas o modelo atribui a mudança a um terremoto e afirma danos estruturais que a resolução de 10 m não permite verificar. A [galeria completa dos casos brasileiros](examples/brazilian_cases/index.html) reúne as 147 legendas avaliadas.

## Resultados no teste oficial

São 988 pares do teste oficial do RSCC, de 247 cenas e 19 eventos. As métricas textuais estão na escala de 0 a 1, e a repetição de trigramas, em porcentagem.

| Modelo | BLEU-4 | ROUGE-L | METEOR | ST5-SCS | BERTScore F1 | Trigramas repetidos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chg2Cap, época 19 | 0,065072 | 0,219211 | 0,253726 | 0,678558 | 0,869444 | 1,1098% |
| RSCCM | 0,016546 | 0,151255 | 0,143044 | 0,557064 | 0,856337 | 0,0653% |
| Qwen2.5-VL-3B-Instruct | 0,005473 | 0,138828 | 0,134298 | 0,462069 | 0,843676 | 0,7643% |

Nos casos brasileiros, a avaliação qualitativa classificou como fiéis 11 legendas do Chg2Cap, 18 do RSCCM e uma do Qwen, entre 49 pares. A maior similaridade com as referências não garante fidelidade às imagens.

## Onde está cada parte do TCC

| No TCC | No repositório |
| --- | --- |
| Divisão dos dados em treino, validação e teste (Seção 3.2) | [`data/splits`](data/splits) e o [guia dos dados](data/README.md) |
| Configurações dos experimentos (Seções 3.3 a 3.8) | [`configs`](configs) e [`configs/recorded`](configs/recorded) |
| Curva de perda do treinamento, 25 épocas (Figura 3) | [`results/official_test/history.json`](results/official_test/history.json) |
| Experimento preliminar com EBD | [`results/preliminary_ebd`](results/preliminary_ebd) |
| Comparação oficial, categorias e intervalos | [`results/official_test`](results/official_test) e o [resumo dos resultados](results/README.md) |
| Legendas integrais dos três modelos | `predictions.json` em [`results/official_test`](results/official_test), no inglês original |
| Exemplos do teste oficial (Figuras 4 a 7) | [`examples/official_test`](examples/official_test/index.html) |
| Fichas dos casos brasileiros | [`results/brazilian_cases/assessment.json`](results/brazilian_cases/assessment.json), com classe e comentário em português |
| Imagens e metadados dos casos brasileiros (Figura 8) | [`examples/brazilian_cases`](examples/brazilian_cases) |
| Contagem de expressões nas legendas brasileiras | [`results/brazilian_cases`](results/brazilian_cases) |

## Organização das pastas

| Pasta | Conteúdo |
| --- | --- |
| `model/`, `eval_func/` | Arquitetura do Chg2Cap e cálculo de BLEU e ROUGE, herdados do repositório original |
| `data/` | Leitura do RSCC e divisões dos dados |
| `captioning/` | Preparação dos dados, treinamento, avaliação, geração com RSCCM e Qwen e métricas METEOR, ST5-SCS e BERTScore |
| `results/` | Legendas, métricas, intervalos e fichas |
| `examples/` | Imagens dos casos brasileiros e galerias para leitura |
| `configs/` | Configurações e dependências de cada etapa |
| `docs/` | Metodologia, reprodução, ficha do modelo e licenças |
| `scripts/`, `tests/`, `checkpoints/` | Reprodução dos intervalos, testes e somas de verificação dos pesos |

O código e a documentação técnica estão em inglês, como no repositório original. As fichas de avaliação estão em português.

## Gerar uma legenda

Em Linux, com Python 3.12, para executar no processador:

```bash
python3.12 -m venv .venv/inference
source .venv/inference/bin/activate
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python predict.py \
  --before examples/brazilian_cases/pairs/rs2024-r2c3-before.png \
  --after examples/brazilian_cases/pairs/rs2024-r2c3-after.png \
  --checkpoint checkpoints/ep19/best.pth \
  --device cpu
```

Os pesos do modelo não fazem parte do repositório. O arquivo [`checkpoints/README.md`](checkpoints/README.md) descreve os arquivos e suas somas SHA-256. As duas imagens devem ser RGB, da mesma área, alinhadas e em ordem cronológica. O [guia de reprodução](docs/reproduction.md) explica o treinamento, a avaliação e os ambientes usados em cada etapa.

## Citação e direitos

Para citar este trabalho, use o [CITATION.cff](CITATION.cff). A arquitetura deve ser citada como Shizhen Chang e Pedram Ghamisi, *Changes to Captions: An Attentive Network for Remote Sensing Change Captioning*, DOI [10.1109/TIP.2023.3328224](https://doi.org/10.1109/TIP.2023.3328224). O conjunto RSCC deve ser citado como Chen et al., [RSCC](https://arxiv.org/abs/2509.01907). As condições de uso de cada componente estão em [licenças e créditos](docs/licenses.md).
