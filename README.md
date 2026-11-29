# Kernels clássicos e quânticos em SVM: um estudo no diagnóstico de câncer de mama

[![CI](https://github.com/LuccaCPR1997/qsvm-cancer-mama/actions/workflows/ci.yml/badge.svg)](https://github.com/LuccaCPR1997/qsvm-cancer-mama/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![Qiskit 2.6.2](https://img.shields.io/badge/qiskit-2.6.2-6929C4)
[![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green)](LICENSE)

Código do estudo dirigido da disciplina **Tecnologias Digitais Emergentes (2026.2)** do Programa de Pós-Graduação em Informática (PPGI) da Universidade Federal de Alagoas (UFAL), ministrada pelo Prof. Dr. Rafael de Amorim Silva.

**Pergunta:** um kernel quântico melhora a SVM na classificação de tumores de mama?

**Resposta:** nesta base, não. A SVM quântica (QSVM) empata com a SVM RBF, fica um tumor abaixo da SVM linear e leva mais de 30 vezes o tempo da RBF. Sem o ajuste da largura de banda α, ela memoriza o treino e deixa passar 17 dos 42 tumores malignos.

📄 **Artigo completo:** [`docs/artigo.pdf`](docs/artigo.pdf)

## Sumário

- [O que o script faz](#o-que-o-script-faz)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como rodar](#como-rodar)
- [Testes e reprodutibilidade](#testes-e-reprodutibilidade)
- [Resultados](#resultados)
- [Figuras](#figuras)
- [Limitações e trabalhos futuros](#limitações-e-trabalhos-futuros)
- [Como citar](#como-citar)
- [Referências](#referências)

## O que o script faz

1. Carrega a base Breast Cancer Wisconsin (Diagnostic), que vem com o scikit-learn: 569 biópsias, 30 atributos, 212 malignas.
2. Divide os dados em 80% para treino e 20% para teste, de forma estratificada e com `random_state = 42`.
3. Padroniza os dados, aplica PCA com 8 componentes (um por qubit, 92,8% da variância) e reescala para ângulos em [0, π]. Tudo é ajustado só com o treino.
4. Compara três modelos com os mesmos 8 atributos, todos ajustados por validação cruzada de 5 partes:
   - SVM linear (grade de `C`);
   - SVM RBF (grade de `C` e `gamma`);
   - QSVM com o circuito `ZZFeatureMap` (8 qubits, `reps=2`, emaranhamento linear), com o kernel calculado por simulação exata (`FidelityStatevectorKernel`) e grade de `C` e da largura de banda `α ∈ {0,1; 0,25; 0,5; 1}`.
5. Como referência, treina também a SVM RBF com os 30 atributos originais.
6. Imprime as tabelas do artigo e salva as figuras em `figuras/`.

## Estrutura do repositório

```
qsvm-cancer-mama/
├── qsvm_simples.py           # script completo: dados, modelos, tabelas e figuras
├── requirements.txt          # dependências com versões fixadas
├── requirements-dev.txt      # dependências + pytest
├── saida_exemplo.txt         # saída de uma execução de referência
├── figuras/                  # figuras geradas pelo script (as mesmas do artigo)
├── tests/
│   └── test_resultados.py    # roda o script e confere os números do artigo
├── docs/
│   └── artigo.pdf            # artigo no formato ABNT
├── .github/workflows/ci.yml  # integração contínua (GitHub Actions)
├── CITATION.cff              # metadados para citação
└── LICENSE                   # licença MIT
```

## Como rodar

Use Python 3.13. Num computador comum, sem hardware quântico, o script roda em menos de 1 minuto.

```bash
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
python qsvm_simples.py
```

A saída completa de uma execução está em [`saida_exemplo.txt`](saida_exemplo.txt), e as figuras são salvas na pasta `figuras/` do diretório em que o script for executado.

Para mudar o número de qubits, as grades de hiperparâmetros ou a semente, edite as constantes no início do script (`N_QUBITS`, `GRADE_C`, `GRADE_GAMMA`, `GRADE_ALFA`, `SEMENTE`). O custo da simulação dobra a cada qubit a mais.

## Testes e reprodutibilidade

Todas as fontes de aleatoriedade estão fixadas (`random_state = 42`), e as versões das bibliotecas também. Com isso, as métricas saem idênticas às do artigo. Os testes rodam o script completo e conferem a Tabela 1 e a Tabela 2 (acurácia, sensibilidade, especificidade, precisão, F1, AUC, FN e FP), a variância do PCA, a composição do circuito, os sinais de memorização sem ajuste de α e a geração das figuras:

```bash
pip install -r requirements-dev.txt
pytest -v tests
```

O mesmo teste roda automaticamente no GitHub Actions a cada push e a cada pull request.

## Resultados

Conjunto de teste: 114 amostras, sendo 42 malignas. Valores em %, exceto a AUC. Sensibilidade e *recall* são a mesma métrica.

| Modelo | Atrib. | Acurácia | Sensibilidade | Especificidade | Precisão | F1 | AUC | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SVM RBF (referência) | 30 | 98,2 | 95,2 | 100,0 | 100,0 | 97,6 | 0,996 | 2 | 0 |
| SVM linear | 8 | 96,5 | 92,9 | 98,6 | 97,5 | 95,1 | 0,996 | 3 | 1 |
| SVM RBF | 8 | 95,6 | 90,5 | 98,6 | 97,4 | 93,8 | 0,997 | 4 | 1 |
| QSVM (ZZFeatureMap, α = 0,1) | 8 | 95,6 | 90,5 | 98,6 | 97,4 | 93,8 | 0,996 | 4 | 1 |

A AUC praticamente igual (0,996 a 0,997) mostra que os três modelos ordenam os casos quase da mesma forma. As diferenças aparecem só no limiar de decisão.

Efeito da largura de banda na QSVM (α = 0,1 foi escolhido pela validação cruzada):

| α | Acurácia | Sensibilidade | Especificidade | Precisão | F1 | AUC | FN | Vetores de suporte |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,1 | 95,6 | 90,5 | 98,6 | 97,4 | 93,8 | 0,996 | 4 | 91 de 455 (20%) |
| 0,25 | 91,2 | 83,3 | 95,8 | 92,1 | 87,5 | 0,979 | 7 | 146 de 455 (32%) |
| 0,5 | 87,7 | 81,0 | 91,7 | 85,0 | 82,9 | 0,953 | 8 | 336 de 455 (74%) |
| 1 (sem ajuste) | 84,2 | 59,5 | 98,6 | 96,2 | 73,5 | 0,906 | 17 | 415 de 455 (91%) |

Sem ajuste, a precisão (96,2%) e a especificidade (98,6%) parecem boas. Já a sensibilidade (59,5%) e o F1 (73,5%) mostram que o modelo deixa passar 17 cânceres. Por isso não basta olhar uma métrica só.

Comparação estatística (teste exato de McNemar no conjunto de teste):

| Comparação | b (A acerta, B erra) | c (A erra, B acerta) | p |
|---|---:|---:|---:|
| SVM linear × QSVM | 2 | 1 | 1,000 |
| SVM RBF × QSVM | 1 | 1 | 1,000 |
| SVM linear × SVM RBF | 1 | 0 | 1,000 |
| QSVM α = 0,1 × α = 1 | 16 | 3 | 0,004 |

Os kernels não diferem estatisticamente entre si. Já o ajuste de α faz diferença significativa.

Hiperparâmetros escolhidos pela validação cruzada: SVM linear com C = 1; SVM RBF com C = 10 e γ = 0,1; QSVM com α = 0,1 e C = 10; SVM RBF de referência (30 atributos) com C = 10 e γ = 0,01.

Outros números do estudo:

- **Validação cruzada:** a QSVM teve a menor acurácia média dos três modelos (95,4%).
- **Similaridade média entre amostras de treino diferentes:** 0,011 com α = 1 e 0,624 com α = 0,1. Nas 40 amostras da figura, os valores são 0,009 e 0,582.
- **Vetores de suporte das SVMs clássicas com 8 atributos:** 66 na RBF e 76 na linear.
- **Tamanho da matriz de kernel:** 103.285 pares de amostras no treino e 51.870 pares entre teste e treino, para cada α.
- **Tempo de ajuste no artigo:** 0,06 s (linear), 0,34 s (RBF) e 11,6 s (QSVM, com os 4 valores de α). Os tempos variam de máquina para máquina, mas as métricas não variam.

## Figuras

| Circuito ZZFeatureMap (3 qubits) | Matrizes de kernel | Matrizes de confusão |
|---|---|---|
| ![circuito](figuras/circuito_zzfeaturemap_3qubits.png) | ![kernel](figuras/matrizes_kernel.png) | ![confusão](figuras/matrizes_confusao.png) |

## Limitações e trabalhos futuros

- A simulação é ideal, sem ruído, o que representa o melhor caso para a QSVM.
- Há uma única divisão treino/teste. Com 114 amostras de teste, cada ponto percentual equivale a cerca de uma amostra.
- Foram testados um só mapa de atributos e 8 qubits.
- O menor α testado (0,1) foi o escolhido, então vale testar valores menores.

Cada limitação aponta um próximo passo: executar o kernel em hardware quântico real, repetir o experimento em várias divisões treino/teste, testar outros mapas de atributos com mais qubits e ampliar a grade de α.

## Como citar

Os metadados estão em [`CITATION.cff`](CITATION.cff). No GitHub, use o botão **Cite this repository**. Em formato ABNT:

> ROSÁRIO, Lucca Carnaúba Peixoto. **Kernels clássicos e quânticos em SVM**: um estudo no diagnóstico de câncer de mama. Maceió: PPGI/UFAL, 2026. Disponível em: https://github.com/LuccaCPR1997/qsvm-cancer-mama.

## Referências

- BORBA, J. S. de; MAZIERO, J. Modelo híbrido de método kernel para computadores quânticos. *Revista Brasileira de Física Tecnológica Aplicada*, v. 9, n. 1, p. 51-64, 2022. https://arxiv.org/abs/2410.23315
- BRASIL. Lei nº 12.732, de 22 de novembro de 2012. Dispõe sobre o primeiro tratamento de paciente com neoplasia maligna comprovada e estabelece prazo para seu início. *Diário Oficial da União*: seção 1, Brasília, DF, 23 nov. 2012. https://www.planalto.gov.br/ccivil_03/_ato2011-2014/2012/lei/L12732.htm
- FACELI, K.; LORENA, A. C.; GAMA, J.; ALMEIDA, T. A. de; CARVALHO, A. C. P. L. F. de. *Inteligência artificial*: uma abordagem de aprendizado de máquina. 2. ed. Rio de Janeiro: LTC, 2021.
- GOMES, N. D.; TOGNI, J.; RAMALHO, B. A. C.; LACERDA, K. J. C. C. de; FERREIRA, P. H. Introdução ao aprendizado de máquina quântico, suas aplicações e vantagens. *Revista Brasileira de Ensino de Física*, v. 46, e20240230, 2024. https://doi.org/10.1590/1806-9126-RBEF-2024-0230
- INSTITUTO NACIONAL DE CÂNCER (Brasil). *Estimativa 2026*: incidência de câncer no Brasil. Rio de Janeiro: INCA, 2026. https://www.gov.br/inca/pt-br/assuntos/cancer/numeros/estimativa
- MCNEMAR, Q. Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, v. 12, n. 2, p. 153-157, 1947. https://doi.org/10.1007/BF02295996
- MENDONÇA, S. et al. Dupla predição baseada em aprendizado de máquina para priorização de pacientes com câncer de mama no Sistema Único de Saúde. In: SEMISH, 53., 2026, Gramado. *Anais* [...]. Porto Alegre: SBC, 2026. https://sol.sbc.org.br/index.php/semish/article/view/43517

### Dados e software

- WOLBERG, W.; MANGASARIAN, O.; STREET, N.; STREET, W. *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository, 1993. https://doi.org/10.24432/C5DW2B
- JAVADI-ABHARI, A. et al. Quantum computing with Qiskit. *arXiv*, 2405.08810, 2024. https://doi.org/10.48550/arXiv.2405.08810
- PEDREGOSA, F. et al. Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, v. 12, p. 2825-2830, 2011.

## Autor

Lucca Carnaúba Peixoto Rosário, mestrando do PPGI/UFAL.

Distribuído sob a [licença MIT](LICENSE). O código contou com o apoio do assistente de IA Claude (Anthropic). O autor revisou todo o conteúdo e é responsável por ele.
