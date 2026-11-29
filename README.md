# Kernels clássicos e quânticos em SVM: um estudo no diagnóstico de câncer de mama

Código do estudo dirigido da disciplina **Tecnologias Digitais Emergentes (2026.2)** do Programa de Pós-Graduação em Informática (PPGI) da Universidade Federal de Alagoas (UFAL), ministrada pelo Prof. Dr. Rafael de Amorim Silva.

**Pergunta:** um kernel quântico melhora a SVM na classificação de tumores de mama?

**Resposta:** nesta base, não. A SVM quântica (QSVM) empata com a SVM RBF, fica um tumor abaixo da SVM linear e leva mais de 30 vezes o tempo da RBF. Sem o ajuste da largura de banda α, ela memoriza o treino e deixa passar 17 dos 42 tumores malignos.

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

## Como rodar

Use Python 3.13. Num computador comum, sem hardware quântico, o script roda em menos de 1 minuto.

```bash
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
python qsvm_simples.py
```

A saída completa de uma execução está em [`saida_exemplo.txt`](saida_exemplo.txt).

## Resultados

Conjunto de teste: 114 amostras, sendo 42 malignas.

| Modelo | Atributos | Acurácia (%) | Sensibilidade (%) | FN | FP |
|---|---:|---:|---:|---:|---:|
| SVM RBF (referência) | 30 | 98,2 | 95,2 | 2 | 0 |
| SVM linear | 8 | 96,5 | 92,9 | 3 | 1 |
| SVM RBF | 8 | 95,6 | 90,5 | 4 | 1 |
| QSVM (ZZFeatureMap, α = 0,1) | 8 | 95,6 | 90,5 | 4 | 1 |

Efeito da largura de banda na QSVM (α = 0,1 foi escolhido pela validação cruzada):

| α | Acurácia (%) | Sensibilidade (%) | FN | Vetores de suporte |
|---|---:|---:|---:|---:|
| 0,1 | 95,6 | 90,5 | 4 | 91 de 455 (20%) |
| 0,25 | 91,2 | 83,3 | 7 | 146 de 455 (32%) |
| 0,5 | 87,7 | 81,0 | 8 | 336 de 455 (74%) |
| 1 (sem ajuste) | 84,2 | 59,5 | 17 | 415 de 455 (91%) |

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

## Limitações

- A simulação é ideal, sem ruído, o que representa o melhor caso para a QSVM.
- Há uma única divisão treino/teste. Com 114 amostras de teste, cada ponto percentual equivale a cerca de uma amostra.
- Foram testados um só mapa de atributos e 8 qubits.
- O menor α testado (0,1) foi o escolhido, então vale testar valores menores.

## Referências

- BORBA, J. S. de; MAZIERO, J. Modelo híbrido de método kernel para computadores quânticos. *Revista Brasileira de Física Tecnológica Aplicada*, v. 9, n. 1, p. 51-64, 2022. https://arxiv.org/abs/2410.23315
- FACELI, K.; LORENA, A. C.; GAMA, J.; ALMEIDA, T. A. de; CARVALHO, A. C. P. L. F. de. *Inteligência artificial*: uma abordagem de aprendizado de máquina. 2. ed. Rio de Janeiro: LTC, 2021.
- GOMES, N. D.; TOGNI, J.; RAMALHO, B. A. C.; LACERDA, K. J. C. C. de; FERREIRA, P. H. Introdução ao aprendizado de máquina quântico, suas aplicações e vantagens. *Revista Brasileira de Ensino de Física*, v. 46, e20240230, 2024. https://doi.org/10.1590/1806-9126-RBEF-2024-0230
- INSTITUTO NACIONAL DE CÂNCER (Brasil). *Estimativa 2026*: incidência de câncer no Brasil. Rio de Janeiro: INCA, 2026. https://www.gov.br/inca/pt-br/assuntos/cancer/numeros/estimativa
- MENDONÇA, S. et al. Dupla predição baseada em aprendizado de máquina para priorização de pacientes com câncer de mama no Sistema Único de Saúde. In: SEMISH, 53., 2026, Gramado. *Anais* [...]. Porto Alegre: SBC, 2026. https://sol.sbc.org.br/index.php/semish/article/view/43517

## Autor

Lucca Carnaúba Peixoto Rosário, mestrando do PPGI/UFAL.

O código contou com o apoio do assistente de IA Claude (Anthropic). O autor revisou todo o conteúdo e é responsável por ele.
