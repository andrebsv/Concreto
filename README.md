# Classificação da resistência do concreto

Projeto da disciplina Análise de Dados e Probabilidade (CESUPA).

**Equipe:** Marco Matheus Ribeiro da Silva Vinagre, André Bispo Santos do Vale

**Pergunta:** dá pra prever a classe de resistência à compressão de um concreto só pelo traço (quantidade de cada material) e pela idade do ensaio?

## Dataset

- *Concrete Compressive Strength*, I-Cheng Yeh (1998), UCI Machine Learning Repository
- Fonte original: https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
- 1030 ensaios reais, 8 atributos de entrada (kg/m³ de cada material + idade em dias) e a resistência em MPa
- Variável alvo `classe`, criada a partir da resistência:
  - **Baixa**: < 20 MPa (abaixo do mínimo C20 da NBR 6118 para concreto estrutural)
  - **Média**: 20 a 40 MPa
  - **Alta**: >= 40 MPa

## Estrutura

```
dados/
  concrete_bruto.csv        dataset original
  concreto_tratado.csv      gerado por src/tratamento.py
  log_tratamento.csv        cada tratamento com a justificativa
  metricas_teste.csv        métricas dos 3 métodos no teste
  resumo_modelos.json       hiperparâmetros, seleção do Bayes, matrizes de confusão
src/
  tratamento.py             limpeza, outliers, engenharia de atributos
  bayes.py                  Naive Bayes implementado à mão (contagem + Laplace)
  modelos.py                treino/teste, KNN, Árvore de Decisão, métricas
docs/
  relatorio_tecnico.pdf
  declaracao_uso_ia.pdf
app.py                      dashboard (Streamlit)
```

## Como rodar

```
pip install -r requirements.txt
python src/tratamento.py
python src/modelos.py
streamlit run app.py
```

O dashboard abre em http://localhost:8501. No Windows, se o pip reclamar de ambiente gerenciado, use `uv pip install -r requirements.txt`.

## Métodos

| Método | Entradas | Observação |
|---|---|---|
| Teorema de Bayes (manual) | faixa de idade, faixa de água/aglomerante, faixa de cimento, faixa de escória | P(C), P(xi\|C) e P(C\|X) por contagem com Laplace (α = 1); atributos escolhidos por validação cruzada no treino; conferido contra o CategoricalNB do sklearn |
| KNN | 7 materiais + log(idade), padronizados | k e pesos escolhidos por validação cruzada |
| Árvore de Decisão | 7 materiais + log(idade) | profundidade e folha mínima por validação cruzada |

## Resultados no teste (25%, estratificado, semente 42)

| Método | Acurácia | F1 macro |
|---|---|---|
| Bayes (manual) | 0,786 | 0,766 |
| KNN | 0,887 | 0,894 |
| Árvore de Decisão | 0,887 | 0,894 |

## Dashboard

- **Seção 1 · Análise dos dados:** 8 gráficos, cada um com objetivo analítico e leitura, com filtros de idade, superplastificante e adições
- **Seção 2 · Classificação probabilística:** o usuário digita o traço e vê a probabilidade de cada classe pelo Bayes, a predição do KNN e da Árvore, a comparação visual e o cálculo do Bayes passo a passo
- **Tratamento dos dados:** cada etapa com o que foi feito e por quê
- **Desempenho dos modelos:** métricas, matrizes de confusão, seleção de atributos do Bayes e importâncias da árvore
