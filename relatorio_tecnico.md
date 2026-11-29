# Relatório Técnico: Classificação da Resistência do Concreto

**Disciplina:** Análise de Dados e Probabilidade (Probabilidade e Estatística Experimental) · CESUPA

**Equipe:** Marco Matheus Ribeiro da Silva Vinagre · André Bispo Santos do Vale

**Repositório:** (inserir link do GitHub)

**Dataset:** Concrete Compressive Strength, I-Cheng Yeh (1998), UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength

## 1. Descrição do dataset

O dataset reúne 1030 ensaios reais de laboratório de resistência à compressão de concreto, publicados por I-Cheng Yeh (Universidade Chung-Hua, Taiwan) e disponibilizados no repositório da UCI. Cada linha é um corpo de prova: o traço do concreto (quanto foi usado de cada material, em kg por m³) e a idade em que ele foi rompido.

São 9 atributos, todos numéricos:

| Atributo | Unidade | Tipo |
|---|---|---|
| Cimento | kg/m³ | quantitativo contínuo |
| Escória de alto-forno | kg/m³ | quantitativo contínuo |
| Cinza volante | kg/m³ | quantitativo contínuo |
| Água | kg/m³ | quantitativo contínuo |
| Superplastificante | kg/m³ | quantitativo contínuo |
| Agregado graúdo | kg/m³ | quantitativo contínuo |
| Agregado miúdo | kg/m³ | quantitativo contínuo |
| Idade | dias (1 a 365) | quantitativo discreto |
| Resistência à compressão | MPa | quantitativo contínuo |

**Variável alvo.** O dataset não tem uma variável categórica pronta, então criamos a variável `classe` a partir da resistência:

- **Baixa:** menos de 20 MPa. É o limite abaixo do qual o concreto não pode ser usado em estrutura (classe mínima C20 da NBR 6118).
- **Média:** de 20 a 40 MPa, a faixa do concreto estrutural comum (C20 a C35).
- **Alta:** 40 MPa ou mais, concretos de maior desempenho.

Escolhemos cortes com significado de engenharia em vez de dividir em três partes iguais, para que cada classe represente uma decisão real ("serve ou não para estrutura").

**Variáveis preditoras.** Para o Bayes: faixa de idade, faixa da relação água/aglomerante, faixa de cimento e faixa de escória. Para o KNN e a Árvore de Decisão: os 7 materiais e o log da idade.

## 2. Justificativa da escolha

- **Dados reais:** são ensaios de laboratório, não dados gerados.
- **Precisa de tratamento:** tem duplicatas, registros contraditórios (mesmo traço com resultados diferentes), zeros que parecem dado faltando mas não são, outliers e uma variável muito assimétrica (idade).
- **Tem variáveis quantitativas e permite criar qualitativas:** as faixas e as flags de uso de cada material.
- **Problema com sentido prático:** prever, só pela receita do concreto e pela idade, se ele vai atingir a resistência mínima estrutural. É o tipo de pergunta que uma concreteira ou um laboratório faz antes de esperar 28 dias pelo ensaio.
- **Tamanho adequado:** 992 ensaios depois do tratamento, o suficiente para estimar as probabilidades do Bayes por contagem sem ter faixas vazias.

## 3. Tratamentos aplicados

Todo o tratamento está em `src/tratamento.py`, e a mesma lista aparece na aba "Tratamento dos dados" do dashboard. O dataset saiu de 1030 para 992 linhas.

| Etapa | Linhas | O que foi feito | Por que |
|---|---|---|---|
| Conversão de tipos | 1030 → 1030 | Colunas renomeadas para português; materiais e resistência como float, idade como inteiro; classe como categoria ordenada | Garantir contas corretas e a ordem Baixa < Média < Alta nos gráficos |
| Valores ausentes e zeros | 1030 → 1030 | Nenhum NaN, mas 471 zeros em escória, 566 em cinza volante e 379 em superplastificante. Mantidos e criadas as flags `usa_escoria`, `usa_cinza`, `usa_sp` | Zero significa que o material não entrou no traço. Imputar a média inventaria escória e cinza em traços que não têm |
| Checagem de consistência | 1030 → 1030 | Busca por negativos e por massa total fora de 2100 a 2700 kg/m³. Nenhum caso (massa entre 2195 e 2551) | Confirmar que os traços são fisicamente possíveis |
| Duplicatas exatas | 1030 → 1005 | 25 linhas idênticas removidas | Linha repetida conta duas vezes no Bayes e pode cair no treino e no teste ao mesmo tempo, inflando a acurácia |
| Registros inconsistentes | 1005 → 992 | 9 combinações de traço + idade com resistências diferentes viraram uma linha cada, com a média | Em laboratório se rompem vários corpos de prova do mesmo lote e se usa a média; senão o mesmo X teria rótulos diferentes |
| Outliers (1,5×IQR) | 992 → 992 | Idade 62, resistência 9, superplastificante 10, água 16 casos. Todos conferidos e mantidos; idade transformada com log | São ensaios de longo prazo e concretos de alto desempenho, não erros. Apagar enviesaria a classe Alta |
| Engenharia de atributos | 992 → 992 | Aglomerante total, relação água/aglomerante, relação água/cimento, % de adições, faixas para o Bayes e a classe alvo | A resistência depende mais da proporção água/aglomerante (Lei de Abrams) do que de cada material isolado |
| Padronização | 992 → 992 | z-score (StandardScaler) nas variáveis do KNN, ajustado só no treino | O KNN usa distância: sem padronizar, o agregado graúdo (centenas de kg) dominaria o superplastificante (unidades) |

Trecho do código da etapa de registros inconsistentes:

```python
chave = COMPONENTES + ["idade"]
df = df.groupby(chave, as_index=False).agg({"resistencia": "mean", **{c: "first" for c in resto}})
```

E da engenharia de atributos:

```python
aglom = df["cimento"] + df["escoria"] + df["cinza_volante"]
df["relacao_a_aglom"] = df["agua"] / aglom
df["classe"] = pd.Categorical(df["resistencia"].apply(classe_resist), categories=ORDEM_CLASSES, ordered=True)
```

**Sobre os outliers:** a idade tinha assimetria de 3,24 (cauda longa até 365 dias). Depois do log ficou em -0,15. Para o Bayes usamos faixas de idade (1-7, 14-28, 56-100 e 120+ dias), que seguem as idades de ensaio usadas em laboratório.

## 4. Insights da análise exploratória

Referências aos gráficos da Seção 1 do dashboard.

**Distribuição da resistência.** Média de 35,1 MPa, mediana de 33,7 MPa e desvio padrão de 16,3 MPa. A assimetria é de 0,41, uma cauda leve para a direita puxada pelos concretos de alto desempenho (até 82,6 MPa).

**Balanceamento da classe.** Média tem 44,7% dos ensaios, Alta 35,6% e Baixa 19,8%. Não é muito desbalanceado, mas por isso olhamos F1 macro e recall por classe, e não só acurácia.

**Lei de Abrams.** A relação água/aglomerante tem correlação r = -0,61 com a resistência, a mais forte de todas em módulo, junto com o aglomerante total (r = 0,60). Com relação abaixo de 0,40, 69,9% dos ensaios são de classe Alta e só 3,3% Baixa. Com 0,60 ou mais, a Baixa sobe para 45,3%. É o comportamento previsto pela engenharia, e foi por isso que criamos esse atributo.

**Idade.** As medianas por faixa são 17,3 MPa (1-7 dias), 33,1 (14-28), 47,7 (56-100) e 41,9 (120+). O ganho é grande no primeiro mês e depois desacelera. A queda na faixa de 120+ dias não quer dizer que o concreto perde resistência: os ensaios de longo prazo do dataset foram feitos em traços com menos cimento. É um exemplo de que comparar grupos sem controlar o traço pode enganar.

**Cimento.** Com 350 kg/m³ ou mais, 64,3% dos ensaios são de classe Alta; abaixo de 250 kg/m³, só 18,7%. Correlação r = 0,49.

**Superplastificante.** Mediana de 37,4 MPa com aditivo contra 28,1 MPa sem. O aditivo e a água têm correlação de -0,64 entre si: o superplastificante existe justamente para permitir usar menos água sem perder trabalhabilidade.

**Cuidados.** Várias correlações são redundantes por construção (por exemplo, relação água/cimento e relação água/aglomerante vêm das mesmas colunas). Correlação de Pearson só mede relação linear, e nenhuma delas prova causa sozinha.

## 5. Análise probabilística (Teorema de Bayes)

Implementamos o classificador Bayesiano ingênuo à mão, em `src/bayes.py`, contando ocorrências no conjunto de treino (744 ensaios). A fórmula é:

P(C | X) = P(C) · ∏ P(xᵢ | C) / P(X), com P(X) = Σ P(C) · ∏ P(xᵢ | C)

**Probabilidades a priori P(C).** Proporção de cada classe no treino: P(Baixa) = 147/744 = 0,198; P(Média) = 332/744 = 0,446; P(Alta) = 265/744 = 0,356.

**Verossimilhanças P(xᵢ | C).** Para cada atributo, a fração dos ensaios de cada classe que tinha aquele valor. Usamos suavização de Laplace (α = 1): P(x | C) = (n(x, C) + 1) / (n(C) + K), onde K é o número de valores possíveis do atributo. Sem isso, uma combinação que nunca apareceu no treino zeraria o produto inteiro.

**Hipótese ingênua.** Supomos que os atributos são independentes dentro de cada classe, para poder multiplicar as verossimilhanças. Isso não é totalmente verdade (cimento e relação água/aglomerante estão ligados), e é a principal razão de o Bayes ter desempenho menor que os outros métodos.

**Escolha dos atributos.** Testamos cinco combinações por validação cruzada de 5 dobras, só no treino:

| Atributos | Acurácia média (validação cruzada) |
|---|---|
| idade + a/aglom | 0,695 |
| idade + a/aglom + cimento | 0,706 |
| idade + a/aglom + cimento + escória | **0,739** |
| + superplastificante | 0,729 |
| + superplastificante + cinza | 0,720 |

Adicionar superplastificante e cinza piorou, porque essas informações já estão em parte na relação água/aglomerante e o Bayes ingênuo acaba contando a mesma evidência duas vezes.

**Exemplo calculado.** Traço com 300 kg/m³ de cimento, sem escória e sem cinza, 185 kg/m³ de água, ensaiado aos 28 dias. Relação água/aglomerante = 0,617. Então X = (idade 14-28 dias, a/aglom ≥ 0,60, cimento 250-350, sem escória).

| | Baixa | Média | Alta |
|---|---|---|---|
| P(C) | 0,1976 | 0,4462 | 0,3562 |
| P(idade 14-28 \| C) | 0,2848 | 0,6339 | 0,4349 |
| P(a/aglom ≥ 0,60 \| C) | 0,3510 | 0,1310 | 0,0669 |
| P(cimento 250-350 \| C) | 0,2733 | 0,3552 | 0,3657 |
| P(sem escória \| C) | 0,5933 | 0,4866 | 0,3545 |
| P(C) · ∏ P(xᵢ \| C) | 0,0032 | 0,0064 | 0,0013 |
| P(C \| X) | **0,2925** | **0,5848** | **0,1227** |

Exemplo de uma conta: P(idade 14-28 | Baixa) = (42 + 1) / (147 + 4) = 0,2848, porque 42 dos 147 concretos Baixa do treino foram ensaiados entre 14 e 28 dias e a idade tem 4 faixas.

A evidência é P(X) = 0,0032 + 0,0064 + 0,0013 = 0,0109. Dividindo cada numerador por ela, as posteriores somam 1. A classe prevista é Média, com 58,5%.

**Interpretação.** Antes de olhar o traço, a classe mais provável já era Média (44,6%). A idade de 28 dias reforça Média, mas a relação água/aglomerante alta puxa muito para Baixa: só 6,7% dos concretos Alta têm relação ≥ 0,60, contra 35,1% dos Baixa. O resultado final ainda é Média, mas com 29% de chance de Baixa, ou seja, um traço arriscado para uso estrutural.

**Validação.** Comparamos as probabilidades da nossa implementação com as do `CategoricalNB` do scikit-learn, com os mesmos dados e α = 1. A maior diferença em todo o conjunto de teste foi da ordem de 10⁻¹⁶, que é erro de arredondamento do computador. A biblioteca foi usada só para conferir, não para calcular.

## 6. Resultados da classificação

Separamos 75% para treino (744) e 25% para teste (248), de forma estratificada e com semente fixa (42). Os hiperparâmetros foram escolhidos por validação cruzada de 5 dobras dentro do treino, e o teste foi usado uma única vez no final.

**KNN:** variáveis padronizadas, k = 13 vizinhos, com voto ponderado pela distância.

**Árvore de Decisão:** profundidade máxima 13, mínimo de 1 amostra por folha.

| Método | Acurácia | Precisão (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Bayes (manual) | 0,786 | 0,845 | 0,739 | 0,766 |
| KNN | 0,887 | 0,909 | 0,882 | 0,894 |
| Árvore de Decisão | 0,887 | 0,896 | 0,893 | 0,894 |

Matrizes de confusão (linhas = real, colunas = previsto, ordem Baixa, Média, Alta):

| Real \ Previsto | Bayes | KNN | Árvore |
|---|---|---|---|
| Baixa | 26 / 22 / 1 | 43 / 6 / 0 | 45 / 4 / 0 |
| Média | 1 / 100 / 10 | 1 / 103 / 7 | 3 / 97 / 11 |
| Alta | 0 / 19 / 69 | 0 / 14 / 74 | 0 / 10 / 78 |

**Comparação.**

- KNN e Árvore empataram em F1 macro (0,894). O KNN tem precisão um pouco maior, a árvore tem recall um pouco maior.
- O Bayes fica cerca de 10 pontos abaixo. Ele acerta bem a classe Média, mas classifica muitos concretos Baixa como Média (recall da Baixa de 26/49 = 53%). Isso vem de dois motivos: a hipótese de independência e a perda de informação ao transformar números em faixas.
- Quase todos os erros, nos três métodos, são entre classes vizinhas. Praticamente nenhum concreto Baixa foi classificado como Alta, nem o contrário.
- As variáveis mais importantes para a árvore foram cimento (0,24), log da idade (0,24) e superplastificante (0,15), o que bate com o que a análise exploratória mostrou.
- A vantagem do Bayes é ser totalmente explicável: dá para mostrar cada probabilidade que levou à decisão, como na tabela da seção 5. A árvore dá probabilidades quase sempre de 0% ou 100%, porque as folhas são muito puras, enquanto o Bayes e o KNN dão probabilidades graduais.

## 7. Conclusões

Dá para prever a classe de resistência do concreto a partir do traço e da idade com cerca de 89% de acerto usando KNN ou Árvore de Decisão, e com cerca de 79% usando o Teorema de Bayes com quatro atributos em faixas. Os três métodos concordam no que a engenharia já diz: a relação água/aglomerante, a quantidade de cimento e a idade são o que mais define a resistência.

O tratamento fez diferença: tirar duplicatas e juntar ensaios repetidos evitou que o mesmo traço aparecesse no treino e no teste, e não apagar os outliers manteve no dataset os concretos de alto desempenho.

**Limitações.**

- Os dados vêm de um único conjunto de laboratórios em Taiwan; materiais de outra região podem se comportar diferente.
- A hipótese de independência do Bayes não vale totalmente aqui.
- As faixas do Bayes perdem informação, principalmente perto dos cortes de 20 e 40 MPa.
- Os cortes da classe seguem a norma brasileira, mas um concreto com 19,9 MPa e outro com 20,1 MPa ficam em classes diferentes mesmo sendo quase iguais.
- Falta informação que influencia muito a resistência, como tipo de cimento, cura e temperatura.

**Referências**

- YEH, I-Cheng. Modeling of strength of high-performance concrete using artificial neural networks. Cement and Concrete Research, v. 28, n. 12, p. 1797-1808, 1998.
- UCI Machine Learning Repository. Concrete Compressive Strength. https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
- ABNT. NBR 6118: Projeto de estruturas de concreto. Rio de Janeiro, 2023.
