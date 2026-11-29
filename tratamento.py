from pathlib import Path
import numpy as np
import pandas as pd

PASTA = Path(__file__).resolve().parent.parent / "dados"

COMPONENTES = ["cimento", "escoria", "cinza_volante", "agua", "superplastificante", "agregado_graudo", "agregado_miudo"]
ORDEM_CLASSES = ["Baixa", "Média", "Alta"]

nomes = {
    "cement": "cimento", "slag": "escoria", "ash": "cinza_volante", "water": "agua",
    "superplastic": "superplastificante", "coarseagg": "agregado_graudo",
    "fineagg": "agregado_miudo", "age": "idade", "strength": "resistencia"}


def carregar_bruto():
    return pd.read_csv(PASTA / "concrete_bruto.csv")


def faixa_idade(x):
    if x <= 7: return "1-7 dias"
    if x <= 28: return "14-28 dias"
    if x <= 100: return "56-100 dias"
    return "120+ dias"


def faixa_aagl(x):
    if x < 0.40: return "< 0,40"
    elif x < 0.50: return "0,40-0,50"
    elif x < 0.60: return "0,50-0,60"
    return ">= 0,60"


def faixa_cimento(x):
    if x < 250: return "< 250"
    if x < 350: return "250-350"
    return ">= 350"


def faixa_escoria(x):
    if x == 0: return "sem escória"
    if x <= 150: return "até 150"
    return "> 150"


def classe_resist(mpa):
    if mpa < 20: return "Baixa"
    if mpa < 40: return "Média"
    return "Alta"


def tratar(df_bruto):
    log = []
    df = df_bruto.rename(columns=nomes).copy()
    n0 = len(df)

    df[COMPONENTES + ["resistencia"]] = df[COMPONENTES + ["resistencia"]].astype(float)
    df["idade"] = df["idade"].astype(int)
    log.append(["Conversão de tipos", n0, len(df),
                "Colunas renomeadas para português; componentes e resistência como float, idade como inteiro (dias). A classe alvo depois vira categoria ordenada Baixa < Média < Alta.",
                "Garante que as contas e as faixas usem o tipo certo e que os gráficos sigam a ordem natural das classes."])

    nulos = int(df.isna().sum().sum())
    zeros = {c: int((df[c] == 0).sum()) for c in ["escoria", "cinza_volante", "superplastificante"]}
    df["usa_escoria"] = (df["escoria"] > 0).astype(int)
    df["usa_cinza"] = (df["cinza_volante"] > 0).astype(int)
    df["usa_sp"] = (df["superplastificante"] > 0).astype(int)
    log.append(["Valores ausentes e zeros", len(df), len(df),
                f"Não há NaN ({nulos}). Mas existem zeros em escória ({zeros['escoria']}), cinza volante ({zeros['cinza_volante']}) e superplastificante ({zeros['superplastificante']}). Investigamos se seriam dados faltando: não são, zero quer dizer que aquele material não entrou no traço. Mantivemos o valor 0 e criamos as colunas usa_escoria, usa_cinza e usa_sp (0/1).",
                "Se esses zeros fossem tratados como ausentes e imputados pela média, inventaríamos escória e cinza em traços que não têm. As flags separam 'tem ou não tem' de 'quanto tem'."])

    neg = int((df[COMPONENTES + ["idade", "resistencia"]] < 0).sum().sum())
    massa = df[COMPONENTES].sum(axis=1)
    fora = ((massa < 2100) | (massa > 2700)).sum()
    log.append(["Checagem de consistência", len(df), len(df),
                f"Procuramos registros impossíveis: valores negativos ({neg}) e massa total do traço fora da faixa física do concreto, 2100 a 2700 kg/m³ ({int(fora)}). A massa ficou entre {massa.min():.0f} e {massa.max():.0f} kg/m³.",
                "Nenhum registro precisou sair por isso, mas a checagem confirma que os traços são fisicamente plausíveis antes de seguir."])

    antes = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.append(["Duplicatas exatas", antes, len(df),
                f"{antes - len(df)} linhas eram idênticas em todas as colunas, inclusive no resultado. Removidas.",
                "Linha repetida pesa duas vezes nas contagens do Bayes e pode cair uma cópia no treino e outra no teste, inflando a acurácia."])

    chave = COMPONENTES + ["idade"]
    grp = df.groupby(chave)["resistencia"]
    qtd = grp.transform("count")
    n_grupos = int(df[qtd > 1][chave].drop_duplicates().shape[0])
    antes = len(df)
    resto = [c for c in df.columns if c not in chave + ["resistencia"]]
    df = df.groupby(chave, as_index=False).agg({"resistencia": "mean", **{c: "first" for c in resto}})
    log.append(["Registros inconsistentes (mesmo traço, resultados diferentes)", antes, len(df),
                f"{n_grupos} combinações de traço + idade apareciam mais de uma vez com resistências diferentes. Ficou uma linha por combinação, com a média das resistências.",
                "Na prática de laboratório se rompem vários corpos de prova do mesmo lote e se usa a média. Deixar as repetições faria o mesmo X ter rótulos diferentes."])

    q1, q3 = df[["idade", "resistencia", "superplastificante", "agua"]].quantile(0.25), df[["idade", "resistencia", "superplastificante", "agua"]].quantile(0.75)
    iqr = q3 - q1
    out = ((df[q1.index] < q1 - 1.5 * iqr) | (df[q1.index] > q3 + 1.5 * iqr)).sum()
    df["log_idade"] = np.log(df["idade"])
    lim = q3 + 1.5 * iqr
    log.append(["Outliers (IQR)", len(df), len(df),
                f"Pelo critério 1,5×IQR: idade {out['idade']}, resistência {out['resistencia']}, superplastificante {out['superplastificante']}, água {out['agua']}. Conferimos cada grupo: idades acima de {lim['idade']:.0f} dias são ensaios de longo prazo (120 a 365 dias), resistências acima de {lim['resistencia']:.1f} MPa são concretos de alto desempenho com muito cimento e baixa relação água/aglomerante, superplastificante de 28 e 32 kg/m³ aparece em traços com pouquíssima água, e água entre 122-127 ou 237-247 kg/m³ está dentro do que se usa em obra. Ou seja, são valores reais e não erros de digitação. Não removemos. A idade, muito assimétrica, foi transformada com log.",
                "Apagar esses pontos tiraria justamente os concretos mais velhos e mais fortes, enviesando a classe Alta. O log reduz o peso das idades grandes na distância do KNN."])

    aglom = df["cimento"] + df["escoria"] + df["cinza_volante"]
    df["aglomerante_total"] = aglom
    df["relacao_a_aglom"] = df["agua"] / aglom
    df["relacao_ac"] = df["agua"] / df["cimento"]
    df["pct_adicoes"] = (df["escoria"] + df["cinza_volante"]) / aglom * 100
    df["faixa_idade"] = df["idade"].apply(faixa_idade)
    df["faixa_aagl"] = df["relacao_a_aglom"].apply(faixa_aagl)
    df["faixa_cimento"] = df["cimento"].apply(faixa_cimento)
    df["faixa_escoria"] = df["escoria"].apply(faixa_escoria)
    df["classe"] = pd.Categorical(df["resistencia"].apply(classe_resist), categories=ORDEM_CLASSES, ordered=True)
    log.append(["Engenharia de atributos", len(df), len(df),
                "Criados: aglomerante total, relação água/aglomerante e água/cimento (Lei de Abrams), % de adições minerais, faixas de idade, de relação a/aglom, de cimento e de escória (para o Bayes) e a variável alvo classe: Baixa < 20 MPa, Média 20-40 MPa, Alta >= 40 MPa.",
                "A resistência depende muito mais da proporção água/aglomerante do que da água ou do cimento sozinhos. A classe usa o corte de 20 MPa porque é o mínimo da NBR 6118 para concreto estrutural (C20)."])

    log.append(["Padronização", len(df), len(df),
                "Para o KNN as variáveis numéricas são padronizadas com z-score (StandardScaler), ajustado só no conjunto de treino. A árvore e o Bayes usam os dados sem padronizar.",
                "O KNN usa distância: sem padronizar, agregado graúdo (centenas de kg) dominaria superplastificante (unidades de kg). A árvore não depende de escala e o Bayes usa faixas."])

    log = pd.DataFrame(log, columns=["etapa", "linhas_antes", "linhas_depois", "o_que_foi_feito", "por_que"])
    return df, log


if __name__ == "__main__":
    bruto = carregar_bruto()
    df, log = tratar(bruto)
    df.to_csv(PASTA / "concreto_tratado.csv", index=False)
    log.to_csv(PASTA / "log_tratamento.csv", index=False)
    print(log[["etapa", "linhas_antes", "linhas_depois"]].to_string(index=False))
    print(df["classe"].value_counts().reindex(ORDEM_CLASSES))
