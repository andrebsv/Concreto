import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from tratamento import (carregar_bruto, tratar, faixa_idade, faixa_aagl, faixa_cimento,
                        faixa_escoria, ORDEM_CLASSES, COMPONENTES)
from modelos import treinar_tudo, ATRIB_ML

st.set_page_config(page_title="Resistência do Concreto | Análise de Dados e Probabilidade", layout="wide")

COR_CLASSE = {"Baixa": "#86b6ef", "Média": "#2a78d6", "Alta": "#104281"}
COR_METODO = {"Bayes (manual)": "#eb6834", "KNN": "#1baf7a", "Árvore de Decisão": "#6250d6"}
ORDEM_IDADE = ["1-7 dias", "14-28 dias", "56-100 dias", "120+ dias"]
ORDEM_AAGL = ["< 0,40", "0,40-0,50", "0,50-0,60", ">= 0,60"]
ORDEM_CIM = ["< 250", "250-350", ">= 350"]
rotulos = {"cimento": "Cimento", "escoria": "Escória", "cinza_volante": "Cinza volante", "agua": "Água",
           "superplastificante": "Superplastificante", "agregado_graudo": "Agregado graúdo",
           "agregado_miudo": "Agregado miúdo", "idade": "Idade", "resistencia": "Resistência",
           "relacao_a_aglom": "Água/aglomerante", "relacao_ac": "Água/cimento", "pct_adicoes": "% adições",
           "log_idade": "log(idade)", "faixa_idade": "faixa de idade", "faixa_aagl": "faixa água/aglomerante",
           "faixa_cimento": "faixa de cimento", "faixa_escoria": "faixa de escória", "usa_sp": "usa superplastificante"}


@st.cache_data
def dados():
    bruto = carregar_bruto()
    df, log = tratar(bruto)
    return bruto, df, log


@st.cache_resource
def modelos(_df):
    return treinar_tudo(_df)


def layout(fig, h=380):
    fig.update_layout(template="simple_white", height=h, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.08, x=0, title=None), font=dict(size=13))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#ececec")
    return fig


def grafico(titulo, objetivo, fig, leitura):
    st.markdown(f"#### {titulo}")
    st.caption(f"**Objetivo analítico:** {objetivo}")
    st.plotly_chart(fig, width="stretch")
    st.markdown(f"**Leitura:** {leitura}")


bruto, df, log = dados()
M = modelos(df)

st.title("Classificação da resistência do concreto")
st.markdown("Análise de Dados e Probabilidade · CESUPA · Dataset *Concrete Compressive Strength* (Yeh, 1998 / UCI)  \n"
            "**Pergunta:** dá para prever a classe de resistência à compressão de um concreto só pelo traço (quanto vai de cada material) e pela idade do ensaio?")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Ensaios no dataset original", len(bruto))
c2.metric("Ensaios após tratamento", len(df))
c3.metric("Resistência mediana", f"{df['resistencia'].median():.1f} MPa")
c4.metric("Classe mais comum", df["classe"].value_counts().idxmax())

aba1, aba2, aba3, aba4 = st.tabs(["Seção 1 · Análise dos dados", "Seção 2 · Classificação probabilística",
                                  "Tratamento dos dados", "Desempenho dos modelos"])

with aba1:
    f1, f2, f3 = st.columns([2, 1, 1])
    sel_idade = f1.multiselect("Faixa de idade do ensaio", ORDEM_IDADE, default=ORDEM_IDADE)
    sel_sp = f2.selectbox("Superplastificante", ["Todos", "Com", "Sem"])
    sel_adic = f3.selectbox("Adições minerais (escória/cinza)", ["Todos", "Com", "Sem"])
    d = df[df["faixa_idade"].isin(sel_idade)].copy()
    if sel_sp == "Com": d = d[d["usa_sp"] == 1]
    if sel_sp == "Sem": d = d[d["usa_sp"] == 0]
    if sel_adic == "Com": d = d[d["pct_adicoes"] > 0]
    if sel_adic == "Sem": d = d[d["pct_adicoes"] == 0]
    st.caption(f"{len(d)} ensaios no filtro atual")
    if len(d) < 10:
        st.warning("Poucos ensaios com esses filtros, amplie a seleção.")
        st.stop()

    g1, g2 = st.columns(2)
    with g1:
        fig = px.histogram(d, x="resistencia", color="classe", nbins=40, category_orders={"classe": ORDEM_CLASSES},
                           color_discrete_map=COR_CLASSE, labels={"resistencia": "Resistência à compressão (MPa)", "count": "Ensaios"})
        fig.update_traces(marker_line_color="white", marker_line_width=1)
        fig.add_vline(x=20, line_dash="dot", line_color="#555", annotation_text="20 MPa (C20)")
        fig.add_vline(x=40, line_dash="dot", line_color="#555", annotation_text="40 MPa")
        fig.update_yaxes(title="Ensaios")
        assim = d["resistencia"].skew()
        grafico("Distribuição da resistência à compressão",
                "ver a forma da variável quantitativa principal e onde caem os cortes que definem as classes.",
                layout(fig),
                f"Média {d['resistencia'].mean():.1f} MPa, mediana {d['resistencia'].median():.1f} MPa e desvio padrão {d['resistencia'].std():.1f} MPa. "
                f"Assimetria de {assim:.2f}: {'quase simétrica' if abs(assim) < 0.3 else 'leve cauda à direita' if assim > 0 else 'leve cauda à esquerda'}. "
                "A maior parte dos ensaios fica entre 20 e 40 MPa, que é a faixa do concreto estrutural comum.")
    with g2:
        cont = d["classe"].value_counts().reindex(ORDEM_CLASSES).reset_index()
        cont.columns = ["classe", "n"]
        cont["pct"] = cont["n"] / cont["n"].sum() * 100
        fig = px.bar(cont, x="classe", y="n", color="classe", color_discrete_map=COR_CLASSE,
                     text=cont["pct"].map(lambda v: f"{v:.1f}%"), labels={"n": "Ensaios", "classe": "Classe"})
        fig.update_traces(textposition="outside", showlegend=False)
        grafico("Quantos ensaios há em cada classe (variável alvo)",
                "conferir o balanceamento da variável categórica alvo, que define as probabilidades a priori do Bayes.",
                layout(fig),
                f"A classe Média domina ({cont.loc[1, 'pct']:.0f}%) e a Baixa é a menor ({cont.loc[0, 'pct']:.0f}%). "
                "Por isso usamos F1 macro além da acurácia: um modelo que chutasse sempre Média já acertaria bastante.")

    g3, g4 = st.columns(2)
    with g3:
        fig = px.scatter(d, x="relacao_a_aglom", y="resistencia", color="faixa_idade",
                         category_orders={"faixa_idade": ORDEM_IDADE},
                         color_discrete_sequence=["#c6dbf7", "#86b6ef", "#2a78d6", "#104281"],
                         labels={"relacao_a_aglom": "Relação água/aglomerante", "resistencia": "Resistência (MPa)", "faixa_idade": "Idade"},
                         opacity=0.85)
        fig.update_traces(marker=dict(size=8, line=dict(color="white", width=1)))
        r = d[["relacao_a_aglom", "resistencia"]].corr().iloc[0, 1]
        grafico("Relação água/aglomerante × resistência (Lei de Abrams)",
                "verificar se a relação entre duas variáveis quantitativas segue o que a engenharia prevê: mais água por aglomerante, menos resistência.",
                layout(fig),
                f"Correlação de Pearson r = {r:.2f}, negativa e {'forte' if abs(r) > 0.6 else 'moderada' if abs(r) > 0.4 else 'fraca'}. "
                "Para a mesma relação água/aglomerante, os pontos mais escuros (ensaios mais velhos) ficam mais altos: a idade desloca a curva para cima.")
    with g4:
        fig = px.box(d, x="faixa_idade", y="resistencia", category_orders={"faixa_idade": ORDEM_IDADE},
                     labels={"faixa_idade": "Idade do ensaio", "resistencia": "Resistência (MPa)"}, points="outliers")
        fig.update_traces(marker_color="#2a78d6", line_color="#2a78d6")
        medi = d.groupby("faixa_idade")["resistencia"].median().reindex(ORDEM_IDADE).dropna()
        txt = " → ".join(f"{k}: {v:.1f}" for k, v in medi.items())
        grafico("Ganho de resistência com a idade",
                "mostrar a tendência no tempo: o concreto continua ganhando resistência com a hidratação do cimento.",
                layout(fig),
                f"Medianas (MPa) {txt}. O ganho é grande no primeiro mês e depois desacelera. "
                "Por isso a idade é uma das variáveis mais importantes nos modelos: o mesmo traço pode ser Baixa aos 3 dias e Alta aos 90.")
    g5, g6 = st.columns(2)
    with g5:
        cols = ["cimento", "escoria", "cinza_volante", "agua", "superplastificante", "agregado_graudo", "agregado_miudo", "log_idade", "relacao_a_aglom", "resistencia"]
        corr = d[cols].corr().round(2)
        corr.index = [rotulos[c] for c in cols]
        corr.columns = [rotulos[c] for c in cols]
        fig = px.imshow(corr, text_auto=True, color_continuous_scale=["#c2410c", "#f5f5f5", "#104281"], zmin=-1, zmax=1, aspect="auto")
        fig.update_layout(coloraxis_colorbar=dict(title="r"))
        cr = d[cols].corr()["resistencia"].drop("resistencia").sort_values()
        grafico("Correlações entre as variáveis (Pearson)",
                "identificar quais variáveis andam junto com a resistência e quais andam juntas entre si (redundância).",
                layout(fig, 460),
                f"As mais ligadas à resistência são {rotulos[cr.index[-1]]} (r = {cr.iloc[-1]:.2f}) e {rotulos[cr.index[0]]} (r = {cr.iloc[0]:.2f}). "
                f"Água e superplastificante são negativamente correlacionados (r = {d[['agua','superplastificante']].corr().iloc[0,1]:.2f}): o aditivo existe justamente para reduzir água. "
                "Correlação não é causalidade e só capta relação linear, por isso os modelos usam todas as variáveis.")
    with g6:
        tab = pd.crosstab(d["faixa_cimento"], d["classe"], normalize="index").reindex(index=ORDEM_CIM, columns=ORDEM_CLASSES).fillna(0) * 100
        tab = tab.reset_index().melt(id_vars="faixa_cimento", var_name="classe", value_name="pct")
        fig = px.bar(tab, x="faixa_cimento", y="pct", color="classe", color_discrete_map=COR_CLASSE,
                     category_orders={"classe": ORDEM_CLASSES, "faixa_cimento": ORDEM_CIM},
                     labels={"faixa_cimento": "Cimento (kg/m³)", "pct": "% dos ensaios da faixa"},
                     text=tab["pct"].map(lambda v: f"{v:.0f}%" if v >= 6 else ""))
        fig.update_traces(marker_line_color="white", marker_line_width=2, textfont_color="white")
        alto = tab[(tab.faixa_cimento == ">= 350") & (tab.classe == "Alta")]["pct"].sum()
        baixo = tab[(tab.faixa_cimento == "< 250") & (tab.classe == "Alta")]["pct"].sum()
        grafico("Composição das classes por faixa de cimento",
                "comparar a distribuição da variável alvo entre grupos de uma variável qualitativa (faixas de cimento).",
                layout(fig),
                f"Com 350 kg/m³ ou mais de cimento, {alto:.0f}% dos ensaios são de classe Alta; abaixo de 250 kg/m³, só {baixo:.0f}%. "
                "É exatamente o tipo de padrão que o Bayes aproveita como verossimilhança P(cimento | classe).")

    g7, g8 = st.columns(2)
    with g7:
        tmp = d.copy()
        tmp["sp"] = np.where(tmp["usa_sp"] == 1, "Com superplastificante", "Sem superplastificante")
        fig = px.box(tmp, x="sp", y="resistencia", color="sp", color_discrete_sequence=["#2a78d6", "#86b6ef"],
                     labels={"sp": "", "resistencia": "Resistência (MPa)"}, points="outliers")
        fig.update_traces(showlegend=False)
        med = tmp.groupby("sp")["resistencia"].median()
        leit = "Só existe um dos grupos no filtro atual."
        if len(med) == 2:
            leit = (f"Mediana de {med.get('Com superplastificante', np.nan):.1f} MPa com aditivo contra {med.get('Sem superplastificante', np.nan):.1f} MPa sem. "
                    "O aditivo permite usar menos água sem perder trabalhabilidade, e menos água significa mais resistência. Os pontos isolados são outliers reais que mantivemos.")
        grafico("Resistência com e sem superplastificante",
                "comparar a distribuição de uma variável quantitativa entre dois grupos de uma variável binária.",
                layout(fig), leit)
    with g8:
        tab = pd.crosstab(d["faixa_aagl"], d["classe"], normalize="index").reindex(index=ORDEM_AAGL, columns=ORDEM_CLASSES).fillna(0) * 100
        tab = tab.reset_index().melt(id_vars="faixa_aagl", var_name="classe", value_name="pct")
        fig = px.bar(tab, y="faixa_aagl", x="pct", color="classe", orientation="h", color_discrete_map=COR_CLASSE,
                     category_orders={"classe": ORDEM_CLASSES, "faixa_aagl": ORDEM_AAGL},
                     labels={"faixa_aagl": "Água/aglomerante", "pct": "% dos ensaios da faixa"},
                     text=tab["pct"].map(lambda v: f"{v:.0f}%" if v >= 6 else ""))
        fig.update_traces(marker_line_color="white", marker_line_width=2, textfont_color="white")
        grafico("Classe de resistência por faixa de água/aglomerante",
                "mostrar como uma variável derivada (engenharia de atributos) separa as classes, base para usá-la no Bayes.",
                layout(fig),
                "Conforme a relação água/aglomerante cresce, a fatia Alta encolhe e a Baixa cresce. É o atributo que melhor separa as classes sozinho, junto com a idade.")

with aba2:
    st.markdown("Informe o traço (kg por m³ de concreto) e a idade do ensaio. Os três métodos calculam a classe na hora.")
    exemplos = df.sample(6, random_state=7)
    opc = ["(digitar manualmente)"] + [f"Ensaio real: {r.cimento:.0f} de cimento, {r.idade} dias → {r.resistencia:.1f} MPa ({r.classe})" for r in exemplos.itertuples()]
    esc = st.selectbox("Preencher com um ensaio real do dataset (opcional)", opc)
    base = dict(cimento=300.0, escoria=0.0, cinza_volante=0.0, agua=185.0, superplastificante=6.0,
                agregado_graudo=970.0, agregado_miudo=775.0, idade=28)
    if esc != opc[0]:
        r = exemplos.iloc[opc.index(esc) - 1]
        base = {k: (int(r[k]) if k == "idade" else float(r[k])) for k in base}

    i1, i2, i3, i4 = st.columns(4)
    x = {}
    x["cimento"] = i1.number_input("Cimento (kg/m³)", 100.0, 600.0, base["cimento"], 5.0, key=f"c{esc}")
    x["escoria"] = i2.number_input("Escória de alto-forno (kg/m³)", 0.0, 400.0, base["escoria"], 5.0, key=f"e{esc}")
    x["cinza_volante"] = i3.number_input("Cinza volante (kg/m³)", 0.0, 250.0, base["cinza_volante"], 5.0, key=f"z{esc}")
    x["agua"] = i4.number_input("Água (kg/m³)", 110.0, 260.0, base["agua"], 1.0, key=f"a{esc}")
    i5, i6, i7, i8 = st.columns(4)
    x["superplastificante"] = i5.number_input("Superplastificante (kg/m³)", 0.0, 35.0, base["superplastificante"], 0.5, key=f"s{esc}")
    x["agregado_graudo"] = i6.number_input("Agregado graúdo (kg/m³)", 780.0, 1150.0, base["agregado_graudo"], 5.0, key=f"g{esc}")
    x["agregado_miudo"] = i7.number_input("Agregado miúdo (kg/m³)", 590.0, 1000.0, base["agregado_miudo"], 5.0, key=f"m{esc}")
    x["idade"] = i8.number_input("Idade do ensaio (dias)", 1, 365, base["idade"], 1, key=f"i{esc}")

    aglom = x["cimento"] + x["escoria"] + x["cinza_volante"]
    x["log_idade"] = np.log(x["idade"])
    x["relacao_a_aglom"] = x["agua"] / aglom
    xb = {"faixa_idade": faixa_idade(x["idade"]), "faixa_aagl": faixa_aagl(x["relacao_a_aglom"]),
          "faixa_cimento": faixa_cimento(x["cimento"]), "faixa_escoria": faixa_escoria(x["escoria"]),
          "usa_sp": str(int(x["superplastificante"] > 0)), "usa_cinza": str(int(x["cinza_volante"] > 0))}
    massa = sum(x[c] for c in COMPONENTES)
    st.caption(f"Relação água/aglomerante calculada: **{x['relacao_a_aglom']:.3f}** · massa total do traço: {massa:.0f} kg/m³"
               + ("  ⚠️ fora da faixa física do concreto (2100-2700 kg/m³), o resultado é extrapolação" if not 2100 <= massa <= 2700 else ""))

    bayes = M["bayes"]
    pb = bayes.passo_a_passo(xb)
    Xml = pd.DataFrame([{k: x[k] for k in ATRIB_ML}])
    pk = pd.Series(M["knn"].predict_proba(Xml)[0], index=M["knn"].classes_).reindex(ORDEM_CLASSES)
    pa = pd.Series(M["arvore"].predict_proba(Xml)[0], index=M["arvore"].classes_).reindex(ORDEM_CLASSES)
    probs = pd.DataFrame({"Bayes (manual)": pb["P(C|X)"].reindex(ORDEM_CLASSES), "KNN": pk, "Árvore de Decisão": pa})

    k1, k2, k3 = st.columns(3)
    for col, met in zip([k1, k2, k3], probs.columns):
        cl = probs[met].idxmax()
        col.metric(met, cl)
        col.caption(f"probabilidade da classe prevista: {probs[met].max() * 100:.1f}%")

    preds = [probs[m].idxmax() for m in probs.columns]
    if len(set(preds)) == 1:
        st.success(f"Os três métodos concordam: classe **{preds[0]}**.")
    else:
        st.info("Os métodos discordam. Normalmente isso acontece perto dos cortes de 20 e 40 MPa, onde as classes vizinhas se misturam.")

    long = probs.reset_index().rename(columns={"index": "classe"}).melt(id_vars="classe", var_name="método", value_name="p")
    fig = px.bar(long, x="classe", y="p", color="método", barmode="group", color_discrete_map=COR_METODO,
                 category_orders={"classe": ORDEM_CLASSES}, text=long["p"].map(lambda v: f"{v * 100:.0f}%"),
                 labels={"p": "Probabilidade", "classe": "Classe"})
    fig.update_traces(textposition="outside", marker_line_color="white", marker_line_width=2)
    fig.update_yaxes(range=[0, 1.12], tickformat=".0%")
    grafico("Comparação dos três métodos para o traço informado",
            "comparar, lado a lado, a probabilidade que cada método dá a cada classe.",
            layout(fig, 400),
            "O Bayes devolve P(C|X) pela fórmula. " + f"O KNN devolve a proporção (ponderada pela distância) dos {M['params_knn']['knn__n_neighbors']} vizinhos mais próximos em cada classe. "
            "A árvore devolve a proporção de cada classe na folha onde o traço cai; como as folhas são bem puras, ela costuma dar 100% para uma classe só.")

    st.markdown("### Teorema de Bayes passo a passo")
    st.latex(r"P(C\mid X)=\frac{P(C)\,\prod_i P(x_i\mid C)}{P(X)},\qquad P(X)=\sum_{C} P(C)\,\prod_i P(x_i\mid C)")
    st.markdown("Atributos usados (escolhidos por validação cruzada só no treino): " + ", ".join(f"**{rotulos[a]} = {xb[a]}**" for a in bayes.atributos)
                + f". Probabilidades calculadas por contagem nos {bayes.N} ensaios de treino, com suavização de Laplace (α = 1) para nenhuma verossimilhança zerar o produto.")
    mostra = pb.copy()
    st.dataframe(mostra.style.format("{:.4f}"), width="stretch")
    melhor = pb["P(C|X)"].idxmax()
    st.markdown(f"**Como ler:** a coluna P(C) é a probabilidade a priori, ou seja, a proporção de cada classe no treino antes de olhar o traço. "
                f"As colunas do meio são as verossimilhanças: entre os concretos de cada classe, que fração tinha aquele valor de atributo. "
                f"Multiplicando tudo (supondo independência condicional, a hipótese 'ingênua') e dividindo pela evidência P(X) = {pb['P(X)'].iloc[0]:.6f}, "
                f"as posteriores somam 1. A maior é **{melhor}** com {pb.loc[melhor, 'P(C|X)'] * 100:.1f}%.")
    with st.expander("Ver as tabelas de contagem usadas no cálculo"):
        st.markdown("Prioris: " + " · ".join(f"P({c}) = {bayes.cont_classe[c]}/{bayes.N} = {bayes.priori[c]:.3f}" for c in bayes.classes))
        for a in bayes.atributos:
            st.markdown(f"**{rotulos[a]}** · contagens e P(x|C) com Laplace")
            t = bayes.contagens[a].copy()
            t.columns = [f"n({c})" for c in t.columns]
            v = bayes.verossim[a].copy()
            v.columns = [f"P(x|{c})" for c in v.columns]
            st.dataframe(pd.concat([t, v.round(4)], axis=1), width="stretch")

with aba3:
    st.markdown("Cada tratamento abaixo foi aplicado em `src/tratamento.py`, com o motivo e o impacto esperado na análise.")
    for r in log.itertuples():
        with st.container(border=True):
            st.markdown(f"**{r.etapa}** · {r.linhas_antes} → {r.linhas_depois} linhas")
            st.markdown(r.o_que_foi_feito)
            st.markdown(f"*Por que / impacto:* {r.por_que}")
    t1, t2 = st.columns(2)
    with t1:
        z = pd.DataFrame({"material": ["Escória", "Cinza volante", "Superplastificante"],
                          "zeros": [(bruto["slag"] == 0).sum(), (bruto["ash"] == 0).sum(), (bruto["superplastic"] == 0).sum()]})
        z["pct"] = z["zeros"] / len(bruto) * 100
        fig = px.bar(z, x="material", y="pct", text=z["pct"].map(lambda v: f"{v:.0f}%"), labels={"pct": "% de linhas com valor 0", "material": ""})
        fig.update_traces(marker_color="#2a78d6", textposition="outside")
        grafico("Zeros por material no dataset bruto",
                "mostrar por que os zeros não foram tratados como valores ausentes.",
                layout(fig, 340),
                "Cerca de metade dos traços não leva escória ou cinza volante. Isso é escolha de dosagem, não falha de coleta. Imputar a média aqui criaria traços que não existem.")
    with t2:
        aux = pd.concat([pd.DataFrame({"escala": "idade (dias)", "v": (df["idade"] - df["idade"].mean()) / df["idade"].std()}),
                         pd.DataFrame({"escala": "log(idade)", "v": (df["log_idade"] - df["log_idade"].mean()) / df["log_idade"].std()})])
        fig = px.histogram(aux, x="v", facet_col="escala", nbins=25, color="escala",
                           color_discrete_sequence=["#86b6ef", "#104281"], labels={"v": "valor padronizado (z)", "count": "Ensaios"})
        fig.update_traces(marker_line_color="white", marker_line_width=1, showlegend=False)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        fig.update_yaxes(title="Ensaios", col=1)
        grafico("Idade antes e depois da transformação log",
                "mostrar o efeito da transformação na variável mais assimétrica.",
                layout(fig, 340).update_layout(margin=dict(t=40)),
                f"A idade original tem assimetria {df['idade'].skew():.2f}, com uma cauda longa até 365 dias. Depois do log fica {df['log_idade'].skew():.2f}, "
                "e os ensaios de longo prazo deixam de ficar 'longe de tudo' no cálculo de distância do KNN.")

with aba4:
    res = M["resultados"]
    tab = pd.DataFrame({m: {"Acurácia": r["acuracia"], "Precisão (macro)": r["precisao"], "Recall (macro)": r["recall"],
                            "F1 (macro)": r["f1"], "F1/acurácia na validação cruzada (treino)": r["cv_treino"]} for m, r in res.items()}).T
    st.markdown(f"Divisão estratificada: {M['n_treino']} ensaios de treino e {M['n_teste']} de teste (25%), semente fixa 42. "
                "Os hiperparâmetros foram escolhidos por validação cruzada de 5 dobras **só no treino**; o teste foi usado uma única vez.")
    st.dataframe(tab.style.format("{:.3f}"), width="stretch")
    st.caption(f"KNN: k = {M['params_knn']['knn__n_neighbors']}, pesos = {M['params_knn']['knn__weights']}, variáveis padronizadas. "
               f"Árvore: profundidade máxima = {M['params_arv']['max_depth']}, mínimo por folha = {M['params_arv']['min_samples_leaf']}. "
               f"Bayes: validação contra o CategoricalNB do scikit-learn, diferença máxima nas probabilidades = {M['dif_sklearn']:.1e}.")
    lg = tab.iloc[:, :4].reset_index().rename(columns={"index": "método"}).melt(id_vars="método", var_name="métrica", value_name="v")
    fig = px.bar(lg, x="métrica", y="v", color="método", barmode="group", color_discrete_map=COR_METODO,
                 text=lg["v"].map(lambda v: f"{v:.2f}"), labels={"v": "", "métrica": ""})
    fig.update_traces(textposition="outside", marker_line_color="white", marker_line_width=2)
    fig.update_yaxes(range=[0, 1.1])
    grafico("Métricas no conjunto de teste",
            "comparar o desempenho dos três métodos nos mesmos ensaios que nenhum deles viu no treino.",
            layout(fig, 380),
            f"F1 macro no teste: Bayes {res['Bayes (manual)']['f1']:.3f}, KNN {res['KNN']['f1']:.3f} e Árvore {res['Árvore de Decisão']['f1']:.3f}. "
            "Os dois algoritmos ficam praticamente empatados e o Bayes fica uns 10 pontos abaixo. O Bayes perde porque supõe atributos independentes "
            "(cimento e relação água/aglomerante não são) e porque transformar números em faixas joga informação fora. Em troca, é o único totalmente explicável conta por conta.")
    cm = st.columns(3)
    for col, (m, r) in zip(cm, res.items()):
        with col:
            mat = pd.DataFrame(r["matriz"], index=ORDEM_CLASSES, columns=ORDEM_CLASSES)
            fig = px.imshow(mat, text_auto=True, color_continuous_scale=["#f5f9ff", "#104281"],
                            labels=dict(x="Previsto", y="Real", color="n"))
            fig.update_layout(coloraxis_showscale=False)
            st.markdown(f"**Matriz de confusão · {m}**")
            st.plotly_chart(layout(fig, 300), width="stretch")
    st.markdown("**Leitura das matrizes:** quase todos os erros estão em classes vizinhas (Baixa↔Média, Média↔Alta) e praticamente nenhum confunde Baixa com Alta. "
                "O Bayes erra mais classificando concretos Baixa como Média, o que aparece como recall menor da classe Baixa.")
    s1, s2 = st.columns(2)
    with s1:
        sel = pd.Series(M["selecao_bayes"]).reset_index()
        sel.columns = ["atributos", "acc"]
        fig = px.bar(sel, y="atributos", x="acc", orientation="h", text=sel["acc"].map(lambda v: f"{v:.3f}"),
                     labels={"acc": "Acurácia média (validação cruzada no treino)", "atributos": ""})
        fig.update_traces(marker_color=["#eb6834" if a == M["bayes_escolhido"] else "#c9c9c9" for a in sel["atributos"]], textposition="outside")
        fig.update_xaxes(range=[0.6, 0.78])
        grafico("Escolha dos atributos do Bayes",
                "justificar quais preditores entram no Bayes sem usar o conjunto de teste.",
                layout(fig, 320),
                f"O conjunto escolhido foi **{M['bayes_escolhido']}**. Colocar mais atributos piorou: superplastificante e cinza repetem informação que já está na relação água/aglomerante, "
                "e o Bayes ingênuo conta essa informação duas vezes.")
    with s2:
        im = M["importancias"].reset_index()
        im.columns = ["v", "imp"]
        im["v"] = im["v"].map(rotulos)
        fig = px.bar(im.sort_values("imp"), y="v", x="imp", orientation="h", text=im.sort_values("imp")["imp"].map(lambda v: f"{v:.2f}"),
                     labels={"imp": "Importância (redução de impureza Gini)", "v": ""})
        fig.update_traces(marker_color="#6250d6", textposition="outside")
        fig.update_xaxes(range=[0, im["imp"].max() * 1.2])
        top = list(im.sort_values("imp", ascending=False)["v"][:3])
        grafico("O que a árvore usa para decidir",
                "ver quais variáveis mais contribuem para as divisões da Árvore de Decisão.",
                layout(fig, 320),
                f"{top[0]} e {top[1]} dominam, seguidos de {top[2].lower()}. Bate com a EDA: são as variáveis que mais separam as classes nos gráficos da Seção 1.")
