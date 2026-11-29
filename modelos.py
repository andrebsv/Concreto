from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from bayes import BayesManual

PASTA = Path(__file__).resolve().parent.parent / "dados"
CLASSES = ["Baixa", "Média", "Alta"]

BASE_BAYES = ["faixa_idade", "faixa_aagl", "faixa_cimento", "faixa_escoria"]
ATRIB_ML = ["cimento", "escoria", "cinza_volante", "agua", "superplastificante",
            "agregado_graudo", "agregado_miudo", "log_idade"]

candidatos_bayes = {
    "idade + a/aglom": ["faixa_idade", "faixa_aagl"],
    "idade + a/aglom + cimento": ["faixa_idade", "faixa_aagl", "faixa_cimento"],
    "idade + a/aglom + cimento + escória": BASE_BAYES,
    "idade + a/aglom + cimento + escória + SP": BASE_BAYES + ["usa_sp"],
    "idade + a/aglom + cimento + escória + SP + cinza": BASE_BAYES + ["usa_sp", "usa_cinza"],
}


def metricas(y, yp):
    return {"acuracia": accuracy_score(y, yp),
            "precisao": precision_score(y, yp, average="macro", zero_division=0),
            "recall": recall_score(y, yp, average="macro", zero_division=0),
            "f1": f1_score(y, yp, average="macro", zero_division=0),
            "matriz": confusion_matrix(y, yp, labels=CLASSES).tolist()}


def cv_bayes(treino, atribs, k=5):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    accs = []
    for a, b in skf.split(treino, treino["classe"]):
        m = BayesManual().fit(treino.iloc[a], atribs)
        accs.append(accuracy_score(treino.iloc[b]["classe"].astype(str), m.prever(treino.iloc[b])))
    return float(np.mean(accs))


def treinar_tudo(df=None):
    if df is None:
        df = pd.read_csv(PASTA / "concreto_tratado.csv")
    df = df.copy()
    df["classe"] = df["classe"].astype(str)
    df["usa_sp"] = df["usa_sp"].astype(int).astype(str)
    df["usa_cinza"] = df["usa_cinza"].astype(int).astype(str)

    treino, teste = train_test_split(df, test_size=0.25, stratify=df["classe"], random_state=42)

    sel = {nome: cv_bayes(treino, at) for nome, at in candidatos_bayes.items()}
    escolhido = max(sel, key=sel.get)
    ATRIB_BAYES = candidatos_bayes[escolhido]

    bayes = BayesManual(alpha=1.0).fit(treino, ATRIB_BAYES)
    yb = bayes.prever(teste)

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    Xtr = enc.fit_transform(treino[ATRIB_BAYES])
    nb = CategoricalNB(alpha=1.0, min_categories=[len(c) for c in enc.categories_]).fit(Xtr, treino["classe"])
    ordem = [list(nb.classes_).index(c) for c in bayes.classes]
    p_sk = nb.predict_proba(enc.transform(teste[ATRIB_BAYES]))[:, ordem]
    p_man = bayes.prever_proba(teste)
    dif_sklearn = float(np.abs(p_sk - p_man).max())

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    knn = GridSearchCV(Pipeline([("pad", StandardScaler()), ("knn", KNeighborsClassifier())]),
                       {"knn__n_neighbors": list(range(1, 32, 2)), "knn__weights": ["uniform", "distance"]},
                       cv=cv, scoring="f1_macro").fit(treino[ATRIB_ML], treino["classe"])
    arv = GridSearchCV(DecisionTreeClassifier(random_state=42),
                       {"max_depth": list(range(3, 16)), "min_samples_leaf": [1, 2, 3, 5, 8, 12]},
                       cv=cv, scoring="f1_macro").fit(treino[ATRIB_ML], treino["classe"])

    res = {
        "Bayes (manual)": metricas(teste["classe"], yb),
        "KNN": metricas(teste["classe"], knn.predict(teste[ATRIB_ML])),
        "Árvore de Decisão": metricas(teste["classe"], arv.predict(teste[ATRIB_ML])),
    }
    res["Bayes (manual)"]["cv_treino"] = sel[escolhido]
    res["KNN"]["cv_treino"] = float(knn.best_score_)
    res["Árvore de Decisão"]["cv_treino"] = float(arv.best_score_)

    imp = pd.Series(arv.best_estimator_.feature_importances_, index=ATRIB_ML).sort_values(ascending=False)

    return {"bayes": bayes, "knn": knn.best_estimator_, "arvore": arv.best_estimator_,
            "params_knn": knn.best_params_, "params_arv": arv.best_params_,
            "resultados": res, "selecao_bayes": sel, "bayes_escolhido": escolhido, "dif_sklearn": dif_sklearn,
            "importancias": imp, "n_treino": len(treino), "n_teste": len(teste)}


if __name__ == "__main__":
    r = treinar_tudo()
    print("selecao bayes (acc cv treino):")
    for k, v in r["selecao_bayes"].items(): print("  ", k, round(v, 3))
    print("escolhido:", r["bayes_escolhido"])
    print("dif max manual x sklearn:", r["dif_sklearn"])
    print("knn:", r["params_knn"], " arvore:", r["params_arv"])
    tab = pd.DataFrame({m: {k: v for k, v in d.items() if k != "matriz"} for m, d in r["resultados"].items()}).T
    print(tab.round(3))
    for m, d in r["resultados"].items(): print(m, d["matriz"])
    print(r["importancias"].round(3))
    tab.to_csv(PASTA / "metricas_teste.csv")
    json.dump({"params_knn": r["params_knn"], "params_arv": r["params_arv"], "dif_sklearn": r["dif_sklearn"],
               "selecao_bayes": r["selecao_bayes"], "bayes_escolhido": r["bayes_escolhido"], "matrizes": {m: d["matriz"] for m, d in r["resultados"].items()}},
              open(PASTA / "resumo_modelos.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
