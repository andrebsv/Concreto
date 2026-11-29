import numpy as np
import pandas as pd


class BayesManual:

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, df, atributos, alvo="classe"):
        self.atributos = list(atributos)
        self.alvo = alvo
        y = df[alvo].astype(str)
        self.classes = [c for c in ["Baixa", "Média", "Alta"] if c in set(y)]
        self.N = len(df)
        self.cont_classe = y.value_counts().reindex(self.classes)
        self.priori = self.cont_classe / self.N
        self.valores = {}
        self.verossim = {}
        self.contagens = {}
        for a in self.atributos:
            vals = sorted(df[a].astype(str).unique())
            self.valores[a] = vals
            K = len(vals)
            tab = pd.crosstab(df[a].astype(str), y).reindex(index=vals, columns=self.classes, fill_value=0)
            self.contagens[a] = tab
            self.verossim[a] = (tab + self.alpha) / (self.cont_classe + self.alpha * K)
        return self

    def passo_a_passo(self, x):
        linhas = []
        for c in self.classes:
            lin = {"classe": c, "P(C)": self.priori[c]}
            prod = self.priori[c]
            for a in self.atributos:
                v = str(x[a])
                if v in self.verossim[a].index:
                    p = self.verossim[a].loc[v, c]
                else:
                    p = self.alpha / (self.cont_classe[c] + self.alpha * (len(self.valores[a]) + 1))
                lin[f"P({a}={v}|C)"] = p
                prod = prod * p
            lin["P(C)·∏P(xi|C)"] = prod
            linhas.append(lin)
        t = pd.DataFrame(linhas).set_index("classe")
        evid = t["P(C)·∏P(xi|C)"].sum()
        t["P(X)"] = evid
        t["P(C|X)"] = t["P(C)·∏P(xi|C)"] / evid
        return t

    def prever_proba(self, df):
        res = []
        for _, row in df.iterrows():
            res.append(self.passo_a_passo(row)["P(C|X)"].values)
        return np.array(res)

    def prever(self, df):
        p = self.prever_proba(df)
        return np.array(self.classes)[p.argmax(axis=1)]
