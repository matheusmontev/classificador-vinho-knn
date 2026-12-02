"""Regras do site: campos, validação das entradas e previsão com o modelo salvo."""
import math

import joblib
import pandas as pd

CAMINHO_MODELO = "modelo/modelo_vinho.joblib"
CLASSES = ["baixa", "média", "alta"]

# coluna no arquivo, nome, unidade, ajuda, menor e maior valor aceitos, passo, formato
CAMPOS = [
    ("fixed acidity", "Acidez fixa", "g/L", "Ácidos que não evaporam facilmente (ácido tartárico).", 0.0, 30.0, 0.1, "%.1f"),
    ("volatile acidity", "Acidez volátil", "g/L", "Ácidos que evaporam (ácido acético). Em excesso, lembra vinagre.", 0.0, 5.0, 0.01, "%.2f"),
    ("citric acid", "Ácido cítrico", "g/L", "Quantidade de ácido cítrico.", 0.0, 5.0, 0.01, "%.2f"),
    ("residual sugar", "Açúcar residual", "g/L", "Açúcar que sobra depois da fermentação.", 0.0, 300.0, 0.1, "%.1f"),
    ("chlorides", "Cloretos", "g/L", "Ligados à quantidade de sal (cloreto de sódio).", 0.0, 2.0, 0.001, "%.3f"),
    ("free sulfur dioxide", "Dióxido de enxofre livre", "mg/L", "Parte livre do conservante SO2. Não pode ser maior que o total.", 0.0, 500.0, 1.0, "%.0f"),
    ("total sulfur dioxide", "Dióxido de enxofre total", "mg/L", "SO2 livre mais o combinado.", 0.0, 500.0, 1.0, "%.0f"),
    ("density", "Densidade", "g/cm³", "Massa por volume. Nos vinhos, fica perto de 1.", 0.9, 1.1, 0.0001, "%.5f"),
    ("pH", "pH", "", "Quanto menor, mais ácido. Vai de 0 a 14.", 0.0, 14.0, 0.01, "%.2f"),
    ("sulphates", "Sulfatos", "g/L", "Quantidade de sulfatos (sulfato de potássio).", 0.0, 5.0, 0.01, "%.2f"),
    ("alcohol", "Teor alcoólico", "% vol.", "Percentual de álcool.", 0.0, 25.0, 0.1, "%.1f"),
]
NOMES = {c[0]: c[1] for c in CAMPOS}


def carregar_modelo(caminho=CAMINHO_MODELO):
    return joblib.load(caminho)


def rotulo(campo):
    _, nome, unidade, *_ = campo
    return f"{nome} ({unidade})" if unidade else nome


def validar(valores, pacote):
    """Confere as entradas. Devolve (erros, avisos, linha pronta para o modelo).

    `valores` é um dicionário {coluna: número ou None}. None significa campo vazio.
    Se houver erros, a linha é None e o site não classifica.
    """
    erros, avisos = [], []
    modelo, treino = pacote["modelo"], pacote["treino"]
    medianas = dict(zip(pacote["colunas"], modelo["imputacao"].statistics_))

    if all(valores.get(c[0]) is None for c in CAMPOS):
        return ["Preencha pelo menos um campo para classificar o vinho."], [], None

    linha = {}
    for coluna, nome, unidade, _, minimo, maximo, *_ in CAMPOS:
        v = valores.get(coluna)
        if v is None:
            linha[coluna] = float("nan")  # o modelo preenche com a mediana do treino
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            erros.append(f"**{nome}** precisa ser um número.")
            continue
        if not math.isfinite(v):
            erros.append(f"**{nome}** precisa ser um número válido.")
            continue
        if v < minimo or v > maximo:
            faixa = f"{minimo:g} e {maximo:g} {unidade}".strip()
            erros.append(f"**{nome}** deve ficar entre {faixa}.")
            continue
        linha[coluna] = v
        menor, maior = treino[coluna].min(), treino[coluna].max()
        if v < menor or v > maior:
            avisos.append(f"**{nome}** ({v:g}) está fora da faixa dos vinhos de treino "
                          f"({menor:g} a {maior:g}). A resposta é menos confiável.")

    if erros:
        return erros, avisos, None

    # Compara SO2 livre e total já com as medianas no lugar dos campos vazios
    livre = linha["free sulfur dioxide"]
    livre = medianas["free sulfur dioxide"] if math.isnan(livre) else livre
    total = linha["total sulfur dioxide"]
    total = medianas["total sulfur dioxide"] if math.isnan(total) else total
    if livre > total:
        return ["O **dióxido de enxofre livre** não pode ser maior que o **total**. "
                "Confira os dois valores (se um deles estiver vazio, preencha-o)."], avisos, None

    return [], avisos, pd.DataFrame([linha], columns=pacote["colunas"])


def prever(pacote, linha):
    """Classe prevista, peso de cada classe na votação e tabela de vizinhos."""
    modelo, treino = pacote["modelo"], pacote["treino"]
    classe = modelo.predict(linha)[0]
    pesos = dict(zip(modelo.classes_, modelo.predict_proba(linha)[0]))

    # O vinho passa pela mesma imputação e padronização antes de procurar vizinhos
    distancias, posicoes = modelo["knn"].kneighbors(modelo[:-1].transform(linha))
    vizinhos = treino.iloc[posicoes[0]].copy()
    vizinhos.insert(0, "distância", distancias[0])
    return classe, pesos, vizinhos


def campos_vazios(valores):
    """Nomes dos campos que o usuário deixou vazios."""
    return [nome for coluna, nome, *_ in CAMPOS if valores.get(coluna) is None]


def nivel_confianca(pacote, pesos):
    """Nível de confiança pelo maior peso da votação, com a taxa de acerto medida na validação."""
    maior = max(pesos.values())
    indice = sum(maior >= corte for corte in pacote["cortes_confianca"])
    return pacote["confianca"][indice]


def medidas_que_mais_separam(treino, colunas, quantidade=4):
    """Medidas cujos valores típicos (medianas) mais mudam entre as classes, em desvios padrão."""
    medianas = treino.groupby("classe")[colunas].median()
    separacao = (medianas.max() - medianas.min()) / treino[colunas].std()
    return list(separacao.sort_values(ascending=False).index[:quantidade])


def explicar(pacote, valores, classe_prevista):
    """Para as medidas que mais separam as classes, diz de qual classe o valor informado é mais típico.

    É uma comparação descritiva com as medianas de cada classe. O KNN decide pelos vizinhos,
    não por regras de cada medida.
    """
    treino, colunas = pacote["treino"], pacote["colunas"]
    medianas = treino.groupby("classe")[colunas].median()
    desvio = treino[colunas].std()
    unidades = {c[0]: c[2] for c in CAMPOS}
    itens = []
    for coluna in medidas_que_mais_separam(treino, colunas):
        v = valores.get(coluna)
        if v is None:
            continue  # campo vazio: não há valor do usuário para comparar
        distancia = ((medianas[coluna] - float(v)).abs() / desvio[coluna]).reindex(CLASSES)
        parecida = distancia.idxmin()
        itens.append({
            "medida": NOMES[coluna],
            "valor": f"{float(v):g}".replace(".", ",") + (f" {unidades[coluna]}" if unidades[coluna] else ""),
            "classe_parecida": parecida,
            "combina": parecida == classe_prevista,
            "tipico_prevista": f"{medianas.loc[classe_prevista, coluna]:.3g}".replace(".", ","),
        })
    return itens
