"""Site: classificador de qualidade de vinho tinto com KNN."""
import pandas as pd
import streamlit as st

from vinho import (CAMPOS, CLASSES, NOMES, campos_vazios, carregar_modelo, explicar,
                   medidas_que_mais_separam, nivel_confianca, prever, rotulo, validar)

st.set_page_config(page_title="Qualidade de vinho", page_icon="🍷", layout="centered")


@st.cache_resource
def modelo():
    return carregar_modelo()  # carrega o arquivo salvo; o site nunca treina


MAX_VAZIOS_CONFIANCA = 2  # com mais campos vazios do que isso, a confiança aparece como "incerta"


def pct(x):
    return f"{x * 100:.1f}%".replace(".", ",")


pacote = modelo()
k = pacote["parametros"]["knn__n_neighbors"]
treino = pacote["treino"]

st.title("🍷 Qual é a qualidade deste vinho?")
st.write(
    "Informe as medidas de laboratório de um **vinho tinto**. O site compara com "
    f"{len(treino)} vinhos já avaliados por especialistas e mostra a qualidade provável "
    f"(**baixa, média ou alta**) e os **{k} vinhos mais parecidos**."
)

# ---------- Exemplos ----------
def preencher(classe):
    tipicos = treino[treino["classe"] == classe][pacote["colunas"]].median()
    for coluna, *_ in CAMPOS:
        st.session_state[coluna] = float(tipicos[coluna])


def limpar():
    for coluna, *_ in CAMPOS:
        st.session_state[coluna] = None


st.caption("Sem medidas à mão? Use um exemplo (valores típicos de cada classe nos dados de treino):")
c1, c2, c3, c4 = st.columns(4)
c1.button("Exemplo baixa", on_click=preencher, args=("baixa",), width="stretch")
c2.button("Exemplo média", on_click=preencher, args=("média",), width="stretch")
c3.button("Exemplo alta", on_click=preencher, args=("alta",), width="stretch")
c4.button("Limpar", on_click=limpar, width="stretch")

# ---------- Formulário ----------
with st.form("vinho"):
    colunas_tela = st.columns(3)
    valores = {}
    for i, campo in enumerate(CAMPOS):
        coluna, _, _, ajuda, minimo, maximo, passo, formato = campo
        valores[coluna] = colunas_tela[i % 3].number_input(
            rotulo(campo), min_value=minimo, max_value=maximo, value=None,
            step=passo, format=formato, help=ajuda, key=coluna, placeholder="vazio")
    enviado = st.form_submit_button("Classificar vinho", type="primary", width="stretch")

# ---------- Resposta ----------
if enviado:
    erros, avisos, linha = validar(valores, pacote)
    for erro in erros:
        st.error(erro)
    for aviso in avisos:
        st.warning(aviso)

    if linha is not None:
        vazios = campos_vazios(valores)
        if vazios:
            if len(vazios) == 1:
                texto = f"O campo **{vazios[0]}** ficou vazio e foi preenchido"
            else:
                texto = f"{len(vazios)} campos vazios foram preenchidos ({', '.join(vazios)})"
            st.toast(f"{texto} com o valor típico (mediana) dos vinhos de treino.", icon="ℹ️", duration="long")

        classe, pesos, vizinhos = prever(pacote, linha)
        confianca = nivel_confianca(pacote, pesos)
        cores = {"baixa": "red", "média": "orange", "alta": "green"}
        cores_confianca = {"baixa": "red", "moderada": "orange", "alta": "green"}
        notas = {"baixa": "nota até 5", "média": "nota 6", "alta": "nota 7 ou mais"}

        with st.container(border=True):
            st.markdown(f"## 🍷 Qualidade provável: :{cores[classe]}[{classe.upper()}]")
            st.markdown(f"Parecido com vinhos que receberam **{notas[classe]}** dos especialistas.")
            if len(vazios) > MAX_VAZIOS_CONFIANCA:
                # A taxa de acerto foi medida com as 11 medidas preenchidas: não vale aqui
                st.markdown("**Confiança:** :gray-badge[INCERTA]")
                st.markdown(f"> Com {len(vazios)} campos vazios, a resposta depende muito de valores típicos, "
                            "e não medimos o acerto do modelo nesse caso. Preencha mais medidas para uma resposta melhor.")
            else:
                st.markdown(f"**Confiança:** :{cores_confianca[confianca['nivel']]}-badge[{confianca['nivel'].upper()}]")
                acerto = confianca["acuracia"]
                st.markdown(f"> Quando a votação foi parecida com esta, o modelo acertou cerca de "
                            f"**{round(acerto * 10)} em cada 10** vinhos ({pct(acerto)}).")
                if vazios:
                    st.caption("Com campos vazios, a resposta pode ser menos confiável do que o indicado.")

            st.divider()
            st.markdown("#### Por que esse resultado?")
            itens = explicar(pacote, valores, classe)
            for item in itens:
                if item["combina"]:
                    st.markdown(f":green[✔] **{item['medida']}** {item['valor']} → típico de **{item['classe_parecida']}**")
                else:
                    st.markdown(f":red[✖] **{item['medida']}** {item['valor']} → mais comum em **{item['classe_parecida']}** "
                                f"(típico de {classe}: {item['tipico_prevista']})")
            if not itens:
                st.markdown("Preencha teor alcoólico, acidez volátil, sulfatos ou ácido cítrico para ver esta comparação.")
            st.caption("Comparação das medidas que mais mudam entre as classes com os valores típicos (medianas) "
                       "de cada classe. O KNN decide pelos vizinhos, não por regras de cada medida.")

            st.divider()
            st.markdown("#### Votação dos vinhos mais parecidos")
            contagem = vizinhos["classe"].value_counts()
            for c in CLASSES:
                st.progress(float(pesos[c]), text=f"**{c}**: {pct(pesos[c])} da votação "
                                                  f"({contagem.get(c, 0)} de {k} vinhos)")
            st.caption("Os vinhos mais parecidos pesam mais no voto.")

            with st.expander(f"Ver os {k} vinhos mais parecidos"):
                principais = medidas_que_mais_separam(treino, pacote["colunas"])
                tabela = vizinhos[["classe", "quality", "distância"] + principais].rename(
                    columns={**NOMES, "classe": "Classe", "quality": "Nota", "distância": "Distância"})
                tabela.insert(0, "Posição", range(1, len(tabela) + 1))
                st.dataframe(tabela.round(3), hide_index=True, width="stretch")
                st.caption("Vinhos do treino, já avaliados. Distância: quanto menor, mais parecido "
                           "(calculada com as 11 medidas padronizadas).")

# ---------- Acurácia ----------
st.divider()
st.markdown("### Desempenho do modelo")
a, b, c = st.columns(3)
a.metric("Acurácia no teste", pct(pacote["acuracia_teste"]))
b.metric("Resposta fixa (sempre a classe mais comum)", pct(pacote["acuracia_base"]))
c.metric("Acurácia balanceada", pct(pacote["acuracia_balanceada"]))
st.caption(f"Teste com {pacote['tamanho_teste']} vinhos que o modelo não viu no treino.")

# ---------- Como funciona ----------
def secao_como_funciona():
    p = pacote["parametros"]
    por_distancia = p["knn__weights"] == "distance"
    metrica = "euclidiana" if p["knn__metric"] == "euclidean" else "Manhattan"
    matriz = pd.DataFrame(pacote["matriz_confusao"], index=CLASSES, columns=CLASSES)
    acertos = sum(matriz.loc[c_, c_] for c_ in CLASSES)
    erros = pacote["tamanho_teste"] - acertos
    extremos = matriz.loc["baixa", "alta"] + matriz.loc["alta", "baixa"]
    principais = medidas_que_mais_separam(treino, pacote["colunas"])
    linhas_confianca = "\n".join(
        f"| {n['nivel'].capitalize()} | {round(n['acuracia'] * 10)} em cada 10 ({pct(n['acuracia'])}) |"
        for n in pacote["confianca"])
    linhas_confianca_tecnico = "\n".join(
        f"| {n['nivel']} | {n['vinhos']} | {pct(n['acuracia'])} |" for n in pacote["confianca"])

    st.header("Como funciona")
    st.markdown(f"""
| | |
|---|---|
| **Técnica** | KNN (k vizinhos mais próximos), com K = {k} |
| **Dados** | Wine Quality (UCI), vinhos tintos. **Dados reais, não simulados** |
| **Métrica** | Acurácia no teste: **{pct(pacote["acuracia_teste"])}** |
""")
    simples, tecnico = st.tabs(["🙂 Explicação simples", "🔬 Detalhes técnicos"])

    with simples:
        st.markdown(f"""
#### A ideia
**Vinhos com medidas parecidas tendem a ter qualidade parecida.** Para estimar a qualidade de um
vinho novo, o site procura vinhos parecidos que **já foram avaliados** e vê o que eles receberam.

#### Passo a passo
1. **Você informa** as medidas de laboratório do seu vinho, como álcool, acidez e pH.
2. **O site compara** esse vinho com {len(treino)} vinhos já avaliados.
3. **Escolhe os {k} mais parecidos**, olhando as 11 medidas ao mesmo tempo.
4. **Eles votam.** {"Quanto mais parecido o vinho, mais vale o voto dele." if por_distancia else "Cada vinho tem um voto."}
5. A classe com mais força na votação é a resposta.

Por causa do peso dos votos, a resposta pode ser diferente da classe que aparece em mais vizinhos.

Antes de comparar, o site coloca as medidas em **escalas equivalentes**. Sem isso, uma medida com
números grandes (como o dióxido de enxofre) pesaria muito mais que outra com números pequenos
(como a densidade), só por causa do tamanho dos números.

#### O que significam as respostas
| Qualidade | Nota que os especialistas deram |
|---|---|
| **Baixa** | até 5 |
| **Média** | 6 |
| **Alta** | 7 ou mais |

Esses três grupos foram definidos neste projeto.

#### Posso confiar?
**Use como uma estimativa, não como certeza.** Testamos o modelo com {pacote["tamanho_teste"]} vinhos
que ele não usou como referência, e ele acertou **{acertos}**, cerca de **6 em cada 10**.
Quando errou, quase sempre confundiu grupos vizinhos (como baixa e média). Em {extremos} casos,
trocou baixa por alta ou alta por baixa.

Para comparar: responder sempre o grupo mais comum acertaria cerca de {pct(pacote["acuracia_base"])}.

#### O que é a "confiança"
Ela mostra **o quanto os vinhos parecidos concordaram** na votação. Quando quase todos apontam
para o mesmo grupo, o modelo costuma acertar mais:

| Confiança | O modelo acertou cerca de |
|---|---|
{linhas_confianca}

Esses números vêm de um teste feito só com os vinhos de referência, com todas as medidas preenchidas.
Por isso, com mais de {MAX_VAZIOS_CONFIANCA} campos vazios, a confiança aparece como **incerta**.

#### "Por que esse resultado?"
O site compara algumas medidas do seu vinho com os **valores típicos de cada grupo**. Por exemplo,
vinhos de qualidade alta costumam ter mais álcool. É uma ajuda para entender a resposta: quem decide
é a votação dos vinhos parecidos, que olha todas as medidas juntas.

#### Se faltar uma medida
O site usa um **valor típico** (o valor do meio dos vinhos de referência) e avisa você.
Quanto mais campos vazios, menos a resposta representa o seu vinho.
""")

    with tecnico:
        st.markdown(f"""
#### Dados
- [Wine Quality, UCI](https://archive.ics.uci.edu/dataset/186/wine+quality) — Cortez et al. (2009), licença CC BY 4.0.
  Vinhos tintos portugueses "Vinho Verde".
- 11 entradas numéricas (testes físico-químicos). A nota `quality` é a mediana de pelo menos
  3 avaliações de especialistas, em uma escala de 0 a 10.
- 1.599 linhas, sem valores ausentes. Removemos 240 repetidas: restam **1.359**.
- Alvo: baixa (`quality` ≤ 5), média (= 6) e alta (≥ 7). `quality` **não** é usada como entrada,
  o que seria vazamento de dados.
- Valores extremos foram mantidos.

#### Divisão
80% treino ({len(treino)}) e 20% teste ({pacote["tamanho_teste"]}), estratificada pela classe, com `random_state=42`.

#### Pipeline (scikit-learn)
1. `SimpleImputer(strategy="median")`: preenche valores ausentes.
2. `StandardScaler()`: padroniza cada medida, z = (x − média) / desvio padrão.
3. `KNeighborsClassifier`.

A mediana, a média e o desvio padrão são aprendidos sem usar o conjunto de teste.

#### Escolha dos parâmetros
`GridSearchCV` com validação cruzada estratificada de 5 partes, **só no treino**, usando a acurácia.
Foram testados K de 3 a 31, pesos `uniform` e `distance` e distâncias euclidiana e Manhattan.

**Escolhido:** K = {k} · distância {metrica} · pesos `{p["knn__weights"]}`.

#### Previsão
Distância {metrica} entre os vinhos, nas 11 medidas padronizadas.
{"Com pesos por distância, cada um dos vizinhos vota com peso 1/d (d = distância)." if por_distancia else "Cada vizinho tem o mesmo peso no voto."}
Os percentuais mostrados são a parte de cada classe na soma dos pesos; **não são a chance real de acerto**.

#### Nível de confiança
Calculado com `cross_val_predict` (5 partes) **só no treino**: cada vinho de treino é previsto por um
modelo que não o usou. Os vinhos foram agrupados pelo maior peso da votação, com cortes em
{" e ".join(pct(c_) for c_ in pacote["cortes_confianca"])}, e medimos a proporção de acertos em cada grupo:

| Nível | Vinhos | Acertos |
|---|---|---|
{linhas_confianca_tecnico}

Os cortes foram escolhidos entre poucas opções, olhando esses resultados no treino.

#### "Por que esse resultado?"
Para as {len(principais)} medidas cujas medianas mais mudam entre as classes (em desvios padrão:
{", ".join(NOMES[c_] for c_ in principais)}), o site indica de qual classe o valor informado está mais
perto, comparando com as medianas do treino. É uma descrição, não a regra de decisão do KNN.

#### Resultados
| Medida | Valor |
|---|---|
| Acurácia média na validação (usada na escolha) | {pct(pacote["acuracia_validacao"])} |
| **Acurácia no teste** | **{pct(pacote["acuracia_teste"])}** |
| Acurácia balanceada no teste | {pct(pacote["acuracia_balanceada"])} |
| Referência: sempre a classe mais comum do treino | {pct(pacote["acuracia_base"])} |

A acurácia é a proporção de acertos. A balanceada é a média da proporção de acertos de cada classe.
""")
        st.markdown("**Matriz de confusão (teste):** linhas são a classe verdadeira; colunas, a resposta do modelo.")
        st.dataframe(matriz.rename(index=lambda c_: f"verdadeira: {c_}",
                                   columns=lambda c_: f"modelo: {c_}"), width="stretch")
        por_classe = pd.DataFrame({
            "Classe": CLASSES,
            "Precisão": [pct(matriz.loc[c_, c_] / matriz[c_].sum()) for c_ in CLASSES],
            "Revocação (recall)": [pct(matriz.loc[c_, c_] / matriz.loc[c_].sum()) for c_ in CLASSES],
            "Vinhos no teste": [int(matriz.loc[c_].sum()) for c_ in CLASSES],
        })
        st.dataframe(por_classe, hide_index=True, width="stretch")
        st.markdown(f"""
**Precisão:** das respostas dadas para a classe, quantas estavam certas.
**Revocação:** dos vinhos que são da classe, quantos o modelo encontrou.
Dos {erros} erros, {erros - extremos} foram entre classes vizinhas.
""")

    st.markdown("""
#### Limitações
- Vale para vinhos tintos parecidos com os "Vinho Verde" usados nos dados.
- A nota é uma avaliação sensorial, e avaliações podem variar.
- Há menos vinhos de qualidade alta, e as classes se sobrepõem nas medidas.
- É preciso ter medidas de laboratório.
- O KNN é sensível a valores extremos e dá espaço na distância a medidas que se relacionam entre si.
""")


st.divider()
secao_como_funciona()
