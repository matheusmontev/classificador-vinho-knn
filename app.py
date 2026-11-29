"""Site: classificador de qualidade de vinho tinto com KNN."""
import pandas as pd
import streamlit as st

from vinho import CAMPOS, CLASSES, NOMES, carregar_modelo, prever, rotulo, validar

st.set_page_config(page_title="Qualidade de vinho", page_icon="🍷", layout="centered")


@st.cache_resource
def modelo():
    return carregar_modelo()  # carrega o arquivo salvo; o site nunca treina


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
c1.button("Exemplo baixa", on_click=preencher, args=("baixa",), use_container_width=True)
c2.button("Exemplo média", on_click=preencher, args=("média",), use_container_width=True)
c3.button("Exemplo alta", on_click=preencher, args=("alta",), use_container_width=True)
c4.button("Limpar", on_click=limpar, use_container_width=True)

# ---------- Formulário ----------
with st.form("vinho"):
    colunas_tela = st.columns(3)
    valores = {}
    for i, campo in enumerate(CAMPOS):
        coluna, _, _, ajuda, minimo, maximo, passo, formato = campo
        valores[coluna] = colunas_tela[i % 3].number_input(
            rotulo(campo), min_value=minimo, max_value=maximo, value=None,
            step=passo, format=formato, help=ajuda, key=coluna, placeholder="vazio")
    enviado = st.form_submit_button("Classificar vinho", type="primary", use_container_width=True)

# ---------- Resposta ----------
if enviado:
    erros, avisos, linha = validar(valores, pacote)
    for erro in erros:
        st.error(erro)
    for aviso in avisos:
        st.warning(aviso)

    if linha is not None:
        classe, pesos, vizinhos = prever(pacote, linha)
        frases = {
            "baixa": "Parecido com vinhos que receberam **nota até 5**.",
            "média": "Parecido com vinhos que receberam **nota 6**.",
            "alta": "Parecido com vinhos que receberam **nota 7 ou mais**.",
        }
        st.subheader(f"Qualidade provável: {classe.upper()}")
        st.write(frases[classe])

        contagem = vizinhos["classe"].value_counts()
        st.write(
            f"Entre os **{k} vinhos mais parecidos**: "
            + ", ".join(f"{contagem.get(c, 0)} de qualidade {c}" for c in CLASSES) + ". "
            "Os mais próximos pesam mais na decisão:"
        )
        m = st.columns(3)
        for col, c in zip(m, CLASSES):
            col.metric(f"Peso de {c}", pct(pesos[c]))

        st.info(
            f"O modelo acerta cerca de **6 em cada 10** vinhos ({pct(pacote['acuracia_teste'])} no teste). "
            "Use a resposta como estimativa, não como certeza."
        )

        st.markdown(f"#### Os {k} vinhos mais parecidos")
        tabela = vizinhos.rename(columns=NOMES).rename(
            columns={"quality": "Nota", "classe": "Classe", "distância": "Distância"})
        tabela.insert(0, "Posição", range(1, len(tabela) + 1))
        st.dataframe(tabela.round(4), hide_index=True, use_container_width=True)
        st.caption("Distância: quanto menor, mais parecido. É calculada com as 11 medidas padronizadas. "
                   "Os vinhos vêm do conjunto de treino.")

# ---------- Acurácia ----------
st.divider()
st.markdown("### Desempenho do modelo")
a, b, c = st.columns(3)
a.metric("Acurácia no teste", pct(pacote["acuracia_teste"]))
b.metric("Resposta fixa (sempre a classe mais comum)", pct(pacote["acuracia_base"]))
c.metric("Acurácia balanceada", pct(pacote["acuracia_balanceada"]))
st.caption(f"Teste com {pacote['tamanho_teste']} vinhos que o modelo não viu no treino.")

# ---------- Como funciona ----------
with st.expander("Como funciona", expanded=False):
    p = pacote["parametros"]
    st.markdown(f"""
**Técnica: KNN (k vizinhos mais próximos).** Para um vinho novo, o modelo procura os {k} vinhos
de treino com medidas mais parecidas e faz uma votação com as classes deles. Os vizinhos mais
próximos pesam mais (distância {"euclidiana" if p["knn__metric"] == "euclidean" else "Manhattan"}).

**Dados:** [Wine Quality, UCI](https://archive.ics.uci.edu/dataset/186/wine+quality), vinhos tintos
portugueses "Vinho Verde" (Cortez et al., 2009, licença CC BY 4.0). **São dados reais, não simulados.**
A nota de cada vinho é a mediana de pelo menos 3 avaliações de especialistas.

**Classes (decisão do projeto):** baixa = nota até 5 · média = nota 6 · alta = nota 7 ou mais.

**Preparação:**
1. Removemos as linhas repetidas (1.599 → 1.359 vinhos).
2. Separamos 80% para treino e 20% para teste, mantendo a proporção das classes.
3. Campos vazios recebem a mediana do treino.
4. As medidas são padronizadas, para que nenhuma pese mais só por estar em uma escala maior.
5. O K foi escolhido por validação cruzada em 5 partes, usando só o treino.

**Métrica:** acurácia, a proporção de vinhos do teste classificados corretamente:
**{pct(pacote["acuracia_teste"])}**, contra {pct(pacote["acuracia_base"])} de um modelo que sempre
responde a classe mais comum.
""")
    st.markdown("**Matriz de confusão (teste)** — linhas: classe verdadeira; colunas: resposta do modelo.")
    matriz = pd.DataFrame(pacote["matriz_confusao"],
                          index=[f"verdadeira: {c}" for c in CLASSES],
                          columns=[f"modelo: {c}" for c in CLASSES])
    st.dataframe(matriz, use_container_width=True)
    st.markdown("""
A maioria dos erros acontece entre classes vizinhas (baixa e média, média e alta).

**Limitações:**
- Vale só para vinhos tintos parecidos com os "Vinho Verde" da base.
- A nota é uma avaliação sensorial: especialistas podem discordar.
- Há poucos vinhos de qualidade alta, e as classes se sobrepõem nas medidas.
- É preciso ter medidas de laboratório para usar o site.
""")
