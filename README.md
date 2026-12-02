# Classificador de qualidade de vinho (KNN)

Projeto final de Mineração de Dados. O site recebe as medidas de um vinho tinto e mostra a qualidade (baixa, média ou alta), os K vinhos mais parecidos e a acurácia do modelo.

## Situação

Concluído. Análise exploratória (`analise_exploratoria.ipynb`), modelo treinado, avaliado e salvo (`treino.ipynb`), site (`app.py`) publicado no Streamlit Community Cloud, relatório técnico e slides da apresentação.

**Site:** https://classificador-vinho-knn-pk2eebzkanxmt3hp7yyj9z.streamlit.app/

## Modelo

KNN (K=12, distância euclidiana, voto por distância). Classes: baixa (nota até 5), média (6) e alta (7 ou mais). Acurácia no teste: **60,3%** (resposta fixa na classe mais comum: 47,1%).

## Dados

[Wine Quality, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/186/wine+quality), arquivo de vinhos tintos (`dados/winequality-red.csv`).
Cortez, P., Cerdeira, A., Almeida, F., Matos, T. e Reis, J. (2009). Licença CC BY 4.0.

## Relatório

Relatório técnico do projeto (objetivo, análise exploratória, decisões do modelo, resultados e divisão de tarefas): [`docs/relatorio.pdf`](docs/relatorio.pdf) ou [`docs/relatorio.docx`](docs/relatorio.docx).

## Como rodar

```bash
pip install -r requirements.txt
streamlit run app.py
```

Para abrir os notebooks:

```bash
pip install notebook
jupyter notebook treino.ipynb
```

## Arquivos

- `app.py`: tela do site (Streamlit).
- `vinho.py`: campos, validação das entradas e previsão.
- `treino.ipynb`: preparação, treino, avaliação e salvamento do modelo.
- `analise_exploratoria.ipynb`: análise exploratória.
- `modelo/modelo_vinho.joblib`: modelo salvo, carregado pelo site.
- `docs/relatorio.pdf` e `docs/relatorio.docx`: relatório técnico.
- `docs/apresentacao.pdf`: slides da apresentação.

## Uso de IA

Claude Code (Anthropic): planejamento, indicação de cursos, verificação, envio de commits, atualização do README e apoio no código da análise dos dados do treino do modelo e do site.
