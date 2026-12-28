# Autoteste esvazia o corredor?

Modelo compartimental SEIR com autoteste, isolamento, leitos limitados e
corredor, calibrado com a primeira onda de covid-19 no Recife (2020).
Atividade de Epidemiologia Computacional, UFRPE, 2026.2.

## Como rodar

```bash
pip install -r requirements.txt
python experimentos.py     # cerca de 5 min, quase tudo na análise de incerteza
python -m pytest           # 5 testes de verificação
```

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `dados/boletins_recife_2020.csv` | 8 boletins, com o link de cada fonte |
| `modelo.py` | equações, número reprodutivo e Runge-Kutta de conferência |
| `experimentos.py` | ajuste, cenários, figuras e análise de incerteza |
| `test_modelo.py` | conservação, capacidade de leitos, limiar e integrador |
| `resultados/`, `figuras/` | saídas usadas no artigo |

O modelo compara cenários. Não serve para previsão nem para decisão clínica.

## Autoria e uso de IA

Anna Carolina Lopes Dias Coêlho Bejan (BSI, UFRPE). Ferramentas de inteligência
artificial generativa foram usadas no desenvolvimento deste trabalho, incluindo
código e texto.