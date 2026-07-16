# AI Fraud Detective

Graph-based fraud detection on real Bitcoin transactions, paired with an LLM that turns each flagged case into a plain-language compliance report a human investigator can actually act on.

Most fraud models are black boxes that output a score and nothing else. This project pairs a Graph Neural Network that *finds* suspicious transactions with a language model that *explains* each one, so the output comes with reasoning, not just a number.

---

## The problem

Fraud is rare. In the [Elliptic Bitcoin dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set), only about **10% of labelled transactions are illicit**. That single fact shapes everything: a lazy model that labels every transaction "legitimate" would score 90% accuracy while catching zero fraud. So accuracy is the wrong metric here, and this project is judged on **precision and recall for the fraud class**.

The data is a graph, not a spreadsheet. Each node is a Bitcoin transaction (~204,000 of them, each with 165 anonymised features), and each edge is a flow of Bitcoin from one transaction to the next. That structure matters: illicit money tends to move through connected chains, so a transaction's neighbours carry signal about whether it's fraudulent.

---

## Approach

The project is built in deliberate stages, each one earning the next:

1. **Baseline (no graph).** A logistic regression that looks at each transaction in isolation, ignoring the network entirely. This is the control. You can't claim the graph structure matters until you show what happens without it.
2. **Graph Neural Network.** A two-layer GraphSAGE model that aggregates information from each transaction's neighbours, so it "sees" the two-hop neighbourhood around every node.
3. **LLM reporting layer.** When the GNN flags a transaction, a locally-run language model ([Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)) writes a structured compliance report grounded strictly in the model's own outputs. **The LLM never detects fraud. It only explains what the GNN found.**

Class imbalance is handled with class-weighted loss, so the rare fraud class is weighted more heavily and the model can't ignore it.

---

## Results

Fraud-class performance on the held-out test set:

| Model | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| Baseline (logistic regression, no graph) | 0.192 | 0.872 | 0.315 |
| **GraphSAGE GNN** | **0.537** | **0.621** | **0.576** |

Adding the graph structure **nearly doubled the F1 score** (+83%) and lifted precision from 19% to 54%. In plain terms: the baseline caught most fraud but cried wolf constantly (four out of five flags were false alarms), while the GNN raises far fewer false alarms, which is a much more useful signal for a compliance team drowning in alerts.

This is direct evidence that a transaction's position in the network carries real information about whether it's fraudulent.

---

## Example output

For a transaction the GNN flagged (68.7% fraud probability, 1 connected transaction), the reporting layer produced:

> **Summary:** The flagged transaction has been predicted as illicit (fraud) with a likelihood of 68.7%, indicating substantial evidence of fraudulent activity.
>
> **Risk Assessment:** Given the high fraud probability, the risk level is considered significant...
>
> **Recommended Action:** Immediate investigation is advised, including review of related financial records and enhanced monitoring...

Every figure in the report comes from the GNN and the graph. The LLM fills a fixed structure (Summary, Risk Assessment, Recommended Action) and is instructed to invent nothing.

---

## Tech stack

- **PyTorch** and **PyTorch Geometric** for the GNN implementation
- **GraphSAGE** (`SAGEConv`) as the graph architecture
- **scikit-learn** for the baseline model and evaluation metrics
- **Hugging Face Transformers** for the local LLM reporting layer
- **Elliptic Bitcoin dataset** as the real labelled transaction graph

---

## How to run

The whole pipeline runs top-to-bottom in the notebook on a free Google Colab T4 GPU. No API keys, no paid services, nothing to install locally.

1. Open `AI_Fraud_Detective.ipynb` in Google Colab
2. Set the runtime to GPU (Runtime, then Change runtime type, then T4 GPU)
3. Run all cells (Runtime, then Run all)

The dataset downloads automatically via PyTorch Geometric, and the language model downloads from Hugging Face on first run.

---

## Limitations and next steps

Being honest about what this is and isn't:

- **Evaluation split.** Results use a standard node split. The Elliptic dataset also supports a *temporal* split (train on earlier time steps, test on later ones), which better reflects the real task of predicting future fraud from past data. Moving to a temporal evaluation is the most important next step.
- **The reporting model is small.** Qwen2.5-1.5B is compact enough to run free in Colab, but a larger model or a hosted API would produce more nuanced reports. The small model occasionally phrases things generically despite being instructed to stick to the given facts.
- **The graph is static.** A production system would need to handle new transactions arriving over time. GraphSAGE supports this inductive setting, but it isn't implemented here yet.

---

*Built as a portfolio project exploring the intersection of graph machine learning and interpretable AI for financial compliance.*
