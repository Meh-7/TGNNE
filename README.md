# TGNNE: topology-aware knowledge graph embeddings

Knowledge graph embedding models such as [TransE](https://proceedings.neurips.cc/paper/2013/hash/1cecc7a77928ca8133fa24680a88d2f9-Abstract.html) and [RotatE](https://arxiv.org/abs/1902.10197) learn from one triple at a time. This project asks what changes when the model also sees higher-order structure: groups of three or four entities that are all connected to each other.

It is the code for a research internship by Mehdi Frahi at LISV, UVSQ Paris-Saclay (June to December 2025). The work is ongoing.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/topology-module-ligh.svg">
    <img src="assets/topology-module-light.svg" width="820" alt="Model diagram, read top to bottom. Entity embeddings are averaged into triangles, triangles into tetrahedra, and tetrahedra back into entities. The result is fused with the base embeddings and scored.">
  </picture>
</p>

1. **Build the complex.** The training triples become an undirected entity graph. Its 3-cliques and 4-cliques become the triangles and tetrahedra of a simplicial complex. This is done once, before training.
2. **Pass messages up.** Each triangle aggregates its three entities, and each tetrahedron aggregates its four triangular faces.
3. **Return to the entities.** Each entity aggregates the tetrahedra it belongs to. This gives it a second embedding, built from the structure around it.
4. **Fuse and score.** The base and topological embeddings are combined in a weighted sum, which the usual scoring function takes as input.

## Approach

**Higher-order structure comes from the graph itself.** Hyper-relational and hypergraph models typically rely on n-ary facts declared in the data. Here, simplices are read directly from the connectivity of ordinary triples, so the method applies to any triple-based graph, including projected ontologies.

**The module is independent of the scorer.** It maps entity embeddings to embeddings of the same size, and leaves the scoring function and loss unchanged. The same encoder runs with TransE, RotatE and DistMult, which makes it possible to study topology separately from the geometry of the embedding space.

**The fusion can be controlled.** Weights can be equal, learned, set by hand or topology only, so the contribution of each part can be tested.

**It runs on dense graphs.** FB15k-237 alone contains about 800,000 tetrahedra. The incidence structure is computed once and reused, and messages are aggregated in chunks to limit memory use.

The model, training loop and filtered evaluation are written in PyTorch, with igraph for clique enumeration and GUDHI for the simplicial complex.

## Findings

Results are for link prediction with equal fusion weights. Each cell shows the published baseline, then the same scorer with topology.

| Dataset | Scorer | Mean Rank (lower is better) | MRR (higher is better) |
|---|---|:---:|:---:|
| FB15k-237 | TransE | 357 → **174** | **.294** → .248 |
| FB15k-237 | RotatE | 177 → **175** | **.338** → .271 |
| WN18RR | TransE | 3384 → **2249** | **.226** → .191 |
| WN18RR | RotatE | 3340 → **1235** | **.476** → .232 |

**Topology shifts the ranking globally, at a cost in precision.** Correct entities rank higher on average, but the model separates the very top candidates less well.

**Coverage limits what can be concluded.** The signal only reaches entities that belong to a tetrahedron: about 70% of them in FB15k-237, but fewer than 1% in WN18RR. Topology alone is therefore unlikely to explain the WN18RR gains.

These results are preliminary, because the baselines were not retrained under identical settings. The next steps are matched baselines and tasks that may suit a global structural signal better than link prediction.

## Running the code

Requires Python 3.11. A GPU is recommended; to run without one, set `device: "auto"` in `config.yaml`.

```bash
pip install -r requirements.txt
python data_prep.py --config config.yaml --output-root data   # prepare WN18RR
python main.py --config config.yaml                           # train
```

The dataset, scorer and fusion mode are set in `config.yaml`. The core of the method is in `data_topology.py` (building the complex) and `model.py` (encoder, fusion and scoring).

## Acknowledgements

Supervised by Amar Ramdane-Cherif (LISV, UVSQ Paris-Saclay) and Bikram Pratim Bhuyan (ECE Paris). Released under the [MIT License](LICENSE).
