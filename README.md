# Final Milestone: Fused CUDA Kernel for High-Throughput Vector Search

**Link to source code: [CSC612M_G4_Integrating_Project_refactored_nsys.ipynb](https://drive.google.com/file/d/1PPxittdIOG6uX1lgiB1YuC-JODCu1aJ1/view?usp=sharing)**

**Link to presentation slides: [CSC612M_G4_Integrating_Project](https://canva.link/b9nnlpkci4cshh4)**

## Abstract
Advances in Large Language Models accelerate Retrieval-Augmented Generation (RAG) adoption, driving semantic search workloads that combine vector similarity with relational metadata filters. Existing GPU libraries handle these through post-filtering, which wastes resources on non-matching vectors that risks incomplete top-$K$ results, or pre-filtering, which breaks memory coalescing via non-contiguous vectors. To address these, we designed a single-pass, fused CUDA kernel that integrates bitmask metadata evaluation directly with cosine similarity computation using warp-synchronized early exits, alongside a per-warp top-$K$ variant that eliminates block-wide sorting overhead. We evaluate our kernels against naive CPU/GPU baselines, an unfused post-filtering GPU kernel, and industry-standard FAISS (CPU and GPU) on an arXiv corpus for correctness, and on synthetic generated datasets up to 1,000,000 vectors for scaling. On the arXiv corpus, our per-warp fused kernel achieves 100%, while outperforming sequential CPU, FAISS CPU, and FAISS GPU by 6.9x, 4.9x, and 18.1x, respectively. At 1,000,000 vectors and 1% filter selectivity, fused kernel yields a 22x kernel speedup over unfused post-filtering, with speedups of 31.6x (fused) and 52x (per-warp) over sequential CPU search.

## Dataset Details: ArXiv on Kaggle
For nearly 30 years, ArXiv has served the public and research communities by providing open access to scholarly articles across physics, computer science, and the many disciplines in between, including math, statistics, electrical engineering, quantitative biology, and economics.

The corpus is the first 10,000 papers of the Kaggle arXiv metadata snapshot (April–June 2007). 9,990 papers are searched and 10 are held out as queries. Each paper has a 384-dimensional abstract embedding and 143 possible categories. This corpus is used to identify the kernel’s applicability to real data.

A toy dataset generator (`generate_data.py`) was also created to produce random unit-length vectors, with customizable number of dimensions, bitmask length, and documents. This will be used for testing the performance on varying dataset sizes.

## Input

### Real Dataset
Using the arXiv dataset from Kaggle, the following attributes are extracted from the data: abstract, categories, and id.

The abstract is then transformed into a (1 x 384) vector through a sentence transformer from hugging face `sentence-transformers/all-MiniLM-L6-v2`.

The categories are turned into tags that are packed into a mask using 160 bits through an array of 5, 32 bit integers since the first 10000 rows of the dataset only contains 143 unique categories. A query also is passed as input with a (1 x 384) abstract vector and the tag bitmask.

### Toy Dataset
The toy dataset is through the `generate_data.py` module that produces an (n x 384) matrix that emulates the same matrix formed by the documents of the real dataset. This is done to compare performance in larger datasets.

This also generates (n x 160) bits packed into the same five, 32-bit integer array to also emulate the tags from the real dataset.

The generation can be configurable depending on a query set (abstract vector, tag bitmask) to match a certain percentage of the search space.

## Process
Our fused kernel checks each paper's tags first, and only reads the embedding and computes the similarity of papers that pass. Each block has 256 threads (8 warps), and the papers are split into groups of 32.

1. **Take work from the queue.** Thread 0 of each block calls `atomicAdd(queue, 8)` to claim the next 8 groups, one per warp, so no two blocks get the same papers.
2. **Check the tags.** Each lane checks one paper, and `__ballot_sync` combines the 32 results into one 32-bit number.
3. **Early exit.** If no paper in the group passes, the warp skips it without reading any embedding.
4. **Score the passing papers.** The whole warp computes each dot product together, and `__shfl_down_sync` adds the partial sums.
5. **Keep the best K.** Scores go into a 512-slot shared buffer, which is sorted with a bitonic sort and trimmed to the best K whenever it holds more than 256 entries.
6. **Merge.** A second kernel combines every block's best K into the final top-K.

## Expected Output
The expected output is the top-K candidate papers that contains all tags in the query
- Paper ID
- Similarity score (dot product)

We also check for correctness by comparing the outputs of the proposed kernel against the sequential (naive) CPU search
Execution time comparison will also be done among naive searches, unfused searches, and industry implementation (FAISS)

## What is not working

FAISS is designed only for vector searching. We implemented a tag filter as a workaround to get the same kind of outputs as other searches, so we cannot say that we were able to make a direct comparison. In this case, FAISS serves as another method for tag-filtered search, and not as a test of what it was built to do.

## Actual Output
```
Query 706.1306 [q-bio.NC]: 5 hits, avg 5.8283 ms over 20 runs
  Query abstract:      Cortical neurons are subject to sustained and irregular synaptic activity which causes important fluctuations of the membrane potential (Vm). We review here different methods to characterize this activity and its impact on spike generation. The simplified, fluctuating point-conductance model of synaptic activity provides the starting point of a variety of methods for the analysis of intracellular Vm recordings. In this model, the synaptic excitatory and inhibitory conductances are described by Gaussian-distributed stochastic variables, or colored conductance noise. The matching of experimentally recorded Vm distributions to an invertible theoretical expression derived from the model allows the extraction of parameters characterizing the synaptic conductance distributions. This analysis can be complemented by the matching of experimental Vm power spectral densities (PSDs) to a theoretical template, even though the unexpected scaling properties of experimental PSDs limit the precision of this latter approach. Building on this stochastic characterization of synaptic activity, we also propose methods to qualitatively and quantitatively evaluate spike-triggered averages of synaptic time-courses preceding spikes. This analysis points to an essential role for synaptic conductance variance in determining spike times. The presented methods are evaluated using controlled conductance injection in cortical neurons in vitro with the dynamic-clamp technique. We review their applications to the analysis of in vivo intracellular recordings in cat association cortex, which suggest a predominant role for inhibition in determining both sub- and supra-threshold dynamics of cortical neurons embedded in active networks.
  Best match abstract: We derive rigorous results describing the asymptotic dynamics of a discrete time model of spiking neurons introduced in \cite{BMS}. Using symbolic dynamic techniques we show how the dynamics of membrane potential has a one to one correspondence with sequences of spikes patterns (``raster plots''). Moreover, though the dynamics is generically periodic, it has a weak form of initial conditions sensitivity due to the presence of a sharp threshold in the model definition. As a consequence, the model exhibits a dynamical regime indistinguishable from chaos in numerical experiments.
  706.0077  0.585511  math.DS nlin.CD q-bio.NC
  705.3759  0.581277  q-bio.NC
  705.4316  0.563430  q-bio.NC physics.bio-ph
  706.0163  0.530676  q-bio.NC q-bio.OT
  704.3005  0.496486  q-bio.NC cond-mat.dis-nn
```

## Screenshot from Jupyter Notebook

![alt text](images/cpu-execution.png)

## Comparison

### Execution Time
On the real arXiv data, GPU fused + per-warp leads, while FAISS GPU has the highest mean latency. CPU implementations follow FAISS GPU. On the toy data, CPU implementations take the longest time, while GPU implementations show their advantage on bigger datasets.
![alt text](images/execution-time.png)

### Pass Rate Sweep
Scaling pass rate at K = 5 on 1,000,000 papers shows that the stricter the filter, the more fusion saves
![alt text](images/pass-rate.png)

### Pass Rate Sweep
Scaling dataset size at K = 5 at 1% pass shows that the bigger the dataset, the bigger the gain
![alt text](images/dataset-size.png)

### K Sweep (real arXiv dataset)
Increasing K on the real data (9,990 papers) shows that per-warp is better at lower K, and bitonic performs better at higher K
![alt text](images/k-real.png)

### K Sweep (toy dataset)
Increasing K on the toy data (1,000,000 papers, 10% pass) shows that per-warp is better at lower K, and bitonic performs better at higher K
![alt text](images/k-toy.png)

## Conclusion
In retrieval-augmented generation (RAG), many systems need the most similar documents that also meet certain conditions, such as a subject area. We built a fused CUDA kernel that checks each document's tags first, so the embeddings of documents that fail the filter can be skipped. On the real arXiv data, the fused search was 4.7x faster than the sequential CPU search, and 31.6x faster (52x with per-warp top-K) on 1,000,000 papers from the toy dataset, while returning exactly the same results in every test. Since the gain grows with the size of the dataset, the kernel is most useful for large collections searched under strict conditions, such as access-restricted company documents, legal records, patient records, or related-work search. Future work can test it on full-scale collections, support larger K, and process several queries at once.

---

# Midproject Milestone 2: Fused CUDA Kernel for High-Throughput Vector Search 

## Recap
This project proposes a single-pass, fused CUDA kernel that evaluates metadata predicates and vector similarity within the same GPU execution. The kernel first evaluates lightweight metadata conditions for each candidate document and performs the floating-point similarity only for candidates that satisfy the required conditions. By integrating filtering and similarity computation into a single GPU kernel, the proposed approach aims to reduce unnecessary vector memory accesses, floating-point operations, and intermediate data movement.

## Project Setup

To download dataset, kindly install UV python package manager, then prepare your API keys and upload a `kaggle.json` file in `dataset/.kaggle` folder.
The file should contain the following:
```json
{"username": "your-username", "key": "your-api-key"}
```
Once UV and kaggle is set up run `uv sync` and `uv run scripts/dataset/kaggle.py` in the dataset folder.
*Optionally*, The user may `uv run scripts/dataset/embeddings.py` to encode the embeddings of the abstracts in the first 100000 documents.

## Run Initial Pipeline

To run the initial naive search pipeline, the embeddings parquet must be present in the `data/310` directory

1. To build the C++ Naive Search class, run the following command from root:
```shell
uv run python src/search/setup.py build_ext --inplace
```
2. To run the main file simply execute the following command from root:
```shell
uv run python src\main.py
```


## Midproject Milestones
- [x] **Build document metadata parser/tokenizer for embedding**: Use existing conversions to transform documents into dense arrays of embeddings.
- [ ] **Develop a fused kernel design**: Multi-threaded implementation of metadata and embedding filtering to the document data. Each thread checks documents from a shared document queue.
- [ ] **Post-optimization**: Handle "Warp Divergence" by clustering and optimize Top-K matches by using per thread arrays.

## Done Milestones
### Dataset Details: ArXiv on Kaggle
For nearly 30 years, ArXiv has served the public and research communities by providing open access to scholarly articles across physics, computer science, and the many disciplines in between, including math, statistics, electrical engineering, quantitative biology, and economics.


### Embeddings
The abstract of each paper was converted by the all-MiniLM-L6-v2 sentence-transformer into a 384-dimensional float vector. The model works by mapping each abstract to a point in a 384-dimensional vector space. Semantically related abstracts are mapped to nearby points within the space. These document and query embeddings are the inputs that the vector search will compute similarity on. Embeddings are exported into a parquet file to be loaded for reusability and to avoid re- encoding the dataset. The dataset was split into 10 query documents to be used against 9990 search documents.

### Naive Search
A CPU brute-force baseline that scores each document with a 384-dimension dot product, applies the tag filter, and keeps the top K.

```
...
class NaiveSearch {
public:
    // vectors: n * dim floats, masks: n * words uint32 words, both row-major.
    NaiveSearch(const float *vectors, const uint32_t *masks, int n, int dim, int words) {
        n_ = n;
        dim_ = dim;
        words_ = words;

        vectors_.assign(vectors, vectors + (size_t)n * dim);
        masks_.assign(masks, masks + (size_t)n * words);
    }
...
```

## Whats Next?
1. Development of Fused Kernel Design
    - Load the 384-dimensional document vectors and 5 element arrays into GPU memory in a SOA layout.
    - Check category arrays before computation of dot-product similarity
    - Top-K results should be obtained
2. Testing and Comparison across baselines - 
We will compare the performance of the fused kernel with the following baselines and implementations provided the dataset:
    - Naive Search (CPU Version)
    - Naive Search (GPU Version)
    - Meta FAISS standard
3. Post-Optimization - 
We will perform post-optimization by reducing warp divergence, tuning the memory access pattern of the SoA layout for coalesced reads, and optimizing top-K selection
---

# Proposal: Fused CUDA Kernel for High-Throughput Vector Search 

## Abstract of your proposed project
Standard vector search engines process relational queries using a multi-pass approach: the GPU calculates floating-point similarity scores (e.g., Cosine Distance) across millions of document embeddings in memory first, before the CPU checks for the metadata conditions to filter out non-matching results. This separation creates severe memory bandwidth bottlenecks and prolongs execution time by writing and reading millions of candidate vectors that may ultimately be discarded.

This project proposes a single-pass, fused custom CUDA kernel that evaluates metadata conditions and vector similarity concurrently within the same GPU execution thread. By performing a bitwise metadata check before floating-point arithmetic, the proposed kernel triggers warp-synchronized early exits, bypassing unnecessary memory fetches and compute cycles for non-matching documents. 

## Description of your proposed project
### What are the inputs to your project?
	
- High-dimensional floating-point array representing N document vectors stored in GPU VRAM
- Metadata bitmask array where individual bits represent categorical attributes
- Query vector along with a target search bitmask representing the required filtering constraints
	
### Proposed process
1. What processes will be parallelized using SIMT (GPU/CUDA) or SIMD-based AVX/AVX2/AVX512 assembly project?

- **Warp-Synchronized Metadata Evaluation**: 
Parallel bitwise and evaluate document metadata bitmasks across GPU threads

- **Vector Distance Arithmetic**: 
Fused dot-product and norm calculations for cosine similarity across vector dimensions

- **In-register score Reduction**:
Parallel reduction of partial vector dot-products using CUDA warp-shuffle primitives (__shfl_down_sync)

- **Parallel Top-K Candidates Selection**
Parallel bitonic sort across thread blocks to isolage the top-K highest similarity scores 
		
2. What existing implementations have been done with the proposed process (i.e., related works)? How would it differ from your proposed implementation if it has been parallelized?

Some famous industrial vector databases and libraries like Meta AI FAISS and NVIDIA cUVS traditionally perform post-filtering (computing distances for all candidates first, then filtering on CPU/GPU in a separate kernel pass) or pre-filtering (filtering indices first, creating sparse memory lookups that break GPU memory coalescing)

Our implementation differs by fusing the relational metadata check directly into the CUDA vector execution thread. By checking bitmasks before performing vector dot-products, our kernel triggers warp-synchronized early exits. 

3. Discuss plans on how to parallelize your proposed process.
Data Layout Optimization: Transform input embeddings into a contiguous Structure of Arrays (SoA) format aligned to 128-byte boundaries to ensure coalesced memory reads across CUDA threads

- **Grid and Block Mapping**: Launch a CUDA grid where 1 CUDA Thread block processes a chunk of document vectors, mapping individual threads to vector dimensions

- **Early-Exit bitmask evaluation**: Thread 0 of each warp evaluates the required bitmask using bitwise AND. If all document candidates within a warp fail the filter, they are immediately “returned”, skipping the floating-point execution entirely

- **Fused Dot-Product & Warp Reduction**: For passing vectors, threads compute element-wise multiplication in parallel registers and sum them across the warp using CUDA intrinsics without using slow global memory

- **Top-K Bitonic Sort**: Leverages bitonic sorting to isolate highest scores before returning results to the host CPU

4. What other processes are in the project but will not be parallelized?

* CPU memory allocation, file I/O operations
* Initial encoding/packing of categorical metadata strings into 32-bit integer bitmasks
* Formatting/Printing of retrieved document IDs

### What are the outputs of your project?
- An array containing the top-K document IDs and their corresponding similarity scores using the custom CUDA kernel
- Performance benchmarking metrics
    - Query Latency
    - Effective Memory Bandwidth
    - Speedup Factors

## Proposed target implementation platform of the proposed project
* NVIDIA GPU
* C/C++, CUDA

## Mid-project milestones of the proposed project
* Build document metadata parser/tokenizer for embedding: Use existing conversions to transform documents into dense arrays of embeddings. 
* Develop Fused Kernel design: Multi-threaded implementation of metadata and embedding filtering to the document data. Each thread checks documents from a shared document queue.
* Post-optimization: Handle "Warp Divergence" by clustering and optimize Top-K matches by using per thread arrays.

## References: 
* [1] [n.d.]. all-minilm-L6-V2. https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
* [2] arXiv.org submitters. 2024. arXiv Dataset. doi:10.34740/KAGGLE/DSV/7548853
* [3] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. In Advances in Neural Information Processing Systems, S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh (Eds.), Vol. 35. Curran Associates,
Inc., 16344–16359.
* [4] Gaurav Gupta, Jonah Yi, Benjamin Coleman, Chen Luo, Vihan Lakshman, and Anshumali Shrivastava. 2023. CAPS: A Practical Partition Index for Filtered Similarity Search. arXiv:2308.15014 doi:10.48550/arxiv.2308.15014
* [5] Chao Jin, Zili Zhang, Xuanlin Jiang, Fangyue Liu, Shufan Liu, Xuanzhe Liu, and Xin Jin. 2026. RAGCache: Efficient Knowledge Caching for Retrieval-Augmented Generation. ACM Transactions on Computer Systems 44, 1, Article 2 (Feb. 2026), 27 pages. doi:10.1145/3768628
* [6] Jeff Johnson, Matthijs Douze, and Hervé Jégou. 2017. Billion-scale similarity search with GPUs. arXiv:1702.08734 [cs.CV] doi:10.48550/arxiv.1702.08734
* [7] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, and Douwe Kiela. 2020. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. In Advances in Neural Information Processing Systems, H. Larochelle, M. Ranzato, R. Hadsell, M.F. Balcan, and H. Lin (Eds.),
Vol. 33. Curran Associates, Inc., 9459–9474. https://proceedings.neurips.cc/paper_files/paper/2020/file/6b493230205f780e1bc26945df7481e5-Paper.pdf
* [8] Hiroyuki Ootomo, Akira Naruse, Corey Nolet, Ray Wang, Tamas Feher, and Yong Wang. 2024. CAGRA: Highly Parallel Graph Construction and Approximate Nearest Neighbor Search for GPUs . In 2024 IEEE 40th International Conference on Data Engineering (ICDE). IEEE Computer Society, Los Alamitos, CA, USA,
4236–4247. doi:10.1109/ICDE60146.2024.00323
* [9] Liana Patel, Peter Kraft, Carlos Guestrin, and Matei Zaharia. 2024. ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data. Proceedings of the ACM on Management of Data 2 (2024), 1–27. doi:10.1145/3654923
* [10] Yuchen Peng, Dingyu Yang, Zhaojing Xie, Ji Sun, Lidan Shou, Ke Chen, and Gang Chen. 2026. SVFusion: A CPU-GPU Co-Processing Architecture for Large-Scale Real-Time Vector Search. arXiv:2601.08528 [cs.DB] doi:10.48550/arXiv.2601.08528
* [11] Rajneesh Verma, Binod Kumar Mishra, Aditya Raj, Varun Garg, and Aakash Kumar. 2025. Enhancing Multi-Document Retrieval Through FAISS Vector Search and NVIDIA NeMo Integration. In 2025 International Conference on Innovations and Emerging Technologies In AI Communication Systems (IETACS). 1366–1372.
doi:10.1109/IETACS68750.2025.11385476
* [12] Jingyi Xi, Chenghao Mo, Benjamin Karsin, Artem Chirkin, Mingqin Li, and Minjia Zhang. 2025. VecFlow: A High-Performance Vector Data Management System for Filtered-Search on GPUs. arXiv:2506.00812 doi:10.48550/arxiv.2506.00812
