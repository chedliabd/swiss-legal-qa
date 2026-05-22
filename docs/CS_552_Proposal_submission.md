# Mitigating Hallucinations in Multilingual Legal QA: A Comparative Study

## Abstract
Legal question answering is a high-stakes task:
even specialized retrieval-augmented systems
hallucinate at rates of 17–33% [1].  We con-
duct  a  comparative  study  of  three  legal  QA
pipelines for the multilingual Swiss legal sys-
tem — a zero-shot baseline, a standard RAG
system, and a RAFT-based pipeline augmented
with a Judge LLM for answer verification. Our
goal is to systematically measure the contribu-
tion of retrieval, domain fine-tuning, and verifi-
cation to hallucination reduction across Swiss
legal corpora in five languages.
## 1  Introduction
The Swiss legal system operates across five lan-
guages and multiple jurisdictional layers, yet ex-
isting legal NLP architectures are overwhelmingly
monolingual [2,3]. Even specialized RAG-based
commercial tools still hallucinate significantly [1],
and hybrid approaches such as Knowledge Graph-
enhanced pipelines [4] have not been evaluated on
multilingual corpora of this complexity. Standard
RAG fails because retrievers surface irrelevant con-
text with no fine-tuning signal to distinguish oracle
from distractor documents [5,6]. We address this
with RAFT [7,8] paired with a verification Judge
## LLM [9].
## 2  Approach
Data:Our retrieval corpus combines three Swiss
legal sources:rcds/swiss_legislation(federal
and cantonal statutes) [10],rcds/swiss_rulings
(969,000+ court decisions across five languages)
[10], and the Swiss Code of Obligations (SR 220)
from Fedlex [11] parsed into 1,598 article-level
chunks,  all indexed in a FAISS vector database.
We synthesize a validation set of QA pairs with
oracle and distractor documents for RAFT training
and evaluation.
System  architectures:    We    compare    three
pipelines on Apertus-8B-Instruct [12].
(1) Baseline   –   zero-shot   prompting   with   no
retrieval.
(2) Standard RAG – top-kchunks retrieved via
cosine  similarity  over  multilingual  embeddings,
prepended to the prompt.
(3) RAFT  [7]  –  fine-tune  the  generative  model
using  LoRA  or  QLoRA  [13,14].    By  training
on  queries  paired  with  both  “oracle”  (relevant)
and   “distractor”   (irrelevant)   documents,    we
force  the  model  to  ignore  noise  and  generate
Chain-of-Thought (CoT) responses grounded in
citations  [7].   This  forces  the  model  to  identify
the correct legal source while ignoring misleading
context. At inference time, the generated response
is passed to a Judge LLM fine-tuned via SFT to
ensure groundedness and legal admissibility before
returning the final answer [15].
Evaluation:    We evaluate retrieval precision via
LegalBench-RAG  [16],  citation  faithfulness  via
CitaLaw [17], and hallucination rate via LLM-as-
a-Judge [18, 19, 20].
## 3  Project Timeline
Milestone 1:   Setup  the  RCP  environment  and
zero-shot baseline (Loïc); preprocess Swiss legal
datasets  (swiss_legislation,swiss_rulings,
SR  220  from  Fedlex)  and  build  the  FAISS  re-
triever (Aziz); generate the RAFT training dataset
(QA pairs with oracle and distractor documents)
(Chedly); implement the LLM-as-a-Judge evalua-
tion loop (Léo).
Milestone 2: Run QLoRA fine-tuning on the RCP
cluster  (Loïc  &  Chedly);  conduct  comparative
evaluations and ablation studies across all three
pipelines (Aziz & Léo);  write the final research
report, deploy a web interface where users submit
legal questions in any Swiss national language and
receive grounded, cited answers in real time (all).

## References
## [1]
## Varun Magesh, Faiz Surani, Matthew Dahl, Mirac
Suzgun,  Christopher  D.  Manning,  and  Daniel  E.
Ho.   Hallucination-Free?   Assessing  the  Reliabil-
ity of Leading AI Legal Research Tools, May 2024.
arXiv:2405.20362 [cs].
[2]Jinqi Lai, Wensheng Gan, Jiayang Wu, Zhenlian Qi,
and Philip S. Yu. Large Language Models in Law: A
Survey, November 2023. arXiv:2312.03718 [cs].
[3]Zhitian Hou, Zihan Ye, Nanli Zeng, Tianyong Hao,
and Kun Zeng. Large Language Models Meet Legal
## Artificial Intelligence:  A Survey, September 2025.
arXiv:2509.09969 [cs].
[4]Jiaxi Cui, Munan Ning, Zongjian Li, Bohua Chen,
Yang Yan, Hao Li, Bin Ling, Yonghong Tian, and
Li  Yuan.   Chatlaw:  A  Multi-Agent  Collaborative
Legal Assistant with Knowledge Graph Enhanced
Mixture-of-Experts  Large  Language  Model,  May
- arXiv:2306.16092 [cs].
## [5]
Matthew Dahl, Varun Magesh, Mirac Suzgun, and
## Daniel E. Ho. Large Legal Fictions: Profiling Legal
Hallucinations  in  Large  Language  Models.  Jour-
nal of Legal Analysis, 16(1):64–93, January 2024.
arXiv:2401.01301 [cs].
## [6]
Jonathan Li, Rohan Bhambhoria, Samuel Dahan, and
Xiaodan Zhu.  Experimenting with Legal AI Solu-
tions: The Case of Question-Answering for Access
to Justice, September 2024. arXiv:2409.07713 [cs].
[7]Tianjun Zhang, Shishir G. Patil, Naman Jain, Sheng
Shen, Matei Zaharia, Ion Stoica, and Joseph E. Gon-
zalez. RAFT: Adapting Language Model to Domain
Specific RAG, June 2024. arXiv:2403.10131 [cs].
[8]Hanjie Ma, Yuhang Lu, Zhengdong Xiao, Jie Feng,
Haixiang Zhang, and Jian Yu.  SDD-LawLLM: Ad-
vancing Intelligent Legal Systems Through Synthetic
Data-Driven Fine-Tuning of Large Language Models.
## Electronics, 14(4):742, February 2025.
[9]Zhan Su, Fengran Mo, Jinghan Zhang, Yuchen Hui,
Jiaao Sun, and Jian-yun Nie.  Parametric Retrieval-
Augmented  Generation  using  Latent  Routing  of
LoRA Adapters, January 2026.  arXiv:2511.17044
## [cs].
## [10]  Joelson Rasiah, Rasmus Matoshi, Palash Soni, An-
gela Cryan, Kevin Ashley, and Matthias Grabmair.
SCALE: Scaling content-based legal judgment pre-
diction, 2023.
[11]Swiss Federal Chancellery.   Fedlex:  The federal
chancellery  publication  platform  for  federal  law,
## 2026.
## [12]
Project Apertus. Apertus: Democratizing open and
compliant  llms  for  global language  environments,
## 2025.
## [13]
## Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan
Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and
Weizhu Chen. LoRA: Low-rank adaptation of large
language models.
[14]Tim Dettmers,  Artidoro Pagnoni,  Ari Holtzman,
and Luke Zettlemoyer. QLoRA: Efficient Finetuning
of Quantized LLMs, May 2023. arXiv:2305.14314
## [cs].
[15]Linze Chen,  Yufan Cai,  Zhe Hou,  and Jin Song
Dong.Towards  Trustworthy  Legal  AI  through
LLM Agents and Formal Reasoning, March 2026.
arXiv:2511.21033 [cs].
[16]Nicholas    Pipitone    and    Ghita    Houir   Alami.
LegalBench-RAG:   A   Benchmark   for   Retrieval-
Augmented Generation in the Legal Domain, August
- arXiv:2408.10343 [cs].
## [17]
Kepu Zhang, Weijie Yu, Sunhao Dai, and Jun Xu.
CitaLaw:  Enhancing LLM with Citations in Legal
## Domain.  In Wanxiang Che, Joyce Nabende, Ekate-
rina Shutova, and Mohammad Taher Pilehvar, editors,
Findings of the Association for Computational Lin-
guistics: ACL 2025,  pages 11183–11196,  Vienna,
Austria, July 2025. Association for Computational
## Linguistics.
[18]Anu Pradhan, Alexandra Ortan, Apurv Verma, and
Madhavan Seshadri. LLM-as-a-Judge: Rapid Eval-
uation  of  Legal  Document  Recommendation  for
Retrieval-Augmented Generation, September 2025.
arXiv:2509.12382 [cs].
[19]Sher  Badshah  and  Hassan  Sajjad.Reference-
Guided  Verdict:    LLMs-as-Judges  in  Automatic
Evaluation  of  Free-Form  QA.In  Chen  Zhang,
## Emily Allaway, Hua Shen, Lesly Miculicich, Yin-
qiao Li, Meryem M’hamdi, Peerat Limkonchotiwat,
## Richard He Bai, Santosh T.y.s.s., Sophia Simeng Han,
Surendrabikram  Thapa,  and  Wiem  Ben  Rim,  edi-
tors, Proceedings of the 9th Widening NLP Workshop,
pages 251–267, Suzhou, China, November 2025. As-
sociation for Computational Linguistics.
## [20]
## Manveer Singh Tamber, Forrest Sheng Bao, Chenyu
## Xu,  Ge Luo,  Suleman Kazi,  Minseok Bae,  Miao-
ran Li, Ofer Mendelevitch, Renyi Qu, and Jimmy
Lin. Benchmarking LLM Faithfulness in RAG with
## Evolving Leaderboards.  In Saloni Potdar, Lina Rojas-
Barahona, and Sebastien Montella, editors, Proceed-
ings of the 2025 Conference on Empirical Methods in
Natural Language Processing: Industry Track, pages
799–811, Suzhou (China), November 2025. Associa-
tion for Computational Linguistics.