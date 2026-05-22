# Mitigating Hallucinations in Multilingual Legal QA: A Comparative Study

## 1  Literature Review
1.1  Hallucinations in Legal QA
Integrating LLMs into the legal domain offers un-
precedented opportunities [1], but their tendency to
fabricate case law and misinterpret statutes poses
a critical risk [2,3]. Leading commercial domain-
specific AI tools using RAG still exhibit 17-33%
hallucination rates [4].  This highlights that mit-
igating  hallucinations  requires  more  specialized
architectures rather than simply using off-the-shelf
retrieval systems.
1.2  Advanced RAG and Specialized Legal
## Architectures
RAG grounds responses in authoritative corpora,
significantly outperforming broad internet-search
baselines [5,6]. To optimize retrieval and genera-
tion, recent literature introduces specialized frame-
works: lightweight LLMs are deployed as interme-
diate agents for strict relevance checks and query
refinement [7], while hybrid models partition tasks,
such as pairing T5 for fact-finding generation with
LexiLaw for evidence reasoning [8,1]. To bypass
the costs of full-parameter updates, Law-Neo dy-
namically acquires domain expertise via compos-
ite integration of a lightweight legal model with
a frozen anchor model [9], and ChatLaw employs
a Knowledge Graph-enhanced Mixture-of-Experts
(MoE) multi-agent collaboration to reduce hallu-
cinations  [10,1].   Furthermore,  the  L4L  frame-
work guarantees auditable, hallucination-free con-
clusions by utilizing an LLM to translate case facts
into formal logic,  which is then rigorously veri-
fied by SMT solvers [11]. Despite these advances
and initial explorations into low-resource multilin-
gual RAG [7], the literature predominantly focuses
on monolingual frameworks, leaving a significant
gap in evaluating these architectures on complex,
inherently multilingual legal data.
1.3  Domain Adaptation via PEFT and RAFT
Because  pre-trained  LLMs  struggle  with  dense
legal   syntax,   Parameter-Efficient   Fine-Tuning
(PEFT), specifically LoRA, effectively aligns mod-
els  without  prohibitive  compute  costs.   Pairing
LoRA with synthetic Chain-of-Thought (CoT) data
drastically improves reasoning over retrieved doc-
uments [12].  Furthermore, Retrieval-Augmented
Fine  Tuning  (RAFT)  shifts  the  paradigm  by  in-
tentionally injecting "distractor" documents during
training, teaching the model to ignore irrelevant
context  and  accurately  cite  "oracle"  documents
[13]. To eliminate the context window bottleneck
entirely, further innovations such as Poly-PRAG ex-
plore embedding external knowledge directly into
the model’s parameters without relying on textual
context [14].
## 1.4
Benchmarking Faithfulness and Proposed
## Approach
Evaluating these pipelines requires robust bench-
marking. Isolating the retrieval phase is addressed
by LegalBench-RAG, which emphasizes precise
retrieval by evaluating whether systems can extract
minimal,  highly relevant text segments to avoid
context  window  dilution  and  hallucination  [15],
while CitaLaw evaluates semantic alignment and
citation accuracy end-to-end [16]. To scale these in-
tensive evaluations, researchers increasingly adopt
the "LLM-as-a-Judge" paradigm [17].  However,
automated judges often suffer from inherent limita-
tions which undermine their evaluation reliability
[18]. To accurately detect ungrounded claims, spe-
cialized frameworks leveraging human-annotated
hallucination examples remain necessary to cali-
brate the LLM evaluators [19]. Synthesizing these
advancements,  our  project  uses  calibrated  auto-
mated LLM judges to evaluate hallucination mitiga-
tion specifically within the under-explored context
of multilingual Swiss case law.
## Page 1

Modern Natural Language Processing - Open Project ProposalEPFL – Spring Semester 2026
## References
## [1]
## Jinqi Lai, Wensheng Gan, Jiayang Wu, Zhenlian Qi,
and Philip S. Yu. Large Language Models in Law: A
Survey, November 2023. arXiv:2312.03718 [cs].
[2]Zhitian Hou, Zihan Ye, Nanli Zeng, Tianyong Hao,
and Kun Zeng. Large Language Models Meet Legal
## Artificial Intelligence:  A Survey, September 2025.
arXiv:2509.09969 [cs].
[3]Matthew Dahl, Varun Magesh, Mirac Suzgun, and
## Daniel E. Ho. Large Legal Fictions: Profiling Legal
Hallucinations  in  Large  Language  Models.   Jour-
nal of Legal Analysis, 16(1):64–93, January 2024.
arXiv:2401.01301 [cs].
[4]Varun Magesh, Faiz Surani, Matthew Dahl, Mirac
Suzgun,  Christopher  D.  Manning,  and  Daniel  E.
Ho.   Hallucination-Free?   Assessing  the  Reliabil-
ity of Leading AI Legal Research Tools, May 2024.
arXiv:2405.20362 [cs].
[5]Jonathan Li, Rohan Bhambhoria, Samuel Dahan, and
Xiaodan Zhu.  Experimenting with Legal AI Solu-
tions: The Case of Question-Answering for Access
to Justice, September 2024. arXiv:2409.07713 [cs].
[6]Heydar Soudani, Evangelos Kanoulas, and Faegheh
Hasibi. Fine Tuning vs. Retrieval Augmented Gener-
ation for Less Popular Knowledge. In Proceedings of
the 2024 Annual International ACM SIGIR Confer-
ence on Research and Development in Information
Retrieval in the Asia Pacific Region, pages 12–22,
December 2024. arXiv:2403.01432 [cs].
## [7]
## Muhammad Rafsan Kabir, Rafeed Mohammad Sul-
tan, Fuad Rahman, Mohammad Ruhul Amin, Sifat
Momen, Nabeel Mohammed, and Shafin Rahman.
LegalRAG:  A  Hybrid  RAG  System  for  Multi-
lingual  Legal  Information  Retrieval,  April  2025.
arXiv:2504.16121 [cs].
[8]Weijian Qin and Xudong Luo. A Legal Fact-Finding
Model Based on the T5 and LexiLaw Large Language
Models.  In Proceedings of the 2024 8th International
Conference on Computer Science and Artificial In-
telligence, pages 229–237, Beijing China, December
## 2024. ACM.
[9]Zhihao Liu, Yanzhen Zhu, and Mengyuan Lu.  En-
hancing Legal Expertise in Large Language Models
through Composite Model Integration: The Develop-
ment and Evaluation of Law-Neo. In Nikolaos Ale-
tras, Ilias Chalkidis, Leslie Barrett, C
## ̆
at
## ̆
alina Goant
## ,
## ̆
a,
## Daniel Preot
## ,
iuc-Pietro, and Gerasimos Spanakis, ed-
itors, Proceedings of the Natural Legal Language
Processing  Workshop  2024,  pages  33–41,  Miami,
FL, USA, November 2024. Association for Compu-
tational Linguistics.
## [10]
## Jiaxi Cui, Munan Ning, Zongjian Li, Bohua Chen,
Yang Yan, Hao Li, Bin Ling, Yonghong Tian, and
Li  Yuan.   Chatlaw:  A  Multi-Agent  Collaborative
Legal Assistant with Knowledge Graph Enhanced
Mixture-of-Experts  Large  Language  Model,  May
- arXiv:2306.16092 [cs].
## [11]
Linze Chen,  Yufan Cai,  Zhe Hou,  and Jin Song
Dong.Towards  Trustworthy  Legal  AI  through
LLM Agents and Formal Reasoning, March 2026.
arXiv:2511.21033 [cs].
[12]Hanjie Ma, Yuhang Lu, Zhengdong Xiao, Jie Feng,
Haixiang Zhang, and Jian Yu.  SDD-LawLLM: Ad-
vancing Intelligent Legal Systems Through Synthetic
Data-Driven Fine-Tuning of Large Language Models.
## Electronics, 14(4):742, February 2025.
## [13]
## Tianjun Zhang, Shishir G. Patil, Naman Jain, Sheng
Shen, Matei Zaharia, Ion Stoica, and Joseph E. Gon-
zalez. RAFT: Adapting Language Model to Domain
Specific RAG, June 2024. arXiv:2403.10131 [cs].
[14]Zhan Su, Fengran Mo, Jinghan Zhang, Yuchen Hui,
Jiaao Sun, and Jian-yun Nie.  Parametric Retrieval-
Augmented  Generation  using  Latent  Routing  of
LoRA Adapters, January 2026.  arXiv:2511.17044
## [cs].
## [15]
Nicholas    Pipitone    and    Ghita    Houir   Alami.
LegalBench-RAG:   A   Benchmark   for   Retrieval-
Augmented Generation in the Legal Domain, August
- arXiv:2408.10343 [cs].
[16]Kepu Zhang, Weijie Yu, Sunhao Dai, and Jun Xu.
CitaLaw:  Enhancing LLM with Citations in Legal
## Domain.  In Wanxiang Che, Joyce Nabende, Ekate-
rina Shutova, and Mohammad Taher Pilehvar, editors,
Findings of the Association for Computational Lin-
guistics:  ACL 2025,  pages 11183–11196,  Vienna,
Austria, July 2025. Association for Computational
## Linguistics.
[17]Anu Pradhan, Alexandra Ortan, Apurv Verma, and
Madhavan Seshadri. LLM-as-a-Judge: Rapid Eval-
uation  of  Legal  Document  Recommendation  for
Retrieval-Augmented Generation, September 2025.
arXiv:2509.12382 [cs].
[18]Sher  Badshah  and  Hassan  Sajjad.Reference-
Guided  Verdict:    LLMs-as-Judges  in  Automatic
Evaluation  of  Free-Form  QA.In  Chen  Zhang,
## Emily Allaway, Hua Shen, Lesly Miculicich, Yin-
qiao Li, Meryem M’hamdi, Peerat Limkonchotiwat,
## Richard He Bai, Santosh T.y.s.s., Sophia Simeng Han,
Surendrabikram  Thapa,  and  Wiem  Ben  Rim,  edi-
tors, Proceedings of the 9th Widening NLP Workshop,
pages 251–267, Suzhou, China, November 2025. As-
sociation for Computational Linguistics.
[19]Manveer Singh Tamber, Forrest Sheng Bao, Chenyu
## Xu,  Ge Luo,  Suleman Kazi,  Minseok Bae,  Miao-
ran Li, Ofer Mendelevitch, Renyi Qu, and Jimmy
Lin. Benchmarking LLM Faithfulness in RAG with
## Evolving Leaderboards.  In Saloni Potdar, Lina Rojas-
Barahona, and Sebastien Montella, editors, Proceed-
ings of the 2025 Conference on Empirical Methods in
Natural Language Processing: Industry Track, pages
799–811, Suzhou (China), November 2025. Associa-
tion for Computational Linguistics.
## Page 2