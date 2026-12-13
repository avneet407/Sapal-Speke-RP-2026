# Literature review: isoform-mediated gene–gene relationships in long-read human brain RNA-seq

This review sits alongside the pipeline (gene–gene Spearman → isoform-share-vs-partner-total → asymmetric/silent candidates → InterProScan TF/RBP domain annotation). For each area it covers what the main methods and studies do, how they compare to this project, what could be adopted or used for validation, and the key citations.

Citations marked **[verify]** are ones where I am less sure of the exact year, journal or author list. Check them before you cite them.

---

## 0. Where this project sits

Most isoform-level work asks one of two questions:

1. **Does isoform usage differ between groups?** This is differential transcript usage (DTU) or isoform switching, e.g. case vs control.
2. **What controls isoform usage?** Here genotype is the regulator (sQTL / isoQTL), or a splicing factor's expression or binding is (SF–target networks).

This project asks a third question: **does a gene's isoform composition co-vary with another gene's expression level, and does this happen in one direction only?** The pieces of prior work closest to it are:

- **Saha et al. 2017 (Genome Research)** built GTEx networks that link gene expression nodes to *isoform-ratio* nodes of other genes. This is the most direct precedent (§2, §5).
- **sQTLseekeR (Monlong et al. 2014)** tests a *continuous or categorical variable* against a gene's *whole isoform composition* in a single multivariate test. Its statistical framework translates directly to this setting (§2).
- **Sebestyén et al. 2016** correlated splicing-factor expression with splicing events across tumours to infer SF→target networks (§5).
- **Gandal et al. 2018 (PsychENCODE)** ran isoform-level co-expression and DTU in SCZ/BD/ASD cortex (§2, §3).
- **tappAS / IsoformSwitchAnalyzeR** test domain-level functional consequences of isoform changes (§1, §4).
- **Lambourne et al. (TF isoform ORFeome)** gives experimental evidence that alternative TF isoforms often differ in DNA binding and can act as negative regulators (§4).

The novel part is the combination of **(i) a continuous partner gene as the "condition", (ii) the A→B vs B→A asymmetry, and (iii) domain-level interpretation for TF/RBP mechanisms on a long-read, mostly-novel isoform set.**

---

## 1. Differential transcript usage (DTU) and isoform switching

### What the tools do

| Tool | Statistical model | Unit tested | Functional consequences? | Notes relevant to you |
|---|---|---|---|---|
| **DEXSeq** (Anders, Reyes & Huber 2012) | Negative-binomial GLM with feature × condition interaction | Exon bins, or transcripts used as "features" | No | The standard DTU engine (Love et al. 2018 workflow). The design matrix can take continuous covariates. |
| **DRIMSeq** (Nowicka & Robinson 2016) | **Dirichlet-multinomial (DM)** on transcript counts | Gene-level test (any composition change) plus transcript-level tests | No | Models compositional data explicitly, so it is the natural replacement for "Spearman of a share". It also has a tuQTL mode in which the covariate is a genotype; the same machinery works with a continuous covariate. |
| **satuRn** (Gilis et al. 2021) | Quasi-binomial GLM on usage, with an empirical null | Transcript-level | No | Scales well, has good FDR control in benchmarks, accepts arbitrary design matrices (region, diagnosis, partner-gene expression). |
| **SUPPA2** (Trincado et al. 2018) | ΔPSI with empirical significance against an expression-matched background | Local events and transcript PSI (= your "share") | No | Your share is exactly SUPPA2's transcript PSI. Its event classification (SE, A5/A3, AF/AL, RI, MX) helps say *what kind* of change drives the asymmetry. |
| **DTUrtle** (Tekath & Dugas 2021) | DRIMSeq + stageR wrapper | Gene, then transcript | Partial (visualisation) | Explicitly supports long-read input. |
| **tappAS** (de la Fuente et al. 2020) | DIU (differential isoform usage), **DFI (differential feature inclusion)**, co-DIU, functional enrichment | Isoforms *and* annotated features (domains, UTR motifs, NMD, PTMs) | **Yes, central** | From the Conesa lab (same group as SQANTI) and built for long-read / SQANTI output. **DFI tests whether a feature such as a Pfam domain is differentially *included* across conditions.** This is the formal version of your "do the isoforms that move gain or lose the MADS box?" question. Annotations come from IsoAnnotLite, which runs on SQANTI3 output. |
| **IsoformSwitchAnalyzeR** (Vitting-Seerup & Sandelin 2017, 2019) | Switch detection via DEXSeq or satuRn, plus paired isoform comparisons | Pairs of isoforms that switch in opposite directions | **Yes, central**: ORF (CPAT), Pfam domains, signal peptides, IDRs (IUPred2A), NMD sensitivity, switch-consequence enrichment, splicing-type enrichment | "Switch" = one isoform up and another down. This matches your "opposite sign" criterion. It imports GTF/SQANTI output and takes external Pfam/InterProScan results. |
| **stageR** (Van den Berge et al. 2017) | Two-stage screen-then-confirm FDR | Gene, then transcript | n/a | Statistically the right design for your step 3 (see §6). |
| BANDITS (Tiberi & Robinson 2020), rMATS (Shen et al. 2014), LeafCutter (Li et al. 2018) | Bayesian DM with mapping uncertainty / event-level / intron clusters | | | Mostly short-read. LeafCutter's intron-cluster ratios are another compositional representation. |

### How they compare to your approach

- Every DTU tool is designed for **categorical** comparisons, but every GLM- or DM-based one (DEXSeq, DRIMSeq, satuRn) accepts a design matrix. **Partner gene B's (log) total can therefore be a continuous covariate**, with region and diagnosis as extra covariates. This one model (a) respects compositionality, (b) adjusts for confounders in the same model rather than through partial Spearman, and (c) gives a **gene-level test of "A's composition depends on B"**. Your current definition of "asymmetric" (some but not all isoforms significant) is a heuristic stand-in for that gene-level test.
- IsoformSwitchAnalyzeR and tappAS formalise the domain gain/loss step. Your MEF2C result (MADS-less isoforms move opposite to the gene in 93% of pairs) is a "switch with domain loss" in IsoformSwitchAnalyzeR terms, and a significant DFI for the MADS-box feature in tappAS terms.
- Isoform prefiltering matters: Soneson et al. 2016 showed it substantially improves DTU FDR control. Your filter (≥1.5% mean share) is in the range they used. DRIMSeq's default filters are in the same spirit.

### What to adopt or validate against

1. **Sensitivity analysis:** refit step 3 for each significant pair as a DRIMSeq (or satuRn) model: `isoform counts of A ~ log(CPM_B) + region + diagnosis`. Then compare the candidate list to your Spearman-based list.
2. **Run IsoformSwitchAnalyzeR's consequence analysis** on the TF/RBP candidates, with your InterProScan output passed as external domain annotation. It adds NMD sensitivity, IDR and signal-peptide calls that you do not have yet.
3. **Use the tappAS DFI concept** to report, per TF, whether the DNA-binding domain *as a feature* tracks the partner gene. This is a stronger statement than listing the domains of isoforms that happen to be significant.

**Key citations:** Anders S, Reyes A, Huber W (2012) *Genome Res* 22:2008. Nowicka M, Robinson MD (2016) *F1000Research* 5:1356. Gilis J et al. (2021) *F1000Research* 10:374. Trincado JL et al. (2018) *Genome Biol* 19:40. Tekath T, Dugas M (2021) *Bioinformatics* 37:3781. de la Fuente L et al. (2020) *Genome Biol* 21:119. Vitting-Seerup K, Sandelin A (2017) *Mol Cancer Res* 15:1206 and (2019) *Bioinformatics* 35:4469. Van den Berge K et al. (2017) *Genome Biol* 18:151. Soneson C et al. (2016) *Genome Biol* 17:12. Love MI, Soneson C, Patro R (2018) *F1000Research* 7:952. Tiberi S, Robinson MD (2020) *Genome Biol* 21:69.

---

## 2. Isoform-level co-expression, isoform-to-gene correlation, and compositional statistics

### Isoform co-expression and cross-gene isoform networks

- **Saha A, … Engelhardt BE, Battle A (2017), "Co-expression networks reveal the tissue-specific regulation of transcription and splicing", *Genome Res* 27:1843.** This is the closest published analogue. It uses GTEx across tissues. Nodes are gene totals *and* isoform ratios. Networks are estimated by a graphical lasso (conditional dependence) after confounder correction (PC/hidden-factor removal). They report "cross-gene" edges where one gene's expression is linked to another gene's isoform ratios, and these are enriched for RBP/splicing-factor hubs. Compared with your method: they use *conditional* rather than marginal associations, which removes many indirect A–C edges driven by B. They correct hidden confounders before network inference. They do not use the asymmetry or domain-level interpretation. **This is your main comparator: cite it and position your work against it.**
- **Gandal MJ et al. (2018), "Transcriptome-wide isoform-level dysregulation in ASD, schizophrenia, and bipolar disorder", *Science* 362:eaat8127 (PsychENCODE).** Isoform-level WGCNA alongside gene-level WGCNA. Isoform modules captured disease signal missed at gene level, and several were enriched for RBFOX1/NOVA targets and splicing regulators. It also reports DTU in SCZ and BD. This gives direct **validation targets**: are your asymmetric genes (MEF2C, TCF4, FOXP1, …) among their DTU genes or isoform-module hubs?
- **Iancu OD et al. (2015), "Cosplicing network analysis of mammalian brain RNA-Seq data utilizing WGCNA and Mantel correlations", *Front Genet* 6:174.** Defines *gene–gene* similarity from *exon-usage (composition) vectors* using Mantel tests. This is conceptually close to asking whether two genes' compositions co-vary. Your design differs because it compares the *composition of A with the total of B*.
- **Dai C, Li W, Liu J, Zhou XJ (2012), "Integrating many co-splicing networks to reconstruct splicing regulatory modules", *BMC Syst Biol* 6(Suppl 1):S17 [verify]**: co-splicing networks across many datasets.
- Transcript-level WGCNA is now routine (e.g. Gandal 2018; Patowary 2024, §3). With n=45 and ~10⁴ isoforms, Ballouz et al. 2015 (§6) caution that co-expression is noisy below roughly 20–50 samples.

### Isoform QTLs as a template for "continuous regulator → isoform composition"

- **sQTLseekeR (Monlong J, Calvo M, Ferreira PG, Guigó R 2014, *Nat Commun* 5:4698)** and **sQTLseekeR2 (Garrido-Martín D et al. 2021, *PLoS Comput Biol* 17:e1009355)**. These test association between a variable (genotype) and a gene's *entire vector of relative isoform abundances*. They use the **Hellinger distance** (a square-root transform suited to compositions) and a multivariate distance-based ANOVA. The output is **one test per gene rather than per isoform**. **Directly adoptable:** swap genotype for log(CPM_B) (Garrido-Martín's MDS-based extension handles continuous predictors and covariates [verify]). This gives one p-value for "A's composition ~ B" and one for "B's composition ~ A", which is a much cleaner definition of asymmetry than counting significant isoforms.
- **DRIMSeq tuQTL mode** (Nowicka & Robinson 2016), as above.
- **THISTLE (Qi T et al. 2022, *Nat Genet* 54:1355)**: isoform-eQTL/sQTL mapping in brain. **PsychENCODE isoQTL/sQTL** (Wang D et al. 2018 *Science* 362:eaat8464; Gandal 2018). These can back up causal direction (§5).

### Compositional data: what to watch out for

Your isoform shares are a composition: within each gene they sum to 1.

1. **Closure forces opposite signs.** For a gene with *k* isoforms, Σ shares = 1, so Σ_k Cov(share_k, B) = 0. If one isoform's share correlates positively with B, some other isoform *must* correlate negatively. **For a 2-isoform gene, the two shares are perfectly anti-correlated, so both will always be significant with opposite signs.** Your "all significant but opposite signs" branch is therefore partly automatic. Report the number of tested isoforms per asymmetric gene, and treat 2-isoform genes separately.
2. **Spurious correlation (Pearson 1897; Aitchison 1986)** mainly comes from shared denominators. Share_A vs total_B has no shared denominator, so the classic spurious ratio correlation does not directly apply. It does come back if total_A and total_B are correlated, which is true by construction because you only test significant gene pairs. Share noise also depends on total_A (low counts → noisy shares). The partial correlation controlling for the isoform's own gene total partly addresses this, and you could make it the default.
3. **Log-ratio alternatives:**
   - **ALR:** log(iso_k / iso_dominant) vs B. This is directly interpretable as "isoform k relative to the canonical isoform" and suits MEF2C-type stories.
   - **CLR:** log(iso_k / geometric mean of A's isoforms). It needs zero handling: a pseudocount, or Bayesian-multiplicative replacement via the `zCompositions` package.
   - **Proportionality ρ_p** (Lovell et al. 2015; Erb & Notredame 2016; `propr`, Quinn et al. 2017). This is for relationships between parts of the same composition, e.g. isoform-to-isoform within or across genes. It is less suited to share-vs-other-gene-total, but is the right tool if you extend to **isoform-to-isoform** networks.
   - **Dirichlet regression** (`DirichletReg`, Maier 2014; Douma & Weedon 2019, *Methods Ecol Evol* 10:1412) and **Dirichlet-multinomial** (DRIMSeq) model the composition directly as a function of B.
4. Quinn TP et al. (2018) "Understanding sequencing data as compositions: an outlook and review", *Bioinformatics* 34:2870, and Gloor GB et al. (2017) *Front Microbiol* 8:2224 are the standard reviews to cite for the rationale.

**What to adopt:** (a) a multivariate gene-level composition test per direction (sQTLseekeR-style Hellinger distances, or DM regression); (b) ALR relative to the dominant isoform as a robustness check; (c) report the closure constraint openly in Methods.

---

## 3. Long-read transcriptomics of human brain and psychiatric isoform studies

### Pipelines and benchmarks

- **SQANTI (Tardaguila M et al. 2018, *Genome Res* 28:396)** and **SQANTI3 (Pardo-Palacios FJ et al. 2024, *Nat Methods* 21:793)**: structural categories (FSM/ISM/NIC/NNC …) plus a rules/ML filter based on short-read junction support, RT-switching, intrapriming (genomic polyA), and TSS/CAGE and polyA-motif support. **Adopt:** if not already applied, the SQANTI3 rules filter (canonical junctions, short-read junction coverage, no intrapriming) is the accepted answer to "90% novel, possibly artefacts". You could report whether candidate isoforms pass it.
- **LRGASP (Pardo-Palacios FJ et al. 2024, *Nat Methods* 21:1349)**: a community benchmark. Key findings: novel-isoform detection agrees poorly across tools; quantification is better for known isoforms; longer, more accurate reads (PacBio) help. Cite it to frame the novel-isoform reliability caveat.
- Isoform identification tools you may be compared to: IsoQuant (Prjibelski et al. 2023 *Nat Biotechnol*), Bambu (Chen et al. 2023 *Nat Methods*), FLAIR (Tang et al. 2020 *Nat Commun*), TALON (Wyman et al. 2020 bioRxiv), IsoSeq3/Pigeon (PacBio).
- **Long-read proteogenomics (Miller RM et al. 2022, *Genome Res* 32:578 [verify]; Sheynkman lab LRP pipeline / SQANTI-Protein):** CPAT ORF calling on long-read isoforms, protein-level classification, and matching to mass-spec peptides. This is the closest existing pipeline to your step 5 and addresses the "no proteomic evidence" caveat.

### Human brain long-read atlases

- **Leung SK et al. (2021) "Full-length transcript sequencing of human and mouse cerebral cortex identifies widespread isoform diversity and alternative splicing", *Cell Rep* 37:110022.** PacBio Iso-Seq of cortex. Many novel isoforms in disease-relevant genes.
- **Patowary A et al. (2024) "Developmental isoform diversity in the human neocortex informs neuropsychiatric risk mechanisms", *Science* 384:eadh7688 (PsychENCODE2).** PacBio of developing neocortex. Isoform-level networks and risk-gene isoform switching. Most isoforms novel, as in your data. Their adult/fetal isoform switches are a useful reference given that you removed fetal samples.
- **Glinos DA et al. (2022) "Transcriptome variation in human tissues revealed by long-read sequencing", *Nature* 608:353** (GTEx ONT, including brain). Allele-specific and isoform-level variation.
- **Aguzzoli Heberle B et al. (2025) "Mapping medically relevant RNA isoform diversity in the aged human frontal cortex with deep long-read RNA sequencing", *Nat Biotechnol* [verify year]** (ONT, Ebbert lab).
- **Joglekar A et al. (2024) "Single-cell long-read sequencing-based mapping reveals specialized splicing patterns in developing and adult mouse and human brain", *Nat Neurosci* 27:1051** (Tilgner lab). **Important for confounding:** isoform usage is strongly cell-type specific, so in bulk tissue a share change can come from a change in cell-type mix (§6).
- **Targeted long-read panels (your design):** Clark MB et al. (2020) "Long-read sequencing reveals the complex splicing profile of the psychiatric risk gene CACNA1C in human brain", *Mol Psychiatry* 25:37. Hardwick SA et al. (2019) "Targeted, high-resolution RNA sequencing of non-coding genomic regions associated with neuropsychiatric functions", *Front Genet* 10:309 [verify]. Both show that targeted capture finds large numbers of novel brain isoforms.

### Psychiatric isoform studies (validation sources)

- **Gandal 2018** (above): SCZ/BD/ASD isoform DTU and modules.
- **LIBD / BrainSeq short-read cohorts covering your three regions:** Jaffe AE et al. (2018) *Nat Neurosci* 21:1117 (DLPFC, SCZ, transcript-level). Collado-Torres L et al. (2019) *Neuron* 103:203 (DLPFC + hippocampus, SCZ). Benjamin KJM et al. (2022) *Nat Neurosci* 25:1559 (caudate, SCZ [verify year/volume]). Zandi PP et al. (2022) *Nat Neurosci* 25:381 (BD). Your region set (DLPFC/HPC/caudate) and diagnosis groups resemble the LIBD design, so **these much larger short-read datasets (n in the hundreds) are the obvious replication resource.** Test whether share_A ~ total_B for your top candidate pairs replicates using transcript quantifications against your long-read GTF.
- MDD: Labonté B et al. (2017) *Nat Med* 23:1102 (sex-specific transcriptional signatures in depression).
- Brain alternative splicing reviews: Raj B, Blencowe BJ (2015) *Neuron* 87:14. Vuong CK, Black DL, Zheng S (2016) *Nat Rev Neurosci* 17:265.

---

## 4. Functional annotation of isoforms and TF isoform biology

### Domain-level annotation and consequence prediction

- **InterProScan** (Jones P et al. 2014, *Bioinformatics* 30:1236) and **InterPro** (Blum M et al. 2025, *Nucleic Acids Res* 53:D444 [verify]). Your approach of deduplicating identical proteins and scanning them is the standard. Note in the text that **InterPro2GO terms are entry-level, not isoform-level**: a GO term attached to a domain says nothing about whether *this* isoform's copy is functional, e.g. a truncated domain may still match a Pfam HMM.
- **IsoformSwitchAnalyzeR / tappAS** (§1): automated domain gain/loss, NMD and IDR comparisons for each isoform pair.
- **DIGGER** (Louadi Z et al. 2021, *Nucleic Acids Res* 49:D309) and **NEASE** (Louadi Z et al. 2022, *Genome Biol* 23:? [verify]): map exon- and domain-level changes onto domain–domain interactions, so you can ask which interaction partners an isoform loses.
- **Ghadie MA et al. (2017) *PLoS Comput Biol* 13:e1005717**: domain-based prediction of the isoform interactome.
- **NMD:** the 50-nt rule and **NMDetective (Lindeboom RGH et al. 2016 *Nat Genet* 48:1112; 2019 *Nat Genet* 51:1645)**. **Important for your MEF2C interpretation:** an isoform that lacks the MADS box because of a frameshift or early stop may be an **NMD substrate, not a dominant-negative protein.** Flag every candidate isoform with a premature termination codon >50 nt upstream of the last exon–exon junction. IsoformSwitchAnalyzeR does this automatically.
- **APPRIS** (Rodriguez JM et al. 2022 *Nucleic Acids Res* 50:D54) marks principal isoforms. Use it to check whether your "isoform 1 = dominant by share" matches the annotated principal isoform.
- **Sceptical counterpoint:** Tress ML, Abascal F, Valencia A (2017) "Alternative splicing may not be the key to proteome complexity", *Trends Biochem Sci* 42:98. Proteomics detects few alternative isoforms. Cite this when discussing the lack of proteomic evidence.
- **Reyes A, Huber W (2018) "Alternative start and termination sites of transcription drive most transcript isoform differences across human tissues", *Nucleic Acids Res* 46:582.** Most isoform variation is alternative TSS/TES, not internal splicing. **This matters for mechanism:** if the isoforms that move in your asymmetric genes differ in their first exon, the regulator is more likely a **TF acting on an alternative promoter** than an RBP. Classify each switching pair as alternative-first-exon / internal splice / alternative-last-exon (SUPPA2 or SQANTI junction comparisons can do this).

### TF isoforms with different DNA-binding or regulatory properties

- **Yang X et al. (2016) "Widespread expansion of protein interaction capabilities by alternative splicing", *Cell* 164:805.** ORFeome-scale cloning of isoforms. Alternative isoforms often behave like distinct proteins ("functional alloforms") in their interaction profiles.
- **Lambourne L, Mattioli K, Santoso C, … Fuxman Bass JI, Vidal M, Calderwood MA (2025) "Widespread variation in molecular interactions and regulatory properties among transcription factor isoforms", *Mol Cell* [verify; bioRxiv 2024].** This is the TF isoform ORFeome study. Hundreds of TF isoforms were profiled for protein–protein interactions, DNA binding (PBM/Y1H) and transcriptional activity. Many alternative isoforms differ in DNA binding, and a subset act as **negative regulators** of the reference isoform. It is the most direct experimental support for your dominant-negative hypothesis. **Check whether MEF2C, TCF4, FOXP1, SOX5, TCF7L2, MITF or EBF1 isoforms were assayed there.**
- **Corominas R et al. (2014) "Protein interaction network of alternatively spliced isoforms from brain links genetic risk factors for autism", *Nat Commun* 5:3650.** A brain isoform interactome.
- **Classic dominant-negative TF isoforms** (examples for the Introduction): C/EBPβ LIP (Descombes P, Schibler U 1991 *Cell* 67:569). ΔNp63/ΔNp73 (Yang A et al. 1998 *Mol Cell* 2:305). CREM/ICER (Molina CA et al. 1993 *Cell* 75:875). TCF7L2 isoforms lacking β-catenin-binding or C-terminal domains.
- **Isoform-specific literature for your TF hits:**
  - **MEF2C:** alternative exons α1/α2, β and γ. The γ exon encodes a transcriptional repression domain (Zhu B, Gulick T 2004 *Mol Cell Biol* 24:8264 [verify]). Brain-specific splicing changes MEF2C activity. Compare your MADS-less isoforms with these known exons. Are they alternative-TSS products that skip exon 1 or 2 (which encode the MADS/MEF2 domains)?
  - **FOXP1:** the ES-cell-specific exon 18b changes forkhead DNA-binding specificity (Gabut M et al. 2011 *Cell* 147:132) and is repressed by MBNL proteins (Han H et al. 2013 *Nature* 498:241). This is a canonical **RBP → TF-isoform → DNA-binding** example. Your finding that FOXP1's switching isoforms keep the domain is consistent with *altered*, not *lost*, binding.
  - **TCF4:** many N-terminal isoforms from alternative 5′ exons, with different activation domains and subcellular localisation (Sepp M et al. 2011 *PLoS One* 6:e22138).
  - **MITF:** promoter-specific isoforms (MITF-A/-M/-H …) with distinct N-termini (Goding CR, Arnheiter H 2019 *Genes Dev* 33:983).

**What to adopt:** NMD flagging, event-type classification (TSS vs splice), and cross-referencing with the TF isoform ORFeome data. Together these turn "isoform lacks MADS box" into a mechanism someone can check.

---

## 5. Inferring regulatory mechanism (TF/RBP → partner) from co-expression plus isoform structure

### Splicing-factor → target inference

- **Sebestyén E et al. (2016) "Large-scale analysis of genome and transcriptome alterations in multiple tumors unveils novel cancer-relevant splicing networks", *Genome Res* 26:732.** Correlates splicing-factor expression with event PSI across tumours to build SF–event networks, then checks them against RBP motifs and CLIP. **Structurally the same as your step 3 when gene B is an RBP.** Their validation strategy (motif/CLIP enrichment near regulated events) is directly adoptable.
- **Saha et al. 2017** (§2): cross-gene isoform-ratio edges enriched for RBP hubs.
- **Network inference with directionality:** ARACNe (Margolin AA et al. 2006 *BMC Bioinformatics* 7:S7) uses the data-processing inequality to remove indirect edges. VIPER (Alvarez MJ et al. 2016 *Nat Genet* 48:838) infers regulator activity from targets. GENIE3 (Huynh-Thu VA et al. 2010 *PLoS One* 5:e12776) and SCENIC (Aibar S et al. 2017 *Nat Methods* 14:1083) are TF→target methods with motif pruning. None works natively at isoform level, but the ARACNe idea (prune A–C if explained by A–B–C) addresses the hub-gene issue.

### Orthogonal evidence to validate asymmetric pairs

- **RBP → target (when the silent gene B is an RBP):** ENCODE RBP knockdown RNA-seq and eCLIP for ~150 RBPs (Van Nostrand EL et al. 2020 *Nature* 583:711). Does knocking down B change A's isoform usage, and does B bind A's pre-mRNA? Further sources: POSTAR3 (Zhao W et al. 2022 *Nucleic Acids Res* 50:D287), ENCORI/starBase. Brain RBP target sets: RBFOX1 (Weyn-Vanhentenryck SM et al. 2014 *Cell Rep* 6:1139; Lee JA et al. 2016 *Neuron* 89:113), NOVA (Zhang C et al. 2010 *Cell* 141:? [verify] / Ule J et al. 2005), SRRM4 microexons (Irimia M et al. 2014 *Cell* 159:1511), MBNL (Han 2013).
- **TF → target (when the silent gene B is a TF regulating A's promoter usage):** CollecTRI (Müller-Dott S et al. 2023 *Nucleic Acids Res* 51:10934), DoRothEA (Garcia-Alonso L et al. 2019 *Genome Res* 29:1363), ENCODE / ChIP-Atlas peaks, and JASPAR motifs at **A's alternative TSSs specifically**. This pairs naturally with the TSS-vs-splice classification in §4.
- **When gene A is the TF (your MEF2C model):** the prediction is that A's DNA-binding-competent isoform share should correlate with B *only if B is a known A target*. Test enrichment of your partner genes among MEF2C ChIP/CollecTRI targets, comparing MEF2C partners where MADS⁺ isoforms track the partner vs where MADS⁻ isoforms do.
- **Causal direction from genetics:** trans-eQTL / isoQTL-based Mendelian randomisation, or colocalisation of B's eQTL with A's sQTL (PsychENCODE, GTEx v8 sQTL; GTEx Consortium 2020 *Science* 369:1318). Not feasible at n=45, but you can propose it as future work or check public summary statistics.

---

## 6. Statistical issues

### Multiple testing under dependence

- **BH (Benjamini & Hochberg 1995 *JRSS-B* 57:289)** controls FDR under independence and under **positive regression dependence (PRDS)** (Benjamini & Yekutieli 2001 *Ann Stat* 29:1165). **BY** controls FDR under arbitrary dependence, but at a cost: it effectively uses α / Σ(1/i) ≈ α / (ln m + 0.577). For m ≈ 264,600 that is **≈ α/13**, a large power loss at n=45.
- Simulation studies find BH is robust for correlated test statistics typical of genomics (Kim KI, van de Wiel MA 2008 *BMC Bioinformatics* 9:114; Farcomeni A 2008 *Stat Methods Med Res* 17:347). Two-sided tests do not formally satisfy PRDS, which is the main argument for BY.
- **Recommended:** keep BY as the conservative primary analysis if you prefer, but (a) report BH counts as a sensitivity analysis, and (b) best of all, use a **permutation-based FDR**. Permuting B's sample labels relative to A keeps all within-gene dependence and gives an empirical null for the whole step-3 procedure, including the asymmetry definition.
- **Selective inference (important):** step 3 is run only on pairs selected in step 2b. This is a hierarchical / "families selected by a screen" problem. The appropriate frameworks are **Benjamini & Bogomolov (2014) "Selective inference on multiple families of hypotheses", *JRSS-B* 76:297** and **stageR** (Van den Berge 2017). With a single BY over all 261,000 isoform tests, the error rate is defined for an *unselected* set. Using stageR-type control would also give a principled gene-level-then-isoform-level procedure.
- **"Silent" defined by non-significance:** absence of significance is not evidence of no effect, and with n=45 and BY the silent side is underpowered by design. Asymmetry should be **tested directly**. Options: compare the two directions' composition-test statistics, test the difference between dependent correlations (Steiger JH 1980 *Psychol Bull* 87:245; Zou GY 2007 *Psychol Methods* 12:399), or use an equivalence bound (TOST) on the silent side.

### Correlation in small post-mortem cohorts

- Ballouz S, Verleyen W, Gillis J (2015) "Guidance for RNA-seq co-expression network construction and analysis: safety in numbers", *Bioinformatics* 31:2123: co-expression reproducibility rises steeply with n, and n≈45 is at the low end.
- At n=45, |ρ| ≈ 0.29 reaches nominal p=0.05. Under BY the threshold is much higher, so only strong effects survive (an effect-size filter in practice). Report bootstrap CIs on key ρ values, and use exact or permutation p-values for Spearman with ties or zero inflation.
- **Repeated measures:** if the 45 samples come from fewer donors across 3 regions, samples are not independent. Use repeated-measures correlation (`rmcorr`; Bakdash JZ, Marusich LR 2017 *Front Psychol* 8:456), a linear mixed model with a donor random effect, or per-region analyses combined by meta-analysis. **Between-region mean differences alone can create strong gene–gene correlations (a Simpson's-paradox structure).** Region-stratified or region-residualised analysis should arguably be primary, not exploratory.

### Confounders: cell type, region, RNA quality

- **Cell-type composition drives much bulk co-expression:** Kelley KW et al. (2018) *Nat Neurosci* 21:1171. Farahbod M, Pavlidis P (2020) *Genome Res* 30:849 ("Untangling the effects of cellular composition on coexpression analysis"). Because isoform usage is cell-type specific (Joglekar 2024), **a shift in neuron/glia proportions changes both gene B's total and gene A's isoform shares.** This produces an apparent asymmetry with no regulation. Hub genes are a warning sign. MEF2C is strongly enriched in excitatory neurons and microglia, and EBF1 is a vascular/mural-cell-enriched TF in brain single-cell atlases [verify for your panel]. These are exactly the genes you would expect to dominate if composition were the driver.
- **Deconvolution options:** marker-gene scores (BRETIGEA; McKenzie AT et al. 2018 *Sci Rep* 8:8868), MuSiC (Wang X et al. 2019 *Nat Commun* 10:380), CIBERSORTx (Newman AM et al. 2019 *Nat Biotechnol* 37:773), Bisque/hspe. Brain-specific benchmarks: Sutton GJ et al. (2022) *Nat Commun* 13:1358. Huuki-Myers LA et al. (2025) *Genome Biol* [verify] (DLPFC, LIBD multi-assay benchmark). Your 816-gene panel may contain enough marker genes for a marker-score approach. Check its coverage of canonical neuron, astrocyte, oligodendrocyte, microglia and endothelial markers.
- **Hidden-confounder removal:** Parsana P et al. (2019) "Addressing confounding artifacts in reconstruction of gene co-expression networks", *Genome Biol* 20:94 regresses top PCs before network inference. This is standard in GTEx/Saha 2017. Freytag S et al. (2015) *BMC Bioinformatics* 16:309.
- **RNA quality / PMI:** qSVA (Jaffe AE et al. 2017 *PNAS* 114:7130) for degradation. RIN and PMI as covariates. For long reads specifically, degradation inflates 5′-truncated reads (ISM categories) and can shift apparent isoform shares toward shorter isoforms. Check whether candidate isoform shares correlate with RIN.
- **Hub-gene bias:** Gillis J, Pavlidis P (2011) "The impact of multifunctional genes on 'guilt by association' analysis", *PLoS One* 6:e17258. Use a degree-preserving permutation, or report results with the top hubs removed.

---

## 7. Prioritised recommendations

Ordered by value for effort, for a Part III timeline:

1. **Cell-type composition check (highest priority).** Compute marker-based cell-type scores. Re-run step 3 as partial Spearman controlling for region + cell-type scores (+ own gene total). See whether MEF2C/MITF/EBF1 dominance survives.
2. **Closure / 2-isoform caveat.** Report the tested-isoform count per asymmetric gene, and treat 2-isoform genes separately.
3. **NMD + event-type classification** for TF/RBP candidate isoforms (IsoformSwitchAnalyzeR, or a simple PTC-position + first-exon comparison). This separates "dominant negative protein" from "NMD decoy" and "alternative promoter".
4. **Gene-level composition test per direction** (DRIMSeq DM regression or sQTLseekeR-style Hellinger test). Define asymmetry as significant in one direction and *significantly weaker* in the other, not just "not significant".
5. **Permutation FDR or stageR / Benjamini–Bogomolov** for the screen-then-test structure. Report BH alongside BY.
6. **External validation:** Gandal 2018 DTU/isoform modules, LIBD BrainSeq replication of top pairs, TF isoform ORFeome (Lambourne et al.) for MEF2C/FOXP1/TCF4, ENCODE RBP KD/eCLIP for RBP pairs, CollecTRI for TF-target enrichment.
7. **SQANTI3 filter status** of candidate isoforms, to pre-empt the "novel isoform artefact" criticism.

---

## Notes on citations

Citations marked **[verify]** need checking for exact year, volume or author list. The rest are well-established references, but confirm page numbers against PubMed when you build the bibliography.
