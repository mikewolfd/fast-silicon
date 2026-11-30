# CLINC150 label-name routing on base M5

The comparison uses EmbeddingGemma-2 and the Laya Typed 421M Neural Engine scorer on Apple M5, macOS 27.2.1, MLX 0.32.5. EmbeddingGemma-2's exported weights SHA-256 was `dc60f43e672ba1a343209371558d91a707f9d29d3dfcc6260c0acfeb69a40395`. Laya's cached Core ML release was `1d06a72b5337033e8708eb778c59e5c203af6b50`. The models and dataset were cached. D1's official-split experiment missed its promotion gates. Its prototype arm did not enter this source comparison.

The control uses the original label shortlist in similarity order. The candidate embeds each name and query alone, retrieves eight names, and shows them in label-index order. Both score the same test utterances with Laya and the legacy floor of 0.7133975. The paired speed run uses fresh processes in A-B-B-A order after model and bucket setup, with the same 550 items in each leg. The caller shape comparison uses one grouped call and shuffled calls of one item through the candidate. An embedder-mode comparison uses the same fixed shortlist order in both modes.

The official CLINC150 plus validation fit contained 3,100 rows. Fit ID SHA-256 `cca16cc9a5ced85e9da0d67ed3e7599bf695c538bd0d66e2b5c3b3b86d873693`. The paired fit showed no movement in maximum cosine or Laya lead over the second-choice probability when changing the outer call grouping. The frozen rule added one float32 step, 0.00000011920929, as the noise band. The confidence margin 0.02447546658 was fitted to the widest fit coverage at 90% precision, using the cosine distance to the floor and one tenth of the Laya gap. It answered 1,953/3,100 on fit (63.00%) with 1,758/1,953 correct (90.02%). The fit-only diagnostic floor of 0.66932744 was unused. Frozen rule SHA-256 `c5f779ed716de47a65025d712e225ca6c1515482367cc22f0c7f63f3d4112cdb`.

Only the tier-1 sample was opened for this package after freezing the rule. All arms share its IDs and their labels. A zero flip rate here can miss rare changes and covers only the measured base M5 and release.

## Gates on CLINC150 tier-1

The label-only candidate is blocked at the coverage gate. It passes the hard accuracy, latency, and grouping checks. The candidate source is kept with the paired evidence for review. The package branch contains the receipt.

| Rule | Accuracy among answers, 95% Wilson interval | Coverage on 550, 95% Wilson interval |
| --- | --- | --- |
| Legacy, similarity order | 418/550, 76.00% [72.26%, 79.38%] | 550/550, 100.00% [99.31%, 100.00%] |
| Candidate, noise band only | 416/550, 75.64% [71.88%, 79.04%] | 550/550, 100.00% [99.31%, 100.00%] |
| Candidate, frozen confidence margin | 315/342, 92.11% [88.76%, 94.52%] | 342/550, 62.18% [58.06%, 66.14%] |

The confidence gate calls for at least 89% accuracy at 68% coverage. Hard accuracy was 0.36 points below the control, within the one-point tolerance. It gained seven and lost nine decisions, paired 95% interval -1.79 to +1.06 points and exact McNemar p=0.804. The candidate returned identical labels, candidates, cosine scores, and choice probabilities on all 550 grouped versus shuffled-singleton calls and on both fresh grouped runs. Zero differences has a one-sided 95% upper bound of 0.54%.

Scoring time in A-B-B-A order was 4.081, 6.529, 6.588, and 4.084 seconds for 550 items in each arm. Mean candidate-to-control ratio was 1.607× with an observed paired range 1.600–1.613×, below the 2× stop rule. The timed runs exclude model and bucket setup, which was 4.00–4.06 seconds for the control and 4.99–5.03 seconds for the candidate. Both paths peaked at 0.997 GB MLX allocation during these four measurements.

Tier-1 test IDs SHA-256 `c7a5e6a2ba2ef7ba0788523d820036b3bc970479835a83fc3a9b520b2103b076`. The profile decision used the frozen settings for all 550 items. Exactness across GPU generations and MLX versions was outside this routing run.

The alternate Neural Engine embedder changed six hard labels out of the same 550, 1.09% [0.50%, 2.36%]. Both backends scored 416/550. The first alternate smoke spent 84.922 seconds loading unused Core ML buckets. A process sample located the load and the job's process group was stopped. The bounded retry used the existing 32- and 64-token bundles, with verified input maxima of 36 query tokens and 14 label tokens. It uses the same shortest-bucket selection as the full bundle for these inputs. The measured comparison covers that short-input shape.

M5 GPU lock use was 277.981 seconds across the fit, A-B-B-A, call-shape, and alternate-embedder groups. The package's coverage gate blocks the candidate source. The work in this receipt does not change the public router, so there is no source-commit CPU comparison. M4 Pro model runs are skipped by owner decision.
