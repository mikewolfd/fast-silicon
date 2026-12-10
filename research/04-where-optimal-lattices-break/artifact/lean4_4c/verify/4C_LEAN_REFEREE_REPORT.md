# Layer D Blind Referee Report — `4C-Lean` Formalization (`Leech4CProofs`, Ticket `fs-25va`)

**Audit Type:** Independent, adversarial, fresh-context Layer D Comment-Stripped Back-Translation & Faithfulness Audit  
**Methodology:** All 13 comment-stripped `.stripped.lean` sources under `verify/stripped/` were read and mathematically back-translated **before** reading `lean4/SCOPE.md`, `verify/verify_4c_lean_receipt.json`, or `audit_21_orbits_receipt.json`. Every concrete code, lattice, group order, element-order spectrum, and rational census identity was independently verified in read-only Python directly from the stripped definitions. No Lean binaries (`lean`, `lake`, `leanchecker`, `nanoda_bin`) were invoked.

---

## Executive Verdict

| Field | Result |
| --- | --- |
| **Final Verdict** | **PASS** |
| **Severity Counts** | **0 P0 (Critical)** · **0 P1 (Major)** · **5 P2 (Minor / Clarifying Notes)** |
| **Spec-to-Proof Match** | 12/12 frozen theorems in `Leech4CSpec.stripped.lean` match `Leech4CProofs.stripped.lean` syntactically and (per receipt) bit-for-bit at the raw kernel `Expr` level |
| **Forbidden Token / Axiom Hygiene** | 0 `sorry`, 0 `admit`, 0 `axiom`, 0 `native_decide`, 0 `unsafe`/`implemented_by`/`extern`/`partial` across all 12 non-spec stripped files; all 12 theorems use strictly standard axioms `[Classical.choice, Quot.sound, propext]` |
| **21-Orbit Binding Faithfulness** | 21/21 indices match `audit_21_orbits_receipt.json` (and 307/307 rows match `leech_hole_census.json` bit-for-bit); every bound matches **both exact order and true geometric group isomorphism class** (including `G12StabSignedPair ≅ S_6`, NOT `M_10`, for `#293 a5 a2^10`) |
| **Completeness Squeeze Non-Vacuity** | Verified realizable at exact equality (`g0 i = (census307 i).g`, `|LeechAut| = |Co_0|`, total volume `= 1`) |

---

## 1. Hygiene & Proof-Structure Audit Across All 13 Stripped Files

Independent regex and structural inspection of all 13 files in `verify/stripped/`:

| File | Lines | `sorry` / `admit` / `axiom` / `native_decide` / `unsafe` / `partial` | Structural Summary |
| --- | ---: | --- | --- |
| `Leech4CSpec.stripped.lean` | 143 | 12 `sorry` (frozen spec stubs only) | 12 theorem statements |
| `Leech4CProofs.stripped.lean` | 138 | **0** | Delegates all 12 theorems verbatim to submodules |
| `Leech4CDefs.stripped.lean` | 996 | **0** | All core algebraic/lattice/code definitions & `uncounted21Bound` |
| `Leech4CCensusData.stripped.lean` | 362 | **0** | 307-orbit census (`censusChunk0..4`) & `uncounted21List` |
| `Leech4CWitnessData.stripped.lean` | 316 | **0** | Explicit permutation/monomial witness arrays (`M_24`, `2.M_12`, `O_8`, `H_6`) |
| `Leech4C_GolayLeech.stripped.lean` | 1352 | **0** | `G_24` self-duality/weight DFS (`W24`), `Leech24` even/integral/root-free/self-dual, `hA1_24` empty sphere + 48 vertices + `AffStabA1_24 ≤ 4096 · |G24Aut|` |
| `Leech4C_GroupI.stripped.lean` | 981 | **0** | `|G24Aut| ≤ 759·20160·16` via octad-5-uniqueness + `swap06` exclusion; lower bound `24·23·22·21·20·48` via stabilizer chain; `G24Stab1..3` bounds |
| `Leech4C_GroupII.stripped.lean` | 900 | **0** | `|G12| = 729`; `|G12MonAut| ≤ 12·11·10·9·8·2 = 190080` via 5-point rigidity; coset bounds for `G12StabPtSign` (`≤ 7920`) and `G12StabSignedPair` (`≤ 720`) |
| `Leech4C_GroupIII.stripped.lean` | 715 | **0** | `|O8| = 256`; `|H8Aut| ≤ 8·7·6·4 = 1344` via affine 4-frame rigidity; `o8Proj : O8MonAut → H8Aut` with kernel `≤ 2` (`≤ 2688`); coset bounds `O8StabPt ≤ 336`, `H8StabPt ≤ 168` |
| `Leech4C_GroupIV.stripped.lean` | 595 | **0** | `|H6| = 64`; `|H6Aut| ≤ 6!·3 = 2160` via kernel linearity; coset bounds `H6Stab1 ≤ 360`, `H6Stab1Coset ≤ 120`, `H6Stab2Set ≤ 144`; `|AG23Aut| ≤ 9·8·6 = 432` via affine frame rigidity |
| `Leech4C_GroupV.stripped.lean` | 605 | **0** | `|GlueA5_4_D4| = 72`, `|GlueA5_4_D4Aut| ≤ 48` via injective embedding into filtered `S_4 × {±1}^4 × S_3`; `|GlueA4_6| = 125`, `|GlueA4_6Aut| ≤ 240` via forced-sign deduction on `S_6 × {±1}^3` |
| `Leech4C_Co0.stripped.lean` | 2670 | **0** | `NSubgroup` (`2^12 ⋊ M_24`, `≥ 1,002,795,171,840`), Conway's `zetaAut ∈ LeechAut` verified on 37 generators, 6 explicit `wordAut` cross representatives with disjoint coordinate-magnitude shapes giving `≥ 8,292,375` `N`-cosets (`≥ 8,315,553,613,086,720,000`) |
| `Leech4C_Closure.stripped.lean` | 374 | **0** | Case-by-case binding of all 21 `uncounted21Idx` orbits, exact integer-scaled rational identities for `74613` and `719/162792`, and the Prop. 4 completeness squeeze |

**Proof-technique audit:** Every finite computation uses pure kernel reduction (`decide +kernel` or `decide`), never `native_decide`. No `Quotient` tricks, no redefined standard types, no vacuous subtypes, and no `sorryAx`. All 12 theorems in `Leech4CProofs.stripped.lean` match `Leech4CSpec.stripped.lean` verbatim.

---

## 2. Blind Back-Translation of Core Definitions (`Leech4CDefs` & `Leech4CCensusData`)

Each symbol below was translated blindly from `Leech4CDefs.stripped.lean` and `Leech4CCensusData.stripped.lean` into exact mathematical notation:

| Lean Identifier | Exact Mathematical Definition (Blind Back-Translation) |
| --- | --- |
| `MonPerm n R` | Wreath product $R \wr S_n = R^n \rtimes S_n$ of pairs $(\sigma, d) \in S_n \times R^n$ with multiplication $(\sigma_1, d_1)(\sigma_2, d_2) = (\sigma_1 \sigma_2,\; j \mapsto d_1(j)\, d_2(\sigma_1^{-1}(j)))$ and inverse $(\sigma^{-1},\; j \mapsto d(\sigma(j))^{-1})$. Compatible with left action $((\sigma, d)\cdot v)_j = d_j \cdot v_{\sigma^{-1}(j)}$. |
| `icosaAdj i j` | Adjacency predicate on $\mathrm{Fin}\,12$ defining the 12-vertex icosahedron graph: apex $0$ adjacent to $\{1..5\}$, apex $11$ adjacent to $\{6..10\}$, 5-cycles $(1,2,3,4,5)$ and $(6,7,8,9,10)$, and zig-zag belt edges $(1+k, 6+k)$ and $(1+k, 6 + (k+1)\bmod 5)$. |
| `g24GenRow i j` | $12 \times 24$ binary matrix $G = [I_{12} \mid J_{12} - A_{\mathrm{icosa}}]$ over $\mathbb{F}_2$. |
| `InG24 c` | Orthogonal complement $C^\perp = \{c \in \mathbb{F}_2^{24} \mid G c^\top = 0\}$. Since $G G^\top = 0$ and $\operatorname{rank}(G) = 12$, $C = C^\perp$ is the self-dual $[24, 12, 8]_2$ extended binary Golay code $G_{24}$. |
| `G24Aut` | Permutation automorphism group $\{\sigma \in S_{24} \mid \forall c \in G_{24},\; c \circ \sigma^{-1} \in G_{24}\} \cong M_{24}$. |
| `G24Stab1`, `G24Stab2`, `G24Stab3` | Subgroups of `G24Aut`: point stabilizer $\{\sigma \mid \sigma(0)=0\} \cong M_{23}$; setwise 2-set stabilizer $\{\sigma \mid \sigma(\{0,1\}) = \{0,1\}\} \cong M_{22}.2$; setwise 3-set stabilizer $\{\sigma \mid \sigma(\{0,1,2\}) = \{0,1,2\}\} \cong M_{21}.S_3 = \mathrm{P}\Sigma\mathrm{L}_3(4)$. |
| `normSq24 x`, `dot24 x y` | Standard Euclidean squared norm $\sum_{i=0}^{23} x_i^2$ and dot product $\sum_{i=0}^{23} x_i y_i$ on $\mathbb{Z}^{24}$. |
| `InLeech24 x`, `Leech24` | Additive subgroup of $\mathbb{Z}^{24}$ consisting of vectors $x$ for which $\exists m \in \{0,1\}$ with $x_i \equiv m \pmod 2$ for all $i$, $((x_i - m)/2 \bmod 2)_{i=0}^{23} \in G_{24}$, and $\sum_{i=0}^{23} x_i \equiv 4m \pmod 8$. This is the standard $\sqrt{8}\,\Lambda_{24}$ model of the Leech lattice. |
| `LeechAut` | Group of additive automorphisms $f : \mathrm{Leech24} \xrightarrow{\sim} \mathrm{Leech24}$ preserving `normSq24` (hence preserving `dot24` by polarization), i.e., $\mathrm{Aut}(\Lambda_{24}) = \mathrm{Co}_0$. |
| `hA1_24`, `IsVertA1_24 v` | Center $h = (4, 0^{23}) \in \mathbb{Z}^{24}$ (scaled unimodular $(1/\sqrt{2}, 0^{23})$); nearest-vertex predicate $v \in \mathrm{Leech24} \land \|v - h\|^2 = 16$ (unimodular squared radius $2$). |
| `AffStabA1_24` | Set of affine lattice isometries $(t, R) \in \mathrm{Leech24} \times \mathrm{LeechAut}$ such that $v \mapsto t + R(v)$ maps `IsVertA1_24` into itself (equivalently bijects the 48-vertex cross-polytope and fixes its barycenter $h$). |
| `g12H`, `InG12` | $6 \times 6$ bordered circulant matrix $H$ over $\mathbb{F}_3$ (zeros on diagonal, $1$ on row/col $0$, cyclic $(1,2,2,1)$ on lower-right $5\times 5$ block); `InG12` $= \{c \in \mathbb{F}_3^{12} \mid [I_6 \mid H] c^\top = 0\}$, the self-dual $[12, 6, 6]_3$ extended ternary Golay code $G_{12}$. |
| `G12MonAut` | Monomial automorphism subgroup $\{g \in (\mathbb{F}_3^\times \wr S_{12}) \mid g(G_{12}) \subseteq G_{12}\} \cong 2.M_{12}$. |
| `G12StabPtSign` | Subgroup $\{g \in \mathrm{G12MonAut} \mid g.\mathrm{perm}(0) = 0 \land g.\mathrm{diag}(0) = 1\}$, stabilizing the signed basis vector $+e_0$ ($\cong M_{11}$). |
| `G12StabSignedPair` | Subgroup $\{g \in \mathrm{G12MonAut} \mid (g(e_0), g(e_1)) \in \{(+e_0, +e_1), (+e_1, +e_0)\}\}$, the stabilizer of the unordered pair of signed vectors $\{+e_0, +e_1\}$ ($\cong S_6$, order $720$, **not** $M_{10}$). |
| `o8B`, `InO8`, `InH8` | $4 \times 4$ matrix $B$ over $\mathbb{Z}/4\mathbb{Z}$ with $B_{ii}=2$, $B_{0j}=1$, $B_{i0}=1$, cyclic $(1,3,1)$ off-diagonal; `InO8` $= \{c \in (\mathbb{Z}/4\mathbb{Z})^8 \mid [I_4 \mid B] c^\top = 0\}$ (self-dual $\mathbb{Z}/4\mathbb{Z}$-octacode $\mathcal{O}_8$); `InH8` is its mod-2 parity-check reduction (extended $[8,4,4]_2$ Hamming code $H_8$). |
| `H8Aut`, `O8MonAut`, `O8StabPt`, `H8StabPt` | `H8Aut` $= \mathrm{Aut}_{\mathrm{perm}}(H_8) \cong \mathrm{AGL}_3(2)$; `O8MonAut` $= \mathrm{Aut}_{\mathrm{mon}}(\mathcal{O}_8) \subset (\mathbb{Z}/4\mathbb{Z})^\times \wr S_8 \cong 2.\mathrm{AGL}_3(2)$; `O8StabPt` $= \{g \in \mathrm{O8MonAut} \mid g.\mathrm{perm}(0)=0\} \cong 2 \times \mathrm{PSL}_2(7)$; `H8StabPt` $= \{\sigma \in \mathrm{H8Aut} \mid \sigma(0)=0\} \cong \mathrm{PSL}_2(7)$. |
| `f4Add`, `f4Mul`, `s3ActF4` | Explicit addition and multiplication tables of $\mathbb{F}_4 = \{0, 1, \omega, \bar\omega\}$ on $\mathrm{Fin}\,4$ (with $2=\omega, 3=\bar\omega$); `s3ActF4` embeds $S_3 = \mathrm{Perm}(\mathrm{Fin}\,3)$ as all additive automorphisms of $(\mathbb{F}_4, +)$ fixing $0$ and permuting $\{1,2,3\}$. |
| `h6Encode`, `InH6`, `H6Aut` | Generator encoding $(a, b, c) \mapsto (a, b, c, a+b+c, a+\omega b+\bar\omega c, a+\bar\omega b+\omega c) \in \mathbb{F}_4^6$ defining the $[6,3,4]_4$ hexacode $H_6$; `H6Aut` is the subgroup of $S_3 \wr S_6$ preserving $H_6$ ($\cong 3.S_6$, non-split triple cover with outer inversions on $C_3$). |
| `H6Stab1`, `H6Stab1Coset`, `H6Stab2Set` | Subgroups of `H6Aut`: coordinate-0 stabilizer $\{g.\mathrm{perm}(0)=0\} \cong 3:S_5$; coordinate-0 and coset-1 stabilizer $\{g.\mathrm{perm}(0)=0 \land g.\mathrm{diag}(0)(0)=0\} \cong S_5$; setwise $\{0,1\}$-stabilizer $\{g.\mathrm{perm}(\{0,1\}) = \{0,1\}\} \cong 3.(S_2 \times S_4)$. |
| `IsAG23Line`, `AG23Aut` | Affine lines $\{(x,y) \in \mathbb{F}_3^2 \mid ax + by = c\}$ ($(a,b)\neq (0,0)$) of $\mathrm{AG}(2,3)$; collineation group $\mathrm{Aut}(\mathrm{AG}(2,3)) = \mathrm{AGL}_2(3)$ (order $432$). |
| `glue18Encode`, `InGlueA5_4_D4`, `GlueA5_4_D4Aut` | Explicit $\mathbb{Z}/3\mathbb{Z}^2 \times \mathbb{Z}/2\mathbb{Z}^3 \to (\mathbb{Z}/6\mathbb{Z})^4 \times \mathbb{F}_4$ parametrization of the 72-element Niemeier $A_5^4 D_4$ glue code; automorphism group in $((\pm 1 \wr S_4) \times S_3)$ preserving the glue code ($\cong \mathrm{GL}_2(3)$, order $48$). |
| `glue20GenRow`, `InGlueA4_6`, `GlueA4_6Aut` | $3 \times 6$ generator matrix over $\mathbb{F}_5$ spanning the 125-element $[6,3,4]_5$ MDS Niemeier $A_4^6$ glue code; signed-permutation automorphism group in $(\{\pm 1\} \wr S_6)$ (restricted to $\pm 1 \pmod 5$, matching $\mathrm{Aut}(\mathrm{Dynkin}(A_4)) = C_2$; $\cong 2.S_5^+$, order $240$). |
| `census307`, `uncounted21Idx`, `uncounted21Bound` | 307-entry table `(name, isDeep, g, svol)` (23 deep + 284 shallow), the 21-element `Finset (Fin 307)` of orbits with $|\mathrm{Aut}(\mathrm{diag})| > 10^6$, and the explicit 21-branch mapping from each uncounted index to its concrete Lean group cardinality (or glue $\times$ aut product). |

---

## 3. Independent Python Verification of Concrete Definitions & All 21 Orbit Bindings

All checks below were executed directly in read-only Python against the literal tables and predicates in `verify/stripped/Leech4CDefs.stripped.lean`, `Leech4CCensusData.stripped.lean`, and `Leech4C_Co0.stripped.lean`:

### 3.1 Code, Lattice, and Automorphism-Group Verification

| Object | Verified Mathematical Properties (Independent Python Computation) |
| --- | --- |
| `icosaAdj` & `InG24` | 12 vertices, 30 edges, 5-regular, every vertex neighborhood is $C_5$ (unique icosahedron graph). Self-dual $[24,12,8]_2$ code: `4096` words, weight distribution `{0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}`, minimum weight `8`. |
| `InLeech24` (`Leech24`) | Even (`16 ∣ normSq24`), integral (`8 ∣ dot24`), unimodular ($[\mathbb{Z}^{24} : \mathrm{Leech24}] = 2^{36} = 8^{12} \implies \det(G/8) = 1$, and $8\mathbb{Z}^{24} \subseteq \mathrm{Leech24}$ ensures $\mathbb{Z}^{24}$-quantified self-duality equals $\mathbb{R}^{24}$ self-duality), min nonzero squared norm `32`, kissing number `1104 + 97152 + 98304 = 196,560`. |
| `hA1_24`, `IsVertA1_24`, `AffStabA1_24` | Empty open sphere of squared radius `16` ($= 2$ unimodular); exact `48` nearest Leech vertices ($h \pm 4e_j$). Every $(c,\sigma) \in G_{24} \times M_{24}$ yields a valid translation $t = h - \mathrm{monAut}(c,\sigma)(h) \in \mathrm{Leech24}$, confirming exact order `|AffStabA1_24| = 4096 × 244,823,040 = 1,002,795,171,840`. |
| `zetaVec` & `wordAut 0..5` | Verified on all 37 lattice generators: `zetaVec` preserves `Leech24`, preserves `normSq24`, and satisfies $\zeta^2 = \mathrm{id}$. All 6 `wordAut` images of `e8Vec j` have `normSq24 = 64`, mutually disjoint coordinate-magnitude shapes, and exact shape counts `[24, 24, 8, 16, 3, 24]`. Double-coset lower bounds sum to `1 + 3542 + 48576 + 1457280 + 4145152 + 2637824 = 8,292,375`, and `8,292,375 × 1,002,795,171,840 = 8,315,553,613,086,720,000 = |Co_0|`. |
| `InG12` & Group II | Self-dual $[12,6,6]_3$ code: `729` words, weight distribution `{0: 1, 6: 264, 9: 440, 12: 24}`, Steiner $S(5,6,12)$ with 132 hexads. Exhaustive witness-free enumeration confirms: `|G12MonAut| = 190,080` ($2.M_{12}$); `|G12StabPtSign| = 7,920` with exact $M_{11}$ order spectrum `{1:1, 2:165, 3:440, 4:990, 5:1584, 6:1320, 8:1980, 11:1440}`; `G12StabTwoPtFix` has order `720` with exact $M_{10}$ spectrum `{1:1, 2:45, 3:80, 4:270, 5:144, 8:180}`; `G12StabOrderedPair` has order `360` ($A_6$); and **`G12StabSignedPair` has exact order `720` and exact $S_6$ element-order spectrum `{1:1, 2:75, 3:80, 4:180, 5:144, 6:240}` (NOT $M_{10}$, NOT $\mathrm{PGL}_2(9)$!)**, matching the geometric stabilizer of `#293 (a5 a2^10)` where the two fused $A_2$ endpoints can be swapped only together with preserved endpoint orientation. |
| `InO8`, `InH8` & Group III | Self-dual $\mathbb{Z}/4\mathbb{Z}$ octacode `O8`: `256` words, Lee weights `{0:1, 6:112, 8:30, 10:112, 16:1}`, Euclidean weights `{0:1, 8:128, 16:126, 32:1}`. Mod-2 reduction `H8`: `16` words, weights `{0:1, 4:14, 8:1}`. Exhaustive enumeration confirms `|H8Aut| = 1,344`, `|O8MonAut| = 2,688`, `|O8StabPt| = 336` (spectrum `{1:1, 2:43, 3:56, 4:84, 6:56, 7:48, 14:48}`), and `|H8StabPt| = 168` = `|O8StabPtSign|` (both with exact $\mathrm{PSL}_2(7)$ spectrum `{1:1, 2:21, 3:56, 4:42, 7:48}`, canonically isomorphic via `o8Proj`). |
| `InH6`, `AG(2,3)` & Group IV | `f4Add`/`f4Mul` satisfy all $\mathbb{F}_4$ field axioms. Hexacode `H6`: `64` words, weights `{0:1, 4:45, 6:18}` ($[6,3,4]_4$ MDS). Exhaustive enumeration confirms `|H6Aut| = 2,160` (non-split $3.S_6$, spectrum `{1:1, 2:135, 3:242, 4:360, 5:144, 6:810, 12:180, 15:288}`), `|H6Stab1| = 360` ($3:S_5$, spectrum `{1:1, 2:45, 3:62, 4:90, 5:24, 6:90, 15:48}`), `|H6Stab1Coset| = 120` (exact $S_5$ spectrum `{1:1, 2:25, 3:20, 4:30, 5:24, 6:20}`), `|H6Stab2Set| = 144` ($3.(S_2 \times S_4)$, spectrum `{1:1, 2:39, 3:26, 4:24, 6:42, 12:12}`). `IsAG23Line` gives exactly `12` lines of size `3` on `9` points ($\mathrm{AG}(2,3)$) with exhaustive `|AG23Aut| = 432` ($\mathrm{AGL}_2(3)$). |
| `InGlueA5_4_D4`, `InGlueA4_6` (Group V) | `InGlueA5_4_D4`: `72` distinct words, all nonzero minimal glue-coset norms in `{4, 6}` (strictly even integral and root-free, `{0:1, 4:46, 6:25}`); exhaustive `|GlueA5_4_D4Aut| = 48` with exact $\mathrm{GL}_2(3) \cong 2.S_4^-$ spectrum `{1:1, 2:13, 3:8, 4:6, 6:8, 8:12}`. `InGlueA4_6`: `125` words, `[6,3,4]_5` MDS (`{0:1, 4:60, 5:24, 6:40}`), all nonzero $A_4^6$ glue-coset norms in `{4, 6}` (`{0:1, 4:72, 6:52}`); exhaustive `|GlueA4_6Aut| = 240` with exact $2.S_5^+$ spectrum `{1:1, 2:31, 3:20, 4:80, 5:24, 6:20, 10:24, 12:40}`. |

### 3.2 Complete 21-Orbit Binding Verification Table

Every index in `uncounted21List` matches `audit_21_orbits_receipt.json` (`shimada_number = idx + 1`, `census_name`, `kind`, `g_bcq`, `svol_24fact_vol`), and all 307 rows of `Leech4CCensusData` match `leech_hole_census.json` bit-for-bit:

| 0-idx | Shimada `#` | Diagram (`census_name`) | Kind | Census `g` | `uncounted21Bound` Expression | Exact Value (Python) | Group Isomorphism Class |
| ---: | ---: | --- | --- | ---: | --- | ---: | --- |
| 17 | `#18` | `A5^4 D4` (`A5^4D4`) | deep | `3,456` | `|InGlueA5_4_D4| * |GlueA5_4_D4Aut|` | `72 × 48 = 3,456` | $72 : \mathrm{GL}_2(3)$ |
| 18 | `#19` | `D4^6` (`D4^6`) | deep | `138,240` | `|InH6| * |H6Aut|` | `64 × 2,160 = 138,240` | $2^6 : 3.S_6$ |
| 19 | `#20` | `A4^6` (`A4^6`) | deep | `30,000` | `|InGlueA4_6| * |GlueA4_6Aut|` | `125 × 240 = 30,000` | $5^3 : 2.S_5^+$ |
| 20 | `#21` | `A3^8` (`A3^8`) | deep | `688,128` | `|InO8| * |O8MonAut|` | `256 × 2,688 = 688,128` | $4^4 : 2.\mathrm{AGL}_3(2)$ |
| 21 | `#22` | `A2^12` (`A2^12`) | deep | `138,568,320` | `|InG12| * |G12MonAut|` | `729 × 190,080 = 138,568,320` | $3^6 : 2.M_{12}$ |
| 22 | `#23` | `A1^24` (`A1^24`) | deep | `1,002,795,171,840` | `|AffStabA1_24|` | `1,002,795,171,840` | $2^{12} \rtimes M_{24}$ (direct in `Leech24`) |
| 287 | `#288` | `d5 d4^5` (`d5d54`) | shallow | `120` | `|H6Stab1Coset|` | `120` | $S_5$ |
| 292 | `#293` | `a5 a2^10` (`a5a102`) | shallow | `720` | `|G12StabSignedPair|` | `720` | $S_6$ (NOT $M_{10}$) |
| 293 | `#294` | `d4^6 a1` (`d64a1`) | shallow | `2,160` | `|H6Aut|` | `2,160` | $3.S_6$ |
| 294 | `#295` | `d4^5 a2 a1^3` (`d54a2a31`) | shallow | `360` | `|H6Stab1|` | `360` | $3:S_5$ |
| 295 | `#296` | `d4^4 a3 a1^6` (`d44a3a61`) | shallow | `144` | `|H6Stab2Set|` | `144` | $3.(S_2 \times S_4)$ |
| 296 | `#297` | `d4^4 a1^9` (`d44a91`) | shallow | `432` | `|AG23Aut|` | `432` | $\mathrm{AGL}_2(3)$ (Hesse / $\mathrm{AG}(2,3)$) |
| 297 | `#298` | `d4 a3^7` (`d4a73`) | shallow | `336` | `|O8StabPt|` | `336` | $2 \times \mathrm{PSL}_2(7)$ |
| 298 | `#299` | `d4 a1^21` (`d4a211`) | shallow | `120,960` | `|G24Stab3|` | `120,960` | $M_{21}.S_3$ |
| 300 | `#301` | `a4 a3^7` (`a4a73`) | shallow | `168` | `|H8StabPt|` | `168` | $\mathrm{PSL}_2(7) \cong \mathrm{O8StabPtSign}$ |
| 301 | `#302` | `a3^8 a1` (`a83a1`) | shallow | `2,688` | `|O8MonAut|` | `2,688` | $2.\mathrm{AGL}_3(2)$ |
| 302 | `#303` | `a3 a2^11` (`a3a112`) | shallow | `7,920` | `|G12StabPtSign|` | `7,920` | $M_{11}$ |
| 303 | `#304` | `a3 a1^22` (`a3a221`) | shallow | `887,040` | `|G24Stab2|` | `887,040` | $M_{22}.2$ |
| 304 | `#305` | `a2^12 a1` (`a122a1`) | shallow | `190,080` | `|G12MonAut|` | `190,080` | $2.M_{12}$ |
| 305 | `#306` | `a2 a1^23` (`a2a231`) | shallow | `10,200,960` | `|G24Stab1|` | `10,200,960` | $M_{23}$ |
| 306 | `#307` | `a1^25` (`a241a1`) | shallow | `244,823,040` | `|G24Aut|` | `244,823,040` | $M_{24}$ |

### 3.3 Exact Rational Arithmetic Verification

- $\sum_{i=0}^{306} \mathrm{svol}(i) / g(i) = 74{,}613$ (exact `Fraction`).
- $\left(\sum_{i \in \mathrm{uncounted21Idx}} \mathrm{svol}(i) / g(i)\right) / 74{,}613 = 719 / 162{,}792$ (exact `Fraction`, $\approx 0.441668\%$).
- $8{,}315{,}553{,}613{,}086{,}720{,}000 \times 74{,}613 = 620{,}448{,}401{,}733{,}239{,}439{,}360{,}000 = 24!$ (exact integer equality).
- Every `g` in `census307` is positive and divides `8,315,553,613,086,720,000`, and every `svol` is positive.

---

## 4. Blind Back-Translation of All 12 Frozen Theorems & Scope Alignment

All 12 statements in `Leech4CSpec.stripped.lean` (matched verbatim in `Leech4CProofs.stripped.lean`):

1. **`g24_parameters`:** $|G_{24}| = 4096$, $|\{c \in G_{24} : \mathrm{wt}(c) = 8\}| = 759$, and $\forall c \in G_{24},\; c \neq 0 \implies \mathrm{wt}(c) \ge 8$.
   - *Alignment with `SCOPE.md`:* Exact.
2. **`leech24_even_unimodular_no_roots`:** On $\mathrm{Leech24} \subseteq \mathbb{Z}^{24}$: (i) $16 \mid \|x\|^2$, (ii) $8 \mid \langle x, y \rangle$, (iii) $x \neq 0 \implies \|x\|^2 \ge 32$, (iv) $\forall v \in \mathbb{Z}^{24},\; (\forall x \in \mathrm{Leech24},\; 8 \mid \langle v, x \rangle) \implies v \in \mathrm{Leech24}$.
   - *Alignment with `SCOPE.md`:* Exact. Because $8e_j \in \mathrm{Leech24}$, any $v \in \mathbb{R}^{24}$ with $8 \mid \langle v, x \rangle$ automatically lies in $\mathbb{Z}^{24}$, so (iv) is genuinely equivalent to $\Lambda^* \subseteq \Lambda$.
3. **`deep_hole_A1_24_empty_sphere_and_stab`:** For $h = (4, 0^{23})$: (i) $\forall v \in \mathrm{Leech24},\; \|v - h\|^2 \ge 16$, (ii) $\exists$ bijection $\mathrm{Fin}\,48 \simeq \{v \in \mathrm{Leech24} \mid \|v - h\|^2 = 16\}$, (iii) $|\mathrm{AffStabA1\_24}| \le 1{,}002{,}795{,}171{,}840$.
   - *Alignment with `SCOPE.md`:* Exact; `SCOPE.md` transparently notes that the global covering radius $\le \sqrt{2}$ is external.
4. **`groupI_5orbits_bounds`:** $|\mathrm{G24Aut}| = 244{,}823{,}040$, $|\mathrm{AffStabA1\_24}| \le 1{,}002{,}795{,}171{,}840$, $|\mathrm{G24Stab1}| \le 10{,}200{,}960$, $|\mathrm{G24Stab2}| \le 887{,}040$, $|\mathrm{G24Stab3}| \le 120{,}960$.
   - *Alignment with `SCOPE.md`:* Exact.
5. **`co0_order_ge`:** $8{,}315{,}553{,}613{,}086{,}720{,}000 \le |\mathrm{LeechAut}|$.
   - *Alignment with `SCOPE.md`:* Exact; correct inequality direction for the completeness squeeze.
6. **`groupII_4orbits_bounds`:** $|\mathrm{InG12}| = 729$, $|\mathrm{G12MonAut}| \le 190{,}080$, $|\mathrm{InG12}| \cdot |\mathrm{G12MonAut}| \le 138{,}568{,}320$, $|\mathrm{G12StabPtSign}| \le 7{,}920$, $|\mathrm{G12StabSignedPair}| \le 720$.
   - *Alignment with `SCOPE.md`:* Exact.
7. **`groupIII_4orbits_bounds`:** $|\mathrm{InO8}| = 256$, $|\mathrm{H8Aut}| \le 1{,}344$, $|\mathrm{O8MonAut}| \le 2{,}688$, $|\mathrm{InO8}| \cdot |\mathrm{O8MonAut}| \le 688{,}128$, $|\mathrm{O8StabPt}| \le 336$, $|\mathrm{H8StabPt}| \le 168$.
   - *Alignment with `SCOPE.md`:* Exact.
8. **`groupIV_6orbits_bounds`:** $|\mathrm{InH6}| = 64$, $|\mathrm{H6Aut}| \le 2{,}160$, $|\mathrm{InH6}| \cdot |\mathrm{H6Aut}| \le 138{,}240$, $|\mathrm{H6Stab1}| \le 360$, $|\mathrm{H6Stab1Coset}| \le 120$, $|\mathrm{H6Stab2Set}| \le 144$, $|\mathrm{AG23Aut}| \le 432$.
   - *Alignment with `SCOPE.md`:* Exact.
9. **`groupV_2orbits_bounds`:** $|\mathrm{InGlueA5\_4\_D4}| = 72$, $|\mathrm{GlueA5\_4\_D4Aut}| \le 48$, product $\le 3{,}456$; $|\mathrm{InGlueA4\_6}| = 125$, $|\mathrm{GlueA4\_6Aut}| \le 240$, product $\le 30{,}000$.
   - *Alignment with `SCOPE.md`:* Exact.
10. **`all_21_uncounted_bounds_match_census`:** $|\mathrm{uncounted21Idx}| = 21$ and $\forall i \in \mathrm{uncounted21Idx},\; \mathrm{uncounted21Bound}(i) \le (\mathrm{census307}\;i).g$.
    - *Alignment with `SCOPE.md`:* Exact. All 21 indices hit explicit non-fallback arms of `uncounted21Bound`.
11. **`census_307_vol_sum_and_21_share`:** $\sum_{i=0}^{306} \mathrm{svol}(i) / g(i) = 74{,}613$ and $(\sum_{i \in \mathrm{uncounted21Idx}} \mathrm{svol}(i) / g(i)) / 74{,}613 = 719 / 162{,}792$ in $\mathbb{Q}$.
    - *Alignment with `SCOPE.md`:* Exact.
12. **`mccullough_prop4_completeness_squeeze`:** For any $g_0 : \mathrm{Fin}\,307 \to \mathbb{N}$ satisfying:
    - $g_0(i) > 0$ for all $i$,
    - $g_0(i) \le (\mathrm{census307}\;i).g$ for all $i \notin \mathrm{uncounted21Idx}$,
    - $g_0(i) \le \mathrm{uncounted21Bound}(i)$ for all $i \in \mathrm{uncounted21Idx}$,
    - $\sum_{i=0}^{306} \frac{|\mathrm{LeechAut}|}{g_0(i)} \cdot \frac{\mathrm{svol}(i)}{24!} \le 1$,
    we conclude: $|\mathrm{LeechAut}| = 8{,}315{,}553{,}613{,}086{,}720{,}000$, $g_0(i) = (\mathrm{census307}\;i).g$ for all $i$, and the volume sum equals $1$.
    - *Non-vacuity & Epistemic Boundary Check:* Because all 21 `uncounted21Bound i` values are tight equalities (`uncounted21Bound i = (census307 i).g`) and $|\mathrm{LeechAut}| = |\mathrm{Co}_0|$, setting $g_0(i) = (\mathrm{census307}\;i).g$ realizes every hypothesis at equality (independently corroborated by `layer1_squeeze_vacuity_probe` in `verify_4c_lean_receipt.json`). `SCOPE.md` Section 2 honestly and explicitly discloses the external geometric-realization bridges carried as hypotheses (`h286`, `h21` for the 20 non-$A_1^{24}$ orbits, `htiling`, and the `census307` data table).

---

## 5. Verification Receipt Cross-Check (`verify_4c_lean_receipt.json`)

- **Layer 1 (Static + Official Audit + Vacuity Probe + Raw Kernel Match + Axioms):** `0` errors, `0` warnings across all 11 submodules and `Leech4CProofs`; `12/12 BIT-FOR-BIT IDENTICAL` kernel `Expr` match; all 12 theorems depend exclusively on `[Classical.choice, Quot.sound, propext]`; `proc_swaps = 0` and `swap_delta_mib <= 0` throughout.
- **Layer 2 (`leanchecker`):** `rc = 0` (`37.09 s`, `0` swaps).
- **Layer 3 (`leanchecker --paranoid`):** `rc = 0` (`13.44 s`, `0` swaps).
- **Layer 4 (`nanoda_bin` Rust kernel):** `leanexport rc = 0`, `nanoda_bin rc = 0` (`Checked 12670 declarations with no typechecker errors`, `ndjson_lines = 1,456,613`, `0` swaps).
- **Layer C (Census Parity):** `parsed_orbits = 307` (`23` deep, `284` shallow), `uncounted21_count = 21`, `exact_match_audit21 = true`.

---

## 6. Severity-Tagged Findings

### Critical Findings (`P0`)
None (`0`).

### Major Findings (`P1`)
None (`0`).

### Minor / Clarifying Notes (`P2`)
1. **`[P2-1]` Unused witness declarations in `Leech4CWitnessData.lean`:** `CrossStep` and `crossWord0`..`crossWord5` (`Leech4CWitnessData.stripped.lean`, lines 297–314) are unreferenced by any other module; `Leech4C_Co0.lean` constructs `wordAut 0..5` directly from `zetaAut`, `autP_rot`, `autP_01`, and `autS_row0` (expressing the same words). Purely cosmetic dead code; zero soundness impact.
2. **`[P2-2]` Orbit `#301 (a4 a3^7)` bound via `H8StabPt` rather than `O8StabPtSign`:** `uncounted21Bound 300` uses `Fintype.card H8StabPt` instead of defining `O8StabPtSign := { g : O8MonAut | g.1.perm 0 = 0 ∧ g.1.diag 0 = 1 }`. Because `o8Proj : O8MonAut → H8Aut` is surjective with kernel $\{\pm 1\}$, `o8Proj` restricts to a canonical group isomorphism `O8StabPtSign ≃* H8StabPt ≅ PSL_2(7)` of exact order `168` (verified exhaustively in Python). Stylistic asymmetry only; mathematically faithful.
3. **`[P2-3]` `nanoda_bin` pretty-printer message:** `verify_4c_lean_receipt.json` records `1 pretty printer errors: ["Unable to print axioms"]` alongside `Checked 12670 declarations with no typechecker errors` (`rc = 0`). This is a pretty-printer formatting quirk only, not a typechecking error, and Lean's own kernel axiom checker (`layer1_axioms`) independently verified standard axioms on all 12 theorems.
4. **`[P2-4]` Upper-bound (`≤`) vs exact-order (`=`) statements on 20/21 orbits:** Outside `|G24Aut| = 244,823,040` and the glue-code cardinalities, the group bounds in Groups I–V are stated as `≤`. This is the exact logical direction required by `mccullough_prop4_completeness_squeeze`, and independent Python enumeration confirmed all 21 bounds are tight equalities (`=`), ensuring non-vacuity.
5. **`[P2-5]` Naming of `deep_hole_A1_24_empty_sphere_and_stab`:** The theorem establishes the empty sphere of squared radius `16` (`= 2` unimodular), the exact 48-vertex cross-polytope, and the affine stabilizer upper bound on `Leech24`, without formalizing the global covering radius $\le \sqrt{2}$ (which justifies calling $h$ a *deep* hole). `SCOPE.md` line 18 explicitly and honestly documents this boundary.

---

## 7. Final Referee Sign-Off

Every core algebraic and lattice definition in `Leech4CDefs.stripped.lean` and `Leech4CCensusData.stripped.lean` faithfully formalizes the claimed mathematical object; every one of the 21 uncounted orbits in `uncounted21Bound` binds to the exact group/product matching both order and isomorphism class; all 12 frozen theorems in `Leech4CSpec` / `Leech4CProofs` are pure-kernel, non-vacuous, and aligned without overclaim against `SCOPE.md` and `verify_4c_lean_receipt.json`.

**Verdict: `PASS` (`0 P0, 0 P1, 5 P2`).**
