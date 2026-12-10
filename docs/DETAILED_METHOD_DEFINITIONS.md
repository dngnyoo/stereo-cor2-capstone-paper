# Detailed method definitions

The following source snapshot preserves the complete mathematical definitions from the 51-page empirical-v2 draft before the readability revision. It is not included in the compiled report. Original commit: 4a70b749c24a7e213f958235307f489c0495aefc.

```latex
\chapter{PROPOSED METHODOLOGY}
\label{chap:methods}

\section{Pipeline and Problem Formulation}

Let $\Omega=\{0,\ldots,255\}^2$ be the image raster and let $\{(R_k,W_k,t_k)\}_{k=1}^{N}$ denote the ordered running-difference observations, validity masks, and pair-end timestamps defined in Chapter~\ref{chap:data}. The objective is to derive a collection of candidate event masks $M_{f,k}:\Omega\rightarrow\{0,1\}$, indexed by event family $f$ and observation $k$, together with persistent identities and apparent image-plane measurements.

The global mask is $M_k=\bigvee_{f\in\mathcal F}M_{f,k}$ over admitted families. Empty masks are distinct from unavailable observations.

Figure~\ref{fig:processing-pipeline} summarizes the image-based stages using a single observed frame. Observation preprocessing precedes detection; catalog measurements and external validation follow segmentation.

\begin{figure}[htbp]
\centering
\includegraphics[width=1.0\textwidth]{Figures/empirical_v2/processing_pipeline.pdf}
\caption{Processing pipeline on December 12, 2010, 06:54 UTC (pair 459). Panels show the signed RD, detected patches after QC, assigned tracks, patches retained after filtering and unchanged recovery, and final segmented pixels. Red boxes mark active patches, distinct colors and labels identify tracks, and green outlines mark segmented pixels. All active structures are shown.}
\label{fig:processing-pipeline}
\end{figure}

\section{Hierarchical Patch Representation}

The image is divided into aligned, non-overlapping square patches of side length $s\in\{16,8,4\}$ pixels. These coarse, intermediate, and fine levels are denoted P16, P08, and P04, respectively, where the number indicates patch side length in pixels. They form grids of $16\times16$, $32\times32$, and $64\times64$ patches, respectively. Each parent patch contains four children at the next finer level. Fine-scale ($4\times4$ pixel) patches are the operational units of tracking and ownership. Pixel masks are reconstructed only after temporal association.

For a patch $P$, the valid fraction is
\begin{equation}
v_k(P)=\frac{1}{|P|}\sum_{\mathbf{x}\in P} W_k(\mathbf{x}).
\end{equation}
A patch is eligible for scoring when at least half its pixels are valid and a finite score can be calculated. The hierarchy preserves coarse spatial context while permitting localization at a finer scale.



\section{Adaptive Patch Detection}

\textbf{Normalized smoothing.}

Let $G_{\sigma}$ denote the discrete Gaussian smoothing operator with $\sigma=1$ pixel and zero boundary extension. The normalized convolution used by the detector is
\begin{equation}
L_k(\mathbf{x})=
\frac{[G_{\sigma}*(W_kR_k)](\mathbf{x})}
     {[G_{\sigma}*W_k](\mathbf{x})},
\end{equation}
evaluated on valid pixels with a positive denominator. This prevents zero-filled invalid pixels from directly depressing the smoothed intensity near mask boundaries.

Using the finite smoothed values on the valid domain, the detector computes their mean $\mu_k$ and population standard deviation $\sigma_k$:
\begin{equation}
Z_k(\mathbf{x})=\frac{L_k(\mathbf{x})-\mu_k}{\sigma_k}.
\label{eq:frame-z}
\end{equation}
A frame with insufficient data or nonpositive standard deviation cannot supply a valid detection. The standardization itself is mean--standard-deviation based, not median--MAD based; robustness enters through the subsequent patch statistic and temporal threshold.

\textbf{Adaptive threshold.}

For each eligible patch, the activity score is the 95th percentile of the absolute standardized values over its valid pixels:
\begin{equation}
q_{k,s}(P)=Q_{0.95}\left(\{|Z_k(\mathbf{x})|:
\mathbf{x}\in P,\ W_k(\mathbf{x})=1\}\right).
\end{equation}
Both positive and negative changes therefore contribute to detection. The positive signed evidence is subsequently used for pixel refinement.

For scale $s$, let $\mathcal{H}_{k,s}$ contain all eligible raw patch scores from strictly earlier observations with timestamps in $[t_k-24\,{\rm h},t_k)$. With $m_{k,s}=\operatorname{median}(\mathcal{H}_{k,s})$, the threshold is
\begin{equation}
T_{k,s}=m_{k,s}+3(1.4826)
\operatorname{median}_{q\in\mathcal{H}_{k,s}}|q-m_{k,s}|.
\label{eq:t24}
\end{equation}
The scaled median absolute deviation provides a robust measure of the recent score distribution. The current frame is excluded from this pool. Raw eligible scores are added to history after processing even when the frame is subsequently rejected by activity-based quality control. The detector requires 24 hours of elapsed acquisition context and nonempty finite threshold histories before producing valid activations.

\textbf{Coarse-to-fine detection.}

Define the preliminary threshold indicator $B_{k,s}(P)=\mathbf{1}[q_{k,s}(P)>T_{k,s}]$ for eligible patches and zero otherwise. With $\pi(P)$ denoting a patch's immediate parent, coarse-to-fine detection is defined as
\begin{align}
H_{k,16}(P)&=B_{k,16}(P),\\
H_{k,8}(P)&=B_{k,8}(P)H_{k,16}(\pi(P)),\\
H_{k,4}^{(0)}(P)&=B_{k,4}(P)H_{k,8}(\pi(P)).
\end{align}
The adaptive patch detector does not expand activation to neighboring parents.

For frames passing the preliminary global activation check described below, a frame-specific background floor is calculated from the eligible P04 scores in an outer annulus. The annulus uses patch centers measured relative to the fixed raster center $(128,128)$, with radii from 88 to 116 pixels. If at least three eligible samples are available, their 95th percentile defines $F_k$. The effective P04 threshold is
\begin{equation}
T^{*}_{k,4}=\max(T_{k,4},F_k,0.5),
\label{eq:effective-p04}
\end{equation}
omitting $F_k$ when it is unavailable. The final P04 indicator requires an eligible patch, a score strictly greater than $T^{*}_{k,4}$, and an active P08 parent. The fixed lower bound prevents the effective threshold from falling below 0.5 in low-activity frames. The outer-annulus statistic is an empirical background proxy, not an independently measured noise distribution.

Figure~\ref{fig:observed-patch-detection} illustrates coarse-to-fine detection and the removal of small components before tracking. P16, P08, and preliminary P04 activation are replayed using the original detector functions and archived thresholds. The replay reproduces the archived preliminary activation fraction and final P04 mask. In this observation, 160 detected patches become 158 tracking-input patches.

\begin{figure}[htbp]
\centering
\includegraphics[width=1.0\textwidth]{Figures/empirical_v2/observed_patch_detection.pdf}
\caption{Patch detection on December 12, 2010, 06:54 UTC (pair 459). Red boxes mark active patches at each scale. Panels (b)--(d) show the replayed hierarchy before the P04 background floor, panel (e) shows the verified final detection, and panel (f) shows the tracking input. The fixed RD range is $\pm600$ DN/s.}
\label{fig:observed-patch-detection}
\end{figure}

\section{Frame Quality Control}

\textbf{Global activation.}

Before imposing the P04 background floor, the detector measures the fraction of eligible P04 patches passing the preliminary hierarchy:
\begin{equation}
g_k=\frac{\sum_P H_{k,4}^{(0)}(P)}
{|\{P:P\text{ is eligible at P04}\}|}.
\end{equation}
A valid frame with $g_k\geq0.70$ is marked as globally activated and becomes unavailable to tracking. This order prevents a subsequent floor from concealing a widespread preliminary response.

\textbf{Spatial QC.}

A second quality-control statistic measures spatial variation in coarse-scale activity rather than its total extent. For eligible P16 patches, define excess weights
\begin{equation}
e_k(P)=\max(q_{k,16}(P)-T_{k,16},0).
\end{equation}
The positive excess weights are clipped at their 95th percentile (zero when no positive excess exists). The $16\times16$ P16 grid is partitioned into non-overlapping $4\times4$ tiles. For each tile $j$ with at least four eligible P16 patches, let $u_j$ be the mean clipped excess over eligible patches, including zero excesses. The normalized weighted tile variance is
\begin{equation}
Q_k=\frac{\operatorname{Var}_j(u_j)}{(\operatorname{Mean}_j(u_j))^2}.
\label{eq:p16-qc}
\end{equation}
It is defined only when at least two tiles contribute and their mean exceeds $10^{-10}$. A previously valid observation is marked spatially unavailable if $Q_k$ is finite and less than 1.5. Undefined values do not trigger this rule. The statistic is intended to distinguish localized activity from relatively homogeneous responses, but it may also reject spatially diffuse physical events.

Unavailable observations are stored with explicit status and sentinel values rather than interpreted as valid empty detections. Before tracking, eight-connected components containing fewer than eight P04 patches are removed from valid frames. The remaining components are relabeled without changing their patch scores.

Figure~\ref{fig:observed-frame-qc} illustrates both rejection rules. The valid observation has preliminary P04 activation of 2.20 percent and normalized tile variance $Q=5.366$. The globally activated observation has 2,962 active P04 patches (95.86 percent of eligible patches), exceeding the 70 percent limit. The spatial-QC example passes the global activation check (8.71 percent), but its normalized tile variance is 0.805, below 1.5. Preliminary activation is replayed from archived thresholds and checked against the recorded activation fractions. The P16 boxes show the spatial distribution of coarse-scale activation, not the excess-weight magnitudes used to calculate $Q$.

\begin{figure}[htbp]
\centering
\includegraphics[width=1.0\textwidth]{Figures/empirical_v2/observed_frame_qc.pdf}
\caption{Frame quality control on actual December 2010 RD observations. Left: valid pair 485; middle: globally activated pair 166; right: spatial-QC rejection, pair 435. The bottom row shows replayed active P16 patches for the valid and spatial-QC cases and preliminary P04 patches for the global-activation case. Red boxes mark activation before rejection. All panels use the same RD scale ($\pm600$ DN/s).}
\label{fig:observed-frame-qc}
\end{figure}


\section{Patch Tracking}

\textbf{Candidate selection.}

Patch tracking links eight-connected P04 components with persistent track identities. For each component, geometry is summarized by its minimum and maximum patch-center radii, circular mean position angle (CPA), and minimal circular enclosing angular span. Let $U$ be a track's last observed patch mask and $V$ a current candidate component. Write $\theta_V$ for the candidate CPA and $(\theta_{\rm ROI},h)$ for the track's adaptive angular region of interest.

Define signed circular angular difference as
\begin{equation}
\delta(a,b)=((a-b+180)\bmod360)-180.
\end{equation}
A component is provisionally eligible if it directly overlaps $U$, intersects the eight-neighbor dilation of $U$, or satisfies both
\begin{align}
|\delta(\theta_V,\theta_{\rm ROI})|&\leq h+5^\circ,\\
r_{\min,V}&\leq r_{\rm front,prev}+30,\\
r_{\max,V}&\geq r_{\min,prev}-8.
\end{align}
The radial quantities are in analysis-image pixels. These permissive eligibility conditions precede evidence scoring and final ownership assignment.

\textbf{Tracking score.}

The candidate score combines spatial continuity $C$, angular consistency $A$, kinematic consistency $K$, and detection confidence $D$:
\begin{equation}
S=(CAKD)^{1/4}.
\label{eq:nr-score}
\end{equation}
The implementation evaluates this geometric mean in log space. The terms are bounded positive quantities, not calibrated probabilities.

For nonempty previous and candidate masks, spatial continuity is defined by three contact regimes:
\begin{equation}
C=
\begin{cases}
0.5+0.5\frac{2|U\cap V|}{|U|+|V|},& |U\cap V|>0,\\
0.3+0.2f_{\rm adj},& \text{adjacent without overlap},\\
0.3\exp[-(d-1)_+^2/(2\cdot4^2)],&\text{otherwise},
\end{cases}
\end{equation}
where $f_{\rm adj}$ is the intersection count with the dilated previous mask divided by the smaller mask size, capped at one; $d$ is the minimum Euclidean separation in patch-grid units; and $(x)_+=\max(x,0)$. The non-contact term is bounded below by $10^{-4}$, and an uninitialized or empty mask uses the fallback 0.5.

For tracked CPA $\hat{\theta}$, angular consistency is
\begin{equation}
A=\exp\left[-\frac{\delta(\theta_V,\hat{\theta})^2}{2\sigma_A^2}\right],
\qquad \sigma_A=\max(12,\min(30,h/2)),
\end{equation}
with angles in degrees and a lower score bound of $10^{-4}$.

Kinematic consistency predicts a radial front using prior observed track history. With two previous observed track states, the estimated velocity is the last radial difference divided by elapsed seconds, clipped to $[0,0.025]$ pixels/s. With insufficient history, the nominal velocity is 0.005 pixels/s. For prediction $\hat r=r_{\rm prev}+\hat v\Delta t$,
\begin{equation}
K=\exp\left[-\frac{(r_{\max,V}-\hat r)^2}{2\sigma_K^2}\right],
\end{equation}
where $\sigma_K=\max(8,0.15\hat r)$ with velocity history and $\max(12,0.25\hat r)$ otherwise. The score is bounded below by $10^{-4}$. These internal front states can include a retained previous front when an inward displacement is rejected; they are not the final catalog measurements.

Detection confidence uses the median candidate patch activity $\tilde q_V$ relative to the effective detector threshold:
\begin{equation}
D=0.5+0.5\left(1-\exp\left[-\frac{(\tilde q_V-T^{*}_{k,4})_+}
{\max(1,T^{*}_{k,4})}\right]\right).
\end{equation}
The tracker reconstructs patch activity from its cached absolute standardized image using the zero-based order-statistic index 14 of the 16 patch entries, with invalid entries represented by NaN before partitioning. This is not exactly the interpolated valid-only percentile used in detection. A fallback confidence of 0.5 is used when the required scores or finite threshold are unavailable, or the candidate is empty.

\textbf{Patch assignment.}

When multiple tracks claim one component, direct temporal overlap takes priority over non-overlapping claims. If exactly one claimant has direct overlap, it wins. If none has direct overlap, the highest normalized score wins, with smaller track ID resolving ties. If multiple claimants directly overlap, the component is partitioned patch by patch.

For patch position angle $\theta_p$, track $i$ with previous angular span $w_i$ (bounded below by the configured minimum width), and component score $S_i$, the partition cost is
\begin{equation}
d_i(p)=\frac{|\delta(\theta_p,\hat\theta_i)|}{w_iS_i^\beta},
\label{eq:voronoi}
\end{equation}
with $\beta=1$ in the evaluated configuration. The smallest cost wins; higher score and then smaller track ID resolve ties. Disconnected partition fragments are reduced to the subcomponent with greatest previous-mask overlap, and its evidence score is recomputed.

Tracks are processed in descending order of their best remaining candidate score, and candidates within each track are likewise processed in score order. Already assigned patches cannot be assigned again. Continuity checks require temporal contact or compatible angular and radial geometry. Multiple accepted components may belong to a single track. The resulting integer ownership raster assigns at most one track ID to each active patch, distinguishing spatial connected-component labels from persistent event identities.

Figure~\ref{fig:observed-patch-assignment} shows an actual shared component with two direct-overlap claimants. On December 15, 2010, the 101 patches in component 1 at pair 569 were ultimately assigned to tracks 132 and 133 (42 and 59 patches, respectively). The example was selected from 20 verified two-track partition cases by maximizing the smaller assigned patch count, then the total assigned count. It demonstrates distinct tracking identities, not independently established physical CME identities.

\begin{figure}[htbp]
\centering
\includegraphics[width=1.0\textwidth]{Figures/empirical_v2/observed_patch_assignment.pdf}
\caption{Patch assignment on December 15, 2010 (pairs 568 and 569). Two previously tracked regions compete for the same detected component. The final stored assignment divides its 101 patches between tracks T132 (42 patches) and T133 (59 patches), distinguished by their track colors and ID labels. The intermediate partition before fragment filtering is not shown.}
\label{fig:observed-patch-assignment}
\end{figure}


\textbf{Track updates.}

After continuation assignments, unclaimed patches are relabeled into eight-connected components. A new track is initialized only when its minimum patch-center radius is at most 30 pixels. Its initial CPA and angular span determine the adaptive region of interest.

For an observed union of accepted components with circular mean CPA $\theta_{\rm obs}$ and angular span $w_{\rm obs}$, the next region is centered at $\theta_{\rm obs}$ with half-width
\begin{equation}
h_{\rm new}=\max(h_0,w_{\rm obs}/2+p_0),
\end{equation}
where $h_0$ and $p_0$ are configured minimum half-width and padding. The tracked CPA is updated by circular exponential smoothing,
\begin{equation}
\hat\theta_{\rm new}=(\hat\theta+\alpha\delta(\theta_{\rm obs},\hat\theta))\bmod360.
\end{equation}
The outermost accepted component supplies the observed front if its radial displacement is at least $-4$ pixels. Otherwise the preceding front is retained as a predicted front; this rule does not remove the accepted ownership mask.

The evaluated configuration terminates tracks on global-activation or spatial-QC boundaries. Other unavailable observations do not increment the missed-frame count; a sufficiently long gap between usable observations terminates active tracks. A usable observation without accepted components increments the missed-frame count, with termination at the configured limit of one in the evaluated configuration. Such a state carries no observed ownership.

\section{Track Filtering}

The tracker already permits multiple components per identity. The evaluated association stage therefore maps each track to one candidate family, without merging separate tracks. The birth-radius filter requires the first observed minimum radius to be at most 30 pixels. This is a birth-radius filter in the image plane, not a determination of the actual solar source location.

Let $U_{f,k}$ denote the union of observed patches belonging to family $f$ at manifest position $k$. The size-qualified indicator is
\begin{equation}
b_{f,k}=\mathbf{1}[|U_{f,k}|\geq10].
\end{equation}
The size and persistence filters require a qualifying birth and at least three consecutive manifest positions satisfying $b_{f,k}=1$. Predicted-only states do not contribute. The consecutive criterion uses manifest positions rather than elapsed seconds; missing cadence slots are not inserted as artificial frames. Track termination rules separately govern continuity across gaps and quality-control boundaries.

Once admitted, a family retains its observed ownership history, including observations that do not individually meet the ten-patch criterion. The persistence filter selects family identities rather than trimming their masks to only size-qualified frames.

The distinction between the eight-patch pre-tracking component filter and the ten-patch family persistence rule is intentional. The former operates on spatial components independently, whereas the latter evaluates the observed union of an associated identity over time.

The recovery step keeps the admitted patches unchanged: $E_{f,k}=U_{f,k}$ and $E_k=\bigvee_f E_{f,k}$; no dilation, interpolation, or additional patches are introduced.

\section{Pixel Segmentation}

Each admitted patch mask is expanded to pixel resolution by repeating its Boolean value over the corresponding $4\times4$ block. Let $\mathcal{U}$ denote this upsampling operator and let $V_k^{*}$ denote the cached usable pixel domain. The effective region of interest is
\begin{equation}
B_k=\mathcal{U}(E_k)\land V_k^{*}\land
\mathbf{1}[22\leq r(\mathbf{x})\leq122.5].
\end{equation}
Here $r$ is the WCS-derived image-plane radius in pixels. The implementation reconstructs the smoothed standardized image in the tracking-input cache using the same conceptual smoothing and standardization procedure as detection, with its own numerical precision. Denote this cached image by $Z_k^{*}$.

The initial pixel core is $B_k\land\mathbf{1}[Z_k^{*}>0]$. Eight-connected islands smaller than 16 pixels are discarded. Holes are identified by binary hole filling of the retained islands, labeled with eight-connectivity, and included only if their area is at most 16 pixels. The final result is intersected again with $B_k$. If $\mathcal{I}_{16}$ denotes island retention and $\mathcal{H}_{16}$ denotes this restricted hole-filling operation, the global mask is
\begin{equation}
M_k=B_k\land\mathcal{H}_{16}
\left(\mathcal{I}_{16}(B_k\land\mathbf{1}[Z_k^{*}>0])\right).
\end{equation}
Family-specific masks are obtained by restricting the global result to each family's upsampled region:
\begin{equation}
M_{f,k}=M_k\land\mathcal{U}(E_{f,k}).
\end{equation}
Island filtering is thus performed globally before assigning pixels to individual families, not independently for each family. The final masks represent positive difference structures associated with admitted patch regions; they are not filled physical CME envelopes and may omit faint or negative-difference structures. Apparent morphology and kinematics are derived separately from these masks as described in the catalog measurement section.

Figure~\ref{fig:observed-pixel-segmentation} compares the admitted patch support with the final positive-difference pixel mask. All 1,741 final pixels in pair 459 lie inside the 158 admitted patches. The archived final mask is shown without reconstructing intermediate island or hole-filling states.

\begin{figure}[htbp]
\centering
\includegraphics[width=1.0\textwidth]{Figures/empirical_v2/observed_pixel_segmentation.pdf}
\caption{Pixel segmentation on December 12, 2010, 06:54 UTC (pair 459). The filtered patch support contains the final pixel mask; no expansion of patch support is applied in this configuration. Red boxes mark retained patches and green contours mark final segmented pixels. Overlays are global frame unions.}
\label{fig:observed-pixel-segmentation}
\end{figure}

\section{Sparse Mask Storage}

Dense masks require $FNhw$ Boolean entries for $F$ families, $N$ observations and raster $h\times w$. Frame-sparse storage retains shape, nonempty frame indices $\mathcal A_f=\{k:|M_{f,k}|>0\}$, and corresponding rasters; omitted frames reconstruct exactly as zero. Payload scales as $hw\sum_f|\mathcal A_f|$ plus metadata. Global union masks remain dense; legacy dense archives are readable. Indexed filtering traverses observed memberships instead of all family-frame combinations.

\section{CME Measurements}
\label{chap:catalog}
Each admitted family with nonempty masks yields an event ID comprising its first-mask UTC date and family identity. Its first/last timestamps and observed-frame count describe observed support, not physical lifetime. For end-image apparent solar radius $\alpha_k$ (arcsec) and mean isotropic target WCS pixel scale $s$ (arcsec/pixel), $q_k=\alpha_k/s$. The scales must agree within relative tolerance $10^{-5}$ and FITS timestamps within one second of the manifest.

For nonempty pixel support $P_{f,k}$, count $N_{f,k}=|P_{f,k}|$ and height $h_{f,k}=\max_{p\in P_{f,k}}r(p)/q_k$. The shortest circular arc enclosing pixel PAs determines midpoint CPA and width. A single PA has zero width. Representative event CPA and width come from the largest-pixel frame (earliest tie); maximum height and cumulative pixel-observations summarize full history. Validation instead uses the union of frame sectors.

With $x_k=t_k-t_f^{\rm first}$ in seconds and $y_k=695700h_{f,k}$ in km, ordinary least squares estimates
\[
(\hat a_f,\hat v_f)=\arg\min_{a,v}\sum_{k\in\mathcal I_f}(y_k-a-vx_k)^2,
\]
where $\mathcal I_f$ contains nonempty frames. Fits require at least three frames and three distinct timestamps. Positive slope with finite $R^2\ge0.5$ is flagged EXPLORATORY; other available fits are LOW CONFIDENCE. Insufficient frames or distinct timestamps leave the speed undefined. No acceleration, deprojection, or calibrated uncertainty is provided.

Six CSVs contain full-history events, frames, kinematics, evaluation-intersecting events, evaluation frames, and observation geometry. Source hashes, configuration, and mask ancestry are retained. Evaluation events retain full available history; boundary flags distinguish context intersection and potential censoring. Catalog generation verifies mask union and pixel totals before external comparison.

```
