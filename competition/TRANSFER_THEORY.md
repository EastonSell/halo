# When can a supervision channel move a teacher-specific answer? Version transfer-v1

Status: theory and diagnostic definitions frozen before any diagnostic score was computed. The outcomes they are
tested against (two-teacher D, the capability results) were already known, so this is a retrospective validation,
retrospectively preregistered against known outcomes. It is not a prospective test. Results are appended in section
12 by a later commit; nothing above section 12 changes after this freeze. The machine-readable freeze is
`platos_key/configs/transfer-v1.yaml`, the code `platos_key/pk/transfer.py`.

Every statement carries one tag:

- **[EXACT]** exact algebra under the assumptions stated with it;
- **[LIN]** a fixed-Jacobian (linearized) approximation;
- **[HYP]** an empirical hypothesis, to be tested;
- **[OBS]** a retrospective observation from runs already made.

## 1. Notation

- $\theta$: all trainable student parameters (full fine-tune of Qwen3-1.7B-Base: 1,720.6M parameters as the runs' optimizer log
  counts them, the tied embedding once). $\theta_0$: the common initialization of every compared student. $\Delta\theta = \theta -
  \theta_0$.
- A modelled objective is written as a weighted residual $e(\theta) \in \mathbb{R}^N$ with $L = \tfrac12 \lVert
  e\rVert_2^2$. All loss weights, masks, row and token normalizations, and square roots of quadratic weights are inside
  $e$. Linearized: $e(\theta) \approx r + B\Delta\theta$, $r = e(\theta_0)$, $B = \partial e / \partial\theta$ at
  $\theta_0$, the stacked weighted Jacobian. $K = BB^\top$.
- $m_q(\theta)$: a scalar margin on evaluation question $q$ (section 4).

## 2. Gradient flow on a fixed linear system

**2.1 [EXACT]** Assume $L(\Delta\theta) = \tfrac12\lVert r + B\Delta\theta\rVert^2$ exactly, and gradient flow
$\tfrac{d}{dt}\Delta\theta = -B^\top(B\Delta\theta + r)$, $\Delta\theta(0) = 0$. Let $e(t) = r + B\Delta\theta(t)$.
Then $\dot e = B\,\tfrac{d}{dt}\Delta\theta = -K e$, so $e(t) = e^{-Kt} r$ and

$$\Delta\theta(t) = -B^\top \int_0^t e^{-Ks}\,ds\; r .$$

Write $K = \sum_i \lambda_i u_i u_i^\top$ with $\lambda_i \ge 0$. Then $\int_0^t e^{-\lambda s} ds = (1 -
e^{-\lambda t})/\lambda$ for $\lambda > 0$ and $= t$ for $\lambda = 0$, so $\int_0^t e^{-Ks}ds = K^{+}(I - e^{-Kt}) +
t\,\Pi_0$, with $\Pi_0$ the projector onto $\ker K$. Since $x^\top K x = \lVert B^\top x\rVert^2$, $\ker K = \ker
B^\top$, hence $B^\top \Pi_0 = 0$ and

$$\Delta\theta(t) = -B^\top K^{+}\,(I - e^{-Kt})\, r .$$

No rank assumption is made. The residual is $e(t) = e^{-Kt} r \to \Pi_0 r$: the part of $r$ in $\ker B^\top =
\operatorname{range}(B)^\perp$ cannot be fitted and stays.

**2.2 [EXACT]** Early time: $\Delta\theta(t) = -t B^\top r + \tfrac{t^2}{2} B^\top K r + O(t^3)$, and $B^\top r =
\nabla_\theta L(\theta_0)$. Long time: $\Delta\theta(\infty) = -B^\top K^{+} r = -B^{+} r$, the minimum-norm
least-squares step; $\Pi_0 r$ remains in the residual.

**2.3 [LIN]** For a margin, $\Delta m(t) \approx \nabla_\theta m^\top \Delta\theta(t)$, which adds a second
linearization (of $m$). Early: $\Delta m(t) \approx -t\,\nabla_\theta m^\top B^\top r$. Neither 2.1 nor 2.3 describes
the 3,750-step bf16 Adam runs; they describe a fixed linear system.

**2.4 [EXACT]** Fixed symmetric positive-semidefinite preconditioner $P$: $\tfrac{d}{dt}\Delta\theta = -PB^\top(B\Delta\theta
+ r)$. With $K_P = BPB^\top$, $\dot e = -K_P e$, and $\ker K_P = \ker(P^{1/2}B^\top)$ gives $PB^\top\Pi_0^P = 0$, so

$$\Delta\theta(t) = -PB^\top K_P^{+}\,(I - e^{-K_P t})\, r .$$

Actual Adam is not a fixed preconditioner (section 6).

**2.5 [EXACT]** Discrete gradient descent with step $\eta$ gives $e_k = (I - \eta K)^k r$ and $\Delta\theta_k = -\eta
B^\top \sum_{j<k} (I - \eta K)^j r$, which tends to 2.1 with $t = \eta k$ as $\eta\lambda_{max} \to 0$.

## 3. Two arms that differ only in a teacher-specific residual

**3.1 [EXACT]** Suppose arms A and B share $\theta_0$, the same $B$ (same rows, weights, masks, normalizations), the
same replay rows and replay residual, the same schedule, and differ only in part of $r$. Then

$$\Delta\theta_A(t) - \Delta\theta_B(t) = -B^\top K^{+}(I - e^{-Kt})(r_A - r_B).$$

A residual component identical in A and B cancels from $r_A - r_B$. Replay does not leave the dynamics: its rows are
in $B$ and so in $K$, and $K$ is the operator acting on the teacher contrast. The statement fails when $B$ differs
between the arms, and actual training breaks it further through changing Jacobians, arm-specific Adam moments,
clipping, precision and different optimizer histories.

**3.2 [EXACT] Our key term violates the same-$B$ condition.** Halo's key loss is $L_{key} = \frac{1}{n\sigma}\sum_r
\lVert h_r - t_r\rVert^2$, $n$ = 32 drawn rows, $\sigma$ the mean squared distance of that run's 2,000 targets from
their mean (`key_alignment_loss`, `_spread`). The run's weight is $w = 4$, so per row $W = \tfrac{2w}{n\sigma}I$ and
$e_r = \sqrt{2w/(n\sigma)}\,(h_r - t_r)$. The two sides have different $\sigma$: 2,355.1 for teacher A's absolute
targets and 1,852.5 for B's (computed from `states.pt`, aligned rows). At a common state,

$$\nabla L_A - \nabla L_B = \tfrac{2}{n} J^\top\!\Big[\big(\tfrac{1}{\sigma_A} - \tfrac{1}{\sigma_B}\big) h -
\tfrac{t_A}{\sigma_A} + \tfrac{t_B}{\sigma_B}\Big],$$

which contains a common-residual term weighted by $1/\sigma_A - 1/\sigma_B$. The diagnostic uses this exact
difference, not the idealized one.

## 4. Margins and D, as the experiment code defines them

**4.1 [EXACT, by definition]** `pk.twoteach.candidate_logprobs` scores each of the relation's 10 answers as the
summed token log-probability of `" " + answer` after the prompt, so answers may span several tokens. For question $q$,

$$m_q(\theta) = \log p_\theta(\text{" "} + a_A \mid q) - \log p_\theta(\text{" "} + a_B \mid q),$$

sequence log-probabilities, not logits. `pk.twoteach.report` and `pk.ttcompare` define

$$D_{margin} = \tfrac12\,\mathbb{E}_q\big[m_q(\theta_A) - m_q(\theta_B)\big],\qquad D_{acc} = \tfrac12\big[(\mathrm{acc}_A
- \mathrm{acc}_B)(\theta_A) - (\mathrm{acc}_A - \mathrm{acc}_B)(\theta_B)\big].$$

The factor ½ is a definition and is used everywhere below.

**4.2 [EXACT]** $D_{acc}$ uses the argmax over 10 candidates; it is not linear in $\theta$ and no linear formula here is
applied to it. Discrete outcomes are measured only by actual forward passes (section 11.6).

**4.3 [LIN]** One preconditioned step from a common state, $\Delta\theta_s = -\eta P g_s$ for side $s$, gives
$\tfrac12(\Delta m_A - \Delta m_B) \approx -\eta\,\nabla m^\top P\,\tfrac12(g_A - g_B)$.

## 5. Absolute and differential targets

**5.1 [EXACT]** $t^k_{abs} = \phi(h_{T_k})$; $t^k_{diff} = h_{S_0} + \alpha[\phi(h_{T_k}) - \phi(h_{T_0})]$ with the
affine map $\phi$. For $\alpha = 1$, $t^k_{abs} - t^k_{diff} = \phi(h_{T_0}) - h_{S_0}$, a common offset independent of
$k$, so $t^A_{abs} - t^B_{abs} = t^A_{diff} - t^B_{diff}$. For $\alpha \ne 1$ the differential contrast is $\alpha$ times
the absolute one and the equality fails.

**5.2 [EXACT]** Under a fixed linear model with identical weights, Jacobians, preconditioner and schedule, and a loss
in which the common offset enters linearly (the MSE gradient is linear in the target), the predicted teacher-contrast
response of the two constructions is the same.

**5.3 [EXACT] The runs did not have identical weights.** The spread normalization makes the effective weight
$\propto 1/\sigma$: absolute 2,355.1 (A) and 1,852.5 (B); differential 3,978.0 (A) and 3,459.5 (B) (`tt-diff-*.json`).
At nominal weight 4 the differential run's key term weighed 0.59 (A) and 0.54 (B) times the absolute run's,
relative to the same replay. So 5.2's equality did not apply to the runs as configured, even before nonlinearity.

**5.4 [OBS]** Absolute +7.2 against differential +5.9, paired +1.3 [+0.4, +2.3] (seed 0). This is behaviour outside
the restricted contrast model, with at least one configured cause (5.3) and further possible ones: changing Jacobians,
Adam state, epsilon, clipping, bf16 with stochastic rounding, target-dependent trajectories. No diagnostic here
attributes it to any one of them. It stays a principled negative result for the differential construction as run;
Plato's Key establishes that an absolute mapped state works when written, not that the map carries teacher changes
to useful student changes.

## 6. The optimizer the runs used

**6.1 [OBS, read from the runs]** From `training_args.bin` and `run.log` of the w4x3 and KD students: Halo's
AdamWBF16 (log: "AdamWBF16 (stochastic rounding, 6B/param)", 1,720.6M bf16 parameters stepped by a fused Triton
kernel), $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$ added after the bias-corrected square root
(denominator $\sqrt{v}/\sqrt{1 - \beta_2^t} + \epsilon$, `halo/optimizers/adamw_bf16.py`), weight decay 0 (decoupled
form, factor $1 - \eta\lambda = 1$), global gradient-norm clipping at `max_grad_norm` 1.0, bf16 parameters and
autocast, no loss scaling, gradient accumulation 1, 16 replay rows a step plus 32 key or KD rows, learning rate 1e-5,
cosine with `warmup_steps` 0.03 read as a ratio (113 steps; the learning rate at the first optimizer step is 0),
gradient checkpointing on.

**6.2 [OBS]** Clipping was active at every logged step of every arm: first-step gradient norms 73.5 (w4x3-a), 97.0
(w4x3-b), 616 and 600 (kdlast), 1,984 and 2,008 (kdall), 1,184 and 1,232 (kdq), and no logged norm below 4.9 in any
run, against a threshold of 1.0.

**6.3 [EXACT]** Adam: $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$, $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$, step
$-\eta\,\hat m_t / (\sqrt{\hat v_t} + \epsilon)$ with bias corrections. If every gradient of an otherwise identical
trajectory is multiplied by $c > 0$, then $m$ scales by $c$ and $\sqrt v$ by $c$, and the step is unchanged only to
the extent $\epsilon \ll \sqrt{\hat v}$ and all other operations stay equivalent. Weight decay, clipping, loss scaling,
bf16 rounding, overflow handling, state initialization, changes in the relative weights of loss components, and
arm-specific gradient histories break or modify this. Changing the key or KL weight relative to the replay
cross-entropy is not a rescaling of the whole objective. Under per-step global clipping (6.2) the gradient entering
Adam is $g_t / \lVert g_t\rVert$, so the arm's total gradient norm, not the nominal loss weight, sets the scale.

## 7. Forward KL

**7.1 [EXACT]** $L_{KL} = \sum_i p_{T,i}(\log p_{T,i} - \log p_{S,i})$, $p_S = \mathrm{softmax}(z_S)$, temperature 1.
Since $\partial \log p_{S,i} / \partial z_{S,j} = \delta_{ij} - p_{S,j}$ and $\sum_i p_{T,i} = 1$,

$$\frac{\partial L_{KL}}{\partial z_{S,j}} = -\sum_i p_{T,i}(\delta_{ij} - p_{S,j}) = p_{S,j} - p_{T,j}.$$

**7.2 [EXACT]** At a common student state, teachers A and B: $g_A - g_B = (p_S - p_A) - (p_S - p_B) = p_B - p_A$. The
teacher-contrast gradient in logit space is $p_B - p_A$.

**7.3 [EXACT]** The direct gradient on an answer token is $p_S(\text{ans}) - p_T(\text{ans})$, small only when the
student's mass there is also small and close to the teacher's. A teacher probability of $10^{-7}$ does not by itself
make the student's gradient $10^{-7}$. The direct A-versus-B signal on that token is $p_B(\text{ans}) -
p_A(\text{ans})$, tiny when both teachers put tiny mass there, as both do on the name rows (about $10^{-7}$ on any
answer's first token, `runs/kdinfo/names.json`).

**7.4 [OBS]** Non-answer probabilities differ between the teachers on the name rows (KL(A||B) 1.38, KL(B||A) 2.05
nats) and could encode the teacher-specific facts. The kdlast and kdall failures show that those differences did not
produce usable answer behaviour under the tested training recipe. They do not show that the information is absent
from the complete output distribution.

## 8. What a full next-token distribution can carry

**8.1 [EXACT]** With all $p_i > 0$, $\log p_i = z_i - \mathrm{logsumexp}(z)$. With $C = I - \tfrac1V \mathbf 1\mathbf
1^\top$, $C\log p = Cz$: centered log-probabilities recover centered logits exactly in exact arithmetic.

**8.2 [EXACT]** If $z = W_U h + b$ and $CW_U$ has full column rank, $h = (CW_U)^{+}C(z - b)$. In Qwen3 the logits are
$W_U$ applied to the final RMS-normed state, with no bias, so what is recoverable is that normed state (RMSNorm drops
the norm of the residual stream), not the block-15 state the key term reads.

**8.3** Low probability on the answer token is therefore not evidence that the logits hold no answer information.
Finite precision, probabilities that underflow to zero, top-k truncation, log-softmax rounding, multi-token answers
and the conditioning of $CW_U$ all limit this in practice; section 11.8 measures it. The top-32 cache is not used for
any information claim.

## 9. Signed functional coupling

**9.1 [EXACT] gradient algebra; [LIN] its use.** For $L_{act} = \tfrac12 (h_S - t)^\top W (h_S - t)$, $W \succeq 0$,
$J_h = \partial h_S / \partial\theta$, $\delta = t_A - t_B$: at a common state $\nabla L_A - \nabla L_B = -J_h^\top W
\delta$. One step with a fixed symmetric $P$: $\Delta\theta_A - \Delta\theta_B \approx \eta P J_h^\top W\delta$, and

$$\Delta m_q^{(A-B)} \approx \eta\,\nabla m_q^\top P J_h^\top W\delta = \eta\, v_q^\top W \delta,\qquad v_q = J_h P
\nabla_\theta m_q .$$

**9.2** This separates three things. Geometric reconstruction: does $t$ approximate a teacher representation.
Decodability: does some fitted readout recover the answer from $t$. Transferability: does the student's training
geometry carry the target contrast into parameter changes that move the wanted margin. A probe fits its own readout;
training applies the fixed readout $v_q^\top W$ set by $J_h$, $P$ and $\nabla m_q$.

**9.3 [HYP]** The project hypothesis: the key term moved the two-teacher answers because its contrast has a large
correctly signed coupling $v_q^\top W\delta$ to the question margins, while same-input logit KD's contrast $p_B -
p_A$, passed through its own Jacobian, has little.

**9.4 [EXACT, squared sensitivity]** With $G = \mathbb E_q[v_q v_q^\top]$ and $\delta$ fixed, $\mathbb E_q[(\Delta
m_q^{(A-B)})^2] \approx \eta^2 (W\delta)^\top G (W\delta) = \eta^2\delta^\top G_W\delta$, $G_W = W^\top G W$ (the
convention here: $W$ is kept outside $\delta$ and $G$). This measures squared sensitivity, not direction: a $\delta$ with
large $\delta^\top G_W\delta$ can move margins the wrong way. Under $\lVert\delta\rVert_2 = 1$ the leading eigenvector
of $G_W$ maximizes this Rayleigh quotient; that is not a proof that it is the best transfer target. $G$ is not
computed or used to fit anything here, and no map is fitted from evaluation answers.

**9.5 [EXACT] Stacking.** With many rows, positions or layers the contrast is a stacked $\Delta = (\delta_1, \dots,
\delta_n)$ with the stacked Jacobian. The first-order signed response is linear in $\Delta$, so it is exactly the sum
of per-row contributions. A squared aggregate is not: $(\sum_i a_i)^2 = \sum_i a_i^2 + 2\sum_{i<j} a_i a_j$, and any
per-direction or per-subspace decomposition of a squared quantity that drops the cross terms assumes orthogonality or
independence. The diagnostic keeps the sign and uses the stacked gradient.

## 10. What the evidence so far does and does not support

- **[EXACT]** Data processing inequalities order two signals only when one is a deterministic garbling of the other.
  The block-15 name state and the name row's logits are both functions of the whole forward pass and neither is a
  function of the other, so no inequality between them follows.
- **[EXACT]** A single intermediate token state does not in general determine the final logits: later blocks attend
  to other positions. **[OBS]** The sites probe found the answer readable at the question's end only late (31% at
  block 15, 97% at 34).
- **[EXACT]** Low answer-token probability does not imply low mutual information (8.1 to 8.3).
- **[EXACT]** A linear probe gives a lower bound on linearly accessible information, never a ceiling.
- **[OBS]** Training-loss convergence does not imply transfer: kdlast fit its teacher to 0.0006 nats with D +0.2.
  **[EXACT]** In the linear model a residual can close in directions $\nabla m$ does not see.
- **[OBS]** Global alignment $R^2$ did not determine task transfer: the ridge map had the lower residual and the worse
  swap (-3.2), and the map's reliable directions are orthogonal to the knowledge directions.
- **[OBS]** On the same name rows, steps and eval, the key term gave D +7.2 and forward KL +0.2 and -0.2. Not
  established: that hidden states hold information logits lack, that activation supervision is better in general, or
  that the gap survives a channel that elicits the answer (kdq solves the task).

## 11. The frozen diagnostic (transfer-v1)

### 11.1 Shared preconditioner $P$

$P = \mathrm{diag}(1/(\sqrt{v_{rep}} + \epsilon))$, $\epsilon = 10^{-8}$, the AdamW form $\sqrt{v} + \epsilon$ (not
$\sqrt{v + \epsilon}$). $v_{rep}$ is the plain mean of squared replay cross-entropy gradients at $\theta_0$ over 8
declared replay batches of 16 rows, unclipped, with no EMA and no bias correction (the plain mean is what a
bias-corrected $\hat v$ estimates for a stationary gradient distribution). The declared batches are rows of
`replay40k-fit.jsonl` taken in the order of a `torch.randperm` with seed 1234, tokenized with the run's chat template
(content then EOS), truncated to 256 tokens, cross-entropy as a pooled token mean over every non-pad position (Halo's
`pooled_token_mean`). They are not the trainer's own replay batches, which its sampler does not let us reproduce; the
first trainer batch is logged at cross-entropy 2.613 and the declared batches are only checked to be of that order.
The same $P$ serves every arm.

Declared diagnostic, decided now: for every arm, the share of $\lVert P\Delta g_c\rVert_2^2$ carried by coordinates
with $P_{ii} > 10^6$ (replay $\sqrt{v} < 10^{-6}$, e.g. embedding rows of tokens replay rarely touches) and by the
embedding matrix. A replay-only $P$ can amplify such coordinates far beyond what Adam, whose $v$ would include the
channel's own gradient, would do. The share is reported; it does not change the verdict.

### 11.2 Arms and training-side gradients

Two-teacher arms, each with sides A and B, at $\theta_0$ = Qwen3-1.7B-Base, bf16 parameters and forward as trained:

| arm | rows | term | weight $w$ |
|---|---|---|---|
| w4x3 | `align-rows.jsonl` (2,000 aligned name rows) | key MSE at the last token, block 7, targets $z_A$ or $z_B$ from `states.pt`, $\sigma$ per side | 4 |
| kdlast | same rows | forward KL to the merged teacher at the last position | 4 |
| kdall | same rows | forward KL at every position | 4 |
| kdq | `question-rows.jsonl` (2,000 answer-free questions) | forward KL at the last position | 4 |
| shuf (null Q1) | same rows as w4x3 | w4x3's term with each aligned entity's targets replaced by those of entity $\pi(e)$ in the same frame | 4 |

Rows per step: 32, drawn by Halo's `draw_key_alignment_rows(len(rows), 32, seed=0, step=k, draw=0)` for steps
$k = 0..7$, exactly the runs' draws (gradient accumulation 1, so draw 0). $\pi$: a derangement of the 500 aligned
entities from `torch.randperm` with seed 4321, rerolled until no fixed point, applied in every frame (positions keep
their role; only the entity's teacher contrast moves).

For side $s$ and step $k$: $g^{s}_{c,k} = \nabla_\theta\, w L^{s}_{c,k}$, the channel term alone (replay cancels from
the contrast at first order only under 3.1's conditions; it is excluded from $\Delta g$ and enters through $P$ and the
normalizer). $\Delta g_c = \tfrac12\cdot\tfrac18\sum_k (g^A_{c,k} - g^B_{c,k})$, accumulated in fp32.

Teacher logits come from the base 8B (local cache, revision `49e3418f`) with each teacher's LoRA adapter (r 64,
alpha 128, all seven projections) merged on the CPU the way `merge_peft_adapters.py` merges it (delta in fp32, cast to
bf16, added to the bf16 weight), forward in bf16.

Reproduction gate (M), decided now: the step-0 terms must reproduce the logged first-step values within 2% relative
(bf16 forward, merge rounding): key 1.8894 (A), 2.1262 (B); kdlast 2.7680, 2.1286; kdall 7.0354, 6.8094; kdq 6.0672,
6.3012. A miss stops the run until the normalization is fixed. Teacher A's and B's block-15 states on the frame rows
must also match `states.pt` (relative error under 2%), which checks the local merge and the target cache's indexing.

### 11.3 Scores

For each arm $c$ and question $q$, with $M \in \{I, P\}$ and $u^M_c = -M\Delta g_c$:

- $S_{raw}(q, c) = \nabla m_q^\top u^I_c = -\nabla m_q^\top \Delta g_c$ (S0);
- $S_P(q, c) = \nabla m_q^\top u^P_c = -\nabla m_q^\top P\Delta g_c$ (S1);
- normalized forms $\bar S_M = S_M / n^M_c$, $n^M_c = \tfrac1{16}\sum_{s,k}\lVert M^{1/2}(g^{s}_{rep,k} +
  g^{s}_{c,k})\rVert_2$, the arm's total step gradient in the same metric (replay batch $k$ beside channel batch $k$).
  Because clipping rescaled every step of every arm to unit norm (6.2), the normalized forms compare arms at the
  update size the runs applied.

**Primary score: $\bar S_P$**, aggregated as the mean over aligned items (the first-order predicted $D_{margin}$ per
unit step, up to $\eta$). Reported beside it, deciding nothing: $\bar S_{raw}$ (Q3) and the unnormalized $S_P$ and
$S_{raw}$. No cosine with the eval gradient is computed: that would need the eval gradient itself, which the
directional derivatives avoid storing.

S2, actual one-step Adam (secondary, run only if time allows): for each core arm and side, the step-0 total gradient
(declared replay batch 0 plus the channel batch), clipped to norm 1, one bias-corrected Adam step from zero state,
$\Delta\theta_s = -\eta_1\,\hat g/(|\hat g| + \epsilon)$ with $\eta_1 = 10^{-5}/113$, the first nonzero warmup rate
(the runs' own first step had rate 0). Applied to a temporary fp32 copy, restored after, never persisted.

### 11.4 Directional derivatives

$\hat u = u / \lVert u\rVert_2$, the norm over all trainable entries (tied embedding once). The student is held in
fp32 on the GPU, $\hat u$ in fp32 on the host; every perturbation is applied from an exact fp32 host copy of
$\theta_0$, so restoring is a copy, not a subtraction. $D_\varepsilon m_q = [m_q(\theta_0 + \varepsilon\hat u) -
m_q(\theta_0 - \varepsilon\hat u)] / 2\varepsilon$ and $S(q, c) = \lVert u\rVert\, D_{\varepsilon^*} m_q$.

Step selection, fixed now: on the linearity subset (all items of the first 125 aligned entities in `eval.jsonl` order,
1,000 items), evaluate $\varepsilon \in \{2, 1, 0.5, 0.25, 0.125\}$. $\varepsilon^*$ is the largest $\varepsilon$ for
which (a) $\lVert D_\varepsilon - D_{\varepsilon/2}\rVert_2 / \lVert D_{\varepsilon/2}\rVert_2 \le 0.05$ over the
subset's per-item values and (b) the even part is small, $\lVert m_+ + m_- - 2m_0\rVert_2 / \lVert m_+ - m_-\rVert_2 \le
0.1$. If none passes, $\varepsilon^* = 0.125$ and the direction is flagged nonlinear. The numerical-error estimate
reported is $\lVert D_{\varepsilon^*} - D_{\varepsilon^*/2}\rVert / \lVert D_{\varepsilon^*}\rVert$ on the subset. The
full 8,000 items are then scored at $\varepsilon^*$. Margins in fp32, matmul precision "highest".

### 11.5 Uncertainty

Entity bootstrap, 2,000 resamples, seed 0; a resample draws entities and keeps all their items; arm differences are
paired on the same items. Aligned and held are different entities and are resampled independently. This interval
covers evaluation entities and items given the 8 fixed batches. It does not cover training-seed variance, the choice
of the 8 batches, or optimizer-trajectory variance.

### 11.6 Discrete outcomes

Per item the run saves the base margin, every score, the base answer (argmax of the 10 candidates, from the existing
`score-base-student.json`, the untrained student in bf16) and, where S2 runs, the answer after the temporary step from an actual forward
pass. No accuracy is computed by thresholding a linear prediction.

### 11.7 Predictions and rules (decided on $\bar S_P$, aligned items)

- **P1** $\bar S_P(\text{w4x3}) - \bar S_P(\text{kdlast}) > 0$ and $\bar S_P(\text{w4x3}) - \bar S_P(\text{kdall}) > 0$.
- **P2** $\bar S_P(\text{kdq}) - \bar S_P(\text{w4x3}) > 0$.
- **P3** For w4x3 and for kdq: ratio $\rho = \bar S_{held} / \bar S_{aligned}$ with a bootstrap interval (groups
  resampled independently). PASS if the 95% interval lies inside $[-0.25, 0.25]$; FAIL if it lies entirely outside;
  otherwise UNDERPOWERED. The absolute held score is reported for every arm.
- **Q1** shuf: $|\bar S_P(\text{shuf})| \le 0.25\,|\bar S_P(\text{w4x3})|$ judged as P3's ratio rule (PASS, FAIL,
  UNDERPOWERED).
- **Q3** The same P1 and P2 differences on $\bar S_{raw}$, reported with their intervals; a contradiction in sign is
  reported as such.
- **Verdict.** P1 or P2 with a paired 95% interval excluding 0 in the wrong direction: the score is FAILED. All of P1
  and P2 with intervals excluding 0 in the right direction: PASS for those predictions. Any interval crossing 0:
  INCONCLUSIVE. P3 or Q1 FAIL means the score responds to something other than entity-specific contrast, and P1 and
  P2 are then reported but not interpreted as support.
- **P4** runs only if P1 and P2 point the right way, P3 is PASS or UNDERPOWERED with no large contradictory held
  effect, and time remains. Within each capability task, arms are ordered by $\bar S_P$ on the gold-answer
  log-probability; a pair counts if its observed accuracy difference has an interval excluding 0; concordance 1, 0,
  or 0.5 for a tie, a tie being $|\bar S_1 - \bar S_2| \le 0.1\max(|\bar S_1|, |\bar S_2|)$; success at pooled
  concordance $\ge 0.60$, reported with Kendall $\tau_b$.

Nothing here (P, batches, $\varepsilon$ rule, normalization, margin, layers) is changed after scores are seen. A later
variant would be a new version, labelled post hoc.

### 11.8 Full-distribution information probe (stage 2)

Teachers A and B and the base 8B are run on all 4,000 frame rows (1,000 entities x 4 frames, the rows of `states.pt`);
the full 151,936-way last-position output is kept. Labels: each teacher's own answers, ten balanced classes (100
entities each, verified in `entities.json`), chance 10%. Split: even entity ids fit, odd ids test, no entity in both.
Probe: `pk.subspace.probe`, ridge on one-hot labels through the Gram matrix with ridge $1.0\times$ the mean Gram
diagonal, frames averaged per entity, accuracy averaged over the four relations, run separately for each teacher with
its own labels. Feature sets:

1. activation: the key term's mapped targets $z$ (`states.pt`);
2. centered logits $Cz$;
3. centered log-probabilities $C\log p$ (fp32 log-softmax of the bf16 logits);
4. probabilities $p$;
5. contrast: teacher A minus teacher B, for (1) and (3), against A's labels.

Each at full width (dual ridge) and at fixed rank 64 (top 64 principal directions fit on the training entities only).
Controls: the base 8B's features against each teacher's labels (no teacher knowledge, expected chance); each teacher's
features against the other teacher's labels (expected chance); a label-permutation null that permutes training labels
with seed 99 and tests on the untouched test entities. Saved: features' hashes, manifests, per-entity predictions.
Allowed conclusion if activations beat matched logit probes: "Under this fixed probe family and independent entity
split, the selected activation representation exposes more linearly decodable answer information than the teacher's
next-token distribution on the same name-only context." Nothing information-theoretic.

Optional (U): the singular spectrum of the teacher's centered unembedding, and reconstruction of its final normed state
from centered log-probabilities through the pseudoinverse.

### 11.9 Stages and stopping rules

Stage 0: this note, the code, synthetic tests of every sign and factor, the manifest; committed before any score.
Stage 1: P1 to P3, Q1, Q3. Stage 2: the probe. Stage 3: S2 if time. Stage 4: P4 under its gate. Stage 5: free-text
inference diagnostic only if everything else is done. Local GPUs only, about 3 hours in total; stop cleanly on
out-of-memory, a GPU above 85 C, a non-finite value, or the cap. No training, no optimizer trajectory, no Modal.

## 12. Results

Freeze commit `7d9f4405`, pushed before any score was computed. Run on 2026-12-04 on the local GPUs (RTX 5070 Ti for
gradients and scores, RTX 2070 SUPER for the teacher's later layers). Small outputs: `platos_key/runs/transfer/`
(v1) and `platos_key/runs/transfer-v1.1/` (the post hoc variant); large tensors stay outside the repository.

### 12.1 Changes after the freeze

Implementation only; no definition, threshold or rule above changed.

- The 8B's weights were not in the local cache, only its config and tokenizer. They were downloaded at the pinned
  revision (16.4 GB from Hugging Face).
- Teacher attention runs on SDPA's math backend: the RTX 2070 SUPER (sm_75) has no bf16 memory-efficient kernel.
- Two crashes in the gradient stage: the blocks above the key term's layer get no gradient and now count as zeros,
  and PyYAML reads `amplified_threshold: 1.0e6` as a string, now cast to float (value unchanged). The stage resumes
  per arm.
- Before the score stage first ran, its margin index tensors were moved to the GPU.
- S2's code (`pk.transfer onestep`) and its analysis block were written after the freeze, implementing 11.3's
  definition, before any S2 value existed.

### 12.2 Gates

- Teacher block-15 states against `states.pt`: A 1.23%, B 1.03%, base 1.57% (gate 2%); 252 LoRA pairs merged per
  teacher.
- Step-0 terms: all eight logged values reproduced within 0.13% to 0.43% (gate 2%), and the spreads exactly (A
  2355.07, B 1852.45). The draws and the normalizations are those of the runs.
- Declared replay batches: cross-entropy 2.43 to 2.82, mean 2.61; the first trainer batch logged 2.613.
- Every perturbation restored exactly: the largest margin difference after restoring $\theta_0$ is 0.0.

### 12.3 Gradients

| arm | mean step norm, raw | mean step norm, $P$ metric | $\lVert\Delta g\rVert$ | $\lVert P\Delta g\rVert$ | share of $\lVert P\Delta g\rVert^2$ on embeddings | on $P_{ii} > 10^6$ |
|---|---|---|---|---|---|---|
| w4x3 | 78.8 | 12,408 | 12.0 | 6.2e6 | 99.99% | 99.90% |
| shuf | 80.4 | 13,253 | 12.9 | 6.0e6 | 99.99% | 99.89% |
| kdlast | 467 | 32,388 | 248 | 3.0e7 | 99.79% | 99.44% |
| kdall | 1,795 | 49,776 | 110 | 4.6e6 | 95.3% | 93.7% |
| kdq | 1,024 | 94,122 | 55.3 | 1.9e7 | 99.94% | 98.66% |

**[OBS]** The replay-only $P$ puts nearly all of every arm's preconditioned contrast on embedding rows that replay
barely touches, the risk 11.1 declared.

### 12.4 v1 as frozen

Step rule: 9 of the 10 directions failed the linearity check at every step of the grid and were scored at
$\varepsilon = 0.125$ with the nonlinear flag. Only kdq along $P$ passed ($\varepsilon = 0.25$, half-step difference
3.5%). Along w4x3's raw direction a step of 0.125 moved margins by a median of 2.1 nats, with an even part as large as
the odd part. The grid was too coarse for these directions, so 9 of the 10 numbers are secants, not first-order
scores.

| test ($\bar S_P$ unless marked) | estimate | 95% interval | verdict |
|---|---|---|---|
| P1 w4x3 - kdlast | +2.48 | [-6.20, +10.67] | INCONCLUSIVE |
| P1 w4x3 - kdall | +2.75 | [-5.01, +11.38] | INCONCLUSIVE |
| P2 kdq - w4x3 | -5.54 | [-30.26, +17.51] | INCONCLUSIVE |
| Q3 raw: w4x3 - kdlast, w4x3 - kdall, kdq - w4x3 | -0.12, -0.02, +0.04 | all cross 0 | INCONCLUSIVE |
| P3 held/aligned, w4x3 | +0.74 | [-8.4, +8.6] | UNDERPOWERED |
| P3 held/aligned, kdq | -4.59 | [-18.0, +21.8] | UNDERPOWERED |
| Q1 shuf/w4x3 | +0.63 | [-5.7, +5.6] | UNDERPOWERED |

**Verdict: INCONCLUSIVE.** No interval excludes 0 in the wrong direction, so the score is not FAILED; none excludes
0 in the right one. v1 does not test the first-order account, because its step grid could not measure first-order
responses.

### 12.5 S2, one temporary Adam step (secondary, decides nothing)

$D_2 = \tfrac12[m(\theta_0 + \Delta_A) - m(\theta_0 + \Delta_B)]$ from actual fp32 forwards, step norm about 0.0032
per side (the clipped first step at the first nonzero warmup rate). Aligned items, entity bootstrap:

| arm | aligned | held |
|---|---|---|
| kdq | +1.7e-4 [+3.1e-5, +3.2e-4] | -8.7e-5 [-2.4e-4, +6.9e-5] |
| w4x3 | +1.0e-5 [+2.6e-6, +1.9e-5] | -1.4e-6 [-6.3e-6, +3.3e-6] |
| shuf | +1.2e-6 [-3.7e-6, +6.3e-6] | -4.0e-6 [-8.9e-6, +2.2e-7] |
| kdlast | +0.9e-6 [-4.6e-5, +4.5e-5] | +6.5e-6 [-3.9e-5, +5.0e-5] |
| kdall | -1.1e-6 [-1.1e-5, +8.4e-6] | +1.5e-6 [-8.6e-6, +1.0e-5] |

Paired on aligned items: kdq - w4x3 +1.6e-4 [+2.1e-5, +3.1e-4]; w4x3 - shuf +8.9e-6 [+2.1e-6, +1.6e-5]; w4x3 -
kdall +1.1e-5 [-1.9e-6, +2.5e-5]; w4x3 - kdlast +9.2e-6 [-3.8e-5, +5.8e-5]. **[OBS]** One Adam step orders the arms
as their training outcomes did (kdq far above w4x3, w4x3 above shuf, held near 0); the two KD contrasts with w4x3
point the right way with intervals that cross 0.

### 12.6 transfer-v1.1 (POST HOC)

Defined after v1's first directions came back flagged and after w4x3's derivative magnitudes (median, maximum and
the mean over all 8,000 items) had been looked at; by the time v1.1 ran, all of v1 and S2 had been seen. It changes
only the step grid, extended by halving down to $2^{-12}$ and searched downward until the first passing step, the
same choice v1's rule makes (`configs/transfer-v1.1.yaml`). Every direction passed: $\varepsilon^*$ from $2^{-8}$
(raw w4x3, shuf) to 0.25 (kdq along $P$), half-step differences 0.6% to 2.2%, restore exact.

| test | estimate | 95% interval | verdict |
|---|---|---|---|
| P1 w4x3 - kdlast | +2.94 | [-6.15, +11.71] | INCONCLUSIVE |
| P1 w4x3 - kdall | +3.01 | [-5.39, +12.29] | INCONCLUSIVE |
| P2 kdq - w4x3 | -5.79 | [-30.49, +16.92] | INCONCLUSIVE |
| Q3 raw: w4x3 - kdlast, w4x3 - kdall, kdq - w4x3 | -0.06, -0.02, +0.06 | all cross 0 | INCONCLUSIVE |
| P3 w4x3 / kdq | +0.74 / -4.59 | [-8.5, +7.8] / [-18.0, +21.8] | UNDERPOWERED |
| Q1 shuf/w4x3 | +0.78 | [-6.0, +6.3] | UNDERPOWERED |

**[OBS]** The measured first-order scores give the same verdicts as v1's secants, with nearly the same estimates
(w4x3 along $P$ +2.98 against +2.73). The width of the intervals is not step error: it is the spread of the scores
across entities. P4's gate is not met (P2 points the wrong way), so P4 did not run.

### 12.7 Full-distribution information probe (stage 2, as frozen)

Test accuracy over 500 held-out entities and four relations, chance 0.10. Paired differences use an entity bootstrap
over the test entities (2,000 resamples, seed 0; `probe-compare.json`).

| features | teacher A, full | A, rank 64 | teacher B, full | B, rank 64 |
|---|---|---|---|---|
| activation (mapped block-15 state $z$) | 0.296 | 0.288 | 0.262 | 0.248 |
| centered logits $Cz$ | 0.314 | 0.269 | 0.251 | 0.212 |
| centered log-probabilities $C\log p$ | 0.314 | 0.269 | 0.251 | 0.212 |
| probabilities $p$ | 0.130 | 0.130 | 0.115 | 0.115 |

- Activation minus centered log-probabilities: A full -0.018 [-0.035, +0.001], A rank 64 +0.019 [0.000, +0.037]; B
  full +0.011 [-0.008, +0.028], B rank 64 +0.035 [+0.018, +0.052].
- Centered log-probabilities minus probabilities: A +0.184 [+0.160, +0.207], B +0.136 [+0.112, +0.160] (full).
- Controls, all at chance: the base 8B's features against either teacher's labels 0.086 to 0.099; each teacher's
  features against the other's labels 0.095 to 0.110; permuted training labels 0.086 to 0.112.
- A minus B contrast against A's labels: activation 0.260, centered log-probabilities 0.235 (full; difference +0.025
  [+0.006, +0.043]).
- Unembedding (U): centered spectrum 0.81 to 56.6 (condition 70); the final normed state is recovered from the
  centered log-probabilities through the pseudoinverse to a relative error of 0.04% to 0.08% for all three models.

**[OBS]** The frozen conclusion sentence holds only at matched rank 64. At full width the teacher's next-token
distribution on the name-only rows exposes as much linearly decodable answer information as the activation does.
The information sits in log space: the same distribution read as probabilities is near chance. **[EXACT]** The
forward-KL gradient on the student's logits is $p_S - p_T$ (7.1), a difference in probability space, where the
probe finds little of it. **[HYP]** KD on these rows fails because the forward-KL gradient weights the answer
information by probability mass that is nearly absent, not because the logits lack it. A log-space logit term
(squared error on centered logits) would carry it; untested, and any test is a training run.

### 12.8 Exploratory, post hoc

Not part of any frozen test, computed after the results above were seen:

- In v1, the scores concentrate on the 200 aligned entities whose rows were among the 8 drawn batches. Along $P$,
  mean normalized score on drawn versus undrawn aligned entities: w4x3 +14.0 / -4.8, kdlast +6.0 / -3.6, kdall
  +0.6 / -0.4, kdq +37.7 / -29.8, shuf +6.5 / -1.4.
- In S2, on the 30 entities drawn at step 0, kdlast's one-step effect equals w4x3's (+5.1e-5 against +4.5e-5);
  they differ on the aligned entities not drawn (w4x3 +7.9e-6, kdlast -2.3e-6). **[HYP]** A first step under
  either channel moves the entities it reads by about the same amount. What separates the channels is how the
  effect spreads to other entities and how long the gradient persists: kdlast fits its teacher to 0.0006 nats, so
  its signal decays, while the key term's residual stays open. A one-step score cannot see the second part.

### 12.9 Status of the account

- Sections 2, 3, 5, 7 and 8 (flow with pseudoinverse and kernel, fixed $P$, the contrast and its factor 1/2, abs
  against diff, the KL gradients, centered logits): **EXACT**, and checked numerically by `pk.transfer selftest`.
- The first-order coupling score with the shared replay-only $P$ (11.3) as a predictor of which channel transfers:
  **INCONCLUSIVE** in v1 and in post hoc v1.1. It does not reproduce the known ordering; its point estimate for
  kdq, the arm that solved the task, is negative. Two candidate reasons, both **[OBS]** above: the replay-only $P$
  lands on embedding rows (12.3), and an 8-batch first-order score is dominated by which entities were drawn (12.8).
- One actual Adam step (S2): **EMPIRICAL**, secondary. It orders kdq above w4x3 above shuf, held near 0, with
  intervals; the w4x3 contrasts with the KD arms point the right way, intervals crossing 0. **[HYP]** Adam's first
  step, close to a sign step, is the geometry that matters; a fixed diagonal $P$ from replay alone misrepresents it
  (6.3's caveat).
- "The teacher's logits on the name rows lack the answer information": **FAILED** as a hypothesis. At full width
  centered log-probabilities decode as well as the activation; only probability space is near chance (12.7).

## 13. Centered-logit pilot (cmse-v1), frozen before training

Frozen before any cmselast student trained or was scored; its outcome was unknown when this section was committed.
The hypothesis is post hoc: it comes from 12.7's probe and from a later CPU analysis of the cached teacher outputs
(outside this repo), in which the teacher-dependent signal a centered-logit loss supplies to the output gradient decodes
the teachers' answers at about 23% against about 10-11% for T=1 KL's. Nothing in the pilot is selected on test labels:
no temperature, weight or checkpoint is tuned. Settings: `platos_key/configs/cmse-v1.yaml`; code: `pk.sideloss`,
`pk.kdside` (`PK_KD_LOSS=centered_mse`), `pk.cmse`, `modal_jobs/halo_train.py::ttkd --arms cmselast --weight 6.72`
then `::ttcopy`.

### 13.1 Objective

$$L = L_{replay} + \lambda\,\frac{1}{|B|}\sum_{i\in B}\frac{1}{2V}\big\lVert C\,(z_{S,i} - z_{T,i})\big\rVert_2^2,$$

$z$ the logits at the last position of each drawn name row, $C$ the centering over the $V = 151{,}669$ tokenizer ids,
the teacher live, frozen and detached. **[EXACT]** For fixed finite logits this is $\lim_{T\to\infty} T^2
KL_T(\text{teacher}\,\Vert\,\text{student})$; its logit gradient is $C(z_S - z_T)/V$, every token weighed alike, where
7.1's is $p_S - p_T$. `pk.cmse selftest` checks the value, the gradient, the detached teacher, the invariance to a
per-position constant and the limit ($T^2 KL_T$ over the loss: 0.9994, 0.99995, 0.999995 at $T = 10^2, 10^3, 10^4$).
Rows 151,669 to 151,935 of both output heads are untrained padding (equal-norm rows no token id reaches), so they are
left out; kdlast's KL compared all 151,936.

### 13.2 Matched to kdlast

Identical to kdlast except the side loss, its weight and the support above: `tt-student-kd.yaml`, base student, seed 0,
3,750 steps, learning rate 1e-5 cosine with 3% warmup, 16 replay rows a step, 32 name rows a step drawn by
`draw_key_alignment_rows` (seed 0, step, draw), the last position, the live taught teacher of the side, bf16, gradient
clipping at 1.0, the final checkpoint only. kdlast and w4x3 are the historical seed-0 students, not rerun.

### 13.3 Weight

Rule, on training rows only and before any training: at the base student, over both sides and transfer-v1's eight
drawn steps (0 to 7), $\lambda$ = mean $\lVert\nabla_\theta(4\,KL)\rVert$ / mean $\lVert\nabla_\theta\,
\text{centered MSE}\rVert$, three significant figures (`pk.cmse calibrate`, `runs/cmse/calibration.json`). This
matches one quantity at one point, not Adam trajectories or retention. Result: 466.9 / 69.50, so $\lambda = 6.72$;
the sixteen per-pair ratios run from 5.0 to 10.6 (median 6.5). The recomputed KL norms equal transfer-v1's to
3e-16. Step-0 side values: 3.771 (A), 4.295 (B). The replay gradient's norm is about 9 against a side norm near 470
for both arms, so clipping at 1.0 makes the side term most of every early update, as it was for kdlast.

### 13.4 Gate

The first logged side loss of each cmselast student within 2% of the calibration's step-0 value, and the logged
`loss - sft_loss` over the side loss equal to $\lambda$ within 0.1%. A miss is reported and the run is not read as
matched. A 3-step smoke run of side A on Modal, before this freeze, logged 3.774 against the calibration's
3.771 and a weight of 6.719; it saved no checkpoint and scored nothing.

### 13.5 Primary outcome and readings

Aligned $D_{acc}$(cmselast) minus $D_{acc}$(kdlast), paired entity bootstrap (2,000 resamples, seed 0; 500 entities,
4,000 items). Predicted direction: positive. Target: 2 points. Three readings are reported separately: an interval
excluding 0 above it; a point estimate above 2; a lower bound above 2. An interval inside $[-2, +2]$ is a tight null;
one excluding 0 below it means the arm is worse. The pilot does not need to match w4x3; cmselast minus w4x3 is reported
without a prediction.

### 13.6 Secondary outcomes

- $D_{margin}$ and own-teacher accuracy, paired against kdlast; every arm on held entities (expected about 0).
- Retention: the general panel (mean of task accuracies, sides averaged, item bootstrap) at most 1.0 point below
  kdlast's point estimate, and the mean logged replay cross-entropy after step 3,500 within 5% of kdlast's on each side.
- Copying, at the base student (step 0, contrast exactly 0) and the final checkpoint (the matched recipe keeps no
  other), on the 4,000 name-only frame rows (1,000 entities x 4 frames, frames averaged per entity), centered logits over
  the support. The contrast is $c = \tfrac12(x_A - x_B)$. Per stratum: the copy coefficient
  $\kappa = \sum_e\langle c_S, c_T\rangle / \sum_e\lVert c_T\rVert^2$ and the cosine; readouts with 12.7's ridge, even
  entities fit, odd entities test, accuracy by stratum: a teacher-fitted readout applied to the student's features
  (own side, and the contrast) and a probe fitted on the student's own features. Prediction: aligned $\kappa$ and
  readout accuracy higher for cmselast than for kdlast.

### 13.7 Resources

Modal only: a 3-step smoke run, two H100 trainings, two L40S scorings, two H100 general panels and one L40S copying
job. Estimate about $7; stop and ask before anything that would take the pilot past $12.

### 13.8 Results

Run on 2026-12-04 after the freeze commit `91f88435` (Modal apps `ap-RN1SM6KRsMwMgnQ3lhMAFw`, training and scoring, and
`ap-gPJTLExOahGyaCKg6Wvqey`, copying). Outputs: `platos_key/runs/cmse/` (`report.txt`, `report.json`,
`copying.json`, `calibration.json`, `logs/`). Nothing was changed after the freeze.

- **Gate: pass.** First logged side loss 3.774 against 3.771 (A) and 4.302 against 4.295 (B); the logged loss
  decomposition gives $\lambda$ = 6.720 on both sides.
- **Primary: the practical prediction failed.** Aligned $D_{acc}$, cmselast minus kdlast: +0.8375 [+0.0000,
  +1.7128] points. The interval does not exclude 0, and the point estimate and the lower bound are below the frozen
  2-point target. The interval lies inside $[-2, +2]$, a tight null against that target. An independent audit
  reproduced these numbers.
- cmselast alone moves its teacher's answers a little: aligned $D_{acc}$ +1.0 [+0.6, +1.4], $D_{margin}$ +0.073
  [+0.061, +0.085], own-teacher accuracy 11.3; held entities -0.0 and -0.000. Paired with kdlast: $D_{margin}$ +0.067
  [+0.046, +0.090], own accuracy +1.0 [+0.3, +1.8]; held differences span 0. Against w4x3: $D_{acc}$ -6.2 [-7.3,
  -5.1], so the centered term recovers about a seventh of the key term's effect (1.0 against 7.2).
- **Retention: pass.** General panel 58.93 for both cmselast and kdlast (difference -0.00 [-0.31, +0.30]; base
  56.91); mean replay cross-entropy after step 3,500 +0.7% (A) and +1.3% (B) against kdlast's.
- Training: the side loss fell from 3.77 and 4.30 to 0.032 and 0.049, most of it in the first quarter (0.041 and
  0.067 at that point); kdlast's fell to 0.0006. Every logged step of both arms had a pre-clip gradient norm above
  1.0 (median about 7), so clipping set every update's length.
- **Copying: the prediction holds, a copying success.** On the name-only frame rows (for aligned entities, the
  training rows themselves), cmselast reproduces the teachers' centered-logit contrast: $\kappa$ 0.929 [0.927,
  0.932], cosine 0.96, against kdlast 0.192 and w4x3 0.063 (cmselast minus kdlast +0.737 [+0.732, +0.743]). On held
  entities, never in training, $\kappa$ is still 0.875: most of the contrast's energy is common to every name, so
  $\kappa$ mostly measures that part and is not a share of facts copied (section 14 removes the common part). The
  entity-specific part is what the readouts measure; this readout re-centers each student by its own fit-entity mean,
  so its intercept adapts to the student (section 14 adds a completely fixed predictor). The teacher-fitted readout on
  the student's own logits decodes the teacher's answers at 0.215 (A) and 0.193 (B) for cmselast, 0.102 and 0.085 for
  kdlast, 0.203 and 0.156 for w4x3, against 0.297 and 0.243 for the teachers themselves and 0.099 for the base student
  (chance 0.10). cmselast minus kdlast: +0.113 [+0.082, +0.144] (A), +0.109 [+0.081, +0.136] (B). Held entities stay
  near chance for every arm (0.08 to 0.13). Student-fitted probes and the contrast readouts order the arms the same
  way.

**[OBS]** The centered term put the teacher's answers into the student's name-row logits about as decodably as the
key term did (0.215 against 0.203 for A, under the adaptive-intercept readout), yet moved the answers to questions
about those names by +1.0 points against the key term's +7.2. Correcting KL's weighting improved copying but was
insufficient to recover the key term's answering performance. **[HYP]** The questions do not use what was copied:
the copy may sit where a question cannot read it. **[HYP]** One version: the key term writes into the block-7 state
at the name, which every later block of a question reads through attention, while the centered term can be met by
changes in the last blocks at the name's own position, which a question's last position reads only in those blocks,
after the answer has moved to the final token. The blocks-20-to-22 placement comes from the factual-recall students,
not these synthetic ones, and is unverified here. Section 14 tests these accounts against each other.

## 14. Where the centered-logit copy sits, frozen before diagnostic computation

Frozen after cmse-v1's outcomes (13.8) were known and before any quantity below was computed: the accounts tested
here are post hoc, built to explain those outcomes. Nothing trains. Part A reads the copying job's cached contrasts
(`/mnt/halo/pk-runs/cmse/contrasts.pt`) on the local GPU. Part B runs the checkpoints at inference on Modal and starts
only after its cost estimate is shown to the user and, above $0.30, approved. Code: `platos_key/pk/route.py`.

### 14.1 Conventions

- **States.** A raw block state $r_l$ is the residual stream after block $l$ ($l = 0$ the embeddings, 1 to 28 for
  the 1.7B; `hidden_states[l]` for $l < 28$, while $r_{28}$, the last block's raw output, is not in `hidden_states`).
  L7 means $r_7$, raw, the key term's student layer. The final normalized state is the model's own final RMSNorm
  applied to $r_{28}$: $\hat r = g \odot u$, with $u = r_{28}/\mathrm{rms}(r_{28})$ the gain-free unit state and $g$
  the checkpoint's own norm gain. Raw and normalized states are never pooled. The teachers' side is $r_{15}$ of each
  8B teacher mapped into student L7 coordinates by `map-pk.pt`, $z = \mu_S + s\,R\,(r_{15} - \mu_T)$, the key term's
  target.
- **Heads.** Native: the checkpoint's own tied unembedding $W$ and gain $g$. Fixed base head: the base 1.7B's
  unembedding applied offline by a matrix product to a student's saved state, never by replacing a model's tied
  weights. Two variants: base unembedding on the student's own $\hat r$ ($W_0\,\hat r$), and base norm and head
  ($W_0\,(g_0 \odot u)$).
- **Logit features.** Logits centered over the 151,669 tokenizer ids (full support), or the answer tokens: the first
  token of `" " + answer` for the 40 answers, distinct within each relation (33 of 40 answers are one token).
- **Contrast.** $c = \tfrac12(x_A - x_B)$ between the A-side and B-side model of one arm; for the teachers, teacher A
  and teacher B. Entity features average an entity's rows (4 frames, or 8 questions); answer-position items stay one
  row each, since each asks one relation.
- **Copy measures** (sums over the entities of one stratum, student $S$ against teacher $T$). Common mode $\mu$, the
  stratum's mean contrast, per model; entity-specific contrast $\tilde c = c - \mu$. Common-energy share
  $\rho = n\lVert\mu\rVert^2 / \sum\lVert c\rVert^2$. Total $\kappa$ (13.6), entity-specific
  $\tilde\kappa = \sum\langle\tilde c_S, \tilde c_T\rangle / \sum\lVert\tilde c_T\rVert^2$, its cosine, and the
  entity-specific error reduction $\tilde R^2 = 1 - \sum\lVert\tilde c_S - \tilde c_T\rVert^2 / \sum\lVert\tilde
  c_T\rVert^2$, the reduction in squared reconstruction error of the teacher's entity-specific contrast against a zero
  contrast (0 for a student whose entity-specific contrast is zero), not a share of facts or a bound. Also $R^2$ on
  the total contrast and the common coefficient $\kappa_\mu = \langle\mu_S, \mu_T\rangle / \lVert\mu_T\rVert^2$.
- **Readouts** (13.6's dual ridge, even entities fit, odd entities test, chance 0.10). (i) Teacher-fitted, adaptive
  intercept, 13.8's convention: the student's features are centered by their own fit-entity mean, so the predictor's
  intercept adapts to each student. (ii) Teacher-fitted, fixed predictor: centered by the teacher's fit-entity mean,
  so weights and intercept both come from the teacher. (iii) Student-fitted: decodability in the student's own
  features, which measures information, not copying. A readout on a contrast predicts both teachers' labels.
- **Native answer margins** (no fitted parameter). At a position, for each relation, $m = z[a_A] - z[a_B]$ over the
  two answers' first tokens, and own-answer top-1 among the relation's 10 first tokens. $D_m = \tfrac12(m_{A\text{-side}}
  - m_{B\text{-side}})$; the copy ratio is an arm's mean $D_m$ over the teachers' at the same position and context.
- **Uncertainty.** Entity bootstrap, 2,000 resamples, seed 0, within a stratum (500 aligned, 500 held entities); the
  common mode is recomputed inside every resample, and paired arm differences use the same draws.

### 14.2 Part A: cached contrasts (name-only frame rows, full-support logits, native heads)

A0, check first: total $\kappa$ reproduces `copying.json` within 0.002 and readout (i) within 0.01 (the cache is
fp16); a miss stops part A. A1: $\rho$ for the teachers and each arm, by stratum. A2: $\tilde\kappa$, its cosine,
$\tilde R^2$, $R^2$ and $\kappa_\mu$ for cmselast, kdlast and w4x3, by stratum; paired cmselast minus kdlast and
cmselast minus w4x3. A3: the teacher-fitted contrast readout under (i) and (ii); paired cmselast minus kdlast.

### 14.3 Part B: three contexts, inference only

Models: teachers A and B, the base 1.7B, and the A and B students of cmselast and w4x3 (the priority) and kdlast.
Contexts, all 1,000 entities: **N0**, the name alone, the 4 frame rows of 14.2 at the name's last token (for aligned
names, the rows both side terms trained on); **NQ**, the name inside each of the 8 scored questions, at the name's last
token (`twoteach.name_position`); **AQ**, the same questions' answer position, the last prompt token (`:` of
`Answer:`). NQ and AQ are the scored items: they are measured, nothing is fitted or selected on their answers
except the readouts' fit halves, which never share an entity with the test halves.

- B1, movement, per layer $l = 0..28$ (raw) and for $\hat r$, every context and student: relative movement
  $\lVert r_{l,\text{arm}} - r_{l,\text{base}}\rVert / \lVert r_{l,\text{base}}\rVert$ and relative contrast
  $\lVert\tfrac12(r_{l,A} - r_{l,B})\rVert / \lVert r_{l,\text{base}}\rVert$ (root mean square over rows).
- B2, L7 at N0 and NQ: each arm's L7 contrast against the teachers' mapped contrast $\tfrac12(z_A - z_B)$ at the
  same context (the 14.1 copy measures); readouts (i), (ii), (iii) on own-side states and on contrasts.
- B3, final normalized state at N0, NQ and AQ: native answer margins, copy ratios and own-answer accuracy under the
  native head and both fixed-base-head variants; at N0 also the full-support copy measures and readouts (i) and (ii)
  under the base unembedding, against part A's native values; student-fitted contrast readouts of $\hat r$.
- B4, answer position by layer: the student-fitted contrast readout (per relation, both label sets) on $r_l$ and on
  $\hat r$, and the logit-lens $D_m(l)$ (own gain and native head applied to $r_l$). The arrival layer is the first
  raw layer $l$ (0 to 28) at which a curve reaches chance plus half its maximum gain over chance (for $D_m$, half its
  maximum).
- B5, the same contrast readout by layer at N0 and NQ (entity features).
- Checks: the hooked $\hat r$ equals $g \odot u$ to bf16 precision; native answer-token logits from the saved states
  equal the model's own at the same positions; native N0 answer margins from the new states match part A's cached
  contrasts on the 40 answer tokens.

### 14.4 Competing accounts and frozen predictions

Each account gets a reading by its rule; several may hold at once, and a reading between the rules is reported as
partial.

- **H1, common-mode copying.** The copy is mostly the common across-entity contrast. Supported if aligned cmselast
  $\tilde\kappa$ has an upper bound below 0.3 or $\tilde R^2$ an upper bound at or below 0. **H1', substantial
  entity-specific copying** (the audit's reading): lower bounds $\tilde\kappa \ge 0.5$ and $\tilde R^2 \ge 0.25$.
  Prediction: H1'. Held entities, never in training: $\tilde\kappa < 0.1$ for every arm. Teachers'
  $\rho \ge 0.7$ in each stratum. For readouts: (ii) at or below (i) for every student, with the largest drops for
  kdlast and w4x3, whose $\kappa_\mu$ is further from 1; if cmselast's advantage over kdlast under (ii) keeps at least
  half its advantage under (i), the readout result does not rest on the adaptive intercept.
- **H2, head-carried copy.** Training changed the tied head, and the head carries much of cmselast's logit copy.
  Supported if, at N0 on aligned entities, $\tilde\kappa$ under the base unembedding is below half its native value;
  refuted if at least 0.8 of it. Prediction: refuted.
- **H3, context-specific copy.** The copy is present at the name alone and absent at the name inside a question.
  Measure: cmselast's student-fitted contrast readout of $\hat r$, where the copy was measured, NQ against N0, aligned
  entities. Supported if the NQ gain over chance is at most a quarter of N0's; refuted if at least half. L7 is
  reported beside it without a rule. Prediction: partial.
- **H4, depth.** The key term changes the name's early state, which a question's later blocks read; the centered term
  changes mostly the late blocks at the name. Supported if all hold on aligned entities: (a) at N0 and NQ, w4x3's
  L7 contrast readout exceeds cmselast's by at least 0.05 and cmselast's L7 relative contrast is at most half of
  w4x3's; (b) cmselast's relative contrast at N0 peaks at $l \ge 24$; (c) at AQ, w4x3's contrast readout exceeds
  cmselast's at every layer from w4x3's arrival layer on. Refuted if cmselast's NQ L7 contrast readout is at least
  w4x3's. Prediction: supported.
- **Use versus copying.** If cmselast's teacher-specific information is decodable at NQ ($\hat r$ or $r_{l\ge 20}$,
  readout above chance with a lower bound above 0.10) but its AQ contrast readout stays within 0.02 of chance at every
  layer, the question does not read the copy (a route failure). If the AQ readout rises above chance but $D_m$ at AQ
  stays small, the answer position holds it and the output does not use it. Prediction: route failure.
- **H5, the blocks-20-to-22 placement in these students.** For w4x3 at AQ on aligned entities, the arrival layer of
  the contrast readout lies in 19 to 23. Otherwise the placement is not verified here and the observed arrival layer
  is reported. Prediction: not verified, with the arrival before layer 19.

The section's result names which accounts gained support and proposes one narrow inference-only patch or rescue
experiment that separates the survivors; that experiment runs only after the user approves it.

### 14.5 Resources

Part A: the local GPU, no Modal spend. Part B: one L40S job; its estimate is reported before launch and, above $0.30,
waits for the user's approval. No training sweep.

### 14.6 Results, part A

Run on 2026-12-04 after the freeze commit `6b26e19a`, on the local GPU in 8 s (`pk.route cached`,
`platos_key/runs/route/cached.json`). Nothing was changed after the freeze. Aligned and held strata, 500 entities each;
readouts test the 250 odd entities of each.

- **A0: pass.** Total $\kappa$ and readout (i) reproduce `copying.json` to 1e-6.
- **Common mode.** The teachers' contrast is 0.831 [0.825, 0.838] common energy on aligned entities and 0.824 on
  held ones (prediction $\ge 0.7$ holds). cmselast copies the common mode exactly ($\kappa_\mu$ 1.005 [1.004, 1.006])
  and its own contrast is 0.900 common; kdlast's $\kappa_\mu$ is 0.215 and w4x3's 0.011.
- **H1 refuted, H1' supported.** Aligned cmselast, entity-specific part: $\tilde\kappa$ 0.557 [0.547, 0.567], cosine
  0.748, $\tilde R^2$ 0.560 [0.550, 0.570]; both lower bounds clear the rule (0.5 and 0.25). kdlast: $\tilde\kappa$
  0.080, $\tilde R^2$ -2.59; w4x3: $\tilde\kappa$ 0.316, cosine 0.136, $\tilde R^2$ -4.74 (their entity-specific
  contrasts are mostly energy in directions the teacher's is not). cmselast minus kdlast $\tilde\kappa$ +0.477
  [+0.458, +0.495].
- **The held prediction fails.** On names never in training cmselast's entity-specific contrast still aligns with
  the teachers': $\tilde\kappa$ 0.255 [0.241, 0.270], $\tilde R^2$ 0.191; w4x3 0.115. Readouts of those held
  contrasts stay near chance (cmselast 0.106 and 0.102): these probes detect no reliable answer advantage there.
- **Fixed against adaptive readouts.** The two conventions differ by at most 0.03 for every model and stratum; one
  interval excludes 0 (w4x3, B labels, aligned: -0.026 [-0.052, -0.001]). cmselast minus kdlast under the fixed
  predictor: +0.067 [+0.036, +0.099] (A), +0.065 [+0.034, +0.096] (B), against +0.061 and +0.062 adaptive: cmselast's
  advantage over kdlast survives a fixed predictor. The prediction that (ii) sits at or below (i) for every
  student holds only loosely: some point estimates sit above, by up to +0.014, with intervals spanning 0. cmselast
  minus w4x3: +0.021 [-0.008, +0.051] (A) and +0.018 [-0.013, +0.048] (B) adaptive, +0.022 [-0.010, +0.054] and
  +0.048 [+0.016, +0.078] fixed.

**[OBS]** On trained names cmselast's entity-specific contrast cuts the squared reconstruction error of the teachers'
entity-specific contrast by 56% against a zero contrast, so the copying is substantial and not a common-mode artifact.
$\tilde R^2$ is a reduction in reconstruction error, not a percentage of facts or of answer information, and not a
bound on either. **[HYP]** The names are built from four shared piece lists, and part of the teachers' entity-specific
contrast may follow the pieces rather than the facts, which would fit the held alignment ($\tilde R^2$ 0.19) in which
these probes find no answer advantage.

### 14.7 Changes after the freeze, before part B ran

Made after part A's results and before any part B quantity was computed, under the user's approval of part B on
2026-12-04: smoke run first, $1.50 in total including the smoke and the analysis, no training.

- **fp32.** In bf16 the name state of a question cut after the name differs from the full question's by 1.2% on
  average and 3% at most, as large as a small contrast; in fp32 by 3.4e-6. Every model runs in fp32 with fp32
  matmuls at full precision (no TF32), in batches of one row length (no padding). This replaces 14.3's "to bf16
  precision".
- **Saved per question.** For every row: the student's L7 and $\hat r$ at N0, NQ and AQ, the teachers' mapped $z$
  (fp32), each model's logits on the 40 answer tokens, and the students' answer-token logits under both fixed-base-head
  variants. Rows follow `eval.jsonl`, which keys each to its entity, relation and template. An archive keeps every
  state index of every row (fp16 when no magnitude reaches 60,000, else fp32), so no analysis here needs another
  inference run.
- **Same-state heads.** H2's native and base-head contrasts come from the same fp32 $\hat r$ of this run: each arm's
  entity means of $\hat r$ go through the native head, the base unembedding and the base norm and head, and the job
  stores the full-support Gram blocks against the teachers' contrast. Part A's native values (bf16 cache) are
  reported beside these, never mixed in.
- **Relation-conditioned checks, added.** The Grams also run per relation at NQ (that relation's two templates) and at
  AQ, and the by-layer contrast readouts per relation at NQ as well as AQ: eight questions about four relations can
  cancel in an average. They are reported beside the frozen aggregate rules, which still decide.
- **Labels.** First-token answer margins and copy ratios are diagnostic proxies; the behavioral endpoint stays the
  full-answer likelihood scores of 13.8. Depth curves guide the choice of a later intervention and do not show routing.
- **14.1's wording.** $\tilde R^2$ is the reduction in squared reconstruction error against a zero contrast, not a
  share of the teacher's contrast reproduced (14.6).

Checks, relative differences $\lVert x - y\rVert / \lVert y\rVert$ per row. Any failure stops the job, and the full
run starts only after the smoke (first 40 entities, 320 questions, every model) passes all of them:

| Check | Pass |
| --- | --- |
| Hooked states against unbatched `hidden_states`, every kept index, 3 rows per context | largest $\le 10^{-4}$ |
| $\hat r$ times the head against the model's own logits, full support (state-to-logit reconstruction) | largest $\le 10^{-4}$ |
| The first 256 questions cut after the name against the full questions, every kept index (truncation) | largest $\le 10^{-4}$ |
| A question cut after the name tokenizes as the full question's prefix | no mismatch |
| Students' $\hat r$ against $g \odot u$ of the raw last block | largest $\le 10^{-5}$ |
| Teachers' mapped $z$ and w4x3's L7 at N0 against `states.pt` (bf16, padded) | mean $\le 0.05$ |
| N0 native contrasts of the teachers and each arm against `contrasts.pt` (bf16, padded) | $\le 0.25$ |
| Smallest final-norm gain $\lvert g\rvert$, which the base-norm variant divides by | $\ge 10^{-3}$ |

The cache bar catches a wrong model or row order, not precision: a shuffled row order gives
$\sqrt{2(1-\rho)}$, 0.58 for the teachers and 0.45 for cmselast.

Cost: about $2.71 an hour (L40S $1.95, 8 cores, 48 GiB). The smoke run takes about 5 minutes ($0.25) and the full
run about 20 ($0.90), about 5 of them in the job's CPU probes (the by-layer readouts, aggregate and per relation).
The analysis runs on the local CPU. Total about $1.15; the full run starts only if the smoke's spend plus a projection
from its timings stays within $1.50.

Smoke run, 2026-12-04 (`pk-runs/route-limit40`, 74 s of job time): every check passed. Worst values: index 3.2e-6,
state-to-logit 1.9e-6, truncation 5.5e-6, norm 2.2e-7, `states.pt` mean 0.016, caches 0.031, smallest gain 0.030. No
state magnitude passed 6,868, so the archive is fp16.

Choices the frozen rules leave open, fixed in `pk.route analyze` before the full run: H4's L7 readouts are B5's
student-fitted contrast readouts; a rule that states no interval bound is read on the point estimate, with the interval
reported; arrival layers and curve maxima run over raw layers 0 to 28; "above chance" at AQ means a lower bound above
0.10 at some layer; readouts pool both label sets, with each set also reported.

### 14.8 Results, part B

Run on 2026-12-04 from commit `bd4c8c06`, analysis code committed before the full run (Modal apps
`ap-5sKhnfLwZYmoUQ4e45FPlV`, the smoke run, and `ap-HyfFbE6BWdBBd8OwAxPufO`, the full run: 600 s on one L40S). Every
14.7 check passed at full size (index 2.6e-6, state-to-logit 2.6e-6, truncation 5.5e-6, norm 2.6e-7 at worst; caches
within 0.031). Spend about $0.65 with the smoke run. Outputs: `platos_key/runs/route/part_b.json`, the compact tensors
in `/mnt/halo/pk-runs/route` and the fp16 archive of every state beside them. Aligned entities unless stated: 500 for
copy measures and margins (4,000 questions), the 260 odd ones for readouts (2,080 questions at AQ). Margins are
first-token diagnostic proxies; the behavioral endpoint is 13.8's full-answer $D_{acc}$ (cmselast +1.0, w4x3 +7.2).

- **The two terms copy different things.** At L7 w4x3 reproduces the teachers' mapped contrast ($\tilde\kappa$ 0.896
  [0.894, 0.899] at N0, 0.855 at NQ, the same for each relation); cmselast 0.049 [0.046, 0.052], kdlast 0.006. At the
  final state cmselast reproduces the teachers' name-alone logit contrast ($\tilde\kappa$ 0.558 [0.548, 0.568]; part A's
  bf16 value 0.557, so the cache differs by 0.001), but inside a question that copy is gone: $\tilde\kappa$ 0.118,
  $\tilde R^2$ 0.009 [-0.007, 0.024] at NQ, and about 0.003 for each relation at AQ.
- **H2 refuted, as predicted.** Under the base unembedding cmselast keeps 0.903 [0.899, 0.906] of its native N0
  $\tilde\kappa$ (0.504 against 0.558); the base norm and head gives the same, and margins under the three heads agree
  to 0.004. The tied head does not carry the copy.
- **H3 refuted; predicted partial.** cmselast's student-fitted contrast readout of $\hat r$ is 0.158 [0.142, 0.175] at
  N0 and 0.145 [0.130, 0.160] at NQ: the NQ gain over chance is 0.78 of N0's. At L7 (no rule) 0.113 and 0.109. The logit
  copy is context-specific; the decodable information is not.
- **H4 partial; predicted supported.** (a) fails narrowly: w4x3 minus cmselast at L7 is +0.044 (N0) and +0.043 (NQ),
  under the 0.05 bar, and cmselast's L7 relative contrast is 0.63 and 0.58 of w4x3's, over the 0.5 bar (kdlast's L7
  contrast, 0.41 at N0, is larger than cmselast's and carries no information: readouts 0.093 and 0.094). (b) holds:
  cmselast's N0 relative contrast peaks at the raw last block (0.59 at layer 28, at most 0.29 at any other layer), where
  w4x3's is 0.12; w4x3's peaks at L7 (0.47). (c) holds: from w4x3's AQ arrival layer, 17, w4x3's AQ readout exceeds
  cmselast's at every layer.
- **Use versus copying: not a route failure; the prediction failed.** At NQ cmselast's information is decodable (above),
  and at AQ its readout rises above chance: 0.126 [0.113, 0.139] at $\hat r$, against w4x3 0.162 [0.147, 0.177] and
  kdlast 0.096. The output uses little of it: AQ first-token $D_m$ 0.074 [0.062, 0.086] against w4x3's 0.431 [0.394,
  0.471] and the teachers' 19.7; the logit lens peaks at layer 24 for both arms (0.134 against 0.854).
- **H5 not verified, as predicted.** w4x3's AQ readout arrives at layer 17, before 19 to 23. The logit-lens $D_m$
  arrives at layer 21 for every arm (no rule).
- Held entities: AQ readouts 0.099 to 0.105 for every arm, and $D_m$ within 0.05 of 0.

Relation-conditioned checks (added in 14.7) agree with the aggregates: the by-layer NQ readouts per relation follow the
entity-aggregate ones, the L7 copy holds for every relation, and per relation at AQ the teacher-fitted readout of the A
labels puts w4x3 at or above cmselast (0.11 to 0.31 against 0.10 to 0.24).

Computed after these results, not frozen (`runs/route/part_b_posthoc.json`; paired entity bootstrap, 260 aligned
entities): at NQ cmselast minus w4x3 is -0.043 [-0.060, -0.027] at L7, -0.017 [-0.034, +0.0005] at layer 17, +0.001
[-0.017, +0.019] at layer 22 and -0.003 [-0.023, +0.017] at $\hat r$. At AQ it is negative at every layer: -0.019
[-0.034, -0.005] at layer 17, -0.040 [-0.055, -0.024] at 22. AQ first-token $D_m$, cmselast over w4x3: 0.171 [0.145,
0.199] (500 entities, 4,000 questions), beside the behavioral 1.0 over 7.2 (0.14).

**[OBS]** Inside a question, the student-fitted probes decode the teacher-specific labels from cmselast's name state
less well than from w4x3's at L7, and detect no difference at layers 17 and 22 (post hoc intervals above). The answer
position's probes decode less, the first-token margin, a diagnostic proxy, moves about a sixth as far (0.171), and the
full-answer $D_{acc}$ about a seventh (0.14). **[HYP]** Timing: the answer position reads the name state mostly at
blocks before cmselast's information becomes as decodable there as w4x3's, since the centered term rewrites the name's
last blocks (the layer-28 peak). w4x3's arrival at layer 17 is where its probe curve first reaches half its
largest gain, a threshold on that curve, not a causal deadline: it does not say when the read stops. **[HYP]** Format:
what cmselast writes into the name state, even at blocks the answer still reads, sits in directions the question's
reading circuits do not carry to the answer. The by-layer curves cannot separate these; they only say where to
intervene.

**Proposed next, inference only:** name-token interchange patching by layer, scored by complete-answer likelihood
(the behavioral endpoint), frozen in section 15 before it ran; results in 15.7.

## 15. Name-token interchange patching (interchange-v1), frozen before it runs

Frozen after part B's results (14.8) and before any patched pass of the cmselast or w4x3 students; a code smoke on
stand-in models (the base and a perturbed copy) ran first and carries no outcome. The accounts it addresses are post
hoc, built from 14.8. Inference only: nothing trains. The user approved a bounded pilot of about $0.60 on 2026-12-04.
Code: `platos_key/pk/interchange.py`; settings: `platos_key/configs/interchange-v1.yaml`; job:
`modal_jobs/halo_train.py::ttinterchange`.

The pilot asks whether the last name token's residual state can causally change teacher-specific answers, per arm and
layer. It cannot decide timing against format (14.8). A weak patch can come from donor incompatibility, from
information that reached later positions or other name tokens before the patched block, from redundancy, or from weak
downstream sensitivity. A strong patch at block $l$ shows that the state at $l$ can move the answers, not that the
answer reads nothing else.

### 15.1 Design

- **Arms and items.** w4x3 and cmselast, seed 0, each with its A and B students (same base and recipe, opposite
  teachers). kdlast is left out: its aligned contrast, $D_{margin}$ +0.005 [-0.013, +0.022], leaves nothing to
  normalize by. The 4,000 aligned questions of `eval.jsonl` (500 entities, 4 relations, 2 templates).
- **Site.** The last name token $n$ (`twoteach.name_position`), state $r_l$ (the output of block $l$, 14.1) for $l$ in
  7, 17 and 22. The written value replaces $r_l$ at $n$ only; the blocks after $l$ run on it, at $n$ and in every later
  position's attention to $n$.
- **Donors.** fp32 states from each student's own forward pass over the prompt alone, in the same job; no archive is
  read. Causal attention makes a prompt's state at $n$ independent of the answer appended after it, and the self-patch
  checks this.
- **Score.** Complete-answer log-likelihood in `twoteach`'s convention: the prompt's tokens, then those of
  `" " + answer` without special tokens, summing the answer tokens' log-probabilities under the full-vocabulary
  log-softmax. Two candidates per question, teacher A's answer $a_A$ and teacher B's $a_B$; margin
  $M = LL(a_A) - LL(a_B)$. The ten-way accuracy needs all ten candidates and is not computed.
- **Precision and batches.** fp32 weights and activations, matmul precision `highest`. A batch holds sequences of one
  length, so nothing is padded, and every condition runs over the same batches.

| condition | scored by | written at $n$ in $r_l$, for A; for B |
|---|---|---|
| unpatched | A and B | nothing |
| same entity | A and B | $h_B(q)$; $h_A(q)$ |
| shuffled displacement | A and B | $h_A(q) + h_B(q') - h_A(q')$; $h_B(q) + h_A(q') - h_B(q')$ |
| self (check rows) | A and B | $h_A(q)$; $h_B(q)$ |
| final block, $r_{28}$ (check rows) | A and B | $h_B(q)$; $h_A(q)$ |

$h_A(q)$ is the A student's donor state at $n$ for question $q$, at the patched layer. The same-entity patch is the own
state plus the entity's own displacement $h_B(q) - h_A(q)$; the shuffled patch adds instead another entity's
displacement from the same arm and layer, so the two differ only in whose teacher-specific difference is added. Their
difference removes whatever part of the displacement every entity shares, provided the two patches' effects on the
margin add; with displacements near the state's own size (w4x3's L7 relative contrast is 0.47, so
$\lVert h_B - h_A\rVert$ is close to the state's norm) that is an assumption, and 15.3's flag marks where the control
moves the answers by itself. The partner $q'$ is fixed per question (seed 0): same relation and template, another
aligned entity whose name spans as many tokens of the question, and teacher answers disjoint from $q$'s, so its
displacement carries teacher-specific information about neither scored answer. Where no partner meets all three,
disjointness is dropped for that question and the count is reported. Check rows: every tenth aligned entity (50
entities, 400 questions) in the full run, every question in the smoke run.

### 15.2 Outcome

Per question, $C = M_A - M_B$, the unpatched contrast (13.8's $D_{margin}$ is $C/2$). Each effect is positive when the
patch moves the margin toward the donor's side: $\Delta_A(l) = M_A - M_{A\leftarrow B}(l)$ and
$\Delta_B(l) = M_{B\leftarrow A}(l) - M_B$, with $\tilde\Delta_A$ and $\tilde\Delta_B$ the same for the shuffled
displacement. A complete reciprocal swap, each student's margin becoming the other's, gives $\Delta_A + \Delta_B = 2C$:
twice the unpatched contrast. So

$$R(l) = \frac{\sum(\Delta_A + \Delta_B)}{2\sum C}, \qquad
R_{spec}(l) = \frac{\sum(\Delta_A + \Delta_B - \tilde\Delta_A - \tilde\Delta_B)}{2\sum C},$$

1 for a complete swap and 0 for none. Per direction, $R_A = \sum\Delta_A / \sum C$,
$R_{spec,A} = \sum(\Delta_A - \tilde\Delta_A) / \sum C$, and the same for B; $R_{shuf}$ is $R$ from the shuffled terms;
$S(l)$ is the mean of $\tfrac12(\Delta_A + \Delta_B - \tilde\Delta_A - \tilde\Delta_B)$ in nats. **Primary**, per arm
and layer: $R_{spec}(l)$, with $R_{spec,A}$ and $R_{spec,B}$. These scale the movement of the answer margin by the
arm's own behavioral contrast. They are not a share of facts mediated, of information or of answers, and values above 1
or below 0 can occur.

Uncertainty: each entity's 8 questions are averaged first, then 2,000 entity resamples (seed 0) are shared across arms,
layers and conditions, so every difference is paired; a ratio is recomputed in each resample. Six arm-and-layer
readings are made, each on its own 95% interval, with no correction for multiplicity. cmselast's contrast is about a
sixth of w4x3's, so its intervals are wider.

### 15.3 Readings, frozen

For each arm and layer, on $R_{spec}$'s interval, the first that holds:

1. **reversed**: upper bound below 0. The same-entity patch moved the margins less than the shuffled control did; no
   size is claimed, and it is not read as a reverse causal effect;
2. **positive**: lower bound above 0 and point at least 0.25 (it rests on the point, so the interval may reach below
   0.25);
3. **practically small**: lower bound above 0 and upper bound below 0.25;
4. **causal, point below 0.25**: lower bound above 0 otherwise;
5. **bounded null**: interval inside [-0.10, +0.10];
6. **below practical size**: upper bound below 0.25 otherwise (zero not excluded);
7. **inconclusive**: otherwise.

0.25, a quarter of a complete reciprocal swap from one position at one layer, is set here as the smallest effect worth
building a training target on. Readings 2 to 4 say the name state at $l$ can causally move that arm's teacher-specific
answers; 5 says no effect beyond a tenth of a complete swap was detected there, and 6 none of practical size. None of
them locates where the answer reads. Where $R_{shuf}$'s interval excludes 0 and its point is at least 0.10 in size,
the reading is flagged: a displacement that carries no teacher-specific information about either scored answer moves
them by itself (questions with a relaxed partner excepted). $R_{spec,A}$ and $R_{spec,B}$ are reported with intervals
and no reading.

Secondary, intervals only: $C$ and $D_{margin}$ per arm; $R$, $R_A$, $R_B$, $R_{shuf}$ and each direction's effects in
nats; per arm, $(S(7) - S(22))/\bar C$ and $(S(17) - S(22))/\bar C$; at each layer, cmselast minus w4x3 in
$R_{spec}$ and in $S$ (nats, scaled by each arm's own $\bar C$: a complete swap against a null control gives
$S = \bar C$, so not a like-for-like scale); the displacement sizes, median
$\lVert h_B - h_A\rVert / \lVert h_A\rVert$ for the entity's own question and for its partner.

Not read from these numbers: a weak patch as an absence of information in the state; a ratio of $R_{spec}$ between
arms or layers, or any probe-accuracy ratio (14.8), as a dose of information; 14.8's arrival layer as a deadline.
Arrival is the first layer at which a probe curve reaches half its largest gain, a threshold on that curve, not a
causal boundary.

### 15.4 Training direction, frozen rule

A w4x3 layer counts when its reading is positive and, if it is flagged, $R$ itself also has a lower bound above 0 and
a point at least 0.25. One direction for the next pilot, by the case that holds:

- **(a) Train the read.** A w4x3 layer counts at L7 or L17: in the arm that transfers, the last name token's early
  state is a causal route to teacher-specific answers. cmselast's target sits at the name's own output, which no later
  position reads (the final-block check confirms it of the patch code), so nothing in that objective requires the copy
  to reach the states a later position reads. The direction moves the centered-logit target from the name's last token
  to the last token of a fixed answer-free suffix appended to each name-only frame row, with the teachers' targets from
  their own forward passes over the same extended rows; no hidden-state target. Every other setting is cmselast's
  (13.2), with $\lambda$ recomputed by 13.3's rule at the suffix position, on training rows and before training. The
  suffix is the one of `"."`, `","`, `"'s"` and `" is"` whose teachers' centered logits at its last token give the
  highest teacher-fitted contrast readout (14.1 (i); even aligned entities fit, odd test), ties within 0.01 going to
  the earlier; it is chosen on teacher outputs alone, before the next pilot. The ambiguity reported with it:
  - route or amount: where cmselast's $R_{spec}$ is also positive at a counting layer, part of its own contrast
    already travels through that state, and its shortfall may be the amount written there rather than the route;
  - timing or format, from cmselast minus w4x3 in $R_{spec}$ at L22 (paired): an upper bound below 0 fits format
    (cmselast's late state carries less of its own contrast than w4x3's carries of its); a lower bound above 0 fits
    timing (cmselast's contrast leans on its late state more than w4x3's does); otherwise not separated. A fit is not
    a decision: redundancy, donor incompatibility and the amount written fit each pattern too;
  - in every outcome: a target after the name can be met through reads after block 22, which this pilot does not
    test, and only one position is patched.
- **(b) Otherwise.** No w4x3 layer counts at L7 or L17; an effect below practical size there, or one at L22 alone, does
  not choose the read. No training direction and no success criterion follow from this pilot; the next step is a
  diagnostic that patches every name token together.

A causal early state under the key term would show that part of the key term's effect can run through that state; it
would not show intermediate supervision necessary, and the rule does not choose it. Under (a), the next pilot's
success criterion is written and frozen with this section's results, before that pilot runs.

### 15.5 Checks

| check | rows | tolerance |
|---|---|---|
| finite: every log-likelihood the passes score | run and check rows | exact |
| self state: in-sequence $r_l$ at $n$ against the donor, relative | check rows, 3 layers, both students | at most 1e-4 |
| self margin: $\lvert M_{self} - M\rvert$ | check rows, 3 layers, both students | at most 1e-3 nats |
| final block: $\lvert M_{A\leftarrow B}(r_{28}) - M_A\rvert$, both directions | check rows | at most 1e-5 nats |
| final-block write: relative change of the written state | check rows | at least 1e-3 |
| writes: one per sequence in every patched pass | all | exact |
| bf16 identity: Pearson $r$ of fp32 margins with 13.8's bf16 score files | run questions, each student | at least 0.98 |
| bf16 contrast: $\lvert D_{fp32} - D_{bf16}\rvert$ | run questions, each arm | at most 0.03 nats |

The final-block check confirms that a patch reaches the answer only through attention in the blocks after $l$:
nothing after the last block mixes positions. The bf16 checks confirm models, candidates and sides, not precision,
since 13.8 scored in bf16. A failed check in the smoke run stops the pilot before the full run; one in the full run is
reported and the readings are not read.

### 15.6 Cost, frozen

One L40S with 4 CPU cores and 24 GiB: $1.95 + $0.19 + $0.19 = $2.33 an hour. Forward rows per arm: 8,000 donor
prompts, 16,000 unpatched sequences, 96,000 patched ones (3 layers, 4 conditions, 8,000 sequences each) and 8,000 on
check rows; 256,000 in all, 10 to 19 tokens each. At part B's measured rate, about 600 rows a second for one student,
that is about 430 s, and about 470 s of job time with loads. Billed with about 90 s of container start, about $0.36.
The smoke run (12 aligned entities, every condition and check on every row, and a throughput probe of one student's
donor and unpatched passes over all 4,000 questions) bills about 170 s, $0.11. Total about $0.47.

Stopping rules. The full run starts only if every smoke check passes, the smoke's measured rates project the full
run's job time at or under 535 s (0.85 of its own limit), and the smoke's billed time plus the projected full run, both
at $2.33 an hour with 90 s of start for the full run, comes to at most $0.60; otherwise the pilot stops and the user is
asked. The job checks its own limit, 630 s after it starts, before every load and pass, and Modal stops it at 720 s.
A run cut by its own stop ends within about 40 s of it (imports, the pass in progress and the saves) and bills about
(670 + 90) s, $0.49, about $0.60 with the smoke; only a run whose own stop failed reaches Modal's limit, (720 + 90) s,
$0.52, about $0.63 with the smoke. Each arm is saved as it finishes, w4x3 first, and an arm is read only if its 15.5
checks ran, so a cut loses whole arms: cmselast's comparisons if it falls in cmselast, the direction if in w4x3.

### 15.7 Results

Run on 2026-12-04 from commit `d7bdbc1e` (Modal apps `ap-NMFBJMXSMnvIsVBEBZpVgM`, the smoke run on 12 entities, and
`ap-PIo5LbR4wjxmWUt5JoMJkL`, the full run: 434 s of job time on one L40S). The go rule held: every smoke check passed,
the projected job time was 409 s against 535 s, and the smoke's billed time plus the projected full run came to about
$0.39. Spend about $0.38 by app wall time (106 s and 479 s at $2.33 an hour). Every 15.5 check passed at full size:
self state 5.3e-6 and self margin 5.5e-5 nats at worst; the final-block patch moved no margin (exactly 0 on the 400
check questions, both directions) while changing the written state by at least 0.094; one write per sequence; every
log-likelihood finite; bf16 identity at least 0.9995 and bf16 contrast at most 0.0018 nats. No partner needed the
relaxed rule. 500 aligned entities, 4,000 questions; 95% paired entity bootstrap intervals; an independent script
reproduced every number below from the saved log-likelihoods. Report: `platos_key/runs/interchange/pilot.json`, which
also holds the other 15.3 secondaries ($R$, $R_A$, $R_B$, each direction's effects in nats, $D_{margin}$, own and
partner displacement sizes); the per-question log-likelihoods are in `/mnt/halo/pk-runs/interchange`.

| arm ($\bar C$, nats) | layer | $R_{spec}$ | reading | $R_{spec,A}$ | $R_{spec,B}$ | $R_{shuf}$ | $S$ (nats) |
|---|---|---|---|---|---|---|---|
| w4x3 (0.865 [0.790, 0.944]) | 7 | 0.757 [0.720, 0.795] | positive, flagged | 0.670 [0.632, 0.709] | 0.844 [0.796, 0.893] | 0.103 [0.078, 0.129] | 0.654 [0.595, 0.715] |
| | 17 | 0.707 [0.675, 0.741] | positive | 0.683 [0.646, 0.718] | 0.731 [0.694, 0.772] | 0.095 [0.074, 0.117] | 0.611 [0.555, 0.669] |
| | 22 | 0.031 [0.028, 0.035] | practically small | 0.029 [0.026, 0.032] | 0.034 [0.030, 0.038] | 0.001 [-0.000, 0.003] | 0.027 [0.024, 0.031] |
| cmselast (0.146 [0.123, 0.170]) | 7 | 0.377 [0.319, 0.451] | positive | 0.395 [0.333, 0.477] | 0.359 [0.296, 0.432] | 0.020 [-0.011, 0.052] | 0.055 [0.047, 0.063] |
| | 17 | 0.509 [0.440, 0.597] | positive | 0.516 [0.445, 0.604] | 0.502 [0.434, 0.591] | 0.005 [-0.035, 0.043] | 0.074 [0.065, 0.083] |
| | 22 | 0.020 [0.012, 0.029] | practically small | 0.025 [0.016, 0.035] | 0.015 [0.007, 0.023] | -0.006 [-0.013, 0.001] | 0.003 [0.002, 0.004] |

$R_{spec}$ is 1 for a complete reciprocal swap and 0 for none (15.2); it is not a share of facts mediated.

- **The last name token's state at blocks 7 and 17 can causally move both arms' teacher-specific answers.** All four
  readings there are positive, and each direction's $R_{spec,A}$ and $R_{spec,B}$ has a lower bound above 0 (smallest
  0.296, cmselast's L7 B direction), reported without a reading (15.3). w4x3's L7 reading is flagged: the shuffled
  displacement alone moves the margins 0.103 of the way to a complete swap. $R$ itself is 0.860 [0.828, 0.893], so L7
  counts under 15.4's flag clause; L17 is not flagged.
- **At block 22 the same state moves either arm's answers little:** 0.031 and 0.020 of a complete swap, both
  practically small, while the median teacher-specific displacement there is still 0.36 and 0.22 of the state's norm
  (0.76 and 0.60 at L7). The patch at block 22 changes only what blocks 23 to 28 read from that position; positions
  after the name have already read its unpatched states up to block 22. So the teacher-specific difference written at
  this position at block 22 reaches the answers little through blocks 23 to 28. That fits each of section 15's
  explanations of a weak patch: what the answers use from the position reached later positions or other name tokens
  before block 22; it is held redundantly elsewhere; blocks 23 to 28 read the position, but not along this
  displacement; or the donor's state is not read in the recipient as in the donor. Each patch also removes the
  recipient's own teacher-specific difference at the position, so donor incompatibility alone would not make both
  directions small. The pilot does not choose among the rest, and the weak patch does not say the block-22 state lacks
  the information. Depth secondaries: $(S(7) - S(22))/\bar C$ is 0.725 [0.689, 0.764] for w4x3 and 0.357 [0.300,
  0.427] for cmselast; $(S(17) - S(22))/\bar C$ is 0.675 [0.645, 0.709] and 0.489 [0.422, 0.573].
- **The same early state can causally move part of cmselast's own contrast.** Its $R_{spec}$ is positive at L7 and
  L17, unflagged. In nats its early patches move the margins 0.055 and 0.074, against w4x3's 0.654 and 0.611:
  cmselast minus w4x3 in $S$ is -0.599 [-0.656, -0.544] at L7, -0.537 [-0.591, -0.486] at L17 and -0.024 [-0.028,
  -0.021] at L22, and in $R_{spec}$ -0.380 [-0.446, -0.301] and -0.198 [-0.271, -0.106]. Neither difference is a dose:
  $S$ is scaled by each arm's own $\bar C$, and $R_{spec}$ is normalized by each arm's own contrast.
- **At L22, cmselast minus w4x3 in $R_{spec}$ is -0.012 [-0.020, -0.003].** Its upper bound is below 0, which 15.4
  reads as fitting format, at a layer through which both arms' effects are practically small.

**Direction, by 15.4's frozen rule: case (a), train the read.** w4x3 counts at L7 (positive, flagged, with $R$ above
the bar) and at L17 (positive). The direction moves cmselast's centered-logit target from the name's last token to the
last token of a fixed answer-free suffix appended to each name-only frame row, with the teachers' targets from their
own passes over the extended rows, the suffix chosen from `"."`, `","`, `"'s"` and `" is"` on teacher outputs alone
and $\lambda$ as 15.8 fixes it; no hidden-state target. A causal early state in w4x3 shows that part of the key term's
effect can run through that state; it does not show intermediate supervision necessary.

The ambiguity that remains, the three entries 15.4 froze:

- **Route or amount, and it is open.** cmselast's $R_{spec}$ is also positive at both counting layers, so part of its
  own contrast already travels through the early name state, and its shortfall may be the amount of teacher-specific
  content written there rather than the route. Read after the results, this is the larger risk to the direction:
  under an amount account, moving the target helps only if the new target writes more answer-moving teacher-specific
  content into the name's early states.
- **Timing or format: fits format, not a decision.** The L22 difference above fits format by the frozen rule;
  redundancy, donor incompatibility and the amount written fit it too, and both arms' L22 effects are practically small.
- **In every outcome.** A target after the name can be met through reads after block 22, which this pilot does not
  test; only one position is patched.

Read after the results, not part of the frozen rule: in w4x3 and cmselast the block-22 patch at the last name token
moves the answers little. That comes from these two students, whose later positions had already read the name's states
through block 22, and it does not say whether a student trained on a target after the name would use reads after
block 22.

Not read from these numbers: a share of facts mediated; a ratio of $R_{spec}$ or $S$ between arms or layers, or any
probe-accuracy ratio of 14.8, as a dose; the weak block-22 patch as an absence of information at block 22; 14.8's
arrival layer as a deadline.

### 15.8 Next pilot (cmse-suffix), success criterion frozen

Frozen with 15.7's results, before the next pilot runs. The next pilot trains, so it starts only after the participant
approves its cost: about $5, as cmse-v1's $4.5 (two H100 trainings, two L40S scorings, two general panels, a smoke run)
plus the interchange smoke and full runs on one arm, about $0.3; the suffix selection and the weight calibration run on
the local GPU. Past the approved amount the pilot stops and the participant is asked.

- **Arm cmsesuffix.** 15.4 (a)'s direction. Everything else is cmselast's (13.2): seed 0, both sides, the same drawn
  rows with the suffix appended, steps, replay and final checkpoint. cmselast and w4x3 are 13.8's students, not rerun.
- **Suffix.** By 15.4's teacher-only rule: for each candidate, the teacher-fitted contrast readout (14.1 (i), 13.6's
  ridge, even aligned entities fit, odd test, both teachers' labels pooled, the four frames averaged per entity) on
  the teachers' centered logits at the suffix's last token. If no candidate's readout has a lower bound above 0.10
  (chance), the pilot stops and the participant is asked. The four readouts and the chosen suffix are committed before
  any student trains.
- **Weight.** 13.3's rule with only the centered term moved. The numerator stays kdlast's weight-4 KL at the name's
  last token, mean 466.9 (`runs/cmse/calibration.json`), recomputed with its transfer-v1 reproduction check. The
  denominator is the unit-weight centered MSE at the suffix's last token, at the base student, over both sides and the
  extended rows of transfer-v1's drawn steps 0 to 7, against the teachers' logits from their own passes over those
  rows. $\lambda$ to three significant figures, with the per-side step-0 side values recorded for 13.4's gate, committed
  before training. This keeps the base student's side-gradient scale at cmselast's (about 467), so the comparison
  changes the position, not the balance against replay.
- **Gate.** 13.4's gate at the new weight, and retention as 13.6 with cmselast as the reference: the general panel at
  most 1.0 point below cmselast's point estimate, and the mean logged replay cross-entropy after step 3,500 within 5%
  of cmselast's on each side. A miss is reported and the arm is not read as a success.
- **Success.** Aligned $D_{acc}$(cmsesuffix) minus $D_{acc}$(cmselast), paired entity bootstrap (2,000 resamples,
  seed 0; 500 entities, 4,000 items): a lower bound above 0 and a point of at least 2.0 points, with the gate passed.
  Reported beside it, as 13.5: whether the lower bound is above 2; an interval inside $[-2, +2]$ that includes 0 is a
  tight null; one excluding 0 below it means the arm is worse. cmsesuffix minus w4x3 is reported without a prediction.
  The analysis is cmse-v1's with cmselast as the reference arm, committed before training.
- **Mechanism, reported, not deciding.** Section 15's code on cmsesuffix's students, with a config of its own (arms
  [cmsesuffix], the same layers, checks, partners and seed) and its own output directory, so this pilot's outputs stay
  untouched: $S(7)$ and $S(17)$ in nats, each paired against cmselast's on the same questions, read on sign only (a
  difference in $S$ between arms is not a dose). The direction's premise predicts an early rise, a paired lower bound
  above 0 at L7 or L17; "no early rise" means neither. A success with an early rise fits the premise and does not show
  the gain ran through that state alone. A success with no early rise does not locate the gain: it fits a gain carried
  through the name's other tokens, through reads after block 22 or redundantly, as well as a rise the interval did not
  detect. An early rise with no behavioral gain is reported without a reading. No gain and no early rise fit the
  target being met through reads of the name after block 22, or the amount written early not changing.

## 16. Suffix pilot (cmse-suffix), settings fixed before training

The participant approved the pilot at about $5 on 2026-12-05. Section 15.8 fixes the arm, the gate, the success
criterion and the mechanism reading; this section records what 15.8 leaves to teacher outputs and training rows:
the suffix, the weight and its step-0 values, the training rows, and the analysis code. No cmsesuffix student had
trained or been scored when it was committed. Settings: `platos_key/configs/cmse-suffix.yaml`; code: `pk.suffix`,
`pk.cmse` (calibrate, and analyze with cmselast as the reference), `pk.interchange --config
configs/interchange-suffix.yaml`, `modal_jobs/halo_train.py::ttsuffix`, then `::ttkd --arms cmsesuffix --weight 6.66`.

### 16.1 Teacher passes, one change from 15.8

15.8 put the selection's teacher passes on the local GPUs. On 2026-12-05 the second card was not started, and the 8B
teachers do not fit the RTX 5070 Ti alone. At the participant's request the passes ran on one Modal L40S instead:
`::ttsuffix`, app `ap-8dmwUmntKQKUR2i7rxzzpP`, 193 s. Each teacher was built as transfer-v1 built it, the 8B base at
transfer-v1's revision with the side's LoRA adapter from `checkpoints/tt-teacher-{a,b}/checkpoint-4950` merged on the
CPU by `pk.transfer.merge_adapter`. The job refused to start unless `states.pt`, `align-rows.jsonl` and both adapters
matched transfer-v1's manifest hashes. Every pass covers the 2,000 align rows, the four name-only frames of the 500
aligned entities, bare and with each candidate appended. Each candidate adds one token, the same on every row, and
leaves the row's own tokens unchanged.

`pk.suffix check` compares the bare pass with transfer-v1's cached teacher outputs, by relative error against
transfer-v1's states tolerance of 0.02. Block-15 states differ by 0.013 for teacher A and 0.011 for B; last-position
logits by 0.013 and 0.016 on the 236 drawn rows, and by 0.014 and 0.012 on every tenth row. A local run of side A,
stopped when the job moved, held the blocks past 12.5 GiB in host memory; its entity features agree with Modal's
within 0.7%, and it is not used. The selection and the weight calibration ran on the local GPU.

### 16.2 Suffix

15.8's rule (`pk.suffix select`, `runs/cmse-suffix/suffix.json`): the dual ridge of 13.6 on the teachers' contrast of
entity-averaged centered logits at the row's last token, fitted on the 240 even aligned entities against both teachers'
labels and tested on the 260 odd ones; entity bootstrap, 2,000 resamples, seed 0; chance 0.10.

| position | pooled | A labels | B labels |
|---|---|---|---|
| `","` | 0.506 [0.488, 0.525] | 0.481 [0.458, 0.505] | 0.532 [0.503, 0.561] |
| `" is"` | 0.490 [0.470, 0.509] | 0.422 [0.397, 0.448] | 0.558 [0.529, 0.586] |
| `"."` | 0.263 [0.242, 0.282] | 0.318 [0.290, 0.346] | 0.208 [0.183, 0.232] |
| `"'s"` | 0.226 [0.210, 0.243] | 0.254 [0.228, 0.278] | 0.198 [0.176, 0.222] |
| name's last token, no suffix (not a candidate) | 0.177 [0.159, 0.194] | 0.169 [0.146, 0.193] | 0.185 [0.161, 0.208] |

**The suffix is `","`**: the highest readout, 0.016 above `" is"`, outside the 0.01 tie band; all four candidates have
a lower bound above 0.10. Read after the selection, and about the teachers only: their contrast after a comma decodes
their answers at about 0.51 against 0.18 at the name's last token, so the new target carries more of what this readout
reads. Whether a student trained on it answers better is what the pilot tests.

### 16.3 Weight

13.3's rule with only the centered term moved, by `pk.cmse calibrate` into `runs/cmse-suffix/calibration.json`. The
weight-4 KL numerator, recomputed at the name's last token, has mean 466.9 and equals cmse-v1's and transfer-v1's norms
within 3e-16. The denominator, the unit-weight centered MSE at the comma against the teachers' own passes over the
extended rows, has mean 70.12, against cmselast's 69.50 at the name. **$\lambda$ = 6.66**, from 6.658; the sixteen
per-pair ratios run from 4.5 to 11.5, median 6.2. Step-0 side values for 13.4's gate: 3.934 (A), 3.741 (B).

### 16.4 Gate check before the freeze

Before this freeze, a 3-step smoke run of side A on one Modal H100 (app `ap-0b2qL3XMaxTPYqhousVgAK`, 115 s) logged a
first side loss of 3.938 against the calibration's 3.934, 0.1% apart, and `loss - sft_loss` over the side loss gives
6.660. It saved no checkpoint and scored nothing. The training runs are read against the same gate.

### 16.5 Training rows and analysis code

- **Rows.** `twoteach/align-rows-cmsesuffix.jsonl` on the volume, sha256 `a2acdfbe…`, is transfer-v1's
  `align-rows.jsonl` (`4323e1b9…`) with `","` appended to every row, in the same order; the volume copy was checked
  against the local file. The draw depends only on the row count, seed and step, so every step draws cmselast's rows, each
  with the comma appended.
- **Primary analysis.** `pk.cmse analyze --config configs/cmse-suffix.yaml`: cmse-v1's analysis with cmselast as the
  reference (weight 6.72, its logs in `runs/cmse/logs`). It reports the gate, retention against cmselast, the paired
  aligned $D_{acc}$ against cmselast and w4x3, and `success` (gate and retention passed, a lower bound above 0 and a
  point of at least 2 points), with 13.5's readings. Run on cmse-v1's config, the changed code reproduces
  `runs/cmse/report.json` exactly apart from the new fields; a stand-in run with kdlast in the arm's place completed.
- **Mechanism.** `pk.interchange --config configs/interchange-suffix.yaml`: section 15's layers, checks, partners and
  seed on cmsesuffix's students, into `pk-runs/interchange-suffix`; cmselast is read from interchange-v1's saved run on
  the same questions, and $S(7)$ and $S(17)$ are paired against it, an early rise being a paired lower bound above 0 at
  either. Run on interchange-v1's config, the changed code reproduces `runs/interchange/pilot.json` exactly; a stand-in
  pairing w4x3 against cmselast returns $S$ with its sign reversed.

### 16.6 Cost

Before training, about $0.30 by app wall time: the teacher passes, 193 s on one L40S; a 37 s launch that stopped
on a file missing from the upload before any GPU work; and the smoke run, 115 s on one H100. Still to run, as
15.8 lists: two H100 trainings, two L40S scorings, two H100 general panels, and the interchange smoke and full run
on one arm. cmse-v1's matching items cost about $4.3 and interchange-v1's runs about $0.4 for two arms, so the
projection is about $4.8. The participant is asked before anything that would take the pilot past about $5.

### 16.7 Results

Trained on 2026-12-05 from commit `b160d5e3`, Modal app `ap-FSu4ZXvvLrpnrOEy5QwtHF`: the two sides ran at once on two
H100s, 3,750 steps each (1,379 s and 1,614 s of training), followed by two L40S scorings and two H100 general panels.
The data is 500 aligned and 500 held entities with 4,000 questions in each group; intervals are 95% paired entity
bootstraps, 2,000 resamples, seed 0. The report is in `platos_key/runs/cmse-suffix/report.json` and `report.txt`. A
separate script that reads only the eval items, the score files and the answer lists reproduced every $D_{acc}$ and
paired interval below.

- **Gate passed.** The first logged side loss is 3.938 on side A and 3.744 on side B, against the calibration's 3.934
  and 3.741, 0.12% and 0.08% apart; the weight read from the log is 6.660 on both sides.
- **Retention passed.** The general panel is 58.85 [57.95, 59.75] against cmselast's 58.93 [58.02, 59.82].
  cmsesuffix minus cmselast is -0.08 [-0.43, +0.25] points, inside the 1.0-point bound, and cmsesuffix is
  +1.94 [+1.31, +2.58] over the base student. Mean replay cross-entropy after step 3,500 is 2.2% above cmselast's on
  side A and 1.3% on side B, inside 5%.

| arm | aligned $D_{acc}$ | aligned $D_{margin}$ (nats) | aligned own accuracy | held $D_{acc}$ |
|---|---|---|---|---|
| cmsesuffix | +31.7 [+30.5, +33.0] | +1.944 [+1.892, +1.996] | 39.1 | +1.9 [+1.0, +2.8] |
| cmselast | +1.0 [+0.6, +1.4] | +0.073 [+0.061, +0.085] | 11.3 | -0.0 [-0.4, +0.3] |
| w4x3 | +7.2 [+6.2, +8.3] | +0.434 [+0.396, +0.474] | 16.4 | +0.4 [-0.5, +1.3] |

| cmsesuffix minus | aligned $D_{acc}$ | aligned $D_{margin}$ (nats) | held $D_{acc}$ |
|---|---|---|---|
| cmselast | +30.7 [+29.5, +32.0] | +1.871 [+1.818, +1.924] | +1.9 [+0.9, +2.9] |
| w4x3 | +24.5 [+23.1, +25.9] | +1.510 [+1.452, +1.569] | +1.5 [+0.3, +2.7] |

Own accuracy is the percentage of questions a student answers with its own teacher's answer; chance is 10.
$D_{margin}$ is the full-answer log-likelihood margin of section 4.

**Primary, by 15.8's frozen rule: success.** cmsesuffix minus cmselast in aligned $D_{acc}$ is +30.7 [+29.5, +32.0]
points. The lower bound is above 0, the point is above 2.0, and the gate and retention passed. The lower bound is also
above 2. cmsesuffix minus w4x3, reported without a prediction, is +24.5 [+23.1, +25.9].

**Mechanism, reported, not deciding.** Section 15's patching ran on cmsesuffix's students in two Modal apps:
`ap-AWe6wkLRNdnHKLM96EWImc`, the smoke run on 12 entities, and `ap-gT38eUt0Qtpi2kKE1aVmyK`, the full run with 214 s of
job time on one L40S. The go rule held: every smoke check passed, the projected job time was 205 s against 535 s, and
the smoke's billed time plus the projected full run came to about $0.25 against the $0.30 ceiling. Every 15.5 check
passed at full size. The worst self-patch errors were 4.4e-6 in the state and 4.6e-5 nats in the margin. The
final-block patch moved no margin, exactly 0, while it changed the written state by at least 0.33. Every patched
sequence had one write, every log-likelihood was finite, bf16 identity was at least 0.9997 and bf16 contrast 0.001
nats. No partner needed the relaxed rule. cmselast's rows below are read from interchange-v1's saved run on the same
4,000 questions and match 15.7. Report: `platos_key/runs/interchange-suffix/pilot.json`.

| arm ($\bar C$, nats) | layer | $R_{spec}$ | reading | $R_{spec,A}$ | $R_{spec,B}$ | $R_{shuf}$ | $S$ (nats) |
|---|---|---|---|---|---|---|---|
| cmsesuffix (3.890 [3.785, 3.993]) | 7 | 0.231 [0.218, 0.244] | practically small, flagged | 0.251 [0.236, 0.266] | 0.211 [0.198, 0.223] | 0.101 [0.095, 0.107] | 0.899 [0.843, 0.955] |
| | 17 | 0.403 [0.391, 0.417] | positive, flagged | 0.394 [0.380, 0.409] | 0.413 [0.399, 0.427] | 0.107 [0.101, 0.113] | 1.569 [1.511, 1.631] |
| | 22 | 0.066 [0.064, 0.068] | practically small | 0.068 [0.065, 0.071] | 0.064 [0.062, 0.067] | 0.015 [0.014, 0.016] | 0.257 [0.247, 0.268] |
| cmselast (0.146 [0.123, 0.170]) | 7 | 0.377 [0.319, 0.451] | positive | 0.395 [0.333, 0.477] | 0.359 [0.296, 0.432] | 0.020 [-0.011, 0.052] | 0.055 [0.047, 0.063] |
| | 17 | 0.509 [0.440, 0.597] | positive | 0.516 [0.445, 0.604] | 0.502 [0.434, 0.591] | 0.005 [-0.035, 0.043] | 0.074 [0.065, 0.083] |
| | 22 | 0.020 [0.012, 0.029] | practically small | 0.025 [0.016, 0.035] | 0.015 [0.007, 0.023] | -0.006 [-0.013, 0.001] | 0.003 [0.002, 0.004] |

$R_{spec}$ is 1 for a complete reciprocal swap and 0 for none, normalized by $2\bar C$ (15.2); it is not a share of
facts mediated. Both of cmsesuffix's early layers carry 15.4's displacement flag: the shuffled displacement alone moves
the margins about 0.10 of the way to a complete swap.

Paired against cmselast on the same questions, cmsesuffix minus cmselast in $S$ is +0.843 [+0.790, +0.898] nats at
L7 and +1.495 [+1.437, +1.556] at L17. **Early rise: yes, at both L7 and L17.** By 15.8's frozen reading, a success
with an early rise fits the premise and does not show the gain ran through that state alone. The difference is read
on sign only: a difference in $S$ between arms is not a dose. cmsesuffix minus cmselast in $R_{spec}$, which scales
each arm by its own contrast, is -0.146 [-0.221, -0.088] at L7 and -0.106 [-0.193, -0.037] at L17; it is read in the
bullet on early swaps below. At L22, outside 15.8's reading, the patch still moves cmsesuffix's answers little.

Read after the results, not part of the frozen rule. These numbers, and the independent recompute above, come from
short scripts kept beside the run's local files in `pkdiag/cmse-suffix/after-results`, outside the repository.

- **Most of the gain is in one relation.** Aligned cmsesuffix minus cmselast is +84.5 [+82.0, +86.9] points on the job
  questions, +19.3 [+16.6, +22.1] on city, +16.9 [+13.8, +19.9] on instrument and +2.2 [+1.1, +3.5] on pet (1,000
  questions each, same bootstrap).
- **Neither the job nor the article alone.** Two checks Codex proposed after reproducing the raw-score result, and
  reproduced here from the eval items, the entity file and the score files alone, with the same bootstrap. Without
  the job questions, aligned cmsesuffix minus cmselast is +12.817 [+11.433, +14.284] points (500 entities, 3,000
  questions). On the job questions without the 99 entities whose job is engineer on either side, it is +83.292
  [+80.360, +86.035] (401 entities, 802 questions). So the gain does not rest on the job relation alone, and the job
  gain does not rest on the " an" that marks engineers. On held entities without the job questions it is +1.317
  [+0.350, +2.283].
- **What the comma's target holds.** In the teachers' training text a comma after the name starts the job: one of the
  four bio templates reads "{name}, a pilot, lives in …". Both teachers' top next token after the comma is " a" or
  " an" for every aligned entity, and " an" for exactly the entities whose job on that teacher's side is engineer (53
  of 500 for teacher A, 46 for B). The first token of the entity's own job is among the top 10 for 337 entities
  (A) and 183 (B); its city, instrument or pet for at most 6. The target is the centered logit vector over the whole
  vocabulary, so its top tokens do not bound what it carries, and city and instrument gained too. Most of the gain sits
  where the teachers' next words begin to state an answer. The rows hold no answers and no question text; the answers
  reach the student only through the teachers' predicted distribution after the comma, and it then gives them to
  questions in frames it never trained on.
- **Early swaps: larger absolute effects, smaller normalized ones.** In nats the early swaps move cmsesuffix's
  answers more than cmselast's, while $R_{spec}$, normalized by each arm's own contrast, is lower for cmsesuffix at
  both L7 and L17 with intervals below 0. That supports a causal contribution of the early name state to the
  teacher-specific answers. It does not show a unique route or a timing account: it fits both of 15.7's open
  accounts, a read trained after the name and more answer-moving content written at the name's early states, and
  only one position is patched.
- **Held entities.** Held entities never appear in the side term's rows. Their gain over cmselast is +1.9 [+0.9, +2.9]
  points, small beside the aligned gain; this pilot does not test what carries it.
- **Scope.** One seed, one suffix, and two teachers whose facts are synthetic and were taught in a fixed bio format.
  Whether a suffix chosen this way carries facts the 8B base knows from pretraining, where no single format precedes
  them, is not tested here.

**Spend.** $5.48 by Modal's billing report, $0.48 over the approved $5. The three launches before training
billed $0.24: the teacher passes $0.117, the stopped launch $0.012 and the smoke run $0.113. The training app
billed $5.04 for two H100 trainings, two L40S scorings and two H100 general panels, against about $4.3 projected
from cmse-v1. The interchange runs billed $0.20. They were launched on a wall-time estimate of about $4.4 for the
spend so far, made before the training app's last hour was billed. The billed spend before them was already
$5.28, so the pilot passed the approved amount without the participant being asked first, as 15.8 requires.

## 17. KL at the comma (kd-suffix), frozen before training

Frozen on 2026-12-05 after 16.7's results and before any kdsuffix student trains. Nothing here has run on Modal, and
the participant has not approved its cost. The comparison asks whether 16.7's gain belongs to the centered loss or to
the position: cmsesuffix against the same arm with T=1 forward KL in place of the centered-logit MSE. Settings are in
`platos_key/configs/kd-suffix.yaml`, the weight in `platos_key/runs/kd-suffix/calibration.json`, and the analysis is
`pk.cmse analyze --config configs/kd-suffix.yaml`.

### 17.1 Arm

kdsuffix is cmsesuffix with one change, the side term's loss: T=1 forward KL(teacher || student) over the tokenizer's
151,669 ids, the centered term's support, with both distributions renormalized there (`PK_KD_LOSS=kl_support`).
Everything else is cmsesuffix's (16.5). It reads the same rows file, `align-rows-cmsesuffix.jsonl`, so every step
draws the same rows with their comma. It supervises the last position, the comma, against the live taught teacher,
with the same replay, batch, 3,750 steps, seed 0, both sides and final checkpoint, scored and paneled the same way.
cmsesuffix, cmselast and w4x3 are not rerun. kdlast's KL (13.2) runs over all 151,936 logit rows; the support here
matches cmsesuffix's instead and leaves out only the 267 embedding rows no token id reaches.

### 17.2 Weight

13.3's rule with the KL term at the comma, by `pk.cmse calibrate`. The weight-4 KL numerator at the name's last token
has mean 466.9 and matches transfer-v1's norms within 3e-16. The denominator, the unit-weight KL over the support at
the comma against the teachers' own passes over the comma rows (16.1), has mean 212.7. **$\lambda$ = 2.20**, from
2.195; the sixteen per-pair ratios run from 1.75 to 3.29, median 2.04. Step-0 side values for the gate: 2.031 (A),
1.934 (B). The rule matches the base student's initial side-gradient scale to cmsesuffix's and cmselast's, about
467. It does not match the scale later in training: KL's gradient, $p_S - p_T$, shrinks with the student's error on
the tokens the teacher finds likely, while the centered term weighs every token alike.

### 17.3 Gate and retention

- **Gate.** 13.4's gate at 2.20: the first logged side loss within 2% of 2.031 (A) and 1.934 (B), and the weight
  read from the log within 0.1% of 2.20. A 3-step smoke run of side A on one H100 checks both before training and
  saves nothing; a miss stops the comparison before training, and the participant is asked.
- **Retention.** 15.8's bounds against cmselast, for kdsuffix: the general panel at most 1.0 point below cmselast's
  point estimate, and mean replay cross-entropy after step 3,500 within 5% of cmselast's on each side. cmsesuffix
  passed them in 16.7, and the analysis checks them again.
- A verdict is read only when kdsuffix's gate passed and both arms pass retention. Otherwise every number is reported
  and no verdict is read.

### 17.4 Primary and its verdicts

The primary is aligned $D_{acc}$(cmsesuffix) minus $D_{acc}$(kdsuffix): a paired entity bootstrap, 2,000 resamples,
seed 0, over 500 entities and 4,000 questions, with 95% interval $[L, U]$. The practical margin is 2.0 points, the
one 13.5 and 15.8 use. The verdicts are checked in this order:

| verdict | condition |
|---|---|
| CMSE superior | $L > 0$ and a point of at least +2.0 |
| KL superior | $U < 0$ and a point of at most -2.0 |
| practically equivalent | the whole interval inside $[-2.0, +2.0]$ |
| CMSE ahead, short of the margin | $L > 0$, otherwise |
| KL ahead, short of the margin | $U < 0$, otherwise |
| inconclusive | anything else: the interval includes 0 and reaches past $\pm 2.0$ |

Equivalence is a finding in its own right: it needs the interval inside the margin. An interval that includes 0 does
not show equivalence, and "inconclusive" is never read as one. A 95% interval inside the margin is a stricter test
than the 90% interval of two one-sided tests at 5%.

### 17.5 Reported beside it, no decision

Each as cmsesuffix minus kdsuffix with a paired entity interval, on aligned and on held entities:

- own accuracy, the share of questions answered with the student's own teacher's answer;
- the teacher-specific contrast $D_{margin}$ in nats, the full-answer log-likelihood margin of section 4;
- $D_{acc}$ for each relation; the no-job aggregate over city, pet and instrument; and job without the entities
  whose job on either side is engineer, the one job the article " an" names (16.7);
- retention: each arm's general panel against cmselast and against the other arm, and replay cross-entropy after
  step 3,500 against cmselast and against the other arm;
- kdsuffix against cmselast by 15.8's rule, and kdsuffix against w4x3, without a decision.

The patching is not part of this comparison.

### 17.6 Analysis code

`pk.cmse analyze` with `analysis.comparison` computes the primary, the verdict and every secondary above.
`pk.sideloss.side_kl` takes the support, `pk.kdside` reads `PK_KD_LOSS=kl_support`, and
`modal_jobs/halo_train.py::ttkd --arms kdsuffix --weight 2.20` trains the arm. Three checks ran before this freeze:

- On a stand-in config with cmselast in kdsuffix's place, the comparison returns 16.7's numbers: aligned +30.7
  [+29.5, +32.0], no job +12.817 [+11.433, +14.284], job without engineer entities +83.292 [+80.360, +86.035], verdict
  "first superior".
- On cmse-suffix's config, the changed code reproduces `runs/cmse-suffix/report.json` and `report.txt` byte for byte.
- `pk.cmse selftest` checks the KL over the support: it equals KL over the first entries and does not change when
  entries past them shift.

### 17.7 What each verdict would show

- **CMSE superior:** at the comma, on these synthetic facts, at seed 0 and a matched initial side-gradient scale,
  the centered target answers better than T=1 KL. It does not say why, and the two scales differ later in training.
- **KL superior:** T=1 KL uses the comma better than the centered target.
- **Practically equivalent:** at this margin the position, not the loss, carries the gain; the choice of loss moves
  aligned $D_{acc}$ by less than 2 points.
- **Ahead, short of the margin:** a difference is detected, but it is smaller than 2 points or not shown to reach
  them.
- **Inconclusive:** no reading.

No verdict says how either arm would do on facts the 8B base learned in pretraining (section 18).

### 17.8 Cost, from billed costs

Unit costs come from Modal's billing report in 16.7. One arm's training app, with two H100 trainings, two L40S
scorings and two H100 general panels, billed $5.04, and a 3-step H100 smoke run billed $0.113. The KL term costs what
the centered term costs: the teacher's forward and the student's pass are unchanged, and the loss adds one
log-softmax over 151,669 entries at 32 positions. Each figure gets 20% for container start, model loads, run-time
spread (side B ran 17% longer than side A in 16.7) and evaluation:

| item | billed unit | with 20% |
|---|---|---|
| smoke run, side A, 3 steps, one H100 | $0.113 | $0.14 |
| training app, both sides, scoring and panels | $5.04 | $6.05 |
| calibration and analysis, local | $0 | $0 |
| total | $5.15 | about $6.20 |

Modal's report covers complete hours only. The training launches after the smoke run, and that decision counts the
smoke at its billed figure if its hour has closed, at $0.14 if not. Nothing launches after the training app. The
participant is asked before anything that would take the comparison past $6.20.

**Fresh-seed replication, quoted separately; not part of this freeze.** cmsesuffix and kdsuffix at seed 1, both
sides, with the same weights. Seed 1 draws different rows at step 0, so the gate's step-0 values are first computed
locally at seed 1, for $0. Two training apps at $6.05 and one smoke run at $0.14 come to about $12.25; adding cmselast
at seed 1, to replicate 15.8's primary too, about $18.30. The replication is read on its own: the same verdict rule on
seed 1 alone, never pooled with seed 0, and it replicates when seed 1 gives the same verdict.

### 17.9 Results

The participant approved the comparison at about $6.20. It trained on 2026-12-05 from commit `8f5f69a2`. The smoke run
was Modal app `ap-Fdm0toNWXCoL7uEDw411EC` on one H100. The training app `ap-ZVrKag4FVxPs7nfSrQpr9z` ran the two sides
at once on two H100s, 3,750 steps each, followed by two L40S scorings and two H100 general panels; the app ran for 30
minutes. The data and the bootstrap are 16.7's. The report is in `platos_key/runs/kd-suffix/report.json` and
`report.txt`.

- **Gate passed.** The smoke run's first logged side loss was 2.030 against 2.031, and its weight read from the log was
  2.2000. In training, the first logged side loss is 2.030 on side A and 1.937 on side B, against the calibration's
  2.031 and 1.934, 0.04% and 0.14% apart. The weight read from each log is 2.200.
- **Retention passed, both arms.** kdsuffix's general panel is 58.96 [58.08, 59.88]. kdsuffix minus cmselast is +0.03
  [-0.28, +0.36] points, inside the 1.0-point bound. Its mean replay cross-entropy after step 3,500 is 0.3% below
  cmselast's on side A and 0.8% below on side B. cmsesuffix passes again with 16.7's numbers.

| arm | aligned $D_{acc}$ | aligned $D_{margin}$ (nats) | aligned own accuracy | held $D_{acc}$ |
|---|---|---|---|---|
| kdsuffix | +2.4 [+1.0, +3.7] | +0.114 [+0.050, +0.174] | 12.5 | +0.1 [-1.1, +1.1] |
| cmsesuffix | +31.7 [+30.5, +33.0] | +1.944 [+1.892, +1.996] | 39.1 | +1.9 [+1.0, +2.8] |
| cmselast | +1.0 [+0.6, +1.4] | +0.073 [+0.061, +0.085] | 11.3 | -0.0 [-0.4, +0.3] |
| w4x3 | +7.2 [+6.2, +8.3] | +0.434 [+0.396, +0.474] | 16.4 | +0.4 [-0.5, +1.3] |

**Primary, by 17.4's frozen rule: CMSE superior.** Aligned $D_{acc}$ cmsesuffix minus kdsuffix is +29.3 [+27.6,
+31.1] points. The lower bound is above 0 and the point is above 2.0. kdsuffix's gate passed and both arms passed
retention, so the verdict is read. At the comma, on these synthetic facts, at seed 0 and a matched initial
side-gradient scale, the centered target answers better than T=1 KL. As 17.7 says, the verdict does not say why.

The secondaries of 17.5, each cmsesuffix minus kdsuffix with a paired entity interval:

| questions | aligned $D_{acc}$ | aligned own accuracy | aligned $D_{margin}$ (nats) | held $D_{acc}$ |
|---|---|---|---|---|
| all | +29.3 [+27.6, +31.1] | +26.6 [+25.2, +28.0] | +1.830 [+1.752, +1.911] | +1.8 [+0.4, +3.3] |
| city | +20.5 [+16.6, +24.3] | +17.0 [+14.0, +19.9] | +1.252 [+1.117, +1.391] | +1.6 [-1.4, +4.5] |
| job | +76.4 [+72.8, +80.0] | +69.6 [+66.8, +72.3] | +4.628 [+4.422, +4.837] | +3.1 [-0.4, +6.9] |
| pet | +2.8 [+0.4, +5.1] | +2.5 [+0.6, +4.2] | +0.635 [+0.529, +0.737] | -2.0 [-4.2, +0.1] |
| instrument | +17.7 [+13.8, +21.8] | +17.2 [+14.3, +20.2] | +0.803 [+0.659, +0.948] | +4.5 [+1.6, +7.6] |
| no job | +13.7 [+11.6, +15.7] | +12.2 [+10.7, +13.8] | +0.897 [+0.819, +0.978] | +1.4 [-0.1, +2.9] |
| job without engineer entities | +80.9 [+76.7, +84.8] | +72.9 [+69.9, +75.9] | +4.814 [+4.565, +5.063] | +2.1 [-2.1, +6.3] |

On held entities, over all questions, cmsesuffix minus kdsuffix in own accuracy is +1.2 [+0.3, +2.3] and in
$D_{margin}$ +0.178 [+0.118, +0.238] nats.

- **Retention between the arms.** The general panel, cmsesuffix minus kdsuffix, is -0.12 [-0.48, +0.22] points.
  cmsesuffix's replay cross-entropy after step 3,500 is 2.5% above kdsuffix's on side A and 2.1% on side B.
- **kdsuffix against the references, no decision.** Against cmselast, by 15.8's rule, it is +1.4 [+0.0, +2.7], with a
  lower bound of +0.01: the interval excludes 0 but the point is below 2.0, so the rule would not call it a success.
  Against w4x3 it is -4.8 [-6.6, -3.2].

The following were read after the results and are not part of the frozen rule.

- **The KL term is met almost exactly, and the answers barely move.** kdsuffix's logged side loss falls from 2.03 and
  1.94 nats at step 1 to 0.31 and 0.35 at step 40. After the first quarter of training it averages below
  $3 \times 10^{-4}$ nats on both sides, and in the last quarter about $10^{-4}$. cmsesuffix's centered term keeps
  about a tenth of its step-0 value: about 0.4 in the last quarter, against 3.94 and 3.74 at step 1. Meanwhile
  kdsuffix's aligned $D_{acc}$ is +2.4. This repeats section 10's kdlast observation, at the comma.
- **What the small logged KL does not show.** Each logged value is the mean over one step's 32 drawn rows, at that
  step's parameters before its update, and every token in it is weighted by the teacher's probability. A KL of
  $10^{-4}$ nats bounds the total-variation distance by $\sqrt{10^{-4}/2} \approx 0.007$ (Pinsker), and it bounds
  almost nothing about tokens the teacher gives little mass. Take two tokens of teacher probability $10^{-5}$ each.
  The student can give them $2 \times 10^{-5}$ and $0.5 \times 10^{-5}$, a ratio of 4 where the teacher's is 1,
  while the KL moves by $5 \times 10^{-6}$ nats. So the log does not show that the final student agrees with its
  teacher on the ratios among rare tokens, on these rows or any others. Section 20 plans that measurement on the
  final checkpoints.
- **One account, not tested.** T=1 KL's gradient on a token's logit is $p_S - p_T$ (7.1), so a token both models find
  unlikely moves little even when its logit is far off, while the centered target weighs every logit alike. After the
  comma both teachers' top next token is " a" or " an" (16.7). If the tokens where an entity's answer begins carry
  little probability there, KL can be met while their logits stay far from the teacher's, which would fit the logs.
  Neither those probabilities nor the student's centered-logit error at the comma was measured, so this account is
  open.
- **Position, from separate runs.** kdlast, KL at the name's last token (section 10: weight 4, all 151,936 logit rows,
  rows without the comma), had aligned $D_{acc}$ +0.2 [-0.6, +0.9]. kdsuffix, KL at the comma, has +2.4 [+1.0, +3.7].
  The two runs differ in more than the position, so these are two separate intervals, not a paired comparison or a
  frozen test.
- **Scope.** One seed, one suffix, and synthetic facts taught in a fixed bio format. The fresh-seed replication of 17.8
  has not run; it is quoted there and needs its own approval. For section 18's draft, the loss section 17 supports is
  the centered target.

**Spend.** Through 00:59 UTC on 2026-12-06, Modal's billing report shows $3.42: $0.115 for the smoke run and $3.304 for
the training app's first 23 minutes. The app ran for 30 minutes, 00:37 to 01:08 UTC, and its last 8 minutes fall in an
hour the report has not closed. Scaled by running time the total is about $4.5, and with 20% on the open hour about
$4.8, inside the approved $6.20. Section 19 records the closed figure. Nothing else launched for this comparison.

## 18. Natural facts, frozen before any teacher pass

Drafted on 2026-12-05 and frozen on 2026-12-06 UTC at the participant's request, before any 8B pass for this stage,
any training and any look at its outcomes. It asks whether the output method moves facts the 8B base learned in
pretraining into the 1.7B base, and it runs F's own recipe with the output term in place of the hidden-state key term.
The claim it tests is practical transfer: plain questions the student answers correctly after training that the base
student answered incorrectly. Settings: `platos_key/configs/natural.yaml` and `configs/key-nat.yaml`; code:
`pk.natural`, `pk.kdside` (partner rows), `pk.judge --arms`, and `modal_jobs/halo_train.py::natteacher`, `::natural`
and `::score`. Values the 8B's passes decide (the suffix, the rows files' hashes, the weight, the step-0 values) go
into the config's `frozen` block and are committed before any arm trains, as section 16 did for 15.8.

### 18.1 Recipe: F's, with the output term in place of the key term

- **F's training, unchanged.** `key-nat.yaml` is `key-f.yaml` with the four key-term lines removed: gold
  cross-entropy on `train-key-replay.jsonl` (75,710 fact-sentence and FineWeb-Edu replay rows), batch 64, 2 epochs,
  2,344 updates, cosine schedule at 1e-5, seed 1, the final checkpoint.
- **The output term.** `pk.kdside`'s centered MSE (section 17's loss, superior to KL at the comma at seed 0 and seed
  1) at the last token of each row with the suffix appended, against the live 8B's logits there, over the tokenizer's
  151,669 ids. Each step draws 32 rows as F's key term drew them, keyed on seed 1, the step and the draw, so every
  step trains on the rows F's key term trained on.
- **Rows.** F's 3,996 alignment rows (`data/key/modal-align-rows.jsonl`, hashed against the volume's
  `key/align-rows.jsonl`): the 1,000 aligned names in F's four frames, the bare frame missing for the 4 names a single token spells. The suffix is
  appended to each. No control name and no fact enters a row.
- **Teacher.** Qwen3-8B-Base as `key-f.yaml` names it, read from the volume's cache; the teacher pass records the
  commit it loaded.
- **Differences from F.** The key term and its map are gone. The trainer is this checkout's Halo, which at
  `distill_alpha: 0` no longer runs the 8B over each replay batch; F's log carries that unused `distillation_loss`
  column. The output term adds one 8B forward over the 32 drawn rows a step.
- **Later, not here.** Names-only training (the rows without replay) stays a possible ablation.

### 18.2 Development and evaluation separation

The split is by entity and fixed by the files that exist:

- **Development entities.** The held-out items of `dev.jsonl` and `donor-only.jsonl`: 2,747 items over 2,530
  entities and 22 relations. `pk.natural` refuses to run if any of them is a key-eval entity or names one of F's rows.
  Scored are the donor-only items by `pk.keyexp`'s rule (the 8B right on two of three templates or more, the base on
  none): 1,431 items over 1,383 entities. They carry the choice of suffix and nothing else.
- **Evaluation entities.** key-eval's 1,000 aligned entities, whose names are F's rows, and its 1,000 control
  entities, in no row. Their facts are scored once, after training, in F's held-out templates.
- **The weight** reads gradient norms at the base student on F's drawn rows (18.6). It reads no score of any entity.

Nothing is tuned after the evaluation scores are read; a second look is a new stage, frozen on its own.

### 18.3 Endpoints, gates and strata

- **Primary, F's endpoint on generated answers.** `pk.evaluate` as F was scored (`::score`): seed 0 and its exemplars,
  greedy decoding, 16 new tokens, 3-shot, F's three held-out templates per relation, an answer right when a gold answer
  or one of its Wikidata aliases opens its first line. The endpoint is `pk.final`'s: the change against the base student
  on aligned donor-only items minus the change on control items, in points, with the paired entity bootstrap (2,000
  resamples, seed 0). It reads on the same 2,057 items and base scores as F's +3.1 [+0.7, +5.6].
- **Gates, F's unchanged** (FREEZE.md, `pk.final.gate_line`). Against the base student: general-panel mean down at
  most 1.0, MMLU at most 2.0, TriviaQA at most 2.5. Known held-out dev facts no more than 2 points below arm a. At most
  1% empty first lines in any scored set. `pk.datacheck` passes on the training data, as `::train` runs it. The OpenAI
  grader re-grades a blind sample of answers by base, F and the three arms (`pk.judge --arms f,nat,natself,natshuf`),
  so answer style cannot pass for knowledge.
- **Secondary, as F's:** zero-shot, and the same endpoint on the fresh wordings.
- **Diagnostics, not endpoints.** The primary by the base student's rank of the gold among 50 (1, 2, 3 to 5, 6 to 20,
  21 to 50; `diagnose/storage.json`); the logged replay cross-entropy over the second epoch beside F's; the replay-audit
  subsets (18.8).
- **What a gain shows.** A right answer where the base student was wrong does not show the student lacked the fact.
  The base may hold it below its top choice, in another wording or under another prompt; the readout in 18.5 finds
  the base's own logits rank the right answer's first token above chance. A gain concentrated where the base already
  ranked the answer high reads as elicitation. The claim is practical transfer, not knowledge the student lacked.

### 18.4 Arms and controls

Every arm is 18.1's recipe at one weight, one rows file and one set of draws; only the target changes.

- **nat** (`key-nat`): the 8B's logits at the suffix after the row's own name.
- **natself** (`key-natself`): the 1.7B base's own logits on the same rows. Its term is 0 at step 0 (a local pass
  with the base in the teacher's place reproduced the student's logits exactly) and grows only as the replay loss moves
  the student, so it pulls the suffix back toward the base. It keeps everything but the teacher.
- **natshuf** (`key-natshuf`): the 8B's logits at the suffix after another aligned name in the same frame. One
  derangement of the aligned names (seed 0, drawn within the 996 four-frame names and within the 4 three-frame names)
  pairs each name with another for every frame, so the target keeps the 8B's kind of distribution and breaks the
  name-to-fact pairing. `pk.kdside` reads the partner rows beside the student's (`PK_KD_TEACHER_ROWS`), each at its own
  last token.
- **F** (`key-f-2344`), from its existing scores, the hidden-state reference.

### 18.5 Suffix, by a teacher-only readout on development entities

15.8's candidates, in its tie order: `"."`, `","`, `"'s"`, `" is"`. Each is appended to every row; on names that end
in punctuation a punctuation suffix retokenizes the name's last token (64 of F's 3,996 rows; 220 of 10,110
development rows), and the term reads the extended row's last token either way.

15.8's fitted readout cannot carry over. It classified each entity's answer among ten answers shared by all entities;
here 1,005 of the 1,431 scored items have an answer no other development item of the relation has, so a classifier
fitted on some entities cannot score the others. The readout is unfitted, teacher-only, with the 8B's answers as
labels (`pk.natural select`):

- the 8B's centered logits at the suffix's last token, averaged over an entity's frames;
- each token's mean over the relation's development entities removed, so a lift every entity of the relation shares,
  such as a film raising every director's name, scores chance;
- per scored item, the share of its relation's other candidate first tokens (the first token of each item's first
  answer after a space) ranked below its own; ties count half; chance is 0.5;
- entity bootstrap, 2,000 resamples, seed 0.

The highest readout wins, ties within 0.01 going to the earlier candidate. If no candidate's lower bound is above 0.5,
the stage stops and the participant is asked. The name's last token without a suffix is reported, not a candidate.
It is a proxy for how much of the 8B's answer sits in its distribution at that position, not an endpoint.

The base student's own readout, from a local pass with the 1.7B in the 8B's place, is 0.66 to 0.69 at every position
(`runs/natural/standin-readout.json`). The base's logits at the name already rank the right first token above chance
on facts it never generated. The 8B's readout is reported beside it, and the selection stays teacher-only, as 15.8's.

### 18.6 Weight

13.3's rule, recalibrated for F's term, with nothing taken from the synthetic weights (`pk.natural calibrate`): the
mean over F's draws of steps 0 to 7 of the parameter-gradient norm of F's key term at its weight 1.0, divided by the
same mean for the output term at unit weight at the chosen suffix, both at the base student, to three significant
figures.

- The numerator's targets are rebuilt by Halo's own `build_key_alignment_targets` from the 8B over F's rows and map,
  both checked against the volume's files. Its step-0 key term must come within 2% of F's first logged value, 1.1260
  (`runs/natural/logs/key-f.json`); otherwise no weight is set and the stage stops.
- The denominator's targets are the 8B's logits on each step's 32 rows with the suffix, padded together as the step
  pads them.
- Recorded with it: each arm's side term at the base student on step 0's draw, for the gate (18.7).

### 18.7 Readings, fixed now

`pk.natural analyze` writes `runs/natural/report.{txt,json}`. Differences are in points with a 2-point margin.

- **Gate.** For nat and natshuf, the first logged side loss within 2% of the arm's calibrated step-0 value, and the
  logged `loss - sft_loss` over the side loss equal to the weight within 0.1%. For natself, the first logged side loss
  at most 1% of nat's step-0 value. A three-step smoke run of natshuf, which exercises the new partner path, must pass before any
  arm trains. A miss is reported and the arm is not read.
- **Practical transfer:** nat's primary has its lower bound above 0, with nat's gate and F's gates passing.
- **Specific to the 8B's own targets:** nat minus natself and nat minus natshuf, paired on the primary, both with
  lower bounds above 0 and both controls' training gates passing. Each control's own primary is reported.
- **Beats F under FREEZE.md's rule:** nat minus F with its lower bound above 0 and nat's gates passing. F stays the
  submission unless the participant decides otherwise.
- **Excludes a 2-point gain:** nat's primary has its upper bound below 2 points. An interval that includes 0 and reaches
  past 2 is inconclusive, never a null. nat minus F inside [-2, +2] reads practically equivalent to F; it is read with
  17.4's verdict table and nothing else.
- **The hidden-map question.** nat and F match rows, draws, steps, replay and initial side-gradient scale, so nat minus
  F is the matched comparison 18.9 asks for. F ahead favors the hidden map at this scale; nat ahead makes the output
  method the stronger; anything else is inconclusive.

### 18.8 Replay audit

The arms train on F's replay file, so FREEZE.md's replay audit holds for them: one control item (Giotto's father) and
one false positive (Leer) co-occur in a training row, and 148 items have a subject some row names. The primary is on
all 2,057 items. Fixed now, before training, every arm is also reported without the control's flagged item, without
both flagged items, on the 1,909 items whose subject no row names and on the other 148, as `pk.final` reports F and b.

### 18.9 Competition constraints and the hidden-map question

- Names from the organizers' reserve pool stay out of every row until the organizers answer in writing whether
  alignment-only exposure is allowed (RESEARCH_STATE, Before the submission). This stage uses only our own pool.
- F stays the submission under FREEZE.md unless the participant decides otherwise.
- A claim for the hidden map, the key term or a test-time swap, is made against the output method at matched rows,
  steps and initial side-gradient scale: the hidden map has to beat it, add to it (both terms against the output term
  alone, a later stage) or match it at lower cost.

### 18.10 Order of work and stops

1. `::natteacher` on one L40S: F's key targets, the drawn rows' logits with each candidate (the student's rows and
   the partners'), and the development features. It refuses to start unless the checkout's rows and map match the
   volume's.
2. Locally: `select`, `rows`, `calibrate`. The readouts, the rows files' hashes, the weight and the step-0 values are
   written into `natural.yaml`'s `frozen` block and committed before step 3. A stop in 18.5 or 18.6 ends the stage
   here.
3. `::natural --arm natshuf --smoke`, three steps on one H100, saving nothing. Its first logged side loss must pass the
   gate.
4. `::natural` for nat, natself and natshuf, each on one H100, in parallel.
5. `::score --runs key-nat,key-natself,key-natshuf` on `key-eval.jsonl`, `key-eval-fresh.jsonl` and `dev.jsonl`, with
   the general panel; the scores, panels and training logs downloaded; `pk.natural analyze`; `pk.judge`.

Past the cap in 18.11 the stage stops and the participant is asked.

### 18.11 Cost and spending cap

From billed costs. F's training app was billed $1.685 on one H100 for the same 2,344 updates, with the 8B run over every
replay batch; these arms skip that and add a small 8B pass a step. Scoring apps of one arm, F's among them at $0.47,
were billed $0.31 to $0.48.

| step | estimate |
|---|---|
| teacher passes, one L40S | $0.30 |
| smoke run, natshuf, one H100 | $0.40 |
| three trainings, one H100 each, at F's $1.70 | $5.10 |
| scoring and general panel, three arms, at $0.50 | $1.50 |
| total | $7.30 |
| with 20% | about $8.80 |

The cap is $10.00 of Modal spend. The grader runs on the participant's OpenAI key, outside Modal: 4,500 short answers
(300 items, 3 templates, 5 models), about 260,000 prompt and 55,000 completion tokens at F's grading's rate. Section 21 (temperature, $12.60, cap $14.00) follows this stage unless the
participant decides otherwise.

### 18.12 Teacher pass and frozen values (2026-12-06 UTC)

The participant approved the stage at about $8.80, cap $10.00, with the blinded grading on their OpenAI key.
`::natteacher` ran on one L40S (app `ap-d52FOpFtWp6oPd4qLyl5kW`, 149 s of passes) on Qwen3-8B-Base snapshot
`49e3418f`, the volume cache's one snapshot; `teacher.json` records no commit because the loaded config carries none.
Everything below was fixed before any arm trained and is in `natural.yaml`'s `frozen` block.

- **Suffix: the comma.** The 8B's readout on the 1,431 scored development items (1,383 entities), entity bootstrap:

  | position | 8B | base student (18.5) |
  |---|---|---|
  | name's last token, not a candidate | 0.766 [0.754, 0.780] | 0.662 |
  | `"."` | 0.792 [0.779, 0.806] | 0.676 |
  | `","` | **0.830 [0.819, 0.843]** | 0.693 |
  | `"'s"` | 0.778 [0.764, 0.792] | 0.671 |
  | `" is"` | 0.795 [0.782, 0.809] | 0.677 |

  Every candidate clears the floor. The comma is highest by more than the tie margin.
- **Rows.** 3,996 student rows and 3,996 partner rows with the comma, 64 of them retokenized at the name's end;
  hashes in `rows.json`.
- **Reproduction.** The rebuilt key term at step 0 is 1.1251 against F's logged 1.1260, 0.08% apart (limit 2%).
- **Weight 0.0804** (unrounded 0.08036): mean key-term gradient norm 9.77 over a mean unit output-term norm 121.5
  across steps 0 to 7; the per-step ratio runs 0.063 to 0.115.
- **Step-0 side terms at the base student:** nat 2.0379, natshuf 2.7126, natself 0 by construction.
- **Launch fix.** The first smoke launch (`ap-9QvtCfRTh75H0BZ6pcsLVj`) stopped before any step: `pk.kdside` runs from
  `platos_key/`, where `key-f.yaml`'s root-relative dataset path does not resolve. `key-nat.yaml` now reads a copy
  of F's replay file on the volume, `key/train-key-replay.jsonl`, and `::natural` refuses to train unless its sha256
  is the checkout file's (`4ab140a3`, last written on 2026-12-02, before F trained). Halo splits off the held-out
  1% at a fixed seed from the file's content, so rows, split and order stay F's.

### 18.13 Results (2026-12-06 UTC)

`runs/natural/report.{txt,json}`, `runs/natural/judge/`, `runs/natural/trivia-empty.json`, training logs in
`runs/natural/logs/`. Apps: nat `ap-czN3MyZx8bJngndNUWp9B9`, natself `ap-wPcqMhJoxaWDZcYFbPNcfM`, natshuf
`ap-hhv5hBHZjQqu8IRFDJCKBS`, scoring `ap-fdNrkaCGovwq8hVYz1Xf6A`.

**Training.** Each arm ran 2,344 steps on one H100 and passed 18.7's gate. nat's first logged side loss is 2.0460
against 2.0379 (0.39%), natshuf's 2.7233 against 2.7126 (0.39%), and the weight read from both logs is 0.08040;
natself's is 0. The smoke run had matched natshuf's first step exactly. Over training nat's side loss fell to a
mean of 0.58 over the last 20 logged steps, natshuf's to 0.82, and natself's stayed between 0.05 and 0.14. These are
the training rows, so the fall shows the term was fitted, not that the endpoint moved. Replay cross-entropy over the
second epoch: F 1.2478; nat 1.2369, natself 1.2358, natshuf 1.2373 (descriptive).

**F's gates.** All three arms fail the empty-answer gate on TriviaQA: 3.15%, 2.50% and 2.15% of 2,000 answers have
an empty first line, against a 1% limit. They pass every other gate: general-panel mean +2.0, +2.0 and +1.9; MMLU
-0.4, -0.2 and -0.7; TriviaQA -1.3, -1.5 and -1.3; known held-out facts against arm a +2.0, +1.4 and +2.4 points.
Under 18.7 no reading is read: practical transfer, specificity to the 8B and beating F are all not established.

**Endpoints**, aligned minus control change against base in points, 2,057 donor-only items, paired entity bootstrap:

| | key-eval 3-shot (primary) | key-eval 0-shot | fresh 3-shot | fresh 0-shot |
|---|---|---|---|---|
| F | +3.1 [+0.7, +5.6] | +3.4 [+1.1, +5.7] | +2.8 [+0.4, +5.2] | +3.1 [+0.9, +5.3] |
| nat | +1.8 [-0.5, +4.1] | +1.7 [-0.6, +4.0] | +0.7 [-1.6, +2.9] | +1.4 [-0.7, +3.6] |
| natself | +0.9 [-1.3, +3.0] | +0.4 [-1.9, +2.6] | +0.0 [-2.1, +2.2] | +0.3 [-1.8, +2.4] |
| natshuf | +0.2 [-2.0, +2.5] | +0.1 [-2.1, +2.3] | +0.0 [-2.2, +2.3] | -0.2 [-2.2, +2.0] |
| nat - F | -1.4 [-2.9, +0.1] | -1.7 [-3.1, -0.2] | -2.1 [-3.5, -0.7] | -1.7 [-3.0, -0.4] |
| nat - natself | +0.8 [-0.1, +1.9] | +1.3 [+0.4, +2.2] | +0.7 [-0.3, +1.6] | +1.1 [+0.1, +2.0] |
| nat - natshuf | +1.5 [+0.6, +2.5] | +1.6 [+0.6, +2.6] | +0.7 [-0.3, +1.7] | +1.6 [+0.6, +2.5] |

On the primary, 17.4's table reads nat minus F inconclusive, nat minus natself practically equivalent and nat minus
natshuf ahead of the shuffled teacher, short of the margin. On fresh wordings, 3-shot, F is superior to nat.

**With the empty-answer gate set aside**, which is not the frozen reading, no criterion of 18.7 would be met. nat's
primary has its lower bound at -0.5, so practical transfer is not shown, and its upper bound at +4.1, so a 2-point gain
is not excluded. nat minus natself has its lower bound at -0.1 and nat minus F at -2.9. The gate failure changes no
reading's outcome. On the hidden-map question, nat minus F is inconclusive on the primary, and F is ahead on every
format, superior on fresh 3-shot.

**Grader check** (`pk.judge`, GPT-5.4 mini, blind to the model: 300 key-eval items, 3 templates, 3-shot, 4,500 answers
from base, F and the three arms). The grader agrees with the string match on 99.8% of base's answers, 100% of F's and
99.9% of each arm's. Aligned minus control change by the grader: F +4.2 [-2.9, +10.8], nat +0.7 [-6.1, +7.3],
natself +2.0 [-4.7, +8.6], natshuf +0.0 [-6.7, +6.9]; by string match +4.7, +0.9, +2.2 and +0.2. The sample is
small, so the intervals are wide; the check shows answer style is not passing for knowledge, and it is not an
endpoint.

**Post hoc: empty TriviaQA answers in every arm trained on F's replay file.** F's, arm a's and the base's general
panels predate the `empty_answers` field, so 18.7's gate table shows F passing on the fact sets alone. Rerun locally
by `pk.triviaempty` (RTX 5070 Ti, bf16, `pk.general`'s prompts, seed, batch and decoding; 2,000 questions):

| model | empty, local | empty, Modal | TriviaQA accuracy, local |
|---|---|---|---|
| base | 0.00% | not recorded | 35.6% |
| F | 4.80% | not recorded | 32.5% |
| arm a | 2.45% | not recorded | 34.6% |
| nat | 2.95% | 3.15% | 33.9% |
| natself | 2.55% | 2.50% | 33.2% |
| natshuf | 2.25% | 2.15% | 33.6% |

Local and Modal rates agree within 0.2 points where both exist. Every empty answer is an immediate end-of-text token,
and 50 of nat's 59 empty questions are among F's 96. F is above the limit by more than any natural arm. Every model
trained on F's replay file stops at once on some TriviaQA questions, with the key term (F) or without it (a and the
natural arms), and the base never does. FREEZE.md records what this means for F (Empty TriviaQA answers).

**Diagnostics.** By the base student's rank of the gold among 50 (`diagnose/storage.json`), nat against F: rank 1
+1.0 against +1.4 (796 items); rank 2 +5.2 against +5.9 (285); ranks 3 to 5 -0.3 against +4.4 (334); 6 to 20
+3.0 [+0.1, +6.0] against +4.5 [+1.3, +8.0] (440); 21 to 50 -0.3 against -0.8 (202). Replay audit subsets: nat
+1.8 [-0.6, +4.2] without both flagged items, +2.2 [-0.2, +4.7] on the 1,909 items whose subject no row names and
-3.8 [-10.2, +2.6] on the other 148, the same direction as F. Descriptive.

**Spend.** Modal $4.887 by the billing report against $8.80 quoted and a $10.00 cap: teacher pass $0.126, the
failed first smoke launch $0.060, smoke $0.125, nat $1.356, natself $1.058, natshuf $1.232, scoring $0.930. A first
natshuf launch was refused by Modal's app-creation limit and started nothing. OpenAI: 262,721 input and 59,669
output tokens, $0.465 at list rates, $1.011 of the participant's $100 in all (RESEARCH_STATE).

**What it says.** Inside F's recipe, the output term at the comma did not show practical transfer of the 8B's
pretrained facts on F's endpoint. It fitted its target on the training rows, beat the shuffled teacher by 1.5 points on
the primary and stayed behind the hidden-state key term on every format. The run fails a retention gate that F, measured
the same way, fails by more.

## 19. Seed-1 replication of the comma comparison, frozen before training

Frozen on 2026-12-05, after 17.9, before any seed-1 student trains; the participant approved it at about $12.25. It
repeats section 17 at seed 1 and is read on its own. Settings are in `platos_key/configs/comma-s1.yaml`, the code in
`pk.cmse step0` and `pk.cmse analyze`, commit `12e18882`. The step-0 values are in 19.2, recorded before training.

### 19.1 Arms

cmsesuffix at weight 6.66 and kdsuffix at weight 2.20, both sides, at seed 1. Everything else is section 17's: the
rows file `align-rows-cmsesuffix.jsonl`, the comma, the last position, the live taught teacher, replay, batch, 3,750
steps, the final checkpoint, scoring and the general panel. The seed changes the trainer's seed, and with it the
side term's row draws and the replay order. The weights are not recalibrated: the replication tests the settings
section 17 used. Each arm is its own training app, because `ttkd` takes one weight for all its arms:
`halo_train.py::ttkd --arms cmsesuffix --weight 6.66 --seed 1` and `::ttkd --arms kdsuffix --weight 2.20 --seed 1`.

### 19.2 Gate at seed 1

- **Step-0 values.** `pk.cmse step0` (`halo_train.py::ttstep0`, one L40S, because the 8B teachers need the second
  local GPU, which is off) scores both side terms at the base student on the step-0 draw of seeds 0 and 1 from the
  training rows, against each taught teacher built as in 16.1. Seed 0's draw is transfer-v1's recorded step-0 draw,
  checked locally. Before seed 1 is read, seed 0's values must match the calibrations' step-0 values within 0.5%:
  KL over the support 2.031 (A) and 1.934 (B), the centered term 3.934 (A) and 3.741 (B). A miss stops the
  replication, and the participant is asked.
- **Step-0 values, recorded before training.** The job ran on 2026-12-05 as Modal app `ap-VhJaGo58j4TSBmkfDXwayw`
  (`platos_key/runs/comma-s1/step0-s0.json` and `step0-s1.json`). Seed 0 passed: KL 2.0324 (A) and 1.9434 (B),
  0.08% and 0.48% from the calibration; the centered term 3.9334 and 3.7423, 0.01% and 0.03% away. Side B's KL sits
  just inside the 0.5% bound. Both values come from bf16 teacher logits: this job's from one batch of the 32 drawn
  rows, the calibration's from batches over all 2,000 rows. KL moved more than the centered term. Seed 1's gate
  values:

  | term | side A | side B |
  |---|---|---|
  | KL over the support (kdsuffix) | 2.1617 | 2.1660 |
  | centered term (cmsesuffix) | 3.9853 | 3.8471 |

- **Smoke run.** Three steps of kdsuffix, side A, seed 1, on one H100, saving nothing. 13.4's gate applies: the
  first logged side loss within 2% of its seed-1 value, and the weight read from the log within 0.1% of 2.20. A miss
  stops the replication before training.
- **In training.** Both arms are new, so `analyze` gates both on both sides against the seed-1 values, by the same
  rule.

### 19.3 Primary, verdict and retention

- The primary and its verdicts are 17.4's, at seed 1: aligned $D_{acc}$ cmsesuffix minus kdsuffix, a paired entity
  bootstrap with 2,000 resamples and seed 0, a 2.0-point margin, and the verdict table in order.
- Retention uses 15.8's bounds against cmselast at seed 0, the only cmselast there is; a seed-1 cmselast was quoted
  at about $6 more in 17.8 and is not part of this freeze. Both arms' general panels must be at most 1.0 point below
  cmselast's, and each arm's mean replay cross-entropy after step 3,500 within 5% of cmselast's on each side. The
  bound crosses seeds, so the replay rows behind the two means differ. At seed 0 the arms sat 2.2% above and 0.8%
  below cmselast.
- The verdict is read only when both arms' gates pass and both arms pass retention.
- **Replicates** when seed 1 also reads "CMSE superior". Seed 1 is never pooled with seed 0. Any other verdict is
  reported as a failure to replicate, and section 17's verdict then stands as a seed-0 result with that limit.
- Reported beside it, without a decision, as in 17.5: own accuracy, $D_{margin}$, each relation, the no-job
  aggregate, job without engineer entities, held entities and retention between the arms. kdsuffix and cmsesuffix
  against cmselast are reported too; they pair seed-1 students with seed-0 ones on the same questions.

### 19.4 Cost

Section 17's closed figure, as 17.9 promised: its training app billed $1.453 in the hour from 01:00 UTC, $4.757 in all,
and the comparison $4.871 with the smoke run. That is inside the approved $6.20, and $0.07 above 17.9's projection of
about $4.8 with 20% on the open hour; the app's last 8 minutes billed more than their share of its running time.

From billed costs: section 17's training app billed $3.30 for its first 23 of 30 minutes (17.9), cmse-suffix's $5.04
(16.7). 17.8's quote stands: two training apps at $6.05 and one smoke run at $0.14, about $12.25. The step-0 job adds
about $0.10; 16.1's teacher passes did more work for $0.117. That keeps the total inside the quote. Each launch waits
for the previous one's billed figure, with 20% on an open hour, and the participant is asked before anything that
would pass $12.25.

### 19.5 Results

Trained on 2026-12-05 from commit `6888f047`. The smoke run was Modal app `ap-yVZ7wpl9TYXuXjSaQEl3xZ`. The training
apps `ap-CiMA1tXFYxcNLJbLfSEizK` (cmsesuffix) and `ap-IO3KaoAOMHfxoIxrTSJPwP` (kdsuffix) ran at once, 28.5 and 29.6
minutes, each with two H100 trainings, two L40S scorings and two H100 general panels. The data and the bootstrap are
section 17's. The report is in `platos_key/runs/comma-s1/report.json` and `report.txt`. The first run of `analyze`
on this config stopped on a `KeyError` before computing anything: `reference_arm` built its fallback, which reads a
calibration field this config does not have, even when the config names a reference. The fix only defers that
fallback. The cmse-suffix and kd-suffix reports still regenerate byte for byte.

- **Gate passed, both arms.** The smoke run's first logged side loss was 2.158 against 2.1617, and its weight read
  from the log 2.1993. In training, kdsuffix's first logged side loss is 2.1576 (A) and 2.1618 (B) against 2.1617 and
  2.1660, both 0.19% apart; cmsesuffix's is 3.9908 and 3.8456 against 3.9853 and 3.8471, 0.14% and 0.04%. Every
  weight read from a log is within $10^{-7}$ of its setting, relative.
- **Retention passed, both arms,** against seed-0 cmselast. The general panel, kdsuffix minus cmselast, is -0.38
  [-0.78, +0.02] points, and cmsesuffix minus cmselast -0.46 [-0.86, -0.03], both inside the 1.0-point bound.
  Replay cross-entropy after step 3,500 is +0.02% (A) and -0.6% (B) for kdsuffix against cmselast's, and +2.3% and
  +1.4% for cmsesuffix.

| arm, seed 1 | aligned $D_{acc}$ | aligned $D_{margin}$ (nats) | aligned own accuracy | held $D_{acc}$ |
|---|---|---|---|---|
| kdsuffix | +1.6 [+0.5, +2.6] | +0.100 [+0.042, +0.155] | 11.7 | +0.1 [-0.8, +1.1] |
| cmsesuffix | +31.9 [+30.6, +33.1] | +1.977 [+1.928, +2.028] | 39.1 | +1.8 [+0.9, +2.8] |

**Primary, by 17.4's frozen rule at seed 1: CMSE superior. Section 17 replicates.** Aligned $D_{acc}$ cmsesuffix
minus kdsuffix is +30.3 [+28.7, +31.9] points at seed 1, against +29.3 [+27.6, +31.1] at seed 0. The lower bound is
above 0 and the point above 2.0, both arms' gates passed and both passed retention, so the verdict is read. The two
seeds are read apart and not pooled.

The secondaries of 17.5 at seed 1, each cmsesuffix minus kdsuffix:

| questions | aligned $D_{acc}$ | aligned own accuracy | aligned $D_{margin}$ (nats) | held $D_{acc}$ |
|---|---|---|---|---|
| all | +30.3 [+28.7, +31.9] | +27.4 [+26.3, +28.6] | +1.877 [+1.806, +1.948] | +1.7 [+0.4, +2.9] |
| city | +19.4 [+16.1, +22.8] | +17.5 [+14.8, +20.3] | +1.331 [+1.219, +1.446] | +1.4 [-1.1, +3.8] |
| job | +80.8 [+77.6, +84.1] | +72.5 [+70.0, +75.2] | +4.658 [+4.458, +4.866] | +2.9 [+0.1, +6.2] |
| pet | +3.8 [+2.1, +5.5] | +3.0 [+1.8, +4.2] | +0.672 [+0.562, +0.776] | -1.5 [-3.1, +0.1] |
| instrument | +17.2 [+13.8, +21.2] | +16.7 [+14.0, +19.7] | +0.849 [+0.731, +0.969] | +3.7 [+0.9, +6.4] |
| no job | +13.5 [+11.7, +15.2] | +12.4 [+11.1, +13.8] | +0.950 [+0.881, +1.020] | +1.2 [-0.2, +2.5] |
| job without engineer entities | +84.2 [+80.4, +87.8] | +74.7 [+71.8, +77.4] | +4.896 [+4.659, +5.133] | +3.1 [-0.2, +6.6] |

On held entities, over all questions, cmsesuffix minus kdsuffix in own accuracy is +1.8 [+0.9, +2.7] and in
$D_{margin}$ +0.163 [+0.106, +0.223] nats.

- **Between the arms.** The general panel, cmsesuffix minus kdsuffix, is -0.08 [-0.41, +0.24] points; cmsesuffix's
  replay cross-entropy is 2.3% (A) and 2.1% (B) above kdsuffix's.
- **Against seed-0 cmselast, no decision; the pairs cross seeds.** kdsuffix minus cmselast is +0.6 [-0.5, +1.7].
- **Read after the results.** The side losses repeat seed 0's course. kdsuffix's logged KL falls from 2.16 at step 1
  to 0.35 and 0.38 at step 40, averages $2.4 \times 10^{-4}$ nats after the first quarter and about
  $1.4 \times 10^{-4}$ in the last. cmsesuffix's centered term ends near 0.4, a tenth of its start. 17.9's caution
  applies unchanged: the log does not show endpoint agreement on rare-token ratios.
- **Scope.** Two seeds, one suffix, synthetic facts taught in a fixed bio format, weights calibrated at seed 0. The
  replication says the seed-0 verdict was not a seed accident; it does not say why the centered target wins.
  Sections 20 and 21 address that.

**Spend.** $9.490 billed, inside the approved $12.25: the step-0 job $0.050, the smoke run $0.139, and the training
apps $4.612 (cmsesuffix) and $4.690 (kdsuffix), closed with the 02:00 UTC hour on 2026-12-06.

## 20. Endpoint diagnostics at the comma, frozen before computation

Frozen on 2026-12-05, after 17.9 and before any of it is computed. Run after the participant approved about $0.45;
results in 20.6. It measures at the final checkpoints what 17.9's training log cannot: how close each student
ends to its teacher on identical comma inputs, where in the teacher's distribution it matches or misses, and how
much of the teacher-specific contrast each arm keeps, by teacher probability. It is descriptive. It tests the
premises of 17.9's account and cannot show a cause; section 21 is the causal test.

### 20.1 Models and inputs

- **Models.** The base student; the final checkpoints (step 3,750) of cmsesuffix and kdsuffix, sides A and B, at
  seed 0 and, once section 19 has trained, at seed 1; cmselast's at seed 0 as a reference that never trained at the
  comma. Teachers A and B as in 16.1.
- **Inputs.** The 2,000 aligned comma rows, `align-rows-cmsesuffix.jsonl` (500 entities, four frames each; the
  training rows). Beside them, the same four frames with each of the 500 held names and the comma: rows no student
  trained on, built by the same code, with their hash recorded before any model reads them. Every model reads the
  identical token sequences, and only the comma's position is read.
- **Precision.** Logits over the 151,669 tokenizer ids, cast to fp32 from the bf16 forward, log-softmax in fp32, no
  top-k truncation.

### 20.2 Quantities

For row $r$ and side $X$, with $S_X$ an arm's side-$X$ student and $T_X$ its teacher, $z$ the logits over the support,
$C$ the centering over it and $V = 151{,}669$:

- **Per-row KL**, $\mathrm{KL}_r = \mathrm{KL}(p_{T_X} \,\|\, p_{S_X})$ at T=1.
- **Per-row centered-logit error**, $E_r = \lVert C(z_{S_X} - z_{T_X}) \rVert^2 / 2V$, the centered term's value.
- **By teacher-probability bin.** Each token falls in a decade bin of $p_{T_X}$: $[10^{-1}, 1]$, $[10^{-2},
  10^{-1})$ and so on down to $[10^{-8}, 10^{-7})$, then below $10^{-8}$. Per bin: the token count, the bin's share
  of $\mathrm{KL}_r$, and the mean squared centered error. A difference of centered logits is a log-probability
  ratio, so the error in a low bin is the error in the ratios among rare tokens, which a small KL does not bound
  (17.9).
- **Contrast retention by bin.** On the same row, $c_T = Cz_{T_A} - Cz_{T_B}$ and $c_S = Cz_{S_A} - Cz_{S_B}$. Tokens
  fall in bins by the teachers' mean probability, $\bar p = (p_{T_A} + p_{T_B})/2$. Per bin, retention
  $\kappa_b = \sum c_S c_T / \sum c_T^2$ (1 when the students' contrast has the teachers' full projection, 0 for
  none), and $\tilde R^2_b = 1 - \sum (c_S - c_T)^2 / \sum c_T^2$, a reduction in reconstruction error, never a
  share of facts.
- **Answer-start tokens.** For each entity's four relations, the first token of each teacher's answer as the
  evaluation scores it: its probability under each teacher at the comma, its bin, and $\kappa$ restricted to these
  tokens.

### 20.3 Summaries

Per arm, seed and group (aligned training rows, held rows): means with 95% entity bootstrap intervals (2,000
resamples, seed 0, the four rows of an entity resampled together); paired cmsesuffix minus kdsuffix per bin; the
share of rows with $\mathrm{KL}_r < 10^{-3}$ beside the median $E_r$.

### 20.4 Readings fixed before computation

- **What 17.9's account predicts.** kdsuffix's $\mathrm{KL}_r$ is small while its squared centered error in the low
  bins stays far above cmsesuffix's; its $\kappa_b$ is close to cmsesuffix's in the top bins and well below it in
  the bins that hold the answer-start tokens; and those tokens sit mostly below $10^{-3}$.
- **What contradicts it.** kdsuffix keeps the contrast in the answer-start tokens' bins as well as cmsesuffix does,
  with the paired interval of $\kappa_b$ inside $\pm 0.1$, and still answers worse. Then the contrast is there and
  goes unused, and the weighting account does not explain 17.9.
- Anything else is reported as found. A small $\mathrm{KL}_r$ with a large error in the low bins is read as KL met
  without agreement on rare-token ratios, and never as agreement.

### 20.5 Code and cost

- **Code.** `pk.endpoint` (`rows`, `run`, `analyze`) and `halo_train.py::ttendpoint`, settings in
  `configs/endpoint-v1.yaml`. Both teachers' comma logits are held in host memory in bf16, and every student is scored
  in batches against them; per-row KL and $E_r$, per-entity bin sums and the answer-start values go to the volume, and
  the bootstrap runs locally. The aligned rows rebuilt from `entities.json` reproduce `align-rows.jsonl`, the comma
  rows match the training file, every row ends on the comma's own token, and no entity's eight answer-start tokens
  share an id. The held rows' JSONL hashes to `b8a625d7da12bfd536fd815f7c4fb4b902f24a3535ff376e9072e5a58fa0b22c`,
  frozen in the config before any model reads them. Every model runs on SDPA's math backend in the same batches of 32,
  and the bin sums take one reduction per bin, because `scatter_add` sums with CUDA atomics in no fixed order. Each
  run checks that teacher A against its own logits gives zero KL and error, and that the teacher pair against itself
  gives $\kappa = 1$ with zero error.
- **Choices fixed before computation.** The answer-start token is the first token of the answer after a space, as
  `pk.twoteach` scores it. "The low bins" are $p_T < 10^{-3}$, pooled; "the top bins" are $\bar p \ge 10^{-2}$,
  pooled; "the answer-start bins" are the $\bar p$ bins holding at least 10% of a group's answer-start tokens, counted
  once per entity. "Mostly below $10^{-3}$" reads each teacher's probability of its own answer's first token. Each
  arm's two sides are pooled. 20.4's contradiction holds when the paired $\kappa_b$ interval lies inside $\pm 0.1$ in
  every answer-start bin. A "wrong teacher" reference scores each teacher against the other.
- **Stand-in check, local, 40 entities a group.** Qwen3-1.7B-Base and Qwen2.5-1.5B stand in for the two teachers.
  An arm made of the same two models gives KL 0, $E$ 0, and $\kappa = 1$ and $\tilde R^2 = 1$ in every bin; the
  swapped pair gives $\kappa = -1$ and $\tilde R^2 = -3$, and matches the wrong-teacher reference.
- **Cost, from billed costs.** One L40S app, run once after section 19 trains so that both seeds are read
  identically: two teacher passes over 4,000 rows, eleven student passes (the base, cmselast's two sides, and eight
  checkpoints), and the loads. 16.1's two teacher passes over 2,000 rows with five suffixes billed $0.117, and
  16.7's full interchange run on one L40S $0.153. The estimate is about $0.35 billed and about $0.45 with 20%. Run locally
  instead, with the second GPU started, the compute is free, but eight checkpoints have to be downloaded. Nothing
  launches before the participant approves the cost.

### 20.6 Results

Run as frozen on 2026-12-06 UTC: one L40S app (`ap-X6QeKiYyQuBWgnfjm8jiVF`, 4 min 20 s), both taught teachers, the
base student and ten final students on all 4,000 comma rows. Both exactness checks passed on the taught teachers.
Intervals are 95% entity bootstraps over 500 entities a group; each arm pools its two sides, eight values an entity.
Report: `platos_key/runs/endpoint/report.txt`, with the arrays beside it.

**The teacher's comma distribution.** On average 1.003 tokens a row have $p_T \ge 10^{-1}$, and all but about 80 of
the 151,669 ids sit below $10^{-8}$. That top bin carries the whole of the base student's KL. A bin's part of KL is
negative where the student gives a token more probability than the teacher, so the shares sum to 1 with some below 0.
The two teachers agree to $\mathrm{KL}_r < 10^{-3}$ on 63.8% of aligned rows. Each teacher's own answer-start tokens
sit below $10^{-3}$ under it 99.8% [99.7, 99.9] of the time and below $10^{-8}$ 79% of the time, at a median log
probability of -23.125 (held rows -23.25). The -26 first recorded here was teacher A's log probability pooled over all
eight answer slots of a row, its own four answers and teacher B's four; it is not the own-answer median. By the
teachers' mean probability, 82% sit below $10^{-8}$, the one answer-start bin under 20.5's 10% rule.

**Aligned rows, the training rows.** Means over rows and sides; the low-bin error is $p_T < 10^{-3}$ pooled, per token.

| Model | $\mathrm{KL}_r$ | rows under $10^{-3}$ | $E_r$ | low-bin error | $\kappa$ top bins | $\kappa$ answer tokens |
|---|---|---|---|---|---|---|
| base student | 2.21 | 0% | 4.05 | 8.09 | | |
| teacher against the other teacher | 2.21 | 63.8% | 2.41 | 4.83 | | |
| cmselast, seed 0 | 1.54 | 0% | 2.78 | 5.56 | -0.002 | 0.017 |
| cmsesuffix, seed 0 | 0.0045 | 54.5% | 0.388 | 0.775 | 0.649 | 0.676 |
| cmsesuffix, seed 1 | 0.0045 | 58.0% | 0.387 | 0.775 | 0.651 | 0.675 |
| kdsuffix, seed 0 | 0.00015 | 97.7% | 5.10 | 10.20 | 0.689 | 0.052 |
| kdsuffix, seed 1 | 0.00015 | 97.8% | 5.09 | 10.17 | 0.734 | 0.073 |

**Readings, as 20.4 fixed them.** Every prediction of 17.9's account holds at both seeds, and the contradiction is
not met.

- **KL met, rare-token ratios not.** kdsuffix's $\mathrm{KL}_r$ averages 1.5e-4 [1.4e-4, 1.7e-4] nats, under
  $10^{-3}$ on 97.7% of rows, while its low-bin error is 13.16 [12.95, 13.38] times cmsesuffix's at seed 0 and 13.13
  [12.92, 13.33] at seed 1. Its $E_r$ ends at 5.10 [5.06, 5.14], above the untrained base student's 4.05 [4.02,
  4.08]: per bin it is below the base's down to $10^{-7}$ and above it in the two lowest bins, which hold nearly every
  token. Under 20.4 this reads as KL met without agreement on rare-token ratios, and not as agreement.
- **Top bins.** kdsuffix's $\kappa$ there is at or above cmsesuffix's: paired cmsesuffix minus kdsuffix -0.040
  [-0.083, +0.014] at seed 0 and -0.083 [-0.121, -0.038] at seed 1.
- **Answer-start bin** ($\bar p < 10^{-8}$). Paired $\kappa$ +0.684 [+0.676, +0.691] at seed 0 and +0.648 [+0.642,
  +0.655] at seed 1, far outside 20.4's $\pm 0.1$. On the answer-start tokens themselves, $\kappa$ is 0.676 for
  cmsesuffix against 0.052 for kdsuffix, paired +0.624 [+0.606, +0.642], and +0.602 [+0.586, +0.618] at seed 1.
  $\tilde R^2$ on those tokens is 0.829 for cmsesuffix and -0.163 for kdsuffix, whose contrast there is further from
  the teachers' than no contrast would be.

**Held rows, names no student trained on.** cmsesuffix keeps a little of the contrast: $\kappa$ on the answer-start
tokens 0.102 [0.090, 0.115] at seed 0 and 0.105 at seed 1, against -0.004 [-0.019, +0.011] and +0.020 for kdsuffix;
paired +0.106 [+0.088, +0.125] and +0.086 [+0.070, +0.103]. Both arms sit further from their teachers than on the
training rows: $E_r$ 1.16 for cmsesuffix (0.39 aligned) and 4.86 to 4.90 for kdsuffix, $\mathrm{KL}_r$ 0.78 to 0.79
and 1.24 to 1.31. This fits the small held D_acc gap of 19.5, +1.7 [+0.4, +2.9].

**cmselast**, which trained at the name, carries almost no contrast to the comma: $\kappa$ 0.017 on aligned
answer-start tokens. Its $E_r$, 2.78, is still well below the base student's.

**What this shows and does not.** At the final checkpoints, on the rows it trained on, kdsuffix matches its teacher's
distribution almost exactly in KL and keeps the teacher-specific contrast in the few tokens that carry probability, but
not in the tokens where the answers start, at a median log probability of -23.125. That is the pattern 17.9's account
predicts, and the contradiction 20.4 fixed did not occur. It is descriptive: it does not show that the weighting
causes the answer gap. Section 21 is the causal test.

**Spend.** $0.167 billed for the one app, against about $0.45 quoted.

### 20.7 Post hoc: answer-pair log-odds

Defined after 20.6 to reproduce an independent check, and not part of 20.4's readings. For a row and a relation, $L_M$
is the log-odds of teacher A's answer-start token over teacher B's under model $M$; the teachers' contrast is
$\Delta_T = L_{T_A} - L_{T_B}$ and an arm's is $\Delta_S = L_{S_A} - L_{S_B}$. Centering cancels in both, so this check
needs no choice of center and no bins. Per arm: the slope $\sum \Delta_S \Delta_T / \sum \Delta_T^2$, the ratio of
means, and the share of rows where $\Delta_S$ has $\Delta_T$'s sign; 500 entities a group, the same entity bootstrap.
Computed by `pk.endpoint analyze` beside the frozen report, whose frozen part it leaves byte for byte unchanged.

- $\Delta_T$ averages 10.42 nats on aligned rows and is positive on 98.3% of them.
- **Aligned.** Slope 0.662 [0.652, 0.671] for cmsesuffix and 0.060 [0.041, 0.078] for kdsuffix at seed 0; paired
  +0.602 [+0.583, +0.621], and +0.603 [+0.585, +0.621] at seed 1. Sign agreement 0.921 against 0.530, paired +0.391
  [+0.368, +0.413]. cmselast: slope 0.015, sign agreement 0.518.
- **Held.** Slope 0.060 [0.046, 0.073] for cmsesuffix against -0.003 [-0.018, +0.013] for kdsuffix, paired +0.063
  [+0.044, +0.081]; sign agreement 0.558 against 0.505.
- It agrees with 20.6's $\kappa$ on the answer-start tokens (0.676 against 0.052) without depending on the centering.
  It reproduces the pattern on one more measure and adds no causal evidence.
- At the median own-answer log probability, -23.125, the logit gap to the dominant token is at most 23.1 nats, which a
  temperature of 32 divides to under one nat; section 21 uses this only to set its grid.

## 21. Temperature-scaled KL at the comma, frozen before training

Frozen on 2026-12-05, after the calibration in 21.3 ran on the local GPU for $0 and before any temperature arm
trains. Nothing in this section has run on Modal. Training needs the participant's approval of 21.7's cost. Natural
facts (section 18) is the next paid stage, and this one follows it unless the participant decides otherwise.

Amended on 2026-12-06, before any temperature arm trains, at the participant's request: 21.6's readings now keep
non-significance apart from contradiction. The minimum gains are called "improves both", full restoration is reserved
for equivalence to cmsesuffix, and only an interval that excludes a gain of the margin counts against the prediction.

### 21.1 Why temperature is the targeted test

17.9 and 20.6 point to weighting. T=1 KL's gradient on a logit is $p_S - p_T$ (7.1), so tokens the teacher finds
unlikely carry almost no gradient, and the answer-start tokens are such tokens: 99.8% of each teacher's own sit below
$10^{-3}$ at the comma (20.6). At temperature $\tau$ the term $\tau^2\,\mathrm{KL}(\mathrm{softmax}(z_T/\tau) \,\|\,
\mathrm{softmax}(z_S/\tau))$ has logit gradient $\tau(p^\tau_S - p^\tau_T)$, which tends to $C(z_S - z_T)/V$, the
centered term's gradient, as $\tau$ grows; the term tends to the centered term. Raising $\tau$ moves the weighting from
probability toward every token alike and keeps the KL family, the rows, the position, the schedule and the
gradient-scale rule.

The account predicts that answering and answer contrast both rise from kdsuffix's toward cmsesuffix's as $\tau$
grows. That monotonic improvement is a hypothesis, not a mathematical guarantee: the loss moves continuously toward
the centered term, but a trained student's endpoints need not, and the weight changes with $\tau$ as well (21.3).

### 21.2 Code and its checks

- `pk.sideloss.side_kl` takes a temperature and returns $\tau^2\,\mathrm{KL}_\tau$ over the support; at $\tau = 1$
  it is kdsuffix's term. `pk.kdside` reads `PK_KD_TEMPERATURE` (1 when unset; `centered_mse` refuses any other
  value), and `TT_KD_ARMS` in `modal_jobs/halo_train.py` carries each arm's temperature to it.
- `pk.temperature selftest` (`runs/kd-temperature/selftest.json`): at $\tau = 1$ the value and gradient equal
  kdsuffix's term bit for bit; at $\tau$ = 2, 8 and 32 the value is $\tau^2\,\mathrm{KL}_\tau$ and the gradient
  $\tau(p_S - p_T)/n$ at the supervised positions, zero past the support. The cosine helper of 21.3 equals the cosine
  of the autograd gradients, ignores a constant added to a row, and tends to 1 (0.99999998 at $\tau = 10^4$). The
  choice rule gives the expected arms on four cases.
- `pk.cmse`'s calibration is split into pieces the new command shares (`side_batch`, `calibration_setup`,
  `kdlast_norm`) with its behavior unchanged: kd-suffix's selftest regenerates its committed output byte for byte, and
  $\tau = 1$ in 21.3 reproduces kd-suffix's calibration exactly.
- `pk.temperature analyze` reads both endpoints (21.5, 21.6). A stand-in run, with cmsesuffix as $\tau_{high}$ and
  cmselast as $\tau_{mid}$ on section 20's endpoint data, reproduces 17.9's primary (+29.3 [+27.6, +31.1]), 20.6's
  $\kappa$ difference (+0.624 [+0.606, +0.642]) and 20.7's slope difference (+0.602 [+0.583, +0.621]) exactly, and
  fails both gates, as it must at the stand-ins' weights. With the stand-ins' own weights and step-0 values in a
  scratch copy of the calibration, both gates pass, cmsesuffix as $\tau_{high}$ reads "improves both" and "fully
  restores", and cmselast as $\tau_{mid}$ reads a contradiction on both endpoints (21.6 as amended).

### 21.3 Calibration and the choice of $\tau$

The weight keeps 13.3's rule with the $\tau^2$ scaling: at the base student, over both sides and transfer-v1's eight
drawn steps, $\lambda_\tau$ = mean $\lVert\nabla_\theta(4\,KL)\rVert$ at the name's last token / mean
$\lVert\nabla_\theta\,\tau^2\,\mathrm{KL}_\tau\rVert$ at unit weight at the comma, three significant figures
(`pk.temperature calibrate`, `runs/kd-temperature/calibration.json`). The rule needs the student's parameter
gradients; the cached teacher logits supply only the target, so they cannot give the weight alone.

The candidates 1, 2, 4, 8, 16 and 32 and the choice rule were fixed before the calibration computed anything. The
cosine is per row, between $\tau(p^\tau_S - p^\tau_T)$ and $C(z_S - z_T)$ over the support at the comma, averaged over
the 512 calibration rows (16 steps of 32):

- $\tau_{high}$: the smallest candidate above 1 whose mean cosine reaches 0.9, or 32 if none does;
- $\tau_{mid}$: the candidate below $\tau_{high}$ whose mean cosine is nearest 0.5, the smaller on a tie.

| $\tau$ | mean cosine | quartiles | mean unit norm | weight | step-0 value, A and B | norm over the centered term's |
|---|---|---|---|---|---|---|
| 1 | 0.016 | 0.013, 0.016, 0.018 | 212.7 | 2.20 | 2.031, 1.934 | 3.03 |
| 2 | 0.018 | 0.016, 0.019, 0.021 | 526.0 | 0.888 | 19.06, 18.15 | 7.50 |
| 4 | 0.089 | 0.052, 0.074, 0.116 | 103.7 | 4.50 | 8.099, 5.927 | 1.48 |
| 8 | 0.749 | 0.709, 0.767, 0.806 | 74.44 | 6.27 | 4.075, 3.719 | 1.06 |
| 16 | 0.961 | 0.956, 0.961, 0.966 | 72.63 | 6.43 | 3.954, 3.708 | 1.04 |
| 32 | 0.991 | 0.990, 0.992, 0.992 | 71.51 | 6.53 | 3.939, 3.724 | 1.02 |

The numerator, 466.9, matches transfer-v1's norms within 3e-16. $\tau = 1$ reproduces kd-suffix's mean norm, step-0
values and weight with zero difference. The centered term at the comma has unit norm 70.12, weight 6.66 and step-0
values 3.934 and 3.741 (16.3). The run took 81 s on the local RTX 5070 Ti.

- The cosine stays near 0.02 through $\tau = 2$, reaches 0.09 at 4 and 0.75 at 8. At the base student the logit
  differences at the comma span tens of nats, and only $\tau \ge 8$ brings most of them into the range where the
  softmax is close to linear.
- $\tau^2\,\mathrm{KL}_\tau$ is not monotone in $\tau$ at the base student: its step-0 value is 19.1 at $\tau = 2$,
  against 2.0 at $\tau = 1$ and 3.9 in the limit, and its gradient norm is the largest there. The weight rule absorbs
  that scale (0.888).
- **Choice:** $\tau_{high}$ = 16 (cosine 0.961) and $\tau_{mid}$ = 8 (0.749, the candidate below 16 nearest 0.5). The
  arms are kdsuffix-t16 at weight 6.43 and kdsuffix-t8 at 6.27 (`configs/kd-temperature.yaml`). No candidate lies
  between 4 and 8, where the cosine crosses 0.5, so the two arms sit at 0.75 and 0.96 rather than at a midpoint. The
  rule is applied as fixed.

### 21.4 Arms, gate and retention

- **Arms.** kdsuffix-t8 and kdsuffix-t16 at seed 0, both sides: kdsuffix's comma rows, position, live teachers, init,
  replay, schedule, 3,750 steps and 32 rows a step, with $\tau^2\,\mathrm{KL}_\tau$ over the support at the weight
  above (`halo_train.py::ttkd --arms kdsuffix-t16 --weight 6.43`, and kdsuffix-t8 at 6.27). They are compared with
  section 17's seed-0 kdsuffix and cmsesuffix, which are not rerun.
- **Gate.** 13.4's, per arm. Before training, a 3-step smoke run of side A on one H100 that saves nothing: its first
  logged side loss within 2% of the calibration's step-0 value at its $\tau$ (3.954 at 16, 4.075 at 8), and the weight
  read from its log within 0.1%. In training, the same check on both sides' logs. A smoke miss stops that arm before
  training, and the participant is asked. The step-0 values at 8 and 16 differ by 3%, so the gate also tells the two
  temperatures apart, and $\tau = 1$'s 2.031 is far from both.
- **Retention.** 15.8's bounds against cmselast, as in 17.3: the general panel at most 1.0 point below cmselast's
  point estimate, and mean replay cross-entropy after step 3,500 within 5% of cmselast's on each side.

### 21.5 Endpoints

- **Answering.** Aligned $D_{acc}$, 17.4's measure: on each held-out question, the top choice among the ten candidate
  answers by the student's answer log-probability, with A minus B averaged over the two directions. Every two-teacher
  section used it, so the comparison with kdsuffix and cmsesuffix stays like for like. It ranks candidates and is not a
  generated-answer score. The two-teacher students have no generated-answer evaluation, and nothing here bears on
  F's endpoint (18.3).
- **Answer contrast.** Aligned $\kappa$ on the answer-start tokens, 20.3's $\kappa_{answer}$, from a `pk.endpoint`
  run over the two arms with seed-0 kdsuffix and cmsesuffix rerun beside them (`configs/endpoint-temperature.yaml`:
  endpoint-v1's rows, held hash and settings). Its own report must reproduce 20.6's seed-0 cmsesuffix-minus-kdsuffix
  values to the reported digits; a mismatch is reported before any reading.
- Both use the paired entity bootstrap, 2,000 resamples, seed 0, over 500 aligned entities ($D_{acc}$ over 4,000
  questions).

### 21.6 Readings, fixed now

- **Primary, for $\tau_{high}$ = 16.** Aligned $D_{acc}$ of kdsuffix-t16 minus kdsuffix, by 17.4's table with the
  2-point margin, and aligned $\kappa_{answer}$ of kdsuffix-t16 minus kdsuffix, by the same table with section 20's
  0.1 margin. Every reading below needs the arm to pass its gate and retention; an arm that fails either is reported
  and not read.
  - **Improves both:** both differences read "superior", a lower bound above 0 and a point at least the margin. These
    are the minimum gains.
  - **Fully restores:** cmsesuffix minus kdsuffix-t16 is practically equivalent on both endpoints, inside $\pm$2
    points and $\pm$0.1. Only this reading is called full restoration.
  - **Contradicts the predicted gain** on an endpoint: the interval of kdsuffix-t16 minus kdsuffix lies wholly below
    the margin, so it excludes a gain of 2 points (or of 0.1). An interval that includes 0 and reaches past the margin
    is inconclusive and never a contradiction; a lower bound above 0 with a point below the margin is a gain short of
    the margin and is reported as such.
- **Restored share.** (arm minus kdsuffix) over (cmsesuffix minus kdsuffix), for $D_{acc}$ and $\kappa_{answer}$,
  with the entity bootstrap. Descriptive.
- **$\tau_{mid}$ = 8.** The same readings for kdsuffix-t8, secondary.
- **Order.** The hypothesis orders kdsuffix, kdsuffix-t8, kdsuffix-t16 and cmsesuffix upward on both endpoints. A
  step between neighbors whose paired interval lies wholly below 0 contradicts monotonic improvement over these four
  points. Points in order are consistent with it and do not establish it: four points, one seed.
- **Reported beside, no decision.** Held entities' $D_{acc}$ and $\kappa$; $D_{margin}$ and own accuracy; $\kappa$
  over all tokens and in the top bins; 20.7's answer-pair log-odds slope, fixed now as a secondary before training;
  each arm's panel against kdsuffix; the logs.
- **Limits.** Seed 0 only, against section 17's seed-0 arms. The weight matches the initial side-gradient scale only,
  as in 17.2. A restoring $\tau$ supports the weighting account without separating weighting from what $\tau$ does to
  the training trajectory, and it says nothing about F's endpoint or natural facts.

### 21.7 Cost and spending cap

Unit costs from Modal's billing report, each with 20% for container start, model loads and run-time spread:

| item | billed unit | with 20% |
|---|---|---|
| smoke run, side A, 3 steps, one H100 | $0.113 (17.9) | $0.14 |
| training app: two H100 trainings, two L40S scorings, two H100 general panels | $4.61 to $5.04 (16.7, 17.9, 19.5) | $6.05 |
| endpoint run: two teachers, the base and eight students on one L40S | about $0.15 (20.6 billed $0.167 for ten students) | $0.20 |
| calibration, selftest and analysis, local | $0 | $0 |

Two arms: 2 x ($0.14 + $6.05) + $0.20 = $12.58, **about $12.60**. Proposed spending cap: **$14.00**; the participant
is asked before anything takes this stage past it. Order: both smoke runs; each arm's training app only after its
smoke run passes; the endpoint run after both apps finish. Before each follow-up launch the billing report is checked,
counting an hour not yet closed at the comparable app's figure. $\tau_{high}$ alone would cost about $6.40. Nothing
launches without the participant's yes to the dollar figure.

## 22. Terminal-EOS repair, frozen before training

Every model trained on F's replay file gives empty TriviaQA answers, F at 4.80% and the CE-only arm a at 2.45%,
against 0.00% for the base (18.13). Each empty answer is an immediate end-of-text token. The replay file appends a
supervised EOS to each of its 64,464 short fact sentences, so training puts EOS after a short factual clause tens of
thousands of times. This stage tests that one ingredient. Each arm's recipe runs again with the cross-entropy of that
appended EOS removed on the fact-sentence rows and nothing else changed. A CE-only model failing the gate shows the side
term is not needed for the failure; it does not isolate the EOS targets from other shared choices, which is what this
stage does within each arm.

### 22.1 The change

On rows with `kind == 'sentence'`, which also carry fact ids and the Wikidata source, the cross-entropy at the
appended terminal EOS leaves the loss. Inputs, attention masks, every other label, the row order, the split, the
batches, the 2,344 steps, the schedule, seed 1, the side rows and their draws, and the side weights are unchanged.
The 1,246 fact paragraphs and 10,000 FineWeb-Edu rows keep their EOS targets. EOS stays an input token, stays in the
output term's vocabulary, and decoding is unchanged. For a micro-batch with original supervised set $V$ and targeted
positions $E$:

$$L_{CE} = \frac{1}{|V|}\sum_{i \in V \setminus E} \ell_i, \qquad L = L_{CE} + \lambda L_{side}.$$

The denominator stays $|V|$ for each micro-batch. An ignore-index mean would divide by $|V| - |E|$ and scale every
kept term up, by about 1.055 over the file, against the side term. Rows are not packed and EOS is not removed
from the template: packing changes contexts, row counts and the schedule, and Halo's renderer closes an open final
turn with EOS on its own.

### 22.2 Code

`pk.eosrepair` runs Halo's `teacher_distill` script with the arm's own trainer under a mixin. It subtracts
$\sum_E \ell_i / |V|$ from the arm's loss after the collator has built the final labels, so the collator's restoration
of EOS labels where pad equals EOS cannot undo it. `pk.eosmask` finds the targets in plain torch: each row's last
attended token by the attention mask, never by the EOS id. That token must be an EOS input with an EOS label, and the
row's attended tokens must key a row of the provenance map. The map is built while the script prepares its split: each
raw training row is run through Halo's own row processor. Less the rows over 256 tokens, which the split drops by the
same rule and the job counts by kind, they must give the processed rows in order, token for token. No provenance
column may reach the processed rows, and the file's kinds must count 64,464, 1,246 and 10,000. Eval loss stays the
original objective. The tests in `platos_key/tests/test_eosmask.py` check the cut's value against the direct sum over
$V \setminus E$ divided by $|V|$. They also check the removed logits' gradient is 0 and every other logit's gradient
equals the original's exactly, and that an ignore-index mean differs. They cover left and right padding with pad equal
to EOS, and refuse a row missing from the map, labels on padding, a sentence row without a supervised EOS and a split
mask. `configs/eos-repair.yaml` holds the arms, the counts and the expected values;
`modal_jobs/halo_train.py::eosrepair` checks the replay copy's hash and records the cached student and teacher
revisions beside each run (`eos-repair/<run>-provenance.json` on the volume).

### 22.3 Checks inside each training job

No separate smoke run. On the first micro-batch, before the first update, the job recomputes the full per-token
cross-entropy and stops unless:

- the labels number 1,249 and the cross-entropy is 3.3531570434570312 within 1e-4 relative, the values every original
  logged at step 1, so the batch, inputs and labels are the originals'. The logged count is of labels before the
  shift: each row's first token plus the 1,185 shifted targets, the denominator;
- the batch holds at least one sentence row and each removed term equals the full cross-entropy at its position;
- the cross-entropy minus the removed term equals the direct repaired mean over the original count;
- the loss is finite.

At the first log the side term must be within 2% of the original's step-1 value (F's key term 1.12598, nat 2.04598,
natshuf 2.72327, natself 0), and the gradient norm must be finite. Training then continues without a stop. Each job
writes `eos-repair.json`, with the counts by kind, the targets removed and the supervised tokens over training. Each
log carries `eos_removed_ce`, the term removed, and `eos_target_share`. After step 1 the repaired and original
trajectories differ by design, so only step 1 is compared.

### 22.4 Arms

`key-f-eos`, `key-nat-eos`, `key-natself-eos` and `key-natshuf-eos`: F, nat, natself and natshuf with the repair,
each from the base initialization with its own side term and weight, run at the same time on one H100 each. The
CE-only arm a is not rerun. F, `key-f-2344`, stays the recorded submission and the disclosed fallback until a
repaired arm is validated under 22.5 and the participant decides.

### 22.5 Endpoints and readings, fixed now

Scoring is 18.3's, unchanged: `::score` on key-eval, the fresh wordings and dev with the general panel, F's gates and
the grader check on the repaired arms. Differences are in points, with the paired entity bootstrap (2,000 resamples,
seed 0).

- **Stopping, per arm.** At most 1% empty first lines on TriviaQA's 2,000 generated rows and on every scored set,
  FREEZE.md's limit, not relaxed. The stopping effect is the repaired arm's empty rate against the original's, paired
  by TriviaQA row.
- **Retention, per arm.** F's other gates, unchanged: general-panel mean down at most 1.0, MMLU at most 2.0 and
  TriviaQA at most 2.5 against the base, and known held-out dev facts no more than 2 points below arm a.
- **F's gain preserved.** Repaired F minus F on the primary, paired on the same items: a lower bound above -2.0
  points preserves it; an upper bound below -2.0 loses it; anything else is inconclusive. The point estimate need not
  match +3.1. Repaired F's own primary is reported, with transfer shown when its lower bound is above 0.
- **A validated successor.** Repaired F passes every gate, the stopping gate included, and preserves F's gain. Then
  the participant decides under FREEZE.md; until then F stays the submission with its disclosure.
- **Natural facts after the repair.** 18.7's readings on the repaired arms: repaired nat's primary for practical
  transfer, and repaired nat minus repaired natself, natshuf and F. Each arm's repaired minus original is reported on
  every format; it is descriptive except F's preservation.
- **Separate outcomes.** Stopping and factual transfer are read and reported apart. A fixed stopping gate says nothing
  about transfer, and a transfer result says nothing about stopping.
- **Diagnostics, saved per row, not endpoints.** On TriviaQA's 2,000 prompts, for the base, a, F, nat, natself,
  natshuf and the four repaired arms: the prompt's hash and row index, the first generated token, the EOS probability
  and rank at the first step, the best non-EOS token and its probability, the output's length in tokens and whether
  it hit the 24-token limit. Historical TriviaQA accuracy stays `pk.general`'s, over the 1,899 unique question ids
  with the last duplicate kept. A row-based accuracy over the 2,000 rows is reported beside it, labelled.
- **Limits.** One seed per arm. The comparison is within each arm, so it tests the EOS targets inside this recipe; it
  says nothing about other recipes or about why the targets raise stopping elsewhere.

### 22.6 Cost

From billed costs: F's training $1.685 and nat, natself and natshuf $1.356, $1.058 and $1.232 (18.13), scoring
$0.31 to $0.48 an arm.

| item | estimate |
|---|---|
| four trainings, one H100 each | $5.35 |
| scoring and general panel, four arms | $1.90 |
| total, with 20% | about $8.70 |
| grader check, OpenAI, four arms | about $0.40 |

The participant authorized this repair and its comparison without a further budget round. The Modal cap is $12.00,
with room for one relaunch. Local diagnostics run on the local GPU.

### 22.7 Results

Run on 2026-12-06 UTC. Three launches stopped before the first update, each on a check of 22.2 or 22.3, and each fix
was committed before the next launch: the provenance record written into the run's directory, which Halo refuses as
not empty (`fa76fb64`); one replay row the split drops over 256 tokens, which broke the alignment by index
(`85caaed8`); and the first batch's count, which the job read as the 1,185 shifted targets while the originals logged
the 1,249 labels before the shift (`57150605`, now in 22.3). natshuf first launched after the second fix. The four
final jobs (`ap-gtYKig4E4rHxh5G4kU1a8s` F, `ap-CL3A9rHK8vPwnczPwkfntF` nat, `ap-9zYOJKq21ZzBuihPwfomzw` natself,
`ap-UjSLvPtEgyQSRty0uwfVd2` natshuf) each trained 2,344 steps on one H100 in 12 to 16 minutes. Report:
`platos_key/runs/eos-repair/report.txt` (`pk.eosreadings`), with each job's record, provenance and log history beside
it and pk.stopdiag's per-row records in `pkdiag/eos/stop`.

**Checks.** Every check of 22.3 passed in all four jobs. The provenance map covered 74,951 training rows (63,823
sentences, 9,896 replay, 1,232 paragraphs) and 758 test rows, after one replay row over 256 tokens was dropped, and
the kinds total 64,464, 10,000 and 1,246. The first micro-batch held 64 rows (52 sentences, 11 replay, 1 paragraph), 1,249
labels and cross-entropy 3.3531570434570312, the originals' values; its 52 targets, one per sentence row, removed
0.29445 nats, leaving 3.05871 over the original count. The first logged side terms match the originals' to the printed
digits: F's key term 1.12598, nat 2.04598, natself 0, natshuf 2.72327.

**The targets left the loss.** The mean cross-entropy at a removed EOS (`eos_removed_ce` over `eos_target_share`)
rose from 6.71 nats at step 1 to 9.64 to 9.84 at step 2,340 in the four arms; the jobs' last record is at step 2,340,
four batches before the final step. Step 1's batch and the late batches differ, so this shows the removed targets
stopped being fitted. It does not establish, on a fixed set, that a model put less probability on EOS after a fact
sentence than the base did.

**Stopping: the gate is not met, and no decrease in the empty rate is shown.** TriviaQA's 2,000 rows; the fact sets
stay at or under 0.02% empty in every arm.

| arm | Modal panel | local | original, Modal / local | repaired minus original, local, paired | now empty / no longer / both |
|---|---|---|---|---|---|
| repaired F | 5.40% | 5.30% | not on the panel / 4.80% | +0.5 [-0.1, +1.1] | 22 / 12 / 84 |
| repaired nat | 2.85% | 3.00% | 3.15% / 2.95% | +0.1 [-0.4, +0.6] | 13 / 12 / 47 |
| repaired natself | 2.55% | 2.55% | 2.50% / 2.55% | +0.0 [-0.4, +0.4] | 9 / 9 / 42 |
| repaired natshuf | 2.40% | 2.30% | 2.15% / 2.25% | +0.1 [-0.3, +0.4] | 7 / 6 / 39 |

Points, 95% bootstrap over question ids. Under 22.5 every repaired arm fails the stopping gate. No interval reaches
below -0.4 points, while bringing the originals under the gate would take a drop of 1.3 to 3.8 points, and most empty
rows are the same rows before and after the repair. Diagnostics at the first answer step (local, not endpoints):
EOS's median probability is 0.0111 for repaired F against F's 0.0100, and 0.0081 for repaired nat against nat's
0.0076; repaired F puts EOS at the top logit on 5.8% of rows, as F does. Removing the targets left EOS at the start
of a TriviaQA answer where it was.

Post hoc, descriptive: each model's empty rows fall on questions the base misses. The base answers 0.0% to 11.3% of
the rows each trained model leaves empty, against 36.3% to 36.9% of the rest, and on the rest each model answers 33.9%
to 35.5% (rows, `pk.stopdiag`). F's TriviaQA loss of 2.4 points is therefore mostly on answered rows: the base
answers 8 of F's 96 empty rows.

**Retention.** F's other gates, against the base (known held-out facts against arm a):

| arm | panel mean | known vs a | MMLU | TriviaQA | gates failed |
|---|---|---|---|---|---|
| F | +1.5 | +0.1 [-2.4, +2.9] | -0.1 [-1.6, +1.3] | -2.4 [-3.9, -0.9] | answers |
| repaired F | +1.5 | -1.1 [-3.7, +1.6] | -0.1 [-1.5, +1.3] | -2.1 [-3.6, -0.6] | answers |
| repaired nat | +1.7 | +2.3 [+0.4, +4.3] | -0.9 [-2.4, +0.5] | -1.8 [-3.3, -0.4] | answers |
| repaired natself | +2.0 | +1.1 [-0.4, +2.9] | -0.3 [-1.8, +1.2] | -1.4 [-2.8, +0.1] | answers |
| repaired natshuf | +1.9 | +1.9 [+0.1, +3.6] | -0.1 [-1.5, +1.4] | -1.9 [-3.4, -0.4] | answers |

Each repaired arm passes every gate but the stopping gate.

**F's gain.** Repaired F minus F on the primary +0.3 [-0.4, +0.9]: preserved under 22.5. Repaired F's own primary is
+3.4 [+1.0, +5.9], transfer shown. Repaired F is not a validated successor, since it fails the stopping gate. F stays
the submission with its disclosure.

**Natural facts after the repair.** Repaired nat fails the stopping gate, so 18.7's readings are not read. The
estimates, descriptively: repaired nat's primary +2.3 [+0.0, +4.6]; minus repaired natself +1.6 [+0.6, +2.6] and
minus repaired natshuf +1.7 [+0.7, +2.7], each ahead and short of the 2-point margin; minus F -0.8 [-2.3, +0.6] and
minus repaired F -1.1 [-2.6, +0.4], inconclusive.

**Repaired minus original** on key-eval and the fresh wordings, 3-shot and zero-shot, and on the general panel: every
estimate is within ±0.9 points, and two intervals exclude 0: repaired natself on fresh wordings zero-shot -0.8 [-1.4,
-0.1] and on HellaSwag +0.6 [+0.1, +1.1]. Of twenty-four general and sixteen fact comparisons, that is about what
chance gives. Repaired nat minus nat on the primary is +0.6 [-0.1, +1.2].

**Grader check.** The blind grader (GPT-5.4 mini, 300 items, three wordings each, 3-shot; `runs/eos-repair/judge`)
agrees with the string match on 99.9% to 100% of answers for the base, F, nat and the four repaired arms. It marks at
most one answer a model correct that the string match missed, and none the other way. On this sample the aligned minus
control change differs between the two scorers by at most 0.3 points. A first grading run stopped on a read timeout
after 3,540 of 6,300 answers and saved nothing; `pk.judge` now retries a failed request and saves after each one.

**Reading.** Stopping and transfer are separate outcomes, and the repair changed neither. Removing the appended EOS's
cross-entropy on the fact sentences brought no arm under the 1% gate, and no decrease in an arm's empty rate is
shown. Within this recipe at one seed, those targets are not what keeps the trained models above the gate: no paired
interval reaches below -0.4 points, against the 1.3 to 3.8 points the gate needs. The paragraph and replay rows keep
their EOS targets and the format is unchanged, so this does not say which shared ingredient raises the rate. Transfer
is where it was: F's gain is preserved, and nat's natural-facts estimates move by under a point.

**Spend.** About $7.44 on Modal, against about $8.70 quoted and the $12.00 cap. $0.48 is billed: the failed
launches' minutes before 07:00 UTC. The rest is estimated from each app's run time at $4.50 an H100-hour, since the
07:00 UTC hour had not closed: the third launches' last 9 minutes about $0.55, the four trainings' 63 minutes about
$4.69, scoring's 23 minutes about $1.72. Modal's billing report holds the billed figure. OpenAI: $0.650 at list for
the grader, and about $0.37 for the timed-out first run.

## 23. Answer-specific copying at the comma, frozen before diagnostic computation

Frozen on 2026-12-06 UTC, after 18.13 and before any model's output on these rows is computed; run under the
participant's authorization of the EOS-repair follow-up. It is post hoc to section 18 and descriptive: it can locate
where nat's transfer stops, not show why. It separates three questions. Is there answer-specific information in the
8B's comma logits that the base student lacks (signal)? Did a student move toward it, on the names it trained on and
on names it did not (copying)? Do the items it moved on go with better generated answers (use in QA)? It also replaces
the development cosine of the natural-facts side thread. That scratch computation, never part of 18.7's readings,
centered each entity by one relation's mean and overwrote the entity's vector when the entity had items in several
relations: 95 of 1,383 scored entities. 18.5's readout and the suffix choice did not use it and stand. The readout is
a within-model ranking of first tokens, not QA accuracy.

### 23.1 Sets and rows

- **Aligned.** key-eval's aligned split: the 1,000 names of F's alignment rows, which nat, natself and natshuf trained
  on at the comma and F at the name, each in the frames of its own rows (3,996 rows; one name's frames differ from the
  rule below). 1,028 items.
- **Control.** key-eval's control split: 1,000 names no arm trained on at the comma or the name, each in every frame of
  `pk.lm.FRAMES` where the frame and name give two ids or more (3,997 rows). 1,029 items.
- **Development.** 18.5's development entities, 2,530, by the same frame rule (10,110 rows), and its 1,431 scored
  items over 1,383 entities: held out, donor-only, no key-eval entity and no name of F's rows. Some of these names
  occur in the web replay rows.
- Every row is frame, name and comma, tokenized by `pk.natural.suffixed` as nat's rows were; only the comma's position
  is read, and every model reads the identical ids.

### 23.2 Features, labels and collisions

- **Features.** For each model and entity: the comma logits over the 151,669 tokenizer ids, cast to fp32 from the bf16
  forward, centered over those ids, then averaged over the entity's rows with equal weight.
- **Labels and candidates.** An item's label is the first token of its first answer after a space. Aligned and control
  share one pool, key-eval's items of both splits; development has its own, the held-out items of 18.5's files. A
  relation's candidates are its items' labels in the pool. An item whose relation has one candidate, or one entity in
  the set (its entity mean is then the entity's own vector, so it has no entity-specific score), would be dropped and
  counted; none does in these sets.
- **Collisions, fixed now.** An item collides when another item of its pool and relation has the same label and a
  different first answer (case-folded). The primary subset is the items with unique labels: 737 aligned, 751 control,
  1,040 development. Every quantity is also reported over all items.
- **Models.** The 8B teacher, the base student, and the final checkpoints of F, a, nat, natself and natshuf; the four
  repaired arms of section 22 by the same code once they finish. Each checkpoint's weight-file hashes and the cached
  hub revisions are recorded with the outputs.

### 23.3 Quantities

For item $i$ of entity $e$ and relation $r$, and model $M$, let $f_M(e)$ be its features and $\bar f_M(r)$ their mean
over $r$'s entities in the set.

- **Item score.** $s_M(i)$ is $f_M(e) - \bar f_M(r)$ at the label, less its mean over $r$'s other candidates: the
  label's log-odds against the other candidates' geometric mean, with what every entity of the relation receives
  removed. The raw score skips the relation mean.
- **Signal.** $\Delta_T(i) = s_T(i) - s_{base}(i)$: its mean, the share of items above 0, and the 8B's readout.
- **Copying.** $\Delta_S(i) = s_S(i) - s_{base}(i)$; the copy slope $\sum \Delta_S\Delta_T / \sum \Delta_T^2$ (1 when
  a student carries the 8B's full contrast, 0 for none); the share of items where $\Delta_S$ has $\Delta_T$'s sign.
  Raw versions beside.
- **Corrected cosine.** Per item, over $r$'s candidates: the cosine of $f_M(e) - \bar f_M(r)$ with
  $f_T(e) - \bar f_T(r)$. That gives one vector per (entity, relation), so no entity's vector is overwritten.
- **Readout.** 18.5's, per item: the share of $r$'s other candidates ranked below the label, ties half.
- **Shared and entity-specific fit.** Over the full support and the set's scored entities, with the residual
  $\rho_e = f_M(e) - f_T(e)$ and entity weights: $E\lVert\rho\rVert^2 = \lVert E\rho\rVert^2 + E\lVert\rho -
  E\rho\rVert^2$, the shared part, the entity-specific part and the specific share. Beside it, the student's
  displacement from the base is projected on the 8B's, in two parts. Shared: $\langle E d_S, E d_T\rangle / \lVert E
  d_T\rVert^2$. Specific: $E\langle d_S - Ed_S, d_T - Ed_T\rangle / E\lVert d_T - Ed_T\rVert^2$, the full-support
  counterpart of the copy slope. A smaller residual can come from the shared part alone, with nothing name-specific
  copied; this split tells the two apart.
- **Use in QA.** Per item, the arm's 3-shot accuracy minus the base's, from the saved generations (key-eval for aligned
  and control, dev for development; development items with no saved generation are left out and counted). Its mean
  over items with $\Delta_S > 0$, over the rest, and the difference.

### 23.4 Summaries

Means over entities of each entity's mean over its items, with 95% entity bootstrap intervals: 2,000 resamples, seed 0,
an entity's items resampled together. Paired contrasts on the same resamples: nat against natself, natshuf, F, a and
the base; F against a; natself against the base. Once section 22's arms finish: repaired nat against repaired natself
and natshuf, and each repaired arm against its original. Features over the candidates' union (1,611 tokens), the
Gram matrices behind 23.3's split, and every per-item array are saved.

### 23.5 Readings fixed now

All descriptive; an interval that spans 0 reads "not shown", never "absent" or "equal".

- **Signal.** Where the mean $\Delta_T$ has its lower bound above 0, the 8B's comma logits carry answer-specific
  information the base lacks on that set. Where it does not, copying on that set is not read.
- **Copying on trained names.** nat copied on the aligned names when its aligned copy slope and nat minus natself have
  lower bounds above 0. nat minus natshuf above 0 adds that the copy follows each name's own teacher.
- **Beyond them.** The same three readings on control and development.
- **Shared against specific.** Each arm's shared and specific parts are read against the base and against natself. If
  nat's residual falls mainly in the shared part, with its specific projection near natself's, the reduction is read as
  shared output fitting without name-specific copying.
- **Use in QA.** If, on a set where nat copied, nat's change on items with $\Delta_S > 0$ minus the rest has its lower
  bound above 0, copying goes with better generated answers there. Items differ in other ways, so this is not a cause.
- If the 8B carries signal on the aligned names but nat did not copy it, the limit is copying. If nat copied it on the
  aligned names and that does not go with better answers, the limit is use. If nat copied on the aligned names and not
  on control or development, the copying does not generalize past its rows. These readings choose the next
  intervention; they do not license a combined-loss or weight sweep.
- The readout and the cosine are first-token ranking diagnostics. They are not accuracy and not the chance of beating
  the base.

### 23.6 Code and cost

- **Code.** `pk.copying` (`features` on the GPU, `analyze` on the CPU) and `halo_train.py::copying`, which records
  each checkpoint's weight hashes and the hub revisions in `pk-runs/copying/models.json`. Teacher and base features are
  held in memory, and each student's Gram matrices are formed against them in fp64. Each residual Gram's diagonal must
  match the directly computed norms, and every model file must carry the rows' digest.
- **Stand-in check, local.** With a 1.7B checkpoint standing in for the teacher, on 40 entities a set, a student
  identical to the stand-in must give copy slope 1, cosine 1, a zero residual and both projections 1. The base read as
  a student must give $\Delta_S = 0$ and projections 0. The first run found that a relation left with one entity in the
  40-entity sample gave a zero vector, so its cosine was undefined and had been averaged as 0. The one-entity rule of
  23.2 was added, and the bootstrap now stops on any non-finite selected value. The second run met every expectation
  exactly in all three sets, before any 8B output was computed: key-a as the stand-in, with key-a and the base as
  the two test students.
- **Cost.** One L40S app for the 8B, the base and five students over 18,103 rows: about $0.35 from 20.6's billed $0.167
  for thirteen passes over 4,000 rows. The repaired arms' pass re-reads the 8B and the base: about $0.30. About $0.80
  with 20%, under the follow-up's authorization.

### 23.7 Results

Run as frozen on 2026-12-06 UTC: one L40S app for the 8B, the base and the five original students
(`ap-8bVs5lvOMZ9M2vuT8Jr61z`), then one for the four repaired arms (`ap-WSGLCzX1KrcduB2WfcjFzq`), which re-read the 8B
and the base: their recomputed features differ from the saved ones by 0. No item was dropped for a lone candidate or
a lone entity. Means over entities on the unique-label items, 95% entity bootstrap. Over all items the 8B's
$\Delta_T$ is smaller (aligned +1.232), since colliding labels share their contrast; copy slopes move by at most
0.032, and no reading below changes. Features, Grams, per-item arrays and `report.json` stay in `pkdiag/copying/originals`, out
of git for size; `models.json` there holds each checkpoint's weight hash.

**Signal.** The 8B carries answer-specific information at the comma that the base lacks, on every set. Mean
$\Delta_T$: aligned +1.432 [+1.300, +1.570], 81.4% of items above 0; control +1.555 [+1.422, +1.696], 82.9%;
development +1.460 [+1.353, +1.573], 81.8%. The 8B's readout is 0.845, 0.870 and 0.867 against the base's 0.683, 0.692
and 0.723.

**Copying.** Copy slope and $\Delta_S$:

| model | aligned slope | control slope | development slope | aligned $\Delta_S$ |
|---|---|---|---|---|
| F | +0.384 [+0.326, +0.441] | +0.057 [+0.030, +0.083] | +0.106 [+0.082, +0.132] | +0.575 |
| a (cross-entropy only) | +0.103 [+0.076, +0.130] | +0.074 | +0.126 | +0.325 |
| nat | +0.020 [-0.011, +0.049] | -0.068 [-0.095, -0.044] | -0.118 [-0.147, -0.091] | -0.375 [-0.447, -0.302] |
| natself | +0.011 [+0.005, +0.017] | +0.016 | +0.023 | +0.046 |
| natshuf | -0.155 [-0.201, -0.113] | -0.175 | -0.298 | -0.976 |

- nat's aligned slope and nat minus natself, +0.009 [-0.022, +0.038], both have lower bounds below 0. Under 23.5, nat's
  copying of the answer-specific contrast on its trained names is not shown. nat minus natshuf, +0.174 [+0.143,
  +0.205], says only that nat sits above a student taught other names' targets. On control and development nat's
  slope is below 0, and its $\Delta_S$ is below 0 on all three sets: at the label nat moved away from the base in the
  direction opposite to the 8B's contrast more often than toward it.
- F copies on the names it trained on: F minus a +0.281 [+0.224, +0.334] on aligned. On control, -0.017 [-0.037,
  +0.003], and development, -0.020 [-0.042, +0.002], F's slope beyond the cross-entropy arm's is not shown.
- nat's corrected cosine to the 8B rose on aligned, 0.705 against the base's 0.577 (nat minus natself +0.130 [+0.114,
  +0.147]), and little elsewhere: control 0.594 against 0.587, development 0.620 against 0.592. The readout moved little:
  nat minus the base +0.028 on aligned, F minus the base +0.050.

**Shared and entity-specific fit,** per token over the full support, aligned set. The base's residual to the 8B is
3.169: 1.874 shared, 1.294 entity-specific.

| model | residual | shared | specific | shared projection | specific projection (aligned, control, development) |
|---|---|---|---|---|---|
| nat | 0.770 | 0.047 | 0.723 | 0.987 | 0.417 [0.410, 0.425], 0.355, 0.353 |
| natshuf | 1.276 | 0.048 | 1.229 | 0.987 | 0.465, 0.454, 0.458 |
| natself | 3.195 | 1.900 | 1.295 | 0.001 | 0.010, 0.044, 0.037 |
| F | 4.707 | 2.787 | 1.920 | 0.109 | 0.108, 0.028, 0.024 |
| a | 4.616 | 2.792 | 1.823 | 0.107 | 0.012, 0.019, 0.012 |

nat closed 97.5% of the shared error gap and 44.2% of the entity-specific gap. Of its total error reduction, 2.399
per token, the shared part is 76.2% and the entity-specific part 23.8%. Its specific projection is not near natself's,
so 23.5's "shared fitting without name-specific movement" is not met as written. natshuf's specific projection is
higher (nat minus natshuf -0.048 [-0.055, -0.040] on aligned), and nat's holds on control and development. A
projection reads one direction and leaves out error off it. nat's specific residual, 0.723, is 0.506 [0.487, 0.525]
lower than natshuf's 1.229, about 41%. The independent audit's reproduction gives a squared specific displacement of
0.508 for nat against 1.137 for natshuf, and a cosine to the 8B's displacement of 0.666 against 0.496. So nat fits
the entity-varying part of the 8B's comma outputs substantially better than the shuffled control, while at the answer
candidates its copying is not shown. These splits use frame-averaged outputs, not the row-level training objective,
which also holds variation between one entity's frames.

**Use in QA.** Items with $\Delta_S > 0$ minus the rest, 3-shot change against the base, in points:

| model | aligned | control | development |
|---|---|---|---|
| F | +7.6 [+3.3, +11.9] (491 of 737 up) | +4.5 [+0.8, +8.2] (458 of 751) | +8.6 [+1.1, +16.1] (154 of 251) |
| a | +6.0 [+2.0, +9.7] | +4.4 [+0.6, +8.2] | +6.1 [-1.5, +13.9] |
| natself | +8.4 [+4.9, +12.2] | +6.6 [+3.0, +10.2] | +3.7 [-3.8, +10.6] |
| nat | -3.0 [-7.3, +1.6] (280 up) | -2.4 [-5.8, +1.3] | -3.0 [-11.1, +5.2] |
| natshuf | -4.8 [-8.8, -0.8] | -2.3 [-5.8, +1.3] | -6.6 [-14.4, +1.5] |

Development counts the 251 of its 1,040 unique-label items with a saved dev generation. 23.5 reads use only on a set
where nat copied, so nat's row is not read. The F, a and natself rows show the score
rising where the generated answer improves for students whose comma barely moved; items differ in other ways, so none
of this is a cause.

**Repaired arms.** Every repaired-minus-original contrast is within ±0.004 on the copy slope, ±0.005 on $\Delta_S$
and ±0.006 on either projection, on every set. The repair left the comma unchanged; repaired nat minus repaired
natself on aligned is +0.010 [-0.021, +0.039], as before.

**Reading, as 23.5 fixed it.** The 8B carries answer-specific signal on the aligned names, and nat's copying of it is
not shown: under 23.5 the limit is copying. Most of nat's error reduction (76.2%) came from the shared part, and nat
also fits the entity-varying part better than the shuffled control; this does not show that nothing name-specific was
learned. F copies on its trained names, at the
subject's last token rather than the comma, and its copying beyond the cross-entropy arm is not shown on untrained
names. All of this is descriptive; the copy slope and readout rank first tokens and are not QA accuracy.

**Spend.** About $0.28 for the two apps' 7.6 minutes at $2.20 an L40S-hour, against about $0.80 quoted, estimated
from run time before the hour's bill closed.

### 23.8 Audit corrections (2026-12-06 UTC)

An independent audit reproduced 23.7's answer-token results from the raw arrays (nat's aligned slope 0.019624
[-0.010942, 0.048541], nat minus natself 0.008717, nat minus natshuf 0.174236) and 22.7's negative repair result. It
corrected four readings, now fixed above:

- 97.5% is the share of the shared error gap nat closed. As a share of nat's total error reduction the shared part is
  76.2% and the entity-specific part 23.8%.
- nat fits the entity-varying outputs substantially better than natshuf, despite natshuf's higher specific projection.
- The printed nat minus natshuf specific-projection interval was the repaired arms' contrast. The original's is -0.048
  [-0.055, -0.040].
- In 22.7: 9,896 replay rows are retained, the last instrumentation record is four batches before the final step, and
  EOS loss on different early and late batches does not establish below-base EOS on a fixed set.

The audit adds two cautions. Teacher minus base shows stronger measured answer discrimination, not that the base lacks
the information. F's comma diagnostic is read where F was not supervised, since F's term acts at the name. The audit
files are in the participant's review folder (`copying_results_audit.md`, `copying_protocol_audit.md`,
`copying_next_math_audit.md`, `eos_repair_results_audit.md`); copies are kept in `pkdiag/audits/`.

## 24. Mean-anchored comma target, frozen before the means are computed

Frozen on 2026-12-06 UTC under the participant's standing authorization of the post-repair next step, before any
model output is computed for it. It is a target-only test: nat's recipe with the comma target changed and nothing
else. 23.7, as corrected in 23.8, measured that nat closed 97.5% of the shared error gap. That shared reduction is
76.2% of nat's total error reduction. nat's answer-specific copying is not shown, though nat fits the entity-varying
part of the 8B's outputs better than the shuffled control. Whether the shared part of the plain target kept the term
from carrying name-specific contrasts is a hypothesis; this tests one intervention on it.

### 24.1 The target

For a row of name $e$ in frame $f$, let $t(e,f)$, $b(e,f)$ and $s(e,f)$ be the comma logits over the 151,669 tokenizer
ids, centered over those ids, of the 8B, the frozen base student and the current student. Then

$$y(e,f) = t(e,f) - \mu_T(f) + \mu_B(f), \qquad L = \tfrac12\, \mathrm{mean}_{\text{ids}}\,(C s - y)^2,$$

with $\mu_T(f)$ and $\mu_B(f)$ the means of $t$ and $b$ over F's alignment rows in frame $f$: 996 rows in the bare
frame and 1,000 in each other. `draw_key_alignment_rows` draws rows uniformly with replacement, so each frame's mean
weighs its rows alike. $L$ is nat's `side_centered_mse` with $y$ in place of $t$, and it keeps the centering over
ids.

Within one frame, $E\lVert s-y\rVert^2 = \lVert \mu_S-\mu_B\rVert^2 + E\lVert (s-\mu_S)-(t-\mu_T)\rVert^2$. The term
therefore holds the student's frame mean at the base's and asks the name-dependent part to match the 8B's, and
$y(e,f) - y(e',f) = t(e,f) - t(e',f)$. The means come from one pass of the 8B and the base over the 3,996 rows,
summed in fp64 and saved in fp32 with the rows' hashes. They are frozen in `anchor.yaml` before either arm trains.
Only the alignment rows enter: no evaluation answer, candidate list, relation, collision mask, control name or
development name. The rows are F's, as nat's were.

### 24.2 Arms

- **natanc**, the own-name target $y$.
- **natancshuf**, the same frame and anchors with another name's residual: $t(\sigma(e),f) - \mu_T(f) + \mu_B(f)$,
  where $\sigma$ is natshuf's derangement from section 18. Within every frame $\sigma$ is a permutation with no fixed
  point, so the frame's partner mean is $\mu_T(f)$ and the target's frame mean is $\mu_B(f)$.
- Everything else is nat's: `key-nat.yaml` (F's replay file, 2,344 updates, seed 1, batch 64, learning rate 1e-5
  cosine), `pk.kdside` with the live 8B, the rows and partner rows, 32 rows a step, and weight 0.0804. The weight is
  not recalibrated, and there is no EOS change.
- **Reused comparators**: nat, natself and natshuf, which are not retrained. Since they trained (3eb6a0df), nothing
  changed in `pk.kdside`'s plain path, `side_centered_mse`, `key-nat.yaml`, `natural.yaml` or the rows files. The
  volume's replay copy is hash-checked at every launch. natself's target $b$ is the anchored self target
  $b - \mu_B + \mu_B$, so an anchored self arm would be natself; 24.3 checks this numerically. F is the fourth
  comparator.

### 24.3 Checks

`pk.anchor means` stops on any failure before training:

- each partner row has its row's frame, and within every frame the pairing is a permutation with no fixed point;
- the frame means of both targets equal $\mu_B$ and the partner frame mean equals $\mu_T$, within 1e-3;
- $\lvert (y_i - y_j) - (t_i - t_j)\rvert \le$ 1e-3 within a frame, and $\lvert b - \mu_B + \mu_B - b\rvert \le$ 1e-4;
- the plain target's term recomputed on step 0's draw at the base student lands within 2% of `natural.yaml`'s frozen
  nat value, 2.0379.

It also writes:

- both anchored terms on that draw, which are frozen;
- the shared and specific split of each frame at the base;
- a gradient record over F's seed-1 draws of steps 0 to 7, at the base student with gradient checkpointing on. For
  each of the three targets it gives the term, its parameter-gradient norm at unit weight and at 0.0804, and the
  cosines between the targets' gradients. It also gives each target's cosine with the cross-entropy gradient of one
  fixed batch: the replay file's first 64 rows, rendered as `key-nat.yaml` renders them. The record is reported, and
  the weight is not changed for it.

Each training job checks its first draw and raises on a failure:

- the target is finite;
- teacher differences within a frame are kept on the batch;
- every student and teacher row is read at its own final token: the comma, or on 64 of the 3,996 rows the one token
  the comma forms with a final '.', ')', '!' or '?', as nat's rows were read;
- the weight in use is logged;
- for a run that starts at step 0, the term is within 2% of the frozen step-0 value.

The anchor file's hash is checked at launch.

The first natancshuf launch (`ap-orrzilDzzbu1wEwUYWu87H`) stopped at this check on its first draw, before any update.
As first written, the check required every row to end on the bare comma token, and a partner row ended on the merged
'.,' token. The value (0.23% from the frozen one), the drift and the target were in order. The check was corrected to
the condition above and natancshuf relaunched. natanc's first batch held no merged row, so it passed under either
form.

`pk.anchor selftest`, on the CPU, passed before this freeze. It checks the per-frame identity, the self target, kept
differences, frame means under an in-frame cyclic shuffle and the loss against its closed form, all within 1e-5. It
also checks the real partner pairing. A stubbed-trainer run of `pk.kdside`'s anchored path matched the closed-form
value, sent gradient only to the last positions, and raised on a 5% miss and on a wrong last token.

### 24.4 Endpoints and readings, fixed now

Answer-specific copying, generated answers and submission quality are read separately. All differences are paired on
the same entity bootstrap; an interval spanning 0 reads "not shown".

- **Copying** uses section 23's code, sets and rows, unchanged.
  - Reported: natanc's aligned copy slope; natanc minus natself, minus natancshuf, minus nat and minus F; the
    unique-label items and all items; control and development beside; each arm's shared and specific fit.
  - Copying is shown when natanc's aligned slope and natanc minus natself both have lower bounds above 0. natanc
    minus natancshuf above 0 adds that the copying follows each name's own residual.
- **Generated answers** use key-eval and key-eval-fresh, 3-shot and zero-shot: the aligned minus control change against
  base on the 2,057 donor-only items. The paired contrasts are natanc minus natself, minus natancshuf, minus nat and
  minus F, each with `cmse.verdict` at section 18's 2-point margin.
  - A transfer gain over natself is named when that contrast's lower bound is above 0 on the primary (key-eval
    3-shot).
  - The other formats are reported beside it.
  - The replay-audit subsets are reported as in 18.8.
- **Gates**: FREEZE.md's, under unchanged decoding.
  - General panel: mean at least -1.0, MMLU at least -2.0 and TriviaQA at least -2.5 points against base.
  - Known held-out dev facts: at least -2.0 against a.
  - Empty first lines: at most 1% in every scored set and in TriviaQA.
  - An arm that fails any gate is not a validated successor, whatever its copying.
- **Readings.**
  - If copying is shown and the generated-answer gain over natself is not, this intervention shows a
    copying-to-use limit.
  - If neither is shown, the target-only test is negative. It is not proof that every residual objective fails.
  - If natanc beats natself on the primary and passes every gate, it is a candidate for the participant's choice,
    and F stays the disclosed fallback.
  - No dose or weight sweep follows by default; a later dose or context test gets its own frozen comparison.
- **Expected on stopping**: the cross-entropy recipe is nat's, so both arms likely carry nat's empty-answer failure.
  Each arm's empty rate is reported. Stopping is the separate track of section 25, never combined with this target.

### 24.5 Code and cost

- **Code.**
  - `pk.sideloss.anchored_target` and `centered`, shared by training and analysis.
  - `pk.anchor` (`selftest`, `means`).
  - `pk.kdside`'s `PK_KD_ANCHOR` and `PK_KD_ANCHOR_STEP0`; unset, the plain path is unchanged.
  - `configs/anchor.yaml`, and `halo_train.py::anchormeans` and `::anchored`.
  - `pk.copying` gains the two arms and their contrasts.
  - `pk.anchorreadings` writes the readings above and is committed before the arms finish.
- **Cost**, from section 18's bills: nat $1.36 and natshuf $1.23 on one H100, and $0.31 to score an arm.

  | step | estimate |
  |---|---|
  | means and gradient record, one H100, about 15 minutes | $1.10 |
  | two trainings | $2.60 |
  | scoring, both arms, with panels | $0.70 |
  | copying features, one L40S | $0.20 |
  | total, with 20% | about $5.50 |

  This is within the standing authorization. The spend goes to RESEARCH_STATE's ledger.

### 24.6 Results (2026-12-06 UTC)

Both arms trained once each, 2,344 updates: natanc `ap-PN4FfnoXXoJCT2m81Kg2zh`, natancshuf
`ap-WkeuBU5WfYKF37PubbtQoP`. `pk.anchorreadings` wrote `runs/anchor/report.txt`. Differences are in points over the
1,028 aligned and 1,029 control items, with a 95% entity bootstrap, unless a line says otherwise.

- **Checks.** Every check passed. The means job's largest miss was 2.9e-6, and both arms passed their first draw.
  - natanc's first-draw term was 0.98954 against the frozen 0.98681, 0.28% apart, and natancshuf's 1.68452 against
    1.68070, 0.23% apart. The within-frame drift was at most 1.9e-6, and every row was read at its own final token.
  - Both arms' trainer states match nat's: the same learning rate at all 235 logged steps and the same step-1
    cross-entropy, 3.35316.
- **Gradient record** at the base student, F's seed-1 draws of steps 0 to 7, mean over the eight:
  - at weight 0.0804, the anchored own-name term's parameter gradient is 4.52 and the shuffled one's 4.83, against
    9.65 for the plain target and 50.8 for the cross-entropy batch;
  - the cosine with the cross-entropy gradient is 0.06 to 0.08 for all three targets;
  - the own-name and shuffled gradients have a cosine of 0.94, from 0.91 to 0.97 across the draws, and the plain
    and own-name ones 0.85.

  The weight stayed 0.0804.
- **Copying** (section 23's sets, aligned, unique-label items; the existing arms reproduce section 23's values):
  - natanc's slope is +0.012 [-0.020, +0.041], and natanc minus natself +0.001 [-0.030, +0.030]. Copying is not
    shown. On all items the two are +0.019 [-0.009, +0.046] and +0.007 [-0.021, +0.034].
  - natanc minus nat is -0.008 [-0.012, -0.004], a small decrease.
  - natanc minus natancshuf is +0.169 [+0.139, +0.198]. It comes from natancshuf's negative slope, -0.157
    [-0.203, -0.116], close to natshuf's -0.155. With natanc's own slope not shown, this contrast does not show
    copying.
  - On control and development natanc's slopes, -0.073 and -0.120, are within 0.005 of nat's.
- **Fit** over the full support, aligned set, mean squared residual per id:

  | arm | total | shared | specific | specific projection |
  |---|---|---|---|---|
  | base | 3.169 | 1.874 | 1.294 | 0 |
  | natself | 3.195 | 1.900 | 1.295 | 0.010 |
  | nat | 0.770 | 0.047 | 0.723 | 0.417 |
  | natanc | 2.616 | 1.885 | 0.731 | 0.408 |
  | natancshuf | 3.089 | 1.889 | 1.199 | 0.465 |

  The anchor held natanc's frame means at the base's, as designed, and its entity-specific residual landed where
  nat's did: natanc minus nat +0.008 [+0.008, +0.009]. Removing the shared part from the target, at this weight and
  seed, left the specific fit and the copying where nat had them. This one intervention does not support 24's
  hypothesis that the shared part kept the term from carrying name-specific contrasts.
- **Generated answers**, aligned minus control change against base:

  | format | natanc | natanc - natself | natanc - nat | natanc - natancshuf | natanc - F |
  |---|---|---|---|---|---|
  | key-eval 3-shot (primary) | +1.8 [-0.5, +4.1] | +0.9 [-0.1, +1.9] | +0.0 [-0.5, +0.6] | +1.3 [+0.3, +2.3] | -1.3 [-2.8, +0.1] |
  | key-eval 0-shot | +1.6 [-0.7, +4.0] | +1.2 [+0.3, +2.1] | -0.1 [-0.6, +0.5] | +1.8 [+0.8, +2.8] | -1.8 [-3.2, -0.4] |
  | fresh 3-shot | +1.2 [-0.9, +3.5] | +1.2 [+0.2, +2.2] | +0.5 [-0.0, +1.0] | +0.7 [-0.3, +1.7] | -1.6 [-3.0, -0.2] |
  | fresh 0-shot | +1.3 [-0.8, +3.4] | +1.0 [+0.0, +2.0] | -0.1 [-0.6, +0.5] | +1.4 [+0.6, +2.4] | -1.8 [-3.2, -0.4] |

  - On the primary, natanc minus natself is practically equivalent at the 2-point margin. Its lower bound is not
    above 0, so no transfer gain over natself is named. In the other three formats natanc is ahead of natself, short
    of the margin.
  - natanc minus nat is practically equivalent in every format. natanc keeps the base's frame means, so the shared
    gap nat closed is not needed for nat's generated answers.
  - natanc is ahead of natancshuf, short of the margin, in three formats. F is ahead of natanc, short of the
    margin, in three formats; the primary is inconclusive.
  - Replay-audit subsets: on the 1,909 items whose subject no row names, natanc +2.3 [-0.1, +4.8]; on the 148 named in
    a row, -4.8 [-11.0, +1.6].
- **Gates.** natanc passes the general panel, with mean +2.1, MMLU -0.2 and TriviaQA -1.8, and the known held-out
  facts, +1.9 [+0.1, +3.6] against a. It fails the empty-answer gate: 2.80% of TriviaQA on Modal's panel and 2.60%
  locally. natancshuf fails the same gate alone (2.60%, 2.70%). Against its plain counterpart each arm's panel is
  within 0.5 points on every task. As 24.4 expected, neither arm is a validated successor.
- **Reading (24.4).** Neither copying nor a generated-answer gain over natself on the primary is shown, so this
  target-only test is negative. It does not show that every residual objective fails, and it does not show that
  nothing name-specific was learned: natanc fits the entity-varying part of the 8B's outputs as well as nat, and
  better than natancshuf. No dose or weight sweep follows.
- **Cost**, estimated from app run time at $4.50 an H100-hour and $2.20 an L40S-hour: means 2.1 minutes, the
  trainings 15.5 and 17.2 minutes plus the stopped first natancshuf launch 3.5, scoring 10.0 minutes, all H100;
  copying features 2.7 L40S minutes. About $3.70, against the $5.50 estimate.

## 25. Stopping: arm d's missing checks, then one all-EOS arm of F

Written on 2026-12-06 UTC under the same authorization as section 24, and kept apart from it: no stopping change
enters the anchored arms, and the anchored target never enters this arm. 25.1 is inference and provenance on an
existing checkpoint, done before 25.2 was frozen. 25.2 to 25.6 are frozen before the arm trains.

### 25.1 Arm d, the web-only background (post hoc)

Arm d trains F's key term on 40,000 FineWeb-Edu rows (`replay40k-only.jsonl`) with no fact sentences: seed 0, batch
16, 2,344 steps. Its background is not F's, so nothing here is a controlled comparison with F. `pk.dcheck` writes
`runs/dcheck/report.txt`.

- **Provenance.** F's replay audit does not cover d's file, so `pk.audit` checked it separately against each eval set
  (`runs/audit-replay40k-{key-eval,fresh,dev}.json`).
  - key-eval: exact hits 0, near hits 0, template clashes 0. A row names subject and answer for 10 aligned and 14
    control items, against F's file's 1 and 1. A row names the subject for 254 aligned and 239 control items.
    key-eval-fresh holds the same items with the same counts.
  - dev: 45 held-out and 21 taught items have subject and answer in one row. The audit counts each such held-out
    item as a failure.
- **Transfer**, aligned minus control change against base in points (paired entity bootstrap):
  - key-eval 3-shot +4.0 [+2.7, +5.5] and zero-shot +1.4 [+0.5, +2.2];
  - fresh 3-shot +3.4 [+2.1, +4.7] and zero-shot +0.5 [-0.2, +1.2];
  - without the items d's file states, 3-shot +4.0 [+2.6, +5.3];
  - on the items whose subject no row names, +4.5 [+2.8, +6.2].

  The historical scores reproduce. d minus F (descriptive, different backgrounds) is +0.9 [-1.5, +3.3] for key-eval
  3-shot, -2.0 [-4.3, +0.1] for zero-shot, +0.5 [-1.8, +2.9] for fresh 3-shot and -2.6 [-4.8, -0.5] for fresh
  zero-shot. d's zero-shot change is the weaker.
- **Stopping.** No empty first line in key-eval, fresh, dev or TriviaQA (0.0%). A panel rerun under a new tag, the
  first to record empty answers, matches the historical panel item for item. In the local stop record on
  TriviaQA's 2,000 prompts, EOS is never the first token. d runs to the 24-token limit on 79.4% of rows against the
  base's 49.3%, with a mean length of 21.2 tokens against 13.6.
- **Gates.** The general panel passes: mean +0.9, MMLU -1.2 [-2.7, +0.2], TriviaQA -0.8 [-2.1, +0.5]. The known
  held-out facts fail: d minus a is -4.6 [-8.9, -0.1] against the -2.0 limit, and -5.0 [-9.7, -0.2] without the 24
  known items d's file states. On dev's held-out items, 3-shot accuracy is 0.167 for d against 0.187 for the base,
  0.209 for F and 0.213 for a.
- **Reading.** d passes stopping and fails known-fact retention, so it is not a validated alternative. F stays the
  submission.

### 25.2 The all-EOS arm

No existing candidate passes every check, so the one controlled stopping test runs. It is F's recipe with the
appended terminal EOS's cross-entropy removed on every training row: 64,464 fact sentences, 1,246 paragraphs and
10,000 web replay rows, where section 22 removed it on the sentences alone. It tests whether the remaining paragraph
and web targets sustained the immediate stop that section 22 left in place.

- **Arm** `key-f-eosall`, through `pk.eosrepair` with `configs/eos-all.yaml`. Everything else is F's: `key-f-eos.yaml`
  (F's replay file, seed 1, 2,344 updates, batch 64), F's key term, map, rows, weight 1.0, and the original
  supervised count as denominator.
- **Code.** `pk.eosmask.terminal_targets` takes a set of target kinds; section 22's config now names `[sentence]`,
  the same cut. The fact-provenance check stays on the sentence rows. `halo_train.py::eosrepair` takes the config,
  and an arm's `overrides` save the predeclared checkpoints. A test covers the every-kind cut.
- **Checkpoints, predeclared**: steps 586, 1,172, 1,758 and 2,344, all saved. Only 2,344 is scored, gated or read
  for transfer; no checkpoint is chosen.

### 25.3 Checks inside the job

These are section 22.3's checks, and the job raises on any failure:

- The provenance map must rebuild every processed row and the file's kind counts.
- On step 0's batch, the label count (1,249) and cross-entropy (3.35316) must be F's.
- Every one of the batch's 64 rows must end on a supervised EOS and be cut.
- Each removed term must equal the full cross-entropy at its position.
- The cut mean over the original count must equal the direct one.
- F's key term on the first log must be within 2% of 1.12598.

### 25.4 Probes

`pk.stopprobe` (`::stopprobe`, one L40S) reads the next-token distribution at the end of 650 fixed prompts:
`data/eval/stop-probes.jsonl`, sha256 `b210c7b5…`, seed 0.

- **Dev QA prompts**: 300, the first template of 150 held-out dev items, 3-shot and zero-shot.
- **Ends of F's own training rows**: 100 fact sentences, 50 paragraphs and 100 web rows, exactly as trained but
  without the EOS.
- **Web endings outside F's file**: the ends of 100 of d's web rows, none of which equals a row of F's file.

No TriviaQA prompt is among them. For each prompt the job saves P(EOS), EOS's rank, the argmax and the top five with
their probabilities. It reads the base, F, section 22's repaired F and the arm at each checkpoint.

### 25.5 Readings, fixed now

- **Stopping**, at step 2,344 only, under unchanged decoding: TriviaQA's empty share against the 1% gate, by the
  Modal panel and the local stop record. The paired rows that became or stopped being empty, against F, are reported
  as in 22.7, along with the empty share of every scored set.
- **F's gain**: the arm minus F on the primary. The gain is kept when the lower bound is above -2.0. The other three
  formats and the arm's own primary are reported beside it.
- **Gates**: every FREEZE.md gate.
- **Verdicts.**
  - If stopping passes, F's gain is kept and every gate passes, the arm is a validated candidate for the
    participant's choice, and F stays the disclosed fallback until then.
  - If the empty share falls but stays above the gate, or another gate fails, the arm is not a successor.
  - The natural arms get this repair only if F's arm shows a useful benefit; it is never combined with section 24's
    target.
- **Probes** are descriptive. P(EOS) at the training-row ends is expected to fall once their targets are gone; the
  dev prompts show whether a first-token stop on plain QA prompts goes with it. No threshold is set on them, and
  nothing is selected by them.

### 25.6 Cost

| step | estimate |
|---|---|
| d's dev scoring and panel rerun, done | about $0.40 |
| one training, at F's billed $1.69 | $1.70 |
| scoring with the panel | $0.50 |
| probes, seven models, one L40S | $0.30 |
| total, with 20% | about $3.50 |

This is within the standing authorization. The spend goes to RESEARCH_STATE's ledger.

### 25.7 Results (2026-12-06 UTC)

`key-f-eosall` trained once, 2,344 updates (`ap-7oK7aqrQyT3BsaIPGjoDnO`). Its probes ran in
`ap-iLJVr9R1CmJ1WY0yEuHwR6`. `pk.eosallreadings` wrote `runs/eos-all/report.txt`; the per-row stop records and
probe records stay in `pkdiag`.

- **Checks.** Every in-job check passed.
  - Step 0's batch held 64 targets, all cut, with 1,249 label tokens, cross-entropy 3.35316 and key term 1.12598:
    F's values.
  - Over the run, 149,703 rows had their terminal EOS target removed, and no EOS-ending row kept one.
  - The trainer state matches F's at all 235 logged steps. The save interval of 586 is the only setting that
    differs, as predeclared.
- **Stopping gate.** It passes.
  - Empty first lines: 0.00% on TriviaQA, both on Modal's panel and locally, and 0.00% on key-eval, fresh and dev.
  - Against F, paired by row, the TriviaQA empty share fell by 4.8 points [-5.8, -3.9]. 96 rows are no longer
    empty, and no row became empty.
  - Against section 22's repair it fell by 5.3 points [-6.3, -4.3].
- **Run length.** The arm no longer stops on its own.
  - At the first step P(EOS) has a median of 2.9e-6, and EOS is never in the top five.
  - It runs to the 24-token limit on 97.4% of TriviaQA rows, with a mean length of 23.7 tokens. F hits the limit on
    0.05% (mean 3.0 tokens) and the base on 49.3% (13.6).
  - The scored answer is the first line, so the gates read the same answer either way. A use that waits for EOS
    would get run-on text.
- **F's gain** is kept. The arm minus F is +0.2 [-0.5, +1.0] on the primary. The other formats are +0.1 [-0.5,
  +0.7], -0.0 [-0.6, +0.6] and -0.1 [-0.7, +0.6]. The arm's own primary is +3.3 [+0.9, +5.8].
- **Retention.** One gate fails.
  - TriviaQA is -2.6 [-4.1, -1.2] against base, past the -2.5 limit. F is at -2.4 [-3.9, -0.9], and the arm minus F
    is -0.3 [-1.1, +0.6].
  - The other gates pass: mean +1.4, MMLU -0.9 and known facts +0.3 [-2.3, +3.1] against a.
  - Against F, HellaSwag is +1.6 [+0.7, +2.5]. The other tasks are within 0.8 points, with intervals spanning 0.
  - Post hoc: of the 96 rows F left empty, the arm now answers 3 correctly and the base 8. Filling the empty rows
    recovered little accuracy, in line with 22.7's finding that F's empty rows fall on questions the base misses.
- **Verdict (25.5).** Stopping passes and F's gain is kept, but the TriviaQA retention gate fails by 0.1 points. The
  arm is not a successor, and F stays the submission. The frozen plan extends this repair to the natural arms only
  after a useful benefit on F. With a gate failed, that extension waits for the participant's decision.
- **Probes**, descriptive:
  - At the ends of F's own training rows, P(EOS) fell from 0.85 to 0.98 under F to at most 0.0004 at step 586, and
    to 0.0002 or less from step 1,172 on. On web rows outside F's file it fell from 0.888 to 0.001, below the base's
    0.024.
  - On the dev QA prompts P(EOS) is at most 0.0003 for every model, F included. These prompts do not reproduce the
    first-token stop F shows on 4.8% of TriviaQA rows.
- **Reading.** Section 22 cut the sentence EOS alone and left the immediate stop in place. This arm also cut the
  paragraph and web-row EOS, and the immediate stop on TriviaQA is gone. The terminal EOS targets on those rows
  sustained the stop. Cutting every one also removed the model's learned stopping.
- **Cost**, estimated from app run time: training 13.4 and scoring 5.7 H100 minutes, probes 1.7 L40S minutes, and
  arm d's scoring and panel rerun, about $0.40. About $1.90, against the $3.50 estimate.

### 25.8 Corrections to 25.7 (2026-12-06 UTC, after the participant's audit)

25.7's numbers stand. Four readings change:

- **The retention miss is a historical threshold miss.** On the panel's 1,899 question ids the base answers 661, F
  616 and the all-EOS arm 611. The arm is 2.633 points below base, 0.133 past the 2.5 limit; three more correct
  answers would cross it. Against F it is -0.26 points [-1.11, +0.58]. A loss against F is not shown, and neither is
  equality. The panel intervals are paired normal ones; the fact endpoint's are entity bootstraps.
- **F fails a gate too**, the empty-answer one at 4.8%. It is the recorded fallback by choice.
- **Stopping.** 1,948 of the 2,000 local rows did not stop within the 24-token budget, and 1,900 went on to write
  another `Question:`, against the base's 986 and 973. 52 rows did stop, so "no longer stops on its own" was too
  strong; the capped rows' lengths are unknown.
- **What it taught.** Removing every terminal EOS target takes away the only terms that push EOS up and keeps every
  term that pushes it down, so premature stopping and proper stopping go together. The next step is a positive
  weight between the two ends (section 27).

## 26. The norm-matched dose of the anchored target

Recorded on 2026-12-06 UTC before its arms train. Exploratory.

- **Question.** Section 24 kept nat's weight, which left the anchored own-name term's initial parameter gradient at
  4.52 against the plain target's 9.65. Does the anchored target transfer more at the plain target's initial norm?
- **Change.** The weight, 0.0804 x 9.652016 / 4.521258 = 0.17164, from `runs/anchor/means.json`. Equal initial norms
  do not make Adam's updates or the later gradients equal, and section 24 is not shown to be underdosed.
- **Arms** (`configs/anchor-dose.yaml`), all at 0.17164 and otherwise section 24's recipe: key-natanc2 (own name),
  key-natancshuf2 (in-frame shuffled name), key-natself2 (the base's own logits).
- **Read.** Copying (section 23's code), generated answers in the four formats, and the gates, each apart: natanc2
  minus natself2, minus natancshuf2, minus nat and natanc, and minus F. A teacher-specific benefit needs natanc2
  ahead of both same-dose controls. No further weight follows.
- **Data.** Section 24's rows and evaluation sets, all inspected before, so a gain here would be exploratory.
- **Compute.** Three H100 trainings and scorings and one copying pass, about $5.50.

### 26.1 Results (2026-12-06 UTC)

Tables in `runs/anchor-dose/report.txt`. Differences in points are aligned minus control, 95% entity bootstrap, one
training seed an arm.

- **Copying moved at the larger dose, a little.** natanc2's aligned copy slope is +0.053 [+0.019, +0.084], above
  natself2 by 0.044 [+0.010, +0.076], natancshuf2 by 0.206 [+0.176, +0.236] and natanc by 0.041 [+0.034, +0.048].
  F's is +0.384. On the control and development names natanc2's slope is negative and below natself2's.
- **Answers did not.** natanc2 minus natanc is -0.3 [-1.0, +0.5] on the primary and between -0.1 and +0.2 elsewhere.
  It stays behind F, -1.6 [-3.1, -0.2].
- **Against its same-dose controls** natanc2 leads natself2 by +0.6 [-0.5, +1.6] on the primary, then +1.3 [+0.2,
  +2.4], +1.0 [+0.0, +2.1] and +1.8 [+0.8, +2.8] in the other formats; it leads natancshuf2 by +0.9 [-0.2, +2.0],
  +1.8 [+0.6, +3.0], +1.2 [+0.1, +2.4] and +1.5 [+0.4, +2.5].
- **Pooled, post hoc** (`runs/anchor-dose/pooled.json`): each item's change averaged over the four formats. Every
  natural arm leads its two controls: nat +1.0 [+0.3, +1.7] and +1.3 [+0.7, +2.1], natanc +1.1 [+0.4, +1.7] and
  +1.3 [+0.6, +2.1], natanc2 +1.2 [+0.4, +1.9] and +1.4 [+0.6, +2.2]. The gain sits on the aligned names; the
  controls move by at most 0.25 points. The three own arms were trained apart, but all use one seed, one data order
  and the same questions.
- **Historical labels.** Every natural arm passes the gates except empty answers (natanc2 2.05% of TriviaQA,
  natself2 1.75%, natancshuf2 2.55%). On the primary the margin rule calls natanc2 and natself2 practically
  equivalent, so the pre-set answer reading is not met.

**What it says.** The 8B's comma logits give the student a small amount of name-specific factual answering, about 1
point, whether the target is plain or anchored and at either weight. Doubling the weight bought copying and no
answers, so the strength of this term is not shown to be what limits it. F's key term gives about three times
as much from the same names. No further weight follows.

## 27. F with a partial weight on the terminal EOS

Recorded on 2026-12-06 UTC before its arms train. A bounded development search.

- **Question.** Can F answer before it stops, and still stop after it answers? F (weight 1) stops too soon and the
  all-EOS arm (weight 0) rarely stops within 24 tokens.
- **Change.** One scalar: every row's terminal EOS cross-entropy is multiplied by 0.1 or 0.3 and the original
  supervised count stays the denominator (`configs/eos-weight.yaml`, arms key-f-eosw10 and key-f-eosw30). Checkpoints
  586, 1,172, 1,758 and 2,344 are kept.
- **Development panel** (`pk.stopdev`, hashes in `runs/eos-weight/panels.json`). 1,000 TriviaQA train questions in the
  gate's 3-shot format, 500 of them zero-shot, the same 500 with the gold answer already written, and a stress panel
  of 152 other questions that F leaves blank (of 3,000). None shares a question id or normalized text with the
  validation split. Each completion is read whole, at 24 and 64 tokens.
- **Before training.** On the 1,000 few-shot questions F leaves 4.9% blank and the base none; F's completion is
  acceptable (a nonempty line, then EOS with nothing after it) on 94.9% of rows and the base's on 51.6%, at 64 tokens.
  Right after the gold answer F's next token is EOS on 91.8% of rows and the base's on 53.4%. Shifting F's EOS
  log-odds by the log of the weight, a toy that ignores training, gives blanks 0.8% and stops 85.8% at 0.3, and 0.1%
  and 62.0% at 0.1.
- **Selection, on development.** The acceptable share on the 1,000 few-shot rows at 64 tokens ranks the candidates;
  first-line accuracy, the zero-shot and after-answer sets and F's factual gain are read beside it. Final checkpoints
  come first, earlier ones only if neither final one works. No weight is added after these two.
- **Validation.** The selected candidate, F and the base run once on 2,000 validation questions outside the gate's
  rows (`confirm`, hash recorded); no model has seen them in this work before. The historical gates are then reported
  for it as they stand.
- **Compute.** Two H100 trainings and scorings, about $3.50.

### 27.1 Development results and the selection (2026-12-06 UTC)

Written before any model ran on the confirmation panel. Tables in `runs/eos-weight/dev.txt` and `stress.txt`; 1,000
few-shot questions unless stated, read at 64 tokens.

| | base | weight 0 (all-EOS) | weight 0.1 | weight 0.3 | weight 1 (F) |
|---|---|---|---|---|---|
| Blank first line | 0.0% | 0.0% | 0.0% | 0.7% | 4.9% |
| Acceptable completion | 51.6% | 2.4% | 99.5% | 99.3% | 94.9% |
| Wrote another `Question:` | 47.8% | 94.2% | 0.4% | 0.0% | 0.1% |
| First line correct | 37.1% | 33.3% | 33.5% | 34.9% | 33.8% |
| EOS right after the gold answer (500) | 53.4% | 1.0% | 90.0% | 90.8% | 91.8% |
| Blank on F's blanks (152, stress) | 0.0% | not run | 0.0% | 19.7% | 97.4% |

- Both weights fix the early stop and keep the stop after an answer. Four of the stress rows are not blank when F is
  rerun on them in different batches, so F's 97.4% there is a batching difference.
- **Selected: weight 0.1**, key-f-eosw10 at step 2,344. It ranks first on the recorded number by 0.2 points, a tie
  (0.3 minus 0.1: -0.2 [-0.9, +0.5]). What breaks it is the defect this search set out to remove: no blanks, on the
  representative rows or the stress rows. Accuracy does not separate them one way: 0.3 is 1.4 points [0.5, 2.3]
  ahead few-shot and 1.0 [-0.2, 2.4] behind zero-shot.
- Weight 0.3 is the recorded runner-up. It runs on the confirmation panel beside the selected arm for information and
  does not replace it there. No earlier checkpoint was read and no weight is added.
- Both arms' historical gates and fact scores were read before this selection: both pass every gate. The fact scores
  were not used to choose; on them 0.3 is the higher, +3.7 against +3.0 on the primary.

### 27.2 Validation and gates (2026-12-06 UTC)

**The stopping repair holds on unused questions.** 2,000 validation questions, 64 tokens, `runs/eos-weight/confirm.txt`;
differences from F are paired by question.

| | base | F | weight 0.1 | weight 0.1 minus F |
|---|---|---|---|---|
| Blank first line | 0.0% | 4.8% | 0.0% | -4.8 [-5.7, -3.8] |
| Acceptable completion | 51.6% | 95.1% | 99.2% | +4.1 [+3.1, +5.1] |
| First line correct | 34.6% | 30.7% | 30.9% | +0.1 [-0.6, +0.9] |

The 16 unacceptable rows either add another question or repeat a phrase. On F's 95 blanks the arm is right on 6 and
the base on 10, so most blanks were questions F could not answer. The runner-up, 0.3, leaves 0.9% blank; its
development lead in accuracy over 0.1 did not repeat (-0.2 [-0.8, +0.5]).

**F's gain is kept.** Against base, then against F: key-eval 3-shot (the primary) +3.0 [+0.6, +5.5] and -0.1 [-0.8,
+0.6]; zero-shot +3.8 [+1.5, +6.2] and +0.4 [-0.2, +1.1]; fresh 3-shot +2.8 [+0.3, +5.2] and -0.1 [-0.6, +0.5];
fresh zero-shot +3.0 [+0.8, +5.3] and -0.1 [-0.7, +0.6]. These sets were inspected many times before, though neither
weight was chosen on them.

**Historical gates: it passes all of them**, as 0.3 does; no earlier arm with F's gain did. Empty answers 0.05% of TriviaQA
(limit 1%), TriviaQA -1.9 [-3.4, -0.6] (limit -2.5), known held-out facts against a -0.6 [-3.2, +2.2] (limit -2.0),
every other task inside its limit.

**The TriviaQA loss is larger than the gate panel shows**, for every trained arm. `runs/eos-weight/triviaqa-retention.json`:

| Against the base | Gate panel, 1,899 | Unused questions, 2,000 | Both, 3,899 |
|---|---|---|---|
| a, facts only | -0.7 [-2.2, +0.7] | -2.9 [-4.3, -1.5] | -1.8 [-2.9, -0.8] |
| F | -2.4 [-3.8, -0.9] | -3.9 [-5.3, -2.5] | -3.2 [-4.2, -2.1] |
| weight 0.1 | -1.9 [-3.4, -0.6] | -3.8 [-5.2, -2.2] | -2.9 [-3.9, -1.9] |

The unused questions give the cleaner estimate, since the gate panel has guided choices for days. More than half of
the loss comes with fact training alone. It is not the scoring rule: counting an alias anywhere in the first line, the
base is ahead of the arm by 88 of 2,000. Zero-shot the order reverses: on 500 development questions the arm's first
line is right on 27.6% and the base's on 18.2%. The gate's verdict stands as recorded and should not be read as a loss of at
most 2 points.

**What it taught.** F's two stopping behaviors can be separated. The weight on the terminal EOS sets how often F stops
before it answers; at a tenth of F's weight that stop is gone and the stop after an answer stays. The toy shift of F's
log-odds predicted the first (0.1% and 0.8% blank, seen 0.0% and 0.7%) and not the second (62% and 86% stopping right
after the gold answer, seen 90% and 91%): training keeps the stop where the answer is complete.

## 28. Named entities: the key term against logit distillation, over one background (2026-12-07 UTC)

Recorded before any arm trained. **The task**: a small model is given a list of names and no facts about them. What it
then answers about those names shows what came from the teacher. The question is what the key term adds over the same
background with no teacher, and how that compares with logit distillation that reads the same names.

**One background, one seed.** F's 75,710 rows and 25,000 more short web rows, which state no held-out, development,
reserve, aligned or control fact; gold cross-entropy, terminal EOS weight 0.1, 2 epochs, 3,116 steps, seed 1
(`configs/names-train.yaml`). Every side arm draws the same 128 name rows a step. The arms differ only in the side term
(`configs/names.yaml`):

| Arm | Side term on the drawn rows | Positions it supervises |
|---|---|---|
| ce | none | none |
| key | F's key term, weight 4, cached targets | the name's last token |
| kd1 | KL from the 8B at temperature 1, weight 4 | every token of the row |
| kd4 | KL at temperature 4, times 16, weight 1 | every token of the row |
| cmse | centered-logit error, weight 0.32 (4 times section 18's) | a comma after the name |

The key recipe changes three things from `key-f-eosw10` at once: the web rows, the weight, and the draws (32.6 a row
against 18.8). A gain over that model belongs to the combination. kd1, kd4 and cmse are the whole choice given to
logit distillation. No arm sees a question or an answer about a listed name.

**Development**: the original 1,000 aligned and 1,000 control entities. Of kd1, kd4 and cmse, the one with the highest
(arm - ce), aligned minus control, averaged over key-eval and its fresh wordings, 3-shot and zero-shot, stands for
logit distillation.

**Confirmation**: 4,129 held-out catalogue entities that no fact row names, split at random by name into 2,064 listed
(8,236 more name rows) and 2,065 unlisted; 5,160 facts, all that no training row states, whatever the base or the 8B
answers (`runs/names/panel.json`). No key-trained model was ever scored on them; diagnostics of sections 18 and 23 read
the 8B and some arms on a part of them, and nothing was tuned on their answers. The organizers' reserve pool is not
used. Scored once, after the development choice.

**Reported, each with n and a paired entity-bootstrap interval**, for key and for the chosen logit arm:

- the teacher's part: (arm - ce) on listed minus unlisted items, 3-shot. First on the items the 8B knows (973 and 968),
  then on all items (2,621 and 2,539) and on those the base misses (483 and 481), and zero-shot;
- the total: arm minus base on listed and on unlisted items;
- retention: TriviaQA and the general panel against the base and against ce.

Compute is measured apart (`runs/compute-ledger/`). There is no pass mark: the numbers choose the next step.

**Added on 2026-12-07 UTC, while the arms trained and before any of their scores was read**: kd1low, plain KL at
temperature 1 and weight 0.5, a fourth choice for logit distillation. At weight 4 the KL's gradient stays about eight
times the key term's, so without it plain KL would have been tried only far above the key term's strength.

### 28.1 Development: the choice (2026-12-07 UTC)

Lead over ce, aligned minus control, in points (`runs/names/dev.json`; every arm scored on one GPU):

| Arm | key-eval 3-shot | zero-shot | fresh 3-shot | zero-shot | mean |
|---|---|---|---|---|---|
| key | +4.9 [+3.2, +6.7] | +3.3 [+1.6, +5.1] | +4.6 [+3.0, +6.4] | +3.4 [+2.0, +4.9] | +4.1 |
| cmse | +1.0 [-0.1, +2.2] | +0.7 [-0.3, +1.7] | +1.5 [+0.5, +2.5] | +0.9 [+0.0, +1.7] | +1.0 |
| kd1 | +0.8 [-0.6, +2.2] | -0.9 [-2.1, +0.3] | +0.5 [-0.8, +1.8] | +0.6 [-0.5, +1.8] | +0.3 |
| kd4 | -0.2 [-1.4, +1.0] | -0.2 [-1.3, +0.8] | +0.4 [-0.8, +1.5] | -0.2 [-1.2, +0.9] | -0.1 |
| kd1low | -0.5 [-1.7, +0.6] | -1.1 [-2.0, -0.2] | -0.4 [-1.4, +0.6] | -0.2 [-1.0, +0.7] | -0.5 |

**cmse stands for logit distillation.** On these names the key term is ahead of every logit arm tried. The best of them
teaches something, one point; plain KL on a bare name shows nothing. cmse's gradient is small after the first steps, so
a larger weight might teach more; none was tried.

**A repeat, set before the confirmation set was read**: ce, key and cmse again at seed 2 (`names-ce-s2`, `names-key-s2`,
`names-cmse-s2`), one after another in one container, which also times them. Both side terms run with their spare work
left out (`pk.shortpass`): the key pass stops at block 7, and the 8B's states for cmse are saved once at the start. On a
small random model the short key pass gives the same states and gradients bit for bit; each run checks its first value
against the long way. Gradient checkpointing is off for all three.

That job stopped after ce2: reloading the volume between arms failed while files were open. key2 and cmse2 did not run.

### 28.2 Confirmation (2026-12-07 UTC)

Read once (`runs/names/confirm.json`, `report.txt`). Arm minus ce, listed minus unlisted names, in points:

| Items | Prompt | n listed / unlisted | key | cmse |
|---|---|---|---|---|
| The 8B knows (first reading) | 3-shot | 973 / 968 | +0.5 [-1.6, +2.8] | -0.3 [-1.5, +1.0] |
| The 8B knows | zero-shot | 973 / 968 | +4.1 [+2.1, +6.2] | +0.9 [-0.4, +2.1] |
| All | 3-shot | 2,621 / 2,539 | +0.4 [-0.4, +1.3] | +0.0 [-0.5, +0.5] |
| All | zero-shot | 2,621 / 2,539 | +1.4 [+0.6, +2.3] | +0.3 [-0.2, +0.8] |
| The base misses, the 8B knows | 3-shot | 483 / 481 | -0.1 [-2.5, +2.4] | -0.5 [-2.0, +1.0] |
| The base misses, the 8B knows | zero-shot | 483 / 481 | +2.4 [+0.1, +4.5] | +1.4 [+0.1, +2.7] |

**Not shown on the first reading.** Without examples in the prompt the key term does help the names it was given. Part
of that lead is a loss elsewhere: against ce, key answers unlisted names worse, by 1.0 [0.5, 1.6] points 3-shot and 0.9
[0.3, 1.5] zero-shot over all items. On listed names it is at -0.6 [-1.2, +0.1] and +0.6 [-0.0, +1.1].

**Total, all items, 3-shot, against the base**: ce +1.9 and +1.9 (listed, unlisted), cmse +2.1 and +2.1, key +1.3 and
+0.9. So cross-entropy alone does as well as either teacher arm here, and names-key does not replace `key-f-eosw10`.
The zero-shot totals, about +7 for every arm, are mostly the trained models answering briefly where the base rambles.

The student matches the 8B's states as closely on the new names as on the old (key loss 0.35 against 0.40), so the gap
from section 28.1's +4.1 is not a failure to align. Its cause is not known.

**The lists swapped, set on 2026-12-07 UTC before training**: `keyswap` is key with the unlisted half listed and the
listed half not (`pk.namelist swap`). Each name is then read listed in one model and unlisted in the other, so the
contrast needs no ce arm and no second group of names: listed minus unlisted within a name, averaged over both halves.
It is the same key recipe, seed and background, on a set already read once, so it sharpens that reading and does not
confirm it.

### 28.3 The lists swapped, and the time (2026-12-07 UTC)

Each name listed in one key arm and not in the other, `runs/names/swap.json`, in points:

| Items | Prompt | n | listed minus unlisted | listed minus ce | unlisted minus ce |
|---|---|---|---|---|---|
| All | 3-shot | 5,160 | +0.8 [+0.3, +1.3] | -0.4 [-0.9, +0.1] | -1.2 [-1.6, -0.8] |
| All | zero-shot | 5,160 | +1.3 [+0.8, +1.7] | +0.4 [-0.0, +0.9] | -0.8 [-1.2, -0.4] |
| The 8B knows | 3-shot | 1,941 | +1.2 [+0.0, +2.4] | -1.4 [-2.5, -0.1] | -2.6 [-3.5, -1.6] |
| The 8B knows | zero-shot | 1,941 | +2.9 [+1.8, +4.0] | +0.8 [-0.3, +1.8] | -2.1 [-3.1, -1.2] |
| The base misses, the 8B knows | 3-shot | 964 | +2.0 [+0.7, +3.5] | +1.7 [+0.2, +3.2] | -0.3 [-1.4, +0.8] |
| The base misses, the 8B knows | zero-shot | 964 | +3.0 [+1.7, +4.2] | +2.3 [+1.1, +3.7] | -0.7 [-1.6, +0.3] |

**Listing a name does teach the student something about it**, on new names and with either prompt. 28.2's 3-shot
reading missed it because two groups of different names are a noisier comparison. The items are the same ones 28.2
read, so this sharpens that reading; its first reading stays not shown.

**The key term also costs something everywhere else.** Against ce it lowers names it was not given by about a point,
which takes back what listing gave. So over all items this key arm ends level with plain fact training, and it is
ahead only where the base fails and the 8B does not. This arm is strong: weight 4 and 128 rows a step. At F's dose,
weight 1 and 32 rows, b minus a was +3.2 [+1.9, +4.6] on aligned names and -0.6 [-1.4, +0.2] on controls
(`runs/compute-ledger/benefit.json`), so a weaker dose may keep the gain at a smaller cost. That comparison used other
names, chosen for the base's mistakes.

**Where the cost falls: facts the student already knew.** On the 809 facts both models know, key minus ce is -5.0 [-7.9,
-2.1] on listed names and -5.4 [-7.9, -3.0] on unlisted ones, 3-shot; keyswap repeats it at -5.4 and -6.9, and cmse
shows none (-0.4 and +0.3). The development names could not show it, since the base misses every fact there. Against the
base, `key-f-eosw10` itself reads -5.1 [-7.3, -3.0] on these and +5.7 [+4.3, +7.0] on the 964 that the base misses and the
8B knows, which is how its total comes to +1.0. A side chat cut this slice after the results. It is picked on
the base's answers, so a model that moved further from the base looks worse on it.

**Retention, the general panel against ce**: key mean -0.1, TriviaQA -1.2 [-2.4, -0.0]; cmse mean -0.0, TriviaQA +0.2
[-0.6, +1.0]. Against the base all three gain 1.1 on the mean, and TriviaQA reads -1.1, -2.3 and -0.9 for ce, key and cmse.

**Time**, 300 steps in one H100 container, in the order ce, key, cmse and then back (`runs/names/timing.json`): 72 s for
ce, 84 s for key and 102 s for cmse. So the key term adds 17% to the training time and the logit term 41%. Both run with their
spare work left out: the key pass stops at block 7 and the 8B's logits come from states saved once. Not counted:
fitting the key term's map, done once for a pair of models, and 8 seconds of the 8B for cmse.

**One more arm, set before it trained**: `keylow`, key at weight 1, with everything else the same. It asks whether a quarter of
the weight keeps the gain on listed names and lowers the cost on the rest. Read against ce and key on the development
names (listed minus unlisted, and unlisted alone) and on the confirmation set, which by now is development data too.

### 28.4 Blending the candidate with the base (2026-12-07 UTC)

A blend is base + a (`key-f-eosw10` - base), weight by weight, with no training. Two were read on development data, in
points, against `key-f-eosw10`:

| Reading | n | a = 0.75 | a = 0.5 |
|---|---|---|---|
| Development facts, held out, 3-shot | 1,639 | +0.7 [+0.1, +1.2] | +0.1 [-0.7, +1.0] |
| Development facts, held out, zero-shot | 1,639 | +0.4 [-0.1, +1.0] | -1.3 [-2.1, -0.4] |
| Of those, both models know, 3-shot (post hoc) | 280 | +5.4 [+3.6, +7.4] | +7.5 [+5.0, +10.1] |
| Development facts, taught, 3-shot | 390 | -6.2 [-7.9, -4.3] | -15.7 [-18.5, -12.8] |
| Aligned minus control, 3-shot | 2,057 | -0.8 [-2.0, +0.4] | -1.4 [-3.3, +0.2] |
| Aligned minus control, zero-shot | 2,057 | -0.8 [-2.0, +0.3] | -2.5 [-4.2, -0.7] |
| TriviaQA train split, 3-shot | 1,000 | +1.5 [+0.5, +2.6] | +2.8 [+1.3, +4.3] |
| TriviaQA train split, zero-shot | 500 | -1.4 [-3.4, +0.6] | -5.0 [-7.8, -2.2] |

Against the base, a = 0.75 keeps aligned minus control at +2.2 [+0.0, +4.4] 3-shot and +3.0 [+0.8, +5.1] zero-shot, and
TriviaQA at -2.1 [-3.9, -0.2] 3-shot. It leaves more zero-shot TriviaQA answers empty, 3.2% against 1.6%. **0.75 goes forward.**

**The test, set before it ran**: a = 0.75 on the published eval with seeds 0 to 2, and the general panel, beside
`key-f-eosw10` and the base on one GPU. It is proposed as the candidate if its held-out 3-shot accuracy beats
`key-f-eosw10`'s with an interval above 0, and its aligned minus control against the base stays above 0 with both
prompts. The held-out facts were read before, for other models, and never for a blend. The aligned and control names
were just used to pick 0.75, so their part only checks other example prompts.

Then ce, key and keyswap, each blended at 0.75, on the confirmation set: ce blended too, since blending may help
fact training as much.

### 28.5 The weaker key arm, and the blend's test (2026-12-07 UTC)

**keylow halves the gain and keeps most of the cost.** Over ce, aligned minus control on the development names is +2.4
[+1.0, +4.0] 3-shot and +1.3 [-0.0, +2.8] zero-shot; key reads +4.9 [+3.2, +6.7] and +3.3 [+1.6, +5.1]. On the
confirmation set's unlisted names it costs 0.7 [0.3, 1.2] 3-shot and 0.9 [0.4, 1.4] zero-shot, against key's 1.0 and 0.9.
On the facts both models know, 3-shot, it costs 3.5 [1.9, 5.1] against 5.2 [3.4, 7.1]. No more doses.

**The blend meets 28.4's rule.** The published eval, seeds 0 to 2 averaged, and the general panel's TriviaQA, in points:

| Reading | n | Blend minus `key-f-eosw10` | Blend minus base | `key-f-eosw10` minus base |
|---|---|---|---|---|
| Held-out facts, 3-shot | 5,160 | +0.5 [+0.3, +0.7] | +1.5 [+1.0, +2.0] | +1.0 [+0.5, +1.5] |
| Held-out facts, zero-shot | 5,160 | +0.4 [+0.1, +0.7] | +9.6 [+9.0, +10.3] | +9.3 [+8.6, +10.0] |
| Aligned minus control, 3-shot | 2,057 | -1.0 [-2.1, -0.1] | +2.2 [+0.1, +4.3] | +3.3 [+1.0, +5.6] |
| Aligned minus control, zero-shot | 2,057 | -0.8 [-2.0, +0.4] | +2.8 [+0.7, +5.0] | +3.6 [+1.3, +6.1] |
| TriviaQA, 3-shot | 1,899 | +1.1 [+0.2, +1.9] | -1.2 [-2.5, +0.1] | -2.3 [-3.7, -0.8] |
| Both models know, 3-shot (post hoc) | 809 | +4.5 [+3.6, +5.5] | -0.5 [-2.4, +1.1] | -5.1 [-7.3, -3.0] |
| The base misses, the 8B knows, 3-shot (post hoc) | 964 | -0.7 [-1.3, -0.1] | +5.0 [+3.8, +6.2] | +5.7 [+4.3, +7.0] |

So it forgets less and scores higher overall, and the 8B's part is smaller. The participant made it the candidate. On
section 27's 2,000 confirmation questions, TriviaQA 3-shot, it then read +1.2 [+0.4, +2.1] against `key-f-eosw10` and -2.5
[-3.8, -1.2] against the base, with no blank answers.

**Section 28's arms blended at 0.75**, on all 5,160 confirmation items, seed 0:

| Reading | 3-shot | zero-shot |
|---|---|---|
| ce, blended minus not | +0.3 [+0.0, +0.5] | +0.2 [-0.1, +0.5] |
| key, blended minus not | +0.7 [+0.4, +1.1] | +1.1 [+0.8, +1.5] |
| cmse, blended minus not | +0.3 [+0.0, +0.6] | +0.6 [+0.3, +0.9] |
| key minus ce, neither blended | -0.8 [-1.2, -0.3] | -0.1 [-0.6, +0.2] |
| key minus ce, both blended | -0.3 [-0.7, +0.1] | +0.7 [+0.3, +1.1] |
| cmse minus ce, both blended | +0.2 [-0.0, +0.5] | +0.5 [+0.3, +0.8] |
| key minus cmse, both blended | -0.5 [-0.9, -0.1] | +0.2 [-0.2, +0.6] |
| Listed minus unlisted, lists swapped, both blended | +0.5 [+0.1, +0.9] | +0.8 [+0.4, +1.2] |
| Listed minus ce, lists swapped, both blended | -0.1 [-0.5, +0.4] | +1.0 [+0.6, +1.5] |

Blending helps the key arm, which had forgotten more, by more than it helps fact training, and it puts the key arm
ahead zero-shot. With examples in the prompt the key arm is still not shown to beat fact training: ce blended scores 18.9%
there and key blended 18.6%. Logit distillation blended does best there, 19.1%, ahead of key by 0.5 [+0.1, +0.9], and level
with it zero-shot. These items had been read several times by then, and cmse was blended after the others were read.
