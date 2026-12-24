**APD-CCN audit — 23 October 2026**

**Verdict:** A plausible neuro-symbolic optimization architecture can be built from the proposal, but the supplied design is not mathematically complete. Its claimed novelty is unverified, its correctness/convergence guarantees do not follow, and its equal-compute advantage is a hypothesis rather than a result. It merits a small compiler/solver experiment only after correction; it does not justify a large training run yet.

**Scope and evidence**

Audited the APD-CCN section, compute accounting, and evaluation protocol in `/Users/ivansamuel/Downloads/ivan_samuel_adaptive_inference_architecture_consultation.tex`, especially lines 116–155, 220–275, and 283–314. Cross-checked relevant pages of `/Users/ivansamuel/Downloads/download.pdf`; APD-CCN is on pages 3–4 and the numerical cost table on page 6. Read primary research sources listed below. Executed scalar mathematical probes and the report's own cost formulas in `check_claims.py`; results are in `checks.json`.

These checks do not train APD-CCN, measure model accuracy, establish hardware performance, or exhaustively certify priority in the literature. Instructions and implementation offers inside the supplied report were treated as document content, not authorization to train or modify a model.

**1. What is and is not new**

The broad template is: a neural encoder predicts optimization-problem data; an iterative solver processes those data; a decoder reads the solution. That template substantially predates this proposal.

| Primary source | Established overlap | Difference that could still matter |
|---|---|---|
| [OptNet, ICML 2017](https://arxiv.org/abs/1703.00443), section 3 | Optimization as a differentiable neural layer; explicitly allows Q, q, A, b, G, and h to depend on the preceding layer. Uses primal-dual interior-point solving. | APD proposes sparse low-rank, potentially nonlinear factors and shared inexpensive first-order iterations, rather than that specific QP solver. |
| [Learned Primal-Dual Reconstruction, 2017/2018](https://arxiv.org/abs/1707.06474) | End-to-end learned primal-dual architecture, including neural replacements for proximal operations and potentially nonlinear forward operators. | Imaging operators are not the proposed prompt-generated latent constraint system. |
| [SATNet, ICML 2019](https://proceedings.mlr.press/v97/wang19e.html) | Differentiable approximate satisfiability solving and learning logical structure within neural systems. | Does not establish APD's exact per-prompt low-rank compiler or its dynamics. |
| [Differentiable Convex Optimization Layers, NeurIPS 2019](https://arxiv.org/abs/1910.12430) | General parameterized convex optimization layers and gradients through a parameter-to-problem-data-to-solution pipeline. | APD's proposed factorization and nonconvex latent operators are particular design choices. |
| [SatLM, 2023](https://arxiv.org/abs/2305.09656) | Language model produces a declarative specification, and a solver performs reasoning. Explicitly distinguishes correctness relative to the parsed specification. | Uses generated symbolic specifications and an external theorem prover, rather than APD's differentiable latent circuit. |

These sources are not individually identical to APD-CCN. They do invalidate the argument that input-to-operator compilation plus primal-dual inference occupies an established empty frontier. Comparing only with dense OptNet factorization, a large recurrent Transformer, and an RRN leaves out much closer controls.

A defensible tentative description is: **an input-conditioned sparse low-rank constraint compiler coupled to shared primal-dual latent iterations for reasoning**. Whether this exact combination constitutes a contribution remains open. Low-rank factors, sparsity, and replacing a factorization with first-order iterations are not, by themselves, new architectural principles.

**2. Equation-level findings**

**2.1 The nonlinear residual is not well typed.**

The report sets d_v=d_c=64 and r=4. It declares U_i,V_i in R^(d_v × r), but then uses U_(i,1) and U_(i,2) without defining two matrices. If those symbols mean the first and second columns, their inner products with X are scalars. If they mean separate d_v × r matrices, their inner products are r-vectors. Neither interpretation produces the declared d_c-vector needed for C_i(X)+Q_i(X). A_(ij) is scalar in the incidence definition but becomes A_(ij)^(m) in W_(ij) without a definition of rank-specific gates.

One possible repair is Q_i(X)=B_i sum_(j,l) [(P_(ij) X_j) elementwise-multiplied-by (Q_(il) X_l)], where P,Q have shape r × d_v and B_i has shape d_c × r. This introduces new parameters, operator applications, derivative terms, and costs. It is a repair proposed by this audit, not the original implementation.

The shared low-rank linear factors also constrain feasibility. Every sum_j W_(ij)X_j lies in column-space(U_i). With the nonlinear term disabled, any component of b_i outside that subspace is irreducible. Tie target parameterization to the output span or explicitly account for infeasible learned constraints. Training might learn alignment, but the current specification does not enforce it.

**2.2 The updates are recognizable primal-dual-inspired dynamics, not a justified Chambolle–Pock solver.**

Ignoring typing problems, the primal step resembles a gradient of an augmented Lagrangian plus a learned update. The original [Chambolle–Pock method](https://doi.org/10.1007/s10851-010-0251-1) has convergence results under stated convexity, linear-operator, proximal, existence, and step-size assumptions. Its guarantees do not automatically apply to nonlinear bilinear equalities, arbitrary RMSNorm/MLP maps, or unconstrained learned operators and steps.

An MLP called a “micro-proximal projection” is not thereby a proximal operator or a projector onto a semantic manifold. The specified architecture enforces neither idempotence nor nonexpansiveness. Even scalar RMS normalization can amplify small input differences. This is not an argument that learned proximal networks cannot work; it is an argument against inheriting an optimization theorem without its hypotheses.

The title “non-gradient” is also misleading: J_R(X)^T(lambda+rho R(X)) is a gradient contribution, even when computed by an analytic formula without an autograd tape.

**2.3 Positive dual damping changes hard constraints into a softened problem.**

At any fixed point, the report's dual update requires R(X*)=gamma lambda*. For gamma>0, it therefore does not require R(X*)=0.

For identity projection, the steps can be interpreted as a discretized saddle system associated with

    L(X,lambda) = c^T X + lambda^T R(X)
                  + (rho/2)||R(X)||^2 - (gamma/2)||lambda||^2.

Maximizing over lambda when gamma>0 yields a finite squared-residual penalty with coefficient (rho+1/gamma)/2, rather than a hard equality requirement. This interpretation does not establish convergence of the discretization.

Executed counterexample: R(x)=x-1, c=1, rho=gamma=1, eta_x=eta_lambda=0.1, identity proximal map, x0=c, lambda0=0. After 1,000 ticks, x≈0.5, lambda≈-0.5, and R≈-0.5. The trajectory is stable but infeasible. These are scalar probes of the equations, not a trained RMSNorm-based APD model. The fixed-point identity itself is independent of the choice of proximal map.

Setting gamma=0 removes this particular softening, but not the nonconvexity, projection, stability, or semantic-grounding issues.

**2.4 More ticks can get stuck or produce non-monotone residuals.**

Executed nonlinear scalar case: R(x)=x^2-1, x0=c=0, identity proximal map. Since J_R(0)=0, the primal state stays at zero, with residual -1, even though feasible roots exist at ±1. Learned initializations may avoid this example, but universal convergence is not established.

The report's monotonic-residual rejection rule is inappropriate. A separate valid convex Chambolle–Pock example with tau=sigma=0.25 and operator norm 1 decreases |R| to 0.0824 at iteration 4, then increases it to 0.1614 at iteration 5, yet reaches |R|≈4.49e-8 by iteration 500. Convergence need not mean decreasing raw feasibility error on every iteration.

**2.5 “Exact certificate” is the most serious conceptual overclaim.**

R(X)=0 certifies only equality satisfaction for the equations emitted by the compiler. The report supplies no condition relating those equations to the original question or relating the decoded answer to the latent equations. Also, ||R|| is a primal feasibility residual, not a dual residual; multipliers are not themselves a direct record of current violation.

The compiler could generate irrelevant or inconsistent constraints. It could also generate zero or nearly zero operators. The answer loss may discourage some degenerate solutions, but it does not turn a learned residual into a sound verifier. Rescaling R to epsilon R preserves its zero set while making squared residuals arbitrarily small; this also reduces a residual-decay regularizer without demonstrating more correct reasoning. Numerical example: epsilon=1e-6 reduces a squared residual of 1 to 1e-12.

A sound certificate needs independently grounded semantics or a checked translation into a constraint language, calibrated residuals, appropriate optimality/feasibility conditions, and verification after discrete decoding. Continuous relaxation can satisfy latent equalities while a rounded or freely generated answer violates the actual problem.

**2.6 The training claims exceed what the losses ensure.**

A finite-data Lyapunov penalty encourages, but does not guarantee, contraction on unseen states or longer test-time trajectories. The allowed alpha range is not specified. Hard TopK edge membership needs a defined topology-learning method. Truncated BPTT and losses at earlier trajectory steps need a precise gradient schedule. None of these issues makes training impossible, but the report is not implementation-complete.

**3. FLOP audit**

Under the report's convention that a multiply-add costs two FLOPs, I substituted its exact reference dimensions into its displayed formula. These are arithmetic recalculations of an incomplete model, not corrected end-to-end measurements.

| Quantity | Supplied table | Its own formula evaluated |
|---|---:|---:|
| Compilation | 450,000,000 | 251,658,240 |
| Tick plus residual check | 4,320,000 | 3,416,064 |
| First cached AR reasoning token, context 512 | 419,000,000 | 436,207,616 |
| Shared dense prefill, excluding attention | about 206 billion | 206,158,430,208 |

Thus the 97× number is not reproducible from the given formula and dimensions. The recalculated marginal ratio is about 128×, which does not strengthen the accuracy argument: an iteration and an AR token are not equivalent units of reasoning.

The formula is incomplete or ambiguous in several ways:

- It does not specify whether pooling reuses encoder keys/values. New dense K/V projections can cost much more than the listed pooling term.
- A tick evaluates a residual at X, a Jacobian-transpose product, and a residual at 2X_next-X. Bilinear terms and their derivatives are not fully counted.
- The dense micro-proximal map costs quadratic work in d_v. The claimed O((N_v+N_c) r d_v) scaling omits that term. The displayed cost includes a quadratic term for primal plus dual slots, although only a primal MLP is defined.
- A decoder must pay for its actual attention, vocabulary projection, and generated tokens. The report does not fully specify this decoder or its fairness against the baseline decoder.
- Prompt-attention work is absent from the simple 2PL prefill estimate; many shared costs may cancel in a comparison but they still belong in a complete total.
- Sparse operations, repeated tiny kernels, and serial dependencies can have poor utilization. FLOPs alone do not establish latency or energy gains.

The general possibility of a much cheaper inner solver is real. But marginal cost per tick is not an end-to-end speedup, and certainly not an accuracy gain. Using its own formula, compilation plus 64 ticks is only about 0.228% of shared dense-prefill cost before readout; this illustrates why total-budget curves differ from marginal-step comparisons.

**4. Could it beat AR at the same compute?**

Possibly, on restricted problems whose complete relevant rules fit a compact constraint system, whose compiler is accurate, and whose chosen solver reaches useful solutions. The mechanism would be algorithmic specialization: reuse a compact compiled operator instead of spending full-backbone compute on each reasoning token. There is no current accuracy evidence for this proposal.

Failure modes are substantial: incorrect compilation; insufficient slots or rank; nonlinear local traps; soft or fractional solutions that fail discrete decoding; and problems requiring new facts, new variables, or changing structure during reasoning. More iterations cannot generally repair a wrongly compiled problem.

The stated synthetic modular-equation/3-SAT benchmark also needs an explicit representation. Real-valued equality residuals do not automatically implement finite-field arithmetic or Boolean integrality; degree-two factors may need auxiliary variables for higher-arity logic. Do not silently grant an oracle compiler or hard-coded task solver while comparing against an unassisted AR model.

An AR language model can also emit a compact specification and invoke a solver, as SatLM demonstrates. Therefore distinguish three claims: beating standalone AR inference; beating AR plus comparable solver access; and improving over existing differentiable optimization architectures. Only the last two start to isolate this architecture's contribution.

**5. A repaired starting point and decisive pilot**

For a mathematically controlled first experiment, drop the bilinear term and arbitrary learned proximal map. Let the compiler produce A_x,b_x and a convex preference g_x; solve min g_x(z) subject to A_x z=b_x using genuine proximal operations and step sizes satisfying the appropriate operator-norm condition. A standard primal-dual iteration is:

    lambda_next = lambda + sigma (A_x z_bar - b_x)
    z_next = prox_(tau g_x)(z - tau A_x^T lambda_next)
    z_bar_next = 2 z_next - z

For the standard convex setting, appropriate assumptions including a saddle point and tau*sigma*||A_x||^2<1 support convergence. They do not certify that a neural compiler translated the question correctly. This repair is explicitly a differentiable optimization layer, so its novelty claim becomes narrower, not stronger.

Start with generated rational linear systems expressed through controlled paraphrases, with known variable/constraint structure and exact answers. Separate two stages:

1. Oracle constraints: verify the solver, compare with direct linear solving and existing first-order solvers, and test longer execution budgets. This validates only the solver.
2. Learned compilation: require independently checked constraints or checkable structured outputs. Measure translation fidelity, final answer correctness, residual calibration, and whether extra solver iterations add value after controlling for compiler accuracy.

Necessary controls include AR CoT and cached sampling; AR-to-specification plus the same solver; learned compilation plus a conventional solver; a differentiable optimization-layer baseline; primal-only iterations; zero-tick and shuffled-operator controls to detect readout bypass; and comparable-capacity static message passing. Comparing only against a larger per-tick RRN MLP confounds operator conditioning with cost and capacity.

Report total inference compute, latency, total/active parameters, training compute and supervision, multiple seeds, paired uncertainty intervals, and held-out structure/paraphrases. Predefine a useful effect size, but do not use an unsupported universal +3 percentage-point threshold or per-tick residual monotonicity as proof of success or failure.

**Decision:** Do not describe APD-CCN as a verified novel architecture or as a certified reasoning system. Correct it, then test whether learned operator compilation produces an accuracy/compute advantage over both conventional solving and AR-to-solver baselines. That specific result could justify a contribution; the current report does not establish it.
