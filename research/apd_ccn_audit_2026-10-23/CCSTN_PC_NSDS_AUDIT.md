**CCSTN and PC-NSDS audit — 23 October 2026**

**Scope:** Follow-up to the APD-CCN audit in `AUDIT.md`. Examined the original TeX lines 158–213 and corresponding PDF pages 4–5. Reviewed primary sources and executed the mathematical probes in `check_other_candidates.py`, with results in `other_checks.json`. These are not trained-model benchmarks. Proposed repairs are identified as repairs; an unspecified operation is not silently assumed to have favorable properties.

**Executive assessment**

| Candidate | Novelty assessment | Mathematical assessment | Equal-compute outlook |
|---|---|---|---|
| CCSTN | Learned sheaf maps and diffusion are established. Prompt-to-latent-graph compilation plus the particular hypothesis mechanism might be a new combination, but priority is not established. | The basic weighted sheaf energy is valid. Its interpretation as an unsatisfiability certificate is false without extra conditions; the full update is incomplete. | Plausible specialization for relational consistency, with no accuracy evidence. Compare with existing sheaf models and direct/iterative linear solving. |
| PC-NSDS | Especially close to the Schur-based nnRNN architecture from 2019. Prompt-dependent synthesis and the specific sparse block parameterization are the remaining potential distinctions. | The spectral-radius claim is correct for its linear core. It does not prove the stated nonlinear recurrence stable, prevent gradient amplification, or imply settling within B ticks. | Very inexpensive small recurrent core is plausible. Cost alone says little about its reasoning capacity; a language decoder and compiler must also be counted. |

**1. CCSTN: closest prior work**

[Neural Sheaf Diffusion, Bodnar et al., NeurIPS 2022](https://arxiv.org/abs/2202.04579) already learns restriction maps from node features and performs sheaf diffusion. Section 5 defines F_(v<=e)=Phi(x_v,x_u), not just a manually selected fixed geometry. Its models address heterophily and asymptotic behavior. Consequently, learning transport maps and evolving node states are existing mechanisms. The possible new combination is a text-to-latent-graph compiler, frozen per-prompt maps, and a specifically defined competing-hypothesis execution rule. It needs comparison to those models; the current description does not establish an unexplored frontier.

The report links arXiv:2502.15476 as if it were the named 2020/2022 sheaf paper. That identifier is actually [Sheaf theory: from deep geometry to deep learning, Ayzenberg et al., 2025](https://arxiv.org/abs/2502.15476), a survey. It is real, but the citation attribution is mismatched. The relevant 2022 primary source is arXiv:2202.04579.

[Artificial Kuramoto Oscillatory Neurons, 2024/ICLR 2025](https://arxiv.org/abs/2410.13821) also deserves a direct control: it uses iterative synchronization and permits attentive connectivity. It is not equivalent to CCSTN, but comparing only against a static-weight caricature is insufficient.

**2. CCSTN: what is mathematically valid**

For fixed restriction maps, positive edge/hypothesis weights, and a consistent vectorization, the energy

    E(S) = 1/2 sum_e,m omega_(e,m) ||F_(u,e) S_(u,m) - F_(v,e) S_(v,m)||^2

is nonnegative and its gradient is the weighted sheaf Laplacian applied to S. The expanded edge update has the expected adjoint-map structure. With different weights for each hypothesis, use a separate Laplacian L_m per column, or explicitly lift the operator over the hypothesis dimension; the shorthand delta^T diag(omega) delta needs this convention.

**3. CCSTN: false or unsupported claims**

**3.1 A homogeneous linear sheaf always has the zero global section.** The equation delta S=0 always admits S=0. Zero energy at a particular S means that S is a section, not that a nontrivial or semantically valid solution to the question exists. The statement “zero iff a global section exists” is therefore vacuous as an existence certificate in this unconstrained homogeneous setup.

Executed signed-triangle example: s1=s2, s2=s3, s3=-s1. Its only unconstrained global section is zero. Plain stable heat diffusion starting at (1,1,1) reduces energy from 2 to about 4.68e-28 after 300 ticks by collapsing the state norm to about 3.06e-14. If each scalar must instead be ±1, no solution exists and the minimum energy is 2. Thus near-zero unconstrained energy cannot certify satisfiability of the nonzero discrete problem.

This is a counterexample to the claimed energy interpretation, not an execution of the unspecified CayleyProj network. A precise nonzero/orthonormal manifold or fixed boundary values could prevent zero collapse. It would then be necessary to define and analyze that different constrained problem.

**3.2 Cohomology does not supply the missing semantics.** The homogeneous kernel concerns H^0. With specified inhomogeneous edge data, existence can instead require that a datum belong to image(delta), with an obstruction in a corresponding quotient. The report provides neither such grounded data nor a proof that the latent spaces and restrictions faithfully encode its natural-language problem. General “frustration” is not automatically a sound logical contradiction certificate.

**3.3 The added terms invalidate a plain heat-flow convergence argument.** For the unprojected, unanchored Euler update S_next=(I-eta L)S with L positive semidefinite, stable decay on positive modes requires 0<eta<2/lambda_max(L). The report does not specify an appropriate step constraint. In the triangle above lambda_max=4; eta=0.6 increases energy from 6 to over 4.2 million in 20 ticks.

With Gamma=0 and identity projection, anchoring changes the equilibrium to (eta L+beta I)S*=beta S0. It need not lie in ker(L). On one ordinary identity edge with eta=beta=0.1 and S0=(1,-1), the equilibrium is (1/3,-1/3), retaining residual 2/3. It is a fidelity/consistency compromise, not an exact consistency solve.

The general S Gamma(S) term need not descend the stated energy. Its sign, Jacobian, and relation to a common objective are unspecified. CayleyProj is likewise undefined: a Cayley transform is normally constructed from a square skew-symmetric generator, whereas the supplied argument is a rectangular d_s by p state. A suitable Stiefel retraction is possible, but it needs a manifold, tangent construction, algorithm, and cost. No convergence theorem for the full update is given.

**3.4 Hypothesis selection and training are incomplete.** Energy uses learned omega_(e,m), while final hypothesis selection omits those weights. These rankings can disagree. Unconstrained learned maps can vanish and positive learned weights can approach zero. Separate columns can collapse to the same hypothesis absent a defined diversity/manifold mechanism. “Contrastive harmonic-section loss” does not specify how a discrete correct trace is embedded into a nondegenerate kernel or how incorrect solutions are excluded. These are missing architectural and training definitions, not just implementation details.

**4. CCSTN: computation and plausible niche**

Take the report's M=64, p=4, d_s=32, and assume d_e=32 and 256 unique undirected edges. Dense restriction-map application and its adjoint cost roughly 8|E|d_e d_s p = 8.39 million FLOPs per tick, before the projection, hypothesis mixer, encoder, compiler, graph construction, and decoder. Two maps per edge require generating 524,288 scalar entries. A straightforward dense projection from a 1,024-wide representation to these entries would itself involve about 1.07 billion FLOPs; sharing or structured maps could lower this.

These are illustrative partial counts, not speedup claims. Edge orientation/counting conventions must be stated. A fixed linear sheaf relaxation also has conventional sparse linear-system and iterative-solver alternatives; repeated neural ticks are not its only implementation.

Possible application: relational alignment with incompatible local coordinate frames, fixed boundaries, and independently checkable global consistency. Before claims about general reasoning, compare with learned sheaf diffusion, ordinary connection-Laplacian methods, a matched small recurrent/GNN core, and AR-to-structured-constraints plus the same solver.

**5. PC-NSDS: a much closer precedent than the report identifies**

[Non-normal Recurrent Neural Network (nnRNN), Kerg et al., NeurIPS 2019](https://arxiv.org/abs/1905.12080) explicitly parameterizes recurrent connectivity as V=P Theta P^T, Theta=Lambda+T, separating diagonal/block-diagonal dynamics from a strictly triangular non-normal part. It studies transient cascades, expressivity, information propagation, and gradients. Section 3.3 explicitly warns that the construction does not necessarily prevent gradient explosion.

This is not merely inspiration: it closely matches the proposed core parameterization. A learned prompt-to-operator compiler and constrained sparse low-rank block structure might be a useful extension, but they need comparison to input-conditioned nnRNN/HyperNetwork controls. The current evidence does not establish that particular extension's novelty. DeltaProduct is a real neighboring paper, but nnRNN is a more direct architectural comparison.

**6. PC-NSDS: true linear theorem, invalid extrapolations**

**6.1 The linear core's spectral radius is controlled.** If each R_b=gamma_b exp(S_b-S_b^T) with 0<gamma_b<1, then exp of the skew-symmetric generator is orthogonal. A block-upper-triangular D+U has eigenvalues equal to those of its diagonal blocks, giving rho(D+U)=max_b gamma_b<1. A fixed affine linear recurrence z_next=(D+U)z+h therefore converges to a unique fixed point. This is a valid mathematical property. R_b is a scaled orthogonal matrix, not generally itself skew-symmetric.

**6.2 Spectral stability does not prevent arbitrarily large finite-time amplification.** For

    T = [[0.9, 100], [0, 0.9]],

rho(T)=0.9 and the strictly upper part satisfies U^2=0. Nevertheless, the off-diagonal of T^k equals 100 k (0.9)^(k-1). It reaches about 387.42 at tick 10. As the coupling grows, this finite-time gain can grow without changing the eigenvalues. For a linear recurrence the state-to-state derivative is T^k, so the same example defeats an unconditional “no gradient explosion” inference.

**6.3 U^B=0 does not imply settling within B ticks for D+U.** The same B=2 example has T^2=[[0.81,180],[0,0.81]], not zero, and peaks after B. Diagonal recurrence permits repeated residence in a block between directed transfers. B bounds strictly triangular transfers along a path; it does not bound elapsed recurrence time. Constant injection h and nonlinear gates further separate execution from a nilpotent one-shot cascade.

**6.4 LayerNorm and gates change the actual stability problem.** The implemented recurrence is not multiplication by the proved-stable T. Its Jacobian includes normalization, state-dependent gates, and residual mixing. A concrete specialization uses one two-dimensional block, R=0.5I, U=h=0, alpha=0.5, and ordinary unit-gain zero-bias LayerNorm with epsilon=1e-5. On the centered direction (a,-a), the local Jacobian at zero is

    (1-alpha) + alpha*0.5/sqrt(epsilon) = about 79.56.

An arbitrarily small centered perturbation therefore grows despite rho(R)=0.5. Executing 100 ticks from (1e-9,-1e-9) approaches approximately (0.99998,-0.99998), rather than returning to the zero fixed point. The state remains bounded; this does not mean the zero fixed point is stable or the map contractive. The example refutes transferring the linear spectral proof to the normalized recurrence, not every possible trained variant.

**6.5 The claimed impossibility of computation by contracting systems is unjustified.** A symmetric three-node matrix with diagonal 0.2 and adjacent off-diagonals 0.2 has spectral norm at most 0.6. A signal in node 3 reaches node 1 after two applications, despite not reaching it after one. Contraction excludes particular amplification behaviors; it does not exclude multistep information propagation or all sequential computation. This elementary counterexample is not a theorem that every state machine is robustly realizable by a contraction.

**7. PC-NSDS: incomplete architecture and cost boundary**

- Q_x appears in the claimed full transition but not in its compiler or block update. Specify whether states already use the Schur basis and Q is applied only at input/output, or include its actual computation.
- Define the generated gates g_b, residual coefficients alpha_b and their bounds, rotation/exponential implementation, and the “multiplicative readout gate.” Spectral-margin regularization does not bound the Jacobian of the nonlinear recurrence.
- Upper-triangular inter-block connectivity is a directed acyclic cascade with local recurrence. Later blocks do not receive corrections from earlier ones. Repeated arbitrary bidirectional constraint negotiation would require additional structure or duplicated/unrolled stages.
- Restricting K<=B caps the proposed execution horizon. It is not a demonstration that additional ticks beyond training improve answers.
- A linear projection from a 16-dimensional terminal block does not specify variable-length language generation. Decoder costs/capacity must be explicit before comparison with language models.

For B=32, d_b=16, and at most four upper-block connections per row, there are at most 118 off-diagonal blocks. Dense local block matvecs plus rank-one edge application cost about 23,936 FLOPs per tick. This excludes gates, LayerNorm, compiler, rotation generation, possible Q transforms, and readout. It demonstrates that a small recurrent core can be cheap, not that it matches a full model's reasoning capacity.

The relevant experimental niche is bounded staged state tracking with compositional rules, known dependency depth, and measured finite-precision robustness. Compare with nnRNN, a prompt-conditioned nnRNN, a small gated recurrent core, and a compiler that directly predicts the answer. The compiled linear version also permits direct triangular solving for its fixed point; include it where the task calls for an equilibrium rather than a transient.

**8. Combined decision across all three candidates**

All three share an interesting specialization hypothesis: a large encoder builds a smaller problem-specific computational system, which runs cheaply. None currently establishes verified novelty or superior equal-compute accuracy.

For APD-CCN, remove the unsupported certificate/convergence claims and repair the solver specification. For CCSTN, define nondegenerate semantics and the projection before using energy as a verifier. For PC-NSDS, acknowledge nnRNN and analyze the actual nonlinear Jacobian and transient gains rather than just eigenvalues of an unused linear surrogate.

Any renewed proposal should provide one fully typed minimal architecture, its exact nearest-baseline distinction, a bounded theorem with explicit assumptions, and an experiment separating compiler quality from execution quality. General literature arguments and approximate FLOP ratios do not replace these requirements.
