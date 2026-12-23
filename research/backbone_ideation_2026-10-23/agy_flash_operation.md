### Mechanism 1: Symplectic Dispersive Wave-Collision Lattice (SDWL)

**Plain-language idea:**  
Information is represented as continuous wavepackets traveling along a closed 1D physical wave ring. Rather than emitting intermediate verbal tokens or attending across past sequence history, reasoning occurs when counter-propagating wavepackets collide at spatial sites. A learned non-linear potential governs these collisions, inducing amplitude-dependent phase shifts, destructive cancellations, or bound soliton envelopes that act as continuous, non-destructive logic gates. Multi-step reasoning unrolls by letting wavepackets propagate and collide across time ticks without expanding memory.

**Persistent state:**  
A discretized 1D periodic ring of $L$ spatial sites holding generalized coordinates $\mathbf{q} \in \mathbb{R}^{L \times d}$ and conjugate momenta $\mathbf{p} \in \mathbb{R}^{L \times d}$ ($2Ld$ floats total), plus step clock $\tau$.

**What one operation reads/changes:**  
A 3-point local symplectic integration step. It reads momentum $\mathbf{p}_i^{(t)}$ and spatial stencil $(\mathbf{q}_{i-1}^{(t)}, \mathbf{q}_i^{(t)}, \mathbf{q}_{i+1}^{(t)})$ at site $i$, updating $(\mathbf{p}_i^{(t+1)}, \mathbf{q}_i^{(t+1)})$ via:
$$\mathbf{p}_i^{(t+1)} = \mathbf{p}_i^{(t)} + \Delta \tau \left[ \frac{\mathbf{D}}{\Delta x^2} (\mathbf{q}_{i+1}^{(t)} - 2\mathbf{q}_i^{(t)} + \mathbf{q}_{i-1}^{(t)}) - \nabla_{\mathbf{q}} V_\theta(\mathbf{q}_i^{(t)}) \right]$$
$$\mathbf{q}_i^{(t+1)} = \mathbf{q}_i^{(t)} + \Delta \tau \, \mathbf{M}^{-1} \mathbf{p}_i^{(t+1)}$$
where diagonal $\mathbf{D}, \mathbf{M} \in \mathbb{R}^{d \times d}$ govern dispersion and inertia, and $V_\theta: \mathbb{R}^d \to \mathbb{R}$ is a shallow multi-well MLP potential.

**Small worked example:**  
Premise packet $A$ moves rightward; implication packet $A \to B$ moves leftward. At $t=50$, they collide at site $L/2$. Nonlinear resonance annihilates packet $A$ and emits a stable rightward soliton packet $B$, which continues propagating to trigger downstream collisions.

**Non-Transformer input/output path:**  
*Input:* Prompt tokens are mapped by a 1D depthwise-separable convolutional encoder into spatial wavepackets $\mathbf{q}(x)$ with directional momenta $\mathbf{p}(x)$.  
*Output:* After $T$ ticks, a fixed sensor window $[0, K]$ linearly projects displacement $\mathbf{q}$ via $\mathbf{W}_v \in \mathbb{R}^{|\mathcal{V}| \times Kd}$ to vocabulary logits.

**Potential saving and break-even vs. AR:**  
One 3-point stencil step across $L=512, d=512$ requires $O(Ld) \approx 5 \times 10^5$ FLOPs. A 7B AR forward pass costs $\approx 1.4 \times 10^{10}$ FLOPs/token. Running 1,000 wave ticks costs $\approx 5 \times 10^8$ FLOPs—under 4% of a *single* AR token forward pass. Break-even assumption: On complex deduction requiring deep verification, SDWL executes 28,000 collision ticks for the FLOP budget of a single AR token, resolving multi-hop premises through continuous interference without KV-cache memory bandwidth bottlenecks.

**Closest prior mechanism & difference:**  
Closest real prior art: Continuous Hopfield Networks and Neural ODEs. Novelty unestablished. Difference: Prior methods are dissipative systems that relax to static point attractors (over-smoothing). SDWL is an energy-conserving Hamiltonian wave system where localized wavepackets preserve identities and interact dynamically over thousands of ticks.

**Likely failure & falsification experiment:**  
Failure: Nonlinear thermalization (energy equipartition across high-frequency Fourier modes degenerating into chaotic noise).  
Falsification: Propagate two semantic wavepackets through 500 collision ticks with distractor waves; if probe decoding accuracy of initial token identities drops below an unperturbed baseline, non-destructive wave computation is falsified.

---

### Mechanism 2: Bilateral Tropical-Algebraic Morphological Stencil (TAMS)

**Plain-language idea:**  
Instead of soft attention or linear combinations that diffuse information over long depths, reasoning is framed as exact dynamic programming over a multi-track continuous register. The primitive operation is a bilateral tropical-algebraic morphological transformation: adjacent tracks interact via channel-wise $(\max, +)$ convolution combined with an invertible affine residual pass. Because tropical algebra calculates exact shortest paths and extremal frontiers without smoothing, discrete logical deductions, variable bindings, and reachability chains propagate across tracks over thousands of inference ticks with zero numerical drift or saturation.

**Persistent state:**  
A fixed 1D array of $M$ continuous feature tracks $\mathbf{S} \in \mathbb{R}^{M \times D}$ ($MD$ floats total, e.g., $M=64, D=512$), organized as a bounded strip, plus tick counter $t$.

**What one operation reads/changes:**  
A 3-track local morphological stencil. It reads the local window $(\mathbf{S}_{i-1}^{(t)}, \mathbf{S}_i^{(t)}, \mathbf{S}_{i+1}^{(t)})$ ($3D$ floats) and updates track $\mathbf{S}_i^{(t+1)}$:
$$\mathbf{u}_i^{(t)} = \operatorname{TropConv}\left(\mathbf{S}_{i-1}^{(t)}, \mathbf{S}_i^{(t)}, \mathbf{S}_{i+1}^{(t)}; \mathbf{W}_{\text{trop}}\right)$$
$$\mathbf{g}_i^{(t)} = \sigma\left(\mathbf{W}_g [\mathbf{S}_{i-1}^{(t)}; \mathbf{S}_i^{(t)}; \mathbf{S}_{i+1}^{(t)}]\right)$$
$$\mathbf{S}_i^{(t+1)} = (1 - \mathbf{g}_i^{(t)}) \odot \mathbf{S}_i^{(t)} + \mathbf{g}_i^{(t)} \odot \left(\mathbf{u}_i^{(t)} + \mathbf{W}_a \mathbf{S}_i^{(t)}\right)$$
where tropical convolution computes channel $c$ via sparse channel neighborhood $\mathcal{C}(c)$:
$$u_{i, c}^{(t)} = \max_{k \in \{-1, 0, 1\}} \max_{d \in \mathcal{C}(c)} \left( S_{i+k, d}^{(t)} + W_{k, c, d} \right)$$
It reads $3D$ values and writes $D$ values using only float additions and comparisons.

**Small worked example:**  
Track 1 holds encoded premise $P$; Track 3 holds rule $P \to Q$. At tick 1, the stencil at track 2 computes the tropical offset difference. The max-plus operator selects the active rule match without softmax softening, instantiating consequence $Q$ on Track 2. At tick 2, Track 2 propagates $Q$ to interact with rule $Q \to R$ on Track 4.

**Non-Transformer input/output path:**  
*Input:* Prompt tokens are embedded and projected onto the $M$ tracks via a non-Transformer causal 1D convolutional filter bank.  
*Output:* After $T$ stencil updates across the lattice, designated answer tracks $\mathbf{S}_{\text{out}}$ are multiplied by a linear readout matrix $\mathbf{W}_v \in \mathbb{R}^{|\mathcal{V}| \times D}$ to produce vocabulary logits.

**Potential saving and break-even vs. AR:**  
With $M=64, D=512$, and sparse neighborhood $|\mathcal{C}|=8$, one stencil update across all tracks takes $64 \times 3 \times 8 \times 512 \approx 7.8 \times 10^5$ operations (adds + comparisons). Compared to a 7B AR forward pass ($\approx 1.4 \times 10^{10}$ FLOPs/token), 1,000 tropical ticks cost $\approx 7.8 \times 10^8$ operations—less than 6% of *one* AR token pass. Break-even assumption: On multi-constraint problems where AR requires generating a 60-token chain-of-thought ($\approx 8.4 \times 10^{11}$ FLOPs), TAMS executes over 1,000,000 deduction ticks at identical compute, evaluating constraint paths without KV-cache expansion.

**Closest prior mechanism & difference:**  
Closest real prior art: Tropical Neural Networks / Morphological Perceptrons. Novelty unestablished. Difference: Prior tropical nets are shallow feedforward classifiers replacing standard linear layers. TAMS formulates tropical max-plus convolution as a **recurrent bilateral dynamical stencil over continuous multi-track state**, creating a non-diffusive dynamic programming reasoning engine.

**Likely failure & falsification experiment:**  
Failure: Gradient starvation during backpropagation (non-differentiable argmax operations yield zero gradients almost everywhere, impeding end-to-end learning).  
Falsification: Train TAMS on a 5-hop deduction benchmark with smooth-max relaxation during training; if frozen evaluation accuracy stalls at random guess while a gated linear recurrent baseline learns, the trainable tropical reasoning hypothesis is falsified.

---

### Three-Row Contrast Against Excluded Families

| Excluded Family | Contrast with Proposed Mechanisms (SDWL & TAMS) |
| :--- | :--- |
| **1. Mutable Pointer/Link Graph & Learned Cursor Hops** (Per-token pointer graphs, cursor traversal, path compression) | **Neither proposal uses graphs, pointers, token links, cursors, or path compression.** Both proposals operate on fixed geometric coordinate structures (a 1D continuous wave ring in SDWL; a fixed 1D multi-track strip in TAMS). Information transport occurs exclusively via physical wave propagation or local spatial convolution stencils, not pointer dereferencing. |
| **2. Token/Text/Cell Rewriting in Small Windows** (Dirty flags, tension scheduling, cell insertion/deletion, summary cells) | **Neither proposal rewrites discrete text/token cells or schedules events via tension/dirty flags.** The state dimensionality and coordinate allocation remain strictly invariant. SDWL evolves continuous displacement and momentum via 2nd-order Hamiltonian ODEs; TAMS evolves continuous channel vectors via static $(\max, +)$ stencils without insertions, deletions, or summary cell compression. |
| **3. Unordered Fact Entries Reacting in Pairs** (Quantized/hash ports, consumption/production rules, chemical chaining) | **Neither proposal uses an unordered fact pool, hash/codebook ports, pairwise reactions, consumption/production rules, or chemical chaining.** Both proposals maintain strictly ordered spatial continuum topologies (periodic ring / linear track lattice). Updates are structured 3-point differential/morphological stencils executing wave mechanics or dynamic-programming Bellman sweeps. |
