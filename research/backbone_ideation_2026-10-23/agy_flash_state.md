### Mechanism 1: Unitary Continuous Wavefield Resonator (UCWR)

#### Plain-Language Idea
Reasoning is formulated as continuous wave mechanics on a 2D compact torus ($\mathbb{T}^2$). Instead of discrete token slots or an unstructured vector, information is stored as continuous spatial wavepackets and phase fringes. One inference tick is a unitary pseudo-differential step (alternating frequency dispersion and continuous spatial phase modulation). Reasoning proceeds not by emitting sequential tokens, but through wave interference: compatible premises interfere constructively at predictable harmonic beat frequencies, while incompatible paths dephase. Additional test-time compute simply propagates the wave simulation further in time, allowing multi-hop resonances to stabilize into detectable standing waves.

#### Persistent State
A 3D complex spectral tensor $\widehat{\Psi} \in \mathbb{C}^{K \times K \times D}$ representing 2D spatial-frequency Fourier modes ($k_x, k_y \in \{-K/2, \dots, K/2-1\}$) across $D$ channels (e.g., $K=16, D=512$). It maintains an exact conserved $L_2$ norm $\|\widehat{\Psi}\|_F = 1$, holding continuous field distributions without discrete slot boundaries or sequence-length dependencies.

#### Exactly What One Operation Reads and Changes
- **Reads**: The frequency tensor $\widehat{\Psi}_t$.
- **Operation**: A split-step unitary Fourier evolution:
  $$\widehat{\Phi}_{k_x, k_y} = \widehat{\Psi}_{t, k_x, k_y} \odot \exp\left(-i \, \omega(k_x, k_y) \, \Delta t\right), \quad \omega(k) = \alpha (k_x^2 + k_y^2)$$
  $$\psi(x, y) = \text{2D-IFFT}(\widehat{\Phi})$$
  $$\psi'(x, y) = \psi(x, y) \odot \exp\left(i \, g(|\psi(x, y)|^2) \, \Delta t\right)$$
  $$\widehat{\Psi}_{t+1} = \text{2D-FFT}(\psi')$$
  where $g: \mathbb{R}^D \to \mathbb{R}^D$ is a learned pointwise phase-modulation function.
- **Changes**: Updates all $K^2 \times D$ Fourier coefficients simultaneously. Because phase factors have unit modulus and the FFT is unitary, the $L_2$ norm is strictly conserved: $\|\widehat{\Psi}_{t+1}\|_F = \|\widehat{\Psi}_t\|_F$.

#### Small Worked Example
Task: "A connects to B; B connects to C; C connects to D. What reaches D from A?"
Encoding injects wavepackets at coordinates $(k_A, k_B, k_C, k_D)$ with relational phase shift $\Delta k$.
- Tick 1: Dispersion causes adjacent packets to overlap spatially.
- Tick 2: Nonlinear phase-modulation produces an intermodulation beat at frequency $k_A + 2\Delta k = k_C$.
- Tick 3: The intermediate wave collides with $k_D$, phase-locking into a coherent third-order standing wave at $k_A + 3\Delta k = k_D$.
Readout measures the amplitude at $k_D$ given probe $k_A$.

#### Non-Transformer Input/Output Path
- **Input**: Tokens $w_1, \dots, w_N$ are projected to spatial Gaussians with center $(x_i, y_i)$ and carrier frequency $k_i$. Their analytical Fourier transforms accumulate into $\widehat{\Psi}_0 = \sum_{i=1}^N \mathcal{F}\{\mathcal{N}(x_i, y_i) e^{i k_i \cdot x}\} \odot e_{w_i}$.
- **Compute**: Execute $T$ autonomous split-step ticks on $\widehat{\Psi}$.
- **Output**: Linear projection of the field inner product with learned vocabulary harmonic templates: $\text{logits}_w = \text{Re}\langle \widehat{\mathbf{E}}_w, \widehat{\Psi}_T \rangle$.

#### Concrete Potential Saving and Break-Even Assumption
- **Cost**: A 2D FFT on $K \times K$ with $D$ channels takes $O(K^2 \log K \cdot D)$ FLOPs. For $K=16, D=512$, one tick costs $\approx 1.05 \times 10^6$ FLOPs, independent of prompt length $N$.
- **AR baseline**: Attending to $N=4096$ cached tokens across 12 layers takes $\approx 5 \times 10^7$ FLOPs per generated token.
- **Saving**: A 30-tick wave run costs $\approx 3.1 \times 10^7$ FLOPs—less than generating a *single* AR token—while simultaneously resolving multi-hop cross-context interference.
- **Break-even assumption**: Multi-hop associative reasoning tasks where $N \ge 2048$ and hops $\ge 4$, assuming frequency resolution $K=16$ provides sufficient phase margin to prevent mode aliasing.

#### Closest Prior Mechanism and Difference
- **Closest prior art**: Fourier Neural Operators (FNO) and continuous optical reservoir models / Holographic Reduced Representations (HRR). Novelty unestablished.
- **Structural difference**: FNO is an offline feedforward PDE solver mapping boundary conditions to solutions without autonomous recurrent ticks; HRR uses static 1D vector circular convolutions. UCWR is an autonomous split-step Hamiltonian dynamical system where nonlinear dispersion and continuous spatial phase-locking act as an iterative reasoning engine.

#### Likely Failure and Minimal Falsification Experiment
- **Likely failure**: Harmonic intermodulation crowding. When the number of active entities exceeds $K^2$, nonlinear mixing creates spurious beat frequencies that overwhelm the target standing wave.
- **Minimal falsification**: Train on a random DAG reachability task with $M$ distractor paths. Measure readout accuracy as distractors scale from 4 to 32. If accuracy degrades faster than $O(1/M)$ compared to an equivalent parameter recurrent baseline, the mechanism fails due to spectral mode congestion.

---

### Mechanism 2: Unitary Endomorphism Doubling Flow (UEDF)

#### Plain-Language Idea
Instead of storing memories as vectors or slots, the persistent state is an orthogonal relational operator (an endomorphism matrix) that maps concept representations to their relational implications. Standard models compose multi-hop deductions sequentially by emitting tokens one hop at a time. This mechanism performs *logarithmic relational composition*: each inference tick squares the operator while applying a Lie-bracket commutator (anti-symmetric rotational steering) and an orthogonal retraction. In $T$ inference ticks, the model resolves transitive relations spanning $2^T$ hops simultaneously across the entire semantic space without emitting intermediate tokens, with strict orthogonal volume preservation preventing vanishing or exploding activations.

#### Persistent State
An orthogonal matrix $T \in \text{O}(D)$ (where $T^T T = I_D$, e.g., $D=512$). It acts as a continuous linear endomorphism on the semantic vector space $\mathcal{V} = \mathbb{R}^D$. It contains no slot addresses, no token indices, and no key-value partitions; knowledge is stored in the geometric rotation group action of the latent space.

#### Exactly What One Operation Reads and Changes
- **Reads**: Current orthogonal operator $T_t \in \text{O}(D)$.
- **Operation**:
  1. Computes skew-symmetric generator $\Omega_t \in \mathfrak{so}(D)$ via a learned commutator:
     $$\Omega_t = W T_t - T_t^T W^T, \quad W \in \mathbb{R}^{D \times D}$$
  2. Applies Lie-algebraic rotational modulation:
     $$\widetilde{T}_t = T_t \cdot \exp(\Omega_t \Delta \tau) \approx T_t \cdot \left(I - \frac{1}{2}\Omega_t\right)^{-1}\left(I + \frac{1}{2}\Omega_t\right)$$
  3. Computes relational self-composition (doubling):
     $$M_{t+1} = \widetilde{T}_t \cdot \widetilde{T}_t$$
  4. Retracts back to the orthogonal group via Newton-Schulz polar decomposition:
     $$T_{t+1} = \text{Polar}(M_{t+1}) = M_{t+1} \left( M_{t+1}^T M_{t+1} \right)^{-1/2}$$
- **Changes**: Replaces $T_t$ with $T_{t+1} \in \text{O}(D)$. All singular values remain identically 1, guaranteeing exact norm and volume preservation ($\det(T) = \pm 1$).

#### Small Worked Example
Task: 8-hop implication chain $X_0 \to X_1 \to X_2 \to \dots \to X_8$.
Input encodes 1-hop transition operators into $T_0$.
- Tick 1 ($T_1$): Self-composition computes 2-hop transitions ($X_0 \to X_2, X_2 \to X_4$, etc.).
- Tick 2 ($T_2$): Doubling computes 4-hop transitions ($X_0 \to X_4, X_4 \to X_8$).
- Tick 3 ($T_3$): Doubling computes 8-hop transitions ($X_0 \to X_8$).
In 3 inference ticks ($2^3 = 8$), the operator directly connects $X_0$ to $X_8$. Querying $T_3 X_0$ yields $X_8$ in a single matrix-vector product.

#### Non-Transformer Input/Output Path
- **Input**: Tokens $w_1, \dots, w_N$ map to rank-1 transition pairs: $T_0 = \text{Polar}\left(I_D + \sum_{i=1}^{N-1} u_{w_{i+1}} v_{w_i}^T\right)$, establishing the base 1-hop orthogonal operator.
- **Compute**: Execute $K$ autonomous doubling ticks: $T_0 \to T_1 \to \dots \to T_K$.
- **Output**: For query vector $q \in \mathbb{R}^D$ (e.g., entity $X_0$), compute $y = T_K q$ and project to vocabulary: $\text{logits} = \mathbf{E}_{\text{vocab}} y$.

#### Concrete Potential Saving and Break-Even Assumption
- **Cost**: Matrix multiplication and Newton-Schulz polar retraction on $D \times D$ cost $\approx 4 D^3$ FLOPs. For $D=512$, one tick costs $4 \times (512)^3 \approx 5.3 \times 10^8$ FLOPs.
- **AR baseline**: Resolving an 8-hop chain via chain-of-thought requires generating $\approx 64$ tokens. Over a 4096-token context with 12 layers ($D=1024$), each token costs $\approx 10^8$ FLOPs, totaling $\approx 6.4 \times 10^9$ FLOPs.
- **Saving**: 3 doubling ticks cost $3 \times 5.3 \times 10^8 \approx 1.6 \times 10^9$ FLOPs—a $\approx 4\times$ reduction in total FLOPs compared to AR CoT, scaling exponentially as hop count increases ($2^T$ vs linear AR steps).
- **Break-even assumption**: High-depth relational reasoning ($\ge 8$ hops) where intermediate verbalization is unnecessary, assuming dimension $D=512$ provides sufficient rank capacity to prevent destructive subspace interference.

#### Closest Prior Mechanism and Difference
- **Closest prior art**: Fast Weight Programmers (FWP) / Linear RNN accumulators and Matrix Transitive Closure. Novelty unestablished.
- **Structural difference**: FWPs update an accumulator linearly token-by-token during reading and cannot reason autonomously at test-time; standard transitive closure is a discrete Boolean operation. UEDF is a continuous autonomous Lie-group dynamical system performing continuous doubling contractions coupled with anti-symmetric rotational steering and polar manifold retractions.

#### Likely Failure and Minimal Falsification Experiment
- **Likely failure**: Subspace superposition interference (operator saturation). Squaring $T$ superposes all $2^k$-hop paths indiscriminately; in graphs with dense cyclic paths, divergent loops can destructively rotate the target subspace away from the readout direction.
- **Minimal falsification**: Test on synthetic $k$-hop reasoning with variable graph density (clique factor from 0.1 to 0.9). If accuracy collapses when cyclic distractors exceed tree paths, the mechanism lacks selective path isolation.

---

### Contrast with Excluded Families

| Excluded Family | How Mechanism 1 (UCWR) Differs | How Mechanism 2 (UEDF) Differs |
| :--- | :--- | :--- |
| **1. Mutable pointer/link graph per token; learned cursor hops; memoized reference lookup.** | Uses a continuous 2D spatial-frequency wavefield over a torus with zero tokens, nodes, pointers, or cursors; information propagates via physical wave dispersion and spatial interference fringes. | Uses a single global orthogonal operator matrix ($T \in \text{O}(D)$) without nodes, edges, or cursors; information composes globally via matrix doubling and Lie-bracket rotations. |
| **2. Asynchronous event-driven local token/text/cell rewriting; dirty flags; window editing.** | Uses a synchronous, globally coupled split-step Fourier unitary transform across all frequencies simultaneously; no windows, no cells, no dirty flags, no text rewriting. | Uses dense algebraic matrix multiplication and polar group retraction over the entire representation space simultaneously; no local windows, no text editing, no cell deletion. |
| **3. Unordered fact/token pool reacting in pairs through quantized/hash ports; production rules.** | Stores information holistically in continuous phase angles and Fourier amplitudes across a continuum; no discrete entries, no hash ports, no pairwise reaction rules. | Stores knowledge in the continuous geometric rotation group action of an endomorphism; all transitive relations compose simultaneously via operator squaring, not pairwise entry matching or rule production. |
