# FilterBench — Mathematical Reference & Realizability Theorems

This document catalogs every mathematical formulation, normalization convention, synthesis algorithm, real-world physical model, and structural realizability theorem implemented in **FilterBench**.

---

## 1. Analog Prototype Approximations (`core/`)

All normalized low-pass prototypes operate in $\omega_n = \omega / \omega_c$ with cutoff $\omega_c = 2\pi f_c$ and strictly left-half-plane poles $\operatorname{Re}(p_k) < 0$.

| Family | Squared Magnitude $\|H(j\omega)\|^2$ | Band-Edge Convention at $\omega = 1$ | Key Numerical Notes & Limits |
|---|---|---|---|
| **Butterworth** | $\dfrac{1}{1 + \omega^{2N}}$ | $-3.0103\text{ dB}$ ($1/\sqrt{2}$) | Poles on left unit semicircle $p_k = e^{j\pi(2k+N-1)/(2N)}$ |
| **Chebyshev I** | $\dfrac{1}{1 + \varepsilon^2 T_N^2(\omega)}$, $\varepsilon = \sqrt{10^{R_p/10}-1}$ | $-R_p\text{ dB}$ | Poles on ellipse $p_k = -\sinh\beta\sin\theta_k + j\cosh\beta\cos\theta_k$, $\beta = \frac{1}{N}\operatorname{asinh}(1/\varepsilon)$; even-$N$ DC gain $= 1/\sqrt{1+\varepsilon^2}$ |
| **Chebyshev II** | $\dfrac{1}{1 + \left[\varepsilon_s^2 T_N^2(1/\omega)\right]^{-1}}$, $\varepsilon_s = (10^{R_s/10}-1)^{-1/2}$ | **$-R_s\text{ dB}$** (SciPy convention) | Finite $j\omega$ stopband zeros $\omega_{z,k} = \sec\frac{(2k-1)\pi}{2N}$; maximally flat passband |
| **Elliptic (Cauer)** | $\dfrac{1}{1 + \varepsilon^2 R_N^2(\xi, \omega)}$ | $-R_p\text{ dB}$ | Jacobi elliptic rational function $R_N$; equiripple in both passband ($R_p$) and stopband ($R_s$); $\lfloor N/2 \rfloor$ finite stopband $j\omega$ zeros |
| **Bessel–Thomson** | $H(s) = \dfrac{\theta_N(0)}{\theta_N(s / \omega_{3\text{dB}})}$ | $-3.0103\text{ dB}$ (`norm='mag'`) | Reverse Bessel polynomial $\theta_N(s)$; maximally flat group delay; **explicit core guard at $N \le 26$** (`np.roots` loses roots above $N=26$ due to $(2N-1)!!$ coefficient spread) |
| **Gaussian** | $\dfrac{1}{\sum_{k=0}^{N} (\omega\cdot\omega_{3\text{dB}})^{2k}/k!}$ | $-3.0103\text{ dB}$ (bisection rescaled) | LHP square-roots $p_k = -\sqrt{x_k}$ of truncated Maclaurin $M_N(x) = \sum_{k=0}^{N}(-x)^k/k!$; $\omega_{3\text{dB}} \to \sqrt{\ln 2}$; HF asymptote $\|H\|^2\omega^{2N} \to N!$ |
| **Legendre (Papoulis Class L)** | $\dfrac{1}{1 + L_N(\omega^2)}$ | $-3.0103\text{ dB}$ ($L_N(1)=1$ exact) | Bond's integral construction $L_N(\omega^2) = \int_{-1}^{2\omega^2-1} w(x)[\sum a_i P_i(x)]^2 dx$; steepest monotonic all-pole slope |

### 1.1 Analog Frequency Transformations

Let $\omega_c = 2\pi f_c$ (LP/HP) or $\omega_1 = 2\pi f_1$, $\omega_2 = 2\pi f_2$, geometric center $\omega_0 = \sqrt{\omega_1 \omega_2}$, bandwidth $B = \omega_2 - \omega_1$:

- **Lowpass:** $s_{\text{norm}} = s / \omega_c$
- **Highpass:** $s_{\text{norm}} = \omega_c / s$
- **Bandpass (order $2N$):** $s_{\text{norm}} = \dfrac{s^2 + \omega_0^2}{B s}$
- **Bandstop (order $2N$):** $s_{\text{norm}} = \dfrac{B s}{s^2 + \omega_0^2}$
- **Asymmetrical Bandpass (`--asym`, order $N_{\text{lo}} + N_{\text{hi}}$):**
  $$H_{\text{asym}}(s) = H_{\text{LP}}(s; N_{\text{lo}}, f_2) \cdot H_{\text{HP}}(s; N_{\text{hi}}, f_1)$$
  Supports all 7 families. In-band attenuation is the sum of both legs: equiripple families have worst-case ripple $2 R_p$ (pass $R_p/2$ per leg to bound total ripple to $R_p$); Chebyshev-II edges lie slightly below $-R_s$ by the opposite leg's attenuation.

### 1.2 Auto-Order Synthesis (`core/autoorder.py`)

Uses **direct dense-grid verification** (not closed-form approximations) for $N = 1 \dots 64$: returns the smallest $N$ whose *realized* filter meets $(R_p, R_s, f_{\text{stop}})$ on passband (600 pts) and stopband (400 pts) grids, guaranteeing $N-1$ fails. Supported for Butterworth, Chebyshev I, Elliptic, Gaussian, and Legendre; honestly refused for Bessel (delay-driven) and Chebyshev II (cutoff already equals $-R_s$).

---

## 2. Passive LC Ladder Synthesis (`lc*.py`, `singly_terminated.py`)

### 2.1 ABCD Chain-Matrix & S-Parameter Evaluation (`lc.py`)

Every 2-port element has a $2 \times 2$ chain matrix $M_i = \begin{pmatrix} A_i & B_i \\ C_i & D_i \end{pmatrix}$:
- Series impedance $Z(s)$: $M = \begin{pmatrix} 1 & Z(s) \\ 0 & 1 \end{pmatrix}$
- Shunt admittance $Y(s)$: $M = \begin{pmatrix} 1 & 0 \\ Y(s) & 1 \end{pmatrix}$

Total cascade $M = \prod_i M_i = \begin{pmatrix} A & B \\ C & D \end{pmatrix}$ between source $R_S$ and load $R_L$:

$$H(s) = \frac{V_{\text{out}}}{V_{\text{src}}} = \frac{1}{(A + R_S C) + (B + R_S D)/R_L}$$

$$S_{21}(s) = 2\sqrt{\frac{R_S}{R_L}}\,H(s), \qquad G_T(\omega) = |S_{21}(j\omega)|^2 = 4\frac{R_S}{R_L}|H(j\omega)|^2$$

$$Z_{\text{in},1}(s) = \frac{A R_L + B}{C R_L + D}, \qquad S_{11}(s) = \frac{Z_{\text{in},1} - R_S}{Z_{\text{in},1} + R_S}, \qquad S_{22}(s) = \frac{Z_{\text{in},2} - R_L}{Z_{\text{in},2} + R_L}$$

**Passivity law:** $|S_{11}|^2 + |S_{21}|^2 \le 1$ (equal to $1$ for lossless networks); **Reciprocity:** $S_{12} = S_{21}$.

### 2.2 Doubly-Terminated All-Pole Ladders

- **Butterworth (equal $R_S = R_L = R_0$):** Closed-form Zverev $g$-values:
  $$g_k = 2\sin\frac{(2k - 1)\pi}{2N}, \quad k = 1 \dots N$$
- **Chebyshev I (arbitrary order $N$, `lc_chebyshev.py`):**
  Uses the exact $O(N)$ Bowick/LibreTexts scalar recursion as primary, cross-checked against pairwise-quadratic Cauer extraction where conditioned, and gated by ABCD re-analysis ($\le 10^{-8}\text{ dB}$).
  - **Even-Order Load Mismatch Theorem:** For even $N$, DC gain is $G_T(0) = 1/(1+\varepsilon^2) < 1$, which requires:
    $$g_{N+1} = \frac{R_L}{R_S} = \left(\sqrt{1 + \varepsilon^2} + \varepsilon\right)^2 = \coth^2\!\left(\frac{\beta}{4}\right)$$
    (or its reciprocal for the dual topology). Equal terminations cannot realize even-order equiripple Chebyshev I without loss.
- **Unequal Terminations $R_S \neq R_L$ (Darlington Spectral Factorization, `lc_coupled.py`):**
  For any all-pole family (Butterworth, Chebyshev I, Bessel, Gaussian, Legendre):
  $$|S_{11}(j\omega)|^2 = 1 - \eta\,|H(j\omega)|^2, \qquad \eta = \frac{4 R_S R_L}{(R_S + R_L)^2} \in (0, 1]$$
  Spectral factorization yields the reflection polynomial $F(s)$ (with alternating-sign or LHP root selection), forming $Z_{\text{in}}(s) = \frac{E(s) \pm F(s)}{E(s) \mp F(s)}$, whose continued-fraction expansion about $s = \infty$ extracts all positive $g_1 \dots g_N$ terminating in $R_L/R_S$.
- **Denormalization:**
  - LP: series $L_k = g_k R_0 / \omega_c$, shunt $C_k = g_k / (R_0 \omega_c)$
  - HP: series $C_k = 1/(g_k R_0 \omega_c)$, shunt $L_k = R_0 / (g_k \omega_c)$

### 2.3 Elliptic & Chebyshev-II Resonant-Arm Ladders (`lc_elliptic.py`)

- **Odd Orders $N = 3, 5, 7, 9, 11$:** Exact algebraic **Darlington / Fujisawa zero-shifting extraction** yields $k = (N-1)/2$ tuned resonant arms plus $k+1$ pure arms:
  - Minimum-Inductor ($\pi$): shunt $C$ arms alternating with series parallel-LC tanks ($L_p \parallel C_p$ resonant at stopband zeros $\omega_{z,i}$).
  - Minimum-Capacitor ($T$): series $L$ arms alternating with shunt series-LC traps ($L_s + C_s$ resonant at $\omega_{z,i}$).
  - Supports arbitrary tank zero-extraction permutations (`--lc-zero-order` / `sequence_zeros_analyze`) and unequal $R_S \neq R_L$.
- **Even-Order Structural Impossibility Theorem (Honest Refusal):**
  Every doubly-terminated lossless LC chain satisfies $S_{21}(0) \in \{0, 1\}$ (DC: coils short, caps open) and $S_{21}(\infty) \in \{0, 1\}$. Even-order Elliptic demands $S_{21}(0) = 10^{-R_p/20} \notin \{0, 1\}$ (for equal ports), and even-order Chebyshev II demands $S_{21}(\infty) = 10^{-R_s/20} \notin \{0, 1\}$. FilterBench proves and refuses these cases honestly; use odd orders for LC or active/digital synthesis for even orders.

### 2.4 Band Transformations & Coupled-Resonator BP (`lc_band.py`, `lc_coupled.py`)

- **LP → BP Element Map** ($\omega_0 = \sqrt{\omega_1\omega_2}$, $B = \omega_2 - \omega_1$):
  - Series $L \to$ series $L' = L/B$ with $C' = B/(\omega_0^2 L)$
  - Shunt $C \to$ parallel $C' = C/B$ with $L' = B/(\omega_0^2 C)$
- **LP → BS Element Map:**
  - Series $L \to$ parallel tank $L' = B L / \omega_0^2 \parallel C' = 1/(B L)$
  - Shunt $C \to$ series trap $C' = B C / \omega_0^2 + L' = 1/(B C)$
- **Resonant-Arm Foster-I Band Map:** Each stopband tank/trap resonant at $\omega_z$ transforms into a two-branch Foster-I pair ringing at the geometric band images $\omega_\pm$ satisfying $\omega_+ \omega_- = \omega_0^2$.
- **Coupled-Resonator Bandpass (`shunt-c`, `series-c`):** Exact Orchard–Temes / Capacitive T-Norton synthesis producing identical resonator inductors across narrowband and wideband fractional bandwidths, with optional capacitive end-coupling inverters (`--lc-end-coupled`) allowing arbitrary target inductance `--lc-target-l` and zero-mismatch-loss $R_S \neq R_L$.
- **Equal-Inductor Norton BP (`equal-l`):** Splits internal series capacitors of a shunt-first BP ladder and applies exact capacitive Norton transforms so every coil equals $L_{\text{target}} = L_{1,\text{shunt}}$ to machine precision.

### 2.5 Singly-Terminated LC Ladders (`singly_terminated.py`)

Cauer method-I continued-fraction expansion of the even/odd split of the normalized Hurwitz denominator $P(s)$ ($P(0) = 1$):

| Mode (`--st`) | Port Terminations | Defining Transfer Metric | Structural Notes |
|---|---|---|---|
| `load` | $R_S = 0$, $R_L = R_0$ | $H(s) = V_{\text{out}}/V_{\text{src}} = 1/(A + B/R_0)$ | Starts series (voltage source absorbs input shunt) |
| `source` | $R_S = R_0$, $R_L = \infty$ | $H(s) = V_{\text{out}}/V_{\text{src}} = 1/(A + R_0 C)$ | Exact mirror: $g_{\text{source}} = \operatorname{reverse}(g_{\text{load}})$ |
| `current` | $R_S = \infty$, $R_L = R_0$ | $Z_t(s) = V_{\text{out}}/I_{\text{src}} = 1/(C + D/R_0)$ | **Exact $J$-dual of `load`:** identical $g$-table, dualized element kinds, always starts shunt; $Z_t(s) \equiv R_0 H_{\text{load}}(s)$ commutes with BP/BS transforms |

- **DC Theorem:** Lossless LC ladders satisfy $\text{ABCD}(0) = I \implies |H(0)| = 1$. Therefore even-order singly-terminated Chebyshev I (demanding $1/\sqrt{1+\varepsilon^2} < 1$) is structurally impossible and refused.
- **Measured Conditioning Ceilings (Honest Caps):** Built via descending-scale sorted factor-tree spectral factorization (13×–1200× better conditioned than `np.poly`): Butterworth (unbounded), Chebyshev I odd $N \le 33$, Bessel $N \le 21$, Gaussian $N \le 19$, Legendre $N \le 25$.

---

## 3. Real-World Loss, Parasitics, Circuit Transforms & Optimization

### 3.1 Finite-$Q$ Loss & Parasitics (`lc.py`)

- **Constant-Q RF Model (`--lc-q-const`):**
  $$R_L(\omega) = \frac{\omega L}{Q_L}, \qquad G_C(\omega) = \frac{\omega C}{Q_C}$$
- **Fixed-$f_0$ Linear ESR Model (SPICE-exact):**
  $$R_s = \frac{\omega_0 L}{Q_L}, \qquad R_{\text{esr}} = \frac{1}{\omega_0 C Q_C}$$
- **Parasitics (`with_parasitics`):**
  - Inductor DCR: added in series with coil impedance $Z_L = j\omega L + R_{\text{loss}} + \text{DCR}$.
  - Inductor SRF: modeled as parallel winding capacitance $C_{\text{par}} = \dfrac{1}{(2\pi f_{\text{SRF}})^2 L}$ across the coil branch.
  - Capacitor ESL: modeled as series lead inductance $Z_C = \dfrac{1}{j\omega C} + R_{\text{esr}} + j\omega\,\text{ESL}$, reproducing UHF stopband flyback.

### 3.2 Exact S-Parameter-Preserving Circuit Transforms (`lc_transforms.py`, `lc_coupled.py`)

All transforms preserve $G_T(f)$ to `< 1e-10 dB` and propagate/scale parasitic fields:
- **Balanced Differential (`to_balanced_ladder`):** Splits every series arm equally across `+` and `−` rails: $L \to L/2$ per rail, $C \to 2C$ per rail, $R_s \to R_s/2$, $\text{DCR} \to \text{DCR}/2$, $\text{ESL} \to \text{ESL}/2$, while $f_{\text{SRF}}$ stays unchanged ($C_{\text{par}} \to 2 C_{\text{par}}$); shunt arms and $R_L$ bridge differentially across rails.
- **Norton Transform (`norton_transform`):** Absorbs an ideal $1:n$ transformer into an adjacent same-family series/shunt pair (`load` or `source` side), scaling downstream impedances by $n^2$ ($L \to n^2 L$, $C \to C/n^2$, $R \to n^2 R$, $\text{ESL} \to n^2 \text{ESL}$, $f_{\text{SRF}}$ invariant); refuses if a negative element cannot be absorbed into neighbors.
- **Star-Delta (`pi_to_t` / `t_to_pi`):** Exact 3-element same-family L or C conversion preserving exact impedance matrix.
- **Element Splitting (`split_element`):** Splits pure series arm into $m$ equal parts ($L/m$ or $m\cdot C$) or pure shunt arm into $m$ parallel parts ($m\cdot L$ or $C/m$).
- **Scaling:** Impedance scaling by $k$: $(R, L, \text{DCR}, \text{ESL}) \times k$, $C / k$; frequency scaling by $k$: $(L, C, \text{ESL}) / k$, $f_{\text{SRF}} \times k$.

### 3.3 E-Series, Discrete Fit & Monte Carlo (`eseries.py`, `lc_tuning.py`, `montecarlo.py`)

- **IEC 60063 Tables:** `E6` ($\pm 20\%$), `E12` ($\pm 10\%$), `E24` ($\pm 5\%$), `E48` ($\pm 2\%$), `E96` ($\pm 1\%$), snapped logarithmically in decade space independently for L/C (or R/C in active circuits). For Chebyshev Type-II ladders, passband evaluation automatically locates the lossless $-3.01\text{ dB}$ edge(s) rather than probing up to the $-R_s$ stopband edge.
- **Discrete Fit Optimizer (`discrete_fit_optimize`):** Locks inductors to E-series and runs bounded Nelder-Mead / coordinate polishing on capacitors minimizing weighted passband $|\Delta S_{21}|$, stopband notch error, and **worst-case passband $|S_{11}|$ excess** (guarding against return-loss degradation; Chebyshev-II evaluates over the true lossless $-3.01\text{ dB}$ passband).
- **Sensitivity & Monte Carlo:** Central finite-difference sensitivity $\frac{\partial G_T}{\partial (\ln x_i)}$ (`dB / +1%`) and non-linear seeded trial sampling (Uniform $\pm\text{tol}$ or Gaussian $3\sigma = \text{tol}$).

---

## 4. Active Op-Amp Synthesis & Linear-AC MNA SPICE (`topology.py`, `active_cascade.py`, `spice_sim.py`)

### 4.1 Verified Stage Topologies

Every 2nd-order complex pole pair $(p, p^*)$ has natural frequency $\omega_0 = |p|$ and quality factor $Q = \frac{\omega_0}{-2\operatorname{Re}(p)}$:

| Topology | Realizable Responses | Key Design Equations & Constraints |
|---|---|---|
| **Sallen-Key LP / HP** | LP, HP (1 OA) | Equal-R / Equal-C with gain $K = 3 - 1/Q$ (or unity-gain $C$-ratio $C_1/C_2 = 4Q^2$) |
| **MFB LP / BP** | LP, BP (1 OA, inverting) | TI SLOA049 equations; enforces $C_2 \ge 4(1+G)Q^2 C_1$ |
| **Notch Summer** | Arbitrary $j\omega$ zero $\omega_z$ (2 OA) | Sums Sallen-Key LP + HP sharing poles $(\omega_0, Q)$; zero ratio $\omega_z^2 / \omega_0^2$ set independently by summing resistors |
| **Tow-Thomas (TT)** | BP + 2 LP outputs (3 OA) | Lossy-integrator loop $R_3 \parallel C_1$; also serves as the mathematically identical SPICE equivalent for MFB-BP slots |
| **Akerberg-Mossberg (AM)** | BP + inverting LP (3 OA) | Matched Miller pair $r_1 = r_2$ (Raut & Swamy eqs. 8.37a/b) |
| **State-Variable (SVF)** | Simultaneous LP / BP / HP (3 OA) | Integrator loop with independent $Q$ feedback divider |
| **Passive Twin-T Notch** | Fixed $Q = 1/4$ notch | $R_1=R_2=R, R_3=R/2, C_1=C_2=C, C_3=2C$ (3rd-order $\to$ 2nd-order by cancellation at $s = -\omega_0$) |
| **1st-Order RC / CR & Gain** | Real poles, origin zeros, DC scaling | Ascending-$Q$ stage ordering maximizes op-amp dynamic headroom; attenuation dividers auto-scale `Rg2` down to keep `Rg ≤ 100 kΩ` when practical (warning above `200 kΩ`) |

### 4.2 3-Leg Verification & Linear-AC MNA SPICE (`spice_sim.py`)

1. **3-Leg Algebraic Check (`ActiveCascade.verify`):** (a) coefficient identity of cascaded polynomials vs target ($\le 10^{-10}$), (b) multiplicity-aware pole & zero root matching, and (c) 4,001-point frequency-response grid check.
2. **Linear-AC MNA Solver:** Parses `R`, `C`, `L`, `V`, `I`, `E` (VCVS), `G` (VCCS) following ngspice §4.1/§4.2.1 current polarity, stamps the $(N_{\text{nodes}} + N_{\text{V/E}})$ complex MNA matrix $A(j\omega)\mathbf{x} = \mathbf{b}$ per `.ac` frequency, and solves via `numpy.linalg.solve` (singular systems raise `SpiceSingularError`).
3. **Export Model Disclosures:** Ideal op-amps = `E` sources; inverting blocks = `G+E` pairs; passive RC/CR stages isolated by unity `E=1` buffers (preventing ~43% inter-stage loading); MFB-BP exported as equivalent Tow-Thomas blocks; netlist re-read from disk and verified to $\le 10^{-10}$ before shipping.

---

## 5. Digital IIR & FIR Filters (`digital.py`)

### 5.1 Digital IIR (`s`-to-`z` Transforms)

| Method (`--method`) | Mathematical Mapping | Properties & Guardrails |
|---|---|---|
| **`bilinear`** (default) | $s = 2 f_s \dfrac{1 - z^{-1}}{1 + z^{-1}}$, prewarped $\Omega = 2 f_s \tan\!\left(\dfrac{\pi f}{f_s}\right)$ | Preserves exact magnitude at prewarped edges; zero aliasing; maps full $j\omega$ axis onto unit circle |
| **`impulse-invariant`** | $H_a(s) = k + \sum_i \frac{r_i}{s - p_i} \mapsto k + \sum_i \frac{r_i T}{1 - e^{p_i T} z^{-1}}$ | Sample-exact $h_d[n] = T\cdot h_a(nT)$; refuses Nyquist edges ($\ge f_s/2$) and repeated poles |
| **`step-invariant`** (ZOH) | $H_d(z) = (1 - z^{-1})\,\mathcal{Z}\!\left\{\mathcal{L}^{-1}\!\left[\frac{H_a(s)}{s}\right]\Big|_{t=nT}\right\}$ | Sample-exact step response $s_d[n] = s_a(nT)$; uses custom degree-safe SOS sectionizer (avoiding SciPy `zpk2sos` degree-short bug) |
| **`matched-z`** | $z_k = e^{s_k T}$ for every finite pole & zero | Maps singularities directly; normalizes gain to match analog peak at a disclosed `gain_anchor_hz` |

### 5.2 Windowed-Sinc Linear-Phase FIR (`design_fir`)

For $M$ taps ($n = 0 \dots M-1$, center $\alpha = (M-1)/2$, normalized cutoff $\omega_c = 2\pi f_c / f_s$):
- Ideal LP kernel: $h_{\text{LP}}[n] = \dfrac{\sin(\omega_c (n-\alpha))}{\pi(n-\alpha)}$ (with $h_{\text{LP}}[\alpha] = \omega_c / \pi$).
- HP / BP / BS obtained by exact spectral inversion / band subtraction; **Type-II rule:** HP and BS require **odd $M$** (even $M$ forces a zero at Nyquist $z = -1$).
- Windows: `rectangular`, `hann`, `hamming`, `blackman`, and `kaiser` $w[n] = I_0\!\left(\beta\sqrt{1 - ((n-\alpha)/\alpha)^2}\right) / I_0(\beta)$.

---

## 6. RF Matching, All-Pass, Smith Chart & Time-Domain Ringing

- **Lumped Matching (`matching.py`):**
  - Inherent L-match quality factor: $Q_{\min} = \sqrt{R_{\text{hi}}/R_{\text{lo}} - 1}$; series reactance $X_s = Q R_{\text{lo}}$, shunt reactance $X_p = R_{\text{hi}} / Q$.
  - Pi-match introduces virtual resistance $R_v = R_{\text{hi}}/(1+Q^2) < R_{\text{lo}}$ (requires $Q > Q_{\min}$); T-match uses $R_v = R_{\text{lo}}(1+Q^2) > R_{\text{hi}}$.
- **All-Pass & Delay Equalizers (`allpass.py`):**
  - 1st-order: $H(s) = \dfrac{s - \omega_0}{s + \omega_0}$; 2nd-order: $H(s) = \dfrac{s^2 - (\omega_0/Q)s + \omega_0^2}{s^2 + (\omega_0/Q)s + \omega_0^2}$ with $|H(j\omega)| \equiv 1$ and exact peak group delay $\tau(\omega_0) = \dfrac{4Q}{\omega_0}$.
  - Equalizer optimizer minimizes passband group-delay RMS error over $[f_1, f_2]$ via multi-start least squares.
- **Smith Chart (`smith.py`):**
  $$\Gamma = \frac{z - 1}{z + 1}, \quad z = \frac{Z}{R_0} = r + jx$$
  Constant-$r$ circle center $\left(\frac{r}{r+1}, 0\right)$, radius $\frac{1}{r+1}$; constant-$x$ arc center $\left(1, \frac{1}{x}\right)$, radius $\frac{1}{|x|}$.
- **Time-Domain & Filter Ringing (`core/timedomain.py`):**
  Evaluates frequency-normalized step and impulse responses, computing 1st ringing lobe %, FIR symmetric pre-ringing %, ringing energy ratio, ringing frequency $f_{\text{ring}} = 1/T_{\text{ring}}$, settling time into $\pm 1\% / \pm 2\% / \pm 5\%$ band, duration from main peak, and consistent cycle count $\text{cycles} = \text{duration} / T_{\text{ring}}$ (`0% 1st lobe` when aperiodic).
