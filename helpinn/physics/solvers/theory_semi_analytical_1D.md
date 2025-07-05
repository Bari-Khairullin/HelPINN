---
marp: true
math: mathjax
---

### Constant $k$ - plane wave
$$u''(x) + k^2 u(x) = 0$$
has the solution
$$u(x) = A\exp{(ikx)} + B\exp{(-ikx)},$$
where $A$ and $B$ are complex constants derived from initial conditions.

NOTE: the equation is local, so regardless of what happens in other points, the solution has this form where $k$ is locally flat.

---

### Step-like $k$ - quantum vibes
Let $k$ be equal to $k_0$ when $x\leq0$ and $k_1$ otherwise. From the locality we have solutions:
* $u_0 = A_0\exp{(ik_0x)} + B_0\exp{(-ik_0x)},\quad x\leq 0$
* $u_1 = A_1\exp{(ik_1x)} + B_1\exp{(-ik_1x)},\quad x > 0$

The major property we desire is that solution $u(x)$ should be $\mathcal{C}^1(\mathbb{R}, \mathbb{C})$-smooth. The only point where it could be violated is at $x=0$, so we have to fix:
* $u(0_-)=u(0_+)$
* $u'(0_-)=u'(0_+)$

---

Substitution:
* $A_0+B_0 = A_1 + B_1$
* $ik_0A_0 - ik_0B_0 = ik_1A_1 - ik_1B_1$

It could be solved directly but let us write it in a matrix form:

$$
\underbrace{\begin{pmatrix}
1 & 1\\
ik_0 & -ik_0
\end{pmatrix}}_{R_0}
\underbrace{\begin{pmatrix}
A_0 \\
B_0
\end{pmatrix}}_{C_0}
=
\underbrace{\begin{pmatrix}
1 & 1\\
ik_1 & -ik_1
\end{pmatrix}}_{R_1}
\underbrace{\begin{pmatrix}
A_1 \\
B_1
\end{pmatrix}}_{C_1}
$$

---

To add boundary conditions, the typical choice for scattering is:
* $A_0 = 1$: the equation is linear, so we can set the incoming wave amplitude and phase (remember that constants are complex!) to any value and scale the whole solution if needed. The simplest choise is 1.
* $B_1 = 0$: no incoming wave from the right side of the domain.

---

Let
$$
H_1 = R_1^{-1}R_0.
$$

Obviously,
$$
C_1 = H_1 C_0.
$$

Inserting boundary conditions,
$$
\begin{pmatrix}
A_1\\
0
\end{pmatrix}
=
H_1
\begin{pmatrix}
1\\
B_0
\end{pmatrix}.
$$

---

The bottom row:
$$
0 = h_{21} + B_0 h_{22},
$$
$$
B_0 = \frac{-h_{21}}{h_{22}}. \tag{1}
$$

The top row:
$$
A_1 = h_{11} + h_{12}B_0 = h_{11} - h_{12}\frac{h_{21}}{h_{22}}. \tag{2}
$$

---

### Varying $k$
The idea of [1] is quite straightforward: discretize the domain to $(x_0, x_1,\ldots x_{n+1})$, say that between those steps $k(x)$ is constant $(k_0,k_1\ldots k_n)$, then for each step take the solution
$$
u_j = A_j\exp{(ik_j (x-x_j))} + B_j\exp{(-ik_j (x-x_j))}.
$$
Here $x_j$ is subtracted from each solution for normalization process.

---

$$
R_j(x) = 
\begin{pmatrix}
\exp{(ik_j (x-x_j))} & \exp{(-ik_j (x-x_j))}\\
ik_j \exp{(ik_j (x-x_j))} & -ik_j \exp{(-ik_j (x-x_j))}
\end{pmatrix},
$$

$$
R_j(x_{j+1})C_j = R_{j+1}(x_{j+1})C_{j+1},
$$

$$
C_{j+1} = \underbrace{R_{j+1}^{-1}(x_{j+1})R_j(x_{j+1})}_{G_{j+1}}C_j.
$$

$$
C_n = G_n G_{n-1} \ldots G_1 C_0 = H_n C_0.
$$

Similarly, to (1) and (2), we can derive the coefficient $B_0$. After doing so, calculation of any $C_j$ reduces to matrix multiplication.

---

### Trouble 1: $k=0$
The solution derived is correct iff $k_i\neq 0$. It leads to degenerate equations as the analytical solution for that case is actually not a combination of plane waves. Obviously,
$$
u_i(x) = A_i x + B_i
$$
if $k_i=0$. Also, such a solution works better if $k_i\approx 0$ as it prevents coefficients to become arbitrarly large. So, to fix the issue one can replace the preious $R_i$ with the following matrix where needed:
$$
R_i=
\begin{pmatrix}
0 & 1\\
1 & 0
\end{pmatrix}
$$

---

### Trouble 2: exponential instability
The discretization can contain many points and thus many matrix multiplications with exponents will occur. The major problem is that when $\text{Im}(k)\neq 0$ exponents can blow up. In the formula (1) large values can be divided leading to instability of the resulting constant. Experiments show that the algorithm breaks with sufficiently small stepsize very often. We propose an upgrade to the algorithm: instead of setting $A_0=1$ let $C_n = (1, 0)^\top$ and $C_0$ totally uknknown. Now solve the reversed problem:
$$
C_{j} = R_{j}^{-1}(x_{j+1})R_{j+1}(x_{j+1})C_{j+1}.
$$

---

If the proporion of energy transferred from left to right is small, then the initial amplitude can become too large. To prevent it, the following algorithm is used:
1. $C = [[1, 0]]$: vector stores $[A_j, B_j]$ in a list for different $j$.
2. $C.\text{append}(C_{n-1})$: calculate and store coefficients of the sub-domain to the left
3. $C := C/A_{n-1}$: this way the last coefficient A will always be equal to 1. Can be done as the equation is linear.

---

# References:
[1] Basko, M. M., & Tsygvintsev, I. P.. A hybrid model of laser energy deposition for multi-dimensional simulations of plasmas and metals. *Comput. Phys. Commun.*, 214, 59-70. [https://api.semanticscholar.org/CorpusID:29292647](https://api.semanticscholar.org/CorpusID:29292647)
