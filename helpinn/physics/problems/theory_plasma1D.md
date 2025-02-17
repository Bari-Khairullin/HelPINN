---
marp: true
math: mathjax
---

### Deriving the Helmholtz Equation from the Wave Propagation Equation

The wave equation for the electric field $E(x)$ in one dimension is given by:

$$
\frac{\partial^2 E}{\partial t^2} = v^2 \frac{\partial^2 E}{\partial x^2}
$$

---

Assume a solution of the form:

$$
E(x, t) = E(x) e^{-i \omega t}
$$

Substituting $E(x, t)$ into the wave equation yields:

$$
-\omega^2 E(x) e^{-i \omega t} = v^2 \frac{\partial^2 E(x)}{\partial x^2}e^{-i \omega t}
$$

Canceling the common term $e^{-i \omega t}$ leads to:

$$
-\omega^2 E(x) = v^2 \frac{\partial^2 E(x)}{\partial x^2}
$$

---

Rearranging this gives:

$$
\frac{\partial^2 E}{\partial x^2} + \frac{\omega^2}{v^2} E = 0
$$

$$
\frac{\partial^2 E}{\partial x^2} + k^2 E = 0
$$

This is the Helmholtz equation in one dimension. Generally, $k$ depends on $x$. It can be rewritten:

$$
k(x) = \frac{2\pi}{\lambda}\sqrt{\epsilon (x)}.
$$

---

## Code implementation

In the **plasma1D.py** $x$ and $k^2(x)$ are sampled for a plasma layer inside of a connected domain. Generally, $\text{len}(x) \propto \max_x{|k(x)|}$ for any solver (otherwise more than one wave can be fet into a discretization step). 

---

If **x_smoothing is None**, the wavenumber will be a step-wise function:
* $k_\text{plasma}: x\in [x_\text{plasma 0}, x_\text{plasma 1}]$
* $1:$ otherwise

---

If **x_smoothing** is properly specified:
* $k_\text{plasma}: x\in [x_\text{plasma 0}, x_\text{plasma 1}]$ (the same)
* $1: x\in [x_\text{phys 0}, x_\text{smoothing 0}]\cup[x_\text{smoothing 1}, x_\text{phys 1}]$
* $1+\frac{\epsilon - 1}{x_\text{plasma 0} - x_\text{smoothing 0}}(x-x_\text{smoothing 0}): x\in [x_\text{smoothing 0}, x_\text{plasma 0}]$ (linear growth from 1 to **eps_plasma**)
* $\epsilon+\frac{1 - \epsilon}{x_\text{smoothing 1} - x_\text{plasma 1}}(x-x_\text{plasma 1}): x\in [x_\text{plasma 1}, x_\text{smoothing 1}]$ (linear decline from 1 to **eps_plasma**)