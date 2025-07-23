If input prices differ then firms will respond to price differences by both substituting across inputs and adjusting their total ouput.

The ces production function of a firm is given by
$$
Q_{jt} = e^{\omega_{jt}} \, \bar{Q} \left[
    \alpha_L \left( \frac{L_{jt}}{\bar{L}} \right)^{\gamma}
  + \alpha_M \left( \frac{M_{jt}}{\bar{M}} \right)^{\gamma}
  + \alpha_K \left( \frac{K_{jt}}{\bar{K}} \right)^{\gamma}
\right]^{1/\gamma}
$$
where $
\bar{X} = \sqrt[n]{X_1 X_2 \dots X_n} $

**Apparently there is a reason for normalization, learn about it later**

Profit maximzation problem is given by

$$
\begin{align*}
\max_{L_{jt}, M_{jt}} P_{t} & (Q_{jt}; \eta) Q_{jt} - P_{Ljt}L_{jt} - P_{Mjt}M_{jt} \\
\text{s.t.} \quad Q_{jt} & = e^{\omega_{jt}} \, \bar{Q} \left[
    \alpha_L \left( \frac{L_{jt}}{\bar{L}} \right)^{\gamma}
  + \alpha_M \left( \frac{M_{jt}}{\bar{M}} \right)^{\gamma}
  + \alpha_K \left( \frac{K_{jt}}{\bar{K}} \right)^{\gamma}
\right]^{1/\gamma}
\end{align*}
$$
where $P_{t}(Q_{jt}; \eta) = P_t \left( \frac{Q_{jt}}{Q_t}  \right)^{1/\eta}$

Lets calculate first order conditions

$$
\begin{align*}
\frac{1+\eta}{\eta} \left( \frac{Q_{jt}}{Q_t} \right)^{1/\eta} e^{\omega_{jt}} \, \bar{Q} \left[
    \alpha_L \left( \frac{L_{jt}}{\bar{L}} \right)^{\gamma}
  + \alpha_M \left( \frac{M_{jt}}{\bar{M}} \right)^{\gamma}
  + \alpha_K \left( \frac{K_{jt}}{\bar{K}} \right)^{\gamma}
\right]^{1/(\gamma-1)} \alpha_L   \frac{P_t}{L_{jt}} \left( \frac{L_{jt}}{\bar{L}} \right)^{\gamma} & = P_{Ljt} \\
\frac{1+\eta}{\eta} \left( \frac{Q_{jt}}{Q_t} \right)^{1/\eta} e^{\omega_{jt}} \, \bar{Q} \left[
    \alpha_L \left( \frac{L_{jt}}{\bar{L}} \right)^{\gamma}
  + \alpha_M \left( \frac{M_{jt}}{\bar{M}} \right)^{\gamma}
  + \alpha_K \left( \frac{K_{jt}}{\bar{K}} \right)^{\gamma}
\right]^{1/(\gamma-1)} \alpha_M   \frac{P_t}{M_{jt}} \left( \frac{M_{jt}}{\bar{M}} \right)^{\gamma} & = P_{Mjt} \\
\end{align*}
$$

Lets solve above equations

$$
L_{jt} = \left( \frac{\alpha_M P_{Ljt}}{\alpha_L P_{Mjt}} \right)^{1/(\gamma-1)} M_{jt}
$$
$$
M_{jt} = \left[ \frac{ (e^{-\omega_{jt}} Q_{jt})^{\gamma} - \alpha_K K^{\gamma} }
{ \alpha_M + \alpha_L \left( \frac{ \alpha_M P_{Ljt} }{ \alpha_L P_{Mjt} } \right)^{ \frac{\gamma}{1 - \gamma} } } \right]^{1/\gamma}
$$
$$
\frac{\eta + 1}{\eta} \left( \frac{P_t}{Q_t^{1/\eta}} \right) Q_{jt}^{1/\eta} =
e^{-\omega_{jt}}
\frac{
\left[ P_{Mjt} + P_{Ljt} \left( \frac{ \alpha_M P_{Ljt} }{ \alpha_L P_{Mjt} } \right)^{ \frac{1}{\gamma - 1} } \right]
}{
\left[ \alpha_M + \alpha_L \left( \frac{ \alpha_M P_{Ljt} }{ \alpha_L P_{Mjt} } \right)^{ \frac{\gamma}{1 - \gamma} } \right]^{1/\gamma}
}
\left( 1 - \alpha_K K^{\gamma} (e^{-\omega_{jt}} Q_{jt})^{-\gamma} \right)^{\frac{1}{\gamma} - 1}
$$

Where are these three equations coming from? 

* First one is coming from static first order conditions
* Second is coming from production functions were we use first equation in place of L
* Third is coming from rewrting the first order condition for $M$ taking into account that now $L$ is a function of $M$.

## Multiple Inputs

**Problem to Solve**

$$
\max_{L, \{m_j\}} \sum_j P_j Q_j - P_L L - \sum_j P_{mj} m_j
$$

subject to:

$$
P_j = P_t \left( \frac{Q_j^{\frac{1}{n}}}{Q_t^{\frac{1}{n}}} \right)
$$

---

**First-Order Conditions**

**With respect to** \( L \):

$$
\frac{1+n}{n} \cdot \frac{P_t}{Q_t} \cdot Q_j^{\frac{1}{n}} \cdot \frac{\partial Q_j}{\partial L} = P_L \tag{1}
$$

**With respect to** \( m_j \):

$$
\frac{1+n}{n} \cdot \frac{P_t}{Q_t} \cdot Q_j^{\frac{1}{n}} \cdot \frac{\partial Q_j}{\partial m_j} = P_{mj} \tag{2}
$$

---

**Production Function**

$$
Q_j = e^{\omega} \left[ \alpha_L L^{\sigma} + \alpha_K K^{\sigma} + \alpha_m \left( \sum_j m_j^{\delta} \right)^{\frac{\sigma}{\delta}} \right]^{\frac{1}{\sigma}}
$$

---

**Composite Input**

$$
M = \left( \sum_j m_j^{\delta} \right)^{\frac{1}{\delta}}
$$


