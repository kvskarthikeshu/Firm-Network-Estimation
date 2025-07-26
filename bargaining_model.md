## Bargaining Model

### 1. Sector Output Aggregation

Consider a sector $s$, consisting of a set of firms indexed by $j$. Let $Q_{js}$ denote the output of firm $j$ in sector $s$. The total sector output, $Q_s$, is defined as a CES (Constant Elasticity of Substitution) aggregate:

$$
Q_s = \left( \sum_{j \in J_s} Q_{js}^{\frac{\eta+1}{\eta}} \right)^{\frac{\eta}{\eta+1}}
$$

**Where:**
- $Q_{js}$: Output of firm $j$ in sector $s$
- $Q_s$: Aggregate output of sector $s$
- $\eta$: Elasticity of substitution across firms ($\eta > 0$)
- $J_s$: Set of all firms in sector $s$

This functional form reflects the idea that sector output is a composite of differentiated firm outputs. The parameter $\eta$ controls how easily output can be shifted across firms:

- When $\eta$ is high, firms' outputs are close substitutes.
- When $\eta$ is low, outputs are more differentiated and less substitutable.

---

### 2. Pricing within the Sector

If $P_s$ denotes the sectoral price index, then the price of output for firm $j$ in sector $s$ is given by

$$
P_{js} = P_s \left( \frac{Q_{js}}{Q_s} \right)^{1/\eta}
$$

**Where:**
- $P_{js}$: Price of firm $j$'s output in sector $s$
- $P_s$: Sectoral price index
- $Q_{js}$: Output of firm $j$ in sector $s$
- $Q_s$: Aggregate output of sector $s$
- $\eta$: Elasticity of substitution across firms

This pricing equation arises from the CES aggregator and captures how a firm's relative output determines its relative price within the sector.

---

### 3. Firm-Level Production Technology

Firm $j$ uses labor and a composite input to produce its output. The production function takes a CES (Constant Elasticity of Substitution) form, with elasticity of substitution $\sigma$. Let $\omega_{js}$ denote the log productivity of firm $j$ in sector $s$. The production function is:

$$
Q_{js} = e^{\omega_{js}} \left( L_{js}^{\gamma} + M_{js}^{\gamma} \right)^{1/\gamma}
$$

**Where:**
- $Q_{js}$: Output of firm $j$ in sector $s$
- $L_{js}$: Labor input
- $M_{js}$: Composite input (e.g., materials or intermediates)
- $\omega_{js}$: Log productivity of firm $j$ in sector $s$
- $\gamma = \frac{\sigma-1}{\sigma}$: CES parameter, where $\sigma > 0$ is the elasticity of substitution

This CES form allows for a flexible degree of substitution between labor and the composite input. When $\sigma$ is high, inputs are close substitutes; when $\sigma$ is low, inputs are more complementary.

---

### 4. Composite Input Formation

Each firm $j$ combines a set $I_{js}$ of input goods in a CES fashion with elasticity of substitution $\alpha$ to form a composite input:

$$
M_{js} = \left( \sum_{k \in I_{js}} m_{jk}^{\delta} \right)^{1/\delta}
$$

**Where:**
- $M_{js}$: Composite input for firm $j$ in sector $s$
- $m_{jk}$: Quantity of input $k$ used by firm $j$
- $I_{js}$: Set of all inputs for firm $j$ in sector $s$
- $\delta = \frac{\alpha-1}{\alpha}$: CES parameter, where $\alpha > 0$ is the elasticity of substitution across inputs

This structure allows for flexible substitution among inputs. When $\alpha$ is large, inputs are highly substitutable; when $\alpha$ is small, they are more complementary.

### 5. Firm Revenue and Marginal Revenue

With this structure, we can write the revenue of firm $j$ in sector $s$ as:

$$
R_{js} = P_{js} Q_{js} = \frac{P_s}{Q_s^{1/\eta}} Q_{js}^{1 + 1/\eta}
$$

**Where:**
- $R_{js}$: Revenue of firm $j$ in sector $s$

The marginal revenue for firm $j$ is:

$$
MR_{js} = \frac{\partial R_{js}}{\partial Q_{js}} = \frac{\eta+1}{\eta} \frac{P_s}{Q_s^{1/\eta}} Q_{js}^{1/\eta}
$$

**Where:**
- $MR_{js}$: Marginal revenue of firm $j$ in sector $s$

These expressions link firm output to its total and marginal revenue within the sector, incorporating both market size and substitutability.

### 6. Firm Total Cost

We can also write the total cost incurred by firm $j$ in sector $s$. Let $P_L$ denote the price of labor, and $p_{jk}$ the price of input $k$ used by firm $j$. Then the total cost function is:

$$
C_{js} = P_L L_{js} + \sum_{k \in I_{js}} p_{jk} m_{jk}
$$

**Where:**
- $C_{js}$: Total cost of firm $j$ in sector $s$
- $P_L$: Wage rate (price of labor)
- $L_{js}$: Labor input
- $p_{jk}$: Price of input $k$ for firm $j$
- $m_{jk}$: Quantity of input $k$ used by firm $j$
- $I_{js}$: Set of all inputs for firm $j$ in sector $s$

This cost function accounts for expenditures on both labor and the various input goods required for production.

### 7. Cost Minimization Problem

To solve the firm's problem, we start with the cost minimization problem:

$$
\min_{L_{js}, \{m_{jk}\}} \; P_L L_{js} + \sum_{k \in I_{js}} p_{jk} m_{jk}
$$

subject to

$$
Q_{js} = e^{\omega_{js}} \left( L_{js}^{\gamma} + \left( \sum_{k \in I_{js}} m_{jk}^{\delta} \right)^{\gamma/\delta}\right)^{1/\gamma}
$$

---

#### Lagrangian

The Lagrangian for this problem is:

$$
\mathcal{L} = P_L L_{js} + \sum_{k \in I_{js}} p_{jk} m_{jk} + \lambda \left[ Q_{js} - e^{\omega_{js}} \left( L_{js}^{\gamma} + \left( \sum_{k \in I_{js}} m_{jk}^{\delta} \right)^{\gamma/\delta}\right)^{1/\gamma} \right]
$$

---

#### First Order Conditions

The first order condition with respect to $L_{js}$ is:

$$
P_L = \lambda e^{\omega_{js}} \left( L_{js}^{\gamma} + \left( \sum_{k \in I_{js}} m_{jk}^{\delta} \right)^{\gamma/\delta}\right)^{1/\gamma - 1} L_{js}^{\gamma - 1}
$$


The first order conditions with respect to $m_{jk}$ (for any input $k \in I_{js}$) are:

$$
p_{jk} = \lambda \, e^{\omega_{js}} \left( L_{js}^{\gamma} + \left( \sum_{k \in I_{js}} m_{jk}^{\delta} \right)^{\gamma/\delta} \right)^{1/\gamma - 1}
\left( \sum_{k \in I_{js}} m_{jk}^{\delta} \right)^{\gamma/\delta - 1} m_{jk}^{\delta - 1}
$$

Similarly, for any other input $m \in I_{js}$, we have:

$$
p_{jo} = \lambda \, e^{\omega_{js}} \left( L_{js}^{\gamma} + \left( \sum_{k \in I_{js}} m_{jk}^{\delta} \right)^{\gamma/\delta} \right)^{1/\gamma - 1}
\left( \sum_{k \in I_{js}} m_{jk}^{\delta} \right)^{\gamma/\delta - 1} m_{jo}^{\delta - 1}
$$

These conditions characterize the optimal allocation of each input in the cost-minimizing bundle for firm $j$.


From these conditions, we can write:

$$
\frac{p_{jk}}{p_{jo}} = \left(\frac{m_{jk}}{m_{jo}} \right)^{\delta-1}
$$

which implies

$$
m_{jo} = \left( \frac{p_{jo}}{p_{jk}} \right)^{1/(\delta-1)} m_{jk}
$$

Therefore, we can express the sum of input demands as

$$
\sum_{o \in I_{js}} m_{jo}^{\delta} = m_{jk}^{\delta} \left( \sum_{o \in I_{js}} \left( \frac{p_{jo}}{p_{jk}} \right)^{\delta/(\delta-1)} \right)
$$

From the first order conditions, we can also write:

$$
\frac{P_L}{p_{jk}} = \frac{L_{js}^{\gamma-1}}{\left(\sum_{o \in I_{js}} m_{jo}^{\delta}\right)^{\gamma/\delta - 1} m_{jk}^{\delta-1}}
$$

Substituting the value of $\sum_{o \in I_{js}} m_{jo}^{\delta}$, we have:

$$
\frac{P_L}{p_{jk}} = \frac{L_{js}^{\gamma-1}}{
\left[
m_{jk}^{\delta} \left( \sum_{o \in I_{js}} \left( \frac{p_{jo}}{p_{jk}} \right)^{\delta/(\delta-1)} \right)
\right]^{\gamma/\delta - 1} m_{jk}^{\delta-1}
}
$$

This can be simplified to:

$$
\frac{P_L}{p_{jk}} = \frac{L_{js}^{\gamma-1}}{
\left( \sum_{o \in I_{js}} \left( \frac{p_{jo}}{p_{jk}} \right)^{\delta/(\delta-1)} \right)^{\gamma/\delta - 1}
m_{jk}^{\gamma-1}
}
$$

Further simplification yields:

$$
\frac{P_L}{p_{jk}} = \frac{
L_{js}^{\gamma-1} \, p_{jk}^{\frac{\gamma - \delta}{\delta-1}}
}{
\left( \sum_{o \in I_{js}} p_{jo}^{\delta/(\delta-1)} \right)^{\gamma/\delta - 1}
\, m_{jk}^{\gamma-1}
}
$$

Solving for $m_{jk}$, we obtain:

$$
m_{jk} = \frac{
L_{js} \, p_{jk}^{1/(\delta-1)}
}{
\left[
\left( \sum_{o \in I_{js}} p_{jo}^{\delta/(\delta-1)} \right)^{\gamma/\delta - 1} P_L
\right]^{1/(\gamma-1)}
}
$$

