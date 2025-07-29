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

So that the input demand expression becomes:
$$
m_{jk} = \phi_{jk} \, L_{js}
$$

where

$$
\phi_{jk} \equiv
\frac{
p_{jk}^{1/(\delta-1)}
}{
\left[
\left( \sum_{o \in I_{js}} p_{jo}^{\delta/(\delta-1)} \right)^{\gamma/\delta - 1} P_L
\right]^{1/(\gamma-1)}
}
$$

---

With this, we can write:

$$
\sum_{k \in I_{js}} m_{jk}^{\delta} = \sum_{k \in I_{js}} \phi_{jk}^{\delta} L_{js}^{\delta}
$$

Now,

$$
\sum_{k \in I_{js}} \phi_{jk}^{\delta}
= \sum_{k \in I_{js}} \left(
\frac{
p_{jk}^{1/(\delta-1)}
}{
\left[
\left( \sum_{o \in I_{js}} p_{jo}^{\delta/(\delta-1)} \right)^{\gamma/\delta - 1} P_L
\right]^{1/(\gamma-1)}
}
\right)^{\delta}
= \frac{
\sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)}
}{
\left[
\left( \sum_{o \in I_{js}} p_{jo}^{\delta/(\delta-1)} \right)^{\gamma/\delta - 1} P_L
\right]^{\delta/(\gamma-1)}
}
$$

After further algebraic simplification,

$$
\sum_{k \in I_{js}} \phi_{jk}^{\delta} =
\frac{
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\delta-1}{\gamma-1}}
}{
P_L^{\delta/(\gamma-1)}
}
$$

So,

$$
\sum_{k \in I_{js}} m_{jk}^{\delta} = \sum_{k \in I_{js}} \phi_{jk}^{\delta} L_{js}^{\delta}
= L_{js}^{\delta} \frac{
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\delta-1}{\gamma-1}}
}{
P_L^{\delta/(\gamma-1)}
}
$$

---

Now, returning to the output equation for firm $j$:

$$
Q_{js} = e^{\omega_{js}} \left( L_{js}^{\gamma} + M_{js}^{\gamma} \right)^{1/\gamma}
$$

We can substitute the value of $\sum_{k \in I_{js}} m_{jk}^{\delta}$ to express $L_{js}$ as a function of $Q_{js}$ and input prices:

$$
Q_{js} = e^{\omega_{js}} \left( L_{js}^{\gamma} + \left( \sum_{k \in I_{js}} m_{jk}^{\delta} \right)^{\gamma/\delta} \right)^{1/\gamma}
$$

Substituting for $\sum_{k \in I_{js}} m_{jk}^{\delta}$:

$$
Q_{js} = e^{\omega_{js}} \left[ L_{js}^{\gamma} +
\left(
L_{js}^{\delta} \frac{
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\delta-1}{\gamma-1}}
}{
P_L^{\delta/(\gamma-1)}
}
\right)^{\gamma/\delta}
\right]^{1/\gamma}
$$

After some algebraic manipulation, we have:

$$
Q_{js} = e^{\omega_{js}}
\left[
L_{js}^{\gamma}
+ L_{js}^{\gamma} \frac{
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
}{
P_L^{\frac{\gamma}{\gamma-1}}
}
\right]^{1/\gamma}
$$

Factoring out $L_{js}^{\gamma}$:

$$
Q_{js} = e^{\omega_{js}} L_{js}
\left[
1 +
\frac{
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
}{
P_L^{\frac{\gamma}{\gamma-1}}
}
\right]^{1/\gamma}
$$

Thus, solving for $L_{js}$:

$$
L_{js} = \frac{
Q_{js} \, e^{-\omega_{js}}
}{
\left[
1 +
\frac{
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
}{
P_L^{\frac{\gamma}{\gamma-1}}
}
\right]^{1/\gamma}
}
$$

Further simplification gives:

$$
L_{js} = \frac{
Q_{js} \, e^{-\omega_{js}} \, P_L^{\frac{1}{\gamma-1}}
}{
\left[
P_L^{\frac{\gamma}{\gamma-1}} +
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
\right]^{1/\gamma}
}
$$

---

Let

$$
P_{jinput} = \left[
P_L^{\frac{\gamma}{\gamma-1}} +
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
\right]^{\frac{\gamma-1}{\gamma}}
$$

Then,

$$
L_{js} = \frac{
Q_{js} \, e^{-\omega_{js}} \, P_L^{\frac{1}{\gamma-1}}
}{
P_{jinput}^{\frac{1}{\gamma-1}}
}
$$


---

Now, substituting $L_{js}$ into the expression for $m_{jk}$, we have:

$$
m_{jk} = \frac{
L_{js} \, p_{jk}^{1/(\delta-1)}
}{
\left[
\left( \sum_{o \in I_{js}} p_{jo}^{\delta/(\delta-1)} \right)^{\gamma/\delta - 1} P_L
\right]^{1/(\gamma-1)}
}
$$

Substituting the expression for $L_{js}$:

$$
m_{jk} = \frac{
Q_{js} \, e^{-\omega_{js}} \, p_{jk}^{1/(\delta-1)}
}{
\left[
\left( \sum_{o \in I_{js}} p_{jo}^{\delta/(\delta-1)} \right)^{\gamma/\delta - 1}
\right]^{1/(\gamma-1)}
}
$$

Let us define:

$$
\bar{\phi}_{jk} =
\frac{
p_{jk}^{1/(\delta-1)}
}{
\left[
\left( \sum_{o \in I_{js}} p_{jo}^{\delta/(\delta-1)} \right)^{\gamma/\delta - 1}
\right]^{1/(\gamma-1)}
}
$$

Then,

$$
m_{jk} =
Q_{js} \, e^{-\omega_{js}} \, \bar{\phi}_{jk}
$$

---

**Note:**
$\bar{\phi}_{jk}$ differs from $\phi_{jk}$ by the exclusion of the $P_L$ term. That is, $\phi_{jk}$ contains a $P_L$ denominator, while $\bar{\phi}_{jk}$ does not.

---

With these results, the total cost can be written as

$$
C_{js} = P_L L_{js} + \sum_{k \in I_{js}} p_{jk} m_{jk}
$$

Substituting for $L_{js}$ and $m_{jk}$, we have

$$
C_{js} = Q_{js} \, e^{-\omega_{js}} \, \frac{P_L^{\gamma/(\gamma-1)}}{P_{jinput}^{1/(\gamma-1)}}
+ Q_{js} \, e^{-\omega_{js}} \,
\frac{
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
}{P_{jinput}^{1/(\gamma-1)}}
$$

Collecting terms and simplifying, the total cost reduces to

$$
C_{js} = Q_{js} \, e^{-\omega_{js}} \, P_{jinput}
$$

---

Marginal cost is then given by

$$
MC_{js} = e^{-\omega_{js}} \, P_{jinput}
$$

---

Equating marginal revenue to marginal cost, we obtain

$$
MR_{js} = \frac{\partial R_{js}}{\partial Q_{js}} = \frac{\eta+1}{\eta} \frac{P_s}{Q_s^{1/\eta}} Q_{js}^{1/\eta} = MC_{js} = e^{-\omega_{js}} \, P_{jinput}
$$

Solving for $Q_{js}$:

$$
Q_{js} = \left(
\frac{
e^{-\omega_{js}} \, P_{jinput}
}{
\frac{\eta+1}{\eta} \frac{P_s}{Q_s^{1/\eta}}
}
\right)^{\eta}
$$

We can simplify the expression as follows:

$$
Q_{js} = Q_s \, e^{-\eta\omega_{js}}
\left( \frac{\eta}{\eta+1} \right)^{\eta}
\left( \frac{
P_{jinput}
}{
P_s
} \right)^{\eta}
$$

---

With this, we can also write the price of output as

$$
P_{js} = P_s \left( \frac{Q_{js}}{Q_s} \right)^{1/\eta}
$$

Substituting the equilibrium expression for $Q_{js}$, we obtain

$$
P_{js} = e^{-\omega_{js}}
\left( \frac{\eta}{\eta+1} \right)
P_{jinput}
$$

---

## Supplier Problem

Suppose that each supplier has constant marginal costs. If the supplier of input $k$ has productivity $e^{\omega_{k}}$ and uses only labor for production, the marginal cost of the supplier is

$$
MC_k = \frac{P_L}{e^{\omega_{k}}}
$$

With this, the profits for the supplier of input $k$ can be written as

$$
\Pi_k = \sum_j p_{jk} m_{jk} - \sum_j MC_k \, m_{jk}
$$

---

### Gains from Trade for the Supplier

If the bargaining between the supplier of input $k$ and firm $j$ fails, we assume the supplier finds no alternative buyer. This implies the supplier's outside option is zero (i.e., no outside option). If $\tilde{\Pi}_{kj}$ denotes profits under failed bargianing with $j$. Then we can write

$$
GFT_{jk} =
\underbrace{\sum_j p_{jk} m_{jk} - \sum_j MC_k m_{jk}}_{\Pi_k} -
\underbrace{\left( \sum_{o \neq j} p_{ok} m_{ok} - \sum_{o \neq j} MC_k m_{ok} \right)}_{\tilde{\Pi}_{kj}}
$$

If we simplify the above expression, the gains from trade are simply the profits from the sale to firm $j$:

$$
GFT_{jk} = (p_{jk} - MC_k) m_{jk}
$$

---
In the bargaining problem, we differentiate $GFT_{jk}$ with respect to $p_{jk}$:

$$
\frac{\partial GFT_{jk}}{\partial p_{jk}} = m_{jk} + p_{jk} \frac{\partial m_{jk}}{\partial p_{jk}} - MC_k \frac{\partial m_{jk}}{\partial p_{jk}}
$$

Define the elasticity of substitution as

$$
\epsilon_{jk} = - \frac{p_{jk}}{m_{jk}} \frac{\partial m_{jk}}{\partial p_{jk}}
$$

This implies

$$
p_{jk} \frac{\partial m_{jk}}{\partial p_{jk}}   = - \epsilon_{jk} m_{jk} $$
$$
\frac{\partial m_{jk}}{\partial p_{jk}}  = - \epsilon_{jk} \frac{m_{jk}}{p_{jk}}
$$

Substituting these into the derivative, we get

$$
\frac{\partial GFT_{jk}}{\partial p_{jk}} = m_{jk} - \epsilon_{jk} m_{jk} + \epsilon_{jk} \frac{MC_k}{p_{jk}} m_{jk}
$$

Further simplification gives

$$
\frac{\partial GFT_{jk}}{\partial p_{jk}} = m_{jk} \left[ 1 - \epsilon_{jk} \left( 1 - \frac{MC_k}{p_{jk}} \right) \right]
$$

---

The goal is now to calculate $\frac{\partial m_{jk}}{\partial p_{jk}}$.

Recall that
$$
m_{jk} = \frac{
Q_{js} \, e^{-\omega_{js}} \, p_{jk}^{1/(\delta-1)}
}{
\left[
\left( \sum_{o \in I_{js}} p_{jo}^{\delta/(\delta-1)} \right)^{\gamma/\delta - 1}
\right]^{1/(\gamma-1)}
}
$$

where $
Q_{js} = Q_s \, e^{-\eta\omega_{js}}
\left( \frac{\eta}{\eta+1} \right)^{\eta}
\left( \frac{
P_{jinput}
}{
P_s
} \right)^{\eta}
$ and $
P_{jinput} = \left[
P_L^{\frac{\gamma}{\gamma-1}} +
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
\right]^{\frac{\gamma-1}{\gamma}}
$

With this we can write


$$
m_{jk} =
\underbrace{
\frac{
Q_s \, e^{-(\eta+1)\omega_{js}} \left( \frac{\eta}{\eta+1} \right)^{\eta}
}{
P_s^{\eta}
}
}_{\text{Aggregate/market-level factors}}
\;
\underbrace{
\left(
P_L^{\frac{\gamma}{\gamma-1}} +
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
\right)^{\frac{(\gamma-1)\eta}{\gamma}}
}_{\text{Composite input cost index}}
\;
\underbrace{
\frac{
p_{jk}^{1/(\delta-1)}
}{
\left( \sum_{o \in I_{js}} p_{jo}^{\delta/(\delta-1)} \right)^{\frac{\gamma/\delta - 1}{\gamma-1}}
}
}_{\text{Own and relative input price effects}}
$$

**I can now differentiate $m_{jk}$ with respect to $p_{jk}$ using the product and chain rules**

---

The derivative with respect to the market-level factors is zero:

$$
\frac{\partial
\frac{
Q_s \, e^{-(\eta+1)\omega_{js}} \left( \frac{\eta}{\eta+1} \right)^{\eta}
}{
P_s^{\eta}
}
}{\partial p_{jk}} = 0
$$

--- 

The derivative with respect to the cost index term is

$$
\frac{\partial
\left(
P_L^{\frac{\gamma}{\gamma-1}} +
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
\right)^{\frac{(\gamma-1)\eta}{\gamma}}
}{\partial p_{jk}}
= \frac{(\gamma-1)\eta}{\gamma}
\cdot
\left(
P_L^{\frac{\gamma}{\gamma-1}} +
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
\right)^{\frac{(\gamma-1)\eta}{\gamma} - 1}
\cdot
\frac{\gamma(\delta-1)}{\delta(\gamma-1)}
\cdot
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)} - 1}
\cdot
\frac{\delta}{(\delta-1)}
\cdot
\frac{p_{jk}^{\delta/(\delta-1)}}{p_{jk}}
$$

Or, grouping the interpretation:

- The term
  $$
  \frac{
    \left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}} 
  }{
    P_L^{\frac{\gamma}{\gamma-1}} + \left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
  }
  $$
  represents the **intermediate share**.

- The term
  $$
  \frac{p_{jk}^{\delta/(\delta-1)}}{\sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)}}
  $$
  represents the **input share in intermediates**.

So, together:

$$
= \eta
\left(
P_L^{\frac{\gamma}{\gamma-1}} +
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
\right)^{\frac{(\gamma-1)\eta}{\gamma}}
\cdot
\underbrace{
\frac{
  \left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
}{
  P_L^{\frac{\gamma}{\gamma-1}} + \left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
}
}_{\text{Intermediate share}}
\cdot
\underbrace{
\frac{p_{jk}^{\delta/(\delta-1)}}{\sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)}}
}_{\text{Input share in intermediates}}
\frac{1}{p_{jk}}
$$

---

Final term the input share

$$
\frac{\partial \frac{
p_{jk}^{1/(\delta-1)}
}{
\left( \sum_{o \in I_{js}} p_{jo}^{\delta/(\delta-1)} \right)^{\frac{\gamma/\delta - 1}{\gamma-1}}
}}{\partial p_{jk}} = \frac{
p_{jk}^{1/(\delta-1)}
}{
\left( \sum_{o \in I_{js}} p_{jo}^{\delta/(\delta-1)} \right)^{\frac{\gamma/\delta - 1}{\gamma-1}}
} \cdot
\left( \frac{1}{\delta-1} - \frac{\gamma- \delta}{(\gamma-1)(\delta-1)}\underbrace{
\frac{p_{jk}^{\delta/(\delta-1)}}{\sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)}}
}_{\text{Input share in intermediates}} \right) \frac{1}{p_{jk}}
$$

---

Now, combining all three components and applying the chain rule, we have

$$
\frac{\partial m_{jk}}{\partial p_{jk}} = \frac{m_{jk}}{p_{jk}}
\left[
\eta \;
\underbrace{
\frac{
\left( \sum\limits_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
}{
P_L^{\frac{\gamma}{\gamma-1}} + \left( \sum\limits_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
}
}_{\text{Intermediate share}}
\cdot
\underbrace{
\frac{p_{jk}^{\delta/(\delta-1)}}{\sum\limits_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)}}
}_{\text{Input share in intermediates}}
+ \left(
\frac{1}{\delta-1} -
\frac{\gamma-\delta}{(\gamma-1)(\delta-1)}
\underbrace{
\frac{p_{jk}^{\delta/(\delta-1)}}{\sum\limits_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)}}
}_{\text{Input share in intermediates}}
\right)
\right]
$$
