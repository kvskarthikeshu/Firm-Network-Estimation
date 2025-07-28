## Bargaining Model

This model describes how firms within a sector produce differentiated outputs using labor and intermediate inputs, face substitution across inputs and across firms, and determine equilibrium quantities and prices via a bargaining process or optimal pricing condition. We start from sectoral aggregation and firm-level production structure, and eventually solve for equilibrium output, input demand, and pricing.

---

### 1. Sector Output Aggregation

Let $Q_{js}$ denote the output of firm $j$ in sector $s$. The sectoral output, $Q_s$, is defined via a CES (Constant Elasticity of Substitution) aggregator:

$$
Q_s = \left( \sum_{j \in J_s} Q_{js}^{\frac{\eta+1}{\eta}} \right)^{\frac{\eta}{\eta+1}}
$$

**Interpretation:**
- This expression captures the fact that outputs across firms are differentiated.
- The parameter $\eta$ controls the elasticity of substitution between firm-level outputs:
  - As $\eta \to \infty$, firm outputs become perfect substitutes and $Q_s \to \sum_j Q_{js}$.
  - As $\eta \to 0$, outputs become perfect complements, and sector output requires contributions from all firms.

---

### 2. Pricing within the Sector

Given the CES aggregation, the inverse demand (pricing) function for firm $j$ is:

$$
P_{js} = P_s \left( \frac{Q_{js}}{Q_s} \right)^{1/\eta}
$$

**Key Points:**
- Larger firms with higher $Q_{js}$ face lower prices per unit—this reflects downward-sloping demand.
- Firms are monopolistic competitors facing residual demand determined by $Q_s$ and $\eta$.

---

### 3. Firm-Level Production Technology

Each firm combines labor and a composite input via a CES production function:

$$
Q_{js} = e^{\omega_{js}} \left( L_{js}^{\gamma} + M_{js}^{\gamma} \right)^{1/\gamma}
$$

- $\omega_{js}$ is log productivity.
- $M_{js}$ is a composite index of intermediate inputs.
- $\gamma = \frac{\sigma - 1}{\sigma}$, where $\sigma$ is the elasticity of substitution between labor and intermediates.

**Special Cases:**
- As $\sigma \to 1$, $\gamma \to 0$, and the production function becomes Cobb-Douglas.
- As $\sigma \to \infty$, inputs become perfect substitutes.

---

### 4. Composite Input Formation

Each firm $j$ uses multiple input goods $m_{jk}$ to form a composite input:

$$
M_{js} = \left( \sum_{k \in I_{js}} m_{jk}^{\delta} \right)^{1/\delta}
$$

- $\delta = \frac{\alpha - 1}{\alpha}$, where $\alpha$ is the elasticity of substitution across materials.
- High $\alpha$ implies high substitutability across different materials.

**Implication:**
- This allows the firm to flexibly allocate spending across multiple inputs depending on relative prices.

---

### 5. Firm Revenue and Marginal Revenue

Given the pricing structure, revenue for firm $j$ is:

$$
R_{js} = P_{js} Q_{js} = \frac{P_s}{Q_s^{1/\eta}} Q_{js}^{1 + 1/\eta}
$$

Taking derivative w.r.t. $Q_{js}$ yields marginal revenue:

$$
MR_{js} = \frac{\eta+1}{\eta} \frac{P_s}{Q_s^{1/\eta}} Q_{js}^{1/\eta}
$$

**Observation:**
- Marginal revenue is increasing in output, but at a decreasing rate due to the downward-sloping demand curve implied by CES preferences.

---

### 6. Firm Cost Structure

The total cost of firm $j$ is the sum of labor and material expenditures:

$$
C_{js} = P_L L_{js} + \sum_{k \in I_{js}} p_{jk} m_{jk}
$$

This structure leads to a standard cost minimization problem:

$$
\min_{L_{js}, \{m_{jk}\}} P_L L_{js} + \sum_{k \in I_{js}} p_{jk} m_{jk}
$$

subject to:

$$
Q_{js} = e^{\omega_{js}} \left( L_{js}^{\gamma} + \left( \sum_{k \in I_{js}} m_{jk}^{\delta} \right)^{\gamma/\delta} \right)^{1/\gamma}
$$

---

### 7. First Order Conditions and Input Demand

Using the Lagrangian method, we derive optimality conditions for labor and inputs. These allow us to derive input demand functions that scale with labor:

$$
m_{jk} = \bar{\phi_{jk}} \, L_{js}
$$

where $
\bar{\phi}_{jk} =
\frac{
p_{jk}^{1/(\delta-1)}
}{
\left[
\left( \sum_{o \in I_{js}} p_{jo}^{\delta/(\delta-1)} \right)^{\gamma/\delta - 1}
\right]^{1/(\gamma-1)}
}
$ captures how prices shape input allocation. After solving and substituting expressions, we can express $L_{js}$ as a function of $Q_{js}$ and all input prices, leading to a closed-form for all inputs in terms of firm output.

---

### 8. Aggregating Costs

Once input demands are known, we derive the cost function:

$$
C_{js} = Q_{js} \, e^{-\omega_{js}} \, P_{jinput}
$$

where $P_{jinput}$ is a firm-specific price index that aggregates labor and input prices:

$$
P_{jinput} = \left[
P_L^{\frac{\gamma}{\gamma-1}} +
\left( \sum_{k \in I_{js}} p_{jk}^{\delta/(\delta-1)} \right)^{\frac{\gamma(\delta-1)}{\delta(\gamma-1)}}
\right]^{\frac{\gamma - 1}{\gamma}}
$$

---

### 9. Marginal Cost

The marginal cost of production, derived from the cost function, is:

$$
MC_{js} = e^{-\omega_{js}} \, P_{jinput}
$$

This increases with input prices and decreases with productivity.

---

### 10. Profit Maximization and Equilibrium Output

Setting marginal revenue equal to marginal cost:

$$
\frac{\eta+1}{\eta} \frac{P_s}{Q_s^{1/\eta}} Q_{js}^{1/\eta} = e^{-\omega_{js}} P_{jinput}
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

Or more compactly:

$$
Q_{js} = Q_s \, e^{-\eta \omega_{js}} \left( \frac{\eta}{\eta+1} \right)^{\eta} \left( \frac{P_{jinput}}{P_s} \right)^{\eta}
$$

**Interpretation:**
- Firms with higher productivity ($\omega_{js}$) produce more.
- Firms with lower input costs ($P_{jinput}$) produce more.
- Sector-wide competition (via $\eta$ and $P_s$) disciplines output.

---

### 11. Equilibrium Prices

Substitute $Q_{js}$ back into the pricing rule:

$$
P_{js} = P_s \left( \frac{Q_{js}}{Q_s} \right)^{1/\eta} = e^{-\omega_{js}} \left( \frac{\eta}{\eta+1} \right) P_{jinput}
$$

**Interpretation:**
- Final output prices incorporate both firm productivity and composite input costs.
- More productive firms charge lower prices.

---

### Summary of Insights

- **Productivity Advantage:** High $\omega_{js}$ leads to low marginal cost, high output, and low price.
- **Input Cost Pass-Through:** Input price shocks increase $P_{jinput}$ and get passed into $P_{js}$.
- **Market Power:** Elasticity $\eta$ determines how strongly firm behavior responds to costs and productivity.
- **Cost Efficiency:** Optimal input mix minimizes cost via substitution, shaped by $\alpha$ and $\sigma$.

This framework allows for analytical and quantitative exploration of firm behavior under monopolistic competition, rich substitution possibilities, and heterogeneous productivity. It is amenable to empirical estimation and policy counterfactuals involving shocks to wages, input prices, or market structure.
