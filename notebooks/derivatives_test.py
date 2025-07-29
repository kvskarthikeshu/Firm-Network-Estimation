import torch

# Define constants
gamma = 3.0
delta = 2.0
eta = 1.5

# Create dummy values for P_L and p_jk
P_L = torch.tensor(2.0, requires_grad=True)
p_jk = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)  # Example values for p_jk over k in I_{js}

# Step-by-step construction of the expression
for j in range(len(p_jk)):

    scale = 1.0
    term1 = P_L ** (gamma / (gamma - 1))

    power_inner = delta / (delta - 1)
    term2_sum = torch.sum(p_jk ** power_inner)

    outer_exponent = gamma * (delta - 1) / (delta * (gamma - 1))
    term2 = term2_sum ** outer_exponent

    combined = term1 + term2

    final_exponent = (gamma - 1) * eta / gamma
    expr = combined ** final_exponent

    # Recompute term2_sum since the graph was freed
    numerator = p_jk[j] ** (1 / (delta - 1))
    denominator_exponent = (gamma / delta - 1) / (gamma - 1)
    denominator = term2_sum ** denominator_exponent
    expr_2 = numerator / denominator

    # Final expression: product of both

    expr_final = expr_2 * expr * scale
    GFT_j = expr_final*(p_jk[j] - 0.9)
    # Compute gradient
    GFT_j.backward()

    # Print gradients
    print("d(expr_final)/dP_L:", P_L.grad.item())
    print("d(expr_final)/dp_jk:", p_jk.grad[j].tolist())

    P_L.grad.zero_()
    p_jk.grad.zero_()

    input_share = (p_jk[j] ** power_inner) / term2_sum
    share_intermediate = term2 / combined
    # Derivative of expr
    d_expr = eta * share_intermediate * input_share

    # Derivative of expr_2
    d_numerator = 1 / (delta - 1)
    d_denominator = -((gamma - delta) / ((gamma - 1) * (delta - 1))) * input_share
    d_expr2 = d_numerator + d_denominator

    # Total derivative
    derivative =  d_expr2 +  d_expr
    derivative = derivative * expr_final / p_jk[j]  # Chain rule with respect to p_jk[j]

    derivative_L = eta* (term1/combined) * expr_final/ P_L
    GFT_derivative = expr_final + (p_jk[j]-0.9)*derivative
    print(f"analytical d(expr_final)/dp_jk[{j}]:", GFT_derivative.item())
    print(f"analytical d(expr_final)/dP_L]:", derivative_L.item())
