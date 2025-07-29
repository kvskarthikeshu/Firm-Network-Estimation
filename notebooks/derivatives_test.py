import torch

# Define constants
gamma = 3.0
delta = 2.0
eta = 1.5

# Create dummy values for P_L and p_jk
P_L = torch.tensor(2.0, requires_grad=True)
p_jk = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)  # Example values for p_jk over k in I_{js}

# Step-by-step construction of the expression
term1 = P_L ** (gamma / (gamma - 1))

power_inner = delta / (delta - 1)
term2_sum = torch.sum(p_jk ** power_inner)

outer_exponent = gamma * (delta - 1) / (delta * (gamma - 1))
term2 = term2_sum ** outer_exponent

combined = term1 + term2

final_exponent = (gamma - 1) * eta / gamma
expr = combined ** final_exponent

# Compute gradient
expr.backward()

# Print gradients
print("d(expr)/dP_L:", P_L.grad.item())
print("d(expr)/dp_jk:", p_jk.grad.tolist())

# Hand-calculated derivatives
share_intermediate = term2 / combined
for j in range(len(p_jk)):
    input_share = (p_jk[j] ** power_inner) / term2_sum
    derivative = eta * expr * share_intermediate * input_share / p_jk[j]
    print(f"analytical d(expr)/dp_jk[{j}]:", derivative.item())

# Reset gradients


# Second expression
for j in range(len(p_jk)):
    P_L.grad.zero_()
    p_jk.grad.zero_()

    # Recompute term2_sum since the graph was freed
    term2_sum = torch.sum(p_jk ** power_inner)
    numerator = p_jk[j] ** (1 / (delta - 1))
    denominator_exponent = (gamma / delta - 1) / (gamma - 1)
    denominator = term2_sum ** denominator_exponent
    expr_2 = numerator / denominator

    # Backward for expr_2
    expr_2.backward()

    print(f"d(expr_2)/dp_jk[{j}]:", p_jk.grad[j].item())

    # Hand-calculated derivatives

    input_share = (p_jk[j] ** power_inner) / term2_sum
    derivative = expr_2 *(1/(delta-1)- (gamma-delta)/((gamma-1)*(delta-1))*input_share)/ p_jk[j]
    print(f"analytical d(expr_2)/dp_jk[{j}]:", derivative.item())
