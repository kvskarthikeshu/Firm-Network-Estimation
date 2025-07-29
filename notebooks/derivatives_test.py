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

# Hand calculated derivatives

share_intermediate = term2/combined
for j in range(len(p_jk)):
    input_share = (p_jk[j] ** power_inner) / term2_sum
    derivative = eta * expr * share_intermediate * input_share / p_jk[j]
    print(f"derivative w.r.t. p_jk[{j}]:", derivative.item())
