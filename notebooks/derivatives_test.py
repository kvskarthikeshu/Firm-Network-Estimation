import torch

def seller_gains_from_trade_autograd(p_jk_vals, P_L_val, gamma, delta, eta):
    results = []
    for j in range(len(p_jk_vals)):
        # Create new tensors each loop to preserve graph
        P_L = torch.tensor(P_L_val, requires_grad=True)
        p_jk = torch.tensor(p_jk_vals, requires_grad=True)

        # First part: composite expression
        scale = 1.0
        term1 = P_L ** (gamma / (gamma - 1))
        power_inner = delta / (delta - 1)
        term2_sum = torch.sum(p_jk ** power_inner)
        outer_exponent = gamma * (delta - 1) / (delta * (gamma - 1))
        term2 = term2_sum ** outer_exponent
        combined = term1 + term2
        final_exponent = (gamma - 1) * eta / gamma
        expr = combined ** final_exponent

        # Second part: ratio expression
        numerator = p_jk[j] ** (1 / (delta - 1))
        denominator_exponent = (gamma / delta - 1) / (gamma - 1)
        denominator = term2_sum ** denominator_exponent
        expr_2 = numerator / denominator

        # Final expression
        expr_final = expr_2 * expr * scale
        GFT_j = expr_final * (p_jk[j] - 0.9)
        GFT_j.backward()

        results.append({
            "dP_L": P_L.grad.item(),
            "dp_jk": p_jk.grad[j].item()
        })

    return results


def seller_gains_from_trade_manual(p_jk_vals, P_L_val, gamma, delta, eta):
    results = []
    for j in range(len(p_jk_vals)):
        # Convert to torch for consistent arithmetic
        P_L = torch.tensor(P_L_val)
        p_jk = torch.tensor(p_jk_vals)

        scale = 1.0
        term1 = P_L ** (gamma / (gamma - 1))
        power_inner = delta / (delta - 1)
        term2_sum = torch.sum(p_jk ** power_inner)
        outer_exponent = gamma * (delta - 1) / (delta * (gamma - 1))
        term2 = term2_sum ** outer_exponent
        combined = term1 + term2
        final_exponent = (gamma - 1) * eta / gamma
        expr = combined ** final_exponent

        numerator = p_jk[j] ** (1 / (delta - 1))
        denominator_exponent = (gamma / delta - 1) / (gamma - 1)
        denominator = term2_sum ** denominator_exponent
        expr_2 = numerator / denominator
        expr_final = expr_2 * expr * scale

        input_share = (p_jk[j] ** power_inner) / term2_sum
        share_intermediate = term2 / combined

        d_expr = eta * share_intermediate * input_share
        d_numerator = 1 / (delta - 1)
        d_denominator = -((gamma - delta) / ((gamma - 1) * (delta - 1))) * input_share
        d_expr2 = d_numerator + d_denominator

        derivative = (d_expr2 + d_expr) * expr_final / p_jk[j]
        derivative_L = eta * (term1 / combined) * expr_final / P_L
        GFT_derivative_L = (p_jk[j] - 0.9)*derivative_L
        GFT_derivative = expr_final + (p_jk[j] - 0.9) * derivative

        results.append({
            "dP_L": GFT_derivative_L.item(),
            "dp_jk": GFT_derivative.item()
        })

    return results


if __name__ == "__main__":
    gamma = 3.0
    delta = 2.0
    eta = 1.5
    P_L_val = 2.0
    p_jk_vals = [1.0, 2.0, 3.0]

    print("=== Autograd for Seller Gains from Trade ===")
    auto_grads = seller_gains_from_trade_autograd(p_jk_vals, P_L_val, gamma, delta, eta)
    for j, grad in enumerate(auto_grads):
        print(f"j = {j}: dP_L = {grad['dP_L']:.6f}, dp_jk = {grad['dp_jk']:.6f}")

    print("\n=== Manual for Seller Gains from Trade ===")
    manual_grads = seller_gains_from_trade_manual(p_jk_vals, P_L_val, gamma, delta, eta)
    for j, grad in enumerate(manual_grads):
        print(f"j = {j}: dP_L = {grad['dP_L']:.6f}, dp_jk = {grad['dp_jk']:.6f}")
