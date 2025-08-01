import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.autograd import gradcheck

# TODO fix bargaining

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
        final_exponent = ((gamma - 1)  / gamma)*(eta-1/(gamma-1))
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
        final_exponent = ((gamma - 1)  / gamma)*(eta-1/(gamma-1))
        expr = combined ** final_exponent

        numerator = p_jk[j] ** (1 / (delta - 1))
        denominator_exponent = (gamma / delta - 1) / (gamma - 1)
        denominator = term2_sum ** denominator_exponent
        expr_2 = numerator / denominator
        expr_final = expr_2 * expr * scale

        input_share = (p_jk[j] ** power_inner) / term2_sum
        share_intermediate = term2 / combined

        d_expr = (eta-1/(gamma-1)) * share_intermediate * input_share
        d_numerator = 1 / (delta - 1)
        d_denominator = -((gamma - delta) / ((gamma - 1) * (delta - 1))) * input_share
        d_expr2 = d_numerator + d_denominator

        derivative = (d_expr2 + d_expr) * expr_final / p_jk[j]
        derivative_L = (eta-1/(gamma-1)) * (term1 / combined) * expr_final / P_L
        GFT_derivative_L = (p_jk[j] - 0.9)*derivative_L
        GFT_derivative = expr_final + (p_jk[j] - 0.9) * derivative

        results.append({
            "dP_L": GFT_derivative_L.item(),
            "dp_jk": GFT_derivative.item()
        })

    return results

def bargaining(p_jk_vals, P_L_val, gamma, delta, eta, beta, j):
    Q_s = 1.0
    P_s = 1.0
    w_js = torch.arange(len(p_jk_vals), dtype=torch.double)

    scale = (Q_s / P_s**eta) * torch.exp(-(eta + 1) * w_js[j]) * (eta / (eta + 1))**eta

    # Convert list to tensor with gradient tracking
    p_jk = torch.tensor(p_jk_vals, dtype=torch.double, requires_grad=True)
    P_L = torch.tensor(P_L_val, dtype=torch.double)

    # Seller problem
    term1 = P_L ** (gamma / (gamma - 1))
    power_inner = delta / (delta - 1)
    term2_sum = torch.sum(p_jk ** power_inner)
    outer_exponent = gamma * (delta - 1) / (delta * (gamma - 1))
    term2 = term2_sum ** outer_exponent
    combined = term1 + term2
    final_exponent = ((gamma - 1) / gamma) * (eta - 1 / (gamma - 1))
    expr = combined ** final_exponent

    numerator = p_jk[j] ** (1 / (delta - 1))
    denominator_exponent = (gamma / delta - 1) / (gamma - 1)
    denominator = term2_sum ** denominator_exponent
    expr_2 = numerator / denominator

    expr_final = expr_2 * expr * scale
    GFT_jk = expr_final * (p_jk[j] - 0.9)

    # Buyer problem
    # NOTE: detach+clone to avoid interfering with graph
    outside_p_jk = torch.tensor(p_jk_vals, dtype=torch.double)
    outside_p_jk[j] = 1.2 * outside_p_jk[j]
    o_term2_sum = torch.sum(outside_p_jk ** power_inner)
    o_term2 = o_term2_sum ** outer_exponent
    o_combined = term1 + o_term2

    buyer_exponent = ((eta + 1) * (gamma - 1) / gamma)
    GFT_js = scale * (-1 / (eta + 1))**eta * (combined ** buyer_exponent - o_combined ** buyer_exponent)

    bargaining_obj = (GFT_js ** beta) * (GFT_jk ** (1 - beta))

    # Correct gradient computation
    grad = torch.autograd.grad(bargaining_obj, p_jk)[0]

    print(f"bargaining(p_jk[{j}]):", bargaining_obj.item())
    print(f"gradient wrt p_jk[{j}]:", grad[j].item())

    return bargaining_obj

def safe_bargaining(p_jk_vals, P_L_val, gamma, delta, eta, beta, j):
    p = torch.tensor(p_jk_vals, dtype=torch.double)
    p.requires_grad_(False)  # disable graph
    return bargaining(p, P_L_val, gamma, delta, eta, beta, j).item()

def plot_bargaining_and_grad(j=0, base_p_jk_vals=[2.0],
                              vary_range=(0.5, 5.0), num_points=300,
                              gamma=3.0, delta=2.0, eta=-1.5,
                              P_L_val=2.0, beta=0.7):

    p_jk_vals = list(base_p_jk_vals)
    x_vals = np.linspace(vary_range[0], vary_range[1], num_points)
    y_vals = []
    dy_vals = []

    for x in x_vals:
        p_jk_vals[j] = x
        # Enable gradient
        p = torch.tensor(p_jk_vals, dtype=torch.double, requires_grad=True)
        obj = bargaining(p, P_L_val, gamma, delta, eta, beta, j)
        grad = torch.autograd.grad(obj, p)[0]
        y_vals.append(obj.item())
        dy_vals.append(grad[j].item())

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color = 'tab:blue'
    ax1.set_xlabel(f'$p_{{jk}}$')
    ax1.set_ylabel('Bargaining objective', color=color)
    ax1.plot(x_vals, y_vals, color=color)
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('Gradient', color=color)
    ax2.plot(x_vals, dy_vals, color=color, linestyle='--')
    ax2.axhline(0, color='black', linewidth=0.5, linestyle=':')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('Bargaining objective and its gradient')
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    gamma = 0.8
    delta = 0.4
    eta = -1.5
    P_L_val = 2.0
    p_jk_vals = [5.4]
    beta = 0.7
    print("=== Autograd for Seller Gains from Trade ===")
    auto_grads = seller_gains_from_trade_autograd(p_jk_vals, P_L_val, gamma, delta, eta)
    for j, grad in enumerate(auto_grads):
        print(f"j = {j}: dP_L = {grad['dP_L']:.6f}, dp_jk = {grad['dp_jk']:.6f}")

    print("\n=== Manual for Seller Gains from Trade ===")
    manual_grads = seller_gains_from_trade_manual(p_jk_vals, P_L_val, gamma, delta, eta)
    for j, grad in enumerate(manual_grads):
        print(f"j = {j}: dP_L = {grad['dP_L']:.6f}, dp_jk = {grad['dp_jk']:.6f}")

    for j in range(len(p_jk_vals)):
        bargaining(p_jk_vals, P_L_val, gamma, delta, eta, beta, j)

    #plot_bargaining_and_grad()



    def wrapper(p_jk_vals_):
        return bargaining(p_jk_vals_, P_L_val, gamma, delta, eta, beta, j)

    p_init = torch.tensor([2.0], dtype=torch.double, requires_grad=True)
    gradcheck(wrapper, (p_init,), eps=1e-6, atol=1e-4, rtol=1e-3)
