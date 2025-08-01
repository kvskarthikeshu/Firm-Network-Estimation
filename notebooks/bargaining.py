import torch
from torch import nn

DTYPE = torch.double

def bargaining_log_objective(p, P_L_val, gamma, delta, eta, beta, j, mc=0.9, eps=1e-12):
    """
    EXACTLY your math, except only minimal PyTorch hygiene (dtype).
    """
    Q_s = torch.tensor(1.0, dtype=DTYPE)
    P_s = torch.tensor(1.0, dtype=DTYPE)
    w_js = torch.arange(len(p), dtype=DTYPE)

    scale = (Q_s / (P_s**eta)) * torch.exp(-(eta + 1) * w_js[j]) * ((eta / (eta + 1))**eta)

    P_L = torch.tensor(P_L_val, dtype=DTYPE)
    power_inner = delta / (delta - 1)
    term1 = P_L ** (gamma / (gamma - 1))
    term2_sum = torch.sum(p ** power_inner)
    outer_exponent = gamma * (delta - 1) / (delta * (gamma - 1))
    term2 = term2_sum ** outer_exponent
    combined = term1 + term2

    final_exponent = ((gamma - 1) / gamma) * (eta - 1 / (gamma - 1))
    expr = combined ** final_exponent

    numerator = p[j] ** (1 / (delta - 1))
    denominator_exponent = (gamma / delta - 1) / (gamma - 1)
    denominator = term2_sum ** denominator_exponent
    expr_2 = numerator / denominator

    expr_final = expr_2 * expr * scale

    # Seller GFT (yours)
    GFT_jk = expr_final * (p[j] - mc)

    # Outside vector (yours)
    outside = p.detach().clone()
    outside[j] = 1.2 * outside[j]

    o_term2_sum = torch.sum(outside ** power_inner)
    o_term2 = o_term2_sum ** outer_exponent
    o_combined = term1 + o_term2

    # Buyer GFT (yours; including the factor -1/(eta+1))
    GFT_js_raw = (combined ** ((eta + 1)*((gamma-1)/(gamma)))) - (o_combined ** ((eta + 1)*((gamma-1)/(gamma))))
    GFT_js = scale * GFT_js_raw * (-1/(eta + 1))

    # Log Nash product with clamps
    GFT_jk_safe = torch.clamp(GFT_jk, min=eps)
    GFT_js_safe = torch.clamp(GFT_js, min=eps)
    obj = beta * torch.log(GFT_js_safe) + (1 - beta) * torch.log(GFT_jk_safe)
    return obj  # maximize

def maximize_price_for_j_nosigmoid(p_init, j, P_L_val, gamma, delta, eta, beta,
                                   mc=0.9, lo=None, hi=None, steps=10, lr=0.005,
                                   clip_grad=10.0):
    p_fixed = p_init.detach().clone().to(dtype=DTYPE)
    device = p_fixed.device

    if lo is None:
        lo = max(mc + 1e-6, 1e-6)  # keep above MC and positive
    if hi is None:
        hi = float(p_fixed.max().item() * 5.0 + 10.0)

    # Leaf parameter: start from current p_j
    p_j_param = nn.Parameter(torch.tensor(float(p_fixed[j].item()), dtype=DTYPE, device=device))
    opt = torch.optim.Adam([p_j_param], lr=lr)

    best_obj = -float("inf")
    best_pj  = p_j_param.detach().clone()

    for t in range(steps):
        opt.zero_grad()

        p = p_fixed.clone()
        p[j] = p_j_param

        obj = bargaining_log_objective(p, P_L_val, gamma, delta, eta, beta, j, mc=mc)
        print(-obj, p[j])
        if not torch.isfinite(obj):
            # Bail early if objective is undefined; you can also reduce lr here.
            break

        loss = -obj  # gradient ascent
        loss.backward()

        if clip_grad is not None:
            torch.nn.utils.clip_grad_norm_([p_j_param], max_norm=clip_grad)

        opt.step()

        # Hard projection to [lo, hi]
        with torch.no_grad():
            p_j_param.clamp_(lo, hi)
            val = obj.item()
            if val > best_obj:
                print(val)
                best_obj = val
                best_pj = p_j_param.detach().clone()

    # Restore best iterate
    with torch.no_grad():
        p_j_param.data.copy_(best_pj)

    p_star = p_fixed.clone()
    p_star[j] = p_j_param
    obj_star = bargaining_log_objective(p_star, P_L_val, gamma, delta, eta, beta, j, mc=mc)

    return p_star.detach(), float(p_star[j].detach()), float(obj_star.detach())

def grad_at_max_simple(p_star, j, P_L_val, gamma, delta, eta, beta, mc=0.9):
    # Make p_j a leaf Parameter at the optimum value
    p_star = p_star.detach().clone().to(dtype=torch.double)
    p_j = nn.Parameter(torch.tensor(float(p_star[j].item()), dtype=torch.double))

    # Rebuild p with p_j as the only thing requiring grad
    p = p_star.clone()
    p[j] = p_j

    obj = bargaining_log_objective(p, P_L_val, gamma, delta, eta, beta, j, mc=mc)

    # Get d obj / d p_j
    (dobj_dpj,) = torch.autograd.grad(obj, p_j, retain_graph=False)
    return float(dobj_dpj.item())

def actaul_max(p_star,j, P_L_val, gamma, delta, eta, beta, mc=0.9):
    theta = (beta/(1-beta))
    Q_s = torch.tensor(1.0, dtype=DTYPE)
    P_s = torch.tensor(1.0, dtype=DTYPE)
    w_js = torch.arange(len(p_star), dtype=DTYPE)

    scale = (Q_s / (P_s**eta)) * torch.exp(-(eta + 1) * w_js[j]) * ((eta / (eta + 1))**eta)
    P_L = torch.tensor(P_L_val, dtype=DTYPE)
    power_inner = delta / (delta - 1)
    term1 = P_L ** (gamma / (gamma - 1))
    term2_sum = torch.sum(p_star ** power_inner)
    outer_exponent = gamma * (delta - 1) / (delta * (gamma - 1))
    term2 = term2_sum ** outer_exponent
    combined = term1 + term2

    final_exponent = ((gamma - 1) / gamma) * (eta - 1 / (gamma - 1))
    expr = combined ** final_exponent

    numerator = p_star[j] ** (1 / (delta - 1))
    denominator_exponent = (gamma / delta - 1) / (gamma - 1)
    denominator = term2_sum ** denominator_exponent
    expr_2 = numerator / denominator

    expr_final = expr_2 * expr * scale

    # Seller GFT (yours)

    # Outside vector (yours)
    outside = p_star.detach().clone()
    outside[j] = 1.2 * outside[j]

    o_term2_sum = torch.sum(outside ** power_inner)
    o_term2 = o_term2_sum ** outer_exponent
    o_combined = term1 + o_term2

    # Buyer GFT (yours; including the factor -1/(eta+1))
    GFT_js_raw = (combined ** ((eta + 1)*((gamma-1)/(gamma)))) - (o_combined ** ((eta + 1)*((gamma-1)/(gamma))))

    s_inter = term2/combined
    s_input = numerator/term2_sum

    theta = theta*(1+eta)*(s_inter)*(s_input) * (combined ** ((eta + 1)*((gamma-1)/(gamma)))) /GFT_js_raw

    epsilon = - (eta - 1 / (gamma - 1))* (s_inter)*(s_input) - (1/(delta-1)) + ((gamma-delta)/((gamma-1)*(delta-1)))*s_input
    print(epsilon)
    pp = (theta+epsilon)/(theta+epsilon-1)

    return pp*mc
# Example values (your choice of signs kept)
gamma, delta, eta, beta = 0.8, 0.4, -1.5, 0.7
P_L_val = 2.0
p0 = torch.tensor([1.0], dtype=DTYPE)

p_star, p_j_star, obj_star = maximize_price_for_j_nosigmoid(
    p_init=p0, j=0, P_L_val=P_L_val, gamma=gamma, delta=delta, eta=eta, beta=beta,
    mc=0.9, lo=0.9001, hi=10.0, steps=10, lr=0.03
)

print("Optimal p_j:", p_j_star)
print("Objective at optimum:", obj_star)
print("Full price vector:", p_star.numpy())


# Example usage AFTER your maximize call
# p_star, p_j_star, obj_star = maximize_price_for_j_nosigmoid(...)
g = grad_at_max_simple(
    p_star, j=0, P_L_val=P_L_val,
    gamma=gamma, delta=delta, eta=eta, beta=beta, mc=0.9
)
print("Gradient at max (d obj / d p_j):", g)

print(actaul_max(p0,0, P_L_val, gamma, delta, eta, beta, mc=0.9))
