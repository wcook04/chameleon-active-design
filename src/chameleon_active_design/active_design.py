"""Active experiment design for discriminating symbolic Chameleon policies.

Implements:
- Exact Bayesian Expected Information Gain (Box & Hill 1967; Cavagnaro et al. 2010; BMD 2026),
- ATLAS posterior-weighted pairwise KL divergence (Elteto et al., arXiv:2606.12386, Eq. 2),
- Coverage-guarded hybrid EIG (guarding against Chari & Pattanaik, arXiv:2602.06818 collapse),
- Matched RandomPool and StaticBoard baselines,
- LLM-IDEA identifiability matrix across design classes (arXiv:2610.11253), and
- Posterior predictive checks (PPC) with misspecification flagging & candidate expansion
  (MDA v5, arXiv:2608.09696).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence
import numpy as np

from .policies import Policy
from .spec import GameSpec


EPS = 1e-12


def entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, EPS, 1.0)
    return float(-np.sum(p * np.log(p)))


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p_c = np.clip(p, EPS, 1.0)
    q_c = np.clip(q, EPS, 1.0)
    return float(np.sum(p_c * (np.log(p_c) - np.log(q_c))))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


def precompute_predictions(
    policies: Sequence[Policy],
    games: Sequence[GameSpec],
) -> np.ndarray:
    """Return prediction tensor of shape (n_policies, n_games, n_actions)."""
    n_p = len(policies)
    n_g = len(games)
    n_a = len(games[0].candidates)
    preds = np.zeros((n_p, n_g, n_a), dtype=np.float64)
    for i, policy in enumerate(policies):
        for j, game in enumerate(games):
            preds[i, j] = policy.predict(game)
    return preds


def expected_information_gain(posterior: np.ndarray, game_preds: np.ndarray) -> float:
    """Exact mutual information I(H; Y | G) = H(E_q[P(Y|H,G)]) - E_q[H(P(Y|H,G))]."""
    marginal = posterior @ game_preds  # shape (n_actions,)
    h_marg = entropy(marginal)
    h_cond = float(np.sum([posterior[i] * entropy(game_preds[i]) for i in range(len(posterior))]))
    return max(0.0, h_marg - h_cond)


def atlas_pairwise_kl(posterior: np.ndarray, game_preds: np.ndarray) -> float:
    """Posterior-weighted average pairwise KL disagreement (ATLAS Eq. 2)."""
    n_p = len(posterior)
    score = 0.0
    for i in range(n_p):
        if posterior[i] < 1e-9:
            continue
        for j in range(n_p):
            if i == j or posterior[j] < 1e-9:
                continue
            score += float(posterior[i] * posterior[j]) * kl_divergence(game_preds[i], game_preds[j])
    return score


def identifiability_audit(
    policies: Sequence[Policy],
    games: Sequence[GameSpec],
    threshold_nats: float = 0.02,
) -> dict:
    """LLM-IDEA style audit: determine which policy pairs are distinguishable under `games`."""
    preds = precompute_predictions(policies, games)
    n_p = len(policies)
    max_js = np.zeros((n_p, n_p), dtype=np.float64)
    witness_game: dict[str, str] = {}
    indistinguishable_pairs: list[tuple[str, str, float]] = []

    for i in range(n_p):
        for j in range(i + 1, n_p):
            best_val = -1.0
            best_gid = ""
            for g_idx, game in enumerate(games):
                val = js_divergence(preds[i, g_idx], preds[j, g_idx])
                if val > best_val:
                    best_val = val
                    best_gid = game.game_id
            max_js[i, j] = max_js[j, i] = best_val
            pair_key = f"{policies[i].name}__vs__{policies[j].name}"
            witness_game[pair_key] = best_gid
            if best_val < threshold_nats:
                indistinguishable_pairs.append((policies[i].name, policies[j].name, float(best_val)))

    return {
        "policy_names": [p.name for p in policies],
        "n_games": len(games),
        "threshold_nats": threshold_nats,
        "max_js_matrix": max_js.tolist(),
        "witness_games": witness_game,
        "indistinguishable_pairs": indistinguishable_pairs,
        "fully_identifiable": len(indistinguishable_pairs) == 0,
    }


@dataclass
class DesignRunResult:
    selector_name: str
    target_name: str
    in_candidate_set: bool
    budget: int
    selected_game_ids: list[str]
    selected_round_classes: list[str]
    posterior_history: list[list[float]]
    map_policy_history: list[str]
    true_posterior_history: list[float]  # 0.0 if target is out of set
    heldout_log_loss_history: list[float]
    rounds_to_recovery: int | None  # First round where true posterior >= threshold (None if never)
    final_map_policy: str
    final_map_prob: float
    ppc_excess_nll: float  # Observed NLL minus MAP model's own expected entropy (misspecification signal)
    ppc_flagged_misspecified: bool
    design_class_coverage: dict[str, int] = field(default_factory=dict)


def heldout_predictive_log_loss(
    posterior: np.ndarray,
    candidate_preds_heldout: np.ndarray,
    target_probs_heldout: np.ndarray,
) -> float:
    """Expected cross-entropy of posterior predictive distribution against true held-out probs."""
    # posterior predictive: shape (n_heldout, n_actions)
    post_pred = np.tensordot(posterior, candidate_preds_heldout, axes=([0], [0]))
    post_pred = np.clip(post_pred, EPS, 1.0)
    # Cross-entropy averaged across held-out games
    ce = -np.sum(target_probs_heldout * np.log(post_pred), axis=1)
    return float(np.mean(ce))


def run_active_session(
    selector_name: str,
    candidate_policies: Sequence[Policy],
    pool_games: Sequence[GameSpec],
    heldout_games: Sequence[GameSpec],
    target_policy: Policy,
    budget: int,
    rng: np.random.Generator,
    recovery_threshold: float = 0.95,
    allow_repeats: bool = True,
    coverage_epsilon: float = 0.15,
    ppc_z_threshold: float = 2.0,
) -> DesignRunResult:
    """Run one sequential experiment-design episode against a target agent policy."""
    n_p = len(candidate_policies)
    n_g = len(pool_games)
    pool_preds = precompute_predictions(candidate_policies, pool_games)
    heldout_preds = precompute_predictions(candidate_policies, heldout_games)
    target_heldout_probs = np.stack([target_policy.predict(g) for g in heldout_games], axis=0)

    policy_names = [p.name for p in candidate_policies]
    target_idx = policy_names.index(target_policy.name) if target_policy.name in policy_names else None

    log_post = np.full(n_p, -np.log(n_p), dtype=np.float64)
    posterior = np.full(n_p, 1.0 / n_p, dtype=np.float64)

    selected_indices: list[int] = []
    selected_actions: list[int] = []
    selected_game_ids: list[str] = []
    selected_round_classes: list[str] = []
    posterior_history: list[list[float]] = [posterior.tolist()]
    map_history: list[str] = [policy_names[int(np.argmax(posterior))]]
    true_post_history: list[float] = [float(posterior[target_idx]) if target_idx is not None else 0.0]
    heldout_loss_history: list[float] = [
        heldout_predictive_log_loss(posterior, heldout_preds, target_heldout_probs)
    ]

    used_mask = np.zeros(n_g, dtype=bool)
    round_class_counts: dict[str, int] = {}
    all_classes = sorted({g.round_class for g in pool_games})
    rounds_to_recovery: int | None = None

    for step in range(budget):
        eligible = np.arange(n_g) if allow_repeats else np.where(~used_mask)[0]
        if len(eligible) == 0:
            eligible = np.arange(n_g)

        if selector_name == "random":
            chosen_idx = int(rng.choice(eligible))
        elif selector_name == "static_only":
            static_eligible = [i for i in eligible if pool_games[i].round_class == "static_single"]
            chosen_idx = int(rng.choice(static_eligible if static_eligible else eligible))
        elif selector_name == "eig":
            scores = np.array([expected_information_gain(posterior, pool_preds[:, i, :]) for i in eligible])
            max_score = np.max(scores)
            best = eligible[scores >= max_score - 1e-12]
            chosen_idx = int(rng.choice(best))
        elif selector_name == "atlas_kl":
            scores = np.array([atlas_pairwise_kl(posterior, pool_preds[:, i, :]) for i in eligible])
            max_score = np.max(scores)
            best = eligible[scores >= max_score - 1e-12]
            chosen_idx = int(rng.choice(best))
        elif selector_name == "hybrid_coverage_eig":
            # Guard against narrow acquisition collapse (Chari & Pattanaik 2026):
            # periodically ensure least-visited round classes retain coverage, else maximize EIG.
            if rng.random() < coverage_epsilon:
                min_count = min(round_class_counts.get(rc, 0) for rc in all_classes)
                under_covered = [rc for rc in all_classes if round_class_counts.get(rc, 0) == min_count]
                target_rc = str(rng.choice(under_covered))
                rc_eligible = [i for i in eligible if pool_games[i].round_class == target_rc]
                if rc_eligible:
                    scores = np.array([expected_information_gain(posterior, pool_preds[:, i, :]) for i in rc_eligible])
                    best = np.asarray(rc_eligible)[scores >= np.max(scores) - 1e-12]
                    chosen_idx = int(rng.choice(best))
                else:
                    chosen_idx = int(rng.choice(eligible))
            else:
                scores = np.array([expected_information_gain(posterior, pool_preds[:, i, :]) for i in eligible])
                best = eligible[scores >= np.max(scores) - 1e-12]
                chosen_idx = int(rng.choice(best))
        else:
            raise ValueError(f"Unknown selector_name: {selector_name!r}")

        used_mask[chosen_idx] = True
        game = pool_games[chosen_idx]
        action = target_policy.sample(game, rng)

        selected_indices.append(chosen_idx)
        selected_actions.append(action)
        selected_game_ids.append(game.game_id)
        selected_round_classes.append(game.round_class)
        round_class_counts[game.round_class] = round_class_counts.get(game.round_class, 0) + 1

        # Exact Bayesian update over executable Python policies
        log_lik = np.log(np.clip(pool_preds[:, chosen_idx, action], EPS, 1.0))
        log_post = log_post + log_lik
        log_post -= np.max(log_post)
        posterior = np.exp(log_post)
        posterior /= np.sum(posterior)

        posterior_history.append(posterior.tolist())
        map_idx = int(np.argmax(posterior))
        map_history.append(policy_names[map_idx])
        true_p = float(posterior[target_idx]) if target_idx is not None else 0.0
        true_post_history.append(true_p)
        heldout_loss_history.append(
            heldout_predictive_log_loss(posterior, heldout_preds, target_heldout_probs)
        )

        if target_idx is not None and rounds_to_recovery is None and true_p >= recovery_threshold:
            rounds_to_recovery = step + 1

    # Posterior Predictive Check (MDA v5): compare observed NLL under MAP model vs expected
    # NLL and variance if actions truly came from the MAP model.
    final_map_idx = int(np.argmax(posterior))
    obs_nlls = []
    exp_nlls = []
    var_nlls = []
    for g_idx, act in zip(selected_indices, selected_actions, strict=True):
        p_vec = np.clip(pool_preds[final_map_idx, g_idx], EPS, 1.0)
        neg_log_p = -np.log(p_vec)
        obs_nlls.append(float(neg_log_p[act]))
        mean_nll = float(np.sum(p_vec * neg_log_p))
        var_nll = float(np.sum(p_vec * (neg_log_p - mean_nll) ** 2))
        exp_nlls.append(mean_nll)
        var_nlls.append(var_nll)

    excess_nll = float(np.mean(obs_nlls) - np.mean(exp_nlls))
    std_sum = float(np.sqrt(max(np.sum(var_nlls), 1e-9)))
    z_score = float((np.sum(obs_nlls) - np.sum(exp_nlls)) / std_sum)
    ppc_flagged = bool(z_score >= ppc_z_threshold and excess_nll > 0.12)

    return DesignRunResult(
        selector_name=selector_name,
        target_name=target_policy.name,
        in_candidate_set=target_idx is not None,
        budget=budget,
        selected_game_ids=selected_game_ids,
        selected_round_classes=selected_round_classes,
        posterior_history=posterior_history,
        map_policy_history=map_history,
        true_posterior_history=true_post_history,
        heldout_log_loss_history=heldout_loss_history,
        rounds_to_recovery=rounds_to_recovery,
        final_map_policy=policy_names[final_map_idx],
        final_map_prob=float(posterior[final_map_idx]),
        ppc_excess_nll=excess_nll,
        ppc_flagged_misspecified=ppc_flagged,
        design_class_coverage=round_class_counts,
    )


def run_distribution_active_session(
    selector_name: str,
    candidate_policies: Sequence[Policy],
    pool_games: Sequence[GameSpec],
    heldout_games: Sequence[GameSpec],
    observed_pool_probs: np.ndarray,
    observed_heldout_probs: np.ndarray,
    agent_name: str,
    budget: int,
    rng: np.random.Generator,
    effective_trials_per_round: float = 1.0,
) -> dict:
    """Run active policy selection directly on a real LLM's exact next-token probability vectors.

    Uses soft likelihood updates `sum_a p_obs(a|G) * log p_model(a|G)` scaled by
    `effective_trials_per_round`, plus exact held-out cross-entropy evaluation against the
    LLM's true probability vectors on held-out board families.
    """
    n_p = len(candidate_policies)
    n_g = len(pool_games)
    pool_preds = precompute_predictions(candidate_policies, pool_games)
    heldout_preds = precompute_predictions(candidate_policies, heldout_games)
    policy_names = [p.name for p in candidate_policies]

    log_post = np.full(n_p, -np.log(n_p), dtype=np.float64)
    posterior = np.full(n_p, 1.0 / n_p, dtype=np.float64)
    used = np.zeros(n_g, dtype=bool)

    selected_game_ids: list[str] = []
    heldout_ce_history: list[float] = [
        heldout_predictive_log_loss(posterior, heldout_preds, observed_heldout_probs)
    ]
    map_prob_history: list[float] = [float(np.max(posterior))]
    map_name_history: list[str] = [policy_names[int(np.argmax(posterior))]]
    obs_kl_residuals: list[float] = []

    for _ in range(budget):
        eligible = np.where(~used)[0]
        if len(eligible) == 0:
            break
        if selector_name == "random":
            chosen = int(rng.choice(eligible))
        elif selector_name == "eig":
            scores = np.array([expected_information_gain(posterior, pool_preds[:, i, :]) for i in eligible])
            best = eligible[scores >= np.max(scores) - 1e-12]
            chosen = int(rng.choice(best))
        elif selector_name == "atlas_kl":
            scores = np.array([atlas_pairwise_kl(posterior, pool_preds[:, i, :]) for i in eligible])
            best = eligible[scores >= np.max(scores) - 1e-12]
            chosen = int(rng.choice(best))
        else:
            raise ValueError(f"Unknown selector_name: {selector_name!r}")

        used[chosen] = True
        selected_game_ids.append(pool_games[chosen].game_id)
        obs_p = np.clip(observed_pool_probs[chosen], EPS, 1.0)
        obs_p = obs_p / np.sum(obs_p)

        # Expected log-likelihood under the model's actual output distribution
        soft_ll = np.sum(obs_p[None, :] * np.log(np.clip(pool_preds[:, chosen, :], EPS, 1.0)), axis=1)
        log_post = log_post + effective_trials_per_round * soft_ll
        log_post -= np.max(log_post)
        posterior = np.exp(log_post)
        posterior /= np.sum(posterior)

        map_idx = int(np.argmax(posterior))
        obs_kl_residuals.append(kl_divergence(obs_p, pool_preds[map_idx, chosen]))
        heldout_ce_history.append(
            heldout_predictive_log_loss(posterior, heldout_preds, observed_heldout_probs)
        )
        map_prob_history.append(float(posterior[map_idx]))
        map_name_history.append(policy_names[map_idx])

    final_map = int(np.argmax(posterior))
    # Compute exact held-out cross-entropy of each individual candidate policy for reference
    per_policy_heldout_ce = {
        policy_names[i]: float(
            np.mean(-np.sum(observed_heldout_probs * np.log(np.clip(heldout_preds[i], EPS, 1.0)), axis=1))
        )
        for i in range(n_p)
    }
    oracle_entropy = float(np.mean([entropy(p) for p in observed_heldout_probs]))

    return {
        "agent_name": agent_name,
        "selector_name": selector_name,
        "budget": len(selected_game_ids),
        "selected_game_ids": selected_game_ids,
        "final_posterior": {policy_names[i]: float(posterior[i]) for i in range(n_p)},
        "final_map_policy": policy_names[final_map],
        "final_map_prob": float(posterior[final_map]),
        "heldout_ce_history": heldout_ce_history,
        "map_prob_history": map_prob_history,
        "map_name_history": map_name_history,
        "mean_selected_kl_residual": float(np.mean(obs_kl_residuals)) if obs_kl_residuals else 0.0,
        "per_policy_heldout_ce": per_policy_heldout_ce,
        "agent_heldout_entropy": oracle_entropy,
    }
