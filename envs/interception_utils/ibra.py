import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass
class IBRAConfig:
    """Hyperparameters for IBRA."""
    cos_sim_deg: float = 15.0          # intent similarity threshold (deg)
    eps: float = 1e-6


class IBRA:
    """Intent-Broadcasted Role Assignment (decentralized, bearing-only friendly).

    This class does NOT assume you have target IDs.
    Everything can be computed from:
      - self candidate bearings (Top-K bearings in FOV)
      - self & neighbor intent directions (a chosen bearing direction)
      - optional priority score (scalar)

    Typical usage in your env:
      intent_dir, intent_valid = ibra.extract_intent(target_obs_container)
      nb_dir, nb_valid, nb_prio = ibra.gather_neighbors(intent_dir, intent_valid, top_k_friend_idx, priority)
      conflict_per_slot = ibra.conflict_counts(target_dirs, target_valid, nb_dir, nb_valid)
      loser = ibra.local_auction_loser(intent_dir, intent_valid, nb_dir, nb_valid, priority, nb_prio)
    """

    def __init__(self, cfg: Optional[IBRAConfig] = None):
        self.cfg = cfg or IBRAConfig()
        self.cos_thr = math.cos(math.radians(self.cfg.cos_sim_deg))

    @staticmethod
    def _safe_unit(v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Safely normalize a vector into a unit vector, avoiding division by zero that causes NaN/Inf"""
        n = torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(eps)
        return v / n

    def extract_intent(
        self,
        target_obs_container: torch.Tensor,
        intent_slot: int = 0,
        use_locked_flag: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract each agent's current intent from Top-K target observations.

        Args:
            target_obs_container: [N, M, K_target, 4] where [:3] is dir xyz.
                                  Last dim may be (locked or valid) depending on your design.
            intent_slot: which slot is treated as the "current intent" (default: 0)
            use_locked_flag: if True, treat last dim > 0 as valid; else use vector norm > 0

        Returns:
            intent_dir:   [N, M, 3] unit vectors
            intent_valid: [N, M, 1] float(0/1)
        """
        dirs = target_obs_container[:, :, intent_slot, :3]
        dirs = self._safe_unit(dirs, self.cfg.eps)

        if use_locked_flag and target_obs_container.shape[-1] >= 4:
            valid = (target_obs_container[:, :, intent_slot, 3:4] > 0).to(dirs.dtype)
        else:
            valid = (torch.linalg.norm(target_obs_container[:, :, intent_slot, :3], dim=-1, keepdim=True) > 0).to(dirs.dtype)

        return dirs, valid

    def gather_neighbors(
        self,
        intent_dir: torch.Tensor,
        intent_valid: torch.Tensor,
        top_k_friend_idx: torch.Tensor,
        priority: Optional[torch.Tensor] = None,
        neighbor_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """For each 'receiver friendly aircraft m', according to the neighbor indices specified by top_k_friend_idx,
        'batch retrieve' the intents (direction/validity) and optional priorities of these neighbors from all friendly aircraft, forming a neighbor message tensor."""
        N, M, _ = intent_dir.shape
        Kf = top_k_friend_idx.shape[-1]

        dir_all = intent_dir.unsqueeze(1).expand(N, M, M, 3)
        val_all = intent_valid.unsqueeze(1).expand(N, M, M, 1)

        g_dir = top_k_friend_idx.unsqueeze(-1).expand(N, M, Kf, 3)
        g_val = top_k_friend_idx.unsqueeze(-1).expand(N, M, Kf, 1)

        nb_dir = dir_all.gather(dim=2, index=g_dir)
        nb_valid = val_all.gather(dim=2, index=g_val)

        nb_prio = None
        if priority is not None:
            pr_all = priority.unsqueeze(1).expand(N, M, M, 1)
            g_pr = top_k_friend_idx.unsqueeze(-1).expand(N, M, Kf, 1)
            nb_prio = pr_all.gather(dim=2, index=g_pr)

        if neighbor_mask is not None:
            if neighbor_mask.ndim == 3:
                neighbor_mask = neighbor_mask.unsqueeze(-1)  # [N,M,Kf,1]
            m = neighbor_mask.to(nb_dir.dtype)
            nb_dir = nb_dir * m
            nb_valid = nb_valid * m
            if nb_prio is not None:
                nb_prio = nb_prio * m

        return nb_dir, nb_valid, nb_prio

    def conflict_counts(
        self,
        candidate_dirs: torch.Tensor,
        candidate_valid: Optional[torch.Tensor],
        nb_intent_dir: torch.Tensor,
        nb_intent_valid: torch.Tensor,
    ) -> torch.Tensor:
        """For each of my candidate bearings, count how many neighbors want "the same" direction.

        Args:
            candidate_dirs: [N, M, K_target, 3]
            candidate_valid: [N, M, K_target, 1] or None. If None, inferred by norm.
            nb_intent_dir: [N, M, K_friends, 3]
            nb_intent_valid: [N, M, K_friends, 1]

        Returns:
            conflict: [N, M, K_target, 1] float count
        """
        cand = self._safe_unit(candidate_dirs, self.cfg.eps)

        if candidate_valid is None:
            candidate_valid = (torch.linalg.norm(candidate_dirs, dim=-1, keepdim=True) > 0).to(candidate_dirs.dtype)

        # cosine similarity: [N,M,Kt,Kf]
        sim = (cand.unsqueeze(-2) * nb_intent_dir.unsqueeze(-3)).sum(dim=-1)  # [N,M,Kt,Kf]

        same = (sim > self.cos_thr).to(candidate_dirs.dtype) * nb_intent_valid.squeeze(-1).unsqueeze(2)
        # [N,M,Kt]
        cnt = same.sum(dim=-1) * candidate_valid.squeeze(-1)
        return cnt.unsqueeze(-1)

    def local_auction_loser_by_id(
        self,
        self_intent_id: torch.Tensor,     # [N,M] or [N,M,1]
        self_intent_valid: torch.Tensor,  # [N,M,1]
        nb_intent_id: torch.Tensor,       # [N,M,Kf]
        nb_intent_valid: torch.Tensor,    # [N,M,Kf,1] or [N,M,Kf]
        self_priority: torch.Tensor,      # [N,M,1]
        nb_priority: torch.Tensor,        # [N,M,Kf,1]
    ) -> torch.Tensor:

        # ---- normalize shapes ----
        if self_intent_id.ndim == 2:
            self_intent_id = self_intent_id.unsqueeze(-1)          # [N,M,1]

        if nb_intent_valid.ndim == 4:
            nb_valid = nb_intent_valid.squeeze(-1)                 # [N,M,Kf]
        else:
            nb_valid = nb_intent_valid                             # [N,M,Kf]

        self_ok = (self_intent_valid.squeeze(-1) > 0).unsqueeze(-1) # [N,M,1]
        same = (nb_intent_id == self_intent_id) & (nb_valid > 0) & self_ok  # [N,M,Kf]
        higher = (nb_priority.squeeze(-1) > self_priority.squeeze(-1).unsqueeze(-1))  # [N,M,Kf]
        lose = (same & higher).any(dim=-1, keepdim=True).to(self_priority.dtype)      # [N,M,1]

        return lose * self_intent_valid
