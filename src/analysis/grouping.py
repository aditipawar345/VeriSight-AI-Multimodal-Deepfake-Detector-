"""
Single canonical union grouping implementation for deepfake detector evaluation.

Links two clips if they share:
- Any FakeAVCeleb token matching `id\d{5}` (source or target identity)
- A CelebV-HQ source ID
- A TalkingHeadBench source video ID
Uses Union-Find (Disjoint Set Union).
"""

import re
import numpy as np
from typing import Sequence, Union


def union_groups(clip_ids: Sequence[str], corpus: Sequence[str]) -> np.ndarray:
    """
    Computes cluster labels using Union-Find grouping across clip IDs and corpora.

    Parameters
    ----------
    clip_ids : Sequence[str]
        Identifiers or filenames of the clips.
    corpus : Sequence[str]
        Corpus name for each clip (e.g. 'FakeAVCeleb', 'CelebV-HQ', 'TalkingHeadBench').

    Returns
    -------
    np.ndarray
        Array of integer group IDs [0..K-1], one per clip.
    """
    n = len(clip_ids)
    if n != len(corpus):
        raise ValueError(f"clip_ids (len {n}) and corpus (len {len(corpus)}) must have equal length.")

    def get_tokens(cid: str, corp: str) -> set:
        tokens = set()
        # 1. FakeAVCeleb tokens matching id followed by five digits
        fav_ids = re.findall(r"id\d{5}", cid)
        for fid in fav_ids:
            tokens.add("fav_" + fid)

        # 2. CelebV-HQ source ID
        if corp == "CelebV-HQ":
            tokens.add("celebvhq_" + cid.replace("ModernReal_CelebVHQ_", "").split("_")[0])

        # 3. TalkingHeadBench source video ID
        elif corp == "TalkingHeadBench":
            tokens.add("thb_" + (cid.split("--")[1].split("_")[0] if "--" in cid else cid))

        return tokens

    parent = list(range(n))

    def find(i: int) -> int:
        if parent[i] == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    tok_map = {}
    for i in range(n):
        toks = get_tokens(str(clip_ids[i]), str(corpus[i]))
        for t in toks:
            if t in tok_map:
                union(i, tok_map[t])
            else:
                tok_map[t] = i

    comp_map = {}
    groups = []
    for i in range(n):
        r = find(i)
        if r not in comp_map:
            comp_map[r] = len(comp_map)
        groups.append(comp_map[r])

    return np.array(groups, dtype=int)
