"""Cached analytical operators and Fourier value networks."""

from collections import OrderedDict, defaultdict
import math
from dataclasses import fields

import torch
from torch import nn

from permutation_puzzles.operator_features import (
    FourierNet,
    SpectralRelNet,
    Tables,
    INF_DIST,
    unique_move_sets,
    perm_sign,
    _powers,
)

TABLE_CHUNK = 64
CACHE_BYTES = 512 * 2**20
TENSOR_FIELDS = tuple(f.name for f in fields(Tables) if f.name not in ("n", "ks"))


def stable_powers(operator, ks):
    """Fixed CUDA GEMM batch shape makes cache reconstruction bitwise stable.

    cuBLAS may select different reductions for single and batched matrices. A
    cache miss must not change features merely because other sets are cached.
    Clone cropped outputs so the cache accounts for their actual backing storage.
    """
    if operator.device.type != "cuda":
        return _powers(operator, ks)
    parts = []
    for start in range(0, len(operator), TABLE_CHUNK):
        chunk = operator[start : start + TABLE_CHUNK]
        size = len(chunk)
        if size < TABLE_CHUNK:
            chunk = torch.cat(
                (chunk, chunk.new_zeros(TABLE_CHUNK - size, *chunk.shape[1:]))
            )
        powers = _powers(chunk, ks)
        parts.append(powers[:size].clone() if size < TABLE_CHUNK else powers)
    return parts[0] if len(parts) == 1 else torch.cat(parts)


@torch.no_grad()
def exact_tuple_distances(operator):
    """All-pairs BFS, D[target,source], including unreachable tuple components.

    Binary adjacency/frontier products count paths of the next length. Inputs are
    0/1, sums are bounded by the tuple count, and no signed cancellation occurs.
    """
    u, n, _ = operator.shape
    adjacency = (operator > 0).float()
    reached = (
        torch.eye(n, dtype=torch.bool, device=operator.device)[None]
        .expand(u, -1, -1)
        .clone()
    )
    distance = torch.full(
        (u, n, n), INF_DIST, dtype=torch.int16, device=operator.device
    )
    distance.masked_fill_(reached, 0)
    frontier = reached.float()
    for depth in range(1, n):
        new = ((adjacency @ frontier) > 0) & ~reached
        if not new.any().item():
            break
        distance.masked_fill_(new, depth)
        reached |= new
        frontier = new.float()
    return distance


class ProductionBank(nn.Module):
    def __init__(self, ks, order, sign, distances):
        super().__init__()
        assert ks[0] == 1
        self.ks, self.order, self.sign, self.distances = (
            tuple(ks),
            order,
            sign,
            distances,
        )

    def operators(self, permutations, mask, sign, count):
        """Integer edge multiplicities avoid nondeterministic floating scatter sums."""
        u, m, n = permutations.shape
        rows = torch.arange(n, device=permutations.device)[None, None, :]
        flat = (rows * n + permutations).reshape(u, m * n)
        result = []
        for signed in (False, True) if self.sign else (False,):
            weight = mask.to(torch.int32) * (sign.to(torch.int32) if signed else 1)
            totals = torch.zeros(
                u, n * n, dtype=torch.int32, device=permutations.device
            )
            totals.scatter_add_(
                1, flat, weight[:, :, None].expand(u, m, n).reshape(u, m * n)
            )
            result.append(
                totals.to(torch.get_default_dtype()).view(u, n, n)
                / count[:, None, None]
            )
        return result

    @torch.no_grad()
    def forward(self, perms, mask):
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.autocast(device_type=perms.device.type, enabled=False):
                if not mask.any(-1).all().item():
                    raise ValueError("Every move set must contain a real action")
                u, m, n = perms.shape
                dtype = torch.get_default_dtype()
                count = mask.sum(-1).to(dtype)
                signs = perm_sign(perms)
                operators1 = self.operators(perms, mask, signs, count)
                k1 = stable_powers(operators1[0], self.ks)
                k1s = stable_powers(operators1[1], self.ks) if self.sign else None
                k2 = k2s = None
                if self.order == 2:
                    tuples = (perms[:, :, :, None] * n + perms[:, :, None, :]).reshape(
                        u, m, n * n
                    )
                    operators2 = self.operators(tuples, mask, signs, count)
                    k2 = stable_powers(operators2[0], self.ks)
                    k2s = stable_powers(operators2[1], self.ks) if self.sign else None
                returns = torch.diagonal(k1, dim1=-2, dim2=-1)
                glob = torch.cat(
                    (
                        torch.full(
                            (u, 1), math.log(n), dtype=dtype, device=perms.device
                        ),
                        count.log()[:, None],
                        ((mask & (signs > 0)).sum(-1).to(dtype) / count)[:, None],
                        torch.log1p(n * returns).mean(-1),
                    ),
                    -1,
                )
                tables = Tables(n, self.ks, k1, k1s, k2, k2s, None, None, glob)
                if self.distances:
                    tables.d1 = exact_tuple_distances(tables.k1[:, 0])
                    if tables.k2 is not None:
                        tables.d2 = exact_tuple_distances(tables.k2[:, 0])
                return tables
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32


class TableCache:
    """LRU of entire table blocks; views never retain unaccounted evicted blocks."""

    def __init__(self, max_bytes=CACHE_BYTES):
        self.max_bytes = max_bytes
        self.clear()

    def clear(self):
        self.blocks = OrderedDict()
        self.index = {}
        self.bytes = self.sequence = self.hits = self.misses = 0

    def _insert(self, keys, tables):
        size = sum(
            getattr(tables, f).numel() * getattr(tables, f).element_size()
            for f in TENSOR_FIELDS
            if getattr(tables, f) is not None
        )
        if size > self.max_bytes:
            return
        while self.blocks and self.bytes + size > self.max_bytes:
            _, (old_keys, _, old_size) = self.blocks.popitem(last=False)
            for key in old_keys:
                del self.index[key]
            self.bytes -= old_size
        block = self.sequence
        self.sequence += 1
        self.blocks[block] = (keys, tables, size)
        self.bytes += size
        for i, key in enumerate(keys):
            assert key not in self.index
            self.index[key] = (block, i)

    @torch.no_grad()
    def fetch(self, keys, perms, mask, bank):
        # Resolve existing references before inserting (which may evict them).
        groups, missing = defaultdict(list), []
        for i, key in enumerate(keys):
            if key in self.index:
                block, row = self.index[key]
                groups[block].append((i, row))
            else:
                missing.append(i)
        self.hits += len(keys) - len(missing)
        self.misses += len(missing)
        if not missing and len(groups) == 1:
            block = next(iter(groups))
            stored_keys, tables, _ = self.blocks[block]
            self.blocks.move_to_end(block)
            if keys == stored_keys:
                return tables
        pieces = []
        for block, rows in groups.items():
            tables = self.blocks[block][1]
            self.blocks.move_to_end(block)
            pieces.append((rows, tables))
        fresh = None
        if missing:
            indices = torch.tensor(missing, device=perms.device)
            fresh = bank(perms[indices], mask[indices])
            if len(missing) == len(keys):
                self._insert(keys, fresh)
                return fresh
            pieces.append((list(zip(missing, range(len(missing)))), fresh))
        example = pieces[0][1]
        tensors = {}
        for field in TENSOR_FIELDS:
            template = getattr(example, field)
            if template is None:
                tensors[field] = None
                continue
            output = template.new_empty((len(keys), *template.shape[1:]))
            for positions, table in pieces:
                dst, src = zip(*positions)
                output.index_copy_(
                    0,
                    torch.tensor(dst, device=perms.device),
                    getattr(table, field).index_select(
                        0, torch.tensor(src, device=perms.device)
                    ),
                )
            tensors[field] = output
        result = Tables(example.n, example.ks, **tensors)
        if fresh is not None:
            self._insert(tuple(keys[i] for i in missing), fresh)
        return result


# Analytical and parameter-free: share online/target tables without placing this
# cache in model state or deepcopy. Its content cannot change the forward result.
CACHE = TableCache()


class CachedForward:
    def _install_bank(self):
        sp = self.spec
        ks = self.bank.ks
        self.bank = ProductionBank(ks, sp.order, sp.sign, sp.distances)
        self.bank_signature = (tuple(ks), sp.order, sp.sign, sp.distances)

    def forward(self, states, perms, mask):
        pu, mu, inverse = unique_move_sets(perms, mask)
        u = pu.shape[0]
        order = torch.argsort(inverse, stable=True)
        sorted_inverse = inverse[order]
        bounds = (
            torch.searchsorted(
                sorted_inverse,
                torch.arange(0, u + TABLE_CHUNK, TABLE_CHUNK, device=states.device),
            )
            .cpu()
            .tolist()
        )
        cpu_perms, cpu_mask = pu.cpu().numpy(), mu.cpu().numpy()
        prefix = (
            self.bank_signature,
            states.shape[1],
            str(states.device),
            torch.get_default_dtype(),
        )
        keys = tuple((prefix, cpu_perms[i, cpu_mask[i]].tobytes()) for i in range(u))
        pieces, pairs, globals_ = [], [], []
        for c, start in enumerate(range(0, u, TABLE_CHUNK)):
            rows = order[bounds[c] : bounds[c + 1]]
            tables = CACHE.fetch(
                keys[start : start + TABLE_CHUNK],
                pu[start : start + TABLE_CHUNK],
                mu[start : start + TABLE_CHUNK],
                self.bank,
            )
            piece, pair, glob = self.features(
                states[rows], tables, inverse[rows] - start
            )
            pieces.append(piece)
            if pair is not None:
                pairs.append(pair)
            globals_.append(glob)
        restore = torch.argsort(order)
        piece = torch.cat(pieces)[restore]
        pair = torch.cat(pairs)[restore] if pairs else None
        glob = torch.cat(globals_)[restore]
        # Gather constants in bounded chunks, then retain the full learned batch.
        return self.read_features(states, piece, pair, glob)


class CachedFourierNet(CachedForward, FourierNet):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._install_bank()

    def read_features(self, states, piece, pair, glob):
        n = states.shape[1]
        off = ~torch.eye(n, dtype=torch.bool, device=states.device)
        if self.readout == "linear":
            value = self.w1(piece).mean(1).squeeze(-1) + self.c(glob).squeeze(-1)
            if pair is not None:
                value = value + (self.w2(pair).squeeze(-1) * off).sum((1, 2)) / (
                    n * (n - 1)
                )
            return value
        tokens = self.phi1(piece)
        if pair is not None:
            encoded = self.phi2(pair)
            mean = (encoded * off[None, :, :, None]).sum(2) / (n - 1)
            maximum = encoded.masked_fill(~off[None, :, :, None], -torch.inf).amax(2)
            tokens = torch.cat((tokens, mean, maximum), -1)
        tokens = self.ln(self.tok(tokens))
        return self.out(torch.cat((tokens.mean(1), tokens.amax(1), glob), -1)).squeeze(
            -1
        )


class CachedSpectralRelNet(CachedForward, SpectralRelNet):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._install_bank()

    def read_features(self, states, piece, pair, glob):
        n = states.shape[1]
        ar = torch.arange(n, device=states.device)
        eye = torch.eye(n, dtype=torch.bool, device=states.device)
        code = (
            4 * eye[None].long()
            + 2 * (states[:, :, None] == ar[None, None, :]).long()
            + (states[:, None, :] == ar[None, :, None]).long()
        )
        relations = self.pair_emb(code)
        if self.phi2 is not None:
            relations = relations + self.phi2(pair) * (~eye)[None, :, :, None]
        tokens = self.phi1(piece)
        for layer in self.layers:
            tokens = layer(tokens, relations)
        tokens = self.ln(tokens)
        return self.out(torch.cat((tokens.mean(1), tokens.amax(1), glob), -1)).squeeze(
            -1
        )
