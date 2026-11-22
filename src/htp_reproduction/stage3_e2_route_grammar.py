"""Qwen E2 route decoding with exact finite directed target-graph support."""
from collections import defaultdict, deque

import numpy as np

from .stage3_e2_pilot10_content import decode_factors
from .stage3_e2_pilot10_route_corpus import CLOSE, OPEN, factor_tokens, road_token


class RouteAlphabet:
    """Precompute the emitted token blocks and target's static reverse adjacency."""

    def __init__(self, tokenizer, representation, factors, graph):
        if representation not in {'raw', 'factors'} or len(factors) != len(graph) or not graph:
            raise ValueError('Known E2 representation and matching nonempty target topology required')
        self.representation = representation
        self.factors = factors
        self.graph = graph
        self.open = tokenizer.convert_tokens_to_ids(OPEN)
        self.close = tokenizer.convert_tokens_to_ids(CLOSE)
        self.eos = tokenizer.eos_token_id
        self.blocks = [tuple(tokenizer.convert_tokens_to_ids(factor_tokens(factor) if representation == 'factors'
                                                            else [road_token(road)]))
                       for road, factor in enumerate(factors)]
        self.width = len(self.blocks[0])
        if len({self.open, self.close, self.eos}) != 3 or any(
                value is None or value in (self.open, self.close, self.eos)
                for block in self.blocks for value in block):
            raise ValueError('E2 typed road blocks and controls are distinct atomic tokens')
        self.block_to_roads = defaultdict(list)
        self.factor_to_roads = defaultdict(list)
        self.reverse = [set() for _ in graph]
        for i, (block, factor) in enumerate(zip(self.blocks, factors, strict=True)):
            self.block_to_roads[block].append(i)
            self.factor_to_roads[factor].append(i)
        for i, successors in enumerate(graph):
            for j in successors:
                self.reverse[j].add(i)
        self.block_options = {}
        for block in self.block_to_roads:
            for slot, token in enumerate(block):
                self.block_options.setdefault(block[:slot], set()).add(token)

    def minimum_remaining_hops(self, end, horizon):
        distances = {end: 0}
        queue = deque([end])
        while queue:
            road = queue.popleft()
            d = distances[road] + 1
            if d >= horizon:
                continue
            for predecessor in self.reverse[road]:
                if predecessor not in distances:
                    distances[predecessor] = d
                    queue.append(predecessor)
        return distances

    def request(self, start, end, horizon, *, constrain=True):
        return RouteRequest(self, start, end, horizon, constrain)

    def decode(self, tokens, start, end):
        """Decode a complete emitted route; missing EOS, invalid blocks and no lifts return None."""
        if (len(tokens) < 4 or list(tokens[:1]) != [self.open] or list(tokens[-2:]) != [self.close, self.eos]
                or (len(tokens) - 3) % self.width):
            return None
        atoms = tokens[1:-2]
        blocks = [tuple(atoms[i:i+self.width]) for i in range(0, len(atoms), self.width)]
        lookup = self.block_to_roads
        if any(block not in lookup for block in blocks):
            return None
        if self.representation == 'raw':
            return [lookup[block][0] for block in blocks]
        sequence = [self.factors[lookup[block][0]] for block in blocks]
        route, _ = decode_factors(sequence, self.factors, self.factor_to_roads, self.graph, start, end,
                                  np.zeros(len(self.graph)))
        return route


class RouteRequest:
    """State for one greedy continuation; only target graph and public endpoints enter."""

    def __init__(self, alphabet, start, end, horizon, constrain):
        if not 0 <= start < len(alphabet.graph) or not 0 <= end < len(alphabet.graph) or horizon < 1:
            raise ValueError('Valid static public endpoints and positive generation horizon required')
        self.alphabet = alphabet
        self.start, self.end = start, end
        self.horizon = horizon
        self.constrain = constrain
        self.distance = alphabet.minimum_remaining_hops(end, horizon) if constrain else {}
        self.history = ()
        self.atom_prefix = ()
        self.last_roads = set()
        self.next_roads = ({start} if start in self.distance else set())
        self.road_count = 0
        self.closed = False

    def _allowed(self):
        a = self.alphabet
        if not self.history:
            return [a.open]
        if self.closed:
            return [a.eos]
        slot = len(self.atom_prefix)
        if self.road_count == self.horizon:
            return [a.close] if not self.constrain or self.end in self.last_roads else [a.eos]
        if self.constrain:
            options = {a.blocks[i][slot] for i in self.next_roads}
        else:
            options = a.block_options[self.atom_prefix].copy()
        if slot == 0 and self.road_count and (not self.constrain or self.end in self.last_roads):
            options.add(a.close)
        return sorted(options) or [a.eos]

    def _consume(self, token):
        a = self.alphabet
        if not self.history:
            return
        if token in (a.close, a.eos):
            self.closed = True
            return
        slot = len(self.atom_prefix)
        self.atom_prefix += (token,)
        if self.constrain:
            self.next_roads = {i for i in self.next_roads if a.blocks[i][slot] == token}
        if slot + 1 == a.width:
            self.atom_prefix = ()
            self.road_count += 1
            if self.constrain:
                self.last_roads = self.next_roads
                remaining = self.horizon - self.road_count - 1
                self.next_roads = {j for i in self.last_roads for j in a.graph[i]
                                   if self.distance.get(j, self.horizon) <= remaining}

    def allowed(self, history):
        history = tuple(int(token) for token in history)
        if history[:len(self.history)] != self.history:
            raise ValueError('Greedy request received a divergent token prefix')
        for token in history[len(self.history):]:
            if token not in self._allowed():
                raise ValueError('Generated token violated the E2 route mask')
            self._consume(token)
            self.history += (token,)
        return self._allowed()
