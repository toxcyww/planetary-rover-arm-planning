import hashlib
import json
import time
from pathlib import Path
import numpy as np
from .feedback import EntryAppender
from .model import STOW, PI, wrap
from .motion import (connector, base_cost, lower_bound, validate_motion,
                     concatenate, check_deadline, Deadline)


EXTRA = {'pool_cap': 24, 'generation_cap': 64, 'anchor_cap': 4,
         'rounds_cap': 48, 'timeout_attempts': 2, 'refine_per_round': 2,
         'position_steps': [.5, .25, .125], 'angle_steps_deg': [15., 7.5, 3.75],
         'center_cap': 4, 'no_improvement_shrink': 2, 'potential_ratio': 1.10}


def pose_key(b):
    return tuple(float(v) for v in [b[0], b[1], wrap(b[2])])


class EnhancedAppender(EntryAppender):
    def __init__(self, graph, nav, mode, seed, config=None, refine=False):
        super().__init__(graph, nav, mode, seed, {**EXTRA, **(config or {})})
        self.refine = refine
        self.incumbent = None
        model_digest = hashlib.sha256()
        for name in ['model.py', 'motion.py']:
            model_digest.update(Path(__file__).with_name(name).read_bytes())
        model_digest.update((Path(__file__).parents[1]/'assets/reference_rover.urdf').read_bytes())
        model_digest.update(json.dumps(getattr(graph.world, 'spec', {}), sort_keys=True).encode())
        self.model_key = model_digest.hexdigest()
        self.cache = {}
        self.invalid_states = set()
        self.invalid_navigation = set()
        self.added_roles = set()
        self.generated = []
        self.centers = {}
        self.center_updates = []
        self.next_center_id = 0

    def set_incumbent(self, solution):
        if solution is not None:
            self.incumbent = float(solution['cost'])

    def available(self):
        limits = {'candidate_cap': len(self.events) >= self.config['proposal_cap'],
                  'online_time': self.elapsed >= self.config['online_seconds'],
                  'round_cap': len(self.rounds) >= self.config['rounds_cap']}
        if any(limits.values()) and not hasattr(self, 'first_unavailable'):
            self.first_unavailable = {'limits': limits, 'seconds': self.elapsed,
                                      'proposals': len(self.events), 'rounds': len(self.rounds)}
        return not any(limits.values())

    def connection_key(self, b, anchor, variant):
        return self.model_key, pose_key(b), int(anchor), int(variant)

    def _cache_entry(self, key):
        item = self.cache.get(key)
        if item and item['status'] == 'valid' and item.get('graph_edge'):
            u, v, k = item['graph_edge']
            if self.graph.edges[u, v][k]['status'] == -1:
                item['status'] = 'invalid_fine'
        return item

    def pair_skip(self, b, anchor):
        pose = pose_key(b)
        if pose in self.invalid_states:
            return 'known_invalid_state'
        if pose in self.invalid_navigation:
            return 'known_navigation_failure'
        records = [self._cache_entry(self.connection_key(b, anchor, k)) for k in range(4)]
        if any(r and r['status'] == 'valid' and (r.get('graph_edge') or
               r.get('self_node') in self.graph.starts) for r in records):
            return 'already_connected_same_pose_anchor'
        if all(r and (r['status'].startswith('invalid') or
                      (r['status'] == 'unknown_timeout' and
                       r['attempts'] >= self.config['timeout_attempts'])) for r in records):
            return 'pair_exhausted_or_retry_limit'
        return None

    def suffix_info(self, anchor):
        g = self.graph
        if self.mode == 'no_connectivity':
            cost = min(lower_bound(g.q[anchor], g.q[t], g.world.robot.ranges)
                       for t in g.targets)
            return float(cost), None, 'geometric_goal_heuristic', g.revision
        _, reached, costs, _ = g.connectivity()
        if anchor not in reached:
            return None, None, 'suffix_invalidated', g.revision
        return float(costs[anchor]), g.suffix(anchor), 'verified_suffix_cost', g.revision

    def score(self, b, anchor, source, center_id=None):
        g = self.graph
        b = np.array(pose_key(b))
        node = self.nav.index(b[:2])
        guide = self.nav.costs.get(node)
        if guide is None:
            return None
        offset = np.linalg.norm(b[:2]-self.nav.xy(node))
        nav_score = float(guide + offset + .1*abs(wrap(b[2]-g.world.q0[2]))/PI)
        suffix, edges, kind, revision = self.suffix_info(anchor)
        if suffix is None:
            return None
        q = np.r_[b, STOW]
        variants = sorted([(base_cost(connector(q, g.q[anchor], bool(k//2), bool(k%2)),
                                      g.world.robot.ranges), k) for k in range(4)])
        score = nav_score + variants[0][0] + suffix
        return {'pose': b.tolist(), 'anchor_id': int(anchor), 'source': source,
                'center_id': center_id, 'estimate': float(score),
                'estimate_parts': {'navigation_proxy': nav_score,
                                   'connector_without_terrain': variants[0][0],
                                   'suffix_score': suffix, 'suffix_kind': kind},
                'variant_order': [k for _, k in variants], 'verified_suffix': edges,
                'graph_revision': revision, 'incumbent_cost': self.incumbent}

    def _refinement_poses(self):
        for cid, c in list(self.centers.items()):
            edges = ([c['local_edge']] if c['local_edge'] else [])
            if self.mode == 'feedback':
                edges += c['verified_suffix'] or []
            if c['node_id'] not in self.graph.starts or any(
                    self.graph.edges[u, v][k]['status'] != 1 for u, v, k in edges):
                self.center_updates.append({'center_id': cid, 'status': 'center_connection_invalidated',
                                            'graph_revision': self.graph.revision})
                del self.centers[cid]
        centers = sorted(self.centers.values(), key=lambda c: (c['score'], c['id']))
        for c in centers[:min(2, self.config['center_cap'])]:
            scale = c['scale']
            if scale >= len(self.config['position_steps']):
                continue
            step = self.config['position_steps'][scale]
            angle = np.deg2rad(self.config['angle_steps_deg'][scale])
            for axis, delta in [(0, step), (1, step), (2, angle)]:
                for sign in [-1, 1]:
                    b = np.array(c['pose']); b[axis] += sign*delta; b[2] = wrap(b[2])
                    yield b, c['anchor'], c['id']

    def make_pool(self, deadline):
        started = time.monotonic()
        order = self.anchor_order()[:self.config['anchor_cap']]
        candidates = []
        if self.refine:
            candidates.extend((b, a, 'refinement', cid) for b, a, cid in self._refinement_poses())
        for _ in range(6):
            for anchor in order:
                candidates.append((self.local_pose(anchor), anchor, self.mode, None))
        pool, seen = [], set()
        if order:
            b = self.wide[self.wide_cursor % len(self.wide)].copy()
            self.wide_cursor += 1
            candidates.insert(0, (b, order[0], 'exploration', None))
        for b, anchor, source, cid in candidates[:self.config['generation_cap']]:
            check_deadline(deadline)
            key = pose_key(b), int(anchor)
            reason = 'duplicate_in_pool' if key in seen else self.pair_skip(b, anchor)
            seen.add(key)
            log = {'round_id': len(self.rounds)-1, 'pose': list(key[0]),
                   'anchor_id': int(anchor), 'source': source, 'center_id': cid,
                   'status': reason or 'scored', 'dedup_key': [list(key[0]), int(anchor)]}
            self.generated.append(log)
            if reason:
                continue
            candidate = self.score(b, anchor, source, cid)
            if candidate is None:
                log['status'] = 'no_guide_or_current_suffix'
                continue
            log['estimate'] = candidate['estimate']
            candidate['generation_id'] = len(self.generated)-1
            pool.append(candidate)
            if len(pool) >= self.config['pool_cap']:
                break
        self.rounds[-1]['generation_scoring_seconds'] = time.monotonic()-started
        return sorted(pool, key=lambda c: (c['estimate'], c['generation_id']))

    def propose_round(self, deadline, reason):
        if not self.available():
            return 0
        begin = time.monotonic()
        stop = min(deadline, begin+self.config['online_seconds']-self.elapsed)
        g = self.graph
        record = {'round_id': len(self.rounds), 'reason': reason, 'time': begin-g.t0,
                  'edge_evaluations': g.evaluations, 'proposal_start': len(self.events)}
        self.rounds.append(record)
        accepted = 0
        try:
            pool = self.make_pool(stop)
            refinements = 0
            for _ in range(self.config['round_cap']):
                check_deadline(stop)
                if len(self.events) >= self.config['proposal_cap'] or not pool:
                    break
                explore = (len(self.events)+1) % 4 == 0
                choices = [c for c in pool if (c['source'] == 'exploration') == explore
                           and (c['source'] != 'refinement' or refinements < self.config['refine_per_round'])]
                if not choices:
                    break  # Reserve this slot for exploration even if the stream is empty.
                candidate = choices[0]; pool.remove(candidate)
                refinements += candidate['source'] == 'refinement'
                item = {**candidate, 'proposal_id': len(self.events), 'round_id': record['round_id'],
                        'generated_time': time.monotonic()-g.t0, 'status': 'proposed',
                        'anchor_source': g.node_sources[candidate['anchor_id']],
                        'anchor_is_goal': candidate['anchor_id'] in g.targets,
                        'anchor_in_R_G': True if self.mode == 'feedback' else None,
                        'root_only': candidate['anchor_id'] in g.targets if self.mode == 'feedback' else False,
                        'connectivity_labels_used': self.mode == 'feedback',
                        'validation_stages': {}, 'model_key': self.model_key}
                self.events.append(item)
                t = time.monotonic(); before = dict(g.world.counts)
                try:
                    self.validate_candidate(item, min(stop, t+self.config['proposal_seconds']))
                except Deadline:
                    item['status'] = 'unknown_timeout'
                finally:
                    item['seconds'] = time.monotonic()-t
                    item['completed_time'] = time.monotonic()-g.t0
                    item['counts_delta'] = {k: g.world.counts[k]-v for k, v in before.items()}
                accepted += item['status'] == 'accepted'
                self._finish_refinement_attempt(item)
            record['status'] = 'completed'
        except Deadline:
            record['status'] = 'unknown_timeout'
        finally:
            record.update(seconds=time.monotonic()-begin, accepted=accepted,
                          proposal_end=len(self.events))
            self.elapsed += record['seconds']
            self.next_trigger = g.evaluations+self.config['interval']
        return accepted

    def existing_node(self, q):
        for i, p in enumerate(self.graph.q):
            if (np.linalg.norm(p[:2]-q[:2]) < 1e-8 and abs(wrap(p[2]-q[2])) < 1e-8
                    and np.max(np.abs(p[3:]-q[3:])) < 1e-8):
                return i
        return None

    def validate_candidate(self, item, deadline):
        g = self.graph; w = g.world
        b = np.array(item['pose']); anchor = item['anchor_id']; key = pose_key(b)
        check_deadline(deadline)
        suffix_cost, suffix, suffix_kind, revision = self.suffix_info(anchor)
        item.update(verified_suffix=suffix, suffix_revision_used=revision)
        if suffix_cost is None:
            item['status'] = 'suffix_invalidated'; return
        bounds = w.terrain.bounds
        if not (bounds[0] <= b[0] <= bounds[1] and bounds[2] <= b[1] <= bounds[3]) or np.linalg.norm(b[:2]-w.target[:2]) > self.config['radius']:
            item['status'] = 'outside_domain'; return
        q = np.r_[b, STOW]; node = self.existing_node(q)
        new_role = node is None or node not in g.starts
        if new_role and len(g.initial_entry_ids)+len(self.added_roles) >= self.config['entry_cap']:
            item['status'] = 'entry_cap'; return
        t = time.monotonic(); valid = w.valid(q); check_deadline(deadline)
        item['validation_stages']['state'] = time.monotonic()-t
        if not valid:
            self.invalid_states.add(key); item['status'] = 'invalid_stow'; return
        if self.nav.index(b[:2]) not in self.nav.costs:
            item['status'] = 'guide_unreachable'; return
        found = None; t = time.monotonic(); item['local_attempts'] = []
        for k in item['variant_order']:
            cache_key = self.connection_key(b, anchor, k)
            cached = self._cache_entry(cache_key)
            attempt = {'variant': k, 'key': [self.model_key, list(key), anchor, k],
                       'cached': cached is not None, 'retry': cached['attempts'] if cached else 0}
            item['local_attempts'].append(attempt)
            if cached and (cached['status'].startswith('invalid') or
                           cached['status'] == 'unknown_timeout' and cached['attempts'] >= self.config['timeout_attempts']):
                attempt['status'] = cached['status']; continue
            motion = connector(q, g.q[anchor], bool(k//2), bool(k%2))
            if cached and cached['status'] == 'valid':
                ok, cost = True, cached['cost']
            else:
                tries = (cached['attempts'] if cached else 0)+1
                try:
                    ok, cost = validate_motion(w, motion, deadline); check_deadline(deadline)
                except Deadline:
                    self.cache[cache_key] = {'status': 'unknown_timeout', 'attempts': tries}
                    attempt['status'] = 'unknown_timeout'; raise
                self.cache[cache_key] = {'status': 'valid' if ok else 'invalid',
                                         'attempts': tries, 'cost': float(cost) if ok else None}
            attempt.update(status='valid' if ok else 'invalid')
            if ok:
                found = k, motion, cost, cache_key; break
        item['validation_stages']['local'] = time.monotonic()-t
        if found is None:
            item['status'] = 'local_connection_invalid_or_retry_limit'; return
        t = time.monotonic(); route = self.nav.plan(b, deadline); check_deadline(deadline)
        item['validation_stages']['navigation'] = time.monotonic()-t
        if route is None:
            self.invalid_navigation.add(key); item['status'] = 'navigation_invalid'; return
        if node in g.starts and g.start_costs[node] < route[1]:
            route = g.prefixes[node], g.start_costs[node]
        k, motion, edge_cost, cache_key = found
        actual_score = float(route[1]+edge_cost+suffix_cost)
        item.update(actual_segment_score=actual_score, estimate_error=actual_score-item['estimate'],
                    actual_score_kind=suffix_kind, local_variant=k, local_cost=edge_cost, prefix_cost=route[1])
        center_score = None
        potential = self.incumbent is None or actual_score <= self.incumbent*self.config['potential_ratio']
        if self.refine and potential:
            old = self.centers.get(item.get('center_id'))
            if old is None or actual_score < old['score']-1e-8:
                parts = [route[0], motion]
                if self.mode == 'feedback':
                    # A cached suffix can become invalid after a graph update.
                    suffix_cost, suffix, _, revision = self.suffix_info(anchor)
                    if suffix_cost is None:
                        item['status'] = 'suffix_invalidated'; return
                    item.update(verified_suffix=suffix, suffix_revision_used=revision)
                    parts.extend(g.edges[u, v][j]['motion'] for u, v, j in suffix)
                t = time.monotonic()
                fine_ok, fine_cost = validate_motion(w, concatenate(parts), deadline, final=True)
                check_deadline(deadline)
                item['validation_stages']['refinement_fine_check'] = time.monotonic()-t
                item['refinement_validation'] = 'complete_path' if self.mode == 'feedback' else 'prefix_and_local_only'
                if not fine_ok:
                    item['status'] = 'refinement_fine_invalid'; return
                center_score = float(fine_cost+(suffix_cost if self.mode == 'no_connectivity' else 0.))
                item['refinement_validated_score'] = center_score
        check_deadline(deadline)
        node, new = g.add_start(q, route[0], route[1], anchor, k, motion, edge_cost, item['source'], deadline)
        if new_role:
            self.added_roles.add(node)
        if node != anchor:
            self.cache[cache_key]['graph_edge'] = [node, anchor, k]
        else:
            self.cache[cache_key]['self_node'] = node
        item.update(status='accepted', node_id=node, new_node=new, new_entry_role=new_role,
                    accepted_time=time.monotonic()-g.t0, graph_revision_after=g.revision)
        self.accepted.append(node)
        if center_score is not None:
            self._update_center(item, center_score)

    def _update_center(self, item, score):
        cid = item.get('center_id'); old = self.centers.get(cid)
        if old is not None and score >= old['score']-1e-8:
            return
        if old is None:
            cid = self.next_center_id; self.next_center_id += 1
        center = {'id': cid, 'pose': item['pose'], 'anchor': item['anchor_id'], 'score': score,
                  'scale': old['scale'] if old else 0, 'unsuccessful': 0,
                  'graph_revision': self.graph.revision, 'score_kind': item['actual_score_kind'],
                  'node_id': item['node_id'], 'verified_suffix': item['verified_suffix'],
                  'local_edge': [item['node_id'], item['anchor_id'], item['local_variant']]
                                if item['node_id'] != item['anchor_id'] else None}
        self.centers[cid] = center
        self.center_updates.append({'proposal_id': item['proposal_id'], 'center_id': cid,
                                    'previous_score': old['score'] if old else None,
                                    'validated_score': score, 'center': dict(center)})
        item['center_updated'] = cid
        if len(self.centers) > self.config['center_cap']:
            worst = max(self.centers, key=lambda i: (self.centers[i]['score'], i))
            del self.centers[worst]

    def _finish_refinement_attempt(self, item):
        cid = item.get('center_id')
        if cid not in self.centers or 'center_updated' in item:
            return
        c = self.centers[cid]; c['unsuccessful'] += 1
        item['refinement_scale'] = c['scale']
        if c['unsuccessful'] >= self.config['no_improvement_shrink']:
            c['scale'] += 1; c['unsuccessful'] = 0
            item['refinement_shrunk_to'] = c['scale']

    def snapshot(self):
        base = super().snapshot()
        return base | {'enhanced_G': True, 'refinement_L': self.refine,
                       'generated_count': len(self.generated), 'cache_size': len(self.cache),
                       'new_entry_roles': len(self.added_roles),
                       'refinement_attempts': sum(e['source'] == 'refinement' for e in self.events),
                       'center_updates': len(self.center_updates), 'incumbent_cost': self.incumbent}
